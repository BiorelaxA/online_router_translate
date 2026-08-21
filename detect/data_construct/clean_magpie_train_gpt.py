#!/usr/bin/env python3
"""Construct the cleaned MAGPIE and answer-guided DeReA detector SFT data.

The DeReA paper reports that GPT-5 retained 35,536 high-quality instances from
44,451 MAGPIE entries and generated one idiom-free contrastive instance for
each retained item.  It does not publish the prompt or the exact filtering
rules.  This script is therefore a versioned, auditable reconstruction rather
than a claim of verbatim reproduction.

The ``clean`` stage sends only training/idiomatic MAGPIE rows to an
OpenAI-compatible endpoint.  The ``reasoning`` stage then asks the same
Qwen3-8B backbone used for SFT to reason backward from each gold YES/NO answer.
It exports separate positive/negative files and a merged LLaMA-Factory Alpaca
dataset whose response is the paper's (reasoning, label, idiom-span) triplet.
"""
# Clean:
#   python detect/data_construct/clean_magpie_train_gpt.py --stage clean --model gpt-5 --base-url https://yibuapi.com/v1 --max-items 5000
# Build answer-guided trajectories:
#   python detect/data_construct/clean_magpie_train_gpt.py --stage reasoning \
#       --reasoning-model model/base/Qwen3-8B




from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from tqdm import tqdm


# Allow importing the repository-local logger when this file is executed directly.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_api_logger import log_call


PROMPT_VERSION = "derea-magpie-train-clean-reconstruction-v1"
REASONING_PROMPT_VERSION = "derea-answer-guided-reasoning-v1"
SYSTEM_PROMPT = (
    "You are a rigorous English corpus curator. Verify idiomatic usage and "
    "create a contrastive idiom-free sentence. Return exactly one compact "
    "JSON object, without markdown or additional explanation."
)
USER_PROMPT = """Evaluate this MAGPIE training item for idiom-detector training.

Acceptance requirements:
1. The marked expression is genuinely figurative/non-compositional in this sentence, not literal.
2. The sentence is grammatical and sufficiently self-contained to determine that reading.
3. canonical_idiom is exactly one normalized dictionary form of the marked expression.
4. negative_sentence preserves the source meaning, participants, tense, polarity, register, and essential information.
5. negative_sentence contains neither the marked/canonical idiom nor another idiom, metaphor, slang expression, or figurative substitute.
6. negative_sentence must be natural English and must differ from the source sentence.

Return exactly this JSON schema:
{{"accept": true, "canonical_idiom": "...", "negative_sentence": "...", "quality_score": 1}}

accept must be a JSON boolean. quality_score must be an integer from 1 to 5,
where 5 means unambiguous, clean, natural, and meaning-preserving. If accept is
false, canonical_idiom and negative_sentence may be empty strings.

Marked expression: {idiom}
Sentence: {sentence}"""


# The inference prompt deliberately contains no gold answer.  This exact prompt
# becomes the SFT instruction, whereas ANSWER_GUIDED_PROMPT is used only to
# synthesize its gold response.  Qwen's native hidden thinking is disabled: the
# visible semantic-comparison text is the supervision target itself.
DETECTOR_SYSTEM_PROMPT = """You are a rigorous language analyst. Determine whether an English sentence contains an unconventional expression by comparing a candidate phrase's literal meaning with the meaning required by its context.

An unconventional expression is a word or phrase whose contextual meaning is not compositionally recoverable from the ordinary literal meanings of its parts. It includes idioms, slang, conventionalized metaphors, and culturally specific expressions.

Requirements:
1. Consider inflection, tense, pronouns, and other surface variations, but output a canonical form.
2. Do not classify an expression from familiarity alone. Explain its literal reading, the contextual evidence, and whether those meanings conflict.
3. If a literal and a figurative reading are both possible, choose the reading best supported by the complete sentence.
4. For a negative sentence, verify that the important phrases retain ordinary compositional meanings.
5. Identify at most one unconventional expression."""

DETECTOR_USER_PROMPT = """Analyze the following English sentence using literal-versus-contextual semantic comparison.

English text: {sentence}

Return exactly this structure:
***Thought process:
<concise evidence-based analysis>
***Output: ## YES ## 1.<canonical unconventional expression>

or, if every expression is compositional:
***Thought process:
<concise evidence-based analysis>
***Output: ## NO"""

ANSWER_GUIDED_PROMPT = """Create the gold reasoning trajectory for an idiom detector. The gold answer is supplied below as a constraint. Reason backward from it; do not reconsider or change it.

The reasoning must:
- quote or clearly identify the relevant surface phrase for a YES item;
- state its plausible ordinary literal meaning;
- infer the meaning supported by the surrounding sentence;
- explain the semantic conflict (YES), or explain why the important phrases remain literal and compositional (NO);
- be concise, self-contained, and written in English;
- never mention that a gold label, answer, hint, or constraint was provided.

Positive example:
Sentence: When the share market crashed his fingers were burnt from all the investments that he had made.
Known result: YES; canonical expression: burn fingers
Reasoning only: "his fingers were burnt" could literally describe physical burns. Here, however, the surrounding market crash and investments indicate financial loss rather than an injury. Because the literal physical event is incompatible with the financial context, "burn fingers" is non-compositional in this sentence.

Negative example:
Sentence: She is reading a book.
Known result: NO; canonical expression: NONE
Reasoning only: The sentence describes an ordinary reading event. "reading a book" keeps the usual meanings of both the verb and its object, and the context supplies no competing figurative interpretation, so the sentence contains no unconventional expression.

Sentence: {sentence}
Known result: {gold_result}

Write only the reasoning paragraph. Do not write headings, labels, output markers, or a final YES/NO line."""


def clean_space(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return re.sub(r"\s+([,.;:!?%])", r"\1", text)


def stable_id(sentence: str, idiom: str) -> str:
    return hashlib.sha256(f"{sentence}\n{idiom}".encode("utf-8")).hexdigest()[:20]


def iter_candidates(path: Path) -> Iterable[dict[str, Any]]:
    """Yield unique training/idiomatic candidates in corpus order."""
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if str(row.get("split", "")).casefold() != "training":
                continue
            if str(row.get("label", "")).casefold() != "i":
                continue
            context = row.get("context")
            sentence = clean_space(context[len(context) // 2]) if isinstance(context, list) and context else ""
            idiom = clean_space(row.get("idiom"))
            if not sentence or not idiom:
                continue
            key = (sentence.casefold(), idiom.casefold())
            if key in seen:
                continue
            seen.add(key)
            yield {
                "item_id": stable_id(sentence, idiom),
                "sentence": sentence,
                "idiom": idiom,
                "source_id": row.get("id"),
                "split": "training",
                "confidence": row.get("confidence"),
            }


def parse_json_object(text: str) -> dict[str, Any]:
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.I | re.S)
    if fenced:
        text = fenced.group(1)
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response contains no JSON object")
        value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("response must contain one JSON object")
    return value


def validate_response(candidate: dict[str, Any], raw: str) -> dict[str, Any]:
    value = parse_json_object(raw)
    accept = value.get("accept")
    score = value.get("quality_score")
    if not isinstance(accept, bool):
        raise ValueError("accept must be a JSON boolean")
    if isinstance(score, bool) or not isinstance(score, int) or not 1 <= score <= 5:
        raise ValueError("quality_score must be an integer from 1 to 5")
    result = {
        "accept": accept,
        "canonical_idiom": clean_space(value.get("canonical_idiom")),
        "negative_sentence": clean_space(value.get("negative_sentence")),
        "quality_score": score,
    }
    if not accept:
        return result
    if not result["canonical_idiom"] or not result["negative_sentence"]:
        raise ValueError("accepted response has an empty required field")
    source = candidate["sentence"].casefold()
    negative = result["negative_sentence"].casefold()
    if negative == source:
        raise ValueError("negative sentence is unchanged")
    for phrase in (candidate["idiom"], result["canonical_idiom"]):
        normalized = clean_space(phrase).casefold()
        if normalized and normalized in negative:
            raise ValueError("negative sentence still contains the marked/canonical idiom")
    return result


def call_chat_completions(
    *, base_url: str, api_key: str, model: str, candidate: dict[str, Any], timeout: float
) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": USER_PROMPT.format(**candidate)},
        ],
        "temperature": 0,
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "curl/8.0",
        },
        method="POST",
    )
    started_at = time.monotonic()
    payload: dict[str, Any] = {}
    success = False
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        try:
            error_payload = json.loads(detail)
            if isinstance(error_payload, dict):
                payload = error_payload
        except json.JSONDecodeError:
            payload = {"error_body": detail}
        error = f"RuntimeError: HTTP {exc.code}: {detail}"
        raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    else:
        try:
            choices = payload.get("choices") or []
            if not choices:
                raise ValueError("API response has no choices")
            content = (choices[0].get("message") or {}).get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError("API response has empty assistant content")
            success = True
            return content.strip()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            raise
    finally:
        log_call(
            model=model,
            request_data=body,
            response_data=payload,
            user="clean_magpie_train_gpt",
            duration_ms=(time.monotonic() - started_at) * 1000,
            success=success,
            error=error,
            metadata={
                "item_id": candidate["item_id"],
                "source_id": candidate.get("source_id"),
                "prompt_version": PROMPT_VERSION,
            },
        )


def load_audit(path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if "item_id" not in row:
                raise ValueError(f"Missing item_id at {path}:{line_no}")
            completed[row["item_id"]] = row
    return completed


def write_json(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input does not exist: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"Expected a JSON array of objects: {path}")
    return value


def reasoning_id(sentence: str, label: str, idiom: str) -> str:
    material = f"{label}\n{sentence}\n{idiom}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def build_reasoning_samples(
    positive_path: Path, negative_path: Path,
) -> list[dict[str, Any]]:
    """Load paired clean data and interleave positive/negative trajectories."""
    positives: list[dict[str, Any]] = []
    negatives: list[dict[str, Any]] = []
    seen: set[str] = set()

    for position, row in enumerate(load_json_list(positive_path)):
        sentence = clean_space(row.get("sentence"))
        idiom = clean_space(row.get("idiom") or row.get("canonical_idiom"))
        if not sentence or not idiom:
            raise ValueError(
                f"Positive row {position} in {positive_path} needs sentence and idiom"
            )
        sample_id = reasoning_id(sentence, "YES", idiom)
        if sample_id in seen:
            continue
        seen.add(sample_id)
        positives.append({
            "reasoning_id": sample_id,
            "pair_id": row.get("pair_id", sample_id),
            "source_id": row.get("source_id"),
            "sentence": sentence,
            "label": "YES",
            "idiom": idiom,
            "quality_score": row.get("quality_score"),
            "source_position": position,
        })

    for position, row in enumerate(load_json_list(negative_path)):
        # Never expose marked_idiom/source_sentence to the teacher for a NO item:
        # doing so would encourage it to hallucinate the paired positive idiom.
        sentence = clean_space(row.get("no_idiom_sentence") or row.get("sentence"))
        if not sentence:
            raise ValueError(
                f"Negative row {position} in {negative_path} needs no_idiom_sentence"
            )
        sample_id = reasoning_id(sentence, "NO", "")
        if sample_id in seen:
            continue
        seen.add(sample_id)
        negatives.append({
            "reasoning_id": sample_id,
            "pair_id": row.get("pair_id", sample_id),
            "source_id": row.get("source_id"),
            "sentence": sentence,
            "label": "NO",
            "idiom": "",
            "quality_score": row.get("quality_score"),
            "source_position": position,
        })

    negative_by_pair: dict[str, list[dict[str, Any]]] = {}
    for row in negatives:
        negative_by_pair.setdefault(str(row["pair_id"]), []).append(row)
    ordered: list[dict[str, Any]] = []
    used_negative_ids: set[str] = set()
    for positive in positives:
        ordered.append(positive)
        matches = negative_by_pair.get(str(positive["pair_id"]), [])
        if matches:
            negative = matches.pop(0)
            ordered.append(negative)
            used_negative_ids.add(negative["reasoning_id"])
    ordered.extend(row for row in negatives if row["reasoning_id"] not in used_negative_ids)
    return ordered


def make_answer_guided_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    if sample["label"] == "YES":
        gold_result = f"YES; canonical expression: {sample['idiom']}"
    else:
        gold_result = "NO; canonical expression: NONE"
    return [
        {"role": "system", "content": DETECTOR_SYSTEM_PROMPT},
        {"role": "user", "content": ANSWER_GUIDED_PROMPT.format(
            sentence=sample["sentence"], gold_result=gold_result,
        )},
    ]


def normalize_reasoning(raw: str, min_words: int) -> str:
    text = raw.strip()
    # Be tolerant of Qwen/provider wrappers, but never retain an independently
    # generated answer: the gold final line is attached deterministically below.
    text = re.sub(r"^<think>\s*", "", text, flags=re.I)
    text = re.sub(r"\s*</think>\s*", " ", text, flags=re.I)
    text = re.split(r"\*{0,3}\s*Output\s*:", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(r"^\*{0,3}\s*Thought process\s*:\s*", "", text, flags=re.I)
    text = clean_space(text.strip(" \n\t\""))
    if len(text.split()) < min_words:
        raise ValueError(f"reasoning is shorter than {min_words} words")
    if re.search(r"\b(gold (?:label|answer)|provided (?:label|answer|hint)|constraint was)\b", text, re.I):
        raise ValueError("reasoning leaks the answer-guided construction")
    return text


def format_gold_response(sample: dict[str, Any], reasoning: str) -> str:
    if sample["label"] == "YES":
        final = f"***Output: ## YES ## 1.{sample['idiom']}"
    else:
        final = "***Output: ## NO"
    return f"***Thought process:\n{reasoning}\n{final}"


def load_reasoning_audit(path: Path) -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if "reasoning_id" not in row:
                raise ValueError(f"Missing reasoning_id at {path}:{line_no}")
            completed[row["reasoning_id"]] = row
    return completed


def get_vllm_generator(
    *, model_path: str, tensor_parallel_size: int, max_new_tokens: int,
    temperature: float, top_p: float, seed: int, gpu_memory_utilization: float,
) -> Callable[[Sequence[list[dict[str, str]]]], list[str]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    llm = LLM(
        model=model_path,
        tensor_parallel_size=tensor_parallel_size,
        trust_remote_code=True,
        gpu_memory_utilization=gpu_memory_utilization,
    )
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_new_tokens,
        seed=seed,
    )

    def generate(messages_batch: Sequence[list[dict[str, str]]]) -> list[str]:
        prompts = [
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for messages in messages_batch
        ]
        outputs = llm.generate(prompts, params, use_tqdm=False)
        return [output.outputs[0].text for output in outputs]

    return generate


def get_transformers_generator(
    *, model_path: str, max_new_tokens: int, temperature: float, top_p: float,
    seed: int, dtype: str,
) -> Callable[[Sequence[list[dict[str, str]]]], list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype_value: str | torch.dtype = dtype
    if dtype != "auto":
        dtype_value = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, device_map="auto", dtype=dtype_value, trust_remote_code=True,
    )
    model.eval()
    set_seed(seed)

    def generate(messages_batch: Sequence[list[dict[str, str]]]) -> list[str]:
        prompts = [
            tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
            for messages in messages_batch
        ]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
        input_length = encoded["input_ids"].shape[1]
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generate_kwargs.update(temperature=temperature, top_p=top_p)
        with torch.inference_mode():
            output_ids = model.generate(**encoded, **generate_kwargs)
        return tokenizer.batch_decode(
            output_ids[:, input_length:], skip_special_tokens=True,
        )

    return generate


def export_reasoning_sft(
    *, samples: list[dict[str, Any]], completed: dict[str, dict[str, Any]],
    output_dir: Path, model: str,
) -> dict[str, Any]:
    positive_rows: list[dict[str, Any]] = []
    negative_rows: list[dict[str, Any]] = []
    for sample in samples:
        result = completed.get(sample["reasoning_id"], {})
        if result.get("status") != "ok":
            continue
        sft_row = {
            "system": DETECTOR_SYSTEM_PROMPT,
            "instruction": DETECTOR_USER_PROMPT.format(sentence=sample["sentence"]),
            "output": result["response"],
            "reasoning_id": sample["reasoning_id"],
            "pair_id": sample["pair_id"],
            "label": sample["label"],
            "idiom": sample["idiom"],
            "sentence": sample["sentence"],
            "prompt_version": REASONING_PROMPT_VERSION,
        }
        (positive_rows if sample["label"] == "YES" else negative_rows).append(sft_row)

    merged_rows: list[dict[str, Any]] = []
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for row in negative_rows:
        by_pair.setdefault(str(row["pair_id"]), []).append(row)
    used: set[str] = set()
    for row in positive_rows:
        merged_rows.append(row)
        matches = by_pair.get(str(row["pair_id"]), [])
        if matches:
            negative = matches.pop(0)
            merged_rows.append(negative)
            used.add(negative["reasoning_id"])
    merged_rows.extend(row for row in negative_rows if row["reasoning_id"] not in used)

    write_json(output_dir / "detect_sft_positive.json", positive_rows)
    write_json(output_dir / "detect_sft_negative.json", negative_rows)
    write_json(output_dir / "detect_sft_merged.json", merged_rows)
    report = {
        "prompt_version": REASONING_PROMPT_VERSION,
        "teacher_model": model,
        "construction": "answer-guided backward reasoning with deterministic gold output",
        "requested_samples": len(samples),
        "positive_trajectories": len(positive_rows),
        "negative_trajectories": len(negative_rows),
        "merged_trajectories": len(merged_rows),
        "status_counts": dict(Counter(
            row.get("status", "missing")
            for sample in samples
            for row in [completed.get(sample["reasoning_id"], {})]
        )),
    }
    (output_dir / "detect_sft_stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def export_results(
    *, candidates: list[dict[str, Any]], completed: dict[str, dict[str, Any]],
    output_dir: Path,
    min_quality: int, target_count: int | None,
) -> dict[str, Any]:
    usable = [
        completed[c["item_id"]]
        for c in candidates
        if completed.get(c["item_id"], {}).get("status") == "ok"
        and completed[c["item_id"]].get("accept")
        and completed[c["item_id"]].get("quality_score", 0) >= min_quality
    ]
    usable.sort(key=lambda x: (-x["quality_score"], x["position"], x["item_id"]))
    selected = usable if target_count is None else usable[:target_count]

    source_rows, noidiom_rows, all_rows = [], [], []
    for row in selected:
        common = {
            "pair_id": row["item_id"], "source_id": row.get("source_id"),
            "split": "training", "quality_score": row["quality_score"],
            "prompt_version": PROMPT_VERSION,
        }
        positive = {
            "sentence": row["sentence"], "idiom": row["canonical_idiom"],
            "marked_idiom": row["idiom"], "usage": "figurative",
            "usage_tag": "figurative", "reference_gptscore": "figurative", **common,
        }
        negative = {
            "no_idiom_sentence": row["negative_sentence"],
            "source_sentence": row["sentence"], "marked_idiom": row["idiom"], **common,
        }
        source_rows.append(positive)
        noidiom_rows.append(negative)
        all_rows.extend([
            {"sentence": positive["sentence"], "label": "1", "idiom": positive["idiom"], **common},
            {"sentence": negative["no_idiom_sentence"], "label": "0", "idiom": "", **common},
        ])

    write_json(output_dir / "magpie_data_source.json", source_rows)
    write_json(output_dir / "magpie_data_noidiom.json", noidiom_rows)
    write_json(output_dir / "magpie_data_all.json", all_rows)
    statuses = Counter(row.get("status", "unknown") for row in completed.values())
    report = {
        "prompt_version": PROMPT_VERSION,
        "paper_reported_inputs": 44451,
        "paper_reported_retained": 35536,
        "paper_prompt_published": False,
        "split_policy": "training/idiomatic only; GPT-generated paired negatives",
        "candidate_count": len(candidates),
        "audited_unique_items": len(completed),
        "accepted_at_min_quality": len(usable),
        "selected_pairs": len(selected),
        "generated_negative_count": len(noidiom_rows),
        "negative_count": len(noidiom_rows),
        "exported_binary_rows": len(all_rows),
        "status_counts": dict(statuses),
        "min_quality": min_quality,
        "target_count": target_count,
    }
    (output_dir / "magpie_cleaning_stats.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("clean", "reasoning"), default="clean",
                        help="Run GPT cleaning or Qwen answer-guided trajectory construction")
    parser.add_argument("--input", type=Path,
                        default=Path("data/magpie-corpus/MAGPIE_filtered_split_random.jsonl"))
    parser.add_argument("--output-dir", type=Path,
                        default=Path("detect/data_construct/output/magpie_train_gpt"))
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", "gpt-5"))
    parser.add_argument("--base-url", default=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--min-quality", type=int, choices=range(1, 6), default=4)
    parser.add_argument("--target-count", type=int, default=None,
                        help="Optional cap after sorting by quality; default keeps every accepted pair")
    parser.add_argument("--max-items", type=int, default=None,
                        help="Process only the first N candidates (useful for a pilot)")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--request-delay", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true",
                        help="Inspect candidate counts and one prompt without making API calls")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable the interactive cleaning progress bar")
    parser.add_argument(
        "--positive-input", type=Path,
        default=Path("detect/data_construct/output/magpie_train_gpt/magpie_data_source.json"),
        help="Clean positive JSON used by the reasoning stage",
    )
    parser.add_argument(
        "--negative-input", type=Path,
        default=Path("detect/data_construct/output/magpie_train_gpt/magpie_data_noidiom.json"),
        help="Clean idiom-free JSON used by the reasoning stage",
    )
    parser.add_argument(
        "--reasoning-output-dir", type=Path,
        default=Path("detect/data_construct/output/magpie_train_gpt/reasoning"),
    )
    parser.add_argument("--reasoning-model", default="model/base/Qwen3-8B")
    parser.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--reasoning-min-words", type=int, default=20)
    return parser


def run_reasoning(args: argparse.Namespace) -> int:
    for name in ("batch_size", "tensor_parallel_size", "max_new_tokens", "reasoning_min_words"):
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.max_items is not None and args.max_items < 1:
        raise SystemExit("--max-items must be positive")
    if not 0 < args.top_p <= 1:
        raise SystemExit("--top-p must be in (0, 1]")
    if args.temperature < 0:
        raise SystemExit("--temperature cannot be negative")

    try:
        samples = build_reasoning_samples(args.positive_input, args.negative_input)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.max_items is not None:
        samples = samples[: args.max_items]
    counts = Counter(sample["label"] for sample in samples)
    print(
        f"answer-guided samples: {len(samples)} "
        f"(YES={counts.get('YES', 0)}, NO={counts.get('NO', 0)})"
    )
    if args.dry_run:
        for sample in samples[:2]:
            messages = make_answer_guided_messages(sample)
            print("\n--- answer-guided teacher prompt ---")
            print(messages[1]["content"])
            print("\n--- SFT inference instruction (gold answer hidden) ---")
            print(DETECTOR_USER_PROMPT.format(sentence=sample["sentence"]))
        return 0

    if not Path(args.reasoning_model).exists() and "/" not in args.reasoning_model:
        raise SystemExit(f"Reasoning model does not exist: {args.reasoning_model}")
    args.reasoning_output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.reasoning_output_dir / "answer_guided_reasoning_audit.jsonl"
    completed = load_reasoning_audit(audit_path)
    pending = [
        sample for sample in samples
        if completed.get(sample["reasoning_id"], {}).get("status") != "ok"
    ]
    print(f"cached successful trajectories: {len(samples) - len(pending)}; pending: {len(pending)}")

    generator: Callable[[Sequence[list[dict[str, str]]]], list[str]]
    backend = args.backend
    if backend in ("auto", "vllm"):
        try:
            generator = get_vllm_generator(
                model_path=args.reasoning_model,
                tensor_parallel_size=args.tensor_parallel_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                gpu_memory_utilization=args.gpu_memory_utilization,
            )
            backend = "vllm"
        except Exception as exc:
            if backend == "vllm":
                raise
            print(
                f"vLLM initialization failed ({type(exc).__name__}: {exc}); "
                "falling back to Transformers.",
                file=sys.stderr,
            )
            generator = get_transformers_generator(
                model_path=args.reasoning_model,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                dtype=args.dtype,
            )
            backend = "transformers"
    else:
        generator = get_transformers_generator(
            model_path=args.reasoning_model,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            seed=args.seed,
            dtype=args.dtype,
        )

    progress = tqdm(
        total=len(pending), desc=f"Backward reasoning ({backend})", unit="item",
        dynamic_ncols=True, disable=args.no_progress,
    )
    with audit_path.open("a", encoding="utf-8") as audit:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            messages = [make_answer_guided_messages(sample) for sample in batch]
            started_at = time.monotonic()
            try:
                raw_outputs = generator(messages)
                if len(raw_outputs) != len(batch):
                    raise RuntimeError(
                        f"generator returned {len(raw_outputs)} outputs for {len(batch)} inputs"
                    )
            except Exception as exc:
                # A batch failure is auditable and rerunnable; successful cached
                # samples in earlier batches are not lost.
                raw_outputs = [""] * len(batch)
                batch_error = f"{type(exc).__name__}: {exc}"
            else:
                batch_error = ""

            duration_ms = (time.monotonic() - started_at) * 1000
            for sample, raw in zip(batch, raw_outputs):
                try:
                    if batch_error:
                        raise RuntimeError(batch_error)
                    reasoning = normalize_reasoning(raw, args.reasoning_min_words)
                    response = format_gold_response(sample, reasoning)
                    record = {
                        **sample,
                        "status": "ok",
                        "reasoning": reasoning,
                        "response": response,
                        "raw_response": raw,
                        "model": args.reasoning_model,
                        "backend": backend,
                        "prompt_version": REASONING_PROMPT_VERSION,
                        "batch_duration_ms": round(duration_ms, 3),
                    }
                except Exception as exc:
                    record = {
                        **sample,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                        "raw_response": raw,
                        "model": args.reasoning_model,
                        "backend": backend,
                        "prompt_version": REASONING_PROMPT_VERSION,
                        "batch_duration_ms": round(duration_ms, 3),
                    }
                audit.write(json.dumps(record, ensure_ascii=False) + "\n")
                completed[sample["reasoning_id"]] = record
            audit.flush()
            progress.update(len(batch))
            progress.set_postfix(
                ok=sum(completed.get(row["reasoning_id"], {}).get("status") == "ok" for row in samples),
                refresh=False,
            )
    progress.close()

    report = export_reasoning_sft(
        samples=samples,
        completed=completed,
        output_dir=args.reasoning_output_dir,
        model=args.reasoning_model,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def run_clean(args: argparse.Namespace) -> int:
    random.seed(args.seed)
    if args.retries < 1 or (args.max_items is not None and args.max_items < 1):
        raise SystemExit("--retries and --max-items must be positive")
    if not args.input.is_file():
        raise SystemExit(f"Input does not exist: {args.input}")
    candidates = list(iter_candidates(args.input))
    if args.max_items is not None:
        candidates = candidates[: args.max_items]
    print(f"training/idiomatic unique candidates: {len(candidates)}")
    if args.dry_run:
        if candidates:
            print("\n--- first prompt ---\n" + USER_PROMPT.format(**candidates[0]))
        return 0

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        raise SystemExit(f"Environment variable {args.api_key_env} is not set")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "magpie_gpt_audit.jsonl"
    completed = load_audit(audit_path)

    progress = tqdm(
        enumerate(candidates), total=len(candidates), desc="Cleaning MAGPIE",
        unit="item", dynamic_ncols=True, disable=args.no_progress,
    )
    progress_ok = 0
    progress_errors = 0
    with audit_path.open("a", encoding="utf-8") as audit:
        for position, candidate in progress:
            previous = completed.get(candidate["item_id"])
            if previous and previous.get("status") == "ok":
                progress_ok += 1
                progress.set_postfix(ok=progress_ok, errors=progress_errors, cached=True, refresh=False)
                continue
            record: dict[str, Any] | None = None
            last_error, last_raw = "", ""
            for attempt in range(1, args.retries + 1):
                try:
                    raw = call_chat_completions(
                        base_url=args.base_url, api_key=api_key, model=args.model,
                        candidate=candidate, timeout=args.timeout,
                    )
                    last_raw = raw
                    refined = validate_response(candidate, raw)
                    record = {
                        **candidate, **refined, "position": position,
                        "prompt_version": PROMPT_VERSION, "model": args.model,
                        "status": "ok", "raw_response": raw,
                    }
                    break
                except Exception as exc:  # audit API, parsing, and validation failures
                    last_error = f"{type(exc).__name__}: {exc}"
                    progress.set_postfix_str(
                        f"retry {attempt}/{args.retries}: {last_error[:60]}", refresh=False
                    )
                    if attempt < args.retries:
                        time.sleep(args.retry_delay * attempt + random.random())
            if record is None:
                record = {
                    **candidate, "position": position, "prompt_version": PROMPT_VERSION,
                    "model": args.model, "status": "error", "error": last_error,
                    "raw_response": last_raw,
                }
            audit.write(json.dumps(record, ensure_ascii=False) + "\n")
            audit.flush()
            completed[candidate["item_id"]] = record
            if record["status"] == "ok":
                progress_ok += 1
            else:
                progress_errors += 1
            progress.set_postfix(ok=progress_ok, errors=progress_errors, refresh=False)
            if args.request_delay:
                time.sleep(args.request_delay)

    report = export_results(
        candidates=candidates, completed=completed, output_dir=args.output_dir,
        min_quality=args.min_quality, target_count=args.target_count,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    args = build_parser().parse_args()
    random.seed(args.seed)
    if args.stage == "reasoning":
        return run_reasoning(args)
    return run_clean(args)


if __name__ == "__main__":
    raise SystemExit(main())

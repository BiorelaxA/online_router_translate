#!/usr/bin/env python3
"""Generate answer-guided reasoning trajectories for DeReA detector SFT.

This is the second data-construction stage, after ``clean_magpie_train_gpt.py``.
For every cleaned positive/negative pair it asks the local Qwen3-8B teacher to
reason backward from the gold detector answer.  The gold answer is used only in
the teacher prompt.  It is removed from the ordinary inference instruction and
attached deterministically to the generated reasoning, so an otherwise useful
trajectory cannot silently change the training label or canonical idiom.

The default input is the paired JSON produced by the cleaning stage.  Outputs
are LLaMA-Factory Alpaca records (``system``, ``instruction``, ``output``):

* ``detect_sft_positive.json`` -- gold YES trajectories
* ``detect_sft_negative.json`` -- gold NO trajectories
* ``detect_sft_merged.json``   -- pair-interleaved SFT training data
* ``answer_guided_reasoning_audit.jsonl`` -- resumable generation checkpoint
* ``detect_sft_stats.json`` -- construction summary

Examples:

    # Inspect two balanced pairs without loading the model.
    python detect/data_construct/generate_answer_guided_reasoning.py \
        --max-pairs 2 --dry-run

    # Small pilot on GPU 0.
    CUDA_VISIBLE_DEVICES=0 python \
        detect/data_construct/generate_answer_guided_reasoning.py \
        --max-pairs 20 --backend transformers --batch-size 8

    # Full construction.  vLLM is preferred and Transformers is the fallback.
    CUDA_VISIBLE_DEVICES=0 python \
        detect/data_construct/generate_answer_guided_reasoning.py \
        --model ./model/base/Qwen3-8B --backend auto --batch-size 32
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from tqdm import tqdm


PROMPT_VERSION = "derea-answer-guided-reasoning-v2"

# This prompt is also saved as the system field in every SFT example.
DETECTOR_SYSTEM_PROMPT = """You are a rigorous language analyst. Determine whether an English sentence contains an unconventional expression by comparing a candidate phrase's literal meaning with the meaning required by its context.

An unconventional expression is a word or phrase whose contextual meaning is not compositionally recoverable from the ordinary literal meanings of its parts. It includes idioms, slang, conventionalized metaphors, and culturally specific expressions.

Requirements:
1. Consider inflection, tense, pronouns, and other surface variations, but output a canonical form.
2. Do not classify an expression from familiarity alone. Explain its literal reading, the contextual evidence, and whether those meanings conflict.
3. If a literal and a figurative reading are both possible, choose the reading best supported by the complete sentence.
4. For a negative sentence, verify that the important phrases retain ordinary compositional meanings.
5. Identify at most one unconventional expression."""

# This is the label-free instruction seen by the detector during SFT/inference.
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

# This answer-guided instruction is used only to synthesize a gold trajectory.
ANSWER_GUIDED_PROMPT = """Create the gold reasoning trajectory for an idiom detector. The known result below is a fixed constraint: reason backward from it and do not change it.

Your reasoning must:
- be one concise, self-contained English paragraph;
- for YES, identify the relevant surface phrase, describe its plausible ordinary literal meaning, infer its contextual meaning from concrete surrounding evidence, and explain their semantic conflict;
- for NO, inspect the context and explain why its important phrases keep their ordinary literal and compositional meanings;
- never mention that a known result, gold label, answer, hint, or constraint was provided;
- not include headings, labels, output markers, or a final YES/NO line.

Positive example:
Sentence: When the share market crashed his fingers were burnt from all the investments that he had made.
Known result: YES; canonical expression: burn fingers
Reasoning only: "his fingers were burnt" could literally describe a physical burn. Here, however, the market crash and investments show that it means suffering a financial loss rather than an injury. The physical reading conflicts with the financial context, so "burn fingers" is non-compositional in this sentence.

Negative example:
Sentence: She is reading a book.
Known result: NO; canonical expression: NONE
Reasoning only: The sentence describes an ordinary reading event. "reading a book" keeps the usual meanings of both the verb and its object, and the context supplies no competing figurative interpretation, so every expression is compositional.

Sentence: {sentence}
Known result: {gold_result}
Reasoning only:"""


def clean_space(value: Any) -> str:
    """Normalize corpus whitespace without otherwise rewriting the sentence."""
    text = re.sub(r"\s+", " ", str(value or "")).strip()
    return re.sub(r"\s+([,.;:!?%])", r"\1", text)


def normalize_label(value: Any) -> str:
    if isinstance(value, bool):
        return "YES" if value else "NO"
    normalized = str(value).strip().upper()
    if normalized in {"1", "YES", "TRUE", "IDIOM", "FIGURATIVE", "WITH_IDIOM"}:
        return "YES"
    if normalized in {"0", "NO", "FALSE", "LITERAL", "WITHOUT_IDIOM", "NO_IDIOM"}:
        return "NO"
    raise ValueError(f"unsupported binary label: {value!r}")


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read either a JSON array or JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"input does not exist: {path}")
    if path.suffix.casefold() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open(encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"expected an object at {path}:{line_no}")
                rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError(f"expected a JSON array of objects: {path}")
    return value


def reasoning_id(pair_id: str, sentence: str, label: str, idiom: str) -> str:
    # pair_id is intentionally included.  Different cleaned pairs can share an
    # identical idiom-free rewrite; collapsing those rows would leave one of the
    # pairs without its negative trajectory and break balanced construction.
    material = f"{PROMPT_VERSION}\n{pair_id}\n{label}\n{sentence}\n{idiom}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def load_samples(path: Path, max_pairs: int | None) -> list[dict[str, Any]]:
    """Validate, deduplicate, and pair-interleave the cleaned binary rows."""
    pair_order: list[str] = []
    grouped: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    seen_ids: set[str] = set()

    for position, row in enumerate(read_records(path)):
        try:
            label = normalize_label(row.get("label"))
        except ValueError as exc:
            raise ValueError(f"row {position} in {path}: {exc}") from exc
        sentence = clean_space(row.get("sentence") or row.get("no_idiom_sentence"))
        idiom = clean_space(row.get("idiom") or row.get("canonical_idiom"))
        if not sentence:
            raise ValueError(f"row {position} in {path} has no sentence")
        if label == "YES" and not idiom:
            raise ValueError(f"positive row {position} in {path} has no canonical idiom")
        if label == "NO":
            # A negative teacher must not see the idiom from its paired source.
            idiom = ""

        pair_id = clean_space(row.get("pair_id"))
        if not pair_id:
            pair_id = hashlib.sha256(sentence.encode("utf-8")).hexdigest()[:20]
        sample_id = reasoning_id(pair_id, sentence, label, idiom)
        if sample_id in seen_ids:
            continue
        seen_ids.add(sample_id)
        if pair_id not in grouped:
            pair_order.append(pair_id)
        if label in grouped[pair_id]:
            raise ValueError(f"pair {pair_id!r} has more than one {label} row")
        grouped[pair_id][label] = {
            "reasoning_id": sample_id,
            "pair_id": pair_id,
            "source_id": row.get("source_id"),
            "sentence": sentence,
            "label": label,
            "idiom": idiom,
            "quality_score": row.get("quality_score"),
            "source_position": position,
        }

    paired_ids = [pair_id for pair_id in pair_order if set(grouped[pair_id]) == {"YES", "NO"}]
    incomplete = [pair_id for pair_id in pair_order if set(grouped[pair_id]) != {"YES", "NO"}]
    if incomplete:
        preview = ", ".join(incomplete[:5])
        raise ValueError(
            f"found {len(incomplete)} incomplete pairs (first: {preview}); "
            "the reasoning stage requires one YES and one NO row per pair"
        )
    if max_pairs is not None:
        paired_ids = paired_ids[:max_pairs]

    # Keeping adjacent pairs makes auditing easy and prevents max-pairs from
    # accidentally creating an imbalanced pilot set.
    return [grouped[pair_id][label] for pair_id in paired_ids for label in ("YES", "NO")]


def teacher_messages(sample: dict[str, Any]) -> list[dict[str, str]]:
    if sample["label"] == "YES":
        gold_result = f"YES; canonical expression: {sample['idiom']}"
    else:
        gold_result = "NO; canonical expression: NONE"
    return [
        {"role": "system", "content": DETECTOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": ANSWER_GUIDED_PROMPT.format(
                sentence=sample["sentence"], gold_result=gold_result
            ),
        },
    ]


def normalize_reasoning(raw: str, min_words: int, max_words: int) -> str:
    """Remove wrappers/answers and reject leaked or malformed trajectories."""
    text = str(raw or "").strip()
    # Qwen can still emit these wrappers with a custom/older chat template.
    text = re.sub(r"^\s*<think>.*?</think>\s*", "", text, flags=re.I | re.S)
    text = re.sub(r"</?think>", " ", text, flags=re.I)
    # Retain only the reasoning if the model ignored the requested format.
    text = re.split(r"\*{0,3}\s*(?:Output|输出)\s*[:：]", text, maxsplit=1, flags=re.I)[0]
    text = re.sub(
        r"^\s*\*{0,3}\s*(?:Thought process|Reasoning|Reasoning only)\s*[:：]\s*",
        "",
        text,
        flags=re.I,
    )
    # Do not strip quote characters here: a trajectory often begins by quoting
    # its surface phrase, e.g. '"his fingers were burnt" could literally ...'.
    # Removing only the opening quote would leave malformed supervision.
    text = clean_space(text.strip())
    word_count = len(text.split())
    if word_count < min_words:
        raise ValueError(f"reasoning is too short ({word_count} < {min_words} words)")
    if word_count > max_words:
        raise ValueError(f"reasoning is too long ({word_count} > {max_words} words)")
    leak_patterns = (
        r"\bgold (?:label|answer|result)\b",
        r"\bknown result\b",
        r"\bprovided (?:label|answer|result|hint|constraint)\b",
        r"\bgiven (?:label|answer|result|hint|constraint)\b",
        r"\bfixed constraint\b",
        r"\breason(?:ing)? backward\b",
    )
    if any(re.search(pattern, text, re.I) for pattern in leak_patterns):
        raise ValueError("reasoning leaks the answer-guided construction")
    if re.search(r"##\s*(?:YES|NO)\b|\*{2,3}\s*Output", text, re.I):
        raise ValueError("reasoning still contains an output label")
    return text


def format_gold_response(sample: dict[str, Any], reasoning: str) -> str:
    if sample["label"] == "YES":
        output = f"***Output: ## YES ## 1.{sample['idiom']}"
    else:
        output = "***Output: ## NO"
    return f"***Thought process:\n{reasoning}\n{output}"


def load_audit(path: Path) -> dict[str, dict[str, Any]]:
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
                raise ValueError(f"invalid JSON at {path}:{line_no}: {exc}") from exc
            if "reasoning_id" not in row:
                raise ValueError(f"missing reasoning_id at {path}:{line_no}")
            # The last attempt for a sample wins.  Only status=ok is cached.
            completed[str(row["reasoning_id"])] = row
    return completed


def render_prompts(
    tokenizer: Any, messages_batch: Sequence[list[dict[str, str]]]
) -> list[str]:
    prompts: list[str] = []
    for messages in messages_batch:
        try:
            prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            # Compatibility for tokenizer templates predating Qwen3's explicit
            # enable_thinking keyword.  /no_think is understood by Qwen3.
            fallback = [dict(message) for message in messages]
            fallback[-1]["content"] += "\n/no_think"
            prompt = tokenizer.apply_chat_template(
                fallback, tokenize=False, add_generation_prompt=True
            )
        prompts.append(prompt)
    return prompts


def make_vllm_generator(args: argparse.Namespace) -> Callable[[Sequence[list[dict[str, str]]]], list[str]]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel_size,
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )
    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    def generate(messages_batch: Sequence[list[dict[str, str]]]) -> list[str]:
        outputs = llm.generate(render_prompts(tokenizer, messages_batch), sampling, use_tqdm=False)
        return [item.outputs[0].text for item in outputs]

    return generate


def make_transformers_generator(
    args: argparse.Namespace,
) -> Callable[[Sequence[list[dict[str, str]]]], list[str]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    torch_dtype: str | torch.dtype = args.dtype
    if args.dtype != "auto":
        torch_dtype = getattr(torch, args.dtype)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map="auto",
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    )
    model.eval()
    set_seed(args.seed)

    def generate(messages_batch: Sequence[list[dict[str, str]]]) -> list[str]:
        prompts = render_prompts(tokenizer, messages_batch)
        encoded = tokenizer(prompts, return_tensors="pt", padding=True)
        input_length = encoded["input_ids"].shape[1]
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "do_sample": args.temperature > 0,
        }
        if args.temperature > 0:
            kwargs.update(
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )
        with torch.inference_mode():
            output_ids = model.generate(**encoded, **kwargs)
        return tokenizer.batch_decode(
            output_ids[:, input_length:], skip_special_tokens=True
        )

    return generate


def initialize_generator(
    args: argparse.Namespace,
) -> tuple[str, Callable[[Sequence[list[dict[str, str]]]], list[str]]]:
    if args.backend in {"auto", "vllm"}:
        try:
            return "vllm", make_vllm_generator(args)
        except Exception as exc:
            if args.backend == "vllm":
                raise
            print(
                f"vLLM initialization failed ({type(exc).__name__}: {exc}); "
                "falling back to Transformers.",
                file=sys.stderr,
            )
    return "transformers", make_transformers_generator(args)


def generate_with_retries(
    *,
    batch: list[dict[str, Any]],
    generator: Callable[[Sequence[list[dict[str, str]]]], list[str]],
    retries: int,
    retry_delay: float,
    min_words: int,
    max_words: int,
) -> dict[str, dict[str, Any]]:
    """Retry only failed items, retaining valid generations from each attempt."""
    pending = list(batch)
    records: dict[str, dict[str, Any]] = {}
    for attempt in range(1, retries + 1):
        messages = [teacher_messages(sample) for sample in pending]
        started = time.monotonic()
        try:
            raw_outputs = generator(messages)
            if len(raw_outputs) != len(pending):
                raise RuntimeError(
                    f"generator returned {len(raw_outputs)} outputs for {len(pending)} inputs"
                )
            generation_error = ""
        except Exception as exc:
            raw_outputs = [""] * len(pending)
            generation_error = f"{type(exc).__name__}: {exc}"
        duration_ms = round((time.monotonic() - started) * 1000, 3)

        next_pending: list[dict[str, Any]] = []
        for sample, raw in zip(pending, raw_outputs):
            try:
                if generation_error:
                    raise RuntimeError(generation_error)
                reasoning = normalize_reasoning(raw, min_words, max_words)
                records[sample["reasoning_id"]] = {
                    **sample,
                    "status": "ok",
                    "attempt": attempt,
                    "reasoning": reasoning,
                    "response": format_gold_response(sample, reasoning),
                    "raw_response": raw,
                    "generation_duration_ms": duration_ms,
                }
            except Exception as exc:
                records[sample["reasoning_id"]] = {
                    **sample,
                    "status": "error",
                    "attempt": attempt,
                    "error": f"{type(exc).__name__}: {exc}",
                    "raw_response": raw,
                    "generation_duration_ms": duration_ms,
                }
                next_pending.append(sample)
        pending = next_pending
        if not pending:
            break
        if attempt < retries and retry_delay:
            time.sleep(retry_delay * attempt)
    return records


def write_json(path: Path, rows: Iterable[dict[str, Any]] | dict[str, Any]) -> None:
    path.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def export_sft(
    *,
    samples: list[dict[str, Any]],
    completed: dict[str, dict[str, Any]],
    output_dir: Path,
    model: str,
    backend: str,
) -> dict[str, Any]:
    positive: list[dict[str, Any]] = []
    negative: list[dict[str, Any]] = []
    complete_pair_ids = {
        samples[index]["pair_id"]
        for index in range(0, len(samples), 2)
        if all(
            completed.get(samples[index + offset]["reasoning_id"], {}).get("status") == "ok"
            for offset in (0, 1)
        )
    }
    for sample in samples:
        result = completed.get(sample["reasoning_id"], {})
        # Withhold both sides if either trajectory failed.  The successful side
        # remains cached in the audit and will be exported after the failed side
        # succeeds on a later run, but merged SFT is always pair-balanced.
        if result.get("status") != "ok" or sample["pair_id"] not in complete_pair_ids:
            continue
        row = {
            "system": DETECTOR_SYSTEM_PROMPT,
            "instruction": DETECTOR_USER_PROMPT.format(sentence=sample["sentence"]),
            "input": "",
            "output": result["response"],
            "sentence": sample["sentence"],
            "label": sample["label"],
            "idiom": sample["idiom"],
            "pair_id": sample["pair_id"],
            "source_id": sample["source_id"],
            "quality_score": sample["quality_score"],
            "reasoning_id": sample["reasoning_id"],
            "prompt_version": PROMPT_VERSION,
        }
        (positive if sample["label"] == "YES" else negative).append(row)

    # Samples were loaded in YES, NO pair order.  Filtering this sequence by
    # success preserves that same interleaving in the merged file.
    by_id = {row["reasoning_id"]: row for row in positive + negative}
    merged = [by_id[sample["reasoning_id"]] for sample in samples if sample["reasoning_id"] in by_id]

    write_json(output_dir / "detect_sft_positive.json", positive)
    write_json(output_dir / "detect_sft_negative.json", negative)
    write_json(output_dir / "detect_sft_merged.json", merged)
    report = {
        "prompt_version": PROMPT_VERSION,
        "teacher_model": model,
        "backend": backend,
        "construction": "answer-guided backward reasoning; deterministic gold final output",
        "requested_pairs": len(samples) // 2,
        "requested_samples": len(samples),
        "positive_trajectories": len(positive),
        "negative_trajectories": len(negative),
        "merged_trajectories": len(merged),
        "complete_pairs": len(complete_pair_ids),
        "status_counts": dict(
            Counter(
                completed.get(sample["reasoning_id"], {}).get("status", "missing")
                for sample in samples
            )
        ),
    }
    write_json(output_dir / "detect_sft_stats.json", report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate gold-answer-guided positive and negative detector trajectories."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("detect/data_construct/output/magpie_train_gpt/magpie_data_all.json"),
        help="Clean paired JSON/JSONL with sentence, label, idiom, and pair_id",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("detect/data_construct/output/magpie_train_gpt/reasoning"),
    )
    parser.add_argument("--model", default="./model/base/Qwen3-8B")
    parser.add_argument("--backend", choices=("auto", "vllm", "transformers"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=1.0)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--max-words", type=int, default=180)
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=None,
        help="Optional balanced pilot cap measured in positive/negative pairs",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate data and print prompts only")
    parser.add_argument("--no-progress", action="store_true")
    return parser


def validate_args(args: argparse.Namespace) -> None:
    positive_ints = (
        "batch_size",
        "tensor_parallel_size",
        "max_new_tokens",
        "top_k",
        "retries",
        "min_words",
        "max_words",
    )
    for name in positive_ints:
        if getattr(args, name) < 1:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.max_pairs is not None and args.max_pairs < 1:
        raise SystemExit("--max-pairs must be positive")
    if args.min_words > args.max_words:
        raise SystemExit("--min-words cannot exceed --max-words")
    if args.temperature < 0:
        raise SystemExit("--temperature cannot be negative")
    if not 0 < args.top_p <= 1:
        raise SystemExit("--top-p must be in (0, 1]")
    if not 0 < args.gpu_memory_utilization <= 1:
        raise SystemExit("--gpu-memory-utilization must be in (0, 1]")
    if args.retry_delay < 0:
        raise SystemExit("--retry-delay cannot be negative")


def main() -> int:
    args = build_parser().parse_args()
    validate_args(args)
    random.seed(args.seed)
    try:
        samples = load_samples(args.input, args.max_pairs)
    except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    counts = Counter(sample["label"] for sample in samples)
    print(
        f"loaded {len(samples) // 2} pairs / {len(samples)} samples "
        f"(YES={counts['YES']}, NO={counts['NO']})"
    )
    if not samples:
        raise SystemExit("input contains no complete positive/negative pairs")

    if args.dry_run:
        for sample in samples[:2]:
            print(f"\n--- {sample['label']} answer-guided teacher prompt ---")
            print(teacher_messages(sample)[1]["content"])
            print("\n--- label-free SFT/inference instruction ---")
            print(DETECTOR_USER_PROMPT.format(sentence=sample["sentence"]))
        return 0

    if not Path(args.model).exists() and "/" not in args.model:
        raise SystemExit(f"model does not exist: {args.model}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = args.output_dir / "answer_guided_reasoning_audit.jsonl"
    try:
        completed = load_audit(audit_path)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    pending = [
        sample
        for sample in samples
        if completed.get(sample["reasoning_id"], {}).get("status") != "ok"
    ]
    print(f"cached successful samples: {len(samples) - len(pending)}; pending: {len(pending)}")

    if pending:
        backend, generator = initialize_generator(args)
        progress = tqdm(
            total=len(pending),
            desc=f"Backward reasoning ({backend})",
            unit="sample",
            dynamic_ncols=True,
            disable=args.no_progress,
        )
        with audit_path.open("a", encoding="utf-8") as audit:
            for start in range(0, len(pending), args.batch_size):
                batch = pending[start : start + args.batch_size]
                records = generate_with_retries(
                    batch=batch,
                    generator=generator,
                    retries=args.retries,
                    retry_delay=args.retry_delay,
                    min_words=args.min_words,
                    max_words=args.max_words,
                )
                for sample in batch:
                    record = {
                        **records[sample["reasoning_id"]],
                        "model": args.model,
                        "backend": backend,
                        "prompt_version": PROMPT_VERSION,
                    }
                    audit.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed[sample["reasoning_id"]] = record
                audit.flush()
                progress.update(len(batch))
                progress.set_postfix(
                    ok=sum(
                        completed.get(sample["reasoning_id"], {}).get("status") == "ok"
                        for sample in samples
                    ),
                    refresh=False,
                )
        progress.close()
    else:
        cached_backends = {
            completed[sample["reasoning_id"]].get("backend", "unknown") for sample in samples
        }
        backend = ",".join(sorted(cached_backends))

    report = export_sft(
        samples=samples,
        completed=completed,
        output_dir=args.output_dir,
        model=args.model,
        backend=backend,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status_counts"].get("error", 0):
        print(
            "Some samples failed validation. Re-run the same command to retry only failures; "
            f"details are in {audit_path}.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

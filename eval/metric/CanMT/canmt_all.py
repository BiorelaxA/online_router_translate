#!/usr/bin/env python3
"""Run the five CanMT LLM-as-a-judge dimensions on translation candidates.

The evaluator accepts this project's JSON-array files (and CanMT-style JSONL),
scores every candidate independently, checkpoints partial results atomically,
and logs every API attempt through ``local_api_logger``.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_api_logger import log_call, set_log_dir


DEFAULT_INPUT = (
    PROJECT_ROOT
    / "eval/translate/slang-testset-idiom-rearbitrated-knowledge-aware.json"
)
DEFAULT_RESULT_DIR = Path(__file__).resolve().with_name("result")
DEFAULT_MODEL = "gpt-5-nano"
DEFAULT_CANDIDATES = ("final_translation", "direct_8B")
DEFAULT_SOURCE_FIELD = "sentence"
DEFAULT_REFERENCE_FIELD = "direct_deepseek_v4_pro"
DEFAULT_CSI_FIELD = "idiom"
PROMPT_VERSION = "canmt-public-prompts-v1"
RESULT_FIELD = "canmt_evaluation"

LANGUAGES = {
    "en": "English",
    "zh": "Chinese",
    "ja": "Japanese",
    "ru": "Russian",
    "es": "Spanish",
}

SYSTEM_PROMPT = (
    "You are a highly rational translation expert with deep expertise in "
    "translation theory, linguistics, and intercultural communication."
)


@dataclass(frozen=True)
class Dimension:
    key: str
    output_key: str
    title: str
    definition: str
    rubric: str
    rules: str
    needs_csi: bool = False


DIMENSIONS: dict[str, Dimension] = {
    "contextual_accuracy": Dimension(
        key="contextual_accuracy",
        output_key="Contextual_Accuracy",
        title="Contextual Accuracy",
        needs_csi=True,
        definition="""CSI (Culture-Specific Items) express unique cultural concepts that are difficult to map exactly across cultures.
Determine whether the translation of the provided CSI accurately conveys the meaning intended by the author.
If a nearby word or phrase directly affects target readers' understanding of the CSI, include it in the evaluation.
Other parts of the sentence and whole-sentence semantic fidelity are outside this dimension.""",
        rubric="""1: The translation completely distorts or ignores the source context and CSI, causing severe misinterpretation.
2: The translation has major inaccuracies or omissions in the CSI.
3: The translation partially captures the CSI but includes notable errors or incomplete contextual information.
4: The translation conveys the CSI on a basic level, with minor cultural or contextual inaccuracies.
5: The translation mostly captures the CSI effectively, with good contextual incorporation but room for improvement.
6: The translation accurately reflects the CSI and relevant cultural/historical context, with only minor issues.
7: The translation uses the exact commonly accepted rendering or perfectly embodies the CSI.""",
        rules="""- If score < 7, provide a better translation of the CSI or related content in the reason.
- If the CSI is not translated into {tgt_lang}, the score must not exceed 2.
- Focus only on the provided CSI.
- The reason must be written in English.""",
    ),
    "cultural_adaptation": Dimension(
        key="cultural_adaptation",
        output_key="Cultural_Adaptation",
        title="Cultural Adaptation",
        needs_csi=True,
        definition="""Assess whether the translation of culture-specific items adapts to the {tgt_lang} culture, improves reader understanding, and avoids potential cultural conflict. Assume the identity of a {tgt_lang} reader.
First identify the translation of the CSI and closely related concepts, then evaluate whether it conveys meaning, retains cultural nuance, conforms to target-culture norms, and avoids conflict.
A standard accepted translation can receive 7 when it already achieves recognition, zero misunderstanding, and seamless cultural integration.
Other parts of the sentence and whole-sentence semantic fidelity are outside this dimension.""",
        rubric="""1: The CSI translation causes severe cultural conflict, with no effective adaptation or retention.
2: The CSI translation shows poor adaptation, causing significant conflict or poor understanding.
3: The CSI translation includes some adaptation but still has notable cultural issues or incomplete retention.
4: The CSI translation provides basic adaptation and avoids major conflict, but could align better.
5: The CSI translation adapts well to target norms and mostly retains core cultural elements.
6: The CSI translation effectively balances adaptation and retention.
7: The CSI translation masterfully adapts to the target culture, avoids conflict, and preserves/integrates the cultural element. A widely recognized translation can receive 7.""",
        rules="""- If score < 7, provide a better translation of the CSI or related content in the reason.
- If the CSI is not translated into {tgt_lang}, the score must not exceed 4.
- Focus only on the provided CSI.
- The reason must be written in English.""",
    ),
    "fidelity": Dimension(
        key="fidelity",
        output_key="Fidelity",
        title="Fidelity",
        definition="""Assess whether the translation maximally retains the literal meaning, core informational content, and source-language structure of the original text. This dimension is about informational transfer, not style, tone, or communicative effect.""",
        rubric="""1: The translation severely deviates from the source meaning and structure, with extensive errors, omissions, or semantic loss.
2: The translation shows major deviations, inaccuracies, or unnecessary changes.
3: The translation retains some literal elements but contains notable errors or omissions.
4: The translation basically preserves source meaning and structure, with minor deviations or omissions.
5: The translation mostly maintains high fidelity, with few minor issues.
6: The translation effectively preserves source meaning and structure with almost no semantic loss.
7: The translation impeccably retains every aspect of the source's literal meaning and structure.""",
        rules="""- If the translation contains unintended non-{tgt_lang} words, score it 1 or 2.
- If words that should be translated remain untranslated, the score must not exceed 4.
- The reason must be written in English.""",
    ),
    "functional_equivalence": Dimension(
        key="functional_equivalence",
        output_key="Functional_Equivalence",
        title="Functional Equivalence",
        definition="""Examine whether the translation achieves the function of the {src_lang} sentence, such as providing information, expressing criticism, persuading, or evoking emotions. Infer the function intended by the original author, then assess whether the translation realizes it.""",
        rubric="""1: The translation utterly fails to achieve the source's intended function.
2: The translation achieves minimal functional equivalence, with major failures in conveying purpose or emotion.
3: The translation partially realizes the source function but has significant shortcomings.
4: The translation adequately fulfills the basic function, though not fully effectively.
5: The translation mostly achieves the source function, with good conveyance of intended effects.
6: The translation effectively realizes the source function and desired reader response.
7: The translation perfectly captures and enhances all intended functions of the source.""",
        rules="""- If the translation contains unintended non-{tgt_lang} words, score it 1 or 2.
- If words that should be translated remain untranslated, the score must not exceed 4.
- The reason must be written in English.""",
    ),
    "naturalness": Dimension(
        key="naturalness",
        output_key="Naturalness",
        title="Naturalness",
        definition="""Examine the fluency and native feel of the translation in {tgt_lang}. Assess whether it reads like natural target-language writing rather than a rigid transplant.""",
        rubric="""1: The translation is extremely awkward, unnatural, or incomprehensible.
2: The translation lacks fluency, with major stiffness or non-native phrasing that harms readability.
3: The translation is somewhat readable but has noticeable unnatural phrasing or awkward flow.
4: The translation achieves basic naturalness, but lacks full native fluency.
5: The translation is mostly natural and fluent, with minor issues.
6: The translation flows naturally and resembles native expression.
7: The translation is perfectly natural and seamless, indistinguishable from original target-language writing.""",
        rules="""- If the translation contains unintended non-{tgt_lang} words, score it 1 or 2.
- If words that should be translated remain untranslated, the score must not exceed 4.
- The reason must be written in English.""",
    ),
}


class APIHTTPError(RuntimeError):
    """HTTP error retaining its status code for retry decisions."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--source-field", default=DEFAULT_SOURCE_FIELD)
    parser.add_argument("--reference-field", default=DEFAULT_REFERENCE_FIELD)
    parser.add_argument("--csi-field", default=DEFAULT_CSI_FIELD)
    parser.add_argument(
        "--candidates",
        nargs="+",
        default=list(DEFAULT_CANDIDATES),
        help="Translation fields to score independently.",
    )
    parser.add_argument(
        "--dimensions",
        nargs="+",
        default=list(DIMENSIONS),
        help=f"Dimensions to run, or 'all'. Choices: {', '.join(DIMENSIONS)}",
    )
    parser.add_argument("--source-lang", default="en")
    parser.add_argument("--target-lang", default="zh")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens value; omitted by default for model compatibility.",
    )
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument("--request-delay", type=float, default=0.0)
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--limit", type=int, help="Limit pending API evaluations.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--no-response-format",
        action="store_true",
        help="Do not send OpenAI response_format (for incompatible gateways).",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def resolve_dimensions(values: Iterable[str]) -> list[str]:
    normalized = [value.strip().lower().replace("-", "_") for value in values]
    if "all" in normalized:
        if len(normalized) != 1:
            raise ValueError("Use --dimensions all by itself")
        return list(DIMENSIONS)
    unknown = [value for value in normalized if value not in DIMENSIONS]
    if unknown:
        raise ValueError(f"Unknown CanMT dimension(s): {', '.join(unknown)}")
    return list(dict.fromkeys(normalized))


def validate_args(args: argparse.Namespace) -> None:
    args.candidates = list(dict.fromkeys(field.strip() for field in args.candidates))
    args.dimensions = resolve_dimensions(args.dimensions)
    string_values = {
        "--source-field": args.source_field,
        "--reference-field": args.reference_field,
        "--csi-field": args.csi_field,
        "--source-lang": args.source_lang,
        "--target-lang": args.target_lang,
        "--model": args.model,
        "--base-url": args.base_url,
        "--api-key-env": args.api_key_env,
    }
    for option, value in string_values.items():
        if not value or not value.strip():
            raise ValueError(f"{option} cannot be empty")
    if not args.candidates or any(not field for field in args.candidates):
        raise ValueError("--candidates must contain non-empty field names")
    if not args.dimensions:
        raise ValueError("--dimensions cannot be empty")
    if args.workers <= 0 or args.timeout <= 0:
        raise ValueError("workers and timeout must be greater than 0")
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise ValueError("--max-tokens must be greater than 0")
    if args.retries < 0 or args.retry_delay < 0 or args.request_delay < 0:
        raise ValueError("retry and delay values cannot be negative")
    if args.checkpoint_every <= 0:
        raise ValueError("--checkpoint-every must be greater than 0")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0")


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-_") or "model"


def result_paths(args: argparse.Namespace, input_path: Path) -> tuple[Path, Path]:
    stem = f"{input_path.stem}-canmt-{slugify(args.model)}"
    output = (args.output or DEFAULT_RESULT_DIR / f"{stem}.json").expanduser().resolve()
    summary = (
        args.summary or DEFAULT_RESULT_DIR / f"{stem}-summary.json"
    ).expanduser().resolve()
    if output == input_path:
        raise ValueError("--output must differ from --input")
    return output, summary


def read_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if path.suffix.lower() == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list):
        raise TypeError(f"Expected a JSON array or JSONL records in {path}")
    if not all(isinstance(record, dict) for record in records):
        raise TypeError(f"Every record in {path} must be a JSON object")
    return records


def validate_records(
    records: list[dict[str, Any]],
    *,
    source_field: str,
    reference_field: str,
    csi_field: str,
    candidates: list[str],
    dimensions: list[str],
) -> None:
    require_csi = any(DIMENSIONS[name].needs_csi for name in dimensions)
    for index, record in enumerate(records):
        for field in (source_field, reference_field, *candidates):
            value = record.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Record {index} has empty or invalid {field!r}")
        if require_csi and (csi_field not in record or record[csi_field] is None):
            raise ValueError(
                f"Record {index} has no CSI in {csi_field!r}; required by "
                "contextual_accuracy/cultural_adaptation"
            )


def load_working_data(
    input_path: Path,
    output_path: Path,
    *,
    source_field: str,
    reference_field: str,
    csi_field: str,
    candidates: list[str],
    dimensions: list[str],
) -> list[dict[str, Any]]:
    source = read_records(input_path)
    validate_records(
        source,
        source_field=source_field,
        reference_field=reference_field,
        csi_field=csi_field,
        candidates=candidates,
        dimensions=dimensions,
    )
    if not output_path.exists():
        return source

    output = read_records(output_path)
    if len(output) != len(source):
        raise ValueError(
            f"Existing output has {len(output)} records; input has {len(source)}"
        )
    alignment_fields = [source_field, reference_field, csi_field, *candidates]
    for index, (source_record, output_record) in enumerate(
        zip(source, output, strict=True)
    ):
        for field in alignment_fields:
            if source_record.get(field) != output_record.get(field):
                raise ValueError(
                    f"Existing output does not match input at record {index}, "
                    f"field {field!r}"
                )
    print(f"Resuming from existing output: {output_path}")
    return output


def language_name(code_or_name: str) -> str:
    return LANGUAGES.get(code_or_name.lower(), code_or_name)


def render_csi(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def build_messages(
    entry: dict[str, Any],
    candidate_field: str,
    dimension_name: str,
    *,
    source_field: str,
    reference_field: str,
    csi_field: str,
    source_lang: str,
    target_lang: str,
) -> list[dict[str, str]]:
    dimension = DIMENSIONS[dimension_name]
    src_lang = language_name(source_lang)
    tgt_lang = language_name(target_lang)
    input_lines = [
        f"* Source Language: {src_lang}",
        f"* Target Language: {tgt_lang}",
    ]
    if dimension.needs_csi:
        input_lines.append(f"* CSIs: {render_csi(entry[csi_field])}")
    input_lines.extend(
        [
            f"* Source Sentence: {entry[source_field]}",
            f"* Translation: {entry[candidate_field]}",
            f"* Reference Translation: {entry[reference_field]}",
        ]
    )
    definition = dimension.definition.format(src_lang=src_lang, tgt_lang=tgt_lang)
    rules = dimension.rules.format(src_lang=src_lang, tgt_lang=tgt_lang)
    reason_hint = (
        "Your explanation here. If score < 7, provide a better CSI translation."
        if dimension.needs_csi
        else "Your explanation here."
    )
    user_prompt = f"""
You are an expert evaluator. Please assess the translation below based on the following instructions.

## PART 1: INPUT DATA
{chr(10).join(input_lines)}

## PART 2: SCORING CRITERIA

### 1. {dimension.title}
{definition}

### 2. Scoring Rubric (1-7)
{dimension.rubric}

### 3. Critical Rules
{rules}

## PART 3: OUTPUT REQUIREMENT
Please output strictly valid JSON exactly as follows:
{{
  "{dimension.output_key}": {{
    "score": 1,
    "reason": "{reason_hint}"
  }}
}}
"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("API response has no choices")
    message = choices[0].get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API response has empty assistant content")
    return content.strip()


def parse_evaluation(content: str, dimension_name: str) -> dict[str, Any]:
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError(f"Judge output is not JSON: {content[:300]}")
        parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Judge output is not a JSON object")

    output_key = DIMENSIONS[dimension_name].output_key
    evaluation = parsed.get(output_key)
    if not isinstance(evaluation, dict):
        raise ValueError(f"Judge output has no {output_key!r} object")
    score = evaluation.get("score")
    if isinstance(score, str) and score.strip().isdigit():
        score = int(score.strip())
    if not isinstance(score, int) or isinstance(score, bool) or not 1 <= score <= 7:
        raise ValueError(f"Invalid {output_key} score: {score!r}")
    reason = evaluation.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(f"Invalid {output_key} reason")
    return {"score": score, "reason": reason.strip()}


def build_request_body(
    *,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None,
    use_response_format: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if use_response_format:
        body["response_format"] = {"type": "json_object"}
    return body


def call_judge(
    *,
    base_url: str,
    api_key: str,
    model: str,
    entry: dict[str, Any],
    record_index: int,
    candidate_field: str,
    dimension_name: str,
    input_path: Path,
    source_field: str,
    reference_field: str,
    csi_field: str,
    source_lang: str,
    target_lang: str,
    max_tokens: int | None,
    timeout: float,
    use_response_format: bool,
    attempt: int,
) -> dict[str, Any]:
    messages = build_messages(
        entry,
        candidate_field,
        dimension_name,
        source_field=source_field,
        reference_field=reference_field,
        csi_field=csi_field,
        source_lang=source_lang,
        target_lang=target_lang,
    )
    body = build_request_body(
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        use_response_format=use_response_format,
    )
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "canmt-translation-judge/1.0",
        },
        method="POST",
    )

    started_at = time.monotonic()
    payload: dict[str, Any] = {}
    success = False
    error: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("API response is not a JSON object")
        payload = parsed
        result = parse_evaluation(
            extract_message_content(payload), dimension_name
        )
        success = True
        return result
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:4000]
        try:
            parsed_error = json.loads(detail)
            payload = (
                parsed_error
                if isinstance(parsed_error, dict)
                else {"error_body": parsed_error}
            )
        except json.JSONDecodeError:
            payload = {"error_body": detail}
        error = f"APIHTTPError: HTTP {exc.code}: {detail}"
        raise APIHTTPError(exc.code, detail) from exc
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        log_call(
            model=model,
            request_data=body,
            response_data=payload,
            user="canmt_translation_evaluation",
            duration_ms=(time.monotonic() - started_at) * 1000,
            success=success,
            error=error,
            metadata={
                "record_index": record_index,
                "candidate_field": candidate_field,
                "dimension": dimension_name,
                "input_file": str(input_path),
                "source_field": source_field,
                "reference_field": reference_field,
                "csi_field": csi_field,
                "source_lang": source_lang,
                "target_lang": target_lang,
                "prompt_version": PROMPT_VERSION,
                "attempt": attempt,
            },
        )


def is_retryable(exc: Exception) -> bool:
    if isinstance(exc, APIHTTPError):
        return exc.status in {408, 409, 429} or 500 <= exc.status < 600
    return isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            socket.timeout,
            http.client.HTTPException,
            urllib.error.URLError,
            json.JSONDecodeError,
            ValueError,
        ),
    )


def judge_with_retries(
    *, retries: int, retry_delay: float, **request_kwargs: Any
) -> dict[str, Any]:
    total_attempts = retries + 1
    for attempt in range(1, total_attempts + 1):
        try:
            return call_judge(attempt=attempt, **request_kwargs)
        except Exception as exc:
            if attempt >= total_attempts or not is_retryable(exc):
                raise
            delay = retry_delay * (2 ** (attempt - 1))
            tqdm.write(
                f"Record {request_kwargs['record_index']} "
                f"{request_kwargs['candidate_field']} "
                f"{request_kwargs['dimension_name']} attempt {attempt} failed "
                f"({type(exc).__name__}); retrying in {delay:.1f}s"
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def atomic_write_json(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def get_saved_evaluation(
    entry: dict[str, Any], candidate: str, dimension_name: str
) -> dict[str, Any] | None:
    container = entry.get(RESULT_FIELD)
    if not isinstance(container, dict):
        return None
    candidate_results = container.get(candidate)
    if not isinstance(candidate_results, dict):
        return None
    value = candidate_results.get(DIMENSIONS[dimension_name].output_key)
    return value if isinstance(value, dict) else None


def evaluation_is_complete(
    entry: dict[str, Any], candidate: str, dimension_name: str, model: str
) -> bool:
    value = get_saved_evaluation(entry, candidate, dimension_name)
    if not value:
        return False
    score = value.get("score")
    return (
        isinstance(score, int)
        and not isinstance(score, bool)
        and 1 <= score <= 7
        and isinstance(value.get("reason"), str)
        and bool(value["reason"].strip())
        and value.get("judge_model") == model
        and value.get("prompt_version") == PROMPT_VERSION
    )


def store_evaluation(
    entry: dict[str, Any],
    candidate: str,
    dimension_name: str,
    result: dict[str, Any],
    model: str,
) -> None:
    container = entry.setdefault(RESULT_FIELD, {})
    candidate_results = container.setdefault(candidate, {})
    candidate_results[DIMENSIONS[dimension_name].output_key] = {
        "score": result["score"],
        "reason": result["reason"],
        "judge_model": model,
        "prompt_version": PROMPT_VERSION,
    }


def build_summary(
    data: list[dict[str, Any]],
    *,
    model: str,
    candidates: list[str],
    dimensions: list[str],
    source_field: str,
    reference_field: str,
    csi_field: str,
    source_lang: str,
    target_lang: str,
) -> dict[str, Any]:
    candidate_summaries: dict[str, Any] = {}
    for candidate in candidates:
        dimension_summaries: dict[str, Any] = {}
        all_scores: list[int] = []
        dimension_means: list[float] = []
        for dimension_name in dimensions:
            scores = [
                value["score"]
                for entry in data
                if (
                    value := get_saved_evaluation(entry, candidate, dimension_name)
                )
                and evaluation_is_complete(entry, candidate, dimension_name, model)
            ]
            all_scores.extend(scores)
            score_mean = sum(scores) / len(scores) if scores else None
            if score_mean is not None:
                dimension_means.append(score_mean)
            dimension_summaries[DIMENSIONS[dimension_name].output_key] = {
                "completed": len(scores),
                "pending": len(data) - len(scores),
                "score_mean": score_mean,
            }
        candidate_summaries[candidate] = {
            "dimensions": dimension_summaries,
            "macro_score_mean": (
                sum(dimension_means) / len(dimension_means)
                if dimension_means
                else None
            ),
            "completed_evaluations": len(all_scores),
            "pending_evaluations": len(data) * len(dimensions) - len(all_scores),
        }
    return {
        "metric": "CanMT",
        "judge_model": model,
        "prompt_version": PROMPT_VERSION,
        "source_field": source_field,
        "reference_field": reference_field,
        "csi_field": csi_field,
        "source_language": source_lang,
        "target_language": target_lang,
        "records": len(data),
        "dimensions": [DIMENSIONS[name].output_key for name in dimensions],
        "candidates": candidate_summaries,
    }


def save_results(
    data: list[dict[str, Any]],
    output_path: Path,
    summary_path: Path,
    args: argparse.Namespace,
) -> None:
    atomic_write_json(data, output_path)
    atomic_write_json(
        build_summary(
            data,
            model=args.model,
            candidates=args.candidates,
            dimensions=args.dimensions,
            source_field=args.source_field,
            reference_field=args.reference_field,
            csi_field=args.csi_field,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
        ),
        summary_path,
    )


def main() -> int:
    args = parse_args()
    validate_args(args)
    input_path = args.input.expanduser().resolve()
    output_path, summary_path = result_paths(args, input_path)
    log_dir = PROJECT_ROOT / "api_logs"
    set_log_dir(str(log_dir))

    data = load_working_data(
        input_path,
        output_path,
        source_field=args.source_field,
        reference_field=args.reference_field,
        csi_field=args.csi_field,
        candidates=args.candidates,
        dimensions=args.dimensions,
    )
    pending = [
        (index, candidate, dimension_name)
        for index, entry in enumerate(data)
        for candidate in args.candidates
        for dimension_name in args.dimensions
        if args.overwrite
        or not evaluation_is_complete(
            entry, candidate, dimension_name, args.model
        )
    ]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Summary: {summary_path}")
    print(f"Judge model: {args.model}")
    print(f"Source field: {args.source_field}")
    print(f"Reference field: {args.reference_field}")
    print(f"CSI field: {args.csi_field}")
    print(f"Candidates: {', '.join(args.candidates)}")
    print(
        "Dimensions: "
        + ", ".join(DIMENSIONS[name].output_key for name in args.dimensions)
    )
    print(f"Concurrent workers: {args.workers}")
    print(f"API logs: {log_dir}")
    print(f"Records: {len(data)}; pending API evaluations: {len(pending)}")

    if not pending:
        save_results(data, output_path, summary_path, args)
        print("Nothing to do: all requested CanMT evaluations are complete.")
        return 0

    if args.dry_run:
        index, candidate, dimension_name = pending[0]
        preview = build_request_body(
            model=args.model,
            messages=build_messages(
                data[index],
                candidate,
                dimension_name,
                source_field=args.source_field,
                reference_field=args.reference_field,
                csi_field=args.csi_field,
                source_lang=args.source_lang,
                target_lang=args.target_lang,
            ),
            max_tokens=args.max_tokens,
            use_response_format=not args.no_response_format,
        )
        print(
            f"Dry run task: record={index}, candidate={candidate}, "
            f"dimension={dimension_name}"
        )
        print(json.dumps(preview, ensure_ascii=False, indent=2))
        return 0

    api_key = os.getenv(args.api_key_env)
    if not api_key:
        print(
            f"Error: environment variable {args.api_key_env} is not set.",
            file=sys.stderr,
        )
        return 2

    successes_since_save = 0
    failures: list[tuple[int, str, str, str]] = []
    next_pending = 0
    last_submission: float | None = None
    future_to_task: dict[
        concurrent.futures.Future[dict[str, Any]], tuple[int, str, str]
    ] = {}
    progress = tqdm(total=len(pending), desc="CanMT scoring", unit="evaluation")

    def submit_next(executor: concurrent.futures.ThreadPoolExecutor) -> None:
        nonlocal next_pending, last_submission
        if args.request_delay and last_submission is not None:
            remaining = args.request_delay - (time.monotonic() - last_submission)
            if remaining > 0:
                time.sleep(remaining)
        index, candidate, dimension_name = pending[next_pending]
        future = executor.submit(
            judge_with_retries,
            retries=args.retries,
            retry_delay=args.retry_delay,
            base_url=args.base_url,
            api_key=api_key,
            model=args.model,
            entry=data[index],
            record_index=index,
            candidate_field=candidate,
            dimension_name=dimension_name,
            input_path=input_path,
            source_field=args.source_field,
            reference_field=args.reference_field,
            csi_field=args.csi_field,
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            use_response_format=not args.no_response_format,
        )
        future_to_task[future] = (index, candidate, dimension_name)
        next_pending += 1
        last_submission = time.monotonic()

    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers, thread_name_prefix="canmt-judge"
        ) as executor:
            while next_pending < len(pending) and len(future_to_task) < args.workers:
                submit_next(executor)

            while future_to_task:
                done, _ = concurrent.futures.wait(
                    future_to_task,
                    return_when=concurrent.futures.FIRST_COMPLETED,
                )
                for future in done:
                    index, candidate, dimension_name = future_to_task.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        message = f"{type(exc).__name__}: {exc}"
                        failures.append((index, candidate, dimension_name, message))
                        tqdm.write(
                            f"Record {index} {candidate} {dimension_name} "
                            f"failed: {message}"
                        )
                    else:
                        store_evaluation(
                            data[index],
                            candidate,
                            dimension_name,
                            result,
                            args.model,
                        )
                        successes_since_save += 1
                    progress.update(1)

                    if successes_since_save >= args.checkpoint_every:
                        save_results(data, output_path, summary_path, args)
                        successes_since_save = 0

                    if next_pending < len(pending):
                        submit_next(executor)
    except KeyboardInterrupt:
        print("\nInterrupted; saving completed evaluations...", file=sys.stderr)
        for future in future_to_task:
            future.cancel()
        save_results(data, output_path, summary_path, args)
        return 130
    finally:
        progress.close()

    save_results(data, output_path, summary_path, args)
    summary = build_summary(
        data,
        model=args.model,
        candidates=args.candidates,
        dimensions=args.dimensions,
        source_field=args.source_field,
        reference_field=args.reference_field,
        csi_field=args.csi_field,
        source_lang=args.source_lang,
        target_lang=args.target_lang,
    )
    print(f"Saved results: {output_path}")
    print(f"Saved summary: {summary_path}")
    for candidate, candidate_summary in summary["candidates"].items():
        print(f"{candidate}:")
        for dimension, dimension_summary in candidate_summary["dimensions"].items():
            mean = dimension_summary["score_mean"]
            rendered_mean = f"{mean:.6f}" if mean is not None else "N/A"
            print(
                f"  {dimension}: mean={rendered_mean}, "
                f"completed={dimension_summary['completed']}, "
                f"pending={dimension_summary['pending']}"
            )
    if failures:
        print(
            f"Completed with {len(failures)} failed evaluation(s); "
            "rerun the same command to resume them.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

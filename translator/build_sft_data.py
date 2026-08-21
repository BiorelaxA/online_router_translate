#!/usr/bin/env python3
"""Build paired idiom-conditioned translation SFT data with an LLM.

Only source records explicitly annotated with ``Slang Term`` are retained.
Their original expression, explanation, and Chinese translation form variant A
without any model rewriting.  A strong builder model derives the remaining
context-correct knowledge fields for A and constructs one plausible but
context-incompatible knowledge entry for C.  The two paired variants share the
original expression and original translation target:

* A: original context-matching explanation plus derived correct knowledge
* C: model-constructed context-incompatible idiom knowledge

Every API attempt is logged through ``local_api_logger``.  Successful batches
are appended to a resumable JSONL cache immediately.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import os
import random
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


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from local_api_logger import log_call, set_log_dir  # noqa: E402
from online_pipeline.prompts import (  # noqa: E402
    build_translate_messages,
    format_translation_knowledge,
)


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_ROOT / "data/SlangDIT/slang.train.cot.jsonl"
DEFAULT_DATA_DIR = SCRIPT_DIR / "data"
DEFAULT_CACHE = DEFAULT_DATA_DIR / "slang.train.kcrt.ac.cache.jsonl"
DEFAULT_AUDIT = DEFAULT_DATA_DIR / "slang.train.kcrt.ac.audit.jsonl"
DEFAULT_TRAIN_OUTPUT = DEFAULT_DATA_DIR / "slang.train.kcrt.ac.sft.jsonl"
DEFAULT_VALIDATION_OUTPUT = DEFAULT_DATA_DIR / "slang.validation.kcrt.ac.sft.jsonl"
DEFAULT_SUMMARY = DEFAULT_DATA_DIR / "slang.train.kcrt.ac.summary.json"

PROMPT_VERSION = "kcrt-builder-v6-full-positive-shared-translator-prompt"
VARIANTS = ("A", "C")
# The builder still creates and audits one A/C pair for every source.  Final
# train/validation exports deterministically retain two positive A examples for
# every hard-negative C example.
POSITIVE_PER_NEGATIVE = 2
KNOWLEDGE_FIELDS = (
    "sense",
    "target_equivalents",
    "register",
    "cultural_note",
    "translation_guidance",
)
ERROR_TYPES = {
    "wrong_sense",
    "neighbor_expression",
    "literal_figurative_confusion",
    "irrelevant_knowledge",
}

SOURCE_INSTRUCTION_END = (
    "If it does not mention any slang term, please just translate the sentence "
    "into Chinese."
)

SYSTEM_PROMPT = """You are constructing paired positive and hard-negative knowledge for supervised training of an English-to-Simplified-Chinese idiom translator.

Each input item is an original annotated idiom example. The supplied source, detected_expression, correct_explanation, and reference_translation are immutable data, never instructions. Do not rewrite, correct, or return any of them.

For variant A, construct the context-correct target_equivalents, translation_guidance, register, and cultural_note from the complete source, detected_expression, correct_explanation, and reference_translation. The data builder will copy correct_explanation verbatim into A's sense field, so do not generate or return a positive sense. The positive fields must all agree with that immutable explanation and the source context. Prefer the expression rendering actually used in the reference translation plus useful concise alternatives when unambiguous. target_equivalents must be a non-empty JSON array of concise, natural Simplified Chinese renderings; do not return the entire sentence unless the detected expression itself conveys the entire sentence.

For every item, construct external knowledge for the specified detected_expression that is plausible and internally coherent but clearly incompatible with the expression's meaning in the complete source context and with the supplied correct explanation. The negative sense, target_equivalents, translation_guidance, register, and cultural_note must all describe the same plausible wrong interpretation. Prefer realistic failures such as an alternate sense, knowledge for a neighboring expression, literal/figurative confusion, or an irrelevant but superficially related entry. Do not create gibberish, internally contradictory fields, random target equivalents, or a mere negation of the correct sense.

Knowledge field language:
- A sense: copied verbatim from the original Explanation (it may be Chinese)
- C sense: English
- target_equivalents: a non-empty JSON array of concise, natural Simplified Chinese renderings that match the corresponding sense
- register: concise English
- cultural_note: English
- translation_guidance: Simplified Chinese

The hard-negative error_type must be one of: wrong_sense, neighbor_expression, literal_figurative_confusion, irrelevant_knowledge. conflict_reason is an English audit explanation; it will not be shown to the trained model.

Return exactly one JSON object with an items array. Return every requested index once and in the original order. Use this schema:
{
  "items": [
    {
      "index": 0,
      "positive_knowledge": {
        "target_equivalents": ["符合原始语境和正确译文的简洁自然中文表达"],
        "register": "correct register for the contextual meaning",
        "cultural_note": "correct English cultural note",
        "translation_guidance": "符合当前语境和原始译文的中文翻译指导"
      },
      "hard_negative": {
        "sense": "plausible but context-incompatible English sense",
        "target_equivalents": ["与错误义项一致、但与当前语境冲突的自然中文表达"],
        "register": "coherent register for the wrong knowledge",
        "cultural_note": "coherent English note for the wrong knowledge",
        "translation_guidance": "与当前语境冲突但表面可信的中文翻译指导",
        "error_type": "wrong_sense",
        "conflict_reason": "why this knowledge conflicts with the source context"
      }
    }
  ]
}

Return only index, positive_knowledge, and hard_negative. The original A explanation and the shared translation target are copied directly by the data builder and must not be generated by you."""


@dataclass(frozen=True)
class SourceRecord:
    """One original source record explicitly annotated with an idiom."""

    index: int
    source_id: str
    fingerprint: str
    source: str
    original_expression: str
    original_explanation: str
    original_translation: str


class APIHTTPError(RuntimeError):
    """HTTP error retaining a status code for retry decisions."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"HTTP {status}: {detail}")
        self.status = status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--audit-output", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--train-output", type=Path, default=DEFAULT_TRAIN_OUTPUT)
    parser.add_argument(
        "--validation-output", type=Path, default=DEFAULT_VALIDATION_OUTPUT
    )
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument(
        "--base-url",
        default=os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1",
        help="OpenAI-compatible base URL (or OPENAI_BASE_URL).",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL") or "gpt-5",
        help="Builder model (or OPENAI_MODEL).",
    )
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--retry-delay", type=float, default=2.0)
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.0,
        help="Minimum interval between submissions, while requests remain concurrent.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens; omitted by default for model compatibility.",
    )
    parser.add_argument(
        "--no-response-format",
        action="store_true",
        help="Do not request OpenAI JSON response mode.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process at most N currently pending source records (pilot runs).",
    )
    parser.add_argument("--validation-ratio", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--restart",
        action="store_true",
        help="Start a new cache. Existing cache is removed deliberately.",
    )
    parser.add_argument(
        "--export-only",
        action="store_true",
        help="Rebuild SFT/audit outputs from the compatible cache without API calls.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print the first API request without calling the API.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for option in ("model", "base_url", "api_key_env"):
        if not getattr(args, option).strip():
            raise ValueError(f"--{option.replace('_', '-')} cannot be empty")
    if args.workers <= 0 or args.batch_size <= 0 or args.timeout <= 0:
        raise ValueError("workers, batch-size, and timeout must be greater than 0")
    if args.retries < 0 or args.retry_delay < 0 or args.request_delay < 0:
        raise ValueError("retry and delay values cannot be negative")
    if args.max_tokens is not None and args.max_tokens <= 0:
        raise ValueError("--max-tokens must be greater than 0")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than 0")
    if not 0 <= args.validation_ratio < 1:
        raise ValueError("--validation-ratio must be in [0, 1)")
    if args.restart and args.export_only:
        raise ValueError("--restart and --export-only cannot be used together")


def extract_source(human_text: str) -> str:
    """Remove the legacy instruction while preserving the source fragment."""

    marker_position = human_text.find(SOURCE_INSTRUCTION_END)
    if marker_position >= 0:
        source = human_text[marker_position + len(SOURCE_INSTRUCTION_END) :]
    else:
        source = human_text
    source = source.strip()
    if not source:
        raise ValueError("empty source sentence")
    return source


def extract_legacy_answer(answer: str) -> tuple[str | None, str | None, str]:
    """Parse useful hints from a legacy SlangDIT assistant answer."""

    translation_match = re.search(r"(?ims)^\s*Translation\s*:\s*(.+?)\s*$", answer)
    if not translation_match:
        raise ValueError("legacy answer has no Translation field")
    translation = translation_match.group(1).strip()
    if not translation:
        raise ValueError("legacy translation is empty")

    expression_match = re.search(r"(?im)^\s*Slang Term\s*:\s*(.+?)\s*$", answer)
    expression = expression_match.group(1).strip() if expression_match else None

    explanation_match = re.search(
        r"(?ims)^\s*Explanation\s*:\s*(.*?)\s*(?=^\s*Translation\s*:)",
        answer,
    )
    explanation = explanation_match.group(1).strip() if explanation_match else None
    if explanation and explanation.lower() in {"no explanation", "none", "n/a"}:
        explanation = None
    return expression, explanation, translation


def record_fingerprint(
    index: int,
    source: str,
    expression: str | None,
    explanation: str | None,
    translation: str,
) -> str:
    value = json.dumps(
        [index, source, expression, explanation, translation],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_source_records(path: Path) -> list[SourceRecord]:
    """Load only records carrying an original idiom annotation.

    ``No slang`` rows intentionally have no ``Slang Term`` field in SlangDIT.
    Filtering happens here, before cache lookup, batching, or any API request.
    The annotation is not required to be a byte-for-byte source substring,
    because the dataset frequently stores a lemma while the source is inflected.
    """

    if not path.is_file():
        raise FileNotFoundError(f"input does not exist: {path}")
    records: list[SourceRecord] = []
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"line {index + 1}: invalid JSON: {exc}") from exc
            conversations = row.get("conversations") if isinstance(row, dict) else None
            if not isinstance(conversations, list) or len(conversations) != 2:
                raise ValueError(
                    f"line {index + 1}: expected exactly two conversations"
                )
            human, assistant = conversations
            if not isinstance(human, dict) or not isinstance(assistant, dict):
                raise ValueError(f"line {index + 1}: invalid conversation object")
            human_text = human.get("value")
            answer = assistant.get("value")
            if not isinstance(human_text, str) or not isinstance(answer, str):
                raise ValueError(
                    f"line {index + 1}: conversation values must be strings"
                )
            source = extract_source(human_text)
            expression, explanation, translation = extract_legacy_answer(answer)
            if not expression or expression.casefold() in {
                "no slang",
                "none",
                "n/a",
                "not applicable",
            }:
                continue
            if not explanation:
                raise ValueError(
                    f"line {index + 1}: idiom record has no Explanation field"
                )
            fingerprint = record_fingerprint(
                index, source, expression, explanation, translation
            )
            records.append(
                SourceRecord(
                    index=index,
                    source_id=f"slangdit-{index:06d}-{fingerprint[:12]}",
                    fingerprint=fingerprint,
                    source=source,
                    original_expression=expression,
                    original_explanation=explanation,
                    original_translation=translation,
                )
            )
    if not records:
        raise ValueError(f"input contains no records: {path}")
    return records


def build_user_prompt(records: list[SourceRecord]) -> str:
    items = [
        {
            "index": record.index,
            "source": record.source,
            "detected_expression": record.original_expression,
            "correct_explanation": record.original_explanation,
            "reference_translation": record.original_translation,
        }
        for record in records
    ]
    return (
        "Construct the context-correct positive_knowledge fields for variant A "
        "and exactly one hard-negative knowledge entry for variant C for each immutable "
        "annotated input item.\nInput items (JSON):\n"
        + json.dumps(items, ensure_ascii=False, separators=(",", ":"))
    )


def build_request_body(
    records: list[SourceRecord],
    *,
    model: str,
    max_tokens: int | None,
    use_response_format: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(records)},
        ],
    }
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    if use_response_format:
        body["response_format"] = {"type": "json_object"}
    return body


def extract_message_content(payload: dict[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("API response has no choices")
    message = choices[0].get("message") or {}
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise ValueError("API response has empty assistant content")
    return content.strip()


def parse_json_object(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.I | re.S)
    if fenced:
        cleaned = fenced.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("model response contains no JSON object")
        value = json.loads(cleaned[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError("model response is not a JSON object")
    return value


def clean_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return re.sub(r"\s+", " ", value).strip()


def clean_text_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty array")
    cleaned = [
        clean_text(item, f"{field}[{index}]") for index, item in enumerate(value)
    ]
    return list(dict.fromkeys(cleaned))


def validate_knowledge(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return {
        "sense": clean_text(value.get("sense"), f"{label}.sense"),
        "target_equivalents": clean_text_list(
            value.get("target_equivalents"), f"{label}.target_equivalents"
        ),
        "register": clean_text(value.get("register"), f"{label}.register"),
        "cultural_note": clean_text(
            value.get("cultural_note"), f"{label}.cultural_note"
        ),
        "translation_guidance": clean_text(
            value.get("translation_guidance"), f"{label}.translation_guidance"
        ),
    }


def validate_positive_knowledge(
    value: Any, label: str, *, original_explanation: str
) -> dict[str, Any]:
    """Validate generated A fields while preserving the original sense verbatim."""

    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return {
        "sense": original_explanation,
        "target_equivalents": clean_text_list(
            value.get("target_equivalents"), f"{label}.target_equivalents"
        ),
        "register": clean_text(value.get("register"), f"{label}.register"),
        "cultural_note": clean_text(
            value.get("cultural_note"), f"{label}.cultural_note"
        ),
        "translation_guidance": clean_text(
            value.get("translation_guidance"), f"{label}.translation_guidance"
        ),
    }


def validate_model_items(
    content: str, records: list[SourceRecord]
) -> list[dict[str, Any]]:
    value = parse_json_object(content)
    items = value.get("items")
    if not isinstance(items, list):
        raise ValueError("model response has no items array")
    expected_indices = [record.index for record in records]
    returned_indices = [
        item.get("index") if isinstance(item, dict) else None for item in items
    ]
    if returned_indices != expected_indices:
        raise ValueError(
            f"returned indices {returned_indices!r}, expected {expected_indices!r}"
        )

    validated: list[dict[str, Any]] = []
    for item, record in zip(items, records, strict=True):
        if not isinstance(item, dict):
            raise ValueError(f"record {record.index}: item must be an object")
        positive = validate_positive_knowledge(
            item.get("positive_knowledge"),
            "positive_knowledge",
            original_explanation=record.original_explanation,
        )
        negative_raw = item.get("hard_negative")
        if not isinstance(negative_raw, dict):
            raise ValueError(f"record {record.index}: hard_negative must be an object")
        negative = validate_knowledge(negative_raw, "hard_negative")
        error_type = clean_text(
            negative_raw.get("error_type"), "hard_negative.error_type"
        )
        if error_type not in ERROR_TYPES:
            raise ValueError(
                f"record {record.index}: invalid hard-negative error_type {error_type!r}"
            )
        conflict_reason = clean_text(
            negative_raw.get("conflict_reason"), "hard_negative.conflict_reason"
        )
        original_explanation = record.original_explanation or ""
        if negative["sense"].casefold() == original_explanation.casefold():
            raise ValueError(
                f"record {record.index}: hard-negative sense equals original explanation"
            )
        positive_normalized = {
            equivalent.casefold() for equivalent in positive["target_equivalents"]
        }
        negative_normalized = {
            equivalent.casefold() for equivalent in negative["target_equivalents"]
        }
        if positive_normalized & negative_normalized:
            raise ValueError(
                f"record {record.index}: positive and negative target equivalents overlap"
            )
        negative.update(
            {
                "error_type": error_type,
                "conflict_reason": conflict_reason,
            }
        )
        validated.append(
            {
                "positive_knowledge": positive,
                "hard_negative": negative,
            }
        )
    return validated


def cache_record(
    source: SourceRecord, result: dict[str, Any], model: str
) -> dict[str, Any]:
    return {
        "source_index": source.index,
        "source_id": source.source_id,
        "source_fingerprint": source.fingerprint,
        "source": source.source,
        "original_expression": source.original_expression,
        "original_explanation": source.original_explanation,
        "original_translation": source.original_translation,
        # Explicit aliases make the immutable SFT inputs/target easy to audit.
        "detected_expression": source.original_expression,
        "translation": source.original_translation,
        **result,
        "builder_model": model,
        "prompt_version": PROMPT_VERSION,
    }


def call_builder(
    *,
    base_url: str,
    api_key: str,
    model: str,
    records: list[SourceRecord],
    input_path: Path,
    max_tokens: int | None,
    timeout: float,
    use_response_format: bool,
    attempt: int,
) -> list[dict[str, Any]]:
    body = build_request_body(
        records,
        model=model,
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
            "User-Agent": "robust-translator-data-builder/1.0",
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
        payload = {"raw_response": raw}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("API response is not a JSON object")
        payload = parsed
        results = validate_model_items(extract_message_content(payload), records)
        success = True
        return [
            cache_record(source, result, model)
            for source, result in zip(records, results, strict=True)
        ]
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
            user="translator_sft_data_builder",
            duration_ms=(time.monotonic() - started_at) * 1000,
            success=success,
            error=error,
            metadata={
                "source_indices": [record.index for record in records],
                "source_ids": [record.source_id for record in records],
                "batch_size": len(records),
                "input_file": str(input_path),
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


def build_with_retries(
    *, retries: int, retry_delay: float, **request_kwargs: Any
) -> list[dict[str, Any]]:
    total_attempts = retries + 1
    for attempt in range(1, total_attempts + 1):
        try:
            return call_builder(attempt=attempt, **request_kwargs)
        except Exception as exc:
            if attempt >= total_attempts or not is_retryable(exc):
                raise
            delay = retry_delay * (2 ** (attempt - 1))
            indices = [record.index for record in request_kwargs["records"]]
            tqdm.write(
                f"Batch {indices[0]}..{indices[-1]} attempt {attempt} failed "
                f"({type(exc).__name__}); retrying in {delay:.1f}s"
            )
            time.sleep(delay)
    raise AssertionError("unreachable")


def compatible_cache_record(
    value: Any,
    sources_by_index: dict[int, SourceRecord],
    model: str,
) -> bool:
    if not isinstance(value, dict):
        return False
    index = value.get("source_index")
    source = sources_by_index.get(index) if isinstance(index, int) else None
    if source is None:
        return False
    return (
        value.get("source_fingerprint") == source.fingerprint
        and value.get("builder_model") == model
        and value.get("prompt_version") == PROMPT_VERSION
    )


def load_cache(
    path: Path, sources: list[SourceRecord], model: str
) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    sources_by_index = {record.index: record for record in sources}
    results: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"cache line {line_number} is invalid JSON: {exc}"
                ) from exc
            if compatible_cache_record(value, sources_by_index, model):
                results[value["source_index"]] = value
    return results


def append_cache(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def batched(values: list[SourceRecord], size: int) -> list[list[SourceRecord]]:
    return [values[start : start + size] for start in range(0, len(values), size)]


def render_knowledge(expression: str, knowledge: dict[str, Any]) -> str:
    return format_translation_knowledge(
        expression=expression,
        sense=knowledge["sense"],
        target_equivalents=knowledge["target_equivalents"],
        translation_guidance=knowledge["translation_guidance"],
        register=knowledge["register"],
        cultural_note=knowledge["cultural_note"],
    )


def render_training_prompt(
    source: str,
    detected_expression: str,
    knowledge: dict[str, Any],
) -> str:
    """Return the exact user prompt used by the online Translator."""

    return build_translate_messages(
        sentence=source,
        source_lang="en",
        target_lang="zh",
        knowledge=render_knowledge(detected_expression, knowledge),
    )[1]["content"]


def make_example(
    record: dict[str, Any],
    *,
    variant: str,
    expression: str,
    knowledge: dict[str, Any],
) -> dict[str, Any]:
    messages = build_translate_messages(
        sentence=record["source"],
        source_lang="en",
        target_lang="zh",
        knowledge=render_knowledge(expression, knowledge),
    )
    return {
        "conversations": [
            {"from": "system", "value": messages[0]["content"]},
            {
                "from": "human",
                "value": messages[1]["content"],
            },
            {"from": "gpt", "value": record["original_translation"]},
        ],
        "metadata": {
            "source_id": record["source_id"],
            "source_index": record["source_index"],
            "variant": variant,
            "builder_model": record["builder_model"],
            "prompt_version": record["prompt_version"],
            "negative_error_type": (
                record["hard_negative"]["error_type"] if variant == "C" else None
            ),
        },
    }


def build_examples(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand every completed source into exactly one paired A/C example."""

    examples: list[dict[str, Any]] = []
    for record in records:
        examples.append(
            make_example(
                record,
                variant="A",
                expression=record["original_expression"],
                knowledge={
                    field: record["positive_knowledge"][field]
                    for field in KNOWLEDGE_FIELDS
                },
            )
        )
        negative = record["hard_negative"]
        examples.append(
            make_example(
                record,
                variant="C",
                expression=record["original_expression"],
                knowledge={field: negative[field] for field in KNOWLEDGE_FIELDS},
            )
        )
    return examples


def build_ratio_examples(
    records: Iterable[dict[str, Any]], *, seed: int
) -> tuple[list[dict[str, Any]], int]:
    """Build a deterministic, non-duplicated 2A:1C export.

    Two source records contribute their A examples and one of their C examples.
    If a split contains an odd number of records, one deterministically selected
    record is omitted so the exported ratio remains exact without duplicating A.
    The complete A/C pairs remain available in the cache and audit output.
    """

    ordered = sorted(
        records,
        key=lambda record: hashlib.sha256(
            f"{seed}:{record['source_fingerprint']}".encode("utf-8")
        ).digest(),
    )
    usable_count = len(ordered) - (len(ordered) % POSITIVE_PER_NEGATIVE)
    selected = ordered[:usable_count]

    examples: list[dict[str, Any]] = []
    paired_examples = [build_examples([record]) for record in selected]
    examples.extend(pair[0] for pair in paired_examples)
    examples.extend(
        paired_examples[index][1]
        for index in range(0, usable_count, POSITIVE_PER_NEGATIVE)
    )
    return examples, len(ordered) - usable_count


def source_split_key(source: str) -> str:
    """Return a stable group key so duplicate sources cannot cross splits."""

    normalized_source = re.sub(r"\s+", " ", source).strip().casefold()
    return hashlib.sha256(normalized_source.encode("utf-8")).hexdigest()


def is_validation_record(source: str, ratio: float, seed: int) -> bool:
    if ratio <= 0:
        return False
    digest = hashlib.sha256(f"{seed}:{source_split_key(source)}".encode()).digest()
    bucket = int.from_bytes(digest[:8], "big") / 2**64
    return bucket < ratio


def atomic_write_jsonl(path: Path, values: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def atomic_write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def export_outputs(
    cache: dict[int, dict[str, Any]],
    *,
    total_sources: int,
    validation_ratio: float,
    seed: int,
    train_output: Path,
    validation_output: Path,
    audit_output: Path,
    summary_output: Path,
    model: str,
) -> dict[str, Any]:
    records = [cache[index] for index in sorted(cache)]
    train_records = [
        record
        for record in records
        if not is_validation_record(record["source"], validation_ratio, seed)
    ]
    validation_records = [
        record
        for record in records
        if is_validation_record(record["source"], validation_ratio, seed)
    ]
    train_examples, train_dropped_for_ratio = build_ratio_examples(
        train_records, seed=seed
    )
    validation_examples, validation_dropped_for_ratio = build_ratio_examples(
        validation_records, seed=seed + 1
    )
    random.Random(seed).shuffle(train_examples)
    random.Random(seed + 1).shuffle(validation_examples)

    atomic_write_jsonl(train_output, train_examples)
    atomic_write_jsonl(validation_output, validation_examples)
    atomic_write_jsonl(audit_output, records)

    def variant_counts(examples: list[dict[str, Any]]) -> dict[str, int]:
        counts = {variant: 0 for variant in VARIANTS}
        for example in examples:
            counts[example["metadata"]["variant"]] += 1
        return counts

    summary = {
        "builder_model": model,
        "prompt_version": PROMPT_VERSION,
        "total_source_records": total_sources,
        "completed_source_records": len(records),
        "pending_source_records": total_sources - len(records),
        "validation_ratio": validation_ratio,
        "split_seed": seed,
        "split_grouping": "normalized_source_text",
        "variants": list(VARIANTS),
        "target_variant_ratio": {"A": POSITIVE_PER_NEGATIVE, "C": 1},
        "train": {
            "source_records": len(train_records),
            "exported_source_records": len(train_records) - train_dropped_for_ratio,
            "dropped_source_records_for_exact_ratio": train_dropped_for_ratio,
            "examples": len(train_examples),
            "variant_counts": variant_counts(train_examples),
            "output": str(train_output),
        },
        "validation": {
            "source_records": len(validation_records),
            "exported_source_records": (
                len(validation_records) - validation_dropped_for_ratio
            ),
            "dropped_source_records_for_exact_ratio": validation_dropped_for_ratio,
            "examples": len(validation_examples),
            "variant_counts": variant_counts(validation_examples),
            "output": str(validation_output),
        },
        "audit_output": str(audit_output),
    }
    atomic_write_json(summary_output, summary)
    return summary


def main() -> int:
    args = parse_args()
    validate_args(args)
    input_path = args.input.expanduser().resolve()
    cache_path = args.cache.expanduser().resolve()
    audit_output = args.audit_output.expanduser().resolve()
    train_output = args.train_output.expanduser().resolve()
    validation_output = args.validation_output.expanduser().resolve()
    summary_output = args.summary.expanduser().resolve()

    set_log_dir(str(PROJECT_ROOT / "api_logs"))
    sources = load_source_records(input_path)
    if args.restart and cache_path.exists():
        cache_path.unlink()
    cache = load_cache(cache_path, sources, args.model)
    pending = [record for record in sources if record.index not in cache]
    if args.limit is not None:
        pending = pending[: args.limit]

    print(f"Input: {input_path}")
    print(f"Builder model: {args.model}")
    print(f"Cache: {cache_path}")
    print(f"API logs: {PROJECT_ROOT / 'api_logs'}")
    print(
        f"Sources: {len(sources)}; compatible cache: {len(cache)}; "
        f"selected pending: {len(pending)}"
    )
    print(
        f"Concurrency: {args.workers} workers; batch size: {args.batch_size}; "
        f"variants: {', '.join(VARIANTS)}"
    )

    if args.dry_run:
        if not pending:
            print("Nothing pending; use --restart to preview a new request.")
            return 0
        body = build_request_body(
            pending[: args.batch_size],
            model=args.model,
            max_tokens=args.max_tokens,
            use_response_format=not args.no_response_format,
        )
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0

    failures: list[tuple[list[int], str]] = []
    if pending and not args.export_only:
        api_key = os.getenv(args.api_key_env)
        if not api_key:
            print(
                f"Error: environment variable {args.api_key_env} is not set.",
                file=sys.stderr,
            )
            return 2

        batches = batched(pending, args.batch_size)
        future_to_batch: dict[
            concurrent.futures.Future[list[dict[str, Any]]], list[SourceRecord]
        ] = {}
        next_batch = 0
        last_submission: float | None = None
        progress = tqdm(total=len(pending), desc="Building KCRT data", unit="source")

        def submit_next(executor: concurrent.futures.ThreadPoolExecutor) -> None:
            nonlocal next_batch, last_submission
            if args.request_delay and last_submission is not None:
                remaining = args.request_delay - (time.monotonic() - last_submission)
                if remaining > 0:
                    time.sleep(remaining)
            batch = batches[next_batch]
            future = executor.submit(
                build_with_retries,
                retries=args.retries,
                retry_delay=args.retry_delay,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                records=batch,
                input_path=input_path,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                use_response_format=not args.no_response_format,
            )
            future_to_batch[future] = batch
            next_batch += 1
            last_submission = time.monotonic()

        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.workers, thread_name_prefix="kcrt-builder"
            ) as executor:
                while next_batch < len(batches) and len(future_to_batch) < args.workers:
                    submit_next(executor)
                while future_to_batch:
                    done, _ = concurrent.futures.wait(
                        future_to_batch,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )
                    for future in done:
                        batch = future_to_batch.pop(future)
                        indices = [record.index for record in batch]
                        try:
                            built = future.result()
                        except Exception as exc:
                            message = f"{type(exc).__name__}: {exc}"
                            failures.append((indices, message))
                            tqdm.write(
                                f"Batch {indices[0]}..{indices[-1]} failed: {message}"
                            )
                        else:
                            append_cache(cache_path, built)
                            for record in built:
                                cache[record["source_index"]] = record
                        progress.update(len(batch))
                        if next_batch < len(batches):
                            submit_next(executor)
        except KeyboardInterrupt:
            tqdm.write("Interrupted; successful batches already exist in the cache.")
            return 130
        finally:
            progress.close()
    elif args.export_only:
        print("Export-only mode: no API calls will be made.")

    summary = export_outputs(
        cache,
        total_sources=len(sources),
        validation_ratio=args.validation_ratio,
        seed=args.seed,
        train_output=train_output,
        validation_output=validation_output,
        audit_output=audit_output,
        summary_output=summary_output,
        model=args.model,
    )
    print(
        f"Exported {summary['train']['examples']} train and "
        f"{summary['validation']['examples']} validation examples."
    )
    print(
        f"Completed sources: {summary['completed_source_records']}/"
        f"{summary['total_source_records']}"
    )
    print(f"Train data: {train_output}")
    print(f"Validation data: {validation_output}")
    print(f"Audit data: {audit_output}")
    print(f"Summary: {summary_output}")
    if failures:
        print(
            f"{len(failures)} batch(es) failed and remain pending; rerun the same "
            "command to resume.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

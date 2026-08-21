from __future__ import annotations

import argparse
import json
import logging
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .llm import OpenAICompatibleChatModel
from .schemas import TranslationCandidate
from .services import Arbitrator


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description="Re-run only arbitration from saved online-pipeline candidates"
    )
    result.add_argument("--input", required=True, help="Existing pipeline result JSON list")
    result.add_argument("--output", required=True, help="Re-arbitrated output JSON list")
    result.add_argument("--source-lang", default="en")
    result.add_argument("--target-lang", default="zh")
    result.add_argument("--limit", type=int)
    result.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    result.add_argument("--llm-model", required=True, help="Model name exposed by the chat server")
    result.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", "EMPTY"))
    result.add_argument(
        "--arbitration-attempts",
        type=int,
        default=3,
        help="Attempts per item when the model response is invalid (default: 3)",
    )
    result.add_argument(
        "--resume",
        action="store_true",
        help="Resume from a valid prefix already present in --output",
    )
    return result


def _translation_candidates(entry: dict[str, Any]) -> list[TranslationCandidate]:
    raw_candidates = entry.get("translation_candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        raise ValueError("missing non-empty translation_candidates")

    saved_candidates: list[TranslationCandidate] = []
    for position, raw in enumerate(raw_candidates, 1):
        if not isinstance(raw, dict):
            raise ValueError(f"translation candidate {position} is not an object")
        candidate_id = str(raw.get("candidate_id", "")).strip()
        translation = str(raw.get("translation", "")).strip()
        if not candidate_id or not translation:
            raise ValueError(
                f"translation candidate {position} requires candidate_id and translation"
            )
        saved_candidates.append(
            TranslationCandidate(
                candidate_id=candidate_id,
                translation=translation,
                knowledge_id=_optional_string(raw.get("knowledge_id")),
                sense=_optional_string(raw.get("sense")),
                target_equivalents=_string_list(raw.get("target_equivalents")),
                translation_guidance=_optional_string(raw.get("translation_guidance")),
                register=_optional_string(raw.get("register")),
                cultural_note=_optional_string(raw.get("cultural_note")),
            )
        )

    if not any(candidate.candidate_id == "c0" for candidate in saved_candidates):
        raise ValueError("translation_candidates does not contain c0")

    direct_8b_value = entry.get("direct_8B")
    if not isinstance(direct_8b_value, str) or not direct_8b_value.strip():
        raise ValueError("missing a non-empty direct_8B translation")

    # Keep c0 in the saved record for reproducibility, but do not submit it to
    # arbitration. direct_8B takes its place beside the knowledge candidates.
    candidates = [
        # *saved_candidates,  # Previous behavior: included c0 in arbitration.
        TranslationCandidate(
            candidate_id="direct_8B", translation=direct_8b_value.strip()
        ),
        *[
            candidate
            for candidate in saved_candidates
            if candidate.candidate_id not in {"c0", "direct_8B"}
        ],
    ]
    return candidates


def _optional_string(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip() for item in value if isinstance(item, str) and item.strip()]


def _detector_reasoning(entry: dict[str, Any]) -> str:
    trace = entry.get("online_pipeline_trace")
    if isinstance(trace, dict):
        detection = trace.get("detection")
        if isinstance(detection, dict):
            reasoning = _optional_string(detection.get("reasoning"))
            if reasoning is not None:
                return reasoning

    # Older result files may only retain the original detector output here.
    return _optional_string(entry.get("dpo_eval_8B")) or ""


def rearbitrate_entry(
    entry: dict[str, Any],
    arbitrator: Arbitrator,
    source_lang: str,
    target_lang: str,
    *,
    attempts: int = 3,
) -> dict[str, Any]:
    if attempts < 1:
        raise ValueError("attempts must be at least 1")

    sentence = str(entry.get("sentence", "")).strip()
    if not sentence:
        raise ValueError("missing a non-empty sentence")
    candidates = _translation_candidates(entry)

    if len(candidates) == 1:
        only_candidate = candidates[0]
        decision = {
            "selected_candidate_id": only_candidate.candidate_id,
            "reason": "Only one saved translation candidate; arbitration was not required.",
            "final_translation": only_candidate.translation,
        }
    else:
        expressions = entry.get("detect_idiom", [])
        if not isinstance(expressions, list):
            expressions = []
        expression = ", ".join(str(value) for value in expressions if str(value).strip())

        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                decision = asdict(
                    arbitrator.select(
                        sentence,
                        expression,
                        source_lang,
                        target_lang,
                        candidates,
                        detector_reasoning=_detector_reasoning(entry),
                    )
                )
                break
            except Exception as exc:
                last_error = exc
                logging.warning("arbitration attempt %s/%s failed: %s", attempt, attempts, exc)
        else:
            assert last_error is not None
            raise last_error

    result = dict(entry)
    result["arbitration"] = decision
    result["final_translation"] = decision["final_translation"]
    # Keep the existing evaluation scripts compatible.
    result["cot_result"] = decision["final_translation"]
    return result


def _read_json_list(path: Path, label: str) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"{label} JSON must be a list of objects")
    return value


def _write_checkpoint(path: Path, value: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def _resume_prefix(
    input_data: list[dict[str, Any]], output_path: Path
) -> list[dict[str, Any]]:
    if not output_path.exists():
        return []
    output_data = _read_json_list(output_path, "resume output")
    if len(output_data) > len(input_data):
        raise ValueError("resume output is longer than the current input")
    for index, prior in enumerate(output_data):
        current = input_data[index]
        if (
            prior.get("sentence") != current.get("sentence")
            or prior.get("direct_8B") != current.get("direct_8B")
            or prior.get("translation_candidates") != current.get("translation_candidates")
        ):
            raise ValueError(f"resume output does not match input at item {index + 1}")
    return output_data


def main() -> None:
    args = parser().parse_args()
    if args.arbitration_attempts < 1:
        raise SystemExit("--arbitration-attempts must be at least 1")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    if input_path == output_path:
        raise SystemExit("--output must differ from --input so the saved candidates stay recoverable")

    try:
        data = _read_json_list(input_path, "input")
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc
    if args.limit is not None:
        data = data[: args.limit]

    try:
        output = _resume_prefix(data, output_path) if args.resume else []
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(str(exc)) from exc

    model = OpenAICompatibleChatModel(args.llm_base_url, args.llm_model, args.llm_api_key)
    arbitrator = Arbitrator(model)
    start = len(output)
    if start:
        logging.info("resuming after %s completed item(s)", start)

    for index in range(start, len(data)):
        logging.info("re-arbitrating %s/%s", index + 1, len(data))
        try:
            result = rearbitrate_entry(
                data[index],
                arbitrator,
                args.source_lang,
                args.target_lang,
                attempts=args.arbitration_attempts,
            )
        except Exception as exc:
            raise SystemExit(f"item {index + 1} failed: {exc}") from exc
        output.append(result)
        _write_checkpoint(output_path, output)

    # This also creates an empty output for an empty input.
    if not data:
        _write_checkpoint(output_path, output)
    logging.info("saved %s re-arbitrated item(s) to %s", len(output), output_path)


if __name__ == "__main__":
    main()

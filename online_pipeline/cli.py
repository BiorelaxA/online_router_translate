from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
import json
import logging
import os
from pathlib import Path
from typing import Any

from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from .llm import OpenAICompatibleChatModel
from .memory import Mem0KnowledgeMemory
from .pipeline import OnlineTranslationPipeline, PipelineConfig
from .services import Arbitrator, Detector, KnowledgeSynthesizer, TavilySearch, Translator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TAVILY_KEYS_FILE = PROJECT_ROOT / "tavily_mcp/tavily-proxy/keys.json"


def _parse_tavily_keys(value: str, source: str) -> list[str]:
    value = value.strip()
    if not value:
        return []
    if value.startswith("["):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{source} must be a JSON string array or a comma-separated list"
            ) from exc
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError(f"{source} must contain only API key strings")
        return [item.strip() for item in parsed if item.strip()]
    return [item.strip() for item in value.replace("\n", ",").split(",") if item.strip()]


def resolve_tavily_api_keys(
    cli_keys: list[str] | None,
    keys_file: str | None,
) -> list[str]:
    keys: list[str] = []
    for value in cli_keys or []:
        keys.extend(_parse_tavily_keys(value, "--tavily-api-key"))
    cli_configured = bool(keys)

    multi_env_keys: list[str] = []
    if not keys:
        multi_env_keys = _parse_tavily_keys(
            os.getenv("TAVILY_API_KEYS", ""), "TAVILY_API_KEYS"
        )
        keys.extend(multi_env_keys)
        if not keys:
            keys.extend(_parse_tavily_keys(os.getenv("TAVILY_API_KEY", ""), "TAVILY_API_KEY"))

    file_path: Path | None = Path(keys_file).expanduser() if keys_file else None
    if (
        file_path is None
        and not cli_configured
        and not multi_env_keys
        and DEFAULT_TAVILY_KEYS_FILE.is_file()
    ):
        file_path = DEFAULT_TAVILY_KEYS_FILE
    if file_path is not None:
        try:
            keys.extend(_parse_tavily_keys(file_path.read_text(encoding="utf-8"), str(file_path)))
        except OSError as exc:
            raise ValueError(f"cannot read Tavily keys file {file_path}: {exc}") from exc

    return list(dict.fromkeys(keys))


def parse_translation_adapters(values: list[str] | None) -> dict[tuple[str, str], str]:
    """Parse repeatable SOURCE:TARGET=MODEL adapter routes."""
    routes: dict[tuple[str, str], str] = {}
    for value in values or []:
        direction, separator, model = value.partition("=")
        source_lang, language_separator, target_lang = direction.partition(":")
        source_lang = source_lang.strip().lower().replace("_", "-")
        target_lang = target_lang.strip().lower().replace("_", "-")
        model = model.strip()
        if not separator or not language_separator or not source_lang or not target_lang or not model:
            raise ValueError(
                f"invalid translation adapter {value!r}; expected SOURCE:TARGET=MODEL"
            )
        route = (source_lang, target_lang)
        if route in routes:
            raise ValueError(
                f"duplicate translation adapter route: {source_lang}:{target_lang}"
            )
        routes[route] = model
    return routes


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description="Mem0 + Tavily online translation pipeline")
    result.add_argument("--input", required=True, help="Input JSON list")
    result.add_argument("--output", required=True, help="Output JSON list")
    result.add_argument("--source-lang", default="en")
    result.add_argument("--target-lang", default="zh")
    result.add_argument("--limit", type=int)
    result.add_argument(
        "--workers",
        type=int,
        default=4,
        help=(
            "Number of input items processed concurrently so vLLM can batch requests "
            "(default: 4; use 1 for serial execution)"
        ),
    )
    result.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Atomically save each completed ordered prefix of this size (default: 10)",
    )
    result.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the progress bar",
    )
    result.add_argument("--top-k", type=int, default=3)
    result.add_argument("--score-threshold", type=float, default=0.55)
    result.add_argument("--min-confidence", type=float, default=0.5)
    result.add_argument(
        "--translation-attempts",
        type=int,
        default=2,
        help="Maximum attempts for a knowledge-guided candidate after completeness checks",
    )
    result.add_argument("--embedding-model", default=str(PROJECT_ROOT / "model/qwen3-8b-Embedding-finetuned-new/final"))
    result.add_argument("--embedding-dims", type=int)
    result.add_argument("--memory-path", default=str(PROJECT_ROOT / "data/online_memory/qdrant"))
    result.add_argument("--collection", default="translation_knowledge_v1_1")
    result.add_argument("--llm-base-url", default="http://127.0.0.1:8000/v1")
    result.add_argument("--llm-model", required=True, help="Model name exposed by the chat server")
    result.add_argument("--llm-api-key", default=os.getenv("LLM_API_KEY", "EMPTY"))
    result.add_argument(
        "--translator-mode",
        choices=("base", "adapter"),
        default="base",
        help=(
            "Use only the base model, or use a configured language-pair adapter for "
            "knowledge-guided translation candidates (default: base)"
        ),
    )
    result.add_argument(
        "--translation-adapter",
        action="append",
        metavar="SOURCE:TARGET=MODEL",
        help=(
            "Adapter model name exposed by the chat server; repeat for additional "
            "translation directions, e.g. en:zh=qwen3-8b-en-zh-lora"
        ),
    )
    result.add_argument("--detector-base-url", help="Optional separate detector server")
    result.add_argument("--detector-model", help="Optional separate detector model")
    result.add_argument(
        "--tavily-api-key",
        action="append",
        help="Tavily API key; repeat this option to configure multiple accounts",
    )
    result.add_argument(
        "--tavily-keys-file",
        default=os.getenv("TAVILY_KEYS_FILE"),
        help="JSON string-array file containing Tavily API keys",
    )
    result.add_argument(
        "--tavily-key-cooldown",
        type=float,
        default=300,
        help="Seconds to skip a key after quota/auth rejection (default: 300)",
    )
    result.add_argument("--frozen-memory", action="store_true", help="Do not write web knowledge to Mem0")
    return result


def _write_checkpoint(path: Path, value: list[dict[str, Any]]) -> None:
    """Atomically replace a JSON checkpoint so interruptions cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
    temporary.replace(path)


def _process_entries(
    data: list[dict[str, Any]],
    pipeline: OnlineTranslationPipeline,
    output_path: Path,
    *,
    workers: int,
    checkpoint_interval: int,
    show_progress: bool,
) -> list[dict[str, Any]]:
    """Process independent input items concurrently and preserve input order."""
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if checkpoint_interval < 1:
        raise ValueError("checkpoint_interval must be at least 1")
    if not data:
        _write_checkpoint(output_path, [])
        return []

    results: list[dict[str, Any] | None] = [None] * len(data)
    ordered_prefix_length = 0
    last_checkpoint_length = 0
    executor = ThreadPoolExecutor(
        max_workers=min(workers, len(data)),
        thread_name_prefix="online-translation",
    )
    futures: dict[Future[dict[str, Any]], int] = {
        executor.submit(pipeline.process, entry): index
        for index, entry in enumerate(data)
    }

    try:
        with logging_redirect_tqdm(), tqdm(
            total=len(data),
            desc="online translation",
            unit="item",
            dynamic_ncols=True,
            disable=not show_progress,
        ) as progress:
            for future in as_completed(futures):
                index = futures[future]
                try:
                    results[index] = future.result()
                except Exception as exc:
                    for pending in futures:
                        pending.cancel()
                    raise RuntimeError(f"item {index + 1} failed: {exc}") from exc

                progress.update(1)
                while (
                    ordered_prefix_length < len(results)
                    and results[ordered_prefix_length] is not None
                ):
                    ordered_prefix_length += 1

                if (
                    ordered_prefix_length == len(results)
                    or ordered_prefix_length - last_checkpoint_length
                    >= checkpoint_interval
                ):
                    checkpoint = [
                        result
                        for result in results[:ordered_prefix_length]
                        if result is not None
                    ]
                    _write_checkpoint(output_path, checkpoint)
                    last_checkpoint_length = ordered_prefix_length
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    return [result for result in results if result is not None]


def main() -> None:
    args = parser().parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.checkpoint_interval < 1:
        raise SystemExit("--checkpoint-interval must be at least 1")
    try:
        tavily_api_keys = resolve_tavily_api_keys(args.tavily_api_key, args.tavily_keys_file)
        translation_adapter_names = parse_translation_adapters(args.translation_adapter)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not tavily_api_keys:
        raise SystemExit(
            "configure Tavily with TAVILY_API_KEYS, TAVILY_API_KEY, --tavily-api-key, "
            "or --tavily-keys-file"
        )
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.info("configured %s Tavily API key(s)", len(tavily_api_keys))

    if args.translator_mode == "adapter" and not translation_adapter_names:
        raise SystemExit(
            "--translator-mode adapter requires at least one --translation-adapter SOURCE:TARGET=MODEL"
        )

    common_model = OpenAICompatibleChatModel(args.llm_base_url, args.llm_model, args.llm_api_key)
    translation_adapter_models = {
        route: OpenAICompatibleChatModel(args.llm_base_url, model_name, args.llm_api_key)
        for route, model_name in translation_adapter_names.items()
    }
    detector_model = common_model
    if args.detector_base_url or args.detector_model:
        detector_model = OpenAICompatibleChatModel(
            args.detector_base_url or args.llm_base_url,
            args.detector_model or args.llm_model,
            args.llm_api_key,
        )
    memory = Mem0KnowledgeMemory(
        embedding_model=args.embedding_model,
        collection_name=args.collection,
        qdrant_path=args.memory_path,
        embedding_dims=args.embedding_dims,
        score_threshold=args.score_threshold,
    )
    pipeline = OnlineTranslationPipeline(
        detector=Detector(detector_model),
        memory=memory,
        web_search=TavilySearch(
            tavily_api_keys,
            key_cooldown_seconds=args.tavily_key_cooldown,
        ),
        synthesizer=KnowledgeSynthesizer(common_model, args.min_confidence),
        translator=Translator(
            common_model,
            max_attempts=args.translation_attempts,
            adapter_models=translation_adapter_models,
        ),
        arbitrator=Arbitrator(common_model),
        config=PipelineConfig(
            source_lang=args.source_lang,
            target_lang=args.target_lang,
            top_k=args.top_k,
            write_memory=not args.frozen_memory,
            use_translation_adapters=args.translator_mode == "adapter",
        ),
    )

    input_path = Path(args.input)
    with input_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise SystemExit("input JSON must be a list")
    if args.limit is not None:
        data = data[: args.limit]

    output_path = Path(args.output)
    try:
        output = _process_entries(
            data,
            pipeline,
            output_path,
            workers=args.workers,
            checkpoint_interval=args.checkpoint_interval,
            show_progress=not args.no_progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from exc
    logging.info("saved %s items to %s", len(output), args.output)


if __name__ == "__main__":
    main()

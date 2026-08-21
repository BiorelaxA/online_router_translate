from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import date
from typing import Any

from .json_utils import extract_json
from .llm import ChatModel
from .prompts import (
    ADAPTER_TRANSLATE_REPAIR_USER,
    ADAPTER_TRANSLATE_SYSTEM,
    ARBITRATE_SYSTEM,
    ARBITRATE_USER,
    DETECT_SYSTEM,
    DETECT_USER,
    SYNTHESIS_SYSTEM,
    SYNTHESIS_USER,
    TRANSLATE_REPAIR_USER,
    TRANSLATE_SYSTEM,
    build_adapter_translate_messages,
    build_translate_messages,
    format_adapter_translation_knowledge,
    format_translation_knowledge,
)
from .schemas import ArbitrationDecision, Detection, TranslationCandidate, TranslationKnowledge


logger = logging.getLogger(__name__)


class Detector:
    def __init__(self, model: ChatModel):
        self.model = model

    def detect(self, sentence: str, source_lang: str) -> Detection:
        raw = self.model.complete(
            [
                {"role": "system", "content": DETECT_SYSTEM},
                {"role": "user", "content": DETECT_USER.format(sentence=sentence, source_lang=source_lang)},
            ]
        )
        parsed = extract_json(raw)
        if not isinstance(parsed, dict):
            parsed = {}
        expressions = parsed.get("expressions", []) if isinstance(parsed, dict) else []
        expressions = [str(value).strip() for value in expressions if str(value).strip()]
        return Detection(expressions=expressions[:1], reasoning=str(parsed.get("reasoning", "")), raw_output=raw)

    @staticmethod
    def from_existing(entry: dict[str, Any]) -> Detection | None:
        if "detect_idiom" not in entry:
            return None
        values = entry.get("detect_idiom") or []
        if isinstance(values, str):
            values = [values]
        return Detection(
            expressions=[str(value).strip() for value in values if str(value).strip()],
            reasoning=str(entry.get("dpo_eval_8B", "")),
            raw_output=str(entry.get("dpo_eval_8B", "")),
        )


class TavilyKeysExhaustedError(RuntimeError):
    """Raised when every currently usable Tavily key rejects a search."""


class TavilySearch:
    def __init__(
        self,
        api_keys: str | Sequence[str],
        max_results: int = 5,
        search_depth: str = "advanced",
        key_cooldown_seconds: float = 300,
        *,
        client_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(api_keys, str):
            values = [api_keys]
        else:
            values = list(api_keys)
        self.api_keys = list(
            dict.fromkeys(str(value).strip() for value in values if str(value).strip())
        )
        if not self.api_keys:
            raise ValueError("at least one Tavily API key is required")
        if key_cooldown_seconds < 0:
            raise ValueError("key_cooldown_seconds cannot be negative")

        try:
            from tavily import TavilyClient
            from tavily.errors import ForbiddenError, InvalidAPIKeyError, UsageLimitExceededError
        except ImportError as exc:
            raise RuntimeError("Tavily support requires: pip install tavily-python") from exc

        self.max_results = max_results
        self.search_depth = search_depth
        self.key_cooldown_seconds = key_cooldown_seconds
        self._clock = clock
        self._retryable_key_errors = (UsageLimitExceededError, InvalidAPIKeyError, ForbiddenError)
        factory = client_factory or (lambda key: TavilyClient(api_key=key))
        self._clients = [factory(key) for key in self.api_keys]
        self._cooldown_until = [0.0] * len(self._clients)
        self._next_index = 0
        self._lock = threading.Lock()

    def _available_client_order(self) -> list[int]:
        with self._lock:
            start = self._next_index
            self._next_index = (self._next_index + 1) % len(self._clients)
            now = self._clock()
            order = [(start + offset) % len(self._clients) for offset in range(len(self._clients))]
            return [index for index in order if self._cooldown_until[index] <= now]

    def _cool_down(self, index: int) -> None:
        with self._lock:
            self._cooldown_until[index] = max(
                self._cooldown_until[index],
                self._clock() + self.key_cooldown_seconds,
            )

    def search(
        self,
        expression: str,
        sentence: str,
        source_lang: str,
        target_lang: str,
        reasoning: str,
    ) -> list[dict[str, Any]]:
        query = (
            f'What does the {source_lang} cultural expression "{expression}" mean in this context? '
            f"Explain its slang/idiomatic/cultural sense, register, and origin when known, and how it "
            f"should be translated naturally into {target_lang}. Include established {target_lang} "
            f"equivalents when they exist; otherwise explain how to convey the meaning without a "
            f"literal calque of the source imagery. Context: {sentence}"
        )
        if reasoning.strip():
            query += f" Detector analysis: {reasoning.strip()}"
        order = self._available_client_order()
        if not order:
            raise TavilyKeysExhaustedError(
                f"all {len(self._clients)} configured Tavily API keys are temporarily unavailable"
            )

        failures: list[Exception] = []
        for index in order:
            try:
                response = self._clients[index].search(
                    query=query,
                    search_depth=self.search_depth,
                    max_results=self.max_results,
                    include_answer=False,
                    include_raw_content=False,
                )
                return [
                    item
                    for item in response.get("results", [])
                    if item.get("url") and item.get("content")
                ]
            except self._retryable_key_errors as exc:
                failures.append(exc)
                self._cool_down(index)
                logger.warning(
                    "Tavily key slot %s/%s is unavailable (%s); trying the next key",
                    index + 1,
                    len(self._clients),
                    type(exc).__name__,
                )

        failure_types = ", ".join(type(exc).__name__ for exc in failures)
        raise TavilyKeysExhaustedError(
            f"Tavily search failed with all {len(order)} available API keys ({failure_types})"
        ) from failures[-1]


class KnowledgeSynthesizer:
    def __init__(self, model: ChatModel, min_confidence: float = 0.5):
        self.model = model
        self.min_confidence = min_confidence

    def synthesize(
        self,
        expression: str,
        sentence: str,
        source_lang: str,
        target_lang: str,
        reasoning: str,
        evidence: list[dict[str, Any]],
    ) -> list[TranslationKnowledge]:
        compact = [
            {
                "url": item.get("url", ""),
                "title": item.get("title", ""),
                "content": str(item.get("content", ""))[:3000],
            }
            for item in evidence
        ]
        raw = self.model.complete(
            [
                {"role": "system", "content": SYNTHESIS_SYSTEM},
                {
                    "role": "user",
                    "content": SYNTHESIS_USER.format(
                        expression=expression,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        sentence=sentence,
                        reasoning=reasoning,
                        today=date.today().isoformat(),
                        evidence=json.dumps(compact, ensure_ascii=False, indent=2),
                    ),
                },
            ]
        )
        parsed = extract_json(raw)
        if isinstance(parsed, dict):
            parsed = parsed.get("knowledge", parsed.get("items", [parsed]))
        valid: list[TranslationKnowledge] = []
        evidence_urls = {str(item.get("url")) for item in evidence}
        for value in parsed if isinstance(parsed, list) else []:
            try:
                item = TranslationKnowledge.from_dict(
                    value,
                    expected_expression=expression,
                    expected_source_lang=source_lang,
                    expected_definition_lang=source_lang,
                    expected_target_lang=target_lang,
                )
                if item.confidence < self.min_confidence:
                    continue
                if not all(source.url in evidence_urls for source in item.evidence):
                    continue
                digest = hashlib.blake2s(
                    "\x1f".join(
                        [item.source_lang, item.target_lang, item.expression.casefold(), item.sense.casefold()]
                    ).encode("utf-8"),
                    digest_size=10,
                ).hexdigest()
                valid.append(
                    replace(
                        item,
                        knowledge_id=f"tk_{item.source_lang}_{item.target_lang}_{digest}",
                    )
                )
            except (TypeError, ValueError):
                continue
        return valid


class Translator:
    """Translate with a base model and optional language-pair adapters.

    Adapter models are OpenAI-compatible model endpoints (normally LoRA names
    exposed by the same vLLM server).  The pipeline opts into an adapter only
    for knowledge-guided translations; direct translations continue to use
    the base model.
    """

    def __init__(
        self,
        model: ChatModel,
        max_attempts: int = 2,
        *,
        adapter_models: Mapping[tuple[str, str], ChatModel] | None = None,
    ):
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.model = model
        self.max_attempts = max_attempts
        self.adapter_models: dict[tuple[str, str], ChatModel] = {}
        for (source_lang, target_lang), adapter_model in (adapter_models or {}).items():
            route = self._normalize_route(source_lang, target_lang)
            if route in self.adapter_models:
                raise ValueError(f"duplicate translation adapter route: {route[0]}:{route[1]}")
            self.adapter_models[route] = adapter_model

    @staticmethod
    def _normalize_language_tag(value: str) -> str:
        normalized = "-".join(part for part in value.strip().lower().replace("_", "-").split("-") if part)
        if not normalized:
            raise ValueError("language tags cannot be empty")
        return normalized

    @classmethod
    def _normalize_route(cls, source_lang: str, target_lang: str) -> tuple[str, str]:
        return (
            cls._normalize_language_tag(source_lang),
            cls._normalize_language_tag(target_lang),
        )

    def _adapter_for(self, source_lang: str, target_lang: str) -> ChatModel | None:
        source, target = self._normalize_route(source_lang, target_lang)
        exact = self.adapter_models.get((source, target))
        if exact is not None:
            return exact
        # A generic en:zh route can serve en-US -> zh-CN unless a more specific
        # route was configured explicitly.
        return self.adapter_models.get((source.split("-", 1)[0], target.split("-", 1)[0]))

    def has_adapter(self, source_lang: str, target_lang: str) -> bool:
        return self._adapter_for(source_lang, target_lang) is not None

    def _model_for(self, source_lang: str, target_lang: str, use_adapter: bool) -> ChatModel:
        if use_adapter:
            adapter = self._adapter_for(source_lang, target_lang)
            if adapter is not None:
                return adapter
        return self.model

    @staticmethod
    def _clean_output(value: str) -> str:
        result = value.strip()
        result = re.sub(r"^```(?:text|plaintext)?\s*", "", result, flags=re.I)
        result = re.sub(r"\s*```$", "", result)
        result = re.sub(r"^(?:Translation|翻译|译文)\s*[:：]\s*", "", result, flags=re.I)
        return result.strip().strip('"“”')

    @staticmethod
    def _content_length(value: str, target_lang: str) -> int:
        if target_lang.lower().startswith(("zh", "ja")):
            cjk = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", value))
            kana = len(re.findall(r"[\u3040-\u30ff]", value))
            latin_words = len(re.findall(r"[A-Za-z]+(?:[-'][A-Za-z]+)*", value))
            return cjk + kana + latin_words
        return len(re.findall(r"\w+(?:[-']\w+)*", value, flags=re.UNICODE))

    @classmethod
    def _validation_problems(
        cls,
        translation: str,
        target_lang: str,
        *,
        completeness_reference: str,
        knowledge: TranslationKnowledge,
    ) -> list[str]:
        problems: list[str] = []
        if not translation:
            return ["The output is empty."]

        target = target_lang.lower()
        if target.startswith("zh"):
            han_count = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]", translation))
            latin_count = len(re.findall(r"[A-Za-z]", translation))
            if han_count == 0:
                problems.append("The output is not in Chinese.")
            elif latin_count >= max(12, int(han_count * 1.5)):
                problems.append(
                    "The output is dominated by untranslated English rather than Chinese; only proper names may remain."
                )

        output_length = cls._content_length(translation, target_lang)
        reference_length = cls._content_length(completeness_reference, target_lang)
        # Disabled: a concise, complete idiomatic translation can legitimately be much
        # shorter than the direct translation used as the completeness reference.
        # if reference_length >= 8 and output_length < reference_length * 0.58:
        #     problems.append(
        #         f"The output is materially shorter than the expected full-sentence scope "
        #         f"({output_length} vs {reference_length} content units) and likely drops source information."
        #     )

        normalized = " ".join(translation.casefold().split()).strip("。.!！?？")
        equivalent_matches = {
            " ".join(value.casefold().split()).strip("。.!！?？")
            for value in knowledge.target_equivalents
        }
        if normalized in equivalent_matches and reference_length > max(4, output_length * 1.35):
            problems.append(
                "The output is only a target-language idiom equivalent, not a translation of the complete sentence."
            )
        return problems

    @staticmethod
    def _knowledge_text(knowledge: TranslationKnowledge | None) -> str:
        if not knowledge:
            return "Do not use external knowledge; translate the whole sentence from context alone."
        return format_translation_knowledge(
            expression=knowledge.expression,
            sense=knowledge.sense,
            target_equivalents=knowledge.target_equivalents,
            translation_guidance=knowledge.translation_guidance,
            register=knowledge.register,
            cultural_note=knowledge.cultural_note,
        )

    @staticmethod
    def _adapter_knowledge_text(knowledge: TranslationKnowledge) -> str:
        return format_adapter_translation_knowledge(
            expression=knowledge.expression,
            sense=knowledge.sense,
            target_equivalents=knowledge.target_equivalents,
            translation_guidance=knowledge.translation_guidance,
            register=knowledge.register,
            cultural_note=knowledge.cultural_note,
        )

    def translate(
        self,
        sentence: str,
        source_lang: str,
        target_lang: str,
        knowledge: TranslationKnowledge | None = None,
        completeness_reference: str | None = None,
        *,
        use_adapter: bool = False,
    ) -> str:
        if knowledge and not completeness_reference:
            raise ValueError(
                "knowledge-guided translation requires a program-side completeness reference"
            )
        adapter_model = self._adapter_for(source_lang, target_lang) if use_adapter else None
        model = adapter_model or self.model
        use_adapter_prompt = adapter_model is not None and knowledge is not None
        knowledge_text = (
            self._adapter_knowledge_text(knowledge)
            if use_adapter_prompt
            else self._knowledge_text(knowledge)
        )
        messages = (
            build_adapter_translate_messages(
                sentence=sentence,
                source_lang=source_lang,
                target_lang=target_lang,
                knowledge=knowledge_text,
            )
            if use_adapter_prompt
            else build_translate_messages(
                sentence=sentence,
                source_lang=source_lang,
                target_lang=target_lang,
                knowledge=knowledge_text,
            )
        )
        result = self._clean_output(model.complete(
            messages,
            temperature=0.2,
        ))
        if knowledge is None:
            return result

        problems = self._validation_problems(
            result,
            target_lang,
            completeness_reference=completeness_reference or "",
            knowledge=knowledge,
        )
        attempt = 1
        while problems and attempt < self.max_attempts:
            result = self._clean_output(model.complete(
                [
                    {
                        "role": "system",
                        "content": ADAPTER_TRANSLATE_SYSTEM
                        if use_adapter_prompt
                        else TRANSLATE_SYSTEM,
                    },
                    {
                        "role": "user",
                        "content": (
                            ADAPTER_TRANSLATE_REPAIR_USER
                            if use_adapter_prompt
                            else TRANSLATE_REPAIR_USER
                        ).format(
                            source_lang=source_lang,
                            target_lang=target_lang,
                            sentence=sentence,
                            problems="\n".join(f"- {problem}" for problem in problems),
                            knowledge=knowledge_text,
                        ),
                    },
                ],
                temperature=0.1,
            ))
            attempt += 1
            problems = self._validation_problems(
                result,
                target_lang,
                completeness_reference=completeness_reference or "",
                knowledge=knowledge,
            )
        if problems:
            raise ValueError(
                "knowledge-guided translation failed quality checks after "
                f"{attempt} attempt(s): {'; '.join(problems)}"
            )
        return result


class Arbitrator:
    def __init__(self, model: ChatModel):
        self.model = model

    def select(
        self,
        sentence: str,
        expression: str,
        source_lang: str,
        target_lang: str,
        candidates: list[TranslationCandidate],
        *,
        detector_reasoning: str = "",
    ) -> ArbitrationDecision:
        if not candidates:
            raise ValueError("arbitration requires at least one translation candidate")

        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("arbitration candidate IDs must be unique")

        # Do not expose internal IDs such as c0 or storage knowledge IDs to the
        # model. The model receives one uniform, request-local label format for
        # every candidate; the selected label is mapped back afterwards. Semantic
        # knowledge is intentionally visible so the model can validate its sense
        # against the source before judging the resulting translation.
        anonymous_candidates = [
            (f"candidate_{index}", candidate)
            for index, candidate in enumerate(candidates, start=1)
        ]
        anonymous_map = {
            anonymous_id: candidate for anonymous_id, candidate in anonymous_candidates
        }

        raw = self.model.complete(
            [
                {"role": "system", "content": ARBITRATE_SYSTEM},
                {
                    "role": "user",
                    "content": ARBITRATE_USER.format(
                        sentence=sentence,
                        expression=expression,
                        detector_reasoning=detector_reasoning.strip()
                        or "No detector reasoning was available.",
                        source_lang=source_lang,
                        target_lang=target_lang,
                        candidates=json.dumps(
                            [
                                {
                                    "candidate_id": anonymous_id,
                                    "translation": candidate.translation,
                                    "knowledge": (
                                        {
                                            "retrieved_sense": candidate.sense,
                                            "target_equivalents": candidate.target_equivalents,
                                            "translation_guidance": candidate.translation_guidance,
                                            "register": candidate.register,
                                            "cultural_note": candidate.cultural_note,
                                        }
                                        if any(
                                            [
                                                candidate.sense,
                                                candidate.target_equivalents,
                                                candidate.translation_guidance,
                                                candidate.register,
                                                candidate.cultural_note,
                                            ]
                                        )
                                        else None
                                    ),
                                }
                                for anonymous_id, candidate in anonymous_candidates
                            ],
                            ensure_ascii=False,
                            indent=2,
                        ),
                    ),
                },
            ]
        )
        parsed = extract_json(raw)
        selected = str(parsed.get("selected_candidate_id", ""))
        if selected not in anonymous_map:
            raise ValueError(f"arbitrator selected unknown candidate: {selected}")
        selected_candidate = anonymous_map[selected]
        # Selection, not rewriting or fusion: always copy the chosen candidate exactly.
        return ArbitrationDecision(
            selected_candidate_id=selected_candidate.candidate_id,
            reason=str(parsed.get("reason", "")),
            final_translation=selected_candidate.translation,
        )

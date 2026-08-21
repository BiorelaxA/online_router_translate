from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any

from .schemas import Detection, TranslationCandidate, TranslationKnowledge
from .services import Arbitrator, Detector, KnowledgeSynthesizer, TavilySearch, Translator

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PipelineConfig:
    source_lang: str = "en"
    target_lang: str = "zh"
    top_k: int = 3
    max_expressions: int = 1
    write_memory: bool = True
    use_translation_adapters: bool = False


class OnlineTranslationPipeline:
    def __init__(
        self,
        detector: Detector,
        memory: Any,
        web_search: TavilySearch,
        synthesizer: KnowledgeSynthesizer,
        translator: Translator,
        arbitrator: Arbitrator,
        config: PipelineConfig | None = None,
    ) -> None:
        self.detector = detector
        self.memory = memory
        self.web_search = web_search
        self.synthesizer = synthesizer
        self.translator = translator
        self.arbitrator = arbitrator
        self.config = config or PipelineConfig()

    @staticmethod
    def _record_error(
        trace: dict[str, Any],
        stage: str,
        exc: Exception,
        *,
        expression: str | None = None,
        knowledge_id: str | None = None,
    ) -> None:
        error = {"stage": stage, "message": str(exc)}
        if expression is not None:
            error["expression"] = expression
        if knowledge_id is not None:
            error["knowledge_id"] = knowledge_id
        trace.setdefault("errors", []).append(error)
        logger.warning("%s failed: %s", stage, exc)

    def process(self, entry: dict[str, Any]) -> dict[str, Any]:
        sentence = str(entry.get("sentence", "")).strip()
        if not sentence:
            raise ValueError("input entry is missing a non-empty sentence")

        direct_8b_value = entry.get("direct_8B")
        if not isinstance(direct_8b_value, str) or not direct_8b_value.strip():
            raise ValueError("input entry is missing a non-empty direct_8B translation")
        direct_8b = direct_8b_value.strip()

        detection_error: Exception | None = None
        try:
            detection = self.detector.from_existing(entry) or self.detector.detect(
                sentence, self.config.source_lang
            )
        except Exception as exc:
            detection_error = exc
            detection = Detection(expressions=[])

        direct = self.translator.translate(
            sentence, self.config.source_lang, self.config.target_lang
        )
        expressions = detection.expressions[: self.config.max_expressions]
        candidates = [TranslationCandidate(candidate_id="c0", translation=direct)]
        trace: dict[str, Any] = {
            "detection": asdict(detection),
            "memory_queries": [],
            "web_searches": [],
            "memory_writes": [],
            "translation_routing": {
                "mode": "adapter" if self.config.use_translation_adapters else "base",
                "source_lang": self.config.source_lang,
                "target_lang": self.config.target_lang,
                "adapter_available": self.translator.has_adapter(
                    self.config.source_lang, self.config.target_lang
                ),
                "adapter_used": False,
            },
        }
        if detection_error is not None:
            self._record_error(trace, "detector", detection_error)

        knowledge: list[TranslationKnowledge] = []
        seen: set[str] = set()
        for expression in expressions:
            memory_error: Exception | None = None
            try:
                items = self.memory.search(
                    expression,
                    self.config.source_lang,
                    self.config.target_lang,
                    self.config.top_k,
                )
            except Exception as exc:
                memory_error = exc
                items = []
                self._record_error(trace, "memory_search", exc, expression=expression)
            memory_trace = {
                "query": expression,
                "hit": bool(items),
                "knowledge_ids": [item.knowledge_id for item in items],
            }
            if memory_error is not None:
                memory_trace["error"] = str(memory_error)
            trace["memory_queries"].append(memory_trace)

            if not items:
                try:
                    evidence = self.web_search.search(
                        expression,
                        sentence,
                        self.config.source_lang,
                        self.config.target_lang,
                        detection.reasoning,
                    )
                    trace["web_searches"].append(
                        {"expression": expression, "urls": [x.get("url") for x in evidence]}
                    )
                except Exception as exc:
                    self._record_error(trace, "web_search", exc, expression=expression)
                    evidence = []

                if evidence:
                    try:
                        items = self.synthesizer.synthesize(
                            expression,
                            sentence,
                            self.config.source_lang,
                            self.config.target_lang,
                            detection.reasoning,
                            evidence,
                        )
                    except Exception as exc:
                        self._record_error(
                            trace, "knowledge_synthesis", exc, expression=expression
                        )
                        items = []
                else:
                    items = []

                if self.config.write_memory:
                    for item in items:
                        try:
                            self.memory.add(item)
                        except Exception as exc:
                            self._record_error(
                                trace,
                                "memory_write",
                                exc,
                                expression=expression,
                                knowledge_id=item.knowledge_id,
                            )
                            continue
                        trace["memory_writes"].append(item.knowledge_id)
            for item in items:
                if item.knowledge_id not in seen:
                    seen.add(item.knowledge_id)
                    knowledge.append(item)

        for item in knowledge:
            try:
                if (
                    self.config.use_translation_adapters
                    and self.translator.has_adapter(
                        self.config.source_lang, self.config.target_lang
                    )
                ):
                    trace["translation_routing"]["adapter_used"] = True
                translation = self.translator.translate(
                    sentence,
                    self.config.source_lang,
                    self.config.target_lang,
                    item,
                    completeness_reference=direct,
                    use_adapter=self.config.use_translation_adapters,
                )
            except Exception as exc:
                self._record_error(
                    trace,
                    "knowledge_translation",
                    exc,
                    knowledge_id=item.knowledge_id,
                )
                continue
            candidates.append(
                TranslationCandidate(
                    candidate_id=f"c{len(candidates)}",
                    translation=translation,
                    knowledge_id=item.knowledge_id,
                    sense=item.sense,
                    target_equivalents=item.target_equivalents,
                    translation_guidance=item.translation_guidance,
                    register=item.register,
                    cultural_note=item.cultural_note,
                )
            )

        # c0 remains available in the saved candidates and as the completeness
        # reference for knowledge-guided generation, but it is intentionally no
        # longer an arbitration candidate.
        arbitration_candidates = [
            # candidates[0],  # c0: deliberately excluded from arbitration.
            TranslationCandidate(candidate_id="direct_8B", translation=direct_8b),
            *candidates[1:],
        ]

        if len(arbitration_candidates) == 1:
            decision = {
                "selected_candidate_id": "direct_8B",
                "reason": "No usable external knowledge; direct_8B fallback.",
                "final_translation": direct_8b,
            }
        else:
            try:
                # direct_8B and the knowledge-guided translations are eligible. The
                # arbitrator receives request-local labels plus the knowledge used by
                # each knowledge-guided candidate, but never internal provenance,
                # generation-model identity, or an evaluation reference translation.
                selected = self.arbitrator.select(
                    sentence,
                    ", ".join(expressions),
                    self.config.source_lang,
                    self.config.target_lang,
                    arbitration_candidates,
                    detector_reasoning=detection.reasoning,
                )
                decision = asdict(selected)
            except Exception as exc:
                self._record_error(trace, "arbitration", exc)
                decision = {
                    "selected_candidate_id": "direct_8B",
                    "reason": "Arbitration failed; direct_8B fallback.",
                    "final_translation": direct_8b,
                }

        result = dict(entry)
        result.update(
            {
                "detect_idiom": expressions,
                "translation_candidates": [asdict(candidate) for candidate in candidates],
                "arbitration": decision,
                "final_translation": decision["final_translation"],
                # Keep existing COMET/evaluation scripts compatible.
                "cot_result": decision["final_translation"],
                "online_pipeline_trace": trace,
            }
        )
        return result

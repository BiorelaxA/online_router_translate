from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urlparse


SUPPORTED_SCHEMA_VERSIONS = frozenset({"1.1"})
_KNOWLEDGE_FIELDS = frozenset(
    {
        "knowledge_id",
        "expression",
        "aliases",
        "sense",
        "type",
        "source_lang",
        "definition_lang",
        "target_lang",
        "target_equivalents",
        "translation_guidance",
        "register",
        "cultural_note",
        "example",
        "confidence",
        "last_verified",
        "evidence",
        "schema_version",
    }
)
_EVIDENCE_FIELDS = frozenset({"url", "title", "retrieved_at"})
_LANGUAGE_TAG = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")


def _require_exact_fields(value: dict[str, Any], expected: frozenset[str], name: str) -> None:
    missing = sorted(expected - value.keys())
    unknown = sorted(value.keys() - expected)
    if missing:
        raise ValueError(f"{name} is missing fields: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"{name} contains unknown fields: {', '.join(unknown)}")


def _required_string(value: Any, field_name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be a string")
    result = value.strip()
    if not allow_empty and not result:
        raise ValueError(f"{field_name} must be non-empty")
    return result


def _normalize_expression(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


@dataclass(frozen=True)
class Evidence:
    url: str
    title: str = ""
    retrieved_at: str = field(default_factory=lambda: date.today().isoformat())

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Evidence":
        if not isinstance(value, dict):
            raise TypeError("evidence item must be an object")
        _require_exact_fields(value, _EVIDENCE_FIELDS, "evidence item")
        return cls(
            url=_required_string(value["url"], "evidence.url"),
            title=_required_string(value["title"], "evidence.title", allow_empty=True),
            retrieved_at=_required_string(value["retrieved_at"], "evidence.retrieved_at"),
        )

    def validate(self) -> None:
        if urlparse(self.url).scheme not in {"http", "https"}:
            raise ValueError("evidence URL must use http or https")
        date.fromisoformat(self.retrieved_at)


@dataclass(frozen=True)
class TranslationKnowledge:
    knowledge_id: str
    expression: str
    sense: str
    type: str
    source_lang: str
    definition_lang: str
    target_lang: str
    target_equivalents: list[str]
    translation_guidance: str
    confidence: float
    last_verified: str
    evidence: list[Evidence]
    aliases: list[str] = field(default_factory=list)
    register: str = ""
    cultural_note: str = ""
    example: str = ""
    schema_version: str = "1.1"

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
        *,
        expected_expression: str | None = None,
        expected_source_lang: str | None = None,
        expected_definition_lang: str | None = None,
        expected_target_lang: str | None = None,
    ) -> "TranslationKnowledge":
        if not isinstance(value, dict):
            raise TypeError("translation knowledge must be an object")
        _require_exact_fields(value, _KNOWLEDGE_FIELDS, "translation knowledge")

        aliases_value = value["aliases"]
        if not isinstance(aliases_value, list):
            raise TypeError("aliases must be a list")
        if any(not isinstance(alias, str) for alias in aliases_value):
            raise TypeError("each alias must be a string")

        evidence_value = value["evidence"]
        if not isinstance(evidence_value, list):
            raise TypeError("evidence must be a list")

        target_equivalents_value = value["target_equivalents"]
        if not isinstance(target_equivalents_value, list):
            raise TypeError("target_equivalents must be a list")
        if any(not isinstance(equivalent, str) for equivalent in target_equivalents_value):
            raise TypeError("each target equivalent must be a string")

        confidence_value = value["confidence"]
        if isinstance(confidence_value, bool) or not isinstance(confidence_value, (int, float)):
            raise TypeError("confidence must be a number")

        item = cls(
            knowledge_id=_required_string(value["knowledge_id"], "knowledge_id"),
            expression=_required_string(value["expression"], "expression"),
            aliases=[alias.strip() for alias in aliases_value if alias.strip()],
            sense=_required_string(value["sense"], "sense"),
            type=_required_string(value["type"], "type"),
            source_lang=_required_string(value["source_lang"], "source_lang").lower(),
            definition_lang=_required_string(
                value["definition_lang"], "definition_lang"
            ).lower(),
            target_lang=_required_string(value["target_lang"], "target_lang").lower(),
            target_equivalents=[
                equivalent.strip()
                for equivalent in target_equivalents_value
                if equivalent.strip()
            ],
            translation_guidance=_required_string(
                value["translation_guidance"], "translation_guidance"
            ),
            register=_required_string(value["register"], "register", allow_empty=True),
            cultural_note=_required_string(
                value["cultural_note"], "cultural_note", allow_empty=True
            ),
            example=_required_string(value["example"], "example", allow_empty=True),
            confidence=float(confidence_value),
            last_verified=_required_string(value["last_verified"], "last_verified"),
            evidence=[Evidence.from_dict(evidence) for evidence in evidence_value],
            schema_version=_required_string(value["schema_version"], "schema_version"),
        )
        item.validate(
            expected_expression=expected_expression,
            expected_source_lang=expected_source_lang,
            expected_definition_lang=expected_definition_lang,
            expected_target_lang=expected_target_lang,
        )
        return item

    def validate(
        self,
        *,
        expected_expression: str | None = None,
        expected_source_lang: str | None = None,
        expected_definition_lang: str | None = None,
        expected_target_lang: str | None = None,
    ) -> None:
        required_strings = {
            "knowledge_id": self.knowledge_id,
            "expression": self.expression,
            "sense": self.sense,
            "type": self.type,
            "source_lang": self.source_lang,
            "definition_lang": self.definition_lang,
            "target_lang": self.target_lang,
            "translation_guidance": self.translation_guidance,
            "last_verified": self.last_verified,
            "schema_version": self.schema_version,
        }
        for name, value in required_strings.items():
            _required_string(value, name)
        for name, value in {
            "register": self.register,
            "cultural_note": self.cultural_note,
            "example": self.example,
        }.items():
            _required_string(value, name, allow_empty=True)
        if not isinstance(self.aliases, list):
            raise TypeError("aliases must be a list")
        if any(not isinstance(alias, str) or not alias.strip() for alias in self.aliases):
            raise TypeError("each alias must be a non-empty string")
        if not isinstance(self.target_equivalents, list):
            raise TypeError("target_equivalents must be a list")
        if not self.target_equivalents:
            raise ValueError("at least one target equivalent is required")
        if any(
            not isinstance(equivalent, str) or not equivalent.strip()
            for equivalent in self.target_equivalents
        ):
            raise TypeError("each target equivalent must be a non-empty string")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise TypeError("confidence must be a number")
        if not isinstance(self.evidence, list):
            raise TypeError("evidence must be a list")
        if any(not isinstance(item, Evidence) for item in self.evidence):
            raise TypeError("each evidence item must be Evidence")
        if not 0 <= self.confidence <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"unsupported schema_version: {self.schema_version}")
        if not _LANGUAGE_TAG.fullmatch(self.source_lang):
            raise ValueError(f"invalid source_lang: {self.source_lang}")
        if not _LANGUAGE_TAG.fullmatch(self.definition_lang):
            raise ValueError(f"invalid definition_lang: {self.definition_lang}")
        if not _LANGUAGE_TAG.fullmatch(self.target_lang):
            raise ValueError(f"invalid target_lang: {self.target_lang}")
        if self.target_lang == self.source_lang:
            raise ValueError("target_lang must differ from source_lang")
        if self.definition_lang != self.source_lang:
            raise ValueError("definition_lang must match source_lang")
        date.fromisoformat(self.last_verified)
        if not self.evidence:
            raise ValueError("at least one evidence item is required")
        for item in self.evidence:
            item.validate()

        if expected_expression is not None:
            expected = _normalize_expression(expected_expression)
            known_expressions = {
                _normalize_expression(value) for value in [self.expression, *self.aliases]
            }
            if expected not in known_expressions:
                raise ValueError("expression does not match the detected expression or aliases")
        if expected_source_lang is not None and self.source_lang != expected_source_lang.lower():
            raise ValueError("source_lang does not match the translation task")
        if (
            expected_definition_lang is not None
            and self.definition_lang != expected_definition_lang.lower()
        ):
            raise ValueError("definition_lang does not match the translation task")
        if expected_target_lang is not None and self.target_lang != expected_target_lang.lower():
            raise ValueError("target_lang does not match the translation task")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Detection:
    expressions: list[str]
    reasoning: str = ""
    raw_output: str = ""


@dataclass(frozen=True)
class TranslationCandidate:
    candidate_id: str
    translation: str
    knowledge_id: str | None = None
    sense: str | None = None
    target_equivalents: list[str] = field(default_factory=list)
    translation_guidance: str | None = None
    register: str | None = None
    cultural_note: str | None = None


@dataclass(frozen=True)
class ArbitrationDecision:
    selected_candidate_id: str
    reason: str
    final_translation: str

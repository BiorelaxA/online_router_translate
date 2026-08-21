from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from .schemas import TranslationKnowledge


class Mem0KnowledgeMemory:
    """Mem0 adapter that indexes only ``TranslationKnowledge.expression``."""

    def __init__(
        self,
        embedding_model: str,
        collection_name: str,
        qdrant_path: str,
        embedding_dims: int | None = None,
        score_threshold: float = 0.55,
        memory: Any | None = None,
    ) -> None:
        self.score_threshold = score_threshold
        # Qdrant local mode mutates in-process arrays and persistence files. Keep
        # operations on the shared Mem0 instance serialized while the rest of the
        # online pipeline remains concurrent across samples.
        self._lock = threading.RLock()
        if memory is not None:
            self._memory = memory
            return
        try:
            from mem0 import Memory
            from mem0.configs.base import MemoryConfig
            from mem0.configs.llms.base import BaseLlmConfig
            from mem0.embeddings.configs import EmbedderConfig
            from mem0.llms.configs import LlmConfig
            from mem0.utils.factory import EmbedderFactory, LlmFactory
            from mem0.vector_stores.configs import VectorStoreConfig
        except ImportError as exc:
            raise RuntimeError("Mem0 support requires: pip install mem0ai qdrant-client") from exc

        dimensions = embedding_dims or self._embedding_dimensions(embedding_model)
        Path(qdrant_path).mkdir(parents=True, exist_ok=True)
        # Register project-local providers. DeReAEmbedding performs the same L2 normalization
        # used while constructing the original FAISS index.
        EmbedderFactory.provider_to_class["derea"] = (
            "online_pipeline.mem0_adapters.DeReAEmbedding"
        )
        LlmFactory.register_provider(
            "derea_noop", "online_pipeline.mem0_adapters.NoopLLM", BaseLlmConfig
        )
        vector_store = VectorStoreConfig(
            provider="qdrant",
            config={
                "collection_name": collection_name,
                "path": qdrant_path,
                "embedding_model_dims": dimensions,
                "on_disk": True,
            },
        )

        # mem0ai 2.0.12 validates provider names against hard-coded allowlists before
        # consulting its factories. The providers above are registered with those factories,
        # so construct only these two trusted nested configs without the stale allowlist check.
        # All other MemoryConfig fields, including Qdrant's provider-specific config, remain
        # normally validated by Pydantic.
        embedder = EmbedderConfig.model_construct(
            provider="derea",
            config={"model": embedding_model, "embedding_dims": dimensions},
        )
        # Required by Mem0 construction but unused because all writes set infer=False.
        llm = LlmConfig.model_construct(
            provider="derea_noop",
            config={"model": "unused"},
        )
        config = MemoryConfig(
            vector_store=vector_store,
            embedder=embedder,
            llm=llm,
            version="v1.1",
        )
        self._memory = Memory(config)

    @staticmethod
    def _embedding_dimensions(model_path: str) -> int:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Custom embedding requires sentence-transformers") from exc
        model = SentenceTransformer(model_path, local_files_only=True)
        dimension = model.get_embedding_dimension()
        if not dimension:
            raise ValueError(f"cannot determine embedding dimensions for {model_path}")
        return int(dimension)

    @staticmethod
    def _namespace(source_lang: str, target_lang: str) -> str:
        return f"translation-knowledge:{source_lang.lower()}:{target_lang.lower()}"

    def add(self, item: TranslationKnowledge) -> None:
        # Keep manually constructed records from bypassing schema validation.
        item.validate()
        # infer=False is essential: Mem0 stores the expression verbatim and embeds only it.
        with self._lock:
            self._memory.add(
                item.expression,
                user_id=self._namespace(item.source_lang, item.target_lang),
                metadata={"translation_knowledge": item.to_dict()},
                infer=False,
            )

    def search(
        self, expression: str, source_lang: str, target_lang: str, top_k: int
    ) -> list[TranslationKnowledge]:
        with self._lock:
            response = self._memory.search(
                query=expression,
                top_k=top_k,
                filters={"user_id": self._namespace(source_lang, target_lang)},
            )
        rows = response.get("results", []) if isinstance(response, dict) else response
        found: list[TranslationKnowledge] = []
        seen: set[str] = set()
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            try:
                score = float(row.get("score", 0))
            except (TypeError, ValueError):
                continue
            if score < self.score_threshold:
                continue
            metadata = row.get("metadata") or {}
            payload = metadata.get("translation_knowledge")
            if not isinstance(payload, dict):
                continue
            try:
                item = TranslationKnowledge.from_dict(
                    payload,
                    expected_source_lang=source_lang,
                    expected_target_lang=target_lang,
                )
            except (TypeError, ValueError):
                continue
            if (
                item.source_lang != source_lang.lower()
                or item.target_lang != target_lang.lower()
                or item.knowledge_id in seen
            ):
                continue
            seen.add(item.knowledge_id)
            found.append(item)
        return found

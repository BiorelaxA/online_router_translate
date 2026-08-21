"""Providers registered into Mem0 at runtime.

Imports live in this module so the rest of the pipeline remains importable before the optional
``mem0ai`` dependency is installed.
"""

from __future__ import annotations

from typing import Literal, Optional

from mem0.embeddings.base import EmbeddingBase
from mem0.llms.base import LLMBase


class DeReAEmbedding(EmbeddingBase):
    """SentenceTransformer adapter matching DeReA's normalized FAISS embeddings."""

    def __init__(self, config=None):
        super().__init__(config)
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            self.config.model,
            local_files_only=True,
            **self.config.model_kwargs,
        )
        self.config.embedding_dims = (
            self.config.embedding_dims or self.model.get_embedding_dimension()
        )

    def embed(
        self,
        text: str,
        memory_action: Optional[Literal["add", "search", "update"]] = None,
    ) -> list[float]:
        return self.model.encode(text, normalize_embeddings=True, convert_to_numpy=True).tolist()

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:
        if not texts:
            return []
        return self.model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True
        ).tolist()


class NoopLLM(LLMBase):
    """Mem0 requires an LLM object, but structured writes use ``infer=False``."""

    def generate_response(self, messages, response_format=None, tools=None, tool_choice="auto"):
        raise RuntimeError("NoopLLM must not be called; TranslationKnowledge writes require infer=False")

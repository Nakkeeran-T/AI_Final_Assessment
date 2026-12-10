"""Embedding generation and FAISS vector store management for CV retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from .config import CVAgentConfig, DEFAULT_EMBEDDING_MODEL
from .cv_processor import ProcessedCV


def get_embeddings_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Embeddings:
    """Create the default HuggingFace sentence-transformer embeddings instance."""
    return HuggingFaceEmbeddings(
        model=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@dataclass
class RetrievalHit:
    """A retrieved CV chunk accompanied by its similarity/relevance score."""

    document: Document
    score: float


class CVVectorStore:
    """FAISS-backed vector store wrapping a ProcessedCV and semantic search helpers."""

    def __init__(
        self,
        processed_cv: ProcessedCV,
        vector_store: FAISS,
        embeddings: Embeddings,
        config: CVAgentConfig | None = None,
    ) -> None:
        self.processed_cv = processed_cv
        self.vector_store = vector_store
        self.embeddings = embeddings
        self.config = config or CVAgentConfig()

    @classmethod
    def from_processed_cv(
        cls,
        processed_cv: ProcessedCV,
        embeddings: Embeddings | None = None,
        config: CVAgentConfig | None = None,
        embeddings_factory: Callable[[str], Embeddings] = get_embeddings_model,
    ) -> "CVVectorStore":
        """Build a FAISS index from the processed CV chunks."""
        cfg = config or CVAgentConfig()
        emb = embeddings or embeddings_factory(cfg.embedding_model)
        if not processed_cv.chunks:
            raise ValueError("Cannot build a vector store from an empty CV chunk list.")
        store = FAISS.from_documents(processed_cv.chunks, emb, normalize_L2=True)
        return cls(
            processed_cv=processed_cv,
            vector_store=store,
            embeddings=emb,
            config=cfg,
        )

    def save_local(self, directory: str | Path) -> Path:
        """Persist the FAISS index to disk."""
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(str(target))
        return target

    @classmethod
    def load_local(
        cls,
        directory: str | Path,
        processed_cv: ProcessedCV,
        embeddings: Embeddings | None = None,
        config: CVAgentConfig | None = None,
    ) -> "CVVectorStore":
        """Reload a persisted FAISS index from disk."""
        cfg = config or CVAgentConfig()
        emb = embeddings or get_embeddings_model(cfg.embedding_model)
        store = FAISS.load_local(
            str(directory),
            emb,
            allow_dangerous_deserialization=True,
        )
        return cls(
            processed_cv=processed_cv,
            vector_store=store,
            embeddings=emb,
            config=cfg,
        )

    def search(
        self,
        query: str,
        k: int | None = None,
        section: str | None = None,
        min_score: float | None = None,
    ) -> list[RetrievalHit]:
        """Run semantic similarity search, optionally filtered by CV section."""
        if not query or not query.strip():
            return []

        top_k = k or self.config.top_k
        threshold = self.config.min_relevance_score if min_score is None else min_score
        filter_dict = {"section": section} if section else None

        # Fetch extra candidates when section-filtered so FAISS returns enough hits.
        fetch_k = top_k if not filter_dict else max(top_k * 3, len(self.processed_cv.chunks))
        results = self.vector_store.similarity_search_with_score(
            query,
            k=top_k,
            fetch_k=fetch_k,
            filter=filter_dict,
        )

        # With normalize_L2=True, FAISS returns squared L2 distance d in [0, 4],
        # where cosine_similarity = 1 - d / 2. Clamp to [0.0, 1.0].
        hits: list[RetrievalHit] = []
        for doc, distance in results:
            similarity = max(0.0, min(1.0, 1.0 - float(distance) / 2.0))
            if similarity >= threshold:
                hits.append(RetrievalHit(document=doc, score=similarity))
        return hits

    def format_hits(self, hits: list[RetrievalHit]) -> str:
        """Format retrieved chunks into a readable context string for tool output."""
        if not hits:
            return "NO_RELEVANT_INFORMATION_FOUND"

        blocks: list[str] = []
        for idx, hit in enumerate(hits, start=1):
            section = hit.document.metadata.get("section", "general")
            blocks.append(
                f"[Match {idx} | section={section} | relevance={hit.score:.2f}]\n"
                f"{hit.document.page_content}"
            )
        return "\n\n".join(blocks)

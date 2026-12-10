"""Tests for FAISS CVVectorStore indexing, retrieval, and persistence."""

from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from cv_agent.config import CVAgentConfig
from cv_agent.cv_processor import ProcessedCV
from cv_agent.vector_store import CVVectorStore


def _make_sample_processed_cv() -> ProcessedCV:
    chunks = [
        Document(
            page_content="[Section: Skills]\nPython, LangChain, FAISS, Docker, Leadership",
            metadata={"source": "cv.pdf", "section": "skills", "chunk_index": 0},
        ),
        Document(
            page_content="[Section: Experience]\nSenior AI Engineer at NovaMind | Jan 2022 - Dec 2024",
            metadata={"source": "cv.pdf", "section": "experience", "chunk_index": 1},
        ),
        Document(
            page_content="[Section: Education]\nB.Tech Computer Science, NIT Trichy, 2020",
            metadata={"source": "cv.pdf", "section": "education", "chunk_index": 2},
        ),
    ]
    return ProcessedCV(
        source_name="cv.pdf",
        file_type="pdf",
        raw_text="...",
        cleaned_text="...",
        sections={
            "skills": "Python, LangChain, FAISS, Docker, Leadership",
            "experience": "Senior AI Engineer at NovaMind | Jan 2022 - Dec 2024",
            "education": "B.Tech Computer Science, NIT Trichy, 2020",
        },
        chunks=chunks,
    )


def test_vector_store_search_section_filter_and_save_load(tmp_path: Path):
    processed = _make_sample_processed_cv()
    embeddings = DeterministicFakeEmbedding(size=64)
    cfg = CVAgentConfig(min_relevance_score=0.0)

    store = CVVectorStore.from_processed_cv(processed, embeddings=embeddings, config=cfg)

    all_hits = store.search("Python LangChain", k=2)
    assert len(all_hits) == 2
    assert all(0.0 <= h.score <= 1.0 for h in all_hits)

    edu_hits = store.search("university degree", k=3, section="education")
    assert len(edu_hits) >= 1
    assert all(h.document.metadata["section"] == "education" for h in edu_hits)

    index_dir = store.save_local(tmp_path / "faiss_idx")
    reloaded = CVVectorStore.load_local(index_dir, processed_cv=processed, embeddings=embeddings, config=cfg)
    reloaded_hits = reloaded.search("NovaMind", k=1, section="experience")
    assert len(reloaded_hits) == 1
    assert "NovaMind" in reloaded_hits[0].document.page_content


def test_vector_store_format_hits_empty_returns_sentinel():
    processed = _make_sample_processed_cv()
    store = CVVectorStore.from_processed_cv(
        processed,
        embeddings=DeterministicFakeEmbedding(size=32),
        config=CVAgentConfig(min_relevance_score=0.99),
    )
    hits = store.search("completely unrelated banana recipe query")
    formatted = store.format_hits(hits)
    if not hits:
        assert formatted == "NO_RELEVANT_INFORMATION_FOUND"

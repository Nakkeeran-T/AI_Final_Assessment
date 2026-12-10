"""Configuration defaults for the RAG-based CV Analysis AI Agent."""

from dataclasses import dataclass, field
import os


DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SUPPORTED_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]


@dataclass(frozen=True)
class CVAgentConfig:
    """Runtime settings for CV chunking, vector search, and Groq LLM."""

    groq_model: str = field(
        default_factory=lambda: os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    chunk_size: int = 550
    chunk_overlap: int = 100
    top_k: int = 4
    min_relevance_score: float = 0.22
    temperature: float = 0.0
    max_history_turns: int = 10

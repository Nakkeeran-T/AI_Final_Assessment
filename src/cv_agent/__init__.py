"""RAG-Based AI Agent for CV Analysis (Task 3)."""

from .agent import AgentResponse, CVAnalysisAgent, ToolTrace
from .config import CVAgentConfig, DEFAULT_EMBEDDING_MODEL, DEFAULT_GROQ_MODEL, SUPPORTED_GROQ_MODELS
from .cv_processor import ProcessedCV, process_cv
from .guardrails import GuardrailResult, check_user_query_guardrails, detect_cv_prompt_injection
from .tools import calculate_experience_summary, create_cv_tools
from .vector_store import CVVectorStore, RetrievalHit, get_embeddings_model

__all__ = [
    "AgentResponse",
    "CVAgentConfig",
    "CVAnalysisAgent",
    "CVVectorStore",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_GROQ_MODEL",
    "GuardrailResult",
    "ProcessedCV",
    "RetrievalHit",
    "SUPPORTED_GROQ_MODELS",
    "ToolTrace",
    "calculate_experience_summary",
    "check_user_query_guardrails",
    "create_cv_tools",
    "detect_cv_prompt_injection",
    "get_embeddings_model",
    "process_cv",
]

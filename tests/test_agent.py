"""End-to-end tests for CVAnalysisAgent tool selection and multi-tool execution."""

from __future__ import annotations

from typing import Any, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool
import pytest

from cv_agent.agent import CVAnalysisAgent
from cv_agent.config import CVAgentConfig
from cv_agent.cv_processor import ProcessedCV, chunk_cv_sections, split_into_sections
from cv_agent.vector_store import CVVectorStore


class ScriptedToolCallingLLM(BaseChatModel):
    """Deterministic fake chat model that routes queries to single or multiple tools."""

    bound_tools: list[Any] = []

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-calling-llm"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | BaseTool | Any],
        **kwargs: Any,
    ) -> "ScriptedToolCallingLLM":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # If the previous message is a ToolMessage, synthesize final response from tool outputs.
        if messages and isinstance(messages[-1], ToolMessage):
            tool_outputs = [
                m.content for m in messages if isinstance(m, ToolMessage)
            ]
            combined = "\n".join(str(x) for x in tool_outputs)
            if "NO_RELEVANT_INFORMATION_FOUND" in combined:
                reply = "The uploaded CV does not contain that information."
            else:
                reply = f"Based on the CV:\n{combined[:500]}"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        last_human = next(
            (str(m.content).lower() for m in reversed(messages) if isinstance(m, HumanMessage)),
            "",
        )

        if "skills" in last_human and "experience" in last_human:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "skill_extractor",
                        "args": {"category": "all"},
                        "id": "call_1",
                        "type": "tool_call",
                    },
                    {
                        "name": "experience_analyzer",
                        "args": {"role_or_company_query": ""},
                        "id": "call_2",
                        "type": "tool_call",
                    },
                ],
            )
        elif "education" in last_human or "degree" in last_human:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "education_lookup",
                        "args": {"query": "degree"},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            ai_msg = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "cv_retriever",
                        "args": {"query": last_human},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])


def _build_agent(min_score: float = 0.0) -> CVAnalysisAgent:
    cv_text = (
        "Technical Skills\nPython, LangChain, FAISS, Leadership\n\n"
        "Work Experience\nAI Engineer | Acme | Jan 2021 - Dec 2023\n\n"
        "Education\nB.Tech CS | Anna University | 2016 - 2020"
    )
    sections = split_into_sections(cv_text)
    chunks = chunk_cv_sections(sections, source_name="cv.pdf")
    processed = ProcessedCV(
        source_name="cv.pdf",
        file_type="pdf",
        raw_text=cv_text,
        cleaned_text=cv_text,
        sections=sections,
        chunks=chunks,
    )
    store = CVVectorStore.from_processed_cv(
        processed,
        embeddings=DeterministicFakeEmbedding(size=64),
        config=CVAgentConfig(min_relevance_score=min_score),
    )
    return CVAnalysisAgent(cv_store=store, llm=ScriptedToolCallingLLM())


def test_agent_single_tool_call():
    agent = _build_agent()
    resp = agent.ask("What is the candidate's education degree?")
    assert [t.tool_name for t in resp.tool_calls] == ["education_lookup"]
    assert "Anna University" in resp.answer


def test_agent_multi_tool_call():
    agent = _build_agent()
    resp = agent.ask("Summarize the candidate's skills and work experience.")
    assert [t.tool_name for t in resp.tool_calls] == ["skill_extractor", "experience_analyzer"]
    assert "Python" in resp.answer
    assert "3 years" in resp.answer


def test_agent_unavailable_information_handling():
    agent = _build_agent(min_score=0.99)
    resp = agent.ask("What is the candidate's passport number?")
    assert [t.tool_name for t in resp.tool_calls] == ["cv_retriever"]
    assert "does not contain" in resp.answer.lower()


def test_agent_validation_errors(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    sections = split_into_sections("Skills\nPython")
    chunks = chunk_cv_sections(sections, source_name="cv.pdf")
    processed = ProcessedCV("cv.pdf", "pdf", "Skills\nPython", "Skills\nPython", sections, chunks)
    store = CVVectorStore.from_processed_cv(processed, embeddings=DeterministicFakeEmbedding(size=32))

    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        CVAnalysisAgent(cv_store=store)

    agent = _build_agent()
    with pytest.raises(ValueError, match="empty"):
        agent.ask("   ")


def test_agent_caps_chat_history_window():
    store = _build_agent().cv_store
    captured_lengths: list[int] = []

    class HistoryInspectingLLM(ScriptedToolCallingLLM):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if not (messages and isinstance(messages[-1], ToolMessage)):
                captured_lengths.append(len(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    agent = CVAnalysisAgent(
        cv_store=store,
        config=CVAgentConfig(max_history_turns=2),
        llm=HistoryInspectingLLM(),
    )
    long_history = [(f"Q{i}", f"A{i}") for i in range(6)]
    agent.ask("What is the candidate's degree?", chat_history=long_history)
    # 1 SystemMessage + 2 history pairs (4 messages) + 1 current HumanMessage = 6 messages
    assert captured_lengths == [6]

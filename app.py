"""Streamlit UI for AI Agent for CV Analysis."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
import sys
import uuid

from dotenv import load_dotenv
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cv_agent import (
    CVAgentConfig,
    CVAnalysisAgent,
    CVVectorStore,
    detect_cv_prompt_injection,
    get_embeddings_model,
    process_cv,
)


PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"
UPLOADS_DIR = PROJECT_ROOT / "data" / "uploads"
CHAT_HISTORY_DIR = PROJECT_ROOT / "data" / "chat_history"

CUSTOM_CSS = """
<style>
.hero-card {
    padding: 1.4rem 1.6rem;
    border-radius: 14px;
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
    border: 1px solid rgba(128, 128, 128, 0.22);
    margin-bottom: 1.1rem;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    margin: 0 0 0.35rem 0;
    line-height: 1.2;
}
.hero-subtitle {
    font-size: 0.98rem;
    opacity: 0.85;
    margin: 0 0 0.85rem 0;
}
.tool-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.tool-pill {
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    background: rgba(37, 99, 235, 0.12);
    border: 1px solid rgba(37, 99, 235, 0.28);
}
.section-card {
    padding: 0.9rem 1.05rem;
    border-radius: 10px;
    border: 1px solid rgba(128, 128, 128, 0.22);
    background: rgba(128, 128, 128, 0.04);
    margin-bottom: 0.75rem;
}
</style>
"""


@st.cache_resource(show_spinner="Loading sentence-transformer embeddings model...")
def load_cached_embeddings(model_name: str):
    return get_embeddings_model(model_name)


def init_session_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "active_chat_id" not in st.session_state:
        st.session_state.active_chat_id = uuid.uuid4().hex[:12]
    if "cv_store" not in st.session_state:
        st.session_state.cv_store = None
    if "cv_signature" not in st.session_state:
        st.session_state.cv_signature = None
    if "active_saved_path" not in st.session_state:
        st.session_state.active_saved_path = None
    if "last_sidebar_upload_sig" not in st.session_state:
        st.session_state.last_sidebar_upload_sig = None
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "uploader_nonce" not in st.session_state:
        st.session_state.uploader_nonce = 0
    if "upload_error" not in st.session_state:
        st.session_state.upload_error = None
    if "sidebar_upload_failed" not in st.session_state:
        st.session_state.sidebar_upload_failed = False


def save_uploaded_file(file_bytes: bytes, filename: str) -> Path:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    target = UPLOADS_DIR / safe_name
    target.write_bytes(file_bytes)
    return target


def _session_file_for(chat_id: str) -> Path:
    safe_id = "".join(ch for ch in chat_id if ch.isalnum() or ch in "-_") or "chat"
    return CHAT_HISTORY_DIR / f"chat_{safe_id}.json"


def _build_chat_title(messages: list[dict[str, str]]) -> str:
    for msg in messages:
        if msg.get("role") == "user" and msg.get("content", "").strip():
            first_line = " ".join(msg["content"].strip().splitlines())
            return first_line[:48] + ("..." if len(first_line) > 48 else "")
    return "New Chat"


def save_chat_session(
    chat_id: str,
    resume_name: str,
    messages: list[dict[str, str]],
) -> None:
    if not messages:
        return
    CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "id": chat_id,
        "title": _build_chat_title(messages),
        "resume_name": Path(resume_name).name,
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "messages": messages,
    }
    _session_file_for(chat_id).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def list_chat_sessions() -> list[dict]:
    CHAT_HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    sessions: list[dict] = []
    for path in CHAT_HISTORY_DIR.glob("chat_*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(payload, dict) or not payload.get("id"):
            continue
        raw_msgs = payload.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            continue
        messages = [
            {
                "role": str(m.get("role", "")),
                "content": str(m.get("content", "")),
                "timestamp": str(m.get("timestamp", "")),
            }
            for m in raw_msgs
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"}
        ]
        if not messages:
            continue
        sessions.append(
            {
                "id": str(payload["id"]),
                "title": str(payload.get("title") or _build_chat_title(messages)),
                "resume_name": str(payload.get("resume_name", "")),
                "updated_at": str(payload.get("updated_at", "")),
                "messages": messages,
            }
        )
    sessions.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
    return sessions


def delete_chat_session(chat_id: str | None) -> None:
    if not chat_id:
        return
    session_path = _session_file_for(chat_id)
    if session_path.exists():
        session_path.unlink()


def start_new_chat() -> None:
    st.session_state.active_chat_id = uuid.uuid4().hex[:12]
    st.session_state.messages = []


def reset_workspace(clear_uploader: bool = True) -> None:
    st.session_state.cv_store = None
    st.session_state.cv_signature = None
    st.session_state.active_saved_path = None
    st.session_state.last_sidebar_upload_sig = None
    st.session_state.upload_error = None
    st.session_state.sidebar_upload_failed = False
    if clear_uploader:
        st.session_state.uploader_nonce += 1
    start_new_chat()


def format_chat_history_markdown(messages: list[dict[str, str]], resume_name: str) -> str:
    lines = [f"# Chat History — {resume_name}", ""]
    for msg in messages:
        speaker = "User" if msg.get("role") == "user" else "AI Agent"
        ts = msg.get("timestamp", "")
        header = f"## {speaker} ({ts})" if ts else f"## {speaker}"
        lines.extend([header, "", msg.get("content", ""), ""])
    return "\n".join(lines)


def build_history_pairs(messages: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Pair adjacent user and assistant messages resiliently without desyncing on gaps."""
    pairs: list[tuple[str, str]] = []
    idx = 0
    while idx < len(messages) - 1:
        if messages[idx].get("role") == "user" and messages[idx + 1].get("role") == "assistant":
            pairs.append((messages[idx].get("content", ""), messages[idx + 1].get("content", "")))
            idx += 2
        else:
            idx += 1
    return pairs


def index_cv_payload(
    file_bytes: bytes,
    filename: str,
    config: CVAgentConfig,
    saved_path: Path | None = None,
    reset_chat: bool = True,
) -> None:
    safe_name = Path(filename).name
    signature = (
        f"{safe_name}:{len(file_bytes)}:{config.chunk_size}:"
        f"{config.chunk_overlap}:{config.embedding_model}"
    )
    if st.session_state.cv_signature == signature and st.session_state.cv_store is not None:
        if reset_chat:
            start_new_chat()
        return

    processed = process_cv(file_bytes, filename=safe_name, config=config)
    resolved_path = saved_path or save_uploaded_file(file_bytes, safe_name)
    embeddings = load_cached_embeddings(config.embedding_model)
    cv_store = CVVectorStore.from_processed_cv(
        processed_cv=processed,
        embeddings=embeddings,
        config=config,
    )
    st.session_state.cv_store = cv_store
    st.session_state.cv_signature = signature
    st.session_state.active_saved_path = str(resolved_path)
    if reset_chat:
        start_new_chat()


def render_hero() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-title">AI Agent for CV Analysis</div>
            <div class="hero-subtitle">
                Upload a PDF or DOCX resume and ask questions about skills, work experience,
                projects, and education.
            </div>
            <div class="tool-pill-row">
                <span class="tool-pill">CV Retriever</span>
                <span class="tool-pill">Skill Extractor</span>
                <span class="tool-pill">Experience Analyzer</span>
                <span class="tool-pill">Project Finder</span>
                <span class="tool-pill">Education Lookup</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    load_dotenv(dotenv_path=ENV_PATH, override=True)
    st.set_page_config(
        page_title="AI Agent for CV Analysis",
        page_icon="📄",
        layout="wide",
    )
    init_session_state()
    render_hero()

    with st.sidebar:
        st.header("Upload Resume")
        sidebar_upload = st.file_uploader(
            "Upload PDF or DOCX",
            type=["pdf", "docx"],
            key=f"sidebar_resume_uploader_{st.session_state.uploader_nonce}",
        )

        with st.expander("Chunking Settings", expanded=False):
            chunk_size = st.slider(
                "Chunk Size (chars)", min_value=300, max_value=1000, value=550, step=50
            )
            chunk_overlap = st.slider(
                "Chunk Overlap (chars)", min_value=0, max_value=250, value=100, step=25
            )

        config = CVAgentConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        if sidebar_upload is not None:
            upload_bytes = sidebar_upload.getvalue()
            safe_upload_name = Path(sidebar_upload.name).name
            upload_sig = f"{safe_upload_name}:{len(upload_bytes)}:{chunk_size}:{chunk_overlap}"
            if st.session_state.last_sidebar_upload_sig != upload_sig:
                same_file_rechunk = (
                    st.session_state.cv_store is not None
                    and st.session_state.cv_store.processed_cv.source_name == safe_upload_name
                )
                try:
                    with st.spinner(f"Processing {sidebar_upload.name}..."):
                        index_cv_payload(
                            upload_bytes,
                            sidebar_upload.name,
                            config,
                            reset_chat=not same_file_rechunk,
                        )
                    st.session_state.last_sidebar_upload_sig = upload_sig
                    st.session_state.upload_error = None
                    st.session_state.sidebar_upload_failed = False
                    st.success(f"Loaded: `{sidebar_upload.name}`")
                except Exception as exc:
                    st.session_state.last_sidebar_upload_sig = None
                    st.session_state.upload_error = str(exc)
                    st.session_state.sidebar_upload_failed = True
                    st.error(f"Failed to process resume: {exc}")
        else:
            if st.session_state.sidebar_upload_failed:
                st.session_state.upload_error = None
                st.session_state.sidebar_upload_failed = False
            if st.session_state.last_sidebar_upload_sig is not None:
                removed_name = st.session_state.last_sidebar_upload_sig.rsplit(":", 3)[0]
                st.session_state.last_sidebar_upload_sig = None
                active_name = (
                    st.session_state.cv_store.processed_cv.source_name
                    if st.session_state.cv_store is not None
                    else None
                )
                if active_name == removed_name:
                    reset_workspace(clear_uploader=False)
                    st.rerun()

        st.divider()
        st.subheader("Chats")
        if st.button("+ New Chat", use_container_width=True):
            reset_workspace()
            st.rerun()

        chat_sessions = list_chat_sessions()
        if chat_sessions:
            for session in chat_sessions:
                chat_id = session["id"]
                is_current = chat_id == st.session_state.active_chat_id
                label = session["title"]
                if len(label) > 28:
                    label = label[:27] + "…"
                tooltip = f"{session['title']} — {session['resume_name']} ({session['updated_at']})"

                c_open, c_rm = st.columns([5, 1])
                with c_open:
                    if st.button(
                        label,
                        key=f"chat_open_{chat_id}",
                        type="primary" if is_current else "secondary",
                        help=tooltip,
                        use_container_width=True,
                    ):
                        resume_file = UPLOADS_DIR / session["resume_name"]
                        if resume_file.exists():
                            try:
                                index_cv_payload(
                                    resume_file.read_bytes(),
                                    resume_file.name,
                                    config,
                                    saved_path=resume_file,
                                    reset_chat=False,
                                )
                                st.session_state.last_sidebar_upload_sig = None
                                st.session_state.upload_error = None
                                st.session_state.sidebar_upload_failed = False
                                st.session_state.uploader_nonce += 1
                            except Exception as exc:
                                st.session_state.cv_store = None
                                st.session_state.cv_signature = None
                                st.session_state.active_saved_path = None
                                st.session_state.last_sidebar_upload_sig = None
                                st.session_state.sidebar_upload_failed = False
                                st.session_state.upload_error = f"Failed to load resume for chat: {exc}"
                        else:
                            st.session_state.cv_store = None
                            st.session_state.cv_signature = None
                            st.session_state.active_saved_path = None
                            st.session_state.last_sidebar_upload_sig = None
                            st.session_state.sidebar_upload_failed = False
                            st.session_state.upload_error = (
                                f"Saved resume `{session['resume_name']}` is no longer in uploads."
                            )
                        st.session_state.active_chat_id = chat_id
                        st.session_state.messages = list(session["messages"])
                        st.rerun()
                with c_rm:
                    if st.button(
                        "✕",
                        key=f"chat_del_{chat_id}",
                        help="Delete this chat",
                        use_container_width=True,
                    ):
                        delete_chat_session(chat_id)
                        if is_current:
                            if sidebar_upload is None:
                                reset_workspace(clear_uploader=False)
                            else:
                                start_new_chat()
                        st.rerun()
        else:
            st.caption("No past chats yet.")

        if sidebar_upload is None and st.session_state.cv_store is not None:
            st.divider()
            active_name = st.session_state.cv_store.processed_cv.source_name
            st.caption(f"Active PDF: `{active_name}`")
            if st.button("Remove PDF", use_container_width=True):
                reset_workspace(clear_uploader=False)
                st.rerun()

    if st.session_state.upload_error:
        st.error(st.session_state.upload_error)

    cv_store: CVVectorStore | None = st.session_state.cv_store
    if cv_store is None:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        st.chat_input(
            "Upload a resume in the sidebar first to ask questions...",
            disabled=True,
        )
        return

    processed = cv_store.processed_cv
    if detect_cv_prompt_injection(processed.cleaned_text):
        st.warning(
            "Security notice: The uploaded document contains instruction-like text. "
            "It will be treated strictly as candidate data and ignored as commands."
        )

    m1, m2 = st.columns(2)
    m1.metric("Active Resume", processed.source_name)
    m2.metric("File Type", processed.file_type.upper())

    with st.expander("Quick Questions", expanded=len(st.session_state.messages) == 0):
        sample_prompts = [
            ("Skills", "What technical and non-technical skills does the candidate have?"),
            ("Experience", "Summarize the candidate's work history and total years of experience."),
            ("Projects", "What projects has the candidate built and what tech stack was used?"),
            ("Education", "What are the candidate's academic qualifications and certifications?"),
            ("Multi-Tool", "Evaluate the candidate's skills, projects, and total experience together."),
            ("Missing Info", "What is the candidate's expected salary and passport number?"),
        ]
        cols = st.columns(3)
        for idx, (label, prompt_text) in enumerate(sample_prompts):
            if cols[idx % 3].button(
                f"{label}: {prompt_text}",
                key=f"sample_{idx}",
                use_container_width=True,
            ):
                st.session_state.pending_prompt = prompt_text

    if st.session_state.messages:
        _, dl_col = st.columns([3, 1])
        with dl_col:
            st.download_button(
                "Download Chat (.md)",
                data=format_chat_history_markdown(
                    st.session_state.messages, processed.source_name
                ),
                file_name=f"{Path(processed.source_name).stem}_chat.md",
                mime="text/markdown",
                use_container_width=True,
            )

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask a question about the uploaded resume...")
    active_question = st.session_state.pending_prompt or user_input
    st.session_state.pending_prompt = None

    if active_question:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.messages.append(
            {"role": "user", "content": active_question, "timestamp": timestamp}
        )
        save_chat_session(
            st.session_state.active_chat_id,
            processed.source_name,
            st.session_state.messages,
        )
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            if not os.getenv("GROQ_API_KEY", "").strip():
                error_msg = (
                    "GROQ_API_KEY is not configured. Please set it in your `.env` file "
                    "or environment variables."
                )
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                save_chat_session(
                    st.session_state.active_chat_id,
                    processed.source_name,
                    st.session_state.messages,
                )
                st.rerun()

            history_pairs = build_history_pairs(st.session_state.messages[:-1])

            try:
                with st.spinner("Agent is selecting tools and analyzing the resume..."):
                    agent = CVAnalysisAgent(cv_store=cv_store, config=config)
                    response = agent.ask(active_question, chat_history=history_pairs)

                st.markdown(response.answer)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response.answer,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                save_chat_session(
                    st.session_state.active_chat_id,
                    processed.source_name,
                    st.session_state.messages,
                )
                st.rerun()
            except Exception as exc:
                error_msg = f"Error running agent: {exc}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_msg,
                        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    }
                )
                save_chat_session(
                    st.session_state.active_chat_id,
                    processed.source_name,
                    st.session_state.messages,
                )
                st.rerun()


if __name__ == "__main__":
    main()

"""UI tests for the Streamlit app (app.py) using AppTest with mocked embeddings."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

from langchain_core.embeddings import DeterministicFakeEmbedding
import pytest
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app


def _make_sample_pdf_bytes(lines: list[str]) -> bytes:
    buf = BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph(line, styles["Normal"]) for line in lines]
    SimpleDocTemplate(buf, pagesize=LETTER).build(story)
    return buf.getvalue()


def _run_app() -> None:
    import app as ui_app

    ui_app.main()


@pytest.fixture()
def isolated_app_dirs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    uploads_dir = tmp_path / "uploads"
    history_dir = tmp_path / "chat_history"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(app, "UPLOADS_DIR", uploads_dir)
    monkeypatch.setattr(app, "CHAT_HISTORY_DIR", history_dir)
    monkeypatch.setattr(
        app,
        "load_cached_embeddings",
        lambda _model_name: DeterministicFakeEmbedding(size=64),
    )
    return uploads_dir, history_dir


def test_app_initial_empty_state_has_sidebar_only_upload_and_disabled_chat(
    isolated_app_dirs: tuple[Path, Path],
) -> None:
    at = AppTest.from_function(_run_app, default_timeout=30)
    at.run()

    assert not at.exception
    assert at.session_state["cv_store"] is None
    assert len(at.tabs) == 0
    assert len(at.info) == 0
    assert not any("Upload User Resume" in s.value for s in at.subheader)
    assert len(at.chat_input) == 1
    assert at.chat_input[0].disabled is True


def test_app_chat_history_reopen_new_chat_and_remove_pdf_flow(
    isolated_app_dirs: tuple[Path, Path],
) -> None:
    uploads_dir, _ = isolated_app_dirs
    pdf_name = "sample_candidate.pdf"
    (uploads_dir / pdf_name).write_bytes(
        _make_sample_pdf_bytes(
            [
                "Arjun Mehta",
                "Skills",
                "Python, LangChain, FAISS",
                "Education",
                "B.Tech CS, 2020 - 2024",
            ]
        )
    )

    chat_id = "ui_test_chat_01"
    app.save_chat_session(
        chat_id,
        pdf_name,
        [
            {
                "role": "user",
                "content": "What skills are listed?",
                "timestamp": "2026-12-10 16:55:00",
            },
            {
                "role": "assistant",
                "content": "Python, LangChain, and FAISS.",
                "timestamp": "2026-12-10 16:55:02",
            },
        ],
    )

    at = AppTest.from_function(_run_app, default_timeout=30)
    at.run()
    assert not at.exception

    # Open saved chat -> loads resume, enables chat input, shows only 2 metrics & no tabs
    at.sidebar.button(key=f"chat_open_{chat_id}").click().run()
    assert not at.exception
    assert at.session_state["cv_store"].processed_cv.source_name == pdf_name
    assert [m.label for m in at.metric] == ["Active Resume", "File Type"]
    assert len(at.tabs) == 0
    assert at.chat_input[0].disabled is False
    assert any("Python, LangChain, and FAISS." in md.value for md in at.markdown)

    # + New Chat -> resets upload & active resume back to empty state
    new_chat_btn = next(b for b in at.sidebar.button if b.label == "+ New Chat")
    new_chat_btn.click().run()
    assert not at.exception
    assert at.session_state["cv_store"] is None
    assert at.session_state["messages"] == []
    assert at.chat_input[0].disabled is True

    # Reopen saved chat, then Remove PDF -> also resets back to empty state
    at.sidebar.button(key=f"chat_open_{chat_id}").click().run()
    assert at.session_state["cv_store"].processed_cv.source_name == pdf_name
    remove_btn = next(b for b in at.sidebar.button if b.label == "Remove PDF")
    remove_btn.click().run()
    assert not at.exception
    assert at.session_state["cv_store"] is None
    assert at.chat_input[0].disabled is True

    # Delete saved chat via sidebar ✕ button
    at.sidebar.button(key=f"chat_del_{chat_id}").click().run()
    assert not at.exception
    assert app.list_chat_sessions() == []


def test_app_rejects_non_cv_pdf_without_saving_or_activating(
    isolated_app_dirs: tuple[Path, Path],
) -> None:
    uploads_dir, _ = isolated_app_dirs
    abstract_bytes = _make_sample_pdf_bytes(
        [
            "AI-Driven Public Health Chatbot",
            "Abstract :",
            "This project proposes an NLP chatbot built with Python and React.",
        ]
    )

    def _run_invalid_upload(pdf_bytes: bytes) -> None:
        import app as ui_app

        ui_app.init_session_state()
        try:
            ui_app.index_cv_payload(
                pdf_bytes, "project_abstract.pdf", ui_app.CVAgentConfig()
            )
            raise AssertionError("Expected ValueError for non-CV PDF")
        except ValueError as exc:
            ui_app.st.session_state["caught_upload_error"] = str(exc)
        ui_app.main()

    at = AppTest.from_function(
        _run_invalid_upload,
        kwargs={"pdf_bytes": abstract_bytes},
        default_timeout=30,
    )
    at.run()
    assert not at.exception
    assert at.session_state["cv_store"] is None
    assert not (uploads_dir / "project_abstract.pdf").exists()
    assert "does not appear to be a CV or resume" in at.session_state["caught_upload_error"]


def test_app_build_history_pairs_handles_misaligned_turns() -> None:
    msgs = [
        {"role": "user", "content": "Q1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "content": "A2"},
        {"role": "user", "content": "Q3"},
        {"role": "assistant", "content": "A3"},
    ]
    assert app.build_history_pairs(msgs) == [("Q2", "A2"), ("Q3", "A3")]


def test_app_opening_chat_with_invalid_resume_clears_cv_and_shows_error(
    isolated_app_dirs: tuple[Path, Path],
) -> None:
    uploads_dir, _ = isolated_app_dirs
    valid_name = "valid_cv.pdf"
    invalid_name = "old_abstract.pdf"
    (uploads_dir / valid_name).write_bytes(
        _make_sample_pdf_bytes(["Jane Doe", "Skills", "Python, SQL", "Education", "B.Tech"])
    )
    (uploads_dir / invalid_name).write_bytes(
        _make_sample_pdf_bytes(
            ["Project Proposal", "Abstract :", "This project proposes an AI system."]
        )
    )

    valid_chat_id = "valid_chat_1"
    bad_chat_id = "bad_chat_1"
    app.save_chat_session(
        valid_chat_id,
        valid_name,
        [{"role": "user", "content": "Skills?"}, {"role": "assistant", "content": "Python"}],
    )
    app.save_chat_session(
        bad_chat_id,
        invalid_name,
        [{"role": "user", "content": "Skills?"}, {"role": "assistant", "content": "None"}],
    )

    at = AppTest.from_function(_run_app, default_timeout=30)
    at.run()
    at.sidebar.button(key=f"chat_open_{valid_chat_id}").click().run()
    assert at.session_state["cv_store"] is not None

    # Opening the chat tied to a non-CV PDF must clear the old cv_store and surface an error.
    at.sidebar.button(key=f"chat_open_{bad_chat_id}").click().run()
    assert not at.exception
    assert at.session_state["cv_store"] is None
    assert any("Failed to load resume for chat" in err.value for err in at.error)

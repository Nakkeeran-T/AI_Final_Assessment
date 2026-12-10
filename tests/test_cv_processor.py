"""Tests for CV text extraction, cleaning, section detection, and chunking."""

from io import BytesIO
from pathlib import Path

from docx import Document as DocxDocument
import pytest
from reportlab.lib.pagesizes import LETTER
from reportlab.platypus import Paragraph, SimpleDocTemplate
from reportlab.lib.styles import getSampleStyleSheet

from cv_agent.config import CVAgentConfig
from cv_agent.cv_processor import (
    clean_cv_text,
    process_cv,
    split_into_sections,
)


def _build_pdf_bytes(lines: list[str]) -> bytes:
    buf = BytesIO()
    styles = getSampleStyleSheet()
    story = [Paragraph(line, styles["Normal"]) for line in lines]
    SimpleDocTemplate(buf, pagesize=LETTER).build(story)
    return buf.getvalue()


def _build_docx_bytes(paragraphs: list[str], table_rows: list[list[str]] | None = None) -> bytes:
    buf = BytesIO()
    doc = DocxDocument()
    for text in paragraphs:
        doc.add_paragraph(text)
    if table_rows:
        table = doc.add_table(rows=len(table_rows), cols=len(table_rows[0]))
        for r_idx, row in enumerate(table_rows):
            for c_idx, val in enumerate(row):
                table.cell(r_idx, c_idx).text = val
    doc.save(buf)
    return buf.getvalue()


def test_clean_cv_text_normalizes_bullets_hyphens_and_whitespace():
    raw = "micro-\nservices   architecture\r\n•   Python\n●\tLangChain\n\n\n\nSummary"
    cleaned = clean_cv_text(raw)
    assert "microservices architecture" in cleaned
    assert "- Python" in cleaned
    assert "- LangChain" in cleaned
    assert "\n\n\n" not in cleaned


def test_split_into_sections_detects_standard_headers():
    text = (
        "Jane Doe\njane@example.com\n\n"
        "Professional Summary\nAI Engineer\n\n"
        "Technical Skills\nPython, FAISS\n\n"
        "Work Experience\nML Engineer at Acme\n\n"
        "Projects\nRAG Chatbot\n\n"
        "Education\nB.Tech CS"
    )
    sections = split_into_sections(text)
    assert set(["general", "summary", "skills", "experience", "projects", "education"]).issubset(
        sections.keys()
    )
    assert "Python, FAISS" in sections["skills"]


def test_split_into_sections_handles_fresher_and_unconventional_headers():
    text = (
        "Career Objective\nAspiring ML Engineer\n\n"
        "Programming Languages\nPython, SQL\n\n"
        "Industrial Training\nData Intern | Jan 2024 - Jun 2024\n\n"
        "Academic & Personal Projects\nRAG Assistant\n\n"
        "Educational Qualifications\nB.E. CSE\n\n"
        "Extracurricular Activities\nCoding Club Lead"
    )
    sections = split_into_sections(text)
    assert set(
        ["summary", "skills", "experience", "projects", "education", "achievements"]
    ).issubset(sections.keys())
    assert "Data Intern" in sections["experience"]


def test_process_cv_pdf_and_chunk_metadata(tmp_path: Path):
    pdf_bytes = _build_pdf_bytes(
        [
            "Alex Kumar",
            "Technical Skills",
            "Python, LangChain, FAISS, Docker",
            "Education",
            "M.S. Data Science, IIT Madras, 2022",
        ]
    )
    pdf_path = tmp_path / "alex_cv.pdf"
    pdf_path.write_bytes(pdf_bytes)

    processed = process_cv(pdf_path, config=CVAgentConfig(chunk_size=120, chunk_overlap=20))
    assert processed.file_type == "pdf"
    assert processed.source_name == "alex_cv.pdf"
    assert "skills" in processed.sections
    assert "education" in processed.sections
    assert len(processed.chunks) >= 2
    assert all(chunk.metadata["source"] == "alex_cv.pdf" for chunk in processed.chunks)


def test_process_cv_docx_extracts_paragraphs_and_tables():
    docx_bytes = _build_docx_bytes(
        paragraphs=["Priya Nair", "Experience", "Data Scientist | 2021 - 2024"],
        table_rows=[["Skills", "Python, SQL, PyTorch"]],
    )
    stream = BytesIO(docx_bytes)
    stream.name = "priya_cv.docx"

    processed = process_cv(stream)
    assert processed.file_type == "docx"
    assert "Data Scientist" in processed.cleaned_text
    assert "Python, SQL, PyTorch" in processed.cleaned_text


def test_process_cv_rejects_unsupported_and_missing_files(tmp_path: Path):
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported file format"):
        process_cv(txt_file)

    with pytest.raises(FileNotFoundError):
        process_cv(tmp_path / "does_not_exist.pdf")

    with pytest.raises(ValueError, match="empty"):
        process_cv(b"", filename="empty.pdf")

    with pytest.raises(ValueError, match="Invalid or corrupted PDF"):
        process_cv(b"not a real pdf", filename="broken.pdf")

    with pytest.raises(ValueError, match="Invalid or corrupted DOCX"):
        process_cv(b"not a real docx", filename="broken.docx")


def test_process_cv_rejects_non_cv_project_abstract():
    abstract_pdf = _build_pdf_bytes(
        [
            "AI-Driven Public Health Chatbot for Disease Awareness",
            "Abstract :",
            "This project proposes an AI-integrated full-stack solution using Python, React, and NLP.",
            "Proposed System",
            "The backend system integrates with government health APIs.",
        ]
    )
    with pytest.raises(ValueError, match="does not appear to be a CV or resume"):
        process_cv(abstract_pdf, filename="Public_Health_Abstract.pdf")

    report_pdf = _build_pdf_bytes(
        [
            "23CS702 EMPLOYABILITY ENHANCEMENT SKILLS",
            "AN INTERNSHIP REPORT",
            "Submitted by NAKKEERAN T - 727723EUCS136",
            "in partial fulfillment for the award of the degree of Bachelor of Engineering",
            "Batch : 2023 - 2027",
            "Department Coordinator | Head of the Department",
        ]
    )
    with pytest.raises(ValueError, match="does not appear to be a CV or resume"):
        process_cv(report_pdf, filename="internship_report.pdf")


def test_split_into_sections_handles_space_before_colon():
    text = (
        "MUGESH KANNAN J\n"
        "TECHNICAL SKILLS :\nPython, Java\n"
        "WORK EXPERIENCE :\nBackend Intern | May 2025 - June 2025\n"
        "EDUCATION :\nB.E. CSE\n"
    )
    sections = split_into_sections(text)
    assert set(["skills", "experience", "education"]).issubset(sections.keys())

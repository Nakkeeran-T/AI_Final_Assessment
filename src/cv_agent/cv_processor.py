"""CV ingestion, text extraction, cleaning, section detection, and chunking."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import re
from typing import BinaryIO
from zipfile import BadZipFile

from docx import Document as DocxDocument
from docx.opc.exceptions import PackageNotFoundError
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .config import CVAgentConfig


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}

# Canonical section headings mapped to regex patterns for CV section detection.
SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "summary",
        re.compile(
            r"^(?:professional\s+summary|career\s+summary|executive\s+summary|career\s+objective|professional\s+profile|career\s+profile|summary|profile|objective|overview|about\s+me)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "skills",
        re.compile(
            r"^(?:technical\s+skills|core\s+competencies|key\s+skills|relevant\s+skills|skills\s*(?:&|and)\s*technologies|tools\s*(?:&|and)\s*technologies|programming\s+languages|areas?\s+of\s+(?:interest|expertise)|skills|technologies|tech\s+stack)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(?:work\s+experience|professional\s+experience|relevant\s+experience|employment\s+history|career\s+history|work\s+history|internships?\s*(?:experience)?|industrial\s+training|training\s*(?:&|and)\s*internships?|experience)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        re.compile(
            r"^(?:key\s+projects|notable\s+projects|academic\s*(?:&|and)?\s*(?:personal\s+)?projects|personal\s+projects|major\s+projects|mini\s+projects|capstone\s+projects?|selected\s+projects|projects)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(
            r"^(?:education|educational\s+qualifications?|academic\s+background|academic\s+qualifications|academic\s+details|academics|qualifications)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "certifications",
        re.compile(
            r"^(?:certifications?\s*(?:(?:&|and)\s*courses)?|licenses?\s*(?:&|and)?\s*certifications?|online\s+courses|workshops?(?:\s*(?:&|and)\s*certifications?)?|courses|training)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
    (
        "achievements",
        re.compile(
            r"^(?:awards\s*(?:&|and)?\s*achievements|achievements|awards|honors|honours|publications|accomplishments|extracurricular\s+activities|extra[\-\s]*curricular\s+activities|co[\-\s]*curricular\s+activities)\b[:\-]*$",
            re.IGNORECASE,
        ),
    ),
]


@dataclass
class ProcessedCV:
    """Structured output produced from an uploaded CV file."""

    source_name: str
    file_type: str
    raw_text: str
    cleaned_text: str
    sections: dict[str, str]
    chunks: list[Document]


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text page-by-page from a PDF byte payload."""
    try:
        reader = PdfReader(BytesIO(file_bytes))
    except PdfReadError as exc:
        raise ValueError(f"Invalid or corrupted PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            "This PDF is password-protected/encrypted. Please upload an unlocked PDF."
        )

    pages: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text() or ""
        if page_text.strip():
            pages.append(page_text)
    return "\n".join(pages)


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from paragraphs and tables of a DOCX byte payload."""
    try:
        doc = DocxDocument(BytesIO(file_bytes))
    except (PackageNotFoundError, BadZipFile, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid or corrupted DOCX file: {exc}") from exc
    parts: list[str] = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if row_cells:
                # Deduplicate adjacent merged cells while preserving order.
                deduped: list[str] = []
                for cell_text in row_cells:
                    if not deduped or deduped[-1] != cell_text:
                        deduped.append(cell_text)
                parts.append(" | ".join(deduped))

    return "\n".join(parts)


def clean_cv_text(raw_text: str) -> str:
    """Normalize whitespace, bullet symbols, and line breaks in extracted CV text."""
    if not raw_text:
        return ""

    text = raw_text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    # Rejoin words split by hyphenated line wraps (e.g., "micro-\nservices").
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Normalize common bullet characters to a consistent "- " prefix.
    text = re.sub(r"(?m)^[ \t]*[•●▪◦‣–]\s*", "- ", text)
    # Collapse repeated spaces/tabs inside lines.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    cleaned_lines: list[str] = []
    blank_streak = 0
    for line in lines:
        if not line:
            blank_streak += 1
            if blank_streak <= 1:
                cleaned_lines.append("")
        else:
            blank_streak = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def _match_section_heading(line: str) -> str | None:
    """Return canonical section name if line looks like a CV section header."""
    candidate = line.strip(" *_-:#")
    if not candidate or len(candidate) > 45:
        return None
    for section_name, pattern in SECTION_PATTERNS:
        if pattern.match(candidate):
            return section_name
    return None


_CONTACT_SIGNAL_PATTERN = re.compile(
    r"(?:[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"(?<!\d)(?:\+?\d{1,3}[\s\-]?)?(?:\(\d{3,5}\)|\d{3,5})[\s\-]?\d{3,5}[\s\-]?\d{3,5}(?!\d)|"
    r"linkedin\.com|github\.com)",
    re.IGNORECASE,
)
_YEAR_RANGE_ONLY = re.compile(r"^\s*(?:19|20)\d{2}\s*[-–—]\s*(?:19|20)\d{2}\s*$")
_NON_CV_HEADING_PATTERN = re.compile(
    r"(?im)^(?:abstract|problem\s+statement|literature\s+(?:review|survey)|"
    r"proposed\s+(?:system|solution|methodology)|existing\s+system|"
    r"internship\s+report|project\s+report|bonafide\s+certificate|"
    r"acknowledgement|introduction|conclusion|references|bibliography|table\s+of\s+contents)\s*[:\-]?$"
)
_NON_CV_PHRASE_PATTERN = re.compile(
    r"\b(?:this\s+project\s+proposes|this\s+paper\s+(?:presents|proposes)|"
    r"in\s+this\s+paper|proposed\s+architecture|proposed\s+system|"
    r"in\s+partial\s+fulfillment|submitted\s+by|bonafide\s+work|"
    r"head\s+of\s+the\s+department|register\s+number)\b",
    re.IGNORECASE,
)
_CV_KEYWORD_PATTERN = re.compile(
    r"\b(?:resume|curriculum\s+vitae|b\.?tech|b\.?e\.?|m\.?tech|bachelor|master|"
    r"university|college|cgpa|gpa|internship|experience|skills|education)\b",
    re.IGNORECASE,
)


def _has_real_contact_signal(cleaned_text: str) -> bool:
    for match in _CONTACT_SIGNAL_PATTERN.finditer(cleaned_text):
        token = match.group(0)
        if _YEAR_RANGE_ONLY.match(token):
            continue
        if "@" in token or "linkedin.com" in token.lower() or "github.com" in token.lower():
            return True
        digits = re.sub(r"\D", "", token)
        if 10 <= len(digits) <= 15:
            return True
    return False


def is_cv_document(cleaned_text: str, sections: dict[str, str]) -> tuple[bool, str]:
    """Check whether extracted document text and sections resemble a CV/resume."""
    canonical_sections = [s for s in sections if s != "general"]
    has_contact = _has_real_contact_signal(cleaned_text)
    cv_keyword_hits = len(set(m.lower() for m in _CV_KEYWORD_PATTERN.findall(cleaned_text)))

    has_non_cv_markers = bool(
        _NON_CV_HEADING_PATTERN.search(cleaned_text)
        or _NON_CV_PHRASE_PATTERN.search(cleaned_text)
    )

    if has_non_cv_markers and len(canonical_sections) < 2 and not (
        has_contact and len(canonical_sections) >= 1
    ):
        return (
            False,
            "The uploaded file does not appear to be a CV or resume "
            "(detected non-resume structure such as a report or project abstract). "
            "Please upload a valid PDF or DOCX resume.",
        )

    if not canonical_sections and not (has_contact and cv_keyword_hits >= 3):
        return (
            False,
            "The uploaded file does not appear to be a CV or resume "
            "(no standard resume sections like Skills, Experience, Education, or Projects were found). "
            "Please upload a valid PDF or DOCX resume.",
        )

    return True, ""


def split_into_sections(cleaned_text: str) -> dict[str, str]:
    """Group cleaned CV text into canonical sections while preserving header info."""
    if not cleaned_text:
        return {}

    sections: dict[str, list[str]] = {}
    current_section = "general"

    for line in cleaned_text.splitlines():
        matched = _match_section_heading(line)
        if matched:
            current_section = matched
            sections.setdefault(current_section, [])
            continue
        sections.setdefault(current_section, []).append(line)

    return {
        name: "\n".join(lines).strip()
        for name, lines in sections.items()
        if "\n".join(lines).strip()
    }


def chunk_cv_sections(
    sections: dict[str, str],
    source_name: str,
    chunk_size: int = 550,
    chunk_overlap: int = 100,
) -> list[Document]:
    """Split each CV section into overlapping LangChain Documents with metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[Document] = []
    chunk_index = 0
    for section_name, section_text in sections.items():
        if not section_text.strip():
            continue
        splits = splitter.split_text(section_text)
        for split_text in splits:
            documents.append(
                Document(
                    page_content=f"[Section: {section_name.title()}]\n{split_text}",
                    metadata={
                        "source": source_name,
                        "section": section_name,
                        "chunk_index": chunk_index,
                    },
                )
            )
            chunk_index += 1

    return documents


def process_cv(
    file_source: str | Path | BinaryIO | bytes,
    filename: str | None = None,
    config: CVAgentConfig | None = None,
) -> ProcessedCV:
    """Load a PDF or DOCX CV, extract and clean text, detect sections, and chunk it."""
    cfg = config or CVAgentConfig()

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"CV file not found: {path}")
        resolved_name = filename or path.name
        file_bytes = path.read_bytes()
    elif isinstance(file_source, bytes):
        resolved_name = filename or "uploaded_cv"
        file_bytes = file_source
    else:
        resolved_name = filename or getattr(file_source, "name", "uploaded_cv")
        file_bytes = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)

    ext = Path(resolved_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a PDF or DOCX file."
        )
    if not file_bytes:
        raise ValueError(f"The uploaded file '{resolved_name}' is empty.")

    raw_text = (
        extract_text_from_pdf(file_bytes)
        if ext == ".pdf"
        else extract_text_from_docx(file_bytes)
    )
    cleaned_text = clean_cv_text(raw_text)
    if not cleaned_text:
        raise ValueError(
            f"No readable text could be extracted from '{resolved_name}'. "
            "If this is a scanned image-only PDF, please upload a text-based PDF or DOCX."
        )

    sections = split_into_sections(cleaned_text)
    is_cv, reason = is_cv_document(cleaned_text, sections)
    if not is_cv:
        raise ValueError(reason)

    chunks = chunk_cv_sections(
        sections=sections,
        source_name=resolved_name,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )

    return ProcessedCV(
        source_name=resolved_name,
        file_type=ext.lstrip("."),
        raw_text=raw_text,
        cleaned_text=cleaned_text,
        sections=sections,
        chunks=chunks,
    )

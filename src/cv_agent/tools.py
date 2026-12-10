"""Multi-tool suite for CV analysis backed by FAISS semantic retrieval."""

from __future__ import annotations

from datetime import date
import re
from typing import Iterable

from langchain_core.tools import BaseTool, tool

from .vector_store import CVVectorStore, RetrievalHit


# Curated skill vocabularies used alongside raw CV skills section text.
TECHNICAL_SKILLS_CATALOG: tuple[str, ...] = (
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "Go",
    "Rust",
    "SQL",
    "NoSQL",
    "HTML",
    "CSS",
    "React",
    "Next.js",
    "Node.js",
    "FastAPI",
    "Flask",
    "Django",
    "Streamlit",
    "LangChain",
    "LangGraph",
    "LlamaIndex",
    "OpenAI",
    "Groq",
    "HuggingFace",
    "Transformers",
    "PyTorch",
    "TensorFlow",
    "Scikit-learn",
    "Pandas",
    "NumPy",
    "FAISS",
    "Chroma",
    "Pinecone",
    "PostgreSQL",
    "MySQL",
    "MongoDB",
    "Redis",
    "Docker",
    "Kubernetes",
    "AWS",
    "Azure",
    "GCP",
    "Git",
    "GitHub",
    "CI/CD",
    "Linux",
    "REST API",
    "GraphQL",
    "Spark",
    "Airflow",
    "Power BI",
    "Tableau",
    "RAG",
    "NLP",
    "LLM",
    "Machine Learning",
    "Deep Learning",
    "Computer Vision",
)

NON_TECHNICAL_SKILLS_CATALOG: tuple[str, ...] = (
    "Leadership",
    "Team Management",
    "Project Management",
    "Communication",
    "Stakeholder Management",
    "Problem Solving",
    "Critical Thinking",
    "Collaboration",
    "Teamwork",
    "Agile",
    "Scrum",
    "Mentoring",
    "Presentation",
    "Public Speaking",
    "Time Management",
    "Adaptability",
    "Negotiation",
    "Strategic Planning",
    "Cross-functional Collaboration",
    "Technical Writing",
)

MONTH_MAP: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_DATE_TOKEN = (
    r"(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|"
    r"Dec(?:ember)?)[,\s]+\d{4}|(?:0?[1-9]|1[0-2])/\d{4}|\d{4})"
)
_END_TOKEN = rf"(?:{_DATE_TOKEN}|Present|Current|Now|Ongoing|Till\s+Date)"
DATE_RANGE_PATTERN = re.compile(
    rf"(?P<start>{_DATE_TOKEN})\s*(?:-|–|—|to)\s*(?P<end>{_END_TOKEN})",
    re.IGNORECASE,
)


def _parse_date_token(token: str, is_end: bool = False, today: date | None = None) -> date | None:
    """Parse a month-year, MM/YYYY, YYYY, or Present/Current token into a date."""
    clean = re.sub(r"[,\s]+", " ", token.strip().lower())
    ref_today = today or date.today()
    if clean in {"present", "current", "now", "ongoing", "till date"}:
        return date(ref_today.year, ref_today.month, 1)

    month_year = re.match(r"^([a-z]+)\s+(\d{4})$", clean)
    if month_year:
        month = MONTH_MAP.get(month_year.group(1))
        year = int(month_year.group(2))
        if month:
            return date(year, month, 1)

    slash_year = re.match(r"^(0?[1-9]|1[0-2])/(\d{4})$", clean)
    if slash_year:
        return date(int(slash_year.group(2)), int(slash_year.group(1)), 1)

    year_only = re.match(r"^(\d{4})$", clean)
    if year_only:
        year = int(year_only.group(1))
        return date(year, 12 if is_end else 1, 1)

    return None


def _month_index(d: date) -> int:
    return d.year * 12 + d.month


def calculate_experience_summary(
    experience_text: str,
    today: date | None = None,
) -> dict[str, object]:
    """Extract employment date intervals from text and compute merged duration."""
    if not experience_text.strip():
        return {"total_months": 0, "total_years": 0.0, "formatted": "0 months", "intervals": []}

    ref_today = today or date.today()
    raw_intervals: list[tuple[int, int, str]] = []

    for line in experience_text.splitlines():
        for match in DATE_RANGE_PATTERN.finditer(line):
            start_dt = _parse_date_token(match.group("start"), is_end=False, today=ref_today)
            end_dt = _parse_date_token(match.group("end"), is_end=True, today=ref_today)
            if not start_dt or not end_dt or end_dt < start_dt:
                continue
            start_idx = _month_index(start_dt)
            # Inclusive month count (e.g., Jan 2022 - Dec 2022 = 12 months).
            end_idx = _month_index(end_dt) + 1
            raw_intervals.append((start_idx, end_idx, match.group(0)))

    if not raw_intervals:
        return {"total_months": 0, "total_years": 0.0, "formatted": "Not explicitly calculable from dates", "intervals": []}

    # Merge overlapping intervals so concurrent roles do not double-count total experience.
    sorted_intervals = sorted(raw_intervals, key=lambda item: (item[0], item[1]))
    merged: list[tuple[int, int]] = []
    for start_idx, end_idx, _ in sorted_intervals:
        if not merged or start_idx > merged[-1][1]:
            merged.append((start_idx, end_idx))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end_idx))

    total_months = sum(end - start for start, end in merged)
    years, months = divmod(total_months, 12)
    parts: list[str] = []
    if years:
        parts.append(f"{years} year{'s' if years != 1 else ''}")
    if months:
        parts.append(f"{months} month{'s' if months != 1 else ''}")

    return {
        "total_months": total_months,
        "total_years": round(total_months / 12.0, 2),
        "formatted": " ".join(parts) if parts else "0 months",
        "intervals": [
            f"{label} ({end - start} months)"
            for start, end, label in sorted_intervals
        ],
    }


CASE_SENSITIVE_SKILLS = {"Go"}


def _match_catalog_skills(text: str, catalog: Iterable[str]) -> list[str]:
    """Return catalog skills present in text using boundary-safe matching."""
    found: list[str] = []
    for skill in catalog:
        escaped = re.escape(skill)
        pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
        flags = 0 if skill in CASE_SENSITIVE_SKILLS else re.IGNORECASE
        if re.search(pattern, text, flags):
            found.append(skill)
    return found


def _dedupe_hits(hits: list[RetrievalHit]) -> list[RetrievalHit]:
    """Deduplicate retrieval hits by chunk_index while preserving highest score."""
    by_chunk: dict[int | str, RetrievalHit] = {}
    for hit in hits:
        key = hit.document.metadata.get("chunk_index", hit.document.page_content)
        existing = by_chunk.get(key)
        if existing is None or hit.score > existing.score:
            by_chunk[key] = hit
    return sorted(by_chunk.values(), key=lambda h: h.score, reverse=True)


def _retrieve_section_or_semantic(
    cv_store: CVVectorStore,
    section_name: str,
    fallback_query: str,
    extra_query: str = "",
    k: int = 4,
) -> tuple[list[RetrievalHit], str]:
    """Retrieve hits from a target CV section first, falling back to semantic search."""
    section_exists = section_name in cv_store.processed_cv.sections
    search_query = f"{fallback_query} {extra_query}".strip()

    section_hits: list[RetrievalHit] = []
    if section_exists:
        section_hits = cv_store.search(
            search_query,
            k=k,
            section=section_name,
            min_score=0.0,
        )

    ordered_hits = _dedupe_hits(section_hits)
    if extra_query.strip() or not ordered_hits:
        semantic_hits = _dedupe_hits(cv_store.search(search_query, k=k))
        seen_keys = {
            h.document.metadata.get("chunk_index", h.document.page_content)
            for h in ordered_hits
        }
        for hit in semantic_hits:
            key = hit.document.metadata.get("chunk_index", hit.document.page_content)
            if key not in seen_keys:
                ordered_hits.append(hit)
                seen_keys.add(key)

    deduped = ordered_hits[:k]
    raw_section_text = cv_store.processed_cv.sections.get(section_name, "")
    return deduped, raw_section_text


def create_cv_tools(cv_store: CVVectorStore) -> list[BaseTool]:
    """Create the five LangChain CV analysis tools bound to a loaded CVVectorStore."""

    @tool
    def cv_retriever(query: str) -> str:
        """Retrieve relevant sections from the uploaded CV using semantic search.

        Use this tool for general questions, candidate summary, contact/profile info,
        or any query not strictly covered by skills, experience, projects, or education.
        """
        hits = cv_store.search(query, k=cv_store.config.top_k)
        if not hits:
            return (
                "NO_RELEVANT_INFORMATION_FOUND: The uploaded CV does not contain "
                f"information relevant to '{query}'."
            )
        return cv_store.format_hits(hits)

    @tool
    def skill_extractor(category: str = "all") -> str:
        """Identify and categorize technical and non-technical skills from the CV.

        Args:
            category: Optional filter ('all', 'technical', or 'non-technical').
        """
        hits, raw_skills_section = _retrieve_section_or_semantic(
            cv_store=cv_store,
            section_name="skills",
            fallback_query="technical skills programming languages frameworks tools soft skills",
            k=4,
        )
        full_corpus = cv_store.processed_cv.cleaned_text

        tech_skills = _match_catalog_skills(full_corpus, TECHNICAL_SKILLS_CATALOG)
        soft_skills = _match_catalog_skills(full_corpus, NON_TECHNICAL_SKILLS_CATALOG)

        normalized_cat = (category or "all").strip().lower()
        lines: list[str] = ["Extracted Skills Analysis:"]
        if normalized_cat in {"all", "technical", "tech"}:
            lines.append(
                "Technical Skills Detected: "
                + (", ".join(tech_skills) if tech_skills else "None matched from catalog")
            )
        if normalized_cat in {"all", "non-technical", "soft", "non_technical"}:
            lines.append(
                "Non-Technical / Soft Skills Detected: "
                + (", ".join(soft_skills) if soft_skills else "None matched from catalog")
            )
        if raw_skills_section:
            lines.append(f"\nDedicated Skills Section from CV:\n{raw_skills_section}")
        elif hits:
            lines.append(f"\nRelevant CV Excerpts:\n{cv_store.format_hits(hits)}")
        elif not tech_skills and not soft_skills:
            return "NO_RELEVANT_INFORMATION_FOUND: No skills section or skill mentions were found in the CV."

        return "\n".join(lines)

    @tool
    def experience_analyzer(role_or_company_query: str = "") -> str:
        """Summarize work history and calculate total/per-role years of experience.

        Args:
            role_or_company_query: Optional company name, job title, or keyword to focus on.
        """
        hits, raw_exp_section = _retrieve_section_or_semantic(
            cv_store=cv_store,
            section_name="experience",
            fallback_query="work experience employment history job title company duration",
            extra_query=role_or_company_query,
            k=5,
        )
        exp_corpus = raw_exp_section or "\n".join(h.document.page_content for h in hits)
        if not exp_corpus.strip():
            # Fallback for fresher/unconventional CVs: check non-education sections for
            # dated role/internship lines before reporting no experience found.
            role_cue = re.compile(
                r"\b(?:intern(?:ship)?|engineer|developer|analyst|associate|trainee|consultant)\b",
                re.IGNORECASE,
            )
            fallback_lines = [
                line
                for sec_name, sec_text in cv_store.processed_cv.sections.items()
                if sec_name != "education"
                for line in sec_text.splitlines()
                if DATE_RANGE_PATTERN.search(line) and role_cue.search(line)
            ]
            if fallback_lines:
                exp_corpus = "\n".join(fallback_lines)
            else:
                available = ", ".join(cv_store.processed_cv.sections.keys()) or "none"
                return (
                    "NO_RELEVANT_INFORMATION_FOUND: No dedicated work experience or employment "
                    f"history was found in the CV (available sections: {available})."
                )

        summary = calculate_experience_summary(exp_corpus)
        intervals_text = (
            "\n".join(f"- {item}" for item in summary["intervals"])
            if summary["intervals"]
            else "- No explicit date ranges detected"
        )
        context_block = raw_exp_section or (cv_store.format_hits(hits) if hits else exp_corpus)

        return (
            f"Experience Calculation Summary:\n"
            f"- Estimated Total Experience (overlap-adjusted): {summary['formatted']} "
            f"({summary['total_years']} years / {summary['total_months']} months)\n"
            f"- Detected Date Ranges:\n{intervals_text}\n\n"
            f"Work History Context:\n{context_block}"
        )

    @tool
    def project_finder(topic_query: str = "") -> str:
        """Retrieve and summarize projects from the CV, optionally filtered by topic.

        Args:
            topic_query: Optional technology, domain, or project keyword.
        """
        hits, raw_projects_section = _retrieve_section_or_semantic(
            cv_store=cv_store,
            section_name="projects",
            fallback_query="projects built developed implemented tech stack outcomes",
            extra_query=topic_query,
            k=5,
        )
        if not raw_projects_section and not hits:
            return "NO_RELEVANT_INFORMATION_FOUND: No projects were found in the uploaded CV."

        parts: list[str] = []
        if raw_projects_section:
            parts.append(f"Projects Section from CV:\n{raw_projects_section}")
        if hits:
            parts.append(f"Top Semantic Matches:\n{cv_store.format_hits(hits)}")
        return "\n\n".join(parts)

    @tool
    def education_lookup(query: str = "") -> str:
        """Extract academic details, degrees, institutions, GPA, and certifications from the CV.

        Args:
            query: Optional academic keyword (e.g., degree, university, certification).
        """
        edu_hits, raw_edu_section = _retrieve_section_or_semantic(
            cv_store=cv_store,
            section_name="education",
            fallback_query="education degree university college graduation GPA academic",
            extra_query=query,
            k=4,
        )
        raw_cert_section = cv_store.processed_cv.sections.get("certifications", "")

        if not raw_edu_section and not raw_cert_section and not edu_hits:
            return "NO_RELEVANT_INFORMATION_FOUND: No education or certification details were found in the CV."

        parts: list[str] = []
        if raw_edu_section:
            parts.append(f"Education Section from CV:\n{raw_edu_section}")
        if raw_cert_section:
            parts.append(f"Certifications Section from CV:\n{raw_cert_section}")
        if not raw_edu_section and edu_hits:
            parts.append(f"Relevant Academic Excerpts:\n{cv_store.format_hits(edu_hits)}")
        return "\n\n".join(parts)

    return [
        cv_retriever,
        skill_extractor,
        experience_analyzer,
        project_finder,
        education_lookup,
    ]

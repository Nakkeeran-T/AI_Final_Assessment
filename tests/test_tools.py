"""Tests for the five CV analysis tools and experience duration calculation."""

from datetime import date

from langchain_core.embeddings import DeterministicFakeEmbedding

from cv_agent.config import CVAgentConfig
from cv_agent.cv_processor import ProcessedCV, chunk_cv_sections, split_into_sections
from cv_agent.tools import calculate_experience_summary, create_cv_tools
from cv_agent.vector_store import CVVectorStore


SAMPLE_TEXT = """Arjun Mehta
arjun@example.com

Professional Summary
AI Engineer building RAG pipelines and Python backend systems.

Technical Skills
Python, LangChain, FAISS, FastAPI, Docker, AWS, Leadership, Communication, Agile

Work Experience
Senior AI Engineer | NovaMind | Jan 2022 - Dec 2023
- Built FAISS RAG agents using LangChain and Groq.
ML Engineer | DataPulse | Jan 2020 - Dec 2021
- Deployed PyTorch NLP models.

Projects
Contract Intelligence Agent
- Built a contract analysis assistant with LangChain, FAISS, and Streamlit.

Education
B.Tech in Computer Science | NIT Trichy | 2016 - 2020 | GPA: 8.9/10

Certifications
AWS Certified Machine Learning - Specialty
"""


def _build_test_store(text: str = SAMPLE_TEXT, min_score: float = 0.0) -> CVVectorStore:
    sections = split_into_sections(text)
    chunks = chunk_cv_sections(sections, source_name="test_cv.pdf", chunk_size=400, chunk_overlap=50)
    processed = ProcessedCV(
        source_name="test_cv.pdf",
        file_type="pdf",
        raw_text=text,
        cleaned_text=text,
        sections=sections,
        chunks=chunks,
    )
    return CVVectorStore.from_processed_cv(
        processed,
        embeddings=DeterministicFakeEmbedding(size=64),
        config=CVAgentConfig(min_relevance_score=min_score),
    )


def test_calculate_experience_summary_sequential_and_overlapping():
    seq_text = "Role A | Jan 2020 - Dec 2021\nRole B | Jan 2022 - Dec 2022"
    seq_summary = calculate_experience_summary(seq_text, today=date(2025, 1, 1))
    assert seq_summary["total_months"] == 36
    assert seq_summary["total_years"] == 3.0
    assert seq_summary["formatted"] == "3 years"

    # Overlapping ranges (2021-2023 and 2022-2024) should merge to Jan 2021 - Dec 2024 (48 months).
    overlap_text = "Full-time | Jan 2021 - Dec 2023\nFreelance | Jan 2022 - Dec 2024"
    overlap_summary = calculate_experience_summary(overlap_text, today=date(2025, 1, 1))
    assert overlap_summary["total_months"] == 48
    assert overlap_summary["formatted"] == "4 years"

    # Comma-separated month/year and Ongoing end date
    comma_text = "Engineer | Jan, 2024 - Ongoing"
    comma_summary = calculate_experience_summary(comma_text, today=date(2024, 6, 1))
    assert comma_summary["total_months"] == 6


def test_skill_extractor_avoids_false_positive_on_lowercase_go():
    store = _build_test_store(
        text="Summary\nReady to go on fast-paced Python projects.\nSkills\nPython, SQL"
    )
    tools = {t.name: t for t in create_cv_tools(store)}
    out = tools["skill_extractor"].invoke({"category": "technical"})
    assert "Python" in out
    assert "Go" not in out


def test_all_five_tools_return_grounded_results():
    store = _build_test_store()
    tools = {t.name: t for t in create_cv_tools(store)}

    assert set(tools.keys()) == {
        "cv_retriever",
        "skill_extractor",
        "experience_analyzer",
        "project_finder",
        "education_lookup",
    }

    skills_out = tools["skill_extractor"].invoke({"category": "all"})
    assert "Python" in skills_out
    assert "LangChain" in skills_out
    assert "Leadership" in skills_out

    tech_only = tools["skill_extractor"].invoke({"category": "technical"})
    assert "Technical Skills Detected" in tech_only
    assert "Non-Technical / Soft Skills Detected" not in tech_only

    exp_out = tools["experience_analyzer"].invoke({"role_or_company_query": "NovaMind"})
    assert "4 years" in exp_out
    assert "NovaMind" in exp_out

    proj_out = tools["project_finder"].invoke({"topic_query": "Contract"})
    assert "Contract Intelligence Agent" in proj_out

    edu_out = tools["education_lookup"].invoke({"query": "degree"})
    assert "NIT Trichy" in edu_out
    assert "AWS Certified Machine Learning" in edu_out

    ret_out = tools["cv_retriever"].invoke({"query": "AI Engineer RAG"})
    assert "Match 1" in ret_out


def test_cv_retriever_handles_unavailable_information():
    store = _build_test_store(min_score=0.99)
    tools = {t.name: t for t in create_cv_tools(store)}
    out = tools["cv_retriever"].invoke({"query": "candidate passport number"})
    assert "NO_RELEVANT_INFORMATION_FOUND" in out


def test_experience_analyzer_fresher_cv_fallback_and_no_experience_handling():
    # Fresher CV with an internship under an unconventional section and strict min_score.
    intern_cv = (
        "Career Objective\nFinal-year student.\n\n"
        "Academic & Personal Projects\n"
        "Software Intern | TechCorp | Jan 2024 - Jun 2024\n"
        "- Built FastAPI endpoints.\n\n"
        "Education\nB.E. CSE | 2020 - 2024"
    )
    store_with_intern = _build_test_store(text=intern_cv, min_score=0.99)
    tools_intern = {t.name: t for t in create_cv_tools(store_with_intern)}
    intern_out = tools_intern["experience_analyzer"].invoke({"role_or_company_query": ""})
    assert "6 months" in intern_out
    assert "TechCorp" in intern_out

    # Fresher CV with zero work/internship lines should return NO_RELEVANT_INFORMATION_FOUND
    # with available section context, without counting Education years as work experience.
    fresher_cv = (
        "Summary\nComputer science graduate.\n\n"
        "Skills\nPython, SQL\n\n"
        "Education\nB.E. CSE | 2020 - 2024"
    )
    store_fresher = _build_test_store(text=fresher_cv, min_score=0.99)
    tools_fresher = {t.name: t for t in create_cv_tools(store_fresher)}
    fresher_out = tools_fresher["experience_analyzer"].invoke({"role_or_company_query": ""})
    assert "NO_RELEVANT_INFORMATION_FOUND" in fresher_out
    assert "education" in fresher_out.lower()

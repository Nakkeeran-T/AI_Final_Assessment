# TASK 3: AI Agent for CV Analysis

**Assigned to:** Nakkeeran Tamilmani

A modular, RAG-based AI Agent built with **Python, LangChain, Groq, HuggingFace Embeddings, and FAISS** that ingests uploaded CVs (`PDF` / `DOCX`), stores uploaded resumes in `data/uploads/`, displays extracted resume sections in the UI, dynamically selects single or multiple specialized tools based on user intent, and answers questions strictly from the CV.

---

## Project Structure

```
D:\AI Final Assignment\
├── app.py                     # Streamlit interactive web UI (Q&A + Resume Data viewer)
├── cli.py                     # CLI runner (single-shot & interactive chat)
├── pyproject.toml             # Project metadata and pytest configuration
├── requirements.txt           # Python dependencies
├── .env.example               # Environment variable template (GROQ_API_KEY)
├── .gitignore                 # Git ignore rules
├── README.md                  # Documentation
├── src/
│   └── cv_agent/
│       ├── __init__.py
│       ├── config.py          # Model, embedding, and chunking settings
│       ├── cv_processor.py    # PDF/DOCX extraction, cleaning, section detection, chunking
│       ├── vector_store.py    # HuggingFace embeddings + FAISS vector store & similarity search
│       ├── tools.py           # 5 LangChain tools (Retriever, Skills, Experience, Projects, Education)
│       └── agent.py           # LangChain tool-calling agent with Groq LLM & trace extraction
├── data/
│   └── uploads/               # Saved user-uploaded PDF/DOCX resumes
└── tests/
    ├── test_cv_processor.py
    ├── test_vector_store.py
    ├── test_tools.py
    └── test_agent.py
```

---

## Core Features

### 1. CV Processing (`src/cv_agent/cv_processor.py`)
- Accepts **PDF** (`pypdf`) and **DOCX** (`python-docx`, including both paragraphs and tables).
- Cleans extracted text (normalizes line breaks, bullet symbols, whitespace, and hyphenated word wraps).
- Detects canonical CV sections (`summary`, `skills`, `experience`, `projects`, `education`, `certifications`, `achievements`).
- Splits text into overlapping `RecursiveCharacterTextSplitter` chunks tagged with section metadata.

### 2. RAG Retrieval (`src/cv_agent/vector_store.py`)
- Generates normalized embeddings using `sentence-transformers/all-MiniLM-L6-v2` via `HuggingFaceEmbeddings`.
- Stores chunks in a **FAISS** vector database (`save_local` / `load_local` supported).
- Performs cosine-similarity semantic search with optional section filtering and minimum relevance thresholding to detect unavailable/out-of-scope queries.

### 3. Multi-Tool Integration (`src/cv_agent/tools.py`)
1. `cv_retriever` — Semantic search across all CV chunks for general/profile queries.
2. `skill_extractor` — Identifies and categorizes technical vs. non-technical/soft skills.
3. `experience_analyzer` — Retrieves work history and calculates overlap-adjusted total & per-role experience from date ranges.
4. `project_finder` — Retrieves and summarizes projects and tech stacks (with optional topic filtering).
5. `education_lookup` — Extracts academic degrees, institutions, GPA, and certifications.

### 4. LangChain + Groq Agent (`src/cv_agent/agent.py`)
- Uses `langchain.agents.create_agent` with `ChatGroq` (`openai/gpt-oss-120b` default).
- Understands query intent, selects single or multiple tools dynamically, and records full tool call traces (`ToolTrace`).
- Strictly grounded: reports clearly when requested information is not present in the uploaded CV.

---

## Setup & Usage

### 1. Configure Environment
```powershell
.\venv\Scripts\Activate.ps1
copy .env.example .env
# Edit .env and set your GROQ_API_KEY
```

### 2. Run the Streamlit Web App
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
Upload any `.pdf` or `.docx` resume in the main area or sidebar. The uploaded file is saved in `data/uploads/`, its parsed sections, full extracted text, and chunks are displayed in the **Resume Data** tab, and you can ask questions in the **Ask AI Agent** tab.

### 3. Run the CLI
Single question:
```powershell
.\venv\Scripts\python.exe cli.py --cv path\to\your_resume.pdf -q "Summarize skills and total work experience"
```
Interactive mode:
```powershell
.\venv\Scripts\python.exe cli.py --cv path\to\your_resume.docx
```

### 4. Run Automated Tests
```powershell
.\venv\Scripts\pytest.exe -v
```

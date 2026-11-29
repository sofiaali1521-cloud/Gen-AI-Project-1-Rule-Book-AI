# StudyMate AI

**StudyMate AI** is an AI-powered, Retrieval-Augmented Generation (RAG) study and exam-preparation assistant built with **FastAPI**, **FAISS**, **Google Gemini (`google-genai` SDK)**, and **Bootstrap 5**. Upload lecture notes, textbooks, syllabi, or research papers in **PDF**, **DOCX**, and **TXT** formats to ask grounded questions, generate practice quizzes, and build exam cheat sheets—complete with clickable `[Source N]` citations, page numbers, and relevance scores.

---

## Key Features

- **Multi-Format Study Material Ingestion**: Drag-and-drop or browse `.pdf`, `.docx`, and `.txt` files with size & magic-byte validation, text cleaning, chapter/unit/lecture heading detection, and overlapping chunking.
- **Semantic RAG Pipeline**: Generates L2-normalized embeddings with Google Gemini (`gemini-embedding-001`) and indexes them in a persistent local **FAISS** vector store (`IndexFlatIP`).
- **6 Specialized Study Modes**:
  - **Ask Notes** — Direct, strictly grounded answers with inline citations.
  - **Explain Concept** — Beginner-friendly explanations of complex theories, proofs, and jargon.
  - **Chapter Summary** — Structured study notes with Overview, Core Concepts, Formulas, and Takeaways.
  - **Compare Topics** — Side-by-side comparison of two concepts, methods, or chapters.
  - **Practice Quiz** — Generates 4–5 exam-style MCQs and short-answer questions with a cited answer key.
  - **Exam Cheat Sheet** — Extracts high-yield definitions, formulas, dates, and common pitfalls.
- **Anti-Hallucination & Prompt-Injection Defense**: Explicitly responds `"I couldn't find this information in your uploaded study materials."` when answers are missing from retrieved excerpts, and isolates document text inside `<untrusted_study_context>` tags.
- **Emerald / Teal Glassmorphism UI**: Responsive 3-column workspace with study session history, document preview, active-document filtering, and clickable citation badges.

---

## Project Structure

```text
StudyMate-AI/
├── backend/
│   ├── app.py                  # FastAPI entrypoint, endpoints, rate limiting, security headers
│   ├── config.py               # Environment configuration via python-dotenv
│   ├── gemini_service.py       # Official google-genai SDK wrapper (generation + embeddings)
│   ├── document_processor.py   # PDF, DOCX, TXT validation, extraction, cleaning, chunking
│   ├── vector_store.py         # Persistent FAISS index and document metadata store
│   ├── rag_engine.py           # RAG retrieval, prompt-injection defense, and 6 study modes
│   ├── chat_service.py         # Persistent multi-session study history
│   ├── tests/
│   │   └── test_app.py         # Automated pytest suite (offline, mocked Gemini)
│   └── requirements.txt        # Python dependencies
├── frontend/
│   ├── index.html              # Responsive Bootstrap 5 UI
│   ├── style.css               # Emerald / Teal dark glassmorphism theme
│   └── script.js               # Interactive frontend controller
├── uploads/                    # Uploaded study files (gitignored)
├── vector_db/                  # Persisted FAISS index, chunks, and chat history (gitignored)
├── .env.example                # Template environment configuration
├── .gitignore
└── README.md
```

---

## Installation & Setup

### 1. Create a Virtual Environment & Install Dependencies
```bash
cd StudyMate-AI
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
```

### 2. Configure Environment Variables
```bash
cp .env.example .env
```
Edit `.env` and add your Google Gemini API key:
```env
GEMINI_API_KEY=YOUR_GEMINI_API_KEY
GEMINI_MODEL=gemini-4-hydrogen
GEMINI_FALLBACK_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

### 3. Run Locally
```bash
cd backend
../.venv/bin/uvicorn app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/docs` for Swagger API docs).

### 4. Run Tests
```bash
cd backend
../.venv/bin/pytest -v
```

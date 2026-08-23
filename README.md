# ResearchMate — Agentic Research Paper Assistant

ResearchMate is a college-ready AI research paper assistant built with:

- LangGraph for agentic routing
- LangChain for LLM/RAG integration
- Gemini LLM
- ChromaDB for vector search
- FastAPI backend
- HTML/CSS/JavaScript frontend
- PDF text extraction with PyPDF

## Features

1. Upload one or more research papers.
2. Ask questions grounded in uploaded papers.
3. Summarize papers.
4. Compare multiple uploaded papers.
5. Identify possible research gaps.
6. Generate a quiz from the papers.
7. Display source references for RAG answers.
8. LangGraph routes requests to different agent nodes.

## Architecture

User -> FastAPI -> LangGraph
                     |
       +-------------+-------------+
       |             |             |
      QA         Summary       Compare/Gap/Quiz
       |             |             |
       +-------------+-------------+
                     |
                  RAG
                     |
                ChromaDB
                     |
                  Gemini

## Run locally

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your Gemini API key.

Then:

```bash
uvicorn app:app --reload
```

Open:

http://localhost:8000

## Render

Build Command:

```bash
pip install -r requirements.txt
```

Start Command:

```bash
uvicorn app:app --host 0.0.0.0 --port $PORT
```

Add this Render environment variable:

```text
GEMINI_API_KEY=your_key
```

Do NOT upload `.env` or API keys to GitHub.

## College demonstration

Upload two or three papers and demonstrate:

- "Summarize this paper"
- "What methodology was used?"
- "Compare the uploaded papers"
- "Find possible research gaps"
- "Generate a quiz"

The system is designed as an educational/research assistant, not as a replacement for peer review or expert judgment.

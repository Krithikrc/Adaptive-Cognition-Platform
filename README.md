# Adaptive Cognition Platform

An AI-powered learning path generator that creates personalized study roadmaps, adapts content to your learning style, and tracks progress with an interactive AI tutor.

## Features

- **Personalized Learning Paths:** Generates milestone-based curricula tailored to topic, skill level, duration, weekly commitment, and learning style.
- **Multi-Provider AI & Hybrid RAG:** Supports Google Gemini and OpenAI alongside ChromaDB, FAISS, BM25 search, and reranking.
- **Interactive AI Tutor:** Conversational chat assistant with path context, lesson generation, and live progress streaming.
- **Auth & Progress Tracking:** Email/password and Google OAuth login, saved paths dashboard, and milestone/resource completion tracking.
- **Dual UI:** Modern React + Vite frontend (`frontend/`) and built-in Flask web interface (`web_app/`).

## Tech Stack

- **Backend:** Python, Flask, SQLAlchemy, Flask-Login, Flask-Dance, RQ (with local thread fallback)
- **Frontend:** React 18, Vite, Tailwind CSS, Radix UI, Axios
- **AI & RAG:** LangChain, Pydantic, Google Gemini / OpenAI APIs, ChromaDB, FAISS, BM25, Sentence-Transformers
- **Database & Cache:** SQLite (local) / PostgreSQL (prod), optional Redis + local file cache

## Quick Start

### 1. Backend Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Copy `.env.example` to `.env`, add your `GOOGLE_API_KEY` (or `OPENAI_API_KEY`) and `FLASK_SECRET_KEY`, then run:

```bash
python initialize_db.py
python -m backend.app
```

Backend runs at `http://localhost:5000`.

### 2. React Frontend (Optional)

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Frontend runs at `http://localhost:3000`.

## Project Structure

```text
├── backend/       # Flask API server & async task routes
├── frontend/      # React + Vite + Tailwind CSS UI
├── web_app/       # Flask app, auth, database models & Jinja2 templates
├── worker/        # Background worker tasks
├── src/           # AI orchestration, agents, RAG & services
├── migrations/    # Database migrations
├── tests/         # Test suite
└── config.py      # App configuration
```

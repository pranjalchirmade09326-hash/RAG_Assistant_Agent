# RAG Knowledge & Workflow Assistant Agent

End-to-end Agentic RAG application built with **Python, LangChain, ChromaDB, FastAPI, SQLite, and React.js (Vite)**.

## Features
- Document upload (`.pdf`, `.txt`, `.md`) with chunking and ChromaDB semantic vector indexing.
- LangChain tool-calling agent combining `search_knowledge_base` (RAG with citations) and `draft_support_ticket` (automated workflow ticketing).
- Async FastAPI endpoints with persistent SQLite session memory and ticket storage.
- Responsive React.js chat UI with session history, doc uploader, and live drafted tickets panel.

## How to Run (Windows PowerShell)

### 1. Backend
```powershell
cd rag-workflow-agent\backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and add your OPENAI_API_KEY
uvicorn main:app --reload --port 8000
```

### 2. Frontend (New Terminal)
```powershell
cd rag-workflow-agent\frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.

# Agentic Knowledge Base

An intermediate document-grounded question-answering backend. Upload text or Markdown documents, split them into overlapping chunks, embed them, retrieve relevant passages, and answer with source references.

## Stack
FastAPI · LangChain text splitters · ChromaDB · OpenAI embeddings/chat · Pydantic.

## Run
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
uvicorn app.main:app --reload
```
Visit http://127.0.0.1:8000/docs. Set `OPENAI_API_KEY` in `.env`. Chroma persists vectors under `./chroma_data`.

## API
- POST `/documents` — JSON body: `{"title":"Guide","text":"Your source text..." }`
- POST `/ask` — JSON body: `{"question":"What does the guide say?"}`
- GET `/documents` — list ingested document metadata.
- GET `/health` — health check.

The answer endpoint retrieves passages first and instructs the model to answer only from those passages. If the sources do not contain the answer, it should say so. Source IDs and excerpts are returned alongside the answer.

## Important
This is a learning MVP. Add authentication, file-type and size validation, tenant isolation, deletion/re-indexing, prompt-injection defenses, retrieval evaluation, and rate limiting before production use. Treat uploaded documents as untrusted data.

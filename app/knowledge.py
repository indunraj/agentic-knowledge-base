import os
from uuid import uuid4
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

class KnowledgeBase:
    def __init__(self):
        self.client = chromadb.PersistentClient(path=os.getenv("CHROMA_PATH", "./chroma_data"))
        self.collection = self.client.get_or_create_collection("knowledge")
        self.openai = OpenAI()
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=int(os.getenv("CHUNK_SIZE", "700")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "100")),
            separators=["\n\n", "\n", ". ", " ", ""]
        )

    def _embed(self, texts: list[str]) -> list[list[float]]:
        model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        result = self.openai.embeddings.create(model=model, input=texts)
        return [item.embedding for item in result.data]

    def add_document(self, title: str, text: str) -> dict:
        chunks = self.splitter.split_text(text)
        if not chunks:
            raise ValueError("Document contains no usable text")
        ids = [str(uuid4()) for _ in chunks]
        embeddings = self._embed(chunks)
        self.collection.add(
            ids=ids, documents=chunks, embeddings=embeddings,
            metadatas=[{"title": title, "chunk": i} for i in range(len(chunks))]
        )
        return {"title": title, "chunks_added": len(chunks)}

    def list_documents(self) -> list[dict]:
        rows = self.collection.get(include=["metadatas"])
        seen = {}
        for metadata in rows.get("metadatas") or []:
            title = metadata.get("title", "Untitled")
            seen[title] = seen.get(title, 0) + 1
        return [{"title": title, "chunks": count} for title, count in sorted(seen.items())]

    def retrieve(self, question: str, k: int = 4) -> list[dict]:
        vector = self._embed([question])[0]
        result = self.collection.query(query_embeddings=[vector], n_results=k)
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        ids = result.get("ids", [[]])[0]
        return [{"id": ids[i], "text": docs[i], "title": metas[i].get("title", "Untitled")} for i in range(len(docs))]

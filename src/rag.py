import os
from typing import List, Tuple
import chromadb
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document
from src.config import GEMINI_API_KEY, EMBEDDING_MODEL, CHROMA_DIR

COLLECTION_NAME = "researchmate_papers"

def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)

def _embeddings():
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY is not configured.")
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=GEMINI_API_KEY,
    )

def get_collection():
    return _client().get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

def clear_documents():
    client = _client()
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

def add_documents(documents: List[Document]):
    if not documents:
        return 0

    collection = get_collection()
    embeddings = _embeddings()
    texts = [d.page_content for d in documents]
    vectors = embeddings.embed_documents(texts)

    ids = []
    metadatas = []
    for i, doc in enumerate(documents):
        src = str(doc.metadata.get("source", "unknown"))
        page = str(doc.metadata.get("page", ""))
        ids.append(f"{src}-{page}-{i}".replace(" ", "_"))
        metadatas.append({
            "source": src,
            "page": page,
        })

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors,
        metadatas=metadatas,
    )
    return len(documents)

def retrieve(query: str, k: int = 6) -> Tuple[str, list]:
    collection = get_collection()
    count = collection.count()
    if count == 0:
        return "", []

    embeddings = _embeddings()
    qvec = embeddings.embed_query(query)
    result = collection.query(
        query_embeddings=[qvec],
        n_results=min(k, count),
        include=["documents", "metadatas", "distances"],
    )

    docs = result.get("documents", [[]])[0]
    metas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    sources = []
    context_parts = []
    for doc, meta, distance in zip(docs, metas, distances):
        source = meta.get("source", "unknown")
        page = meta.get("page", "?")
        context_parts.append(f"[Source: {source}, page {page}]\n{doc}")
        sources.append({
            "source": source,
            "page": page,
            "distance": round(float(distance), 4),
        })

    return "\n\n".join(context_parts), sources

def list_indexed_files():
    collection = get_collection()
    result = collection.get(include=["metadatas"])
    names = sorted({
        m.get("source") for m in result.get("metadatas", [])
        if m and m.get("source")
    })
    return names

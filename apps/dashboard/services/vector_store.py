"""
Base vectorielle Chroma : réglementation + historique des marchés + corpus PDF.
"""
import chromadb
from django.conf import settings
from pathlib import Path
from .embeddings_service import embeddings_service

CHROMA_DIR = Path(settings.BASE_DIR) / "rag_store"
CHROMA_DIR.mkdir(exist_ok=True)

_client = chromadb.PersistentClient(path=str(CHROMA_DIR))

REGLEMENTATION_COLLECTION = "reglementation_marches"
HISTORIQUE_COLLECTION = "historique_marches"
CORPUS_PDF_COLLECTION = "corpus_pdf_marches"


def get_collection(name):
    return _client.get_or_create_collection(name=name)


def index_documents(collection_name, ids, texts, metadatas):
    collection = get_collection(collection_name)
    embeddings = embeddings_service.embed_batch(texts)
    collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)


def query_collection(collection_name, query_text, n_results=5, embed_fn=None, where=None):
    collection = get_collection(collection_name)
    if collection.count() == 0:
        return []
    if embed_fn is not None:
        query_embedding = embed_fn(query_text)
    else:
        query_embedding = embeddings_service.embed(query_text)
    params = {"query_embeddings": [query_embedding], "n_results": min(n_results, collection.count())}
    if where:
        params["where"] = where
    results = collection.query(**params)
    ids = results.get("ids", [[]])[0]
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    return [
        {"id": i, "text": d, "metadata": m, "score": 1 - dist}
        for i, d, m, dist in zip(ids, docs, metas, distances)
    ]
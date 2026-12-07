"""
Service RAG basé sur les fichiers :

data/faiss_rag/
├── documents.json
├── embeddings.npy
└── metadata.json

Les embeddings sont interrogés avec multilingual-e5-base.
"""

import json
import logging
from pathlib import Path

import numpy as np

from django.conf import settings

from .e5_embeddings_service import embed_query

logger = logging.getLogger(__name__)


# ============================================================
# CHEMIN DU RAG FAISS
# ============================================================

FAISS_RAG_DIR = Path(settings.BASE_DIR) / "data" / "faiss_rag"

DOCUMENTS_PATH = FAISS_RAG_DIR / "documents.json"
EMBEDDINGS_PATH = FAISS_RAG_DIR / "embeddings.npy"
METADATA_PATH = FAISS_RAG_DIR / "metadata.json"


# ============================================================
# CACHE
# ============================================================

_documents = None
_embeddings = None
_metadata = None


# ============================================================
# CHARGEMENT
# ============================================================

def load_faiss_data():
    """
    Charge les documents, embeddings et métadonnées une seule fois.
    """

    global _documents
    global _embeddings
    global _metadata

    if _documents is not None and _embeddings is not None:
        return _documents, _embeddings, _metadata

    logger.info("Chargement du RAG FAISS...")

    # --------------------------------------------------------
    # Vérification des fichiers
    # --------------------------------------------------------

    if not DOCUMENTS_PATH.exists():
        raise FileNotFoundError(
            f"documents.json introuvable : {DOCUMENTS_PATH}"
        )

    if not EMBEDDINGS_PATH.exists():
        raise FileNotFoundError(
            f"embeddings.npy introuvable : {EMBEDDINGS_PATH}"
        )

    # --------------------------------------------------------
    # Documents
    # --------------------------------------------------------

    with open(DOCUMENTS_PATH, "r", encoding="utf-8") as f:
        _documents = json.load(f)

    # Certains JSON peuvent contenir directement une liste,
    # d'autres un dictionnaire.
    if isinstance(_documents, dict):

        if "documents" in _documents:
            _documents = _documents["documents"]

        elif "data" in _documents:
            _documents = _documents["data"]

        else:
            # On essaie de récupérer les valeurs
            _documents = list(_documents.values())

    # --------------------------------------------------------
    # Embeddings
    # --------------------------------------------------------

    _embeddings = np.load(
        EMBEDDINGS_PATH,
        allow_pickle=False
    )

    _embeddings = np.asarray(
        _embeddings,
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Métadonnées
    # --------------------------------------------------------

    if METADATA_PATH.exists():

        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            _metadata = json.load(f)

        if isinstance(_metadata, dict):

            if "metadata" in _metadata:
                _metadata = _metadata["metadata"]

            elif "data" in _metadata:
                _metadata = _metadata["data"]

            else:
                _metadata = list(_metadata.values())

    else:
        _metadata = [{} for _ in _documents]

    # --------------------------------------------------------
    # Vérifications
    # --------------------------------------------------------

    if len(_documents) != len(_embeddings):

        raise ValueError(
            f"Incohérence RAG : "
            f"{len(_documents)} documents mais "
            f"{len(_embeddings)} embeddings."
        )

    if len(_metadata) != len(_documents):

        logger.warning(
            "Nombre de métadonnées différent du nombre de documents. "
            "Des métadonnées vides seront utilisées."
        )

        _metadata = [
            _metadata[i] if i < len(_metadata) else {}
            for i in range(len(_documents))
        ]

    # --------------------------------------------------------
    # Normalisation
    # --------------------------------------------------------
    #
    # Pour utiliser le produit scalaire comme similarité
    # cosinus, on normalise les embeddings.
    # --------------------------------------------------------

    norms = np.linalg.norm(
        _embeddings,
        axis=1,
        keepdims=True
    )

    norms[norms == 0] = 1

    _embeddings = _embeddings / norms

    logger.info(
        f"✅ RAG FAISS chargé : "
        f"{len(_documents)} documents | "
        f"dimension = {_embeddings.shape[1]}"
    )

    return _documents, _embeddings, _metadata


# ============================================================
# RECHERCHE
# ============================================================

def search_faiss(
    query: str,
    top_k: int = 5,
    min_score: float = 0.25
):
    """
    Recherche les passages les plus similaires à la question.

    Utilise :

        query → E5 → embedding
        embedding → cosine similarity
        → documents.json

    Retourne une liste de résultats.
    """

    documents, embeddings, metadata = load_faiss_data()

    if not query or not query.strip():
        return []

    # --------------------------------------------------------
    # Embedding de la question
    # --------------------------------------------------------

    query_vector = np.asarray(
        embed_query(query),
        dtype=np.float32
    )

    # --------------------------------------------------------
    # Normalisation
    # --------------------------------------------------------

    norm = np.linalg.norm(query_vector)

    if norm == 0:
        return []

    query_vector = query_vector / norm

    # --------------------------------------------------------
    # Similarité cosinus
    #
    # Comme les deux vecteurs sont normalisés :
    #
    # cosine_similarity = produit scalaire
    # --------------------------------------------------------

    scores = np.dot(
        embeddings,
        query_vector
    )

    # --------------------------------------------------------
    # Trier du plus pertinent au moins pertinent
    # --------------------------------------------------------

    top_k = min(
        top_k,
        len(scores)
    )

    indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for idx in indices:

        score = float(scores[idx])

        if score < min_score:
            continue

        results.append({
            "index": int(idx),
            "text": documents[idx],
            "metadata": metadata[idx] if idx < len(metadata) else {},
            "score": score,
        })

    logger.info(
        f"Recherche FAISS : '{query[:100]}' → "
        f"{len(results)} résultats"
    )

    return results


# ============================================================
# DEBUG
# ============================================================

def get_faiss_stats():
    """
    Retourne des informations sur la base RAG.
    """

    documents, embeddings, metadata = load_faiss_data()

    return {
        "directory": str(FAISS_RAG_DIR),
        "documents": len(documents),
        "embeddings": len(embeddings),
        "dimension": int(embeddings.shape[1]),
        "metadata": len(metadata),
    }


def reload_faiss():
    """
    Force le rechargement des fichiers.
    Utile après avoir remplacé documents.json / embeddings.npy.
    """

    global _documents
    global _embeddings
    global _metadata

    _documents = None
    _embeddings = None
    _metadata = None

    return load_faiss_data()
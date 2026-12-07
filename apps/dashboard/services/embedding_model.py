"""
Modèle d'embeddings UNIQUE pour tout Athena — même approche que le détecteur de plagiat :
- un seul petit modèle multilingue (paraphrase-multilingual-MiniLM-L12-v2, 384 dim) ;
- stocké dans le projet (data/models/), chargé en local sans accès réseau ;
- une seule instance par processus ; vecteurs normalisés (cosinus = produit scalaire) ;
- cache des requêtes déjà encodées.

Modèle configurable dans .env : EMBEDDING_MODEL_NAME / EMBEDDING_MODEL_DIR.
Après un changement de modèle : python manage.py rebuild_embeddings
"""
import logging
import os
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from django.conf import settings

MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
_dir = Path(os.getenv("EMBEDDING_MODEL_DIR", "data/models/paraphrase-multilingual-MiniLM-L12-v2"))
MODEL_DIR = _dir if _dir.is_absolute() else Path(settings.BASE_DIR) / _dir

logger = logging.getLogger(__name__)

_model = None
_lock = threading.Lock()


def _local_ready() -> bool:
    return (MODEL_DIR / "modules.json").is_file()


def get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from sentence_transformers import SentenceTransformer
                if _local_ready():
                    try:
                        _model = SentenceTransformer(str(MODEL_DIR), local_files_only=True)
                    except Exception as e:  # copie locale illisible par cette version
                        logger.warning("Copie locale du modèle illisible (%s) : re-téléchargement.", e)
                if _model is None:
                    # Téléchargement unique puis sauvegarde dans le projet (format de CE venv)
                    _model = SentenceTransformer(MODEL_NAME)
                    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
                    _model.save(str(MODEL_DIR))
    return _model


def dimension() -> int:
    m = get_model()
    f = getattr(m, "get_embedding_dimension", None) or m.get_sentence_embedding_dimension
    return int(f())


@lru_cache(maxsize=1024)
def _embed_cached(text: str) -> tuple:
    vec = get_model().encode([text], normalize_embeddings=True, convert_to_numpy=True,
                             show_progress_bar=False)
    return tuple(vec[0].astype(np.float32).tolist())


def embed_query(text: str) -> list:
    return list(_embed_cached(str(text or "").strip()))


def embed_texts(texts, batch_size: int = 64, show_progress_bar: bool = False) -> np.ndarray:
    if not texts:
        return np.zeros((0, dimension()), dtype=np.float32)
    vecs = get_model().encode(
        [str(t or "") for t in texts], batch_size=batch_size,
        normalize_embeddings=True, convert_to_numpy=True,
        show_progress_bar=show_progress_bar,
    )
    return vecs.astype(np.float32)

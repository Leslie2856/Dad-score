"""
Compatibilité : ancien service E5. Redirige vers le modèle d'embeddings unique
(voir embedding_model.py), sans préfixes query:/passage:.
"""
import logging
import numpy as np
from .embedding_model import get_model, embed_query, embed_texts, MODEL_NAME  # noqa: F401

logger = logging.getLogger(__name__)


def embed_passages(texts: list) -> list:
    return embed_texts(texts, batch_size=64, show_progress_bar=True).tolist()


def embed_passages_without_prefix(texts: list) -> list:
    return embed_passages(texts)


def check_embeddings_compatibility():
    """Vérifie que l'index FAISS a la même dimension que le modèle courant."""
    try:
        from .faiss_rag_service import EMBEDDINGS_PATH
        from .embedding_model import dimension
        if not EMBEDDINGS_PATH.exists():
            return None  # corpus absent : rien à vérifier (déjà signalé au démarrage)
        stored = np.load(EMBEDDINGS_PATH, mmap_mode="r")
        ok = stored.shape[1] == dimension()
        if not ok:
            logger.error("Index FAISS (dim %s) incompatible avec le modèle (dim %s) : "
                         "lancez python manage.py rebuild_embeddings", stored.shape[1], dimension())
        return ok
    except Exception as e:
        logger.exception(f"Erreur compatibilité embeddings : {e}")
        return None

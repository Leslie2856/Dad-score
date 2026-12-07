"""
Compatibilité : ancien service BGE-M3. Redirige vers le modèle d'embeddings unique
(voir embedding_model.py) — plus aucun chargement de BGE-M3.
"""
from .embedding_model import get_model, embed_query, MODEL_NAME  # noqa: F401

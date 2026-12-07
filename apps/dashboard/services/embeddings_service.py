"""
Service d'embeddings (n'utilise pas Ollama) — délègue au modèle unique embedding_model.
"""
from .embedding_model import embed_query, embed_texts, MODEL_NAME


class EmbeddingsService:
    def __init__(self):
        self.model = MODEL_NAME

    def embed(self, text: str) -> list:
        return embed_query(text)

    def embed_batch(self, texts: list, batch_size: int = 64) -> list:
        return embed_texts(texts, batch_size=batch_size).tolist()


embeddings_service = EmbeddingsService()

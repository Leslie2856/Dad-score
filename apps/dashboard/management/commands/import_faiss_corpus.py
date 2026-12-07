"""
Importe les embeddings déjà calculés sur Kaggle (documents.json, metadata.json,
embeddings.npy) directement dans Chroma, sans ré-encoder.
Usage : python manage.py import_faiss_corpus --dir data\faiss_rag
"""
import json
import numpy as np
from pathlib import Path
from django.core.management.base import BaseCommand
from apps.dashboard.services.vector_store import get_collection, CORPUS_PDF_COLLECTION


class Command(BaseCommand):
    help = "Importe un corpus FAISS pré-calculé (Kaggle) dans Chroma"

    def add_arguments(self, parser):
        parser.add_argument("--dir", type=str, required=True)
        parser.add_argument("--batch-size", type=int, default=500)

    def handle(self, *args, **options):
        folder = Path(options["dir"])

        with open(folder / "documents.json", encoding="utf-8") as f:
            documents = json.load(f)
        with open(folder / "metadata.json", encoding="utf-8") as f:
            metadatas = json.load(f)
        embeddings = np.load(folder / "embeddings.npy")

        assert len(documents) == len(metadatas) == embeddings.shape[0], "Tailles incohérentes entre les fichiers"

        collection = get_collection(CORPUS_PDF_COLLECTION)
        # Repart de zéro pour éviter de mélanger avec d'anciennes données incohérentes
        try:
            collection.delete(where={})
        except Exception:
            pass

        batch_size = options["batch_size"]
        total = len(documents)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_ids = [f"corpus_{i}" for i in range(start, end)]
            batch_docs = documents[start:end]
            batch_metas = metadatas[start:end]
            batch_embeds = embeddings[start:end].tolist()

            collection.upsert(
                ids=batch_ids,
                embeddings=batch_embeds,
                documents=batch_docs,
                metadatas=batch_metas,
            )
            self.stdout.write(f"{end}/{total} chunks importés")

        self.stdout.write(self.style.SUCCESS(f"Import terminé : {total} chunks dans '{CORPUS_PDF_COLLECTION}'"))
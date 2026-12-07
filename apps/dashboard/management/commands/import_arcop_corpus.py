"""
Importe le corpus réglementaire ARCOP (embeddings BGE-M3 précalculés sur Kaggle)
dans Chroma, sans ré-encoder. Le texte est dans arcop_metadata.json (champ 'text'),
pas de documents.json séparé pour ce corpus.
Usage : python manage.py import_arcop_corpus --dir data\arcop
"""
import json
import numpy as np
from pathlib import Path
from django.core.management.base import BaseCommand
from apps.dashboard.services.vector_store import get_collection, REGLEMENTATION_COLLECTION


class Command(BaseCommand):
    help = "Importe le corpus réglementaire ARCOP (BGE-M3) dans Chroma"

    def add_arguments(self, parser):
        parser.add_argument("--dir", type=str, required=True)
        parser.add_argument("--batch-size", type=int, default=500)

    def handle(self, *args, **options):
        folder = Path(options["dir"])

        with open(folder / "arcop_metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)
        embeddings = np.load(folder / "arcop_embeddings.npy")

        assert len(metadata) == embeddings.shape[0], "Tailles incohérentes entre metadata et embeddings"

        documents = [m.get("text", "") for m in metadata]
        metadatas = [
            {
                "filename": m.get("filename", ""),
                "document_type": m.get("document_type", ""),
                "chunk_id": m.get("chunk_id", 0),
            }
            for m in metadata
        ]

        collection = get_collection(REGLEMENTATION_COLLECTION)
        try:
            collection.delete(where={})
        except Exception:
            pass

        batch_size = options["batch_size"]
        total = len(documents)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch_ids = [f"arcop_{i}" for i in range(start, end)]
            collection.upsert(
                ids=batch_ids,
                embeddings=embeddings[start:end].tolist(),
                documents=documents[start:end],
                metadatas=metadatas[start:end],
            )
            self.stdout.write(f"{end}/{total} chunks importés")

        self.stdout.write(self.style.SUCCESS(f"Import terminé : {total} chunks dans '{REGLEMENTATION_COLLECTION}'"))
"""
Recalcule TOUS les index vectoriels d'Athena avec le modèle d'embeddings unique
(paraphrase-multilingual-MiniLM-L12-v2, comme le détecteur de plagiat) :
  - Chroma « reglementation_marches » (textes ARCOP)
  - Chroma « historique_marches » (marchés historiques)
  - corpus FAISS data/faiss_rag/embeddings.npy (l'ancien fichier E5 est conservé en *_backup.npy)

Les textes déjà stockés sont réutilisés : rien n'est ré-extrait.
Usage : python manage.py rebuild_embeddings            (tout)
        python manage.py rebuild_embeddings --only faiss
"""
import json
import time

import numpy as np
from django.core.management.base import BaseCommand

from apps.dashboard.services.embedding_model import embed_texts, dimension, MODEL_NAME
from apps.dashboard.services.vector_store import (
    _client, REGLEMENTATION_COLLECTION, HISTORIQUE_COLLECTION,
)
from apps.dashboard.services import faiss_rag_service as faiss_svc

CIBLES = ("reglementation", "historique", "faiss")


class Command(BaseCommand):
    help = "Recalcule tous les embeddings avec le modèle unique (MiniLM du détecteur de plagiat)."

    def add_arguments(self, parser):
        parser.add_argument("--only", choices=CIBLES, action="append",
                            help="Limiter à une cible (répétable).")
        parser.add_argument("--batch-size", type=int, default=128)

    def handle(self, *args, **opts):
        cibles = opts["only"] or list(CIBLES)
        bs = opts["batch_size"]
        t0 = time.perf_counter()
        self.stdout.write(f"Modèle : {MODEL_NAME} (dimension {dimension()})")
        if "reglementation" in cibles:
            self._chroma(REGLEMENTATION_COLLECTION, bs)
        if "historique" in cibles:
            self._chroma(HISTORIQUE_COLLECTION, bs)
        if "faiss" in cibles:
            self._faiss(bs)
        self.stdout.write(self.style.SUCCESS(
            f"Terminé en {time.perf_counter() - t0:.0f} s. Redémarrez runserver."))

    # ------------------------------------------------------------------ Chroma
    def _chroma(self, name, bs):
        t = time.perf_counter()
        try:
            data = _client.get_collection(name).get(include=["documents", "metadatas"])
        except Exception:
            self.stdout.write(self.style.WARNING(f"[{name}] collection absente, ignorée."))
            return
        ids = data.get("ids") or []
        docs = [d or "" for d in (data.get("documents") or [])]
        metas = [m or {} for m in (data.get("metadatas") or [{}] * len(ids))]
        self.stdout.write(f"[{name}] {len(ids)} textes à encoder…")
        vecs = embed_texts(docs, batch_size=bs, show_progress_bar=True)

        _client.delete_collection(name)
        col = _client.get_or_create_collection(name=name, metadata={"embedding_model": MODEL_NAME})
        step = 2000
        for i in range(0, len(ids), step):
            col.upsert(ids=ids[i:i + step], documents=docs[i:i + step],
                       metadatas=metas[i:i + step], embeddings=vecs[i:i + step].tolist())
        self.stdout.write(self.style.SUCCESS(
            f"[{name}] {col.count()} vecteurs en {time.perf_counter() - t:.0f} s"))

    # ------------------------------------------------------------------- FAISS
    def _faiss(self, bs):
        t = time.perf_counter()
        if not faiss_svc.DOCUMENTS_PATH.exists():
            self.stdout.write(self.style.WARNING("[faiss] documents.json absent, ignoré."))
            return
        with open(faiss_svc.DOCUMENTS_PATH, encoding="utf-8") as f:
            documents = json.load(f)
        if isinstance(documents, dict):
            documents = documents.get("documents") or documents.get("data") or list(documents.values())
        textes = [d if isinstance(d, str) else (d.get("text") or d.get("content") or "")
                  for d in documents]
        self.stdout.write(f"[faiss] {len(textes)} passages à encoder…")
        vecs = embed_texts(textes, batch_size=bs, show_progress_bar=True)

        emb = faiss_svc.EMBEDDINGS_PATH
        tmp = emb.with_name("embeddings.new.npy")
        np.save(tmp, vecs)
        if emb.exists():
            backup = emb.with_name("embeddings_backup.npy")
            if backup.exists():
                backup.unlink()
            emb.rename(backup)
        tmp.rename(emb)
        (emb.parent / "embedding_model.json").write_text(
            json.dumps({"model": MODEL_NAME, "dimension": int(vecs.shape[1]), "count": len(textes)}),
            encoding="utf-8")
        faiss_svc.reload_faiss() if hasattr(faiss_svc, "reload_faiss") else None
        self.stdout.write(self.style.SUCCESS(
            f"[faiss] {vecs.shape[0]} vecteurs (dim {vecs.shape[1]}) en {time.perf_counter() - t:.0f} s"))

"""
python manage.py build_rag_index --historique-json chemin/marches_publics_normalise.json
python manage.py build_rag_index --reglementation chemin/code_marches_publics.txt
"""
import json
from django.core.management.base import BaseCommand
from apps.dashboard.services.vector_store import index_documents, REGLEMENTATION_COLLECTION, HISTORIQUE_COLLECTION


def chunk_text(text, max_chars=800, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


class Command(BaseCommand):
    help = "Indexe la réglementation et l'historique des marchés dans la base RAG"

    def add_arguments(self, parser):
        parser.add_argument("--reglementation", type=str)
        parser.add_argument("--historique-json", type=str)

    def handle(self, *args, **options):
        if options["reglementation"]:
            self._index_reglementation(options["reglementation"])
        if options["historique_json"]:
            self._index_historique(options["historique_json"])

    def _index_reglementation(self, path):
        with open(path, encoding="utf-8") as f:
            text = f.read()
        chunks = chunk_text(text)
        ids = [f"reg_{i}" for i in range(len(chunks))]
        metadatas = [{"source": "code_marches_publics_bf"} for _ in chunks]
        index_documents(REGLEMENTATION_COLLECTION, ids, chunks, metadatas)
        self.stdout.write(self.style.SUCCESS(f"{len(chunks)} chunks réglementaires indexés"))

    def _index_historique(self, path):
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        marches = data["marches"]
        ids, texts, metadatas = [], [], []
        for m in marches:
            ids.append(str(m["id"]))
            texts.append(self._marche_to_text(m))
            metadatas.append({
                "type_marche": m.get("type_marche", ""),
                "entite": m.get("entite", ""),
            })
        index_documents(HISTORIQUE_COLLECTION, ids, texts, metadatas)
        self.stdout.write(self.style.SUCCESS(f"{len(texts)} marchés historiques indexés"))

    def _marche_to_text(self, m):
        parts = [
            f"Référence : {m.get('reference') or ''}",
            f"Entité : {m.get('entite') or ''}",
            f"Objet : {m.get('objet') or ''}",
            f"Procédure : {m.get('type_procedure') or ''}",
            f"Financement : {m.get('financement') or ''}",
        ]
        dates = m.get("dates") or {}
        dates_txt = [f"{k.replace('_', ' ')} : {v}" for k, v in dates.items() if v]
        if dates_txt:
            parts.append("Dates : " + "; ".join(dates_txt))
        for lot in m.get("lots") or []:
            attr = lot.get("attributaire") if lot else None
            if attr and isinstance(attr, dict) and attr.get("nom"):
                parts.append(f"Attributaire : {attr['nom']}")
        return " | ".join(p for p in parts if p)
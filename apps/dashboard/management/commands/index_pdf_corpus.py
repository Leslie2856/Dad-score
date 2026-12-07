"""
Indexe un dossier de PDF texte dans Chroma (collection CORPUS_PDF_COLLECTION).
Usage :
python manage.py index_pdf_corpus --pdf-dir data\pdfs
"""
import os
import json
import logging
from pathlib import Path
from django.core.management.base import BaseCommand
from PyPDF2 import PdfReader
from apps.dashboard.services.vector_store import index_documents, CORPUS_PDF_COLLECTION

logger = logging.getLogger(__name__)

CHECKPOINT_PATH = "rag_pdf_checkpoint.jsonl"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def chunk_text(text, max_chars=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
    return chunks


def extract_pdf_text(pdf_path):
    """Extrait le texte page par page (permet de garder une trace de la page d'origine)."""
    reader = PdfReader(pdf_path)
    pages_text = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            logger.warning(f"Erreur extraction page {i} de {pdf_path}: {e}")
            text = ""
        pages_text.append(text)
    return pages_text


def load_checkpoint():
    done = set()
    if os.path.exists(CHECKPOINT_PATH):
        with open(CHECKPOINT_PATH, "r", encoding="utf-8") as f:
            for line in f:
                done.add(json.loads(line)["pdf"])
    return done


class Command(BaseCommand):
    help = "Indexe un dossier de PDF texte dans la base RAG (Chroma)"

    def add_arguments(self, parser):
        parser.add_argument("--pdf-dir", type=str, required=True)
        parser.add_argument("--batch-size", type=int, default=20,
                             help="Nombre de PDF traités avant d'écrire dans Chroma (limite la RAM)")

    def handle(self, *args, **options):
        pdf_dir = Path(options["pdf_dir"])
        pdf_files = sorted(pdf_dir.glob("*.pdf"))
        self.stdout.write(f"{len(pdf_files)} PDF trouvés dans {pdf_dir}")

        already_done = load_checkpoint()
        todo = [p for p in pdf_files if p.name not in already_done]
        self.stdout.write(f"Déjà indexés : {len(already_done)} | Restant : {len(todo)}")

        batch_ids, batch_texts, batch_metas = [], [], []
        checkpoint_file = open(CHECKPOINT_PATH, "a", encoding="utf-8")

        for idx, pdf_path in enumerate(todo, 1):
            try:
                pages_text = extract_pdf_text(str(pdf_path))
                for page_num, page_text in enumerate(pages_text, 1):
                    if len(page_text.strip()) < 30:
                        continue  # page vide/illisible, on saute
                    chunks = chunk_text(page_text)
                    for chunk_num, chunk in enumerate(chunks):
                        batch_ids.append(f"{pdf_path.stem}_p{page_num}_c{chunk_num}")
                        batch_texts.append(chunk)
                        batch_metas.append({
                            "source_pdf": pdf_path.name,
                            "page": page_num,
                        })

                checkpoint_file.write(json.dumps({"pdf": pdf_path.name}) + "\n")
                checkpoint_file.flush()

            except Exception as e:
                logger.error(f"Erreur traitement {pdf_path.name}: {e}")
                self.stdout.write(self.style.WARNING(f"Ignoré (erreur) : {pdf_path.name} — {e}"))
                continue

            # Envoi par batch pour limiter la RAM et permettre un suivi de progression
            if idx % options["batch_size"] == 0 or idx == len(todo):
                if batch_ids:
                    index_documents(CORPUS_PDF_COLLECTION, batch_ids, batch_texts, batch_metas)
                    self.stdout.write(f"[{idx}/{len(todo)}] {len(batch_ids)} chunks indexés (dernier PDF: {pdf_path.name})")
                batch_ids, batch_texts, batch_metas = [], [], []

        checkpoint_file.close()
        self.stdout.write(self.style.SUCCESS("Indexation du corpus PDF terminée."))
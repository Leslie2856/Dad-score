"""
Service d'extraction et de traitement des documents.
"""
import os
import re
import logging
import PyPDF2
import fitz  # PyMuPDF
import docx
from django.core.files.uploadedfile import UploadedFile

logger = logging.getLogger(__name__)

_CLEAN_CHARS = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9\s.,;:()%\-/'°«»]")


def _text_quality(text: str) -> float:
    """Ratio (0-1) de caractères 'propres' dans le texte. < ~0.75 = extraction douteuse."""
    if not text or len(text.strip()) < 20:
        return 0.0
    clean = len(_CLEAN_CHARS.findall(text))
    return clean / len(text)


class DocumentProcessor:

    @staticmethod
    def _extraire_pymupdf(file_path: str) -> str:
        try:
            doc = fitz.open(file_path)
            text = "\n".join(page.get_text("text") for page in doc)
            doc.close()
            return text
        except Exception as e:
            logger.warning(f"Echec extraction PyMuPDF {file_path}: {e}")
            return ""

    @staticmethod
    def _extraire_pypdf2(file_path: str) -> str:
        try:
            with open(file_path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)
                return "\n".join((page.extract_text() or "") for page in reader.pages)
        except Exception as e:
            logger.warning(f"Echec extraction PyPDF2 {file_path}: {e}")
            return ""

    @classmethod
    def extraire_texte_pdf(cls, file_path: str) -> dict:
        """
        Retourne {'texte': str, 'methode': str, 'qualite': float}.
        Essaie PyMuPDF (bien meilleur sur les mises en page multi-colonnes),
        puis PyPDF2 en repli. Pas d'OCR : si la qualité reste faible, le texte
        est quand même renvoyé avec un score bas pour que l'appelant décide (avertissement).
        """
        texte = cls._extraire_pymupdf(file_path)
        qualite = _text_quality(texte)
        methode = 'pymupdf'

        if qualite < 0.75:
            texte_alt = cls._extraire_pypdf2(file_path)
            qualite_alt = _text_quality(texte_alt)
            if qualite_alt > qualite:
                texte, qualite, methode = texte_alt, qualite_alt, 'pypdf2'

        return {'texte': texte, 'methode': methode, 'qualite': qualite}

    @staticmethod
    def extraire_texte_docx(file_path: str) -> str:
        try:
            doc = docx.Document(file_path)
            return "\n".join(p.text for p in doc.paragraphs)
        except Exception as e:
            logger.error(f"Erreur extraction DOCX {file_path}: {str(e)}")
            return ""

    @classmethod
    def extraire_texte(cls, fichier: UploadedFile, file_path: str) -> str:
        """Conservé pour compatibilité (retourne juste le texte)."""
        return cls.extraire_texte_avec_qualite(fichier, file_path)['texte']

    @classmethod
    def extraire_texte_avec_qualite(cls, fichier: UploadedFile, file_path: str) -> dict:
        extension = os.path.splitext(fichier.name)[1].lower()

        if extension == '.pdf':
            return cls.extraire_texte_pdf(file_path)
        elif extension in ['.docx', '.doc']:
            texte = cls.extraire_texte_docx(file_path)
            return {'texte': texte, 'methode': 'docx', 'qualite': _text_quality(texte)}
        else:
            try:
                with open(file_path, 'r', encoding='utf-8') as file:
                    texte = file.read()
                return {'texte': texte, 'methode': 'texte_brut', 'qualite': _text_quality(texte)}
            except Exception:
                return {'texte': '', 'methode': 'echec', 'qualite': 0.0}

    @staticmethod
    def chunk_texte(texte: str, taille_chunk: int = 2000) -> list:
        return [texte[i:i + taille_chunk] for i in range(0, len(texte), taille_chunk)]


document_processor = DocumentProcessor()
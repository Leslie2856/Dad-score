"""
Ingestion des marchés extraits dans la base (dédoublonnage par référence + entité)
et indexation RAG (HISTORIQUE_COLLECTION) pour alimenter la recherche par similarité.
"""
import logging
from django.db import transaction
from ..models import Marche, Lot, Soumission
from .vector_store import index_documents, HISTORIQUE_COLLECTION

logger = logging.getLogger(__name__)


def _marche_to_text(m: dict) -> str:
    parts = [
        f"Référence : {m.get('reference') or ''}",
        f"Entité : {m.get('entite') or ''}",
        f"Objet : {m.get('objet') or ''}",
        f"Procédure : {m.get('type_procedure') or ''}",
        f"Financement : {m.get('financement') or ''}",
    ]
    for lot in m.get('lots') or []:
        for s in lot.get('soumissionnaires') or []:
            if s.get('est_attributaire'):
                parts.append(f"Attributaire : {s.get('nom')}")
    return " | ".join(p for p in parts if p)


def index_marche_for_rag(marche: Marche, raw_data: dict = None):
    """
    Indexe (ou ré-indexe) un marché dans HISTORIQUE_COLLECTION, avec l'UUID
    de Marche comme id Chroma — permet de retrouver la ligne DB depuis un hit vectoriel.
    """
    data = raw_data or marche.raw_data or {}
    try:
        index_documents(
            HISTORIQUE_COLLECTION,
            ids=[str(marche.id)],
            texts=[_marche_to_text(data)],
            metadatas=[{"type_marche": marche.type_procedure or "", "entite": marche.entite or ""}],
        )
    except Exception as e:
        logger.warning(f"Indexation RAG du marché {marche.id} échouée: {e}")


def ingest_marche(data: dict, user=None, document_source: str = "") -> dict:
    reference = (data.get('reference') or '').strip()
    entite = (data.get('entite') or '').strip()

    if not reference:
        logger.warning("Extraction sans référence : dédoublonnage impossible.")

    existing = Marche.objects.filter(reference=reference, entite=entite).first()
    if existing:
        return {'marche': existing, 'created': False}

    with transaction.atomic():
        marche = Marche.objects.create(
            user=user,
            reference=reference,
            entite=entite,
            objet=data.get('objet') or '',
            type_procedure=data.get('type_procedure') or '',
            financement=data.get('financement'),
            nombre_plis=data.get('nombre_plis'),
            date_depouillement=data.get('date_depouillement'),
            document_source=document_source,
            raw_data=data,
        )

        for lot_data in data.get('lots') or []:
            lot = Lot.objects.create(
                marche=marche,
                nom_lot=lot_data.get('nom_lot') or 'Lot unique',
                objet=lot_data.get('objet'),
            )
            for s in lot_data.get('soumissionnaires') or []:
                Soumission.objects.create(
                    lot=lot,
                    nom=(s.get('nom') or '').strip(),
                    ifu=s.get('ifu'),
                    rccm=s.get('rccm'),
                    telephone=s.get('telephone'),
                    representant=s.get('representant'),
                    rang=s.get('rang'),
                    est_attributaire=bool(s.get('est_attributaire')),
                    statut=s.get('statut') or '',
                    observation=s.get('observation'),
                    montant_min=s.get('montant_min'),
                    montant_max=s.get('montant_max'),
                )

    # Indexation RAG : ce marché devient immédiatement comparable pour les prochaines analyses
    index_marche_for_rag(marche, data)

    return {'marche': marche, 'created': True}
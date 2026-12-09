"""
Ingestion des marchés extraits dans la base (dédoublonnage par référence + entité)
et indexation RAG (HISTORIQUE_COLLECTION) pour alimenter la recherche par similarité.
"""
import logging
from django.db import transaction
from ..models import Marche, Lot, Soumission
from .vector_store import index_documents, HISTORIQUE_COLLECTION


def _nettoyer_telephone(valeur):
    """Numéros du Burkina : 8 chiffres. Dans les tableaux PDF, la fin d'une cellule voisine
    (RCCM, IFU) se colle parfois devant le numéro : on garde les 8 derniers chiffres."""
    if not valeur:
        return None
    import re
    numeros = []
    for morceau in re.split(r"[/;,]|\bet\b", str(valeur)):
        chiffres = re.sub(r"\D", "", morceau)
        if chiffres.startswith("00226"):
            chiffres = chiffres[5:]
        elif chiffres.startswith("226") and len(chiffres) == 11:
            chiffres = chiffres[3:]
        if len(chiffres) >= 8:
            numeros.append(chiffres[-8:])
    return " / ".join(dict.fromkeys(numeros)) or None


def _nettoyer_ifu(valeur):
    if not valeur:
        return None
    import re
    v = re.sub(r"[\s.\-]", "", str(valeur)).upper()
    return v or None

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
        # Marché déjà connu : on remet au propre les identifiants enregistrés avant le nettoyage
        for s in Soumission.objects.filter(lot__marche=existing):
            tel, ifu = _nettoyer_telephone(s.telephone), _nettoyer_ifu(s.ifu)
            if tel != s.telephone or ifu != s.ifu:
                s.telephone, s.ifu = tel, ifu
                s.save(update_fields=['telephone', 'ifu'])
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
                    ifu=_nettoyer_ifu(s.get('ifu')),
                    rccm=s.get('rccm'),
                    telephone=_nettoyer_telephone(s.get('telephone')),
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
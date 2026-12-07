"""
Fonctions partagées de récupération de contexte RAG.
"""

import re
import logging

from django.db.models import Q

from .vector_store import (
    get_collection,
    query_collection,
    REGLEMENTATION_COLLECTION,
    HISTORIQUE_COLLECTION,
)

from .faiss_rag_service import search_faiss

from .bge_embeddings_service import embed_query as embed_query_bge


logger = logging.getLogger(__name__)


# ============================================================
# TOKENS / REFERENCES DE MARCHÉ
# ============================================================

def extract_search_tokens(text: str) -> list:
    """
    Extrait des références de marchés.

    Exemples :

    2026-TEST-001
    2026-TEST-001-BIS
    2024-023/MS/SG/CHU-B/DG/DMP
    """

    if not text:
        return []

    # Normalisation des tirets typographiques (copiés-collés depuis PDF/Word)
    # vers un tiret ASCII simple, sinon les regex ci-dessous ne matchent pas
    # des références comme "N°2023‑020/MSHP/SG/CHR‑TNK/DG/PRM".
    text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)

    patterns = [

        # Exemple : 2026-TEST-001-BIS
        r"\b\d{4}-[A-Za-z0-9]+-\d{2,4}(?:-[A-Za-z0-9]+)*\b",

        # Exemple : 2024-023/MS/SG/CHU-B/DG/DMP
        r"\b\d{4}-\d{2,4}(?:/[A-Za-z0-9-]+)+\b",

        # Exemple plus général
        r"\b\d{2,4}[-/]\d{2,4}\b",
    ]

    tokens = []

    for pattern in patterns:
        tokens.extend(
            re.findall(pattern, text)
        )

    # suppression des doublons
    return list(dict.fromkeys(tokens))


# ============================================================
# RÉFÉRENCES LÉGALES (décret/arrêté/circulaire, article) —
# RECHERCHE PAR MOT-CLÉ EXACT
# ============================================================

def extract_legal_references(text: str) -> list:
    """
    Extrait les références légales explicites d'une question (numéro de
    décret/arrêté/circulaire, numéro d'article) pour une recherche par
    mot-clé EXACT dans REGLEMENTATION_COLLECTION.

    La recherche par embedding seule échoue souvent sur ce type de requête
    très factuelle ("donne-moi l'article 6 du décret X") : un numéro de
    décret ou d'article n'a pas de "sens sémantique" à faire correspondre,
    contrairement à une vraie question en langage naturel — c'est exactement
    le problème que conformity_checker.py évite en interrogeant la base avec
    des requêtes thématiques toutes faites plutôt que la question brute.
    """
    if not text:
        return []

    text_norm = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2212]", "-", text)
    refs = []

    # Ex : "2024-1748/PRES/PMF" (avec ou sans "n°" devant dans le texte original)
    for m in re.finditer(r"\b\d{4}-\d{2,5}(?:/[A-Za-z]+)+\b", text_norm):
        refs.append(m.group())

    # Ex : "article 6", "art. 6", "Article n°6"
    for m in re.finditer(r"\barticle\s*n?°?\s*(\d+)\b", text_norm, re.IGNORECASE):
        refs.append(f"article {m.group(1)}")
        refs.append(f"Article {m.group(1)}")

    return list(dict.fromkeys(refs))


def search_reglementation_by_keyword(refs: list, limit_per_ref: int = 4) -> list:
    """
    Recherche par correspondance texte EXACTE (pas par similarité
    d'embedding) dans REGLEMENTATION_COLLECTION — garantit de retrouver un
    numéro de décret/article précis même si sa formulation ne "matche" pas
    bien en recherche sémantique.
    """
    if not refs:
        return []
    try:
        collection = get_collection(REGLEMENTATION_COLLECTION)
    except Exception as e:
        logger.error(f"Erreur accès collection réglementation (recherche mot-clé): {e}")
        return []

    hits = []
    vus = set()
    for ref in refs:
        try:
            result = collection.get(
                where_document={"$contains": ref},
                limit=limit_per_ref,
            )
        except Exception as e:
            logger.warning(f"Recherche mot-clé réglementation échouée pour '{ref}': {e}")
            continue

        docs = result.get("documents", []) or []
        metas = result.get("metadatas", []) or []
        for doc, meta in zip(docs, metas or [{}] * len(docs)):
            meta = meta or {}
            cle = (meta.get("filename", ""), doc[:50])
            if cle in vus:
                continue
            vus.add(cle)
            hits.append({"text": doc, "metadata": meta})

    return hits


# ============================================================
# RAG PRINCIPAL
# ============================================================

def _register_source(sources, kind, label, **ref):
    """
    Ajoute une source au registre et renvoie son identifiant « S<n> ».
    Une même source (même type + fichier + passage) n'est enregistrée qu'une fois.
    """
    if sources is None:
        return ""
    key = (kind, ref.get("file"), ref.get("chunk"), ref.get("idx"), ref.get("id"))
    for s in sources:
        if s["_key"] == key:
            return s["sid"]
    sid = f"S{len(sources) + 1}"
    sources.append({"sid": sid, "kind": kind, "label": label, "_key": key, **ref})
    return sid


def _label_fichier(filename: str) -> str:
    """Nom lisible d'un fichier source (sans extension)."""
    name = (filename or "").rsplit("/", 1)[-1].rsplit("\\", 1)[-1]
    for ext in (".pdf", ".PDF", ".docx", ".txt"):
        if name.endswith(ext):
            name = name[: -len(ext)]
    return name.replace("_", " ").strip() or "Document"


def build_rag_context(
    query_text: str,
    n_reglementation: int = 4,
    n_historique: int = 5,
    n_corpus: int = 7,
    sources: list = None,
) -> str:
    """
    Construit le contexte RAG. Chaque extrait est préfixé par un identifiant
    [S1], [S2]… ; si `sources` (liste) est fourni, il est rempli avec les
    références correspondantes (fichier, page, passage) pour créer des liens.
    """
    parts = []

    # 0. RÉGLEMENTATION — CORRESPONDANCE EXACTE (décret/article demandé)
    try:
        refs = extract_legal_references(query_text)
        keyword_hits = search_reglementation_by_keyword(refs)
        if keyword_hits:
            parts.append("### Extraits réglementaires (référence exacte demandée) ###")
            for h in keyword_hits:
                meta = h["metadata"] or {}
                fichier = meta.get("filename", "")
                sid = _register_source(sources, "reglementation", _label_fichier(fichier),
                                       file=fichier, chunk=meta.get("chunk_id"))
                parts.append(f"- [{sid}] (Source : {_label_fichier(fichier)}) {h['text']}")
    except Exception as e:
        logger.exception(f"Erreur recherche mot-clé réglementation : {e}")

    # 1. CORPUS FAISS (quotidiens des marchés publics)
    try:
        faiss_hits = search_faiss(query_text, top_k=n_corpus, min_score=0.20)
        if faiss_hits:
            parts.append("### Corpus documentaire (quotidiens des marchés publics) ###")
            for h in faiss_hits:
                metadata = h.get("metadata") or {}
                fichier = (metadata.get("source_pdf") or metadata.get("source")
                           or metadata.get("pdf") or "")
                page = metadata.get("page", "")
                label = _label_fichier(fichier) + (f", page {page}" if page else "")
                sid = _register_source(sources, "corpus", label,
                                       file=fichier, page=page, idx=h.get("index"))
                parts.append(f"- [{sid}] (Source : {label}) {h['text']}")
    except Exception as e:
        logger.exception(f"Erreur recherche FAISS : {e}")

    # 2. RÉGLEMENTATION (recherche sémantique)
    try:
        hits = query_collection(REGLEMENTATION_COLLECTION, query_text,
                                n_results=n_reglementation, embed_fn=embed_query_bge)
        if hits:
            parts.append("\n### Extraits réglementaires pertinents ###")
            for h in hits:
                meta = h.get("metadata") or {}
                fichier = meta.get("filename", "")
                sid = _register_source(sources, "reglementation", _label_fichier(fichier),
                                       file=fichier, chunk=meta.get("chunk_id"), id=h.get("id"))
                parts.append(f"- [{sid}] (Source : {_label_fichier(fichier)}) {h['text']}")
    except Exception as e:
        logger.error(f"Erreur requête réglementation : {e}")

    # 3. HISTORIQUE DES MARCHÉS
    try:
        hits = query_collection(HISTORIQUE_COLLECTION, query_text, n_results=n_historique)
        if hits:
            parts.append("\n### Marchés historiques similaires ###")
            for h in hits:
                ref = ""
                for morceau in (h.get("text") or "").split("|"):
                    if morceau.strip().startswith("Référence"):
                        ref = morceau.split(":", 1)[-1].strip()
                sid = _register_source(sources, "historique",
                                       f"Marché {ref}" if ref else "Marché historique", id=h.get("id"))
                parts.append(f"- [{sid}] {h['text']}")
    except Exception as e:
        logger.error(f"Erreur requête historique : {e}")

    return "\n".join(parts)


# ============================================================
# DOCUMENTS PERSONNELS
# ============================================================

def build_user_documents_context(
    user,
    query_text: str,
    max_docs: int = 10,
    max_chars_per_doc: int = 6000
) -> str:

    """
    Recherche dans les documents personnels.

    IMPORTANT :
    - si la question contient une référence → recherche ciblée
    - sinon → plusieurs documents récents (contexte réduit, voir plus bas :
      évite de charger jusqu'à 60 000 caractères "à l'aveugle" à chaque
      message, ce qui ralentit inutilement la génération)
    """

    tokens = extract_search_tokens(
        query_text
    )

    # ========================================================
    # Recherche par référence
    # ========================================================

    if tokens:

        query_filter = Q()

        for token in tokens:

            query_filter |= (
                Q(contenu_text__icontains=token)
                |
                Q(nom__icontains=token)
            )

        documents = (
            user.documents
            .filter(query_filter)
            .order_by("-date_import")[:max_docs]
        )

    # ========================================================
    # Question générale — contexte réduit
    # ========================================================

    else:

        max_docs = min(max_docs, 3)
        max_chars_per_doc = min(max_chars_per_doc, 1500)

        documents = (
            user.documents
            .filter(
                contenu_text__isnull=False
            )
            .exclude(
                contenu_text=""
            )
            .order_by("-date_import")[:max_docs]
        )

    if not documents:
        return ""

    parts = [
        "### Documents personnels de l'utilisateur ###"
    ]

    for doc in documents:

        contenu = doc.contenu_text or ""

        parts.append(
            f"""
[Document : {doc.nom}]
{contenu[:max_chars_per_doc]}
"""
        )

    return "\n".join(parts)


# ============================================================
# DÉTAIL D'UN MARCHÉ (soumissionnaires + attributaire)
# ============================================================

def build_marche_detail_context(query_text: str) -> str:
    """
    Si la question référence un marché précis (via extract_search_tokens),
    renvoie le détail complet du marché trouvé en base : tous les lots,
    tous les soumissionnaires (nom, rang, statut, montant), et l'attributaire.

    C'est la fonction manquante qui explique pourquoi le chat ne trouvait pas
    les soumissionnaires/attributaires alors qu'ils existent bien en base :
    build_similar_marches_context exclut volontairement le marché demandé et
    ne liste que les AUTRES marchés similaires, sans jamais détailler celui-ci.
    """

    from ..models import Marche

    tokens = extract_search_tokens(query_text)
    if not tokens:
        return ""

    marche = None
    for token in tokens:
        marche = (
            Marche.objects
            .filter(reference__icontains=token)
            .first()
        )
        if marche:
            break

    if not marche:
        return ""

    parts = [
        f"### Détail complet du marché {marche.reference} ###",
        f"Entité : {marche.entite} | Objet : {marche.objet} | "
        f"Procédure : {marche.type_procedure} | "
        f"Financement : {marche.financement or ''}",
    ]

    for lot in marche.lots.all():
        parts.append(f"\n-- {lot.nom_lot}"
                      f"{' (' + lot.objet + ')' if lot.objet else ''} --")

        soumissions = list(lot.soumissions.all())
        if not soumissions:
            parts.append("(aucun soumissionnaire enregistré pour ce lot)")
            continue

        for s in soumissions:
            statut = "ATTRIBUTAIRE" if s.est_attributaire else (s.statut or "")
            montant = s.montant_min or s.montant_max or ""
            ligne = f"- {s.nom} | rang {s.rang or '?'} | {statut}"
            if montant:
                ligne += f" | {montant} FCFA"
            if s.observation:
                ligne += f" | {s.observation}"
            parts.append(ligne)

    return "\n".join(parts)


# ============================================================
# MARCHÉS SQL SIMILAIRES
# ============================================================

def build_similar_marches_context(
    query_text: str,
    max_marches: int = 5
) -> str:

    from ..models import Marche

    refs = extract_search_tokens(
        query_text
    )

    if not refs:
        return ""

    marche_ref = (
        Marche.objects
        .filter(
            reference__icontains=refs[0]
        )
        .first()
    )

    if not marche_ref:
        return ""

    similaires = (
        Marche.objects
        .filter(
            entite=marche_ref.entite
        )
        .exclude(
            id=marche_ref.id
        )[:max_marches]
    )

    if not similaires:
        return ""

    parts = [
        f"### Marchés similaires en base "
        f"(même entité : {marche_ref.entite}) ###"
    ]

    for m in similaires:

        parts.append(
            f"- {m.reference} | "
            f"{m.objet} | "
            f"Procédure : {m.type_procedure}"
        )

    return "\n".join(parts)
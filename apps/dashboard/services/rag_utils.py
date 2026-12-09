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


# Textes en vigueur interrogés en priorité (repérés par leur numéro dans le nom du fichier)
TEXTES_EN_VIGUEUR = ("2024-1748", "N005-2024", "2025-0349", "2025-0339")
_CACHE_FICHIERS_VIGUEUR = None


def _fichiers_en_vigueur() -> list:
    global _CACHE_FICHIERS_VIGUEUR
    if _CACHE_FICHIERS_VIGUEUR is None:
        try:
            from .vector_store import get_collection
            metas = get_collection(REGLEMENTATION_COLLECTION).get(include=["metadatas"]).get("metadatas") or []
            noms = {m.get("filename") for m in metas if m and m.get("filename")}
            _CACHE_FICHIERS_VIGUEUR = sorted(f for f in noms if any(t in f for t in TEXTES_EN_VIGUEUR))
        except Exception as e:
            logger.warning(f"Textes en vigueur introuvables : {e}")
            _CACHE_FICHIERS_VIGUEUR = []
    return _CACHE_FICHIERS_VIGUEUR


def _hits_textes_en_vigueur(query_text: str, n_par_texte: int = 2) -> list:
    hits = []
    for f in _fichiers_en_vigueur():
        try:
            hits += query_collection(REGLEMENTATION_COLLECTION, query_text, n_results=n_par_texte,
                                     embed_fn=embed_query_bge, where={"filename": f})
        except Exception as e:
            logger.warning(f"Recherche dans {f} impossible : {e}")
    return hits


# ------------------------------------------------------------
# Articles clés du décret 2024-1748 selon le thème de la question
# (la recherche sémantique seule ne retrouve pas toujours le tableau des seuils)
# ------------------------------------------------------------
TEXTE_PRINCIPAL = "2024-1748"
_ARTICLES_PAR_THEME = [
    (r"seuil|demande de prix|cotation|appel d.offres|proc[ée]dure|consultation de consultants|"
     r"demande de propositions|[àa] partir de quel montant|quel montant", ("6",)),
    (r"d[ée]lai|combien de jours|date limite", ("95", "97")),
    (r"garantie|caution", ("100",)),
    (r"avenant", ("176",)),
    (r"avance", ("197",)),
    (r"anormalement bas", ("115",)),
    (r"entente directe|gr[ée] [àa] gr[ée]", ("80", "81")),
]
_CACHE_MORCEAUX_PRINCIPAL = None


def question_reglementaire(question: str) -> bool:
    q = (question or "").lower()
    return any(re.search(motif, q) for motif, _ in _ARTICLES_PAR_THEME) or bool(
        re.search(r"\b(d[ée]cret|loi|article|texte|r[ée]glement)", q))


def _morceaux_texte_principal():
    global _CACHE_MORCEAUX_PRINCIPAL
    if _CACHE_MORCEAUX_PRINCIPAL is None:
        _CACHE_MORCEAUX_PRINCIPAL = ("", {})
        try:
            from .vector_store import get_collection
            fichiers = [f for f in _fichiers_en_vigueur() if TEXTE_PRINCIPAL in f]
            if fichiers:
                res = get_collection(REGLEMENTATION_COLLECTION).get(
                    where={"filename": fichiers[0]}, include=["documents", "metadatas"])
                morceaux = {int(m["chunk_id"]): d for d, m in
                            zip(res.get("documents") or [], res.get("metadatas") or [])
                            if m and m.get("chunk_id") is not None}
                _CACHE_MORCEAUX_PRINCIPAL = (fichiers[0], morceaux)
        except Exception as e:
            logger.warning(f"Décret {TEXTE_PRINCIPAL} introuvable : {e}")
    return _CACHE_MORCEAUX_PRINCIPAL


def articles_thematiques(question: str, max_articles: int = 3) -> list:
    """Articles entiers du décret 2024-1748 utiles à la question (seuils -> article 6, etc.)."""
    from .texte_reglementaire import article_complet, nettoyer_texte
    q = (question or "").lower()
    numeros = []
    for motif, nums in _ARTICLES_PAR_THEME:
        if re.search(motif, q):
            numeros += [n for n in nums if n not in numeros]
    numeros += [n for n in re.findall(r"article\s+(\d+)", q) if n not in numeros]
    if not numeros:
        return []
    fichier, morceaux = _morceaux_texte_principal()
    resultats = []
    for num in numeros[:max_articles]:
        rx = re.compile(r"(?:^\s*Article\s+" + num + r"\b(?!\s*\d)|\bArticle\s+" + num
                        + r"\s*(?:bis|ter)?\s*[:.\-–])")
        for n in sorted(morceaux):
            if rx.search(morceaux[n] or ""):
                texte = article_complet(morceaux, n)
                if texte:
                    resultats.append({"filename": fichier, "chunk": n, "article": num,
                                      "text": nettoyer_texte(texte)})
                break
    return resultats


def _passages_etendus(hits: list, max_passages: int = 7, max_caracteres: int = 16000) -> list:
    """Regroupe les extraits par fichier, ajoute les morceaux voisins (précédent et suivant),
    recolle les morceaux consécutifs et corrige le texte. Garde l'ordre de pertinence."""
    from .vector_store import get_collection
    from .texte_reglementaire import nettoyer_texte
    from .conformity_checker import _fusionner

    ordre, vus = [], set()
    for h in hits:
        meta = h.get("metadata") or {}
        f, n = meta.get("filename"), meta.get("chunk_id")
        if f is None or n is None or (f, int(n)) in vus:
            continue
        vus.add((f, int(n)))
        ordre.append((f, int(n), h))
    if not ordre:
        return []
    collection = get_collection(REGLEMENTATION_COLLECTION)
    morceaux = {}
    for f in {f for f, _, _ in ordre}:
        voulus = sorted({k for g, n, _ in ordre if g == f for k in (n - 1, n, n + 1) if k >= 0})
        try:
            res = collection.get(where={"$and": [{"filename": f}, {"chunk_id": {"$in": voulus}}]},
                                 include=["documents", "metadatas"])
            for doc, meta in zip(res.get("documents") or [], res.get("metadatas") or []):
                morceaux.setdefault(f, {})[int(meta["chunk_id"])] = doc
        except Exception as e:
            logger.warning(f"Morceaux voisins introuvables pour {f} : {e}")
    passages, couverts, total = [], set(), 0
    for f, n, h in ordre:
        if (f, n) in couverts:
            continue
        m = morceaux.get(f, {})
        suite = [k for k in (n - 1, n, n + 1) if k in m] or [n]
        texte = _fusionner([m.get(k, h.get("text", "")) for k in suite])
        couverts.update((f, k) for k in suite)
        texte = nettoyer_texte(texte)
        if total + len(texte) > max_caracteres or len(passages) >= max_passages:
            break
        passages.append({"filename": f, "chunk": n, "id": h.get("id"), "text": texte})
        total += len(texte)
    return passages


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

    # 1. ARTICLES CLÉS DU DÉCRET EN VIGUEUR selon le thème (seuils, délais, garanties…)
    couverts = set()
    try:
        articles = articles_thematiques(query_text)
        if articles:
            parts.append("\n### Articles du décret n°2024-1748 (texte en vigueur, à utiliser en priorité) ###")
            for a in articles:
                sid = _register_source(sources, "reglementation", _label_fichier(a["filename"]),
                                       file=a["filename"], chunk=a["chunk"])
                parts.append(f"- [{sid}] {a['text']}")
                couverts.update((a["filename"], a["chunk"] + k) for k in range(-1, 4))
    except Exception as e:
        logger.exception(f"Erreur articles thématiques : {e}")

    # 2. RÉGLEMENTATION (recherche sémantique)
    #    - recherche générale + recherche dans les textes en vigueur (décret 2024-1748, loi 2024-005…)
    #    - chaque extrait est complété par le morceau précédent et le suivant (articles entiers)
    #    - texte corrigé des erreurs de numérisation avant d'être lu par le modèle
    try:
        hits = query_collection(REGLEMENTATION_COLLECTION, query_text,
                                n_results=n_reglementation, embed_fn=embed_query_bge)
        hits += _hits_textes_en_vigueur(query_text, n_par_texte=2)
        hits = [h for h in hits if ((h.get("metadata") or {}).get("filename"),
                                    int((h.get("metadata") or {}).get("chunk_id", -99))) not in couverts]
        passages = _passages_etendus(hits, max_passages=n_reglementation + 3, max_caracteres=16000)
        if passages:
            parts.append("\n### Extraits réglementaires pertinents ###")
            for p in passages:
                sid = _register_source(sources, "reglementation", _label_fichier(p["filename"]),
                                       file=p["filename"], chunk=p["chunk"], id=p.get("id"))
                parts.append(f"- [{sid}] (Source : {_label_fichier(p['filename'])}) {p['text']}")
    except Exception as e:
        logger.error(f"Erreur requête réglementation : {e}")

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

    elif question_reglementaire(query_text):
        # question sur les textes : les documents récents de l'utilisateur ne feraient que
        # brouiller la réponse (et prendre la place des articles utiles)
        return ""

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
            ligne = f"- {s.nom} | rang {s.rang or '?'} | {statut}"
            if s.montant_min and s.montant_max and s.montant_min != s.montant_max:
                ligne += f" | montant minimum {s.montant_min:,.0f} F CFA, maximum {s.montant_max:,.0f} F CFA".replace(",", " ")
            elif s.montant_min or s.montant_max:
                ligne += f" | {(s.montant_min or s.montant_max):,.0f} F CFA".replace(",", " ")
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
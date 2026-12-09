"""
Vérification de conformité réglementaire d'un avis de marché public.
Affiche uniquement les anomalies réellement détectées et adossées à un texte
réglementaire — pas de bruit sur les points non vérifiables.
"""
import json
import logging
from .vector_store import query_collection, REGLEMENTATION_COLLECTION
from .bge_embeddings_service import embed_query as embed_query_bge
from .ollama_service import ollama_service

logger = logging.getLogger(__name__)

CONFORMITY_SYSTEM_PROMPT = """Tu es un contrôleur de conformité réglementaire pour les marchés publics du Burkina Faso.
Tu reçois un avis de marché et des extraits de textes réglementaires réels (arrêtés, décrets, circulaires ARCOP/DGCMEF).

RÈGLE STRICTE : ne signale un point QUE si tu as un texte réglementaire précis dans le contexte fourni ET que
l'avis contredit clairement ce texte (calcul à l'appui si pertinent, basé uniquement sur des montants/dates
explicitement écrits dans l'avis). Si tu n'as pas de texte réglementaire précis pour juger un point, ou si l'avis
respecte le texte trouvé, N'INCLUS PAS ce point dans ta réponse — ne liste QUE les vraies non-conformités trouvées.

Examine notamment (uniquement si le contexte le permet avec un texte précis) :
- Le montant de la garantie de soumission par rapport aux seuils réglementaires
- L'adéquation de la procédure choisie au montant du marché
- Les pièces administratives exigées
- Les délais (publication, dépôt, validité des offres)
- Les mentions obligatoires de l'avis

Textes en vigueur : si deux textes se contredisent, applique le plus récent. Le décret
n°2024-1748/PRES/PM/MEF remplace le décret n°2017-049/PRES/PM/MINEFID : n'utilise l'ancien
décret que pour un point que le décret de 2024 ne traite pas.

Contrôles à faire systématiquement, chiffres à l'appui :
- Procédure : selon la nature (travaux, fournitures et services courants, prestations intellectuelles),
  le type d'autorité contractante et le montant prévisionnel (par lot ET au total), la procédure
  choisie est-elle celle prévue par les seuils ?
- Garantie de soumission : pour CHAQUE lot, calcule garantie ÷ montant prévisionnel du lot, en %,
  et compare à la fourchette fixée par le texte.
- Délai de dépôt : compte les jours entre la date de l'avis (ou de publication) et la date limite
  de dépôt, et compare au minimum fixé pour la procédure qui aurait dû s'appliquer.

Méthode : raisonne d'abord dans le champ "analyse" (il ne sera jamais montré à l'utilisateur).
Vérifie chaque point un par un. Ne place dans "anomalies" QUE les points dont tu es certain qu'ils
contredisent un texte fourni. Si ton raisonnement conclut qu'un point est conforme, ou que les textes
fournis ne permettent pas de trancher, ce point NE DOIT PAS figurer dans "anomalies".

Pour chaque non-conformité retenue, "explication" est une constatation ferme de 1 à 3 phrases :
ce que dit l'avis, ce qu'exige le texte (article), et l'écart. Jamais d'hésitation, de « semble »,
de « vérifions », de réévaluation ni de raisonnement dans "explication".

Réponds UNIQUEMENT en JSON valide, structuré exactement ainsi :
{
  "analyse": "<ton raisonnement, point par point (non affiché)>",
  "anomalies": [
    {
      "critere": "<nom court du point en infraction>",
      "explication": "<constatation ferme, 1 à 3 phrases, avec le calcul si pertinent>",
      "reference_reglementaire": "<nom exact du texte source, avec l'article>"
    }
  ],
  "resume": "<synthèse courte des seules non-conformités retenues, ou 'Aucune non-conformité détectée' si la liste est vide>"
}

Si aucune non-conformité certaine n'est trouvée, renvoie "anomalies": [] et le résumé "Aucune non-conformité détectée par rapport aux textes réglementaires disponibles."."""

LONGUEUR_MAX_AVIS = 30000          # caractères de l'avis transmis au modèle
LONGUEUR_MAX_CONTEXTE = 48000      # caractères de textes réglementaires transmis au modèle
MORCEAUX_SUIVANTS = 1              # morceaux ajoutés après chaque extrait trouvé (articles coupés)

REQUETES_CRITERES = [
    "montant garantie de soumission pourcentage taux du marché",
    "garantie de soumission comprise entre un pour cent et trois pour cent du montant prévisionnel",
    "seuils de procédure de passation demande de cotation demande de prix appel d'offres selon montant",
    "pièces administratives exigées des soumissionnaires marchés publics",
    "délais de publication dépôt des offres et validité des offres marchés publics",
    "mentions obligatoires d'un avis de marché public",
]


# Textes en vigueur cherchés en priorité (repérés par leur numéro dans le nom du fichier)
TEXTES_PRIORITAIRES = ("2024-1748",)


def _fichiers_prioritaires() -> list:
    global _CACHE_PRIORITAIRES
    if _CACHE_PRIORITAIRES is None:
        try:
            from .vector_store import get_collection
            metas = get_collection(REGLEMENTATION_COLLECTION).get(include=["metadatas"]).get("metadatas") or []
            noms = {m.get("filename") for m in metas if m and m.get("filename")}
            _CACHE_PRIORITAIRES = sorted(f for f in noms if any(t in f for t in TEXTES_PRIORITAIRES))
        except Exception as e:
            logger.warning(f"Textes prioritaires introuvables : {e}")
            _CACHE_PRIORITAIRES = []
    return _CACHE_PRIORITAIRES


_CACHE_PRIORITAIRES = None


# Articles toujours transmis au modèle (repérés dans le texte des textes prioritaires) :
# seuils des procédures, délais de réception des offres, garantie de soumission.
ARTICLES_CLES = (
    r"Article\s*6\s*[:.\-–]",
    r"Article\s*95\b(?!\s*\d)",
    r"Article\s*100\b(?!\s*\d)",
    r"garantie de soumission[\s\S]{0,400}(trois pour cent|3\s*%)",
)


def _articles_cles() -> list:
    """Extraits des articles clés des textes en vigueur, sous forme de « hits »."""
    global _CACHE_ARTICLES_CLES
    if _CACHE_ARTICLES_CLES is not None:
        return _CACHE_ARTICLES_CLES
    import re
    trouves = []
    try:
        from .vector_store import get_collection
        collection = get_collection(REGLEMENTATION_COLLECTION)
        for f in _fichiers_prioritaires():
            res = collection.get(where={"filename": f}, include=["documents", "metadatas"])
            morceaux = sorted(
                ((int(m["chunk_id"]), d, m) for d, m in zip(res.get("documents") or [], res.get("metadatas") or [])
                 if m and m.get("chunk_id") is not None),
                key=lambda x: x[0])
            for motif in ARTICLES_CLES:
                rx = re.compile(motif, re.I)
                for n, doc, meta in morceaux:
                    if rx.search(doc or ""):
                        trouves.append({"text": doc, "metadata": meta, "id": f"{f}#{n}"})
                        break
    except Exception as e:
        logger.warning(f"Articles clés introuvables : {e}")
    _CACHE_ARTICLES_CLES = trouves
    return trouves


_CACHE_ARTICLES_CLES = None


def _collect_hits(n_par_requete: int = 3) -> list:
    vus = set()
    hits_dedupliques = []
    prioritaires = _fichiers_prioritaires()
    for requete in REQUETES_CRITERES:
        hits = []
        try:
            hits += query_collection(REGLEMENTATION_COLLECTION, requete, n_results=n_par_requete, embed_fn=embed_query_bge)
        except Exception as e:
            logger.error(f"Erreur récupération réglementation pour '{requete}': {e}")
        for f in prioritaires:
            try:
                hits += query_collection(REGLEMENTATION_COLLECTION, requete, n_results=2,
                                         embed_fn=embed_query_bge, where={"filename": f})
            except Exception as e:
                logger.warning(f"Recherche dans {f} impossible : {e}")
        if not hits:
            continue
        for h in hits:
            meta = h.get("metadata", {})
            cle = (meta.get("filename", ""), h.get("text", "")[:50])
            if cle in vus:
                continue
            vus.add(cle)
            hits_dedupliques.append(h)
    return hits_dedupliques


def _passages_complets(hits: list) -> list:
    """Les textes sont indexés en morceaux d'environ 2 000 caractères : un article peut être
    coupé en deux. Pour chaque extrait trouvé, on ajoute le morceau précédent et le(s)
    suivant(s) du même fichier, puis on fusionne les morceaux qui se suivent, afin que le
    modèle reçoive des articles entiers."""
    from .vector_store import get_collection
    par_fichier = {}
    for h in hits:
        meta = h.get("metadata") or {}
        f, n = meta.get("filename"), meta.get("chunk_id")
        if f is None or n is None:
            par_fichier.setdefault(("__brut__", id(h)), {})[0] = h.get("text", "")
            continue
        par_fichier.setdefault(f, {})[int(n)] = h.get("text", "")

    try:
        collection = get_collection(REGLEMENTATION_COLLECTION)
    except Exception as e:
        logger.warning(f"Extension des extraits impossible : {e}")
        collection = None

    if collection is not None:
        for f, morceaux in par_fichier.items():
            if isinstance(f, tuple):
                continue
            voulus = set()
            for n in list(morceaux):
                voulus.update(range(n - 1, n + MORCEAUX_SUIVANTS + 1))
            manquants = sorted(k for k in voulus if k >= 0 and k not in morceaux)
            if not manquants:
                continue
            try:
                res = collection.get(where={"$and": [{"filename": f}, {"chunk_id": {"$in": manquants}}]},
                                     include=["documents", "metadatas"])
                for doc, meta in zip(res.get("documents") or [], res.get("metadatas") or []):
                    if meta and meta.get("chunk_id") is not None:
                        morceaux[int(meta["chunk_id"])] = doc
            except Exception as e:
                logger.warning(f"Morceaux voisins introuvables pour {f} : {e}")

    passages, total = [], 0
    for f, morceaux in par_fichier.items():
        nom = "" if isinstance(f, tuple) else f
        suite, prec = [], None
        for n in sorted(morceaux):
            if prec is not None and n != prec + 1:
                passages.append({"filename": nom, "text": _fusionner(suite)})
                suite = []
            suite.append(morceaux[n])
            prec = n
        if suite:
            passages.append({"filename": nom, "text": _fusionner(suite)})
    # Les textes en vigueur passent en premier, pour ne jamais être coupés par la limite de taille
    passages.sort(key=lambda p: 0 if any(t in p["filename"] for t in TEXTES_PRIORITAIRES) else 1)
    gardes = []
    for p in passages:
        if total + len(p["text"]) > LONGUEUR_MAX_CONTEXTE:
            break
        gardes.append(p)
        total += len(p["text"])
    global _DERNIERS_MORCEAUX
    _DERNIERS_MORCEAUX = {f: m for f, m in par_fichier.items() if not isinstance(f, tuple)}
    return gardes


_DERNIERS_MORCEAUX = {}


def _fusionner(morceaux: list) -> str:
    """Recolle des morceaux consécutifs en retirant le chevauchement éventuel."""
    texte = morceaux[0]
    for m in morceaux[1:]:
        chevauchement = 0
        for k in range(min(300, len(texte), len(m)), 20, -1):
            if texte.endswith(m[:k]):
                chevauchement = k
                break
        texte += ("" if chevauchement else "\n") + m[chevauchement:]
    return texte


def check_conformity(document_text: str) -> dict:
    hits = _articles_cles() + _collect_hits()

    if not hits:
        logger.warning("REGLEMENTATION_COLLECTION vide sur les requêtes ciblées — vérifiez l'import ARCOP.")
        return {
            'success': True,
            'anomalies': [],
            'resume': "Aucun texte réglementaire trouvé dans la base indexée pour vérifier ce document.",
            'verdict_global': 'conforme',
            'reglementation_trouvee': False,
        }

    passages = _passages_complets(hits)
    context = "### Extraits réglementaires pertinents ###\n" + "\n\n".join(
        f"[Source : {p['filename']}]\n{p['text']}" for p in passages
    )

    prompt = f"""{context}

### Avis de marché à vérifier ###
{document_text[:LONGUEUR_MAX_AVIS]}

Vérifie la conformité de cet avis. Ne liste QUE les vraies non-conformités trouvées, avec preuve réglementaire."""

    result = ollama_service.generate_response(prompt, CONFORMITY_SYSTEM_PROMPT, json_mode=True, temperature=0.1)

    if not result.get('success'):
        return {'success': False, 'error': result.get('error', 'Erreur inconnue'), 'anomalies': []}

    parsed = _parse_json_response(result['response'])
    parsed['success'] = True
    parsed['reglementation_trouvee'] = True

    parsed.pop('analyse', None)  # raisonnement interne du modèle, jamais affiché
    _lier_references(parsed.get('anomalies') or [], hits, _DERNIERS_MORCEAUX)
    return nettoyer_resultat(parsed)


# Formulations qui montrent que le modèle n'a PAS trouvé d'écart certain
_MARQUEURS_NON_ANOMALIE = (
    "pas d'anomalie", "pas de non-conformité", "pas de non conformité", "aucune non-conformité",
    "aucune anomalie", "n'y a donc pas", "il n'y a pas", "ne peux pas", "ne permet pas de vérifier",
    "ne permettent pas de", "ne précisent pas", "ne précise pas", "re-évaluation", "réévaluation",
    "re-evaluation", "vérifions", "verifions", "semble adapt", "semble correct", "semble conforme",
    "est conforme", "sont conformes", "procédure est correcte", "on peut supposer", "je ne peux",
    "avec les extraits fournis", "pas d'écart",
)
_LONGUEUR_MAX_EXPLICATION = 900


def _est_non_conformite_certaine(a) -> bool:
    if not isinstance(a, dict) or not (a.get('critere') or a.get('explication')):
        return False
    texte = f"{a.get('critere') or ''} {a.get('explication') or ''}".lower().replace('’', "'")
    if any(m in texte for m in _MARQUEURS_NON_ANOMALIE):
        return False
    if len(str(a.get('explication') or '')) > _LONGUEUR_MAX_EXPLICATION:
        return False
    return True


def nettoyer_resultat(resultat: dict) -> dict:
    """Ne garde que les non-conformités certaines et remet le résumé en cohérence.
    S'applique aussi aux résultats déjà enregistrés."""
    if not isinstance(resultat, dict):
        return resultat
    resultat = dict(resultat)
    resultat.pop('analyse', None)
    anomalies = [a for a in (resultat.get('anomalies') or []) if _est_non_conformite_certaine(a)]
    resultat['anomalies'] = anomalies
    resultat['verdict_global'] = 'conforme' if not anomalies else 'non_conforme'
    resume = str(resultat.get('resume') or '')
    dit_aucune = 'aucune non-conformité' in resume.lower() or 'aucune non conformité' in resume.lower()
    if not anomalies:
        if not resume or not dit_aucune:
            resultat['resume'] = "Aucune non-conformité détectée par rapport aux textes réglementaires disponibles."
    elif not resume or dit_aucune:
        criteres = [str(a.get('critere')).strip() for a in anomalies if a.get('critere')]
        resultat['resume'] = (f"{len(anomalies)} non-conformité{'s' if len(anomalies) > 1 else ''} détectée{'s' if len(anomalies) > 1 else ''}"
                              + (" : " + " ; ".join(criteres) + "." if criteres else "."))
    return resultat


def _parse_json_response(raw: str) -> dict:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning(f"Conformité non parsable en JSON: {raw[:300]}")
        return {'anomalies': [], 'resume': raw[:500], 'error': 'Réponse du modèle non parsable en JSON'}


def _lier_references(anomalies: list, hits: list, morceaux: dict = None) -> None:
    """Associe chaque « reference_reglementaire » au texte indexé correspondant, et le lien
    s'ouvre sur le passage qui contient l'article cité (pas seulement sur le bon fichier)."""
    import difflib
    import re
    from .source_links import source_url

    def norm(t):
        t = re.sub(r"\.(pdf|docx|txt)$", "", str(t or ""), flags=re.I)
        return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

    morceaux = dict(morceaux or {})
    for h in hits:
        meta = h.get("metadata") or {}
        f, n = meta.get("filename"), meta.get("chunk_id")
        if f and n is not None:
            morceaux.setdefault(f, {}).setdefault(int(n), h.get("text", ""))

    for a in anomalies:
        if not isinstance(a, dict):
            continue
        ref_brut = str(a.get("reference_reglementaire") or "")
        ref = norm(ref_brut)
        if not ref:
            continue
        nums = set(re.findall(r"\d{4} \d{2,5}", ref))
        meilleur, score = None, 0.0
        for f in morceaux:
            nf = norm(f)
            s = difflib.SequenceMatcher(None, ref[:120], nf[:120]).ratio()
            if nums and any(n in nf for n in nums):
                s += 0.5
            if ref in nf or nf in ref:
                s += 0.5
            if s > score:
                meilleur, score = f, s
        if not meilleur or score < 0.55:
            continue
        a["source_url"] = source_url({"kind": "reglementation", "file": meilleur,
                                      "chunk": _morceau_de_l_article(ref_brut, a, morceaux[meilleur])})


def _morceau_de_l_article(reference: str, anomalie: dict, morceaux: dict):
    """Choisit le morceau du texte où commence l'article cité (« Article 6 »).
    À défaut, le morceau le plus proche de l'explication."""
    import re
    if not morceaux:
        return None
    m = re.search(r"art(?:icle|\.)?\s*(\d+)", reference, re.I) or \
        re.search(r"art(?:icle|\.)?\s*(\d+)", str(anomalie.get("explication") or ""), re.I)
    if m:
        num = m.group(1)
        # d'abord le titre de l'article (« Article 6 : »), sinon toute mention « Article 6 »
        for motif in (re.compile(r"(^|\n|\s)Article\s*" + num + r"\s*[:.\-–]", re.I),
                      re.compile(r"(^|\n)\s*Article\s*" + num + r"\b(?!\s*\d)"),
                      re.compile(r"\bArticle\s*" + num + r"\b(?!\s*\d)", re.I)):
            for n in sorted(morceaux):
                if motif.search(morceaux[n] or ""):
                    return n
    mots = set(re.findall(r"\w{5,}", str(anomalie.get("explication") or "").lower()))
    return max(morceaux, key=lambda n: len(mots & set(re.findall(r"\w{5,}", (morceaux[n] or "").lower()))))

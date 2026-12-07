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

Réponds UNIQUEMENT en JSON valide, structuré exactement ainsi :
{
  "anomalies": [
    {
      "critere": "<nom du point en infraction>",
      "explication": "<justification précise, avec le calcul si pertinent>",
      "reference_reglementaire": "<nom exact du texte source>"
    }
  ],
  "resume": "<synthèse courte, uniquement des anomalies réelles trouvées, ou 'Aucune non-conformité détectée' si la liste est vide>"
}

Si aucune non-conformité réelle n'est trouvée, renvoie "anomalies": [] et le résumé "Aucune non-conformité détectée par rapport aux textes réglementaires disponibles."."""

REQUETES_CRITERES = [
    "montant garantie de soumission pourcentage taux du marché",
    "seuils de procédure de passation demande de cotation demande de prix appel d'offres selon montant",
    "pièces administratives exigées des soumissionnaires marchés publics",
    "délais de publication dépôt des offres et validité des offres marchés publics",
    "mentions obligatoires d'un avis de marché public",
]


def _collect_hits(n_par_requete: int = 4) -> list:
    vus = set()
    hits_dedupliques = []
    for requete in REQUETES_CRITERES:
        try:
            hits = query_collection(REGLEMENTATION_COLLECTION, requete, n_results=n_par_requete, embed_fn=embed_query_bge)
        except Exception as e:
            logger.error(f"Erreur récupération réglementation pour '{requete}': {e}")
            continue
        for h in hits:
            meta = h.get("metadata", {})
            cle = (meta.get("filename", ""), h.get("text", "")[:50])
            if cle in vus:
                continue
            vus.add(cle)
            hits_dedupliques.append(h)
    return hits_dedupliques


def check_conformity(document_text: str) -> dict:
    hits = _collect_hits()

    if not hits:
        logger.warning("REGLEMENTATION_COLLECTION vide sur les requêtes ciblées — vérifiez l'import ARCOP.")
        return {
            'success': True,
            'anomalies': [],
            'resume': "Aucun texte réglementaire trouvé dans la base indexée pour vérifier ce document.",
            'verdict_global': 'conforme',
            'reglementation_trouvee': False,
        }

    context = "### Extraits réglementaires pertinents ###\n" + "\n\n".join(
        f"[Source : {h['metadata'].get('filename', '')}]\n{h['text']}" for h in hits
    )

    prompt = f"""{context}

### Avis de marché à vérifier ###
{document_text[:9000]}

Vérifie la conformité de cet avis. Ne liste QUE les vraies non-conformités trouvées, avec preuve réglementaire."""

    result = ollama_service.generate_response(prompt, CONFORMITY_SYSTEM_PROMPT, json_mode=True, temperature=0.1)

    if not result.get('success'):
        return {'success': False, 'error': result.get('error', 'Erreur inconnue'), 'anomalies': []}

    parsed = _parse_json_response(result['response'])
    parsed['success'] = True
    parsed['reglementation_trouvee'] = True

    anomalies = parsed.get('anomalies') or []
    _lier_references(anomalies, hits)
    parsed['anomalies'] = anomalies
    parsed['verdict_global'] = 'conforme' if not anomalies else 'non_conforme'
    if not parsed.get('resume'):
        parsed['resume'] = "Aucune non-conformité détectée." if not anomalies else f"{len(anomalies)} non-conformité(s) détectée(s)."

    return parsed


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


def _lier_references(anomalies: list, hits: list) -> None:
    """Associe chaque « reference_reglementaire » au texte indexé correspondant (lien cliquable)."""
    import difflib
    import re
    from .source_links import source_url

    def norm(t):
        t = re.sub(r"\.(pdf|docx|txt)$", "", str(t or ""), flags=re.I)
        return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

    fichiers = {}
    for h in hits:
        meta = h.get("metadata") or {}
        f = meta.get("filename")
        if f and f not in fichiers:
            fichiers[f] = meta.get("chunk_id")
    for a in anomalies:
        if not isinstance(a, dict):
            continue
        ref = norm(a.get("reference_reglementaire"))
        if not ref:
            continue
        nums = set(re.findall(r"\d{4} \d{2,5}", ref))
        meilleur, score = None, 0.0
        for f in fichiers:
            nf = norm(f)
            s = difflib.SequenceMatcher(None, ref[:120], nf[:120]).ratio()
            if nums and any(n in nf for n in nums):
                s += 0.5
            if ref in nf or nf in ref:
                s += 0.5
            if s > score:
                meilleur, score = f, s
        if meilleur and score >= 0.55:
            a["source_url"] = source_url({"kind": "reglementation", "file": meilleur,
                                          "chunk": fichiers[meilleur]})

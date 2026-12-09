"""
Détection d'anomalies RAG : contexte réglementaire + historique -> LLM -> JSON structuré.
"""
import json
import logging
from .rag_utils import build_rag_context
from .ollama_service import ollama_service

logger = logging.getLogger(__name__)

ANOMALY_SYSTEM_PROMPT = """Tu es un expert en audit des marchés publics du Burkina Faso.

RÉPARTITION DU TRAVAIL (important) : DAD-SCORE vérifie déjà par calcul, à partir des données
extraites, (1) les IFU, RCCM, numéros de téléphone et représentants partagés entre soumissionnaires,
(2) les offres de couverture (écarts réguliers entre offres), (3) les montants atypiques par rapport
aux marchés passés, (4) la concentration des attributaires d'une entité, (5) une même entreprise
attributaire de plusieurs lots, (6) une même entreprise avec des IFU ou RCCM différents selon les
lots. NE SIGNALE PAS ces six points : ils seraient en double. Concentre-toi sur le reste : motifs de rejet, cohérence des montants
lus/corrigés, procédure et seuils, délais, garanties, découpage, mentions du document, etc.

STRUCTURE DES DOCUMENTS DE RÉSULTATS PROVISOIRES (important) :
- Un appel d'offre est souvent découpé en plusieurs LOTS distincts (colonne "N° lot").
- Un même soumissionnaire peut légitimement soumissionner sur PLUSIEURS lots différents,
  avec des montants et statuts de conformité différents selon le lot. CE N'EST PAS UNE ANOMALIE.
- Ne signale une "duplication suspecte" QUE si le même soumissionnaire apparaît PLUSIEURS FOIS
  DANS LE MÊME LOT avec des montants incohérents et sans explication dans les observations.
- Si le document semble tronqué ou incomplet (phrase interrompue, tableau non terminé, nombre
  de plis annoncé supérieur aux lignes présentes), classe ce constat séparément comme
  "document incomplet / extraction tronquée" (gravité faible, ce n'est pas une fraude), et ne
  tire aucune conclusion sur les soumissionnaires manquants.

Analyse le document fourni et détecte les anomalies en te basant STRICTEMENT sur le contexte donné :
1. Les extraits réglementaires fournis
2. Les marchés similaires historiques fournis (pour comparer montants, délais, nombre de soumissionnaires)

Chaque extrait du contexte commence par un identifiant [S1], [S2]… : pour chaque anomalie,
indique dans "sources" les identifiants des extraits qui la justifient (liste vide si l'anomalie
vient uniquement du document analysé). Ne mets pas ces identifiants dans le texte.
Ne répète pas deux fois la même anomalie.

Si le contexte est insuffisant pour juger un point, dis-le au lieu de deviner. Ne te base jamais sur des connaissances externes au contexte fourni.

Réponds UNIQUEMENT avec un JSON valide, sans texte avant/après, sans balises markdown, structuré exactement ainsi :
{
  "score": <float 0-100, 100 = aucune anomalie>,
  "anomalies": ["<description anomalie 1>", "<description anomalie 2>"],
  "anomalies_detail": [{"titre": "<intitulé court, 3 à 8 mots>", "description": "<explication factuelle>", "gravite": "faible|moyenne|elevee", "sources": ["S1"]}],
  "points_forts": ["..."],
  "points_amelioration": ["..."],
  "recommandations": "<texte synthetique>",
  "resume": "<resume court du document>"
}"""


def detect_anomalies(document_text: str) -> dict:
    sources = []
    context = build_rag_context(document_text, sources=sources)

    user_prompt = f"""### Contexte de référence ###
{context if context else "Aucun contexte trouvé dans la base de connaissances. Base-toi sur tes connaissances générales du droit des marchés publics burkinabè, en le précisant."}

### Document à analyser ###
{document_text[:20000]}

Analyse ce document et détecte les anomalies."""

    result = ollama_service.generate_response(user_prompt, ANOMALY_SYSTEM_PROMPT, json_mode=True, temperature=0.1)

    if not result.get('success'):
        return {
            'success': False,
            'error': result.get('error', 'Erreur inconnue'),
            'anomalies': [],
            'score': None,
            'recommandations': '',
        }

    parsed = _parse_json_response(result['response'])
    _attacher_sources(parsed, sources)
    parsed['success'] = True
    parsed.setdefault('rag_context_used', bool(context))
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
        logger.warning(f"Réponse LLM non parsable en JSON: {raw[:200]}")
        return {
            'score': None,
            'anomalies': [],
            'points_forts': [],
            'points_amelioration': [],
            'recommandations': '',
            'resume': raw[:500],
            'error': 'Réponse du modèle non parsable en JSON',
        }


def _attacher_sources(parsed: dict, sources: list) -> None:
    """Remplace les identifiants S1, S2… de chaque anomalie par {label, url} cliquables."""
    import re
    from .source_links import source_url
    by_id = {s["sid"]: s for s in sources}
    for a in parsed.get("anomalies_detail") or []:
        if not isinstance(a, dict):
            continue
        a.setdefault("type", "ia")
        ids = a.get("sources") or []
        if isinstance(ids, str):
            ids = [ids]
        ids += re.findall(r"S\d+", str(a.get("reference_contexte") or ""))
        liens, vus = [], set()
        for sid in ids:
            sid = "S" + str(sid).strip().lstrip("Ss[").rstrip("]")
            src = by_id.get(sid)
            if src and sid not in vus:
                vus.add(sid)
                liens.append({"label": src["label"], "url": source_url(src)})
        a["sources"] = liens
        a.pop("reference_contexte", None)

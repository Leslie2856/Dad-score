"""
Extraction structurée d'un fichier de résultats provisoires (PDF) vers un JSON
exploitable pour l'ingestion en base et la détection d'anomalies.
"""
import json
import logging
from .ollama_service import ollama_service

logger = logging.getLogger(__name__)

EXTRACTION_SYSTEM_PROMPT = """Tu es un extracteur de données pour les résultats provisoires de marchés publics du Burkina Faso.
Lis le document et renvoie UNIQUEMENT un JSON valide (sans texte, sans markdown), structuré exactement ainsi :

{
  "reference": "<référence de l'avis>",
  "entite": "<entité contractante>",
  "objet": "<objet du marché>",
  "type_procedure": "<Demande de prix | Appel d'offres ouvert | ...>",
  "financement": "<financement ou null>",
  "nombre_plis": <entier ou null>,
  "date_depouillement": "<date JJ/MM/AAAA ou null>",
  "lots": [
    {
      "nom_lot": "<nom du lot, 'Lot unique' si pas de lot>",
      "objet": "<objet du lot ou null>",
      "soumissionnaires": [
        {
          "nom": "<nom entreprise>",
          "ifu": "<IFU ou null>",
          "rccm": "<RCCM ou null>",
          "telephone": "<téléphone ou null>",
          "representant": "<représentant ou null>",
          "rang": <entier ou null>,
          "est_attributaire": <true|false>,
          "statut": "<attributaire|conforme|non_conforme|non_classe>",
          "observation": "<texte libre>",
          "montant_min": <nombre ou null>,
          "montant_max": <nombre ou null>
        }
      ]
    }
  ]
}

Règles :
- Si un seul montant est indiqué (pas de fourchette), mets la même valeur dans montant_min et montant_max.
- N'invente aucune donnée absente du document : mets null.
- Si pas de lots explicites, crée un seul lot "Lot unique" avec tous les soumissionnaires."""


def extract_structured_data(document_text: str) -> dict:
    prompt = f"### Document à extraire ###\n{document_text[:12000]}\n\nExtrait les données selon le schéma demandé."
    result = ollama_service.generate_response(prompt, EXTRACTION_SYSTEM_PROMPT, json_mode=True, temperature=0.1)

    if not result.get('success'):
        return {'success': False, 'error': result.get('error', 'Erreur inconnue')}

    parsed = _parse_json_response(result['response'])
    if parsed is None:
        return {'success': False, 'error': 'Extraction non parsable en JSON'}
    parsed['success'] = True
    return parsed


def _parse_json_response(raw: str):
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning(f"Extraction non parsable en JSON: {raw[:300]}")
        return None
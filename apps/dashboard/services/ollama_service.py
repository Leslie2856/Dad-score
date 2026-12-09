"""
Service d'intégration avec Ollama pour le modèle configuré (qwen2.5:7b, nemotron-3-super:cloud, etc.).
Gère les interactions avec le modèle LLM pour toutes les fonctionnalités.
Le chatbot et l'analyse de documents s'appuient désormais sur le RAG (réglementation + historique).
"""
import requests
import json
import logging
from typing import Dict, List, Optional, Any
from django.conf import settings
from .rag_utils import build_rag_context

logger = logging.getLogger(__name__)

# Taille maximale du contexte envoyé au modèle pour l'assistant (caractères)
LONGUEUR_MAX_CONTEXTE_CHAT = 40000


class OllamaService:
    """
    Service pour interagir avec l'API Ollama.
    """

    def __init__(self):
        self.base_url = settings.OLLAMA_CONFIG['BASE_URL']
        self.model = settings.OLLAMA_CONFIG['MODEL']
        self.timeout = settings.OLLAMA_CONFIG['TIMEOUT']
        self.max_tokens = settings.OLLAMA_CONFIG['MAX_TOKENS']
        self.temperature = settings.OLLAMA_CONFIG['TEMPERATURE']
        self.provider = settings.OLLAMA_CONFIG.get('PROVIDER', 'ollama')
        self.api_key = settings.OLLAMA_CONFIG.get('API_KEY', '')
        self.disable_thinking = settings.OLLAMA_CONFIG.get('DISABLE_THINKING', True)
        self._session = requests.Session()  # connexion HTTPS réutilisée entre les appels

    def _openai_client(self):
        """Client OpenAI unique (identique au détecteur de plagiat), ou None si le paquet manque."""
        if getattr(self, '_client', None) is None:
            try:
                from openai import OpenAI
            except ImportError:
                self._client = False
            else:
                self._client = OpenAI(
                    base_url=self.base_url,
                    api_key=self.api_key or 'not-needed',
                    timeout=self.timeout,
                    max_retries=0,
                )
        return self._client or None

    def _chat_openai_compatible(self, messages, json_mode: bool = False, temperature: float = None) -> str:
        """Appel du serveur distant compatible OpenAI. Renvoie le texte de la réponse."""
        extra = {'chat_template_kwargs': {'enable_thinking': False}, 'think': False} if self.disable_thinking else {}
        if json_mode:
            # Sortie JSON garantie : moins de réponses inexploitables, pas de texte superflu
            extra['response_format'] = {'type': 'json_object'}
        extra = extra or None
        temp = self.temperature if temperature is None else temperature
        client = self._openai_client()

        if client is not None:
            kwargs = dict(model=self.model, messages=messages,
                          temperature=temp, max_tokens=self.max_tokens)
            body = dict(extra or {})
            rf = body.pop('response_format', None)
            if rf:
                kwargs['response_format'] = rf
            try:
                resp = client.chat.completions.create(**kwargs, **({'extra_body': body} if body else {}))
            except Exception as exc:
                if extra and getattr(exc, 'status_code', None) == 400:
                    kwargs.pop('response_format', None)
                    resp = client.chat.completions.create(**kwargs)
                else:
                    raise
            return resp.choices[0].message.content or ''

        # Repli sans le paquet openai : même requête en HTTP direct
        headers = {'Content-Type': 'application/json'}
        if self.api_key:
            headers['Authorization'] = f'Bearer {self.api_key}'
        payload = {'model': self.model, 'messages': messages, 'stream': False,
                   'temperature': temp, 'max_tokens': self.max_tokens}
        if extra:
            payload.update(extra)
        url = f"{self.base_url}/chat/completions"
        r = self._session.post(url, json=payload, headers=headers, timeout=self.timeout)
        if r.status_code == 400 and extra:
            for k in extra:
                payload.pop(k, None)
            r = self._session.post(url, json=payload, headers=headers, timeout=self.timeout)
        if r.status_code != 200:
            raise RuntimeError(f"Erreur API: {r.status_code} - {r.text[:300]}")
        choices = r.json().get('choices') or [{}]
        return (choices[0].get('message') or {}).get('content', '') or ''

    def generate_response(self, prompt: str, system_prompt: str = None,
                          json_mode: bool = False, temperature: float = None) -> Dict[str, Any]:
        """
        Génère une réponse du modèle LLM.
        """
        try:
            messages = []

            if system_prompt:
                messages.append({'role': 'system', 'content': system_prompt})

            messages.append({'role': 'user', 'content': prompt})

            if self.provider == 'openai_compatible':
                content = self._chat_openai_compatible(messages, json_mode=json_mode, temperature=temperature)
                return {'success': True, 'response': content, 'raw': None}

            payload = {
                'model': self.model,
                'messages': messages,
                'stream': False,
                'options': {
                    'temperature': self.temperature,
                    'num_predict': self.max_tokens,
                }
            }
            response = requests.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout
            )

            if response.status_code == 200:
                data = response.json()
                return {
                    'success': True,
                    'response': data.get('message', {}).get('content', ''),
                    'raw': data
                }
            else:
                logger.error(f"Erreur Ollama: {response.status_code} - {response.text}")
                return {
                    'success': False,
                    'error': f"Erreur API: {response.status_code}",
                    'response': "Désolé, une erreur est survenue lors de la communication avec le modèle."
                }

        except requests.exceptions.Timeout:
            logger.error("Timeout Ollama")
            return {
                'success': False,
                'error': "Timeout",
                'response': "La requête a pris trop de temps. Veuillez réessayer."
            }
        except Exception as e:
            logger.exception(f"Erreur LLM ({self.model}): {e}")
            texte = f"{type(e).__name__} {e}".lower()
            if 'timeout' in texte or 'timed out' in texte:
                message = ("Le modèle a mis trop de temps à répondre. Réessayez dans un instant ; "
                           "si cela se répète, posez une question plus courte ou plus précise.")
            elif any(m in texte for m in ('connect', 'connection', 'name resolution', 'unreachable', 'refused')):
                message = ("Impossible de joindre le serveur du modèle. Vérifiez la connexion "
                           "Internet et Tailscale, puis réessayez.")
            elif any(m in texte for m in ('context', 'too long', 'maximum', 'token', '413')):
                message = ("La question a demandé trop de texte de référence pour le modèle. "
                           "Reformulez-la de façon plus précise (un marché, un article, un texte).")
            elif any(m in texte for m in ('401', '403', 'unauthorized', 'api key', 'forbidden')):
                message = "Le serveur du modèle refuse l'accès : vérifiez la clé d'API dans le fichier .env."
            else:
                message = f"Le modèle n'a pas pu répondre ({type(e).__name__}). Veuillez réessayer."
            return {
                'success': False,
                'error': str(e),
                'response': message
            }

    def analyser_document(self, contenu: str, type_document: str = 'appel_offre') -> Dict[str, Any]:
        """
        Analyse un document (appel d'offre, offre, document juridique),
        en s'appuyant sur le RAG (réglementation + historique) quand c'est pertinent.
        """
        system_prompts = {
            'appel_offre': """
                Vous êtes un expert en analyse d'appels d'offre pour les marchés publics du Burkina Faso.
                Vous disposez d'un contexte de référence (réglementation + marchés historiques similaires) :
                appuyez-vous dessus quand il est pertinent, et signalez-le si le contexte est insuffisant
                plutôt que de deviner.

                STRUCTURE DES DOCUMENTS (important) : un appel d'offre est souvent découpé en LOTS
                distincts. Un même soumissionnaire peut légitimement apparaître sur plusieurs lots
                avec des montants différents - ce n'est pas une incohérence en soi.

                Analysez le document et fournissez :
                1. Un résumé structuré, lot par lot si applicable
                2. Les points clés (dates, montants, critères, délais)
                3. Les conditions d'éligibilité
                4. Les exigences techniques
                5. Les anomalies ou incohérences détectées
                6. Une évaluation de la complexité
                Soyez précis et professionnel.
            """,
            'offre': """
                Vous êtes un expert en évaluation d'offres de services pour les marchés publics du Burkina Faso.
                Vous disposez d'un contexte de référence (réglementation + marchés historiques similaires) :
                appuyez-vous dessus quand il est pertinent, et signalez-le si le contexte est insuffisant
                plutôt que de deviner.

                STRUCTURE DES DOCUMENTS DE RÉSULTATS PROVISOIRES (important) :
                - Un appel d'offre est souvent découpé en plusieurs LOTS distincts (colonne "N° lot").
                - Un même soumissionnaire peut légitimement soumissionner sur PLUSIEURS lots différents,
                  avec des montants et statuts de conformité différents selon le lot. Ce n'est PAS une
                  anomalie en soi.
                - Ne considérez une répétition d'un soumissionnaire comme suspecte QUE si elle apparaît
                  plusieurs fois DANS LE MÊME LOT avec des montants différents et sans justification.
                - Si le document semble incomplet ou tronqué, signalez-le comme
                  "document incomplet / extraction tronquée" plutôt que comme anomalie de fond.

                Analysez l'offre et fournissez :
                1. Une évaluation générale
                2. Les points forts
                3. Les faiblesses ou risques
                4. La conformité avec les exigences
                5. Un score estimatif
                6. Des recommandations d'amélioration
                7. La détection d'anomalies (en respectant les règles ci-dessus sur les lots)
                Soyez objectif et détaillé.
            """,
            'juridique': """
                Vous êtes un expert juridique en droit des marchés publics du Burkina Faso.
                Vous disposez d'un contexte de référence réglementaire : appuyez-vous dessus,
                et signalez si le contexte est insuffisant plutôt que de deviner.
                Analysez le document juridique et fournissez :
                1. La conformité légale
                2. Les articles et lois applicables
                3. Les obligations contractuelles
                4. Les risques juridiques
                5. Les clauses importantes
                6. Les recommandations
                Soyez rigoureux et précis.
            """
        }

        system_prompt = system_prompts.get(type_document, system_prompts['appel_offre'])

        # Récupération du contexte RAG pertinent pour ce document
        context = build_rag_context(contenu)

        prompt = f"""### Contexte de référence (réglementation + marchés similaires) ###
{context if context else "Aucun contexte trouvé dans la base de connaissances."}

### Document à analyser ###
{contenu[:15000]}

Fournissez une analyse complète et structurée de ce document, en vous appuyant sur le contexte ci-dessus quand c'est pertinent.
"""

        result = self.generate_response(prompt, system_prompt)

        # Structure TOUJOURS complète (succès ou échec), pour que les templates
        # n'aient jamais de clé manquante à résoudre.
        return {
            'success': result['success'],
            'error': result.get('error'),
            'status': 'Analyse effectuée' if result['success'] else 'Erreur',
            'type': type_document,
            'analyse': result.get('response', ''),
            'resume': None,
            'summary': None,
            'score': None,
            'points_forts': [],
            'points_amelioration': [],
            'recommandations': '',
            'rag_context_used': bool(context),
        }

    def detecter_anomalies(self, contenu: str) -> Dict[str, Any]:
        """
        Conservé pour compatibilité, mais la détection réelle passe désormais
        par apps.dashboard.services.anomaly_detector.detect_anomalies (RAG).
        """
        system_prompt = """
            Vous êtes un expert en détection d'anomalies dans les marchés publics.
            Analysez le document et identifiez :
            1. Les incohérences
            2. Les informations manquantes
            3. Les contradictions
            4. Les risques potentiels
            5. Les non-conformités
            6. Les erreurs de calcul
            Classez les anomalies par gravité (Critique, Élevée, Moyenne, Faible).
        """

        prompt = f"""
        Analysez ce document pour détecter des anomalies :

        {contenu[:15000]}

        Fournissez une liste structurée des anomalies détectées.
        """

        return self.generate_response(prompt, system_prompt)

    def chat_marche_public(
        self,
        question: str,
        historique: List[Dict] = None,
        user=None
    ) -> Dict[str, Any]:

        """
        Chat intelligent sur les marchés publics.

        Sources utilisées :

        1. Documents personnels
        2. FAISS : documents.json + embeddings.npy + metadata.json
        3. Réglementation Chroma
        4. Historique Chroma
        5. Base SQL
        """

        system_prompt = """
    Vous êtes un assistant expert en marchés publics pour DAD-SCORE,
    au Burkina Faso.

    Vous disposez de plusieurs sources de données fournies avec chaque question :

    1. Documents personnels de l'utilisateur
    2. Corpus documentaire indexé avec embeddings
    3. Réglementation
    4. Marchés historiques
    5. Base structurée SQL

    RÈGLE ABSOLUE :

    Lorsque les informations demandées se trouvent dans le contexte fourni,
    utilisez ces informations en priorité.

    N'inventez jamais une référence, une date, un montant,
    une entreprise ou une information qui n'est pas présente
    dans le contexte.

    Si plusieurs documents contiennent des informations pertinentes,
    croisez-les.

    Si une information n'est pas trouvée dans les documents fournis,
    dites clairement que l'information n'a pas été trouvée.

    Pour une question demandant une liste de références,
    retournez toutes les références trouvées dans le contexte pertinent
    et évitez les doublons.

    TEXTES RÉGLEMENTAIRES :
    - Le décret n°2024-1748/PRES/PM/MEF du 31 décembre 2024 est le texte en vigueur sur la
      passation des marchés ; il remplace le décret 2017-049. Quand la section « Articles du
      décret n°2024-1748 » est présente, répondez à partir de ces articles, en citant leur numéro.
    - Pour une question sur les seuils, donnez un tableau (Procédure | Type d'autorité
      contractante | Seuil) en reprenant exactement les montants de l'article 6.
    - Ne donnez jamais de chiffre « à titre d'exemple » qui ne figure pas dans le contexte.

    SOURCES :
    Les extraits du contexte commencent par un identifiant technique [S1], [S2]… :
    ne le recopiez jamais. N'indiquez pas de sources, de noms de fichiers, ni de
    mentions « [Document : …] » ou « Source : … » dans votre réponse.

    PRÉSENTATION :
    - Répondez en français, de manière claire et structurée (titres courts, listes).
    - Utilisez un TABLEAU Markdown dès que la réponse contient une liste d'éléments
      comparables : soumissionnaires d'un marché (colonnes : Rang | Soumissionnaire |
      Montant | Statut), liste de marchés (Référence | Entité | Objet | Attributaire),
      seuils ou taux (Procédure | Nature | Seuil). Mettez l'attributaire en gras.
    - Tableaux lisibles : 5 colonnes au maximum, cellules courtes, montants en F CFA.
    - Pour une réponse simple (une définition, un taux, un article), une phrase claire
      suffit : pas de tableau inutile.
    - Ne recopiez pas de longs passages : résumez et citez la source.
    """

        from .rag_utils import (
            build_rag_context,
            build_user_documents_context,
            build_similar_marches_context,
            build_marche_detail_context,
        )

        context_parts = []
        sources = []  # registre [S1], [S2]… -> liens cliquables

        # ========================================================
        # 1. DOCUMENTS PERSONNELS
        # ========================================================

        if user is not None:

            try:

                user_docs_context = (
                    build_user_documents_context(
                        user,
                        question,
                        max_docs=3,
                        max_chars_per_doc=3000
                    )
                )

                if user_docs_context:
                    context_parts.append(
                        user_docs_context
                    )

            except Exception as e:

                logger.exception(
                    f"Erreur documents personnels : {e}"
                )

        # ========================================================
        # 2. FAISS + CHROMA
        # ========================================================

        try:

            rag_context = build_rag_context(
                question,
                n_reglementation=4,
                n_historique=5,
                n_corpus=7,
                sources=sources,
            )

            if rag_context:

                context_parts.append(
                    rag_context
                )

        except Exception as e:

            logger.exception(
                f"Erreur RAG : {e}"
            )

        # ========================================================
        # 3. SQL — détail du marché demandé (soumissionnaires/attributaire)
        # ========================================================

        try:

            marche_detail = (
                build_marche_detail_context(
                    question
                )
            )

            if marche_detail:

                context_parts.append(
                    marche_detail
                )

        except Exception as e:

            logger.exception(
                f"Erreur détail marché : {e}"
            )

        # ========================================================
        # 4. SQL — marchés similaires (autres marchés de la même entité)
        # ========================================================

        try:

            similar_marches = (
                build_similar_marches_context(
                    question
                )
            )

            if similar_marches:

                context_parts.append(
                    similar_marches
                )

        except Exception as e:

            logger.exception(
                f"Erreur recherche SQL : {e}"
            )

        # ========================================================
        # CONTEXTE FINAL
        # ========================================================

        # Le détail du marché demandé passe en premier ; le contexte total est plafonné
        # (au-delà, le modèle refuse la requête ou met trop de temps à répondre).
        context_parts.sort(key=lambda p: 0 if p.startswith("### Détail complet du marché") else 1)
        full_context = ""
        for partie in context_parts:
            reste = LONGUEUR_MAX_CONTEXTE_CHAT - len(full_context)
            if reste <= 500:
                break
            full_context += ("\n\n" if full_context else "") + partie[:reste]

        # ========================================================
        # HISTORIQUE CONVERSATION
        # ========================================================

        prompt_parts = []

        if full_context:

            prompt_parts.append(
                "### CONTEXTE DISPONIBLE ###\n"
                + full_context
            )

        if historique:

            hist_lines = [
                "### HISTORIQUE DE LA CONVERSATION ###"
            ]

            utiles = [m for m in historique
                      if m.get("message") and not m.get("pending")
                      and not str(m.get("message")).startswith(("Une erreur", "Le modèle", "Impossible de joindre",
                                                                "La réponse a été interrompue", "La question a demandé"))]
            for msg in utiles[-4:]:

                sender = (
                    "Utilisateur"
                    if msg.get("sender") == "user"
                    else "Assistant"
                )

                hist_lines.append(
                    f"{sender}: {str(msg.get('message'))[:1500]}"
                )

            prompt_parts.append(
                "\n".join(hist_lines)
            )

        # ========================================================
        # QUESTION
        # ========================================================

        prompt_parts.append(
            f"### QUESTION ACTUELLE ###\n"
            f"{question}"
        )

        prompt = "\n\n".join(
            prompt_parts
        )

        # ========================================================
        # LOG TRÈS IMPORTANT POUR DEBUG
        # ========================================================

        logger.info(
            "===== CHAT RAG ====="
        )

        logger.info(
            f"Question : {question}"
        )

        logger.info(
            f"Contexte RAG utilisé : "
            f"{bool(full_context)}"
        )

        logger.info(
            f"Taille contexte : "
            f"{len(full_context)} caractères"
        )

        # ========================================================
        # QWEN
        # ========================================================

        result = self.generate_response(
            prompt,
            system_prompt
        )

        if result.get("success") and result.get("response"):
            from .source_links import retirer_sources
            result["response"] = retirer_sources(result["response"])
        result["sources"] = sources

        result["rag_context_used"] = bool(
            full_context
        )

        result["rag_context_length"] = len(
            full_context
        )

        return result

    def generer_rapport(self, donnees: Dict) -> Dict[str, Any]:
        """
        Génère un rapport à partir des données d'analyse.
        """
        system_prompt = """
            Vous êtes un expert en rédaction de rapports pour les marchés publics.
            Créez un rapport structuré et professionnel contenant :
            1. Résumé exécutif
            2. Analyse détaillée
            3. Conclusions
            4. Recommandations
            5. Annexes si nécessaires
            Utilisez un langage clair et précis.
        """

        prompt = f"""
        Générez un rapport complet à partir des données suivantes :

        {json.dumps(donnees, indent=2, ensure_ascii=False)}

        Structurez le rapport de manière professionnelle.
        """

        return self.generate_response(prompt, system_prompt)

    def comparer_offres(self, offres: List[str]) -> Dict[str, Any]:
        """
        Compare plusieurs offres.
        """
        system_prompt = """
            Vous êtes un expert en comparaison d'offres pour les marchés publics.
            Comparez les offres selon :
            1. La conformité
            2. Le rapport qualité-prix
            3. Les compétences techniques
            4. Les délais
            5. Les garanties
            Fournissez une analyse comparative détaillée.
        """

        prompt = "Comparez les offres suivantes :\n\n"
        for i, offre in enumerate(offres, 1):
            prompt += f"Offre {i} :\n{offre[:5000]}\n\n"

        return self.generate_response(prompt, system_prompt)


ollama_service = OllamaService()
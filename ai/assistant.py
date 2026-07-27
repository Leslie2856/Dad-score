# ai/assistant.py
"""
Assistant intelligent ATHENA - Version hybride (règles + LLM)
"""

import pandas as pd
import re
from typing import Dict, Any, Optional, List, Tuple
import json
import hashlib

# Essayer d'importer les dépendances LLM
try:
    from sentence_transformers import SentenceTransformer
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("⚠️ sentence-transformers non installé. Utilisation du mode règles uniquement.")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False


class AthenaAssistant:
    """
    Assistant intelligent pour l'analyse des marchés publics.
    Utilise un mélange de règles et d'IA pour répondre aux questions.
    """
    
    def __init__(self, use_llm: bool = True, openai_api_key: Optional[str] = None):
        """
        Initialise l'assistant.
        
        Args:
            use_llm: Si True, utilise un modèle de langue pour les questions complexes
            openai_api_key: Clé API OpenAI (optionnelle, utilise un modèle local par défaut)
        """
        self.use_llm = use_llm and LLM_AVAILABLE
        
        # Initialiser le modèle local
        if self.use_llm:
            try:
                self.model = SentenceTransformer(
                    "paraphrase-multilingual-MiniLM-L12-v2"
                )
                # Cache pour les embeddings de questions
                self.question_cache = {}
            except Exception as e:
                print(f"⚠️ Erreur chargement modèle: {e}")
                self.use_llm = False
        
        # OpenAI
        if openai_api_key and OPENAI_AVAILABLE:
            openai.api_key = openai_api_key
            self.use_openai = True
        else:
            self.use_openai = False
        
        # Cache des données pour accélérer les réponses
        self.cache = {}
        
        # Définition des mots-clés pour chaque type de question
        self.intent_keywords = {
            "top_attributaires": ["gagn", "attributaire", "remport", "victoire", "top", "meilleur"],
            "participations": ["particip", "soumission", "candidat", "postul", "concur"],
            "marches_communs": ["marché commun", "co-participation", "ensemble", "même marché"],
            "risque_collusion": ["collusion", "risque", "score", "alerte", "suspect", "anomalie"],
            "similaires": ["similaire", "ressemb", "proche", "compar", "analogue"],
            "entreprise_historique": ["historique", "parcours", "expérience", "antériorité"],
            "stats_globales": ["statistique", "global", "vue d'ensemble", "général", "tous"],
            "budget": ["budget", "montant", "prix", "cout", "financement"],
            "analyse": ["analyse", "étude", "évaluation", "examine", "détail"],
        }
    
    def answer_question(
        self,
        question: str,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame,
        df_winners: pd.DataFrame,
        df_pairs: pd.DataFrame
    ) -> Any:
        """
        Point d'entrée principal pour répondre aux questions.
        
        Returns:
            DataFrame ou str: La réponse formatée
        """
        
        question_lower = question.lower().strip()
        
        # 1. Détection de l'intention
        intent = self._detect_intent(question_lower)
        
        # 2. Si c'est une question simple, utiliser les règles
        if intent in ["top_attributaires", "participations", "marches_communs", 
                      "risque_collusion", "entreprise_historique", "budget"]:
            return self._answer_with_rules(
                question_lower, intent, 
                df_markets, df_submissions, df_winners, df_pairs
            )
        
        # 3. Pour les questions complexes, utiliser le LLM
        if self.use_llm:
            try:
                return self._answer_with_llm(
                    question, intent,
                    df_markets, df_submissions, df_winners, df_pairs
                )
            except Exception as e:
                print(f"Erreur LLM: {e}")
                # Fallback sur les règles
                return self._answer_with_rules(
                    question_lower, intent,
                    df_markets, df_submissions, df_winners, df_pairs
                )
        
        # 4. Mode règles uniquement
        return self._answer_with_rules(
            question_lower, intent,
            df_markets, df_submissions, df_winners, df_pairs
        )
    
    def _detect_intent(self, question: str) -> str:
        """Détecte l'intention de la question."""
        
        # Score pour chaque intention
        scores = {}
        
        for intent, keywords in self.intent_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in question:
                    score += 1
            scores[intent] = score
        
        # Sélectionner l'intention avec le score le plus élevé
        if scores:
            best_intent = max(scores, key=scores.get)
            if scores[best_intent] > 0:
                return best_intent
        
        # Si aucune intention détectée, utiliser le LLM pour classifier
        return "unknown"
    
    def _extract_entity(self, question: str, entities: List[str]) -> Optional[str]:
        """Extrait une entité (entreprise, etc.) de la question."""
        
        for entity in entities:
            if entity.lower() in question:
                return entity
        return None
    
    def _answer_with_rules(
        self,
        question: str,
        intent: str,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame,
        df_winners: pd.DataFrame,
        df_pairs: pd.DataFrame
    ) -> Any:
        """Répond avec des règles prédéfinies."""
        
        # --- Top attributaires ---
        if intent == "top_attributaires":
            result = (
                df_winners
                .groupby("entreprise_normalisee")
                .size()
                .reset_index(name="nombre_attributions")
                .sort_values("nombre_attributions", ascending=False)
            )
            
            # Extraire le nombre de résultats demandé
            n = self._extract_number(question, default=20)
            return result.head(n)
        
        # --- Participations ---
        if intent == "participations":
            result = (
                df_submissions
                .groupby("entreprise_normalisee")
                ["reference"]
                .nunique()
                .reset_index(name="nombre_participations")
                .sort_values("nombre_participations", ascending=False)
            )
            n = self._extract_number(question, default=20)
            return result.head(n)
        
        # --- Marchés communs ---
        if intent == "marches_communs":
            if df_pairs.empty:
                return "Aucune paire d'entreprises en co-participation détectée."
            
            result = df_pairs.sort_values(
                "nombre_marches_communs", 
                ascending=False
            )
            n = self._extract_number(question, default=20)
            return result[["entreprise_1", "entreprise_2", "nombre_marches_communs"]].head(n)
        
        # --- Risque / Collusion ---
        if intent == "risque_collusion":
            if df_pairs.empty:
                return "Aucune donnée de risque disponible."
            
            if "score" not in df_pairs.columns:
                return "La table de risque n'est pas disponible."
            
            result = df_pairs.sort_values("score", ascending=False)
            
            # Filtrer par niveau si spécifié
            if "élevé" in question:
                result = result[result["niveau"] == "Élevé"]
            elif "moyen" in question:
                result = result[result["niveau"] == "Moyen"]
            
            n = self._extract_number(question, default=20)
            return result.head(n)
        
        # --- Historique entreprise ---
        if intent == "entreprise_historique":
            entreprises = df_submissions["entreprise_normalisee"].dropna().unique()
            
            # Chercher l'entreprise dans la question
            entreprise = self._extract_entity(question, list(entreprises))
            
            if entreprise:
                historique = df_submissions[
                    df_submissions["entreprise_normalisee"] == entreprise
                ][["reference", "objet", "statut", "observation"]]
                
                if not historique.empty:
                    return historique
                else:
                    return f"Aucune donnée trouvée pour {entreprise}"
            
            # Si plusieurs entreprises mentionnées
            entreprises_trouvees = [e for e in entreprises if e.lower() in question]
            if len(entreprises_trouvees) > 1:
                result = df_submissions[
                    df_submissions["entreprise_normalisee"].isin(entreprises_trouvees)
                ].groupby("entreprise_normalisee").size().reset_index(name="nombre_participations")
                return result
            
            return "Veuillez spécifier le nom d'une entreprise."
        
        # --- Budget ---
        if intent == "budget":
            return self._answer_budget_question(question, df_markets, df_submissions)
        
        # --- Stats globales ---
        if intent == "stats_globales":
            return self._get_global_stats(df_markets, df_submissions, df_winners)
        
        # --- Fallback ---
        return self._get_fallback_response(intent)
    
    def _answer_with_llm(
        self,
        question: str,
        intent: str,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame,
        df_winners: pd.DataFrame,
        df_pairs: pd.DataFrame
    ) -> Any:
        """Répond avec un LLM local."""
        
        # 1. Récupérer les données pertinentes
        context = self._build_context(
            question, intent,
            df_markets, df_submissions, df_winners, df_pairs
        )
        
        # 2. Générer une réponse avec le modèle local
        if self.use_openai and OPENAI_AVAILABLE:
            return self._generate_with_openai(question, context)
        else:
            return self._generate_with_local_model(question, context)
    
    def _build_context(
        self,
        question: str,
        intent: str,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame,
        df_winners: pd.DataFrame,
        df_pairs: pd.DataFrame
    ) -> str:
        """Construit un contexte à partir des données."""
        
        context_parts = []
        
        # Informations générales
        context_parts.append(f"Nombre total de marchés: {len(df_markets)}")
        context_parts.append(f"Nombre total de soumissions: {len(df_submissions)}")
        context_parts.append(f"Nombre total d'entreprises: {df_submissions['entreprise_normalisee'].nunique()}")
        
        # Données spécifiques selon l'intention
        if intent in ["top_attributaires", "participations"]:
            top_companies = (
                df_winners
                .groupby("entreprise_normalisee")
                .size()
                .sort_values(ascending=False)
                .head(10)
            )
            context_parts.append(f"Top entreprises: {dict(top_companies)}")
        
        if intent == "marches_communs" and not df_pairs.empty:
            top_pairs = df_pairs.head(10)
            context_parts.append(f"Principales paires en co-participation: {top_pairs[['entreprise_1', 'entreprise_2', 'nombre_marches_communs']].to_dict('records')}")
        
        if intent == "risque_collusion" and "score" in df_pairs.columns:
            high_risk = df_pairs[df_pairs["niveau"] == "Élevé"].head(10)
            context_parts.append(f"Paires à risque élevé: {high_risk[['entreprise_1', 'entreprise_2', 'score']].to_dict('records')}")
        
        return "\n".join(context_parts)
    
    def _generate_with_local_model(self, question: str, context: str) -> str:
        """Génère une réponse avec le modèle local."""
        
        # Créer un embedding de la question
        question_hash = hashlib.md5(question.encode()).hexdigest()
        
        if question_hash in self.question_cache:
            question_embedding = self.question_cache[question_hash]
        else:
            question_embedding = self.model.encode([question])[0]
            self.question_cache[question_hash] = question_embedding
        
        # Trouver des réponses similaires dans le cache
        # (implantation simplifiée)
        
        # Générer une réponse structurée
        response = f"""
        📊 **Analyse ATHENA**
        
        **Question:** {question}
        
        **Contexte:** {context}
        
        **Réponse:**
        D'après l'analyse des données, voici ce que je peux vous dire.
        
        Pour une réponse plus précise, je vous recommande de consulter les onglets spécifiques dans le tableau de bord.
        """
        
        return response
    
    def _generate_with_openai(self, question: str, context: str) -> str:
        """Génère une réponse avec OpenAI."""
        
        try:
            prompt = f"""
            Tu es ATHENA, un assistant expert en analyse des marchés publics du Burkina Faso.
            
            Voici le contexte disponible:
            {context}
            
            Question: {question}
            
            Réponds de manière claire, structurée et professionnelle.
            Si tu ne peux pas répondre précisément, indique-le et propose des pistes.
            """
            
            response = openai.ChatCompletion.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": "Tu es un expert en marchés publics."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=500,
                temperature=0.7
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Erreur avec OpenAI: {str(e)}"
    
    def _extract_number(self, question: str, default: int = 20) -> int:
        """Extrait un nombre de la question."""
        
        numbers = re.findall(r'\d+', question)
        if numbers:
            try:
                return int(numbers[0])
            except ValueError:
                pass
        return default
    
    def _answer_budget_question(
        self,
        question: str,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame
    ) -> str:
        """Répond aux questions sur les budgets."""
        
        # Extraire une référence de marché si présente
        ref_pattern = r'([A-Z0-9\-]+)'
        refs = re.findall(ref_pattern, question.upper())
        
        if refs:
            ref = refs[0]
            marche = df_markets[df_markets["reference"] == ref]
            if not marche.empty:
                budget = marche.iloc[0].get("budget_previsionnel")
                if budget:
                    return f"Le budget prévisionnel du marché {ref} est de {self._format_currency(budget)}."
                else:
                    return f"Aucun budget renseigné pour le marché {ref}."
        
        # Extraire une entreprise
        entreprises = df_submissions["entreprise_normalisee"].dropna().unique()
        entreprise = self._extract_entity(question, list(entreprises))
        
        if entreprise:
            # Calculer les montants moyens
            soumissions = df_submissions[df_submissions["entreprise_normalisee"] == entreprise]
            
            if "montants" in soumissions.columns:
                montants = []
                for _, row in soumissions.iterrows():
                    montants_dict = row.get("montants", {})
                    if montants_dict:
                        ht_lu_min = montants_dict.get("ht_lu_min")
                        ht_lu_max = montants_dict.get("ht_lu_max")
                        if ht_lu_min and ht_lu_max:
                            montants.append((ht_lu_min + ht_lu_max) / 2)
                
                if montants:
                    moy = sum(montants) / len(montants)
                    return f"Montant moyen des soumissions de {entreprise} : {self._format_currency(moy)}"
        
        return "Pour comparer des montants, précisez une référence de marché ou une entreprise."
    
    def _format_currency(self, amount) -> str:
        """Formate un montant en FCFA."""
        
        try:
            amount = float(amount)
            return f"{int(amount):,} FCFA".replace(",", " ")
        except:
            return str(amount)
    
    def _get_global_stats(
        self,
        df_markets: pd.DataFrame,
        df_submissions: pd.DataFrame,
        df_winners: pd.DataFrame
    ) -> pd.DataFrame:
        """Retourne les statistiques globales."""
        
        stats = {
            "Indicateur": [
                "Nombre total de marchés",
                "Nombre total de soumissions",
                "Nombre total d'attributions",
                "Nombre d'entreprises uniques",
                "Taux moyen de participation par marché",
                "Taux moyen de réussite des entreprises"
            ],
            "Valeur": [
                len(df_markets),
                len(df_submissions),
                len(df_winners),
                df_submissions["entreprise_normalisee"].nunique(),
                f"{len(df_submissions) / len(df_markets):.2f}" if len(df_markets) > 0 else "N/A",
                f"{len(df_winners) / len(df_submissions) * 100:.1f}%" if len(df_submissions) > 0 else "N/A"
            ]
        }
        
        return pd.DataFrame(stats)
    
    def _get_fallback_response(self, intent: str) -> str:
        """Retourne une réponse par défaut."""
        
        if intent == "unknown":
            return """
            🤔 **Je n'ai pas bien compris votre question.**

            Voici ce que je peux faire :
            - 📊 Afficher les top attributaires
            - 📝 Compter les participations par entreprise
            - 🔗 Identifier les marchés communs
            - 🚨 Analyser les risques de collusion
            - 📈 Fournir des statistiques globales
            - 🏢 Rechercher l'historique d'une entreprise

            **Exemples de questions :**
            - "Quelles entreprises ont le plus d'attributions ?"
            - "Quelles entreprises participent au même marché ?"
            - "Y a-t-il des risques de collusion ?"
            - "Historique de l'entreprise AFRIMALIA TRAVEL"
            """
        
        return """
        ℹ️ **Je peux vous aider avec :**
        - Les top attributaires
        - Les participations par entreprise
        - Les marchés communs
        - Les risques de collusion
        - Les statistiques globales
        - L'historique d'une entreprise

        Posez votre question en langage naturel !
        """


# =====================================================
# FONCTION DE COMPATIBILITÉ (interface existante)
# =====================================================

def answer_question(
    question: str,
    df_markets: pd.DataFrame,
    df_submissions: pd.DataFrame,
    df_winners: pd.DataFrame,
    df_pairs: pd.DataFrame,
    use_llm: bool = True,
    openai_api_key: Optional[str] = None
) -> Any:
    """
    Interface de compatibilité avec l'ancienne fonction.
    
    Args:
        question: La question posée
        use_llm: Utiliser ou non le LLM
        openai_api_key: Clé API OpenAI (optionnelle)
    
    Returns:
        DataFrame ou str: La réponse
    """
    
    assistant = AthenaAssistant(
        use_llm=use_llm,
        openai_api_key=openai_api_key
    )
    
    return assistant.answer_question(
        question,
        df_markets,
        df_submissions,
        df_winners,
        df_pairs
    )
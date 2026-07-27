# ui/pages/assistant.py
"""Page Assistant IA - Version corrigée"""

import streamlit as st
import pandas as pd

from ui.components import download_button, render_info_box
from ai.assistant import AthenaAssistant


def render_assistant(session_state):
    """Affiche la page de l'assistant IA."""
    
    st.markdown("## 🤖 Assistant d'analyse ATHENA")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour interroger l'assistant.", "warning")
        return
    
    # Initialiser l'assistant (une seule fois)
    if 'assistant' not in st.session_state:
        try:
            st.session_state.assistant = AthenaAssistant(use_llm=False)  # Désactiver LLM par défaut
        except Exception as e:
            st.error(f"Erreur d'initialisation de l'assistant : {str(e)}")
            st.session_state.assistant = None
    
    # Questions suggérées
    st.markdown("### 💬 Questions suggérées")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        if st.button("🏆 Top attributaires", use_container_width=True):
            st.session_state.assistant_question = "Quelles entreprises ont le plus d'attributions ?"
    
    with col2:
        if st.button("📊 Marchés communs", use_container_width=True):
            st.session_state.assistant_question = "Quelles entreprises partagent le plus de marchés ?"
    
    with col3:
        if st.button("🔍 Rechercher", use_container_width=True):
            st.session_state.assistant_question = "Historique de l'entreprise AFRIMALIA TRAVEL"
    
    with col4:
        if st.button("📈 Statistiques", use_container_width=True):
            st.session_state.assistant_question = "Quelles sont les statistiques globales ?"
    
    st.markdown("---")
    
    # Input utilisateur
    default_question = st.session_state.get("assistant_question", "")
    question = st.text_area(
        "Votre question",
        value=default_question,
        placeholder="Exemple: Quelles sont les entreprises avec le plus de participations ?",
        height=80
    )
    
    # Bouton d'analyse
    if st.button("🔍 Analyser", type="primary", use_container_width=True):
        if question:
            if st.session_state.assistant is None:
                st.error("L'assistant n'est pas disponible.")
            else:
                with st.spinner("Analyse en cours..."):
                    try:
                        result = st.session_state.assistant.answer_question(
                            question,
                            session_state.df_markets,
                            session_state.df_submissions,
                            session_state.df_winners,
                            session_state.risk_table
                        )
                        
                        st.markdown("### 📊 Résultat")
                        
                        if isinstance(result, pd.DataFrame):
                            if not result.empty:
                                st.dataframe(result, use_container_width=True, hide_index=True)
                                download_button(result, "📥 Exporter le résultat", "resultat_assistant.csv")
                            else:
                                st.info("Aucun résultat trouvé.")
                        else:
                            # Utiliser markdown pour afficher le texte
                            st.markdown(result)
                            
                    except Exception as e:
                        st.error(f"Erreur lors de l'analyse : {str(e)}")
        else:
            st.warning("Veuillez poser une question.")

    # Pied de page
    st.markdown("---")
    st.caption("💡 L'assistant analyse les données en temps réel. Posez n'importe quelle question sur les marchés publics.")
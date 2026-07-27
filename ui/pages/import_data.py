# ui/pages/import_data.py
"""Page Importation de données"""

import json
import streamlit as st
from analysis.normalization import (
    flatten_markets,
    extract_submissions,
    extract_winners,
    harmonize_categorical_fields,
    add_parsed_dates
)
from analysis.risk import build_risk_table
from ui.components import download_button, render_info_box

def render_import_data(session_state):
    """Affiche la page d'importation"""
    
    st.markdown("## 📤 Importer des données")
    
    render_info_box("""
    📁 Importez un fichier JSON de marchés publics au format ATHENA.
    Le système analysera automatiquement le contenu et mettra à jour la base.
    """)
    
    uploaded_file = st.file_uploader(
        "Choisir un fichier JSON",
        type=["json"],
        help="Format attendu : structure ATHENA avec 'marches' contenant les données"
    )
    
    if uploaded_file:
        try:
            with st.spinner("Analyse du fichier en cours..."):
                new_data = json.load(uploaded_file)
                
                new_markets = flatten_markets(new_data)
                new_submissions = extract_submissions(new_data)
                new_winners = extract_winners(new_data)

                # Harmonisation des champs catégoriels (entite,
                # type_procedure...) : sans cette étape, un même champ
                # écrit avec une casse différente d'un marché à l'autre
                # se retrouverait compté comme deux valeurs distinctes
                # dans les filtres et les statistiques.
                new_markets, new_submissions, new_winners = harmonize_categorical_fields(
                    new_markets, new_submissions, new_winners
                )

                new_markets = add_parsed_dates(new_markets)
                
                st.success("✅ Fichier chargé avec succès !")
                
                # Métriques
                col_i1, col_i2, col_i3 = st.columns(3)
                with col_i1:
                    st.metric("📄 Marchés", len(new_markets))
                with col_i2:
                    st.metric("📝 Soumissions", len(new_submissions))
                with col_i3:
                    st.metric("🏆 Attributions", len(new_winners))
                
                st.markdown("---")
                
                # Aperçu
                tab_i1, tab_i2, tab_i3 = st.tabs(["📄 Marchés", "📝 Soumissions", "🏆 Attributions"])
                
                with tab_i1:
                    st.dataframe(new_markets.head(20), use_container_width=True, hide_index=True)
                    download_button(new_markets, "📥 Exporter les marchés", "marches_importes.csv")
                
                with tab_i2:
                    st.dataframe(new_submissions.head(20), use_container_width=True, hide_index=True)
                    download_button(new_submissions, "📥 Exporter les soumissions", "soumissions_importees.csv")
                
                with tab_i3:
                    st.dataframe(new_winners.head(20), use_container_width=True, hide_index=True)
                    download_button(new_winners, "📥 Exporter les attributions", "attributions_importees.csv")
                
                st.markdown("---")
                
                if st.button("🔍 Analyser la collusion", use_container_width=True, type="primary"):
                    with st.spinner("Calcul des indicateurs..."):
                        result = build_risk_table(new_submissions, new_winners)
                        
                        if not result.empty:
                            st.markdown("### 🚨 Résultats de l'analyse")
                            st.dataframe(result.head(50), use_container_width=True, hide_index=True)
                            download_button(result, "📥 Exporter l'analyse", "analyse_collusion_importee.csv")
                        else:
                            st.info("Aucune paire d'entreprises détectée.")
                
        except json.JSONDecodeError:
            st.error("❌ Erreur : Le fichier n'est pas un JSON valide.")
        except Exception as e:
            st.error(f"❌ Erreur lors du traitement : {str(e)}")
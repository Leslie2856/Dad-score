# ui/pages/companies.py
"""Page Entreprises"""

import streamlit as st
from analysis.risk import compute_company_stats
from ui.components import download_button, render_info_box

def render_companies(session_state):
    """Affiche la page des entreprises"""
    
    st.markdown("## 🏢 Analyse des entreprises")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour analyser les entreprises.", "warning")
        return
    
    with st.spinner("Calcul des statistiques..."):
        stats = compute_company_stats(
            session_state.df_submissions,
            session_state.df_winners
        )
    
    if stats.empty:
        st.info("Aucune donnée d'entreprise disponible.")
        return
    
    # Métriques
    col_s1, col_s2, col_s3 = st.columns(3)
    with col_s1:
        st.metric("Total entreprises", len(stats))
    with col_s2:
        st.metric("Moyenne attributions", f"{stats['nombre_attributions'].mean():.1f}")
    with col_s3:
        st.metric("Taux de succès moyen", f"{stats['taux_succes'].mean():.1f}%")
    
    st.markdown("---")
    
    # Recherche
    recherche = st.text_input("🔍 Rechercher une entreprise", placeholder="Nom de l'entreprise...")
    
    if recherche:
        filtered = stats[stats["entreprise_normalisee"].str.contains(recherche, case=False, na=False)]
    else:
        filtered = stats
    
    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
        column_config={
            "entreprise_normalisee": "Entreprise",
            "nombre_participations": "Participations",
            "nombre_attributions": "Attributions",
            "taux_succes": st.column_config.NumberColumn(
                "Taux de succès",
                format="%.1f%%"
            )
        }
    )
    
    download_button(filtered, "📥 Exporter en CSV", "entreprises.csv")
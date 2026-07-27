# ui/pages/dashboard.py
"""Page Tableau de bord"""

import streamlit as st
import pandas as pd
import plotly.express as px

from ui.components import download_button, render_footer, render_info_box

def render_dashboard(session_state):
    """Affiche le tableau de bord"""
    
    st.markdown("## 📊 Tableau de bord")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour visualiser le tableau de bord.", "warning")
        return
    
    df_markets = session_state.df_markets
    df_submissions = session_state.df_submissions
    df_winners = session_state.df_winners
    risk_table = session_state.risk_table
    
    # Métriques principales
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("📄 Marchés", len(df_markets), help="Nombre total de marchés dans la base")
    with col2:
        st.metric("📝 Soumissions", len(df_submissions), help="Nombre total de soumissions enregistrées")
    with col3:
        st.metric("🏆 Attributions", len(df_winners), help="Nombre total d'attributions")
    with col4:
        n_entreprises = df_submissions["entreprise_normalisee"].nunique()
        st.metric("🏢 Entreprises", n_entreprises, help="Nombre d'entreprises distinctes")
    
    st.markdown("---")
    
    # Graphiques en deux colonnes
    col_left, col_right = st.columns(2, gap="large")
    
    with col_left:
        st.markdown("### 🏆 Top 10 des attributaires")
        
        top_winners = (
            df_winners
            .groupby("entreprise_normalisee")
            .size()
            .reset_index(name="nombre_attributions")
            .sort_values("nombre_attributions", ascending=False)
            .head(10)
        )
        
        if not top_winners.empty:
            fig = px.bar(
                top_winners,
                x="nombre_attributions",
                y="entreprise_normalisee",
                orientation="h",
                color="nombre_attributions",
                color_continuous_scale="Blues",
                text_auto=True
            )
            fig.update_layout(
                yaxis={"categoryorder": "total ascending"},
                height=400,
                margin=dict(l=0, r=0, t=20, b=0),
                xaxis_title="Nombre d'attributions",
                yaxis_title=""
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Aucune attribution enregistrée")
    
    with col_right:
        st.markdown("### 📈 Répartition par procédure")
        
        if "type_procedure_normalise" in df_markets.columns:
            repartition = (
                df_markets["type_procedure_normalise"]
                .fillna("Non renseigné")
                .value_counts()
                .reset_index()
            )
            repartition.columns = ["type_procedure", "nombre"]
            
            fig2 = px.pie(
                repartition,
                names="type_procedure",
                values="nombre",
                hole=0.4,
                color_discrete_sequence=px.colors.qualitative.Set2
            )
            fig2.update_layout(height=400, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.info("Données de procédure non disponibles")
    
    st.markdown("---")
    
    # Section des risques
    render_risk_overview(risk_table)
    
    # Aperçu des marchés récents
    st.markdown("---")
    st.markdown("### 📋 Derniers marchés importés")
    
    if "reference" in df_markets.columns:
        recent_markets = df_markets.head(10)[["reference", "objet", "entite", "type_procedure"]]
        st.dataframe(recent_markets, use_container_width=True, hide_index=True)
    
    render_footer()

def render_risk_overview(risk_table):
    """Affiche l'aperçu des risques de collusion"""
    
    st.markdown("### 🚨 Aperçu des risques de collusion")
    
    if risk_table.empty:
        st.info("Aucune paire d'entreprises détectée en co-participation.")
        return
    
    col_risk1, col_risk2, col_risk3, col_risk4 = st.columns(4)
    
    with col_risk1:
        n_high = len(risk_table[risk_table["niveau"] == "Élevé"])
        st.metric("🔴 Risque Élevé", n_high, delta=None, help="Paires avec score ≥ 70")
    with col_risk2:
        n_medium = len(risk_table[risk_table["niveau"] == "Moyen"])
        st.metric("🟠 Risque Moyen", n_medium)
    with col_risk3:
        n_low = len(risk_table[risk_table["niveau"] == "Faible"])
        st.metric("🟢 Risque Faible", n_low)
    with col_risk4:
        total_pairs = len(risk_table)
        st.metric("👥 Total paires", total_pairs)
    
    # Mini tableau des paires à risque
    st.markdown("#### Principales paires à risque")
    st.dataframe(
        risk_table[["entreprise_1", "entreprise_2", "nombre_marches_communs", "score", "niveau"]]
        .head(20),
        use_container_width=True,
        hide_index=True
    )
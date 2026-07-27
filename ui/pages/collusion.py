# ui/pages/collusion.py
"""Page Détection de collusion"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import networkx as nx

from ui.components import download_button, render_info_box, display_risk_badge

def render_collusion(session_state):
    """Affiche la page de détection de collusion"""
    
    st.markdown("## 🔍 Détection de collusion potentielle")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour analyser la collusion.", "warning")
        return
    
    # Avertissement
    st.warning("""
    ⚠️ **Ces résultats sont des indicateurs statistiques et ne constituent pas une preuve de collusion.** 
    Toute conclusion doit être confirmée par une analyse humaine complémentaire.
    """)
    
    # Guide d'interprétation
    with st.expander("📖 Comment lire ces indicateurs ?"):
        render_interpretation_guide()
    
    risk_table = session_state.risk_table
    
    if risk_table.empty:
        st.info("Aucune paire d'entreprises en co-participation détectée.")
        return
    
    # Filtres
    col_f1, col_f2 = st.columns([1, 2])
    
    with col_f1:
        niveau_filtre = st.multiselect(
            "🎯 Niveau de risque",
            ["Faible", "Moyen", "Élevé"],
            default=["Moyen", "Élevé"]
        )
    
    with col_f2:
        recherche_collusion = st.text_input(
            "🔍 Rechercher une entreprise",
            placeholder="Nom de l'entreprise..."
        )
    
    # Application des filtres
    filtered_table = filter_risk_table(risk_table, niveau_filtre, recherche_collusion)
    
    # Métriques
    render_risk_metrics(filtered_table)
    
    st.markdown("---")
    
    # Tableau des résultats
    render_risk_table_display(filtered_table)
    
    # Visualisations
    st.markdown("---")
    render_visualizations(filtered_table)

def render_interpretation_guide():
    """Affiche le guide d'interprétation"""
    st.markdown("""
    ### 📊 Score de risque (0-100)
    
    Le score combine plusieurs signaux pour évaluer le risque de collusion :
    
    | Signal | Poids | Description |
    |--------|-------|-------------|
    | **Co-participation** | Jusqu'à 30 pts | Nombre de marchés où les deux entreprises sont présentes |
    | **Similarité des prix** | Jusqu'à 25 pts | Écart moyen des offres sur les marchés communs |
    | **Anomalies documentaires** | Jusqu'à 20 pts | Mentions d'offres anormales ou non-conformes |
    | **Taux d'attribution** | Jusqu'à 10 pts | Fréquence de victoire de l'une des deux entreprises |
    
    ### 🎯 Niveaux de risque
    
    - 🟢 **Faible** (0-39) : Signal faible, poursuivre la surveillance
    - 🟠 **Moyen** (40-69) : Signal modéré, investigation recommandée
    - 🔴 **Élevé** (70-100) : Signal fort, investigation prioritaire
    """)

def filter_risk_table(table, niveau_filtre, recherche):
    """Filtre la table de risque"""
    filtered = table.copy()
    
    if niveau_filtre:
        filtered = filtered[filtered["niveau"].isin(niveau_filtre)]
    
    if recherche:
        mask = (
            filtered["entreprise_1"].str.contains(recherche, case=False, na=False) |
            filtered["entreprise_2"].str.contains(recherche, case=False, na=False)
        )
        filtered = filtered[mask]
    
    return filtered

def render_risk_metrics(table):
    """Affiche les métriques de risque"""
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    
    with col_m1:
        st.metric("Total paires", len(table))
    with col_m2:
        n_high = len(table[table["niveau"] == "Élevé"])
        st.metric("🔴 Élevé", n_high)
    with col_m3:
        n_medium = len(table[table["niveau"] == "Moyen"])
        st.metric("🟠 Moyen", n_medium)
    with col_m4:
        n_low = len(table[table["niveau"] == "Faible"])
        st.metric("🟢 Faible", n_low)

def render_risk_table_display(table):
    """Affiche la table de risque formatée"""
    
    display_cols = ["entreprise_1", "entreprise_2", "nombre_marches_communs", 
                   "similarite_prix_moyenne", "anomalies_documentaires", 
                   "taux_alternance", "score", "niveau"]
    
    st.dataframe(
        table[display_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "entreprise_1": "Entreprise 1",
            "entreprise_2": "Entreprise 2",
            "nombre_marches_communs": st.column_config.NumberColumn("Marchés communs"),
            "similarite_prix_moyenne": st.column_config.NumberColumn(
                "Similarité prix",
                format="%.1f%%"
            ),
            "anomalies_documentaires": "Anomalies",
            "taux_alternance": st.column_config.NumberColumn(
                "Alternance",
                format="%.1f%%"
            ),
            "score": st.column_config.NumberColumn(
                "Score",
                format="%.0f/100"
            ),
            "niveau": "Niveau"
        }
    )
    
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        download_button(table, "📥 Exporter les résultats", "analyse_collusion.csv")

def render_visualizations(table):
    """Affiche les visualisations"""
    
    st.markdown("### 📊 Visualisations")
    
    tab1, tab2 = st.tabs(["📈 Distribution des scores", "🔗 Graphe des connexions"])
    
    with tab1:
        render_score_distribution(table)
    
    with tab2:
        render_network_graph(table)

def render_score_distribution(table):
    """Affiche la distribution des scores"""
    
    fig = px.histogram(
        table,
        x="score",
        nbins=20,
        color_discrete_sequence=["#2a5f8f"],
        title="Distribution des scores de risque"
    )
    fig.add_vline(x=40, line_dash="dash", line_color="orange", annotation_text="Seuil Moyen")
    fig.add_vline(x=70, line_dash="dash", line_color="red", annotation_text="Seuil Élevé")
    fig.update_layout(
        xaxis_title="Score de risque",
        yaxis_title="Nombre de paires",
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

def render_network_graph(table):
    """Affiche le graphe des connexions"""
    
    top_pairs = table.head(30)
    
    if len(top_pairs) < 2:
        st.info("Pas assez de connexions pour afficher un graphe.")
        return
    
    G = nx.Graph()
    
    for _, row in top_pairs.iterrows():
        G.add_edge(
            row["entreprise_1"],
            row["entreprise_2"],
            weight=row["score"]
        )
    
    pos = nx.spring_layout(G, seed=42, k=1.5)
    
    # Création du graphe interactif
    edge_traces = []
    
    for edge in G.edges(data=True):
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        
        weight = edge[2]['weight'] / 100
        
        edge_trace = go.Scatter(
            x=[x0, x1, None],
            y=[y0, y1, None],
            mode="lines",
            line=dict(
                width=max(1, min(5, weight * 5)),
                color="rgba(100,100,100,0.5)"
            ),
            hoverinfo="none"
        )
        edge_traces.append(edge_trace)
    
    node_x = [pos[n][0] for n in G.nodes()]
    node_y = [pos[n][1] for n in G.nodes()]
    
    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=list(G.nodes()),
        textposition="top center",
        hoverinfo="text",
        marker=dict(
            size=15,
            color="#2a5f8f",
            line=dict(width=2, color="white")
        ),
        textfont=dict(size=10)
    )
    
    fig_graph = go.Figure(
        data=edge_traces + [node_trace],
        layout=go.Layout(
            showlegend=False,
            height=500,
            margin=dict(l=0, r=0, t=0, b=0),
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(showgrid=False, zeroline=False, visible=False),
            hovermode="closest"
        )
    )
    
    st.plotly_chart(fig_graph, use_container_width=True)
    st.caption("Les 30 paires les plus à risque - La largeur des liens est proportionnelle au score.")
# ui/pages/markets.py
"""Page Marchés"""

import streamlit as st
from ui.components import download_button, render_info_box

def render_markets(session_state):
    """Affiche la page des marchés"""
    
    st.markdown("## 📄 Base des marchés publics")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour consulter les marchés.", "warning")
        return
    
    df = session_state.df_markets
    
    # Filtres
    with st.expander("🔍 Filtres avancés", expanded=True):
        col_f1, col_f2, col_f3 = st.columns(3)
        
        with col_f1:
            entites = sorted(df["entite"].dropna().unique())
            filtre_entite = st.multiselect("Entité", entites, placeholder="Toutes")
        
        with col_f2:
            col_proc = "type_procedure_normalise" if "type_procedure_normalise" in df.columns else "type_procedure"
            procedures = sorted(df[col_proc].dropna().unique())
            filtre_procedure = st.multiselect("Type de procédure", procedures, placeholder="Tous")
        
        with col_f3:
            recherche = st.text_input("Recherche texte libre", placeholder="Référence, objet...")
    
    # Application des filtres
    filtered = df.copy()
    
    if filtre_entite:
        filtered = filtered[filtered["entite"].isin(filtre_entite)]
    if filtre_procedure:
        filtered = filtered[filtered[col_proc].isin(filtre_procedure)]
    if recherche:
        mask = filtered.astype(str).apply(
            lambda row: row.str.contains(recherche, case=False, na=False).any(), 
            axis=1
        )
        filtered = filtered[mask]
    
    st.markdown(f"**{len(filtered)} marché(s) trouvé(s)**")
    
    display_cols = ["reference", "objet", "entite", "type_procedure_normalise", "type_procedure", "nombre_plis"]
    available_cols = [c for c in display_cols if c in filtered.columns]
    
    st.dataframe(
        filtered[available_cols],
        use_container_width=True,
        hide_index=True,
        column_config={
            "reference": "Référence",
            "objet": "Objet",
            "entite": "Entité",
            "type_procedure_normalise": "Procédure (catégorie)",
            "type_procedure": "Procédure (texte source)",
            "nombre_plis": "Nombre de plis"
        }
    )
    
    download_button(filtered, "📥 Exporter en CSV", "marches.csv")
# ui/pages/similarity.py
"""Page Marchés similaires"""

import streamlit as st
from ui.components import download_button, render_info_box

def render_similarity(session_state):
    """Affiche la page de recherche de marchés similaires"""
    
    st.markdown("## 📎 Recherche de marchés similaires")
    
    if not session_state.data_loaded:
        render_info_box("Veuillez importer des données pour rechercher des marchés similaires.", "warning")
        return
    
    st.info("""
    💡 **Comment ça marche ?** Le système analyse le texte descriptif du marché 
    (objet, entité, procédure) et recherche les marchés les plus similaires dans la base.
    """)
    
    df = session_state.df_markets
    
    # Sélection du marché
    col_idx, col_search = st.columns([1, 2])
    
    with col_idx:
        index = st.number_input(
            "Index du marché",
            min_value=0,
            max_value=len(df) - 1,
            value=0,
            step=1
        )
    
    with col_search:
        recherche = st.text_input("Ou rechercher par référence", placeholder="Référence du marché...")
        if recherche:
            matches = df[df["reference"].str.contains(recherche, case=False, na=False)]
            if not matches.empty:
                index = matches.index[0]
                st.success(f"Marché trouvé : {matches.iloc[0]['reference']}")
    
    # Affichage du marché sélectionné
    selected = df.iloc[index]
    
    st.markdown("---")
    st.markdown("### 📄 Marché sélectionné")
    
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown(f"**Référence :** {selected.get('reference', 'N/A')}")
        st.markdown(f"**Objet :** {selected.get('objet', 'N/A')}")
    with col_d2:
        st.markdown(f"**Entité :** {selected.get('entite', 'N/A')}")
        st.markdown(f"**Procédure :** {selected.get('type_procedure', 'N/A')}")
    
    st.markdown("---")
    
    if st.button("🔍 Rechercher des marchés similaires", use_container_width=True, type="primary"):
        with st.spinner("Calcul de la similarité en cours..."):
            try:
                from analysis.similarity import get_similarity_model, get_market_embeddings
                
                model = get_similarity_model()
                embeddings = get_market_embeddings(df)
                
                result = model.find_similar_markets(df, index, embeddings=embeddings, top_k=10)
                
                if not result.empty:
                    st.markdown("### 🔗 Marchés similaires")
                    
                    for _, row in result.iterrows():
                        col_r1, col_r2 = st.columns([3, 1])
                        
                        with col_r1:
                            st.markdown(f"**{row['reference']}**")
                            st.caption(f"{row['objet'][:100]}...")
                            st.caption(f"🏛️ {row['organisme']}")
                        
                        with col_r2:
                            similarity = row['similarite']
                            color = "🔴" if similarity >= 80 else "🟠" if similarity >= 60 else "🟢"
                            st.markdown(f"**{color} {similarity:.1f}%**")
                            st.progress(similarity / 100)
                        
                        st.divider()
                    
                    download_button(result, "📥 Exporter les résultats", "marches_similaires.csv")
                else:
                    st.info("Aucun marché similaire trouvé.")
                    
            except Exception as e:
                st.error(f"Erreur lors du calcul : {str(e)}")
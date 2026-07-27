# ui/components.py
"""Composants réutilisables de l'interface utilisateur"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

def inject_custom_css():
    """Injecte du CSS personnalisé"""
    st.markdown("""
    <style>
        /* En-tête personnalisé */
        .main-header {
            background: linear-gradient(90deg, #1a3a5c 0%, #2a5f8f 100%);
            padding: 1.5rem 2rem;
            border-radius: 10px;
            color: white;
            margin-bottom: 2rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 2.5rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.5rem 0 0 0;
            opacity: 0.9;
            font-size: 1.1rem;
        }
        
        /* Badges de niveau de risque */
        .risk-low {
            background: #4CAF50;
            color: white;
            padding: 0.2rem 0.8rem;
            border-radius: 20px;
            font-weight: 600;
        }
        .risk-medium {
            background: #FF9800;
            color: white;
            padding: 0.2rem 0.8rem;
            border-radius: 20px;
            font-weight: 600;
        }
        .risk-high {
            background: #f44336;
            color: white;
            padding: 0.2rem 0.8rem;
            border-radius: 20px;
            font-weight: 600;
        }
        
        /* Tooltips d'information */
        .info-box {
            background: #e3f2fd;
            padding: 1rem;
            border-radius: 8px;
            border-left: 4px solid #1976d2;
            margin: 1rem 0;
        }
        
        /* Pied de page */
        .footer {
            text-align: center;
            padding: 2rem;
            color: #666;
            border-top: 1px solid #eee;
            margin-top: 3rem;
        }
        
        /* Sidebar */
        .sidebar-section {
            background: #f8f9fa;
            padding: 1rem;
            border-radius: 8px;
            margin-bottom: 1rem;
        }
        .sidebar-section h4 {
            color: #1a3a5c;
            margin-top: 0;
            border-bottom: 2px solid #e0e0e0;
            padding-bottom: 0.5rem;
        }
    </style>
    """, unsafe_allow_html=True)

def render_sidebar(session_state):
    """Affiche la sidebar de navigation"""
    
    with st.sidebar:
        st.image("https://via.placeholder.com/300x80/1a3a5c/ffffff?text=ATHENA", use_container_width=True)
        
        st.markdown("---")
        
        st.markdown("""
        <div class="sidebar-section">
            <h4>📋 Navigation</h4>
        </div>
        """, unsafe_allow_html=True)
        
        menu = st.radio(
            "Choisissez une analyse",
            [
                "📊 Tableau de bord",
                "📄 Marchés",
                "🏢 Entreprises",
                "🔍 Collusion potentielle",
                "📎 Marchés similaires",
                "🤖 Assistant IA",
                "📤 Importer un fichier"
            ],
            index=0,
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        if session_state.data_loaded:
            st.markdown("""
            <div class="sidebar-section">
                <h4>📊 Aperçu</h4>
            </div>
            """, unsafe_allow_html=True)
            
            df_markets = session_state.df_markets
            df_submissions = session_state.df_submissions
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Marchés", len(df_markets), help="Nombre total de marchés")
            with col2:
                n_entreprises = df_submissions["entreprise_normalisee"].nunique() if not df_submissions.empty else 0
                st.metric("Entreprises", n_entreprises)
        
        st.markdown("---")
        st.markdown("""
        <div style="font-size:0.8rem; color:#666; text-align:center;">
            ATHENA v2.0<br>
            DAD - Gouvernance des Marchés Publics<br>
            Burkina Faso 🇧🇫
        </div>
        """, unsafe_allow_html=True)
    
    return menu

def download_button(df, label, filename):
    """Bouton de téléchargement CSV"""
    if df is None or df.empty:
        return st.button(label, disabled=True, use_container_width=True)
    
    csv = df.to_csv(index=False).encode("utf-8-sig")
    return st.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime="text/csv",
        use_container_width=True
    )

def display_risk_badge(level):
    """Affiche un badge de niveau de risque"""
    if level == "Faible":
        return '<span class="risk-low">🟢 Faible</span>'
    elif level == "Moyen":
        return '<span class="risk-medium">🟠 Moyen</span>'
    else:
        return '<span class="risk-high">🔴 Élevé</span>'

def render_footer():
    """Affiche le pied de page"""
    st.markdown("""
    <div class="footer">
        <strong>ATHENA</strong> — Système intelligent d'analyse des marchés publics<br>
        Direction des Archives et de la Documentation (DAD) — Burkina Faso 🇧🇫
    </div>
    """, unsafe_allow_html=True)

def render_info_box(message, type="info"):
    """Affiche une boîte d'information stylisée"""
    colors = {
        "info": ("#e3f2fd", "#1976d2"),
        "warning": ("#fff3e0", "#f57c00"),
        "success": ("#e8f5e9", "#388e3c"),
        "error": ("#ffebee", "#d32f2f")
    }
    bg, border = colors.get(type, colors["info"])
    
    st.markdown(f"""
    <div style="
        background: {bg};
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid {border};
        margin: 1rem 0;
    ">
        {message}
    </div>
    """, unsafe_allow_html=True)
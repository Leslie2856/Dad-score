# app.py
# Point d'entrée principal de l'application ATHENA

import os
import streamlit as st
import pandas as pd

from analysis.normalization import load_and_prepare_data, DonneesInvalidesError
from analysis.risk import build_risk_table, compute_company_stats
from analysis.similarity import get_similarity_model, get_market_embeddings
# app.py - Ajouter en haut
from ai.assistant import AthenaAssistant
# Import des pages UI
from ui.pages.dashboard import render_dashboard
from ui.pages.markets import render_markets
from ui.pages.companies import render_companies
from ui.pages.collusion import render_collusion
from ui.pages.similarity import render_similarity
from ui.pages.assistant import render_assistant
from ui.pages.import_data import render_import_data
from ui.components import inject_custom_css, render_sidebar

# Configuration de la page
st.set_page_config(
    page_title="ATHENA - Marchés Publics Burkina Faso",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =====================================================
# CHARGEMENT DES DONNÉES (CACHÉ)
# =====================================================

DATA_PATH = os.environ.get(
    "ATHENA_DATA_PATH",
    "data/marches_publics_normalise.json"
)

# Fichier optionnel de corrections manuelles pour 'entite' (voir
# analysis.normalization.generate_duplicate_candidates_report pour
# générer la liste de candidats à examiner, puis constituer ce fichier
# {"valeur_source": "valeur_corrigee", ...} à la main). Absent par
# défaut : aucune fusion supplémentaire n'est appliquée tant qu'il
# n'existe pas.
CORRECTIONS_PATH = os.environ.get(
    "ATHENA_CORRECTIONS_PATH",
    "data/corrections_entite.json"
)

@st.cache_data
def load_data(path, corrections_path):
    """
    Charge les données avec mise en cache. load_and_prepare_data()
    fait l'extraction, l'harmonisation des champs catégoriels
    (entite, type_procedure, financement...) et le parsing des dates
    en une seule étape, pour ne jamais l'oublier ailleurs (voir aussi
    ui/pages/import_data.py).
    """
    return load_and_prepare_data(path, corrections_path=corrections_path)

@st.cache_data
def get_risk_table(df_submissions, df_winners):
    """Calcule et met en cache la table de risque"""
    return build_risk_table(df_submissions, df_winners)

# =====================================================
# INITIALISATION DES DONNÉES DANS L'ÉTAT DE SESSION
# =====================================================

def init_session_state():
    """Initialise les variables d'état de session"""
    if 'data_loaded' not in st.session_state:
        st.session_state.data_loaded = False
    if 'df_markets' not in st.session_state:
        st.session_state.df_markets = pd.DataFrame()
    if 'df_submissions' not in st.session_state:
        st.session_state.df_submissions = pd.DataFrame()
    if 'df_winners' not in st.session_state:
        st.session_state.df_winners = pd.DataFrame()
    if 'risk_table' not in st.session_state:
        st.session_state.risk_table = pd.DataFrame()
    if 'load_error' not in st.session_state:
        st.session_state.load_error = None

def load_data_into_session():
    """Charge les données dans l'état de session"""
    try:
        data, df_markets, df_submissions, df_winners = load_data(DATA_PATH, CORRECTIONS_PATH)
        st.session_state.data_loaded = True
        st.session_state.df_markets = df_markets
        st.session_state.df_submissions = df_submissions
        st.session_state.df_winners = df_winners
        st.session_state.risk_table = get_risk_table(df_submissions, df_winners)
        return True
    except FileNotFoundError as e:
        st.session_state.data_loaded = False
        st.session_state.load_error = str(e)
        return False
    except DonneesInvalidesError as e:
        st.session_state.data_loaded = False
        st.session_state.load_error = str(e)
        return False

# =====================================================
# APPLICATION PRINCIPALE
# =====================================================

def main():
    """Fonction principale de l'application"""
    
    # Injecter le CSS personnalisé
    inject_custom_css()
    
    # Initialiser l'état de session
    init_session_state()
    
    # Charger les données si pas déjà fait
    if not st.session_state.data_loaded:
        load_data_into_session()

    if st.session_state.load_error:
        st.error(f"⚠️ Impossible de charger les données : {st.session_state.load_error}")
        st.stop()
    
    # Rendu du header
    render_header()
    
    # Sidebar avec navigation
    menu = render_sidebar(st.session_state)
    
    # Rendu des pages selon la navigation
    render_page(menu)

def render_header():
    """Affiche l'en-tête personnalisé"""
    st.markdown("""
    <div class="main-header">
        <h1>⚖️ ATHENA</h1>
        <p>Système intelligent d'évaluation et de scoring des marchés publics du Burkina Faso</p>
    </div>
    """, unsafe_allow_html=True)

def render_page(menu):
    """Affiche la page correspondante"""
    
    # Mapping des menus vers les fonctions de rendu
    pages = {
        "📊 Tableau de bord": render_dashboard,
        "📄 Marchés": render_markets,
        "🏢 Entreprises": render_companies,
        "🔍 Collusion potentielle": render_collusion,
        "📎 Marchés similaires": render_similarity,
        "🤖 Assistant IA": render_assistant,
        "📤 Importer un fichier": render_import_data
    }
    
    # Appeler la fonction de rendu correspondante
    render_func = pages.get(menu)
    if render_func:
        render_func(st.session_state)
    else:
        st.error(f"Page inconnue : {menu}")

if __name__ == "__main__":
    main()
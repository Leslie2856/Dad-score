# analysis/similarity.py

import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity


class MarketSimilarity:
    """
    Ne pas instancier directement dans les pages : utilisez
    get_similarity_model() ci-dessous, qui met le modèle en cache.
    """

    def __init__(self):

        self.model = SentenceTransformer(
            "paraphrase-multilingual-MiniLM-L12-v2"
        )

    def create_text(self, row):

        return " ".join([
            str(row.get("objet", "")),
            str(row.get("entite", "")),
            str(row.get("type_procedure", ""))
        ])

    def compute_embeddings(self, df):
        """
        Calcule les embeddings pour tout le DataFrame. À appeler une
        seule fois et à mettre en cache (voir get_market_embeddings).
        """

        texts = df.apply(self.create_text, axis=1).tolist()

        return self.model.encode(texts, show_progress_bar=False)

    def find_similar_markets(
        self,
        df,
        market_index,
        embeddings=None,
        top_k=5
    ):
        """
        Si `embeddings` est fourni (recommandé), ils ne sont pas
        recalculés. Sinon, ils sont calculés à la volée (comportement
        historique, déconseillé pour un usage répété).
        """

        if embeddings is None:
            embeddings = self.compute_embeddings(df)

        similarities = cosine_similarity(
            [embeddings[market_index]],
            embeddings
        )[0]

        indices = similarities.argsort()[::-1]

        results = []

        for idx in indices:

            if idx == market_index:
                continue

            results.append({

                "reference":
                    df.iloc[idx]["reference"],

                "objet":
                    df.iloc[idx]["objet"],

                "organisme":
                    df.iloc[idx]["entite"],

                "similarite":
                    round(
                        float(similarities[idx]) * 100,
                        2
                    )
            })

            if len(results) >= top_k:
                break

        return pd.DataFrame(results)


# =====================================================================
# CACHE DU MODÈLE — définie ICI (source unique) plutôt que dans app.py.
#
# Avant : ui/pages/similarity.py faisait `from app import
# get_similarity_model, get_market_embeddings`. Importer le module
# `app` depuis une sous-page ré-exécute tout le code de niveau module
# de app.py, y compris st.set_page_config(...), que Streamlit interdit
# d'appeler deux fois -> plantage à l'usage. En définissant le cache
# ici, app.py ET les pages importent depuis analysis.similarity, sans
# jamais réimporter app.
# =====================================================================

@st.cache_resource
def get_similarity_model():
    """Charge le modèle de similarité une seule fois par session serveur."""
    return MarketSimilarity()


@st.cache_data
def get_market_embeddings(df_markets):
    """Calcule et met en cache les embeddings des marchés."""
    model = get_similarity_model()
    return model.compute_embeddings(df_markets)
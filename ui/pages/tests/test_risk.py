# tests/test_risk.py

import pandas as pd
import pytest

from analysis.risk import compute_company_stats, build_risk_table, _calculate_risk_scores_vectorized
from analysis.scoring import calculate_risk_score


def _sub(reference, lot, entreprise, observation=None):
    return {
        "reference": reference,
        "numero_lot": lot,
        "entreprise_normalisee": entreprise,
        "observation": observation,
    }


def _win(reference, lot, entreprise):
    return {"reference": reference, "numero_lot": lot, "entreprise_normalisee": entreprise}


class TestComputeCompanyStats:

    def test_taux_succes_ne_depasse_jamais_100(self):
        # Bug historique : une entreprise gagnant plusieurs lots d'un même
        # marché (reference) se retrouvait avec plus d'"attributions" que
        # de "participations" comptées à un grain différent -> taux > 100%.
        df_sub = pd.DataFrame([
            _sub("M1", "Lot1", "A"),
            _sub("M1", "Lot2", "A"),
            _sub("M1", "Lot3", "A"),
        ])
        df_win = pd.DataFrame([
            _win("M1", "Lot1", "A"),
            _win("M1", "Lot2", "A"),
            _win("M1", "Lot3", "A"),
        ])
        stats = compute_company_stats(df_sub, df_win)
        assert (stats["taux_succes"] <= 100).all()
        assert stats.iloc[0]["taux_succes"] == 100.0

    def test_participation_sans_victoire(self):
        df_sub = pd.DataFrame([_sub("M1", "Lot1", "A"), _sub("M1", "Lot1", "B")])
        df_win = pd.DataFrame([_win("M1", "Lot1", "A")])
        stats = compute_company_stats(df_sub, df_win).set_index("entreprise_normalisee")
        assert stats.loc["B", "nombre_attributions"] == 0
        assert stats.loc["B", "taux_succes"] == 0.0

    def test_table_vide(self):
        df_sub = pd.DataFrame(columns=["reference", "numero_lot", "entreprise_normalisee"])
        df_win = pd.DataFrame(columns=["reference", "numero_lot", "entreprise_normalisee"])
        stats = compute_company_stats(df_sub, df_win)
        assert len(stats) == 0


class TestVectorizedScoringMatchesScalar:
    """
    La version vectorisée du scoring (introduite pour la performance :
    22s -> 2.5s sur les données réelles du projet) DOIT produire
    exactement les mêmes résultats que la fonction scalaire d'origine
    analysis.scoring.calculate_risk_score.
    """

    @pytest.mark.parametrize("nombre_marches,similarite_prix,anomalies,taux_attrib", [
        (0, 0, 0, 0),
        (2, 50, 0, 0),
        (3, 92, 1, 50),
        (5, 96, 5, 90),
        (10, 100, 10, 100),
    ])
    def test_score_identique(self, nombre_marches, similarite_prix, anomalies, taux_attrib):
        pairs = pd.DataFrame([{
            "nombre_marches_communs": nombre_marches,
            "similarite_prix_moyenne": similarite_prix,
            "anomalies_documentaires": anomalies,
            "taux_attribution_max": taux_attrib,
        }])

        score_vectorized, niveau_vectorized = _calculate_risk_scores_vectorized(pairs)

        scalaire = calculate_risk_score(
            nombre_marches_communs=nombre_marches,
            similarite_prix=similarite_prix,
            similarite_objet=0,
            anomalies_documentaires=anomalies,
            taux_attribution=taux_attrib,
        )

        assert score_vectorized[0] == scalaire["score"]
        assert niveau_vectorized[0] == scalaire["niveau"]


class TestBuildRiskTable:

    def test_table_vide_si_pas_de_co_participation(self):
        df_sub = pd.DataFrame([_sub("M1", "Lot1", "A"), _sub("M2", "Lot1", "B")])
        df_win = pd.DataFrame([_win("M1", "Lot1", "A")])
        result = build_risk_table(df_sub, df_win)
        assert len(result) == 0

    def test_colonnes_attendues_presentes(self):
        df_sub = pd.DataFrame([
            _sub("M1", "Lot1", "A"), _sub("M1", "Lot1", "B"),
        ])
        df_win = pd.DataFrame([_win("M1", "Lot1", "A")])
        result = build_risk_table(df_sub, df_win)
        for col in ["score", "niveau", "nombre_marches_communs", "taux_attribution_max"]:
            assert col in result.columns

    def test_niveau_coherent_avec_score(self):
        df_sub = pd.DataFrame([
            _sub("M1", "Lot1", "A"), _sub("M1", "Lot1", "B"),
        ])
        df_win = pd.DataFrame([_win("M1", "Lot1", "A")])
        result = build_risk_table(df_sub, df_win)
        for _, row in result.iterrows():
            if row["score"] >= 70:
                assert row["niveau"] == "Élevé"
            elif row["score"] >= 40:
                assert row["niveau"] == "Moyen"
            else:
                assert row["niveau"] == "Faible"
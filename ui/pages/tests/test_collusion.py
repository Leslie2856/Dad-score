# tests/test_collusion.py

import pandas as pd

from analysis.collusion import (
    calculate_company_pairs,
    calculate_collusion_indicators,
    calculate_price_similarity,
    calculate_anomaly_counts,
    calculate_rotation_pattern,
    build_company_market_matrix,
)


def _soumission(reference, entreprise, ht_min=None, ht_max=None, observation=None):
    return {
        "reference": reference,
        "entreprise_normalisee": entreprise,
        "montants": {"ht_lu_min": ht_min, "ht_lu_max": ht_max},
        "observation": observation,
    }


class TestCalculateCompanyPairs:

    def test_paire_simple(self):
        df = pd.DataFrame([
            _soumission("M1", "A"),
            _soumission("M1", "B"),
        ])
        pairs = calculate_company_pairs(df)
        assert len(pairs) == 1
        assert set(pairs.iloc[0][["entreprise_1", "entreprise_2"]]) == {"A", "B"}
        assert pairs.iloc[0]["nombre_marches_communs"] == 1

    def test_compte_bien_plusieurs_marches_communs(self):
        df = pd.DataFrame([
            _soumission("M1", "A"), _soumission("M1", "B"),
            _soumission("M2", "A"), _soumission("M2", "B"),
            _soumission("M3", "A"), _soumission("M3", "B"),
        ])
        pairs = calculate_company_pairs(df)
        assert pairs.iloc[0]["nombre_marches_communs"] == 3

    def test_aucune_participation_commune(self):
        df = pd.DataFrame([
            _soumission("M1", "A"),
            _soumission("M2", "B"),
        ])
        pairs = calculate_company_pairs(df)
        assert len(pairs) == 0

    def test_trois_entreprises_meme_marche_donne_trois_paires(self):
        df = pd.DataFrame([
            _soumission("M1", "A"),
            _soumission("M1", "B"),
            _soumission("M1", "C"),
        ])
        pairs = calculate_company_pairs(df)
        assert len(pairs) == 3


class TestCalculateCollusionIndicators:

    def test_seuils_niveau_alerte(self):
        # 2 marchés communs -> Faible ; 3 -> Moyen ; 5 -> Élevé
        rows = []
        for i in range(5):
            rows.append(_soumission(f"M{i}", "A"))
            rows.append(_soumission(f"M{i}", "B"))
        df = pd.DataFrame(rows)
        pairs = calculate_collusion_indicators(df)
        assert pairs.iloc[0]["niveau_alerte"] == "Élevé"
        assert pairs.iloc[0]["nombre_marches_communs"] == 5

    def test_table_vide_ne_plante_pas(self):
        df = pd.DataFrame(columns=["reference", "entreprise_normalisee"])
        result = calculate_collusion_indicators(df)
        assert len(result) == 0


class TestCalculatePriceSimilarity:

    def test_prix_identiques_similarite_100(self):
        df = pd.DataFrame([
            _soumission("M1", "A", 1000, 1000),
            _soumission("M1", "B", 1000, 1000),
        ])
        result = calculate_price_similarity(df)
        assert result.iloc[0]["similarite_prix_moyenne"] == 100.0

    def test_prix_tres_differents_similarite_basse(self):
        df = pd.DataFrame([
            _soumission("M1", "A", 1000, 1000),
            _soumission("M1", "B", 100, 100),
        ])
        result = calculate_price_similarity(df)
        assert result.iloc[0]["similarite_prix_moyenne"] < 50

    def test_montants_manquants_geres_sans_erreur(self):
        df = pd.DataFrame([
            _soumission("M1", "A", None, None),
            _soumission("M1", "B", 1000, 1000),
        ])
        # Ne doit pas lever d'exception ; pas de ligne car un seul prix connu
        result = calculate_price_similarity(df)
        assert isinstance(result, pd.DataFrame)


class TestCalculateAnomalyCounts:

    def test_detecte_observation_anormale(self):
        df = pd.DataFrame([
            _soumission("M1", "A", observation="Offre anormalement basse"),
            _soumission("M1", "B"),
        ])
        result = calculate_anomaly_counts(df)
        assert len(result) == 1
        assert result.iloc[0]["anomalies_documentaires"] == 1

    def test_pas_d_anomalie_donne_table_vide(self):
        df = pd.DataFrame([
            _soumission("M1", "A"),
            _soumission("M1", "B"),
        ])
        result = calculate_anomaly_counts(df)
        assert len(result) == 0


class TestCalculateRotationPattern:

    def test_alternance_parfaite_donne_100(self):
        df_winners = pd.DataFrame([
            {"entreprise_normalisee": "A"},
            {"entreprise_normalisee": "B"},
        ])
        df_pairs = pd.DataFrame([{"entreprise_1": "A", "entreprise_2": "B"}])
        result = calculate_rotation_pattern(df_winners, df_pairs)
        assert result.iloc[0]["taux_alternance"] == 100.0

    def test_domination_totale_donne_0(self):
        df_winners = pd.DataFrame([
            {"entreprise_normalisee": "A"},
            {"entreprise_normalisee": "A"},
            {"entreprise_normalisee": "A"},
            {"entreprise_normalisee": "A"},
        ])
        df_pairs = pd.DataFrame([{"entreprise_1": "A", "entreprise_2": "B"}])
        result = calculate_rotation_pattern(df_winners, df_pairs)
        assert result.iloc[0]["taux_alternance"] == 0.0

    def test_aucune_victoire_donne_valeur_manquante(self):
        df_winners = pd.DataFrame(columns=["entreprise_normalisee"])
        df_pairs = pd.DataFrame([{"entreprise_1": "A", "entreprise_2": "B"}])
        result = calculate_rotation_pattern(df_winners, df_pairs)
        assert pd.isna(result.iloc[0]["taux_alternance"])


class TestBuildCompanyMarketMatrix:

    def test_dimensions_correctes(self):
        df = pd.DataFrame([
            _soumission("M1", "A"),
            _soumission("M1", "B"),
            _soumission("M2", "A"),
        ])
        matrix = build_company_market_matrix(df)
        assert matrix.shape == (2, 2)  # 2 entreprises x 2 marchés
        assert matrix.loc["A", "M1"] == 1
        assert matrix.loc["B", "M2"] == 0
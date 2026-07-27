# tests/test_integration_donnees_reelles.py
"""
Tests de non-régression exécutés sur le vrai fichier de données du
projet, s'il est présent (data/marches_publics_normalise.json). Ignorés
sinon (ex: CI sans les données). Servent de filet de sécurité global :
si un futur changement casse quelque chose sur les vraies données même
sans casser les tests unitaires synthétiques, on le voit ici.
"""

import os
import pytest

from analysis.normalization import load_and_prepare_data
from analysis.risk import build_risk_table, compute_company_stats

DATA_PATH_CANDIDATES = [
    "data/marches_publics_normalise.json",
    "/mnt/user-data/uploads/marches_publics_normalise.json",
]


def _find_data_path():
    for path in DATA_PATH_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


DATA_PATH = _find_data_path()

pytestmark = pytest.mark.skipif(
    DATA_PATH is None,
    reason="Fichier de données réel introuvable, test d'intégration ignoré."
)


@pytest.fixture(scope="module")
def donnees_reelles():
    return load_and_prepare_data(DATA_PATH)


def test_aucun_taux_succes_superieur_a_100(donnees_reelles):
    _, df_markets, df_submissions, df_winners = donnees_reelles
    stats = compute_company_stats(df_submissions, df_winners)
    depassements = stats[stats["taux_succes"] > 100]
    assert len(depassements) == 0, (
        f"{len(depassements)} entreprise(s) avec taux_succes > 100% : "
        f"{depassements['entreprise_normalisee'].tolist()}"
    )


def test_type_procedure_normalise_ne_confond_pas_ouvert_et_restreint(donnees_reelles):
    _, df_markets, df_submissions, df_winners = donnees_reelles
    ouvert = df_markets[df_markets["type_procedure_normalise"] == "Appel d'offres ouvert"]
    restreint = df_markets[df_markets["type_procedure_normalise"] == "Appel d'offres restreint"]
    # Les deux catégories doivent exister et rester disjointes
    assert len(ouvert) > 0
    assert len(restreint) > 0
    assert set(ouvert["reference"]).isdisjoint(set(restreint["reference"]))


def test_build_risk_table_ne_leve_pas_d_exception(donnees_reelles):
    _, df_markets, df_submissions, df_winners = donnees_reelles
    result = build_risk_table(df_submissions, df_winners)
    assert len(result) > 0
    assert result["score"].between(0, 100).all()


def test_dates_parsees_sans_erreur(donnees_reelles):
    _, df_markets, df_submissions, df_winners = donnees_reelles
    assert "annee" in df_markets.columns
    # Au moins une partie des marchés doit avoir une année exploitable
    assert df_markets["annee"].notna().sum() > 0
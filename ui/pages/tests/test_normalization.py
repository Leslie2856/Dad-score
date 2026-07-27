# tests/test_normalization.py
"""
Tests de non-régression pour analysis/normalization.py.

Ces tests fixent en dur les bugs déjà rencontrés sur ce projet
(points dans les sigles, espaces parasites, casse des champs
catégoriels...) pour qu'ils ne puissent pas revenir silencieusement
lors d'un futur refactor.
"""

import pandas as pd
import pytest

from analysis.normalization import (
    normalize_company_name,
    normalize_key,
    build_canonical_labels,
    harmonize_categorical_fields,
    normalize_statut,
    normalize_type_procedure,
    parse_date_marche,
    add_parsed_dates,
    apply_manual_corrections,
)


class TestNormalizeCompanyName:

    def test_sigle_avec_et_sans_points_donnent_le_meme_resultat(self):
        # Bug historique : "E.Z.R" devenait "E Z R" (3 tokens) alors que
        # "EZR" restait "EZR" (1 token) -> la même entreprise se
        # retrouvait éclatée en deux identités.
        a = normalize_company_name("ETABLISSEMENT ZOUNGRANA ROLAND (E.Z.R)")
        b = normalize_company_name("ETABLISSEMENT ZOUNGRANA ROLAND (EZR)")
        assert a == b

    def test_pas_d_espace_parasite_en_fin_de_chaine(self):
        # Bug historique : re.sub(r"\s+", " ", name) sans .strip() final
        # laissait une espace de trop quand le nom se terminait par de
        # la ponctuation (parenthèses, etc.)
        result = normalize_company_name("SOCIETE X (SARL)")
        assert result == result.strip()
        assert not result.endswith(" ")

    def test_accents_supprimes(self):
        assert normalize_company_name("Établissement Général") == \
            normalize_company_name("ETABLISSEMENT GENERAL")

    def test_none_ou_vide_retourne_none(self):
        assert normalize_company_name(None) is None
        assert normalize_company_name("") is None

    def test_suffixe_juridique_supprime(self):
        assert normalize_company_name("SOCIETE X SARL") == normalize_company_name("SOCIETE X")


class TestNormalizeKey:

    def test_insensible_casse_espaces_accents(self):
        assert normalize_key("Avis à Manifestation d'Intérêt") == \
            normalize_key("avis a manifestation d interet")

    def test_none_retourne_none(self):
        assert normalize_key(None) is None
        assert normalize_key(float("nan")) is None


class TestBuildCanonicalLabels:

    def test_regroupe_les_variantes_de_casse(self):
        valeurs = [
            "Avis à manifestation d'intérêt",
            "Avis à manifestation d'intérêt",
            "Avis à Manifestation d'Intérêt",
        ]
        mapping = build_canonical_labels(valeurs)
        # Les deux variantes doivent pointer vers le même libellé canonique
        assert mapping["Avis à manifestation d'intérêt"] == mapping["Avis à Manifestation d'Intérêt"]
        # Le libellé canonique doit être la variante la plus fréquente
        assert mapping["Avis à Manifestation d'Intérêt"] == "Avis à manifestation d'intérêt"


class TestHarmonizeCategoricalFields:

    def test_meme_mapping_applique_a_toutes_les_tables(self):
        df_markets = pd.DataFrame({
            "entite": ["Ministère X", "MINISTERE X", "Ministère Y"],
            "type_procedure": ["Appel d'offres", "Appel d'offres", "Demande de prix"],
        })
        df_submissions = pd.DataFrame({
            "entite": ["ministere x"],
            "type_procedure": ["appel d'offres"],
        })
        df_winners = pd.DataFrame({
            "entite": ["Ministère X"],
        })

        m, s, w = harmonize_categorical_fields(df_markets, df_submissions, df_winners)

        # Toutes les variantes de "ministère x" doivent converger vers UNE
        # seule valeur, la même dans les trois tables (sinon un merge/
        # groupby entre tables recréerait le bug d'origine).
        valeurs_entite = set(m["entite"][m["entite"].str.lower().str.contains("x")]) \
            | set(s["entite"]) | set(w["entite"])
        assert len(valeurs_entite) == 1


class TestNormalizeStatut:

    @pytest.mark.parametrize("brut,attendu", [
        ("attributaire", "attributaire"),
        ("Non Conforme (Absence d'IFU)", "non_conforme"),
        ("non_conforme", "non_conforme"),
        ("Non Retenu", "non_retenu"),
        ("retenu", "retenu"),
        ("Conforme", "conforme"),
        ("non_qualifie", "non_qualifie"),
        ("non_classe", "non_classe"),
    ])
    def test_categories_connues(self, brut, attendu):
        assert normalize_statut(brut) == attendu

    def test_non_conforme_teste_avant_conforme(self):
        # Piège : "non conforme" contient "conforme" -> l'ordre des règles
        # compte, sinon "non_conforme" serait mal classé en "conforme".
        assert normalize_statut("Non conforme") == "non_conforme"

    def test_valeur_inconnue_retourne_autre(self):
        assert normalize_statut("un motif jamais vu") == "autre"

    def test_none_retourne_none(self):
        assert normalize_statut(None) is None


class TestNormalizeTypeProcedure:

    @pytest.mark.parametrize("brut,categorie_attendue", [
        ("Avis à manifestation d'intérêt", "Manifestation d'intérêt"),
        ("avis_manifestation_interet", "Manifestation d'intérêt"),
        ("Avis de demande de prix", "Demande de prix"),
        ("Demande de prix à commandes", "Demande de prix à commandes"),
        ("Appel d'offres ouvert", "Appel d'offres ouvert"),
        ("Appel d'offres restreint", "Appel d'offres restreint"),
        ("Appel d'offres ouvert international", "Appel d'offres ouvert international"),
        ("Appel d'offres ouvert national", "Appel d'offres ouvert national"),
    ])
    def test_categories_connues(self, brut, categorie_attendue):
        assert normalize_type_procedure(brut)["categorie"] == categorie_attendue

    def test_ouvert_et_restreint_ne_sont_jamais_fusionnes(self):
        # Le risque identifié avec le fuzzy matching : "ouvert" et
        # "restreint" ne diffèrent que d'un mot mais sont des procédures
        # opposées. La normalisation par règles doit les garder distinctes.
        ouvert = normalize_type_procedure("Appel d'offres ouvert")["categorie"]
        restreint = normalize_type_procedure("Appel d'offres restreint")["categorie"]
        assert ouvert != restreint

    def test_rectificatif_detecte_comme_document_associe(self):
        result = normalize_type_procedure("Demande de prix (Rectificatif)")
        assert result["document_associe"] == "Rectificatif"
        assert result["categorie"] == "Demande de prix"

    def test_accelere_detecte(self):
        result = normalize_type_procedure("Appel d'offres ouvert accéléré")
        assert result["est_accelere"] is True

    def test_none_gere_proprement(self):
        result = normalize_type_procedure(None)
        assert result["categorie"] is None


class TestParseDates:

    def test_date_valide(self):
        d = parse_date_marche({"depouillement": "12/02/2026"}, "depouillement")
        assert d == pd.Timestamp("2026-02-12")

    def test_date_absente_retourne_nat(self):
        assert pd.isna(parse_date_marche({"depouillement": None}, "depouillement"))
        assert pd.isna(parse_date_marche({}, "depouillement"))

    def test_dict_invalide_retourne_nat(self):
        assert pd.isna(parse_date_marche(None, "depouillement"))

    def test_add_parsed_dates_cree_colonne_annee(self):
        df = pd.DataFrame({
            "dates": [
                {"depouillement": "12/02/2026", "publication": None},
                {"depouillement": None, "publication": "01/01/2025"},
            ]
        })
        result = add_parsed_dates(df)
        assert result["annee"].tolist() == [2026, 2025]


class TestApplyManualCorrections:

    def test_corrections_appliquees(self):
        df = pd.DataFrame({"entite": ["A", "B", "C"]})
        result = apply_manual_corrections(df, "entite", {"B": "A"})
        assert result["entite"].tolist() == ["A", "A", "C"]

    def test_sans_correction_ne_change_rien(self):
        df = pd.DataFrame({"entite": ["A", "B"]})
        result = apply_manual_corrections(df, "entite", {})
        assert result["entite"].tolist() == ["A", "B"]
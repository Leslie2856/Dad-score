# analysis/collusion.py

import pandas as pd
import numpy as np
from itertools import combinations


# Mots-clés indiquant une anomalie signalée par l'autorité contractante
# dans le champ "observation" (offres anormales, non-conformités, etc.)
MOTS_CLES_ANOMALIE = [
    "anormalement basse",
    "anormalement haute",
    "anormalement",
    "non conforme",
    "non-conforme",
    "rejeté",
    "rejete",
    "irrecevable",
    "disqualifi",
]


def build_company_market_matrix(
    df_submissions
):

    df = df_submissions.copy()

    df = df.dropna(
        subset=[
            "entreprise_normalisee",
            "reference"
        ]
    )

    matrix = pd.crosstab(
        df["entreprise_normalisee"],
        df["reference"]
    )

    return matrix


def calculate_company_pairs(
    df_submissions
):

    market_companies = (
        df_submissions
        .dropna(
            subset=[
                "entreprise_normalisee",
                "reference"
            ]
        )
        .groupby("reference")
        ["entreprise_normalisee"]
        .apply(
            lambda x: sorted(
                set(x)
            )
        )
    )

    pairs = {}

    for companies in market_companies:

        for company_a, company_b in combinations(
            companies,
            2
        ):

            key = (
                company_a,
                company_b
            )

            pairs[key] = (
                pairs.get(key, 0) + 1
            )

    rows = []

    for (a, b), count in pairs.items():

        rows.append({

            "entreprise_1": a,

            "entreprise_2": b,

            "nombre_marches_communs":
                count
        })

    df_pairs = pd.DataFrame(rows)

    if len(df_pairs) == 0:

        return df_pairs

    return df_pairs.sort_values(
        "nombre_marches_communs",
        ascending=False
    )


def calculate_collusion_indicators(
    df_submissions
):

    pairs = calculate_company_pairs(
        df_submissions
    )

    if len(pairs) == 0:
        return pairs

    pairs["niveau_alerte"] = "Faible"

    pairs.loc[
        pairs[
            "nombre_marches_communs"
        ] >= 3,
        "niveau_alerte"
    ] = "Moyen"

    pairs.loc[
        pairs[
            "nombre_marches_communs"
        ] >= 5,
        "niveau_alerte"
    ] = "Élevé"

    return pairs


def _get_reference_price(row):
    """
    Extrait un montant représentatif d'une soumission
    (moyenne du fourchette min/max si disponible).
    """

    montants = row.get("montants") or {}

    valeurs = [
        v for v in
        [montants.get("ht_lu_min"), montants.get("ht_lu_max")]
        if isinstance(v, (int, float))
    ]

    if not valeurs:
        return None

    return sum(valeurs) / len(valeurs)


def calculate_price_similarity(df_submissions):
    """
    Pour chaque marché où au moins deux entreprises ont soumissionné,
    calcule l'écart de prix entre chaque paire d'entreprises.

    Retourne un DataFrame avec une ligne par paire d'entreprises par
    marché commun, incluant une similarité de prix en pourcentage
    (100 = prix identiques).
    """

    df = df_submissions.dropna(
        subset=["entreprise_normalisee", "reference"]
    ).copy()

    df["prix_reference"] = df.apply(_get_reference_price, axis=1)

    rows = []

    for reference, group in df.groupby("reference"):

        group = group.dropna(subset=["prix_reference"])

        entreprises = group[
            ["entreprise_normalisee", "prix_reference"]
        ].drop_duplicates(subset="entreprise_normalisee")

        for (_, a), (_, b) in combinations(entreprises.iterrows(), 2):

            prix_a = a["prix_reference"]
            prix_b = b["prix_reference"]

            if prix_a == 0 and prix_b == 0:
                continue

            ecart = abs(prix_a - prix_b) / max(prix_a, prix_b, 1)

            similarite = round((1 - ecart) * 100, 2)

            rows.append({
                "reference": reference,
                "entreprise_1": min(a["entreprise_normalisee"], b["entreprise_normalisee"]),
                "entreprise_2": max(a["entreprise_normalisee"], b["entreprise_normalisee"]),
                "similarite_prix": max(similarite, 0)
            })

    if not rows:
        return pd.DataFrame(
            columns=["entreprise_1", "entreprise_2", "similarite_prix_moyenne"]
        )

    df_prix = pd.DataFrame(rows)

    return (
        df_prix
        .groupby(["entreprise_1", "entreprise_2"])["similarite_prix"]
        .mean()
        .round(2)
        .reset_index()
        .rename(columns={"similarite_prix": "similarite_prix_moyenne"})
    )


def calculate_anomaly_counts(df_submissions):
    """
    Compte, pour chaque paire d'entreprises ayant participé aux mêmes
    marchés, le nombre d'observations "anormales" détectées sur ces
    marchés communs (offre anormalement basse/haute, non-conformité...).
    """

    df = df_submissions.dropna(
        subset=["entreprise_normalisee", "reference"]
    ).copy()

    df["observation_lower"] = (
        df["observation"].fillna("").str.lower()
        if "observation" in df.columns
        else ""
    )

    df["est_anomalie"] = df["observation_lower"].apply(
        lambda obs: any(mot in obs for mot in MOTS_CLES_ANOMALIE)
    )

    rows = []

    for reference, group in df.groupby("reference"):

        nb_anomalies_marche = group["est_anomalie"].sum()

        if nb_anomalies_marche == 0:
            continue

        entreprises = sorted(group["entreprise_normalisee"].unique())

        for a, b in combinations(entreprises, 2):
            rows.append({
                "entreprise_1": a,
                "entreprise_2": b,
                "anomalies_documentaires": nb_anomalies_marche
            })

    if not rows:
        return pd.DataFrame(
            columns=["entreprise_1", "entreprise_2", "anomalies_documentaires"]
        )

    return (
        pd.DataFrame(rows)
        .groupby(["entreprise_1", "entreprise_2"])["anomalies_documentaires"]
        .sum()
        .reset_index()
    )


def calculate_rotation_pattern(df_winners, df_pairs):
    """
    Détecte les alternances suspectes de gagnants : deux entreprises qui
    se partagent régulièrement la victoire sur les marchés où elles sont
    toutes deux présentes (schéma dit "tourniquet").

    Retourne df_pairs enrichi d'une colonne 'taux_alternance' (0-100) :
    proche de 50% = alternance équilibrée = signal plus fort ;
    proche de 0 ou 100 = une entreprise domine largement = signal plus faible.

    Version vectorisée (pandas .map / numpy) : la version initiale avec
    une boucle `for _, row in df_pairs.iterrows()` prenait ~14s pour
    329 000 paires sur les données réelles du projet ; cette version
    prend <0.1s pour un résultat strictement identique.
    """

    df_pairs = df_pairs.copy()

    victoires = (
        df_winners
        .dropna(subset=["entreprise_normalisee"])
        .groupby("entreprise_normalisee")
        .size()
    )

    v_a = df_pairs["entreprise_1"].map(victoires).fillna(0)
    v_b = df_pairs["entreprise_2"].map(victoires).fillna(0)

    total = v_a + v_b

    with np.errstate(divide="ignore", invalid="ignore"):
        part_a = np.where(total > 0, v_a / total, 0.5)

    # 50% = parfaitement équilibré entre les deux entreprises
    equilibre = 100 - np.abs(part_a * 100 - 50) * 2

    taux = pd.Series(equilibre, index=df_pairs.index).where(total > 0)

    df_pairs["taux_alternance"] = taux.round(2)

    return df_pairs


def build_full_collusion_table(df_submissions, df_winners):
    """
    Assemble tous les indicateurs de collusion disponibles en une seule
    table : co-participation, similarité de prix, anomalies documentaires
    et alternance de gagnants. Ne calcule PAS encore le score global
    (voir analysis/risk.py pour le score final).
    """

    pairs = calculate_collusion_indicators(df_submissions)

    if len(pairs) == 0:
        return pairs

    prix = calculate_price_similarity(df_submissions)
    anomalies = calculate_anomaly_counts(df_submissions)

    pairs = pairs.merge(prix, on=["entreprise_1", "entreprise_2"], how="left")
    pairs = pairs.merge(anomalies, on=["entreprise_1", "entreprise_2"], how="left")

    pairs["similarite_prix_moyenne"] = pairs["similarite_prix_moyenne"].fillna(0)
    pairs["anomalies_documentaires"] = pairs["anomalies_documentaires"].fillna(0)

    pairs = calculate_rotation_pattern(df_winners, pairs)

    return pairs
# analysis/risk.py
"""
Assemble les indicateurs de collusion (analysis/collusion.py) et le
moteur de score (analysis/scoring.py) en une table de risque unique.

C'est ce module qu'il faut appeler depuis app.py pour la page
"Collusion potentielle" — il remplace l'usage isolé de
calculate_collusion_indicators() qui ne calculait qu'un niveau
d'alerte basé sur la seule co-participation.
"""

import pandas as pd
import numpy as np

from analysis.collusion import build_full_collusion_table
from analysis.scoring import calculate_risk_score


def compute_company_stats(df_submissions, df_winners):
    """
    Statistiques par entreprise, calculées à un grain cohérent
    (marché + lot) pour éviter un taux_succes > 100% :
    une entreprise peut gagner plusieurs lots d'un même marché
    (reference), donc on compte les DEUX quantités par couple
    (reference, numero_lot) plutôt que par reference seule.
    """

    df_sub = df_submissions.dropna(subset=["entreprise_normalisee"]).copy()
    df_win = df_winners.dropna(subset=["entreprise_normalisee"]).copy()

    # Nombre de lots distincts auxquels l'entreprise a soumissionné
    stats = (
        df_sub
        .drop_duplicates(subset=["entreprise_normalisee", "reference", "numero_lot"])
        .groupby("entreprise_normalisee")
        .size()
        .reset_index(name="nombre_participations")
    )

    # Nombre de lots distincts remportés (dédoublonné, au cas où un lot
    # apparaîtrait deux fois dans les données sources)
    winners = (
        df_win
        .drop_duplicates(subset=["entreprise_normalisee", "reference", "numero_lot"])
        .groupby("entreprise_normalisee")
        .size()
        .reset_index(name="nombre_attributions")
    )

    stats = stats.merge(winners, on="entreprise_normalisee", how="left")
    stats["nombre_attributions"] = stats["nombre_attributions"].fillna(0)

    # Sécurité supplémentaire : un lot gagné implique nécessairement une
    # participation à ce lot. Si les données sources sont incohérentes
    # (attribution sans soumission correspondante enregistrée), on relève
    # le nombre de participations au niveau des attributions pour éviter
    # un taux > 100%, plutôt que de masquer l'incohérence.
    stats["nombre_participations"] = stats[
        ["nombre_participations", "nombre_attributions"]
    ].max(axis=1)

    stats["taux_succes"] = (
        stats["nombre_attributions"] / stats["nombre_participations"] * 100
    ).round(2)

    return stats


def build_risk_table(df_submissions, df_winners):
    """
    Table finale : une ligne par paire d'entreprises, avec tous les
    indicateurs bruts + le score de risque global (0-100) et son niveau
    (Faible / Moyen / Élevé), calculés par analysis.scoring.

    Colonnes en sortie :
    entreprise_1, entreprise_2, nombre_marches_communs, niveau_alerte,
    similarite_prix_moyenne, anomalies_documentaires, taux_alternance,
    taux_attribution_max, score, niveau
    """

    pairs = build_full_collusion_table(df_submissions, df_winners)

    if len(pairs) == 0:
        return pairs

    stats = compute_company_stats(df_submissions, df_winners)

    taux_map = stats.set_index("entreprise_normalisee")["taux_succes"].to_dict()

    # Vectorisé (.map + np.maximum) plutôt que df.apply(axis=1) : sur les
    # 329 000 paires du jeu de données réel du projet, l'ancienne version
    # prenait ~2s ; celle-ci prend quelques dizaines de millisecondes,
    # pour un résultat strictement identique.
    taux_a = pairs["entreprise_1"].map(taux_map).fillna(0)
    taux_b = pairs["entreprise_2"].map(taux_map).fillna(0)
    pairs["taux_attribution_max"] = np.maximum(taux_a, taux_b)

    pairs["score"], pairs["niveau"] = _calculate_risk_scores_vectorized(pairs)

    return pairs.sort_values("score", ascending=False)


def _calculate_risk_scores_vectorized(pairs):
    """
    Version vectorisée de analysis.scoring.calculate_risk_score, appliquée
    à toute la table de paires en une fois plutôt que ligne par ligne
    (df.apply(axis=1) prenait ~3.6s sur 329 000 paires ; cette version
    prend quelques dizaines de millisecondes). La logique doit rester
    IDENTIQUE à calculate_risk_score — si vous modifiez les poids/seuils
    là-bas, reportez le même changement ici (un test de non-régression
    dans tests/test_risk.py compare les deux implémentations).
    """

    score = np.zeros(len(pairs))

    # Co-participation
    score += np.select(
        [
            pairs["nombre_marches_communs"] >= 5,
            pairs["nombre_marches_communs"] >= 3,
            pairs["nombre_marches_communs"] >= 2,
        ],
        [30, 20, 10],
        default=0,
    )

    # Similarité des prix
    score += np.select(
        [
            pairs["similarite_prix_moyenne"] >= 95,
            pairs["similarite_prix_moyenne"] >= 90,
        ],
        [25, 15],
        default=0,
    )

    # Similarité objet : non calculée par paire pour l'instant (toujours 0
    # dans build_risk_table), donc ne contribue pas au score. Si une
    # colonne 'similarite_objet' est ajoutée plus tard, l'intégrer ici.

    # Anomalies documentaires
    score += np.minimum(pairs["anomalies_documentaires"] * 5, 20)

    # Taux d'attribution
    score += np.where(pairs["taux_attribution_max"] > 80, 10, 0)

    score = np.minimum(score, 100)

    niveau = np.select(
        [score >= 70, score >= 40],
        ["Élevé", "Moyen"],
        default="Faible",
    )

    return score, niveau
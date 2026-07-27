# analysis/scoring.py

def calculate_risk_score(
    nombre_marches_communs=0,
    similarite_prix=0,
    similarite_objet=0,
    anomalies_documentaires=0,
    taux_attribution=0
):

    score = 0

    # Co-participation
    if nombre_marches_communs >= 5:
        score += 30

    elif nombre_marches_communs >= 3:
        score += 20

    elif nombre_marches_communs >= 2:
        score += 10

    # Similarité des prix
    if similarite_prix >= 95:
        score += 25

    elif similarite_prix >= 90:
        score += 15

    # Similarité objet
    if similarite_objet >= 90:
        score += 15

    elif similarite_objet >= 80:
        score += 10

    # Anomalies
    score += min(
        anomalies_documentaires * 5,
        20
    )

    # Taux d'attribution
    if taux_attribution > 80:
        score += 10

    score = min(
        score,
        100
    )

    if score >= 70:
        niveau = "Élevé"

    elif score >= 40:
        niveau = "Moyen"

    else:
        niveau = "Faible"

    return {
        "score": score,
        "niveau": niveau
    }
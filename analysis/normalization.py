# analysis/normalization.py

import json
import os
import re
import unicodedata
import pandas as pd
from collections import Counter

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False


def normalize_company_name(name):
    """
    Normalise le nom d'une entreprise pour permettre
    de retrouver des variantes proches.
    """

    if not name:
        return None

    name = str(name).upper().strip()

    # Suppression des accents
    name = unicodedata.normalize("NFD", name)
    name = "".join(
        c for c in name
        if unicodedata.category(c) != "Mn"
    )

    # Uniformisation
    name = name.replace("&", " ET ")

    # Les points sont supprimés (pas remplacés par une espace) pour que
    # les sigles s'écrivent de façon identique qu'ils soient saisis
    # "E.Z.R" ou "EZR" -> les deux donnent "EZR". Sans cette étape,
    # "E.Z.R" devient "E Z R" (3 tokens) et "EZR" reste "EZR" (1 token) :
    # la même entreprise finit alors normalisée sous deux noms distincts.
    name = name.replace(".", "")

    # Le reste de la ponctuation (parenthèses, tirets, slashs...) devient
    # une espace, servant de séparateur entre mots.
    name = re.sub(r"[^\w\s]", " ", name)
    name = re.sub(r"\s+", " ", name).strip()

    # Suppression de quelques formes juridiques
    # Attention : on garde le nom original séparément.
    suffixes = [
        " SARL",
        " SA",
        " SAS",
        " EURL",
        " SNC"
    ]

    for suffix in suffixes:
        if name.endswith(suffix):
            name = name[:-len(suffix)].strip()

    return name.strip()


def build_alias_map(names, threshold=90):
    """
    Regroupe des noms normalisés proches (fautes de frappe, OCR,
    espacement différent) sous un même nom "canonique".

    Nécessite rapidfuzz (pip install rapidfuzz). Si absent, retourne
    une correspondance identité (aucun regroupement supplémentaire).

    Paramètres
    ----------
    names : liste ou Series de noms déjà normalisés (normalize_company_name)
    threshold : score de similarité minimal (0-100) pour fusionner deux noms

    Retour
    ------
    dict {nom_normalise: nom_canonique}
    """

    unique_names = sorted(set(n for n in names if n))

    if not RAPIDFUZZ_AVAILABLE or len(unique_names) < 2:
        return {n: n for n in unique_names}

    alias_map = {}
    canonical_names = []

    for name in unique_names:

        best_match = None
        best_score = 0

        for canonical in canonical_names:

            score = fuzz.token_sort_ratio(name, canonical)

            if score > best_score:
                best_score = score
                best_match = canonical

        if best_match is not None and best_score >= threshold:
            alias_map[name] = best_match
        else:
            alias_map[name] = name
            canonical_names.append(name)

    return alias_map


def apply_alias_map(df, column="entreprise_normalisee", threshold=90):
    """
    Applique build_alias_map sur une colonne d'un DataFrame et ajoute
    une colonne '<column>_canonique'. N'écrase pas la colonne d'origine
    pour garder une trace des regroupements effectués.
    """

    df = df.copy()

    alias_map = build_alias_map(df[column].dropna(), threshold=threshold)

    df[f"{column}_canonique"] = df[column].map(alias_map)

    return df


# =====================================================================
# NORMALISATION GÉNÉRIQUE DES CHAMPS CATÉGORIELS
# =====================================================================
#
# Le même problème qui affectait les noms d'entreprises (variantes de
# casse, d'espacement, d'accents pour une même valeur réelle) touche
# aussi tous les autres champs catégoriels du JSON : type_procedure,
# entite, financement, methode_selection, type_marche...
# Exemple observé : "Avis à manifestation d'intérêt" et
# "Avis à Manifestation d'Intérêt" sont la même procédure mais comptent
# comme deux valeurs différentes tant qu'on ne les normalise pas.
#
# Contrairement aux noms d'entreprises, on ne "nettoie" pas ces champs
# pour l'affichage : on regroupe simplement les variantes équivalentes
# (insensible à la casse/accents/espaces) et on garde comme libellé
# canonique la variante la plus fréquemment rencontrée dans les données,
# pour un affichage propre et lisible.


def normalize_key(value):
    """
    Clé de comparaison insensible à la casse, aux accents et aux espaces,
    utilisée uniquement pour DÉTECTER que deux libellés bruts désignent
    la même valeur réelle. Ne sert jamais à l'affichage.
    """

    if value is None:
        return None

    if isinstance(value, float) and pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.upper()
    text = text.replace(".", "")
    text = text.replace("_", " ")
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text or None


def build_canonical_labels(values):
    """
    Pour une collection de libellés bruts (ex: toutes les valeurs de
    type_procedure trouvées dans df_markets ET df_submissions), regroupe
    les variantes équivalentes (casse/espacement/accents différents) et
    choisit comme libellé canonique la variante la plus fréquente.

    Retourne un dict {valeur_brute: libelle_canonique}, à utiliser avec
    .map() ou .replace() sur une colonne pandas.
    """

    groups = {}

    for value in values:

        key = normalize_key(value)

        if key is None:
            continue

        raw = str(value).strip()

        groups.setdefault(key, Counter())[raw] += 1

    mapping = {}

    for key, counter in groups.items():

        canonical = counter.most_common(1)[0][0]

        for raw in counter:
            mapping[raw] = canonical

    return mapping


def harmonize_categorical_fields(df_markets, df_submissions, df_winners):
    """
    Harmonise les valeurs équivalentes des champs catégoriels partagés
    entre les trois tables, avec UNE SEULE table de correspondance par
    champ calculée sur l'ensemble des valeurs rencontrées (marchés +
    soumissions + attributions), pour que la même valeur réelle soit
    écrite de façon identique partout — sinon un merge/groupby entre
    tables sur ce champ recréerait le même bug que pour les entreprises.

    À appeler juste après flatten_markets / extract_submissions /
    extract_winners, avant toute analyse. C'est fait automatiquement
    dans load_and_prepare_data() ci-dessous.
    """

    df_markets = df_markets.copy()
    df_submissions = df_submissions.copy()
    df_winners = df_winners.copy()

    # champ -> tables où il apparaît
    champs = {
        "entite": [df_markets, df_submissions, df_winners],
        "type_procedure": [df_markets, df_submissions],
        "financement": [df_markets],
        "methode_selection": [df_markets],
        "type_marche": [df_markets],
    }

    for champ, tables in champs.items():

        toutes_valeurs = []

        for table in tables:
            if champ in table.columns:
                toutes_valeurs.extend(table[champ].dropna().tolist())

        if not toutes_valeurs:
            continue

        mapping = build_canonical_labels(toutes_valeurs)

        for table in tables:
            if champ in table.columns:
                table[champ] = table[champ].apply(
                    lambda v: mapping.get(str(v).strip(), v)
                    if v is not None and not (isinstance(v, float) and pd.isna(v))
                    else v
                )

    return df_markets, df_submissions, df_winners


# Catégories canoniques pour le statut d'un soumissionnaire. Le champ
# "statut" source mélange des codes structurés ("non_retenu") et des
# phrases humaines ("Non Retenu (domaine d'activités non précis)") :
# une simple harmonisation casse/espaces ne suffit pas, il faut
# rattacher chaque variante à une catégorie fixe par mots-clés.
STATUTS_CANONIQUES = [
    ("attributaire", ["attributaire"]),
    ("non_conforme", ["non conforme", "non_conforme"]),
    ("non_retenu", ["non retenu", "non_retenu", "non retenue", "non_retenue"]),
    ("non_qualifie", ["non qualifie", "non_qualifie"]),
    ("non_classe", ["non classe", "non_classe"]),
    ("conforme", ["conforme"]),
    ("retenu", ["retenu", "retenue"]),
]


def normalize_statut(value):
    """
    Ramène une valeur de statut brute à une catégorie fixe parmi :
    attributaire, conforme, non_conforme, retenu, non_retenu,
    non_qualifie, non_classe, ou 'autre' si aucune catégorie ne
    correspond. Le texte original (ex: le motif entre parenthèses)
    reste disponible dans la colonne 'statut' d'origine — cette
    fonction ne fait qu'ajouter une colonne 'statut_normalise' propre
    à regrouper/filtrer.
    """

    key = normalize_key(value)

    if key is None:
        return None

    key_lower = key.lower()

    for categorie, motifs in STATUTS_CANONIQUES:
        for motif in motifs:
            if motif.replace("_", " ") in key_lower.replace("_", " "):
                return categorie

    return "autre"


# Catégories canoniques pour le type de procédure. Contrairement à
# 'entite' ou 'financement', un simple regroupement flou (rapidfuzz)
# serait DANGEREUX ici : "Appel d'offres ouvert" et "Appel d'offres
# restreint" ne diffèrent que d'un mot mais désignent deux procédures
# opposées. On utilise donc des règles de mots-clés explicites,
# auditables, plutôt qu'un score de similarité texte.
#
# Documents qui ne sont PAS un type de procédure (amendements,
# publications de résultats, listes complémentaires...) : on les classe
# à part plutôt que de les faire entrer artificiellement dans une des
# catégories ci-dessus.
MOTS_CLES_DOCUMENT_ADMINISTRATIF = [
    ("Rectificatif", ["RECTIFICATIF"]),
    ("Réexamen", ["REEXAMEN"]),
    ("Additif", ["ADDITIF", "ADDITIVE"]),
    ("Résultats provisoires", ["RESULTATS PROVISOIRE"]),
    ("Communiqué", ["COMMUNIQUE"]),
    ("Base de données complémentaire", ["BASE DE DONNEES"]),
    ("Liste additive", ["LISTE ADDITIVE"]),
]


def normalize_type_procedure(value):
    """
    Normalise un type_procedure brut vers une catégorie canonique fixe,
    en séparant :
    - la procédure réelle (Manifestation d'intérêt, Appel d'offres
      ouvert, Demande de prix...) ;
    - les documents qui ne sont pas des procédures en soi mais des
      publications liées (rectificatif, résultats provisoires...).

    Retourne un dict :
    {
        "categorie": "Appel d'offres ouvert" | ... | "Autre" | None,
        "est_accelere": bool,
        "document_associe": "Rectificatif" | None,
    }
    """

    key = normalize_key(value)

    if key is None:
        return {"categorie": None, "est_accelere": False, "document_associe": None}

    document_associe = None

    for label, motifs in MOTS_CLES_DOCUMENT_ADMINISTRATIF:
        if any(motif in key for motif in motifs):
            document_associe = label
            break

    est_accelere = "ACCELER" in key

    categorie = "Autre"

    # "Demande de prix à commandes" est un dispositif différent d'une
    # "Demande de prix" simple (marché à commandes pluriannuel) : on ne
    # les fusionne pas.
    if "DEMANDE" in key and "PRIX" in key:
        if "COMMANDE" in key:
            categorie = "Demande de prix à commandes"
        else:
            categorie = "Demande de prix"

    elif "MANIFESTATION D INTERET" in key or "MANIFESTATION D INTERETS" in key:
        categorie = "Manifestation d'intérêt"

    elif "MANIFESTATION" in key and "INTERET" in key:
        # Couvre les variantes snake_case sans connecteur, ex:
        # "avis_manifestation_interet" -> "AVIS MANIFESTATION INTERET"
        # (pas de "D'" entre les deux mots contrairement au texte humain)
        categorie = "Manifestation d'intérêt"

    elif "DEMANDE DE PROPOSITION" in key:
        categorie = "Demande de propositions allégée" if "ALLEGE" in key else "Demande de propositions"

    elif "DEMANDE DE COTATION" in key:
        categorie = "Demande de cotations"

    elif "OFFRE" in key:
        if "RESTREINT" in key:
            categorie = "Appel d'offres restreint"
        elif "OUVERT" in key:
            if "INTERNATIONAL" in key:
                categorie = "Appel d'offres ouvert international"
            elif "NATIONAL" in key:
                categorie = "Appel d'offres ouvert national"
            else:
                categorie = "Appel d'offres ouvert"
        else:
            categorie = "Appel d'offres"

    elif document_associe is not None:
        # Le champ ne contenait qu'un mot-clé de document administratif
        # (ex: "resultats_provisoires" seul), pas de procédure identifiable.
        categorie = None

    return {
        "categorie": categorie,
        "est_accelere": est_accelere,
        "document_associe": document_associe,
    }


# =====================================================================
# PARSING DES DATES
# =====================================================================
#
# Le champ "dates" du JSON est un dict de chaînes "JJ/MM/AAAA" (ou None),
# jamais converti en vraies dates -> aucune analyse temporelle possible
# (tendances par année, délais entre publication et dépouillement...).

CLES_DATES = [
    "publication",
    "limite_depot",
    "convocation",
    "ouverture_technique",
    "ouverture_financiere",
    "ouverture_plis",
    "depouillement",
    "deliberation_technique",
    "deliberation",
    "examen",
    "reexamen",
    "ano",
]


def parse_date_marche(dates_dict, cle):
    """
    Convertit une date brute "JJ/MM/AAAA" (ou None/absente) en objet
    pandas.Timestamp, ou pd.NaT si absente/invalide.
    """

    if not isinstance(dates_dict, dict):
        return pd.NaT

    valeur = dates_dict.get(cle)

    if not valeur:
        return pd.NaT

    return pd.to_datetime(valeur, format="%d/%m/%Y", errors="coerce")


def add_parsed_dates(df_markets):
    """
    Ajoute une colonne 'date_<cle>' (vraie date pandas) pour chaque clé
    de CLES_DATES, plus 'annee' (année de dépouillement, ou de
    publication si le dépouillement est absent) pour les analyses
    temporelles (tendances annuelles, saisonnalité...).
    """

    df = df_markets.copy()

    if "dates" not in df.columns:
        return df

    for cle in CLES_DATES:
        df[f"date_{cle}"] = df["dates"].apply(lambda d: parse_date_marche(d, cle))

    df["annee"] = df["date_depouillement"].dt.year
    df["annee"] = df["annee"].fillna(df["date_publication"].dt.year)

    return df


# =====================================================================
# DÉTECTION DE DOUBLONS SUR LES CHAMPS À VOCABULAIRE OUVERT (entite...)
# =====================================================================
#
# Contrairement à type_procedure (vocabulaire limité, règles fiables),
# 'entite' a un vocabulaire ouvert (des centaines d'administrations) où
# la fusion floue automatique est risquée : sur les données réelles du
# projet, "REGION DU CENTRE OUEST" et "REGION DU CENTRE-EST" obtiennent
# un score de similarité de 95% alors que ce sont deux régions
# DIFFÉRENTES. On génère donc un rapport de candidats à examiner par un
# humain, plutôt qu'une fusion automatique.

def generate_duplicate_candidates_report(values, threshold=90):
    """
    Compare toutes les paires de valeurs distinctes d'un champ (ex:
    'entite') et retourne les paires dont la similarité dépasse le
    seuil, pour une revue MANUELLE — aucune fusion n'est appliquée ici.

    Nécessite rapidfuzz. Retourne un DataFrame vide si absent.

    Retour : DataFrame [valeur_1, valeur_2, score], trié par score
    décroissant.
    """

    if not RAPIDFUZZ_AVAILABLE:
        return pd.DataFrame(columns=["valeur_1", "valeur_2", "score"])

    uniques = sorted(set(v for v in values if v))

    rows = []

    for i in range(len(uniques)):
        for j in range(i + 1, len(uniques)):

            score = fuzz.token_sort_ratio(
                normalize_key(uniques[i]) or "",
                normalize_key(uniques[j]) or "",
            )

            if score >= threshold:
                rows.append({
                    "valeur_1": uniques[i],
                    "valeur_2": uniques[j],
                    "score": score,
                })

    if not rows:
        return pd.DataFrame(columns=["valeur_1", "valeur_2", "score"])

    return pd.DataFrame(rows).sort_values("score", ascending=False)


def load_manual_corrections(path):
    """
    Charge un fichier JSON de corrections validées par un humain, au
    format {"valeur_source": "valeur_corrigee", ...}. Typiquement produit
    en relisant generate_duplicate_candidates_report() et en décidant,
    pour chaque paire, si c'est un doublon (à fusionner) ou non (à
    laisser tel quel).

    Si le fichier n'existe pas, retourne un dict vide (aucune correction
    appliquée) plutôt que de lever une erreur : ce mécanisme est optionnel.
    """

    if not os.path.exists(path):
        return {}

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def apply_manual_corrections(df, column, corrections):
    """
    Applique un dict de corrections {valeur_source: valeur_corrigee} sur
    une colonne d'un DataFrame. Les valeurs absentes du dict restent
    inchangées.
    """

    if not corrections or column not in df.columns:
        return df

    df = df.copy()
    df[column] = df[column].replace(corrections)

    return df


class DonneesInvalidesError(Exception):
    """Levée quand le fichier JSON existe mais n'a pas la structure ATHENA attendue."""
    pass


def load_json(path):
    """
    Charge le fichier JSON source, avec des messages d'erreur explicites
    plutôt que de laisser remonter une exception brute peu compréhensible
    à l'utilisateur final de l'app Streamlit.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Fichier introuvable : {path}. Vérifiez le chemin (variable "
            f"d'environnement ATHENA_DATA_PATH) ou que le fichier a bien "
            f"été déposé à cet endroit."
        )

    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise DonneesInvalidesError(
                f"Le fichier {path} n'est pas un JSON valide "
                f"(erreur ligne {e.lineno}, colonne {e.colno} : {e.msg})."
            ) from e

    if not isinstance(data, dict):
        raise DonneesInvalidesError(
            f"Structure inattendue dans {path} : un objet JSON (dict) est "
            f"attendu à la racine, reçu {type(data).__name__}."
        )

    if "marches" not in data:
        raise DonneesInvalidesError(
            f"Le fichier {path} ne contient pas la clé 'marches' attendue "
            f"à la racine. Clés trouvées : {list(data.keys())}"
        )

    if not isinstance(data["marches"], list):
        raise DonneesInvalidesError(
            f"'marches' doit être une liste, reçu {type(data['marches']).__name__}."
        )

    return data


def extract_markets(data):

    return data.get("marches", [])


def flatten_markets(data):

    rows = []

    for marche in extract_markets(data):

        rows.append({
            "id_marche": marche.get("id"),
            "document_source": marche.get("document_source"),
            "type_marche": marche.get("type_marche"),
            "entite": marche.get("entite"),
            "reference": marche.get("reference"),
            "objet": marche.get("objet"),
            "type_procedure": marche.get("type_procedure"),
            "type_procedure_normalise": normalize_type_procedure(
                marche.get("type_procedure")
            )["categorie"],
            "financement": marche.get("financement"),
            "methode_selection": marche.get("methode_selection"),
            "nombre_plis": marche.get("nombre_plis"),
            "dates": marche.get("dates"),
            "budget_previsionnel": marche.get("budget_previsionnel"),
            "nombre_lots": len(marche.get("lots", [])),
            "champs_bruts": marche.get("champs_bruts")
        })

    return pd.DataFrame(rows)


def extract_submissions(data):

    rows = []

    for marche in extract_markets(data):

        for lot in marche.get("lots", []):

            attributaire = lot.get("attributaire")

            attributaire_nom = None

            if attributaire:
                attributaire_nom = attributaire.get("nom")

            for soumissionnaire in lot.get(
                "soumissionnaires", []
            ):

                montants = soumissionnaire.get(
                    "montants", {}
                ) or {}

                notes = soumissionnaire.get(
                    "notes", {}
                ) or {}

                rows.append({

                    "id_marche":
                        marche.get("id"),

                    "reference":
                        marche.get("reference"),

                    "entite":
                        marche.get("entite"),

                    "objet":
                        marche.get("objet"),

                    "type_procedure":
                        marche.get("type_procedure"),

                    "document_source":
                        marche.get("document_source"),

                    "numero_lot":
                        lot.get("nom_lot"),

                    "entreprise":
                        soumissionnaire.get("nom"),

                    "entreprise_normalisee":
                        normalize_company_name(
                            soumissionnaire.get("nom")
                        ),

                    "rang":
                        soumissionnaire.get("rang"),

                    "rang_brut":
                        soumissionnaire.get("rang_brut"),

                    "statut":
                        soumissionnaire.get("statut"),

                    "statut_normalise":
                        normalize_statut(
                            soumissionnaire.get("statut")
                        ),

                    "est_attributaire":
                        soumissionnaire.get(
                            "est_attributaire",
                            False
                        ),

                    "observation":
                        soumissionnaire.get(
                            "observation"
                        ),

                    "attributaire_lot":
                        attributaire_nom,

                    "montants":
                        montants,

                    "notes":
                        notes,

                    "champs_bruts":
                        soumissionnaire.get(
                            "champs_bruts",
                            {}
                        )
                })

    return pd.DataFrame(rows)


def extract_winners(data):

    rows = []

    for marche in extract_markets(data):

        for lot in marche.get("lots", []):

            attr = lot.get("attributaire")

            if not attr:
                continue

            rows.append({

                "id_marche":
                    marche.get("id"),

                "reference":
                    marche.get("reference"),

                "entite":
                    marche.get("entite"),

                "objet":
                    marche.get("objet"),

                "numero_lot":
                    lot.get("nom_lot"),

                "entreprise":
                    attr.get("nom"),

                "entreprise_normalisee":
                    normalize_company_name(
                        attr.get("nom")
                    ),

                "montants":
                    attr.get("montants", {}),

                "observation":
                    attr.get("observation"),

                "delai_execution":
                    attr.get("delai_execution")
            })

    return pd.DataFrame(rows)


def extract_company_history(data):

    df_sub = extract_submissions(data)

    df_win = extract_winners(data)

    return df_sub, df_win


def load_and_prepare_data(path, corrections_path=None):
    """
    Point d'entrée unique recommandé : charge le JSON, extrait les trois
    tables, applique l'harmonisation des champs catégoriels et le
    parsing des dates en une seule fois, pour ne jamais oublier ces
    étapes lors d'un nouvel import (voir ui/pages/import_data.py, qui
    doit aussi l'utiliser).

    Si `corrections_path` est fourni et pointe vers un fichier JSON
    existant ({"valeur_source": "valeur_corrigee"}), les corrections
    manuelles sur 'entite' y sont appliquées (voir
    generate_duplicate_candidates_report / load_manual_corrections).
    Sans ce fichier, aucune fusion supplémentaire n'est appliquée.
    """

    data = load_json(path)

    df_markets = flatten_markets(data)
    df_submissions = extract_submissions(data)
    df_winners = extract_winners(data)

    df_markets, df_submissions, df_winners = harmonize_categorical_fields(
        df_markets, df_submissions, df_winners
    )

    if corrections_path:
        corrections = load_manual_corrections(corrections_path)
        if corrections:
            df_markets = apply_manual_corrections(df_markets, "entite", corrections)
            df_submissions = apply_manual_corrections(df_submissions, "entite", corrections)
            df_winners = apply_manual_corrections(df_winners, "entite", corrections)

    df_markets = add_parsed_dates(df_markets)

    return data, df_markets, df_submissions, df_winners
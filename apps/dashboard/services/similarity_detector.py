"""
Détection d'anomalies par calcul (statistiques + collusion), indépendante du LLM.
Le LLM sert seulement à rédiger un texte, pas à décider si c'est anormal.
"""
import logging
import statistics
from ..models import Marche, Soumission

logger = logging.getLogger(__name__)

SEUIL_ECART_PRIX = 0.35
SEUIL_COLLUSION_ECART_TYPE = 0.03
SEUIL_MIN_SOUMISSIONNAIRES_COLLUSION = 3


def _norm_entite(e: str) -> str:
    """« PÉDIATRIQUE » = « PEDIATRIQUE », tirets/apostrophes/espaces ignorés."""
    import re
    import unicodedata
    t = unicodedata.normalize('NFKD', str(e or '')).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z0-9]+', ' ', t).strip()


def _autres_marches_meme_entite(marche: Marche) -> list:
    cible = _norm_entite(marche.entite)
    if not cible:
        return []
    return [mid for mid, ent in Marche.objects.exclude(id=marche.id).values_list('id', 'entite')
            if _norm_entite(ent) == cible]


def _famille_procedure(p: str) -> str:
    """Regroupe les libellés d'une même procédure : « Demande de prix »,
    « Demande de prix à commandes », « Avis de demande de prix (Rectificatif) »…"""
    import unicodedata
    t = unicodedata.normalize('NFKD', str(p or '')).encode('ascii', 'ignore').decode().lower()
    for famille in ('manifestation', 'cotation', 'demande de prix', 'appel d\'offres restreint',
                    'appel d\'offres', 'demande de propositions', 'entente directe', 'gre a gre'):
        if famille in t:
            return famille
    return t.strip()


def _montants_comparables(marche: Marche):
    """Montants des attributaires des marchés passés de la même entité, de préférence avec
    la même famille de procédure ; à défaut, tous les marchés de l'entité."""
    qs = list(Soumission.objects.filter(
        est_attributaire=True,
        lot__marche_id__in=_autres_marches_meme_entite(marche),
    ).select_related('lot__marche'))
    famille = _famille_procedure(marche.type_procedure)
    meme_famille = [s.montant_moyen for s in qs
                    if s.montant_moyen and _famille_procedure(s.lot.marche.type_procedure) == famille]
    if len(meme_famille) >= 3:
        return meme_famille
    return [s.montant_moyen for s in qs if s.montant_moyen]


def _detect_anomalies_statistiques(marche: Marche) -> list:
    anomalies = []
    historique = _montants_comparables(marche)
    if len(historique) < 3:
        return anomalies

    mediane = statistics.median(historique)
    for lot in marche.lots.all():
        soumissions = list(lot.soumissions.all())
        # On compare le prix retenu (celui que l'administration paiera) ; à défaut, toutes les offres
        retenues = [s for s in soumissions if s.est_attributaire] or soumissions
        for s in retenues:
            m = s.montant_moyen
            if not m or mediane == 0:
                continue
            ecart = (m - mediane) / mediane
            if abs(ecart) >= SEUIL_ECART_PRIX:
                sens = "supérieur" if ecart > 0 else "inférieur"
                anomalies.append({
                    'type': 'statistique',
                    'gravite': 'elevee' if abs(ecart) >= 0.6 else 'moyenne',
                    'description': (
                        f"[{_court(lot.nom_lot)}] Montant de {s.nom} ({_fcfa(m)}) {sens} de "
                        f"{abs(ecart)*100:.0f}\u00a0% à la médiane des marchés comparables "
                        f"({_fcfa(mediane)}, {len(historique)} marchés comparables en base)."
                    ),
                })
    return anomalies


def _fcfa(v) -> str:
    """13200000 -> « 13 200 000 F CFA » (espace insécable entre les milliers)."""
    return f"{v:,.0f}".replace(",", "\u202f") + "\u00a0F\u00a0CFA"


def _pct1(x) -> str:
    """0.0123 -> « 1,2 % »."""
    return f"{x * 100:.1f}".replace(".", ",") + "\u00a0%"


def _rccm_complet(v):
    """RCCM comparable seulement s'il est complet. « BF OUA 01 2022 B13 » (ville, année, catégorie)
    est commun à des centaines d'entreprises : il manque le numéro d'ordre (souvent coupé en deux
    dans les tableaux PDF). On exige au moins 3 chiffres après la lettre de catégorie."""
    import re
    t = re.sub(r"[\s.\-/]", "", str(v or "")).upper()
    m = re.search(r"(19|20)\d{2}([A-Z])(\d*)$", t)
    if not m or len(m.group(3)) < 3:
        return None
    return t


def _court(nom_lot) -> str:
    """« Lot 1 : Acquisition de… » -> « Lot 1 » dans les messages."""
    return str(nom_lot or 'Lot').split(':')[0].split('\n')[0].strip() or 'Lot'


def _valeurs_identifiant(s, champ) -> list:
    """Valeurs comparables d'un identifiant : numéros de téléphone ramenés à 8 chiffres
    (un même champ peut en contenir plusieurs), IFU sans espaces ni points."""
    from .ingestion_service import _nettoyer_telephone, _nettoyer_ifu
    v = getattr(s, champ)
    if not v:
        return []
    if champ == 'telephone':
        t = _nettoyer_telephone(v)
        return t.split(' / ') if t else []
    if champ == 'ifu':
        t = _nettoyer_ifu(v)
        return [t] if t else []
    if champ == 'rccm':
        t = _rccm_complet(v)
        return [t] if t else []
    return [str(v).strip()]


def _detect_identifiants_partages(marche: Marche) -> list:
    anomalies = []
    libelles = {'ifu': 'IFU', 'rccm': 'RCCM', 'telephone': 'numéro de téléphone', 'representant': 'représentant'}
    for lot in marche.lots.all():
        soumissions = list(lot.soumissions.all())
        # Un seul signalement par groupe d'entreprises, qui liste tous les identifiants partagés
        groupes = {}
        for champ in ['ifu', 'rccm', 'telephone', 'representant']:
            valeurs = {}
            for s in soumissions:
                for v in _valeurs_identifiant(s, champ):
                    valeurs.setdefault(v, set()).add(s.nom)
            for v, noms in valeurs.items():
                if len(noms) > 1:
                    groupes.setdefault(frozenset(noms), []).append(f"le même {libelles[champ]} ({v})")
        for noms, partages in groupes.items():
            anomalies.append({
                'type': 'collusion', 'gravite': 'elevee',
                'description': (
                    f"[{_court(lot.nom_lot)}] {', '.join(sorted(noms))} partagent {' et '.join(partages)} "
                    f"— possible société-écran ou entente."
                ),
            })

        for s in soumissions:
            for champ in ['ifu', 'rccm', 'telephone']:
                for v in _valeurs_identifiant(s, champ):
                    filtre = {f'{champ}__contains': v} if champ == 'telephone' else {f'{champ}__iexact': v}
                    autres = set(
                        Soumission.objects.filter(**filtre)
                        .exclude(lot__marche_id=marche.id).exclude(nom__iexact=s.nom)
                        .values_list('nom', flat=True)
                    )
                    if autres:
                        anomalies.append({
                            'type': 'collusion', 'gravite': 'moyenne',
                            'description': (
                                f"{s.nom} partage son {libelles[champ]} ({v}) avec {', '.join(sorted(autres))}, "
                                f"vu(s) dans d'autres marchés en base."
                            ),
                        })
    return anomalies


def _detect_cover_bidding(marche: Marche) -> list:
    anomalies = []
    for lot in marche.lots.all():
        montants = sorted(s.montant_moyen for s in lot.soumissions.all() if s.montant_moyen)
        if len(montants) < SEUIL_MIN_SOUMISSIONNAIRES_COLLUSION:
            continue
        ratios = [montants[i+1]/montants[i] for i in range(len(montants)-1) if montants[i] > 0]
        if len(ratios) < 2:
            continue
        ecart_type = statistics.pstdev(ratios)
        if ecart_type <= SEUIL_COLLUSION_ECART_TYPE:
            anomalies.append({
                'type': 'collusion', 'gravite': 'moyenne',
                'description': (
                    f"[{_court(lot.nom_lot)}] Les {len(montants)} offres progressent avec un écart "
                    f"quasi constant (variabilité {_pct1(ecart_type)}) — schéma typique "
                    f"d'offres de couverture concertées."
                ),
            })
    return anomalies


def _detect_rotation_attributaires(marche: Marche) -> list:
    anomalies = []
    autres = _autres_marches_meme_entite(marche)
    total = len(autres)
    if total < 3:
        return anomalies

    attributaires = Soumission.objects.filter(
        est_attributaire=True, lot__marche_id__in=autres
    ).values_list('nom', flat=True)

    compte = {}
    for nom in attributaires:
        compte[nom] = compte.get(nom, 0) + 1

    deja_signales = set()
    for lot in marche.lots.all():
        for s in lot.soumissions.filter(est_attributaire=True):
            if s.nom in deja_signales:
                continue  # même entreprise attributaire de plusieurs lots : une seule alerte
            deja_signales.add(s.nom)
            nb = compte.get(s.nom, 0)
            taux = nb / total
            if taux >= 0.5 and total >= 4:
                anomalies.append({
                    'type': 'collusion', 'gravite': 'moyenne',
                    'description': (
                        f"{s.nom} a déjà remporté {nb} des {total} marchés antérieurs de "
                        f"{marche.entite} en base ({taux*100:.0f}%) — concentration à surveiller."
                    ),
                })
    return anomalies


def _norm_nom(n: str) -> str:
    """Nom d'entreprise comparable : sans accents, ponctuation, forme juridique ni sigle entre parenthèses."""
    import re
    import unicodedata
    t = unicodedata.normalize('NFKD', str(n or '')).encode('ascii', 'ignore').decode().lower()
    t = re.sub(r'\([^)]*\)', ' ', t)
    t = re.sub(r'\b(sarl|sa|sas|sarlu|suarl|ets|etablissements?|entreprise|ste|societe)\b', ' ', t)
    return re.sub(r'[^a-z0-9]+', ' ', t).strip()


def _detect_meme_attributaire_plusieurs_lots(marche: Marche) -> list:
    """Une même entreprise attributaire de plusieurs lots du même marché."""
    lots_par_nom, noms = {}, {}
    for lot in marche.lots.all():
        for s in lot.soumissions.filter(est_attributaire=True):
            cle = _norm_nom(s.nom)
            if cle:
                lots_par_nom.setdefault(cle, set()).add(_court(lot.nom_lot))
                noms.setdefault(cle, s.nom)
    nb_lots = marche.lots.count()
    anomalies = []
    for cle, lots in lots_par_nom.items():
        if len(lots) >= 2:
            tous = " (tous les lots)" if len(lots) == nb_lots else ""
            anomalies.append({
                'type': 'collusion', 'gravite': 'moyenne',
                'description': (
                    f"{noms[cle]} est attributaire de {len(lots)} lots{tous} : {', '.join(sorted(lots))}. "
                    f"À vérifier : capacité à exécuter l'ensemble et réalité de la concurrence sur chaque lot."
                ),
            })
    return anomalies


def _detect_identite_incoherente(marche: Marche) -> list:
    """Une même entreprise qui présente des IFU (ou RCCM) différents d'un lot à l'autre."""
    from .ingestion_service import _nettoyer_ifu
    par_nom = {}
    for lot in marche.lots.all():
        for s in lot.soumissions.all():
            cle = _norm_nom(s.nom)
            if cle:
                par_nom.setdefault(cle, []).append((lot.nom_lot, s))
    anomalies = []
    for cle, lignes in par_nom.items():
        for champ, libelle in (('ifu', 'IFU'), ('rccm', 'RCCM')):
            valeurs = {}
            for nom_lot, s in lignes:
                v = _nettoyer_ifu(s.ifu) if champ == 'ifu' else _rccm_complet(s.rccm)
                if v:
                    valeurs.setdefault(v, []).append(nom_lot)
            if len(valeurs) >= 2:
                detail = " ; ".join(f"{v} ({', '.join(_court(x) for x in l)})" for v, l in valeurs.items())
                anomalies.append({
                    'type': 'collusion', 'gravite': 'elevee' if champ == 'ifu' else 'moyenne',
                    'description': (
                        f"{lignes[0][1].nom} présente des {libelle} différents selon les lots : {detail}. "
                        f"Un {libelle} est unique par entreprise : erreur de saisie ou fausse identité possible."
                    ),
                })
    return anomalies


def detect_similarity_anomalies(marche: Marche) -> dict:
    anomalies = (
        _detect_anomalies_statistiques(marche)
        + _detect_identifiants_partages(marche)
        + _detect_cover_bidding(marche)
        + _detect_rotation_attributaires(marche)
        + _detect_meme_attributaire_plusieurs_lots(marche)
        + _detect_identite_incoherente(marche)
    )

    penalites = {'faible': 5, 'moyenne': 15, 'elevee': 30}
    score = max(0, 100 - sum(penalites.get(a['gravite'], 10) for a in anomalies))

    return {
        'score': score,
        'anomalies': [a['description'] for a in anomalies],
        'anomalies_detail': [{'description': a['description'], 'gravite': a['gravite'], 'type': a['type']} for a in anomalies],
        'nb_anomalies': len(anomalies),
        'resume': (
            f"{len(anomalies)} anomalie(s) potentielle(s) détectée(s) par comparaison avec l'historique "
            f"en base." if anomalies else
            "Aucune anomalie de similarité, collusion ou concentration détectée par rapport à l'historique en base."
        ),
    }
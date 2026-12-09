"""
Views DAD-SCORE — 3 pages : dashboard (visualisation), détection d'anomalies (upload + RAG + similarité), chat.

Les analyses lourdes (détection d'anomalie, conformité) sont exécutées dans
un thread séparé et suivies via le modèle AnalysisTask : la page rend la
main immédiatement, l'utilisateur peut naviguer ailleurs, et le résultat
apparaît dès qu'il est prêt (polling JS sur /tache/<id>/statut/).
"""
from django.shortcuts import render, redirect, get_object_or_404
from django.urls import reverse
from django.contrib.auth.decorators import login_required
from django.core.files.storage import FileSystemStorage
from django.contrib import messages
from django.utils import timezone
from django.db.models import Count
from django.http import HttpResponse, JsonResponse
import logging
import csv
import json
import re
import threading
from django.views.decorators.clickjacking import xframe_options_sameorigin
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from types import SimpleNamespace

from .models import Document, Marche, Conversation, AnalysisTask
from .services.ollama_service import ollama_service
from .services.document_processor import document_processor
from .services.extraction_service import extract_structured_data
from .services.ingestion_service import ingest_marche
from .services import anomaly_detector, similarity_detector
from .services.excel_export_service import build_excel_report
from .services.similar_marches_service import find_similar_marches
from .services import conformity_checker

logger = logging.getLogger(__name__)


# Tâches dont le thread tourne dans CE processus. Une tâche EN_COURS absente
# de cet ensemble est orpheline (thread tué par un redémarrage du serveur).
_TACHES_ACTIVES = set()
_TACHES_LOCK = threading.Lock()


def _lancer_tache(target, tache_id):
    def _run():
        try:
            target(tache_id)
        finally:
            with _TACHES_LOCK:
                _TACHES_ACTIVES.discard(str(tache_id))
    with _TACHES_LOCK:
        _TACHES_ACTIVES.add(str(tache_id))
    threading.Thread(target=_run, daemon=True).start()


def _avec_connexion_db_fermee(fn, *args, **kwargs):
    """Exécute fn dans un thread annexe puis libère sa connexion DB."""
    from django.db import connection
    try:
        return fn(*args, **kwargs)
    finally:
        connection.close()


def _nettoyer_taches_orphelines(user):
    """Passe en ERREUR les tâches EN_COURS dont le thread n'existe plus."""
    with _TACHES_LOCK:
        actives = set(_TACHES_ACTIVES)
    for t in AnalysisTask.objects.filter(user=user, statut='EN_COURS'):
        if str(t.id) not in actives:
            t.statut = 'ERREUR'
            t.erreur = "Analyse interrompue (le serveur a redémarré). Veuillez relancer l'analyse."
            t.date_fin = timezone.now()
            t.save()


def _uuid_valide(valeur):
    import uuid
    try:
        uuid.UUID(str(valeur))
        return True
    except (TypeError, ValueError):
        return False


@login_required
def accueil_view(request):
    from datetime import timedelta
    from collections import Counter

    maintenant = timezone.localtime()
    heure = maintenant.hour
    salutation = 'Bonjour' if 5 <= heure < 13 else ('Bon après-midi' if heure < 18 else 'Bonsoir')

    analyses = Marche.objects.exclude(dernier_score_anomalie__isnull=True)
    scores = list(analyses.values_list('dernier_score_anomalie', flat=True))
    nb = len(scores)
    nb_faible = sum(1 for s in scores if s >= 70)
    nb_moyen = sum(1 for s in scores if 40 <= s < 70)
    nb_eleve = nb - nb_faible - nb_moyen

    def pct(x):
        return round(x / nb * 100, 2) if nb else 0

    # Activité des 14 derniers jours (toutes les analyses terminées)
    debut = (maintenant - timedelta(days=13)).replace(hour=0, minute=0, second=0, microsecond=0)
    taches = AnalysisTask.objects.filter(statut='TERMINE', date_creation__gte=debut)
    par_jour = Counter(timezone.localtime(t).date() for t in taches.values_list('date_creation', flat=True))
    jours_fr = ['lun', 'mar', 'mer', 'jeu', 'ven', 'sam', 'dim']
    activite = []
    for i in range(14):
        jour = (debut + timedelta(days=i)).date()
        activite.append({
            'jour': jour,
            'court': jours_fr[jour.weekday()],
            'nombre': par_jour.get(jour, 0),
            'aujourdhui': jour == maintenant.date(),
        })
    max_jour = max([j['nombre'] for j in activite] + [1])
    for j in activite:
        j['hauteur'] = '%.2f' % (j['nombre'] / max_jour * 100)
    semaine = sum(j['nombre'] for j in activite[7:])
    semaine_precedente = sum(j['nombre'] for j in activite[:7])

    # Entité la plus signalée
    par_entite = Counter()
    for entite, anomalies in analyses.values_list('entite', 'dernieres_anomalies'):
        if anomalies:
            par_entite[entite or 'Entité non renseignée'] += len(anomalies)
    entite_signalee = par_entite.most_common(1)[0] if par_entite else None

    en_cours = AnalysisTask.objects.filter(user=request.user, statut='EN_COURS').order_by('-date_creation')

    context = {
        'page_title': 'Accueil',
        'active_page': 'accueil',
        'salutation': salutation,
        'aujourdhui': maintenant,
        'total_marches': Marche.objects.count(),
        'marches_analyses': nb,
        'conversations': Conversation.objects.filter(user=request.user).count(),
        'risque': {
            'faible': nb_faible, 'moyen': nb_moyen, 'eleve': nb_eleve,
            'pct_faible': '%.2f' % pct(nb_faible), 'pct_moyen': '%.2f' % pct(nb_moyen),
            'pct_eleve': '%.2f' % pct(nb_eleve),
        },
        'activite': activite,
        'analyses_semaine': semaine,
        'ecart_semaine': semaine - semaine_precedente,
        'entite_signalee': entite_signalee,
        'taches_en_cours': en_cours,
    }
    return render(request, 'dashboard/accueil.html', context)


_TYPES_HISTORIQUE = [
    ('', 'Toutes les analyses'),
    ('ANOMALIE', "Détection d'anomalies"),
    ('CONFORMITE', 'Conformité'),
]
_STATUTS_HISTORIQUE = [
    ('', 'Tous les statuts'),
    ('TERMINE', 'Terminée'),
    ('EN_COURS', 'En cours'),
    ('ERREUR', 'En erreur'),
]


@login_required
def historique_view(request):
    from django.core.paginator import Paginator
    from django.db.models import Q

    _nettoyer_taches_orphelines(request.user)
    f = {
        'type': request.GET.get('type', ''),
        'statut': request.GET.get('statut', ''),
        'q': request.GET.get('q', '').strip(),
    }
    taches = AnalysisTask.objects.filter(user=request.user).select_related('marche').order_by('-date_creation')
    total = taches.count()
    if f['type'] in dict(_TYPES_HISTORIQUE) and f['type']:
        taches = taches.filter(type_tache=f['type'])
    if f['statut'] in dict(_STATUTS_HISTORIQUE) and f['statut']:
        taches = taches.filter(statut=f['statut'])
    if f['q']:
        taches = taches.filter(
            Q(nom_fichier__icontains=f['q']) | Q(marche__reference__icontains=f['q']) | Q(marche__entite__icontains=f['q'])
        )

    page = Paginator(taches, 20).get_page(request.GET.get('page'))
    for t in page:
        t.score = None
        t.nb_points = 0
        t.niveau = ''
        if t.statut == 'TERMINE':
            res = t.resultat or {}
            if t.type_tache == 'ANOMALIE':
                t.score = res.get('score')
                if t.score is None and t.marche:
                    t.score = t.marche.dernier_score_anomalie
                t.niveau = _niveau_risque(t.score)
                t.nb_points = len(_preparer_affichage_resultat(res).get('anomalies_detail') or [])
            else:
                t.nb_points = len(conformity_checker.nettoyer_resultat(res).get('anomalies') or [])

    params = request.GET.copy()
    params.pop('page', None)
    context = {
        'page_title': 'Historique',
        'active_page': 'historique',
        'page_obj': page,
        'filtres': f,
        'nb_filtres_actifs': sum(1 for v in f.values() if v),
        'choix_types': _TYPES_HISTORIQUE,
        'choix_statuts': _STATUTS_HISTORIQUE,
        'total': total,
        'query_sans_page': params.urlencode(),
    }
    return render(request, 'dashboard/historique.html', context)


# Filtres du tableau de bord
_PERIODES = [
    ('', 'Toute la période'),
    ('7', '7 derniers jours'),
    ('30', '30 derniers jours'),
    ('90', '3 derniers mois'),
    ('365', '12 derniers mois'),
]
_RISQUES = [
    ('', 'Tous les niveaux'),
    ('faible', 'Faible risque'),
    ('moyen', 'À vérifier'),
    ('eleve', 'Risque élevé'),
]
_LIBELLES_TYPES_ANOMALIES = {
    'collusion': 'Collusion / entente',
    'statistique': 'Montant atypique',
    'rag': 'Analyse IA',
    'ia': 'Analyse IA',
}


# Catégories d'anomalies, reconnues d'après l'intitulé et la description.
# L'ordre compte : la première catégorie qui correspond l'emporte.
_CATEGORIES_ANOMALIES = [
    ('IFU ou RCCM différents pour une même entreprise', ('ifu différents', 'ifus différents', 'rccm différents', 'deux ifu', 'deux rccm', 'ifu distinct', 'ifu différent', 'fausse identité')),
    ('Même attributaire sur plusieurs lots', ('attributaire de 2 lots', 'attributaire de 3 lots', 'attributaire de plusieurs lots', 'deux lots', 'les 2 lots', 'tous les lots', 'plusieurs lots', 'des deux lots')),
    ('Identifiants partagés (IFU, RCCM, téléphone)', ('identifiant', ' ifu', 'rccm', 'téléphone', 'telephone', 'société-écran', 'societe-ecran', 'même adresse', 'meme adresse', 'partagent', 'partage son')),
    ('Offres de couverture', ('couverture', 'écart quasi constant', 'ecart quasi constant', 'offres progressent', 'complaisance')),
    ('Rotation / concentration des attributaires', ('rotation', 'concentration', 'remporte', 'remporté', 'déjà remporté', 'attributaire récurrent', 'même attributaire', 'meme attributaire')),
    ('Découpage des marchés', ('découpage', 'decoupage', 'fractionn', 'saucissonn', 'scindé', 'scinde')),
    ('Soumissionnaire unique / peu de concurrence', ('seul soumissionnaire', 'offre unique', 'un seul', 'une seule offre', 'peu de concurren', 'faible concurrence', 'absence de concurrence')),
    ('Entente / collusion', ('entente', 'collusion', 'concert')),
    ('Montant atypique', ('médiane', 'mediane', 'atypique', 'anormalement', 'surévalu', 'sureval', 'sous-évalu', 'écart de prix', 'prix', 'montant')),
    ('Garanties', ('garantie', 'caution')),
    ('Délais', ('délai', 'delai', 'date limite', 'jours')),
    ('Seuils et procédure', ('seuil', 'procédure', 'procedure', 'mode de passation', 'gré à gré', 'entente directe')),
    ('Document incomplet', ('incomplet', 'tronqu', 'manquant', 'illisible', 'non renseign')),
]


# Natures non affichées dans le graphique « Anomalies relevées par nature »
_NATURES_MASQUEES = ('Document incomplet', 'Délais', 'Découpage des marchés')

_EXPLICATIONS_ANOMALIES = {
    'IFU ou RCCM différents pour une même entreprise': "La même entreprise donne un IFU ou un RCCM différent d'un lot à l'autre. Ces numéros sont uniques : erreur de saisie, ou identité empruntée à une autre société.",
    'Même attributaire sur plusieurs lots': "Une seule entreprise remporte plusieurs lots du même marché : à vérifier sa capacité à tout exécuter et la réalité de la concurrence sur chaque lot.",
    'Identifiants partagés (IFU, RCCM, téléphone)': "Plusieurs entreprises ont le même IFU, RCCM ou numéro de téléphone : elles appartiennent peut-être à la même personne et la concurrence serait fictive.",
    'Offres de couverture': "Les offres perdantes sont échelonnées avec un écart presque régulier : elles semblent déposées pour la forme, afin de laisser gagner une entreprise choisie à l'avance.",
    'Rotation / concentration des attributaires': "La même entreprise remporte la moitié ou plus des marchés d'une entité, ou les entreprises gagnent chacune à leur tour : partage possible des marchés.",
    'Découpage des marchés': "Un même besoin est divisé en plusieurs petits marchés, souvent pour rester sous les seuils et éviter une procédure plus ouverte.",
    'Soumissionnaire unique / peu de concurrence': "Une seule offre ou très peu d'offres reçues : le prix n'a pas été mis en concurrence.",
    'Entente / collusion': "Signes d'accord entre soumissionnaires relevés par l'analyse, sans entrer dans une catégorie plus précise.",
    'Montant atypique': "Le montant d'une offre s'écarte d'au moins 35 % de la médiane des marchés comparables en base : surfacturation ou offre anormalement basse.",
    'Garanties': "Garantie de soumission ou de bonne exécution absente, ou hors des taux fixés par la réglementation.",
    'Délais': "Délai de publication, de dépôt ou de validité des offres non conforme ou incohérent.",
    'Seuils et procédure': "Mode de passation qui ne correspond pas au montant du marché (seuils réglementaires).",
    'Document incomplet': "Le document analysé est partiel (plis annoncés absents, texte coupé) : ce n'est pas une fraude, mais le résultat est à confirmer avec le document complet.",
    'Autres anomalies': "Points relevés par l'analyse qui n'entrent dans aucune des natures ci-dessus. Le détail est visible sur la page de résultat de chaque analyse.",
}


def _categorie_anomalie(a):
    if not isinstance(a, dict):
        return 'Autres anomalies'
    texte = ' ' + f"{a.get('titre') or ''} {a.get('description') or ''}".lower()
    for nom, mots in _CATEGORIES_ANOMALIES:
        if any(m in texte for m in mots):
            return nom
    t = str(a.get('type') or '').lower()
    if t == 'collusion':
        return 'Entente / collusion'
    if t == 'statistique':
        return 'Montant atypique'
    return 'Autres anomalies'


def _niveau_risque(score):
    if score is None:
        return ''
    return 'faible' if score >= 70 else ('moyen' if score >= 40 else 'eleve')


@login_required
def dashboard_view(request):
    from datetime import timedelta
    from collections import Counter

    tous = Marche.objects.all()
    analyses = tous.exclude(dernier_score_anomalie__isnull=True)

    # --- Filtres (paramètres GET) ---
    f = {
        'periode': request.GET.get('periode', ''),
        'entite': request.GET.get('entite', ''),
        'procedure': request.GET.get('procedure', ''),
        'risque': request.GET.get('risque', ''),
        'q': request.GET.get('q', '').strip(),
    }
    filtres = analyses
    if f['periode'] in {p for p, _ in _PERIODES if p}:
        filtres = filtres.filter(derniere_analyse_date__gte=timezone.now() - timedelta(days=int(f['periode'])))
    if f['entite']:
        filtres = filtres.filter(entite=f['entite'])
    if f['procedure']:
        filtres = filtres.filter(type_procedure=f['procedure'])
    if f['risque'] == 'faible':
        filtres = filtres.filter(dernier_score_anomalie__gte=70)
    elif f['risque'] == 'moyen':
        filtres = filtres.filter(dernier_score_anomalie__gte=40, dernier_score_anomalie__lt=70)
    elif f['risque'] == 'eleve':
        filtres = filtres.filter(dernier_score_anomalie__lt=40)
    if f['q']:
        from django.db.models import Q
        filtres = filtres.filter(Q(reference__icontains=f['q']) | Q(objet__icontains=f['q']) | Q(entite__icontains=f['q']))
    filtres = filtres.order_by('-derniere_analyse_date')
    nb_filtres_actifs = sum(1 for v in f.values() if v)

    liste = list(filtres)
    scores = [m.dernier_score_anomalie for m in liste]
    nb = len(liste)
    total_anomalies = sum(len(m.dernieres_anomalies or []) for m in liste)
    score_moyen = sum(scores) / nb if nb else 0
    nb_bon = sum(1 for s in scores if s >= 70)
    nb_moyen = sum(1 for s in scores if 40 <= s < 70)
    nb_faible = sum(1 for s in scores if s < 40)

    def pct(x):
        return (x / nb * 100) if nb else 0

    # Scores des 15 dernières analyses (ordre chronologique)
    recentes = [m for m in liste if m.derniere_analyse_date][:15][::-1]
    chart_labels = [(m.reference or 'Sans référence')[:28] for m in recentes]
    chart_dates = [m.derniere_analyse_date.strftime('%d/%m/%Y') for m in recentes]
    chart_scores = [round(float(m.dernier_score_anomalie), 1) for m in recentes]

    # Entités les plus signalées et types d'anomalies
    par_entite = Counter()
    par_type = Counter()
    for m in liste:
        anomalies = m.dernieres_anomalies or []
        if anomalies:
            par_entite[m.entite or 'Entité non renseignée'] += len(anomalies)
        for a in anomalies:
            par_type[_categorie_anomalie(a)] += 1
    top_entites = par_entite.most_common(6)
    for cache in _NATURES_MASQUEES:
        par_type.pop(cache, None)
    par_type = Counter(dict(par_type.most_common(9)))
    max_entite = top_entites[0][1] if top_entites else 1
    types_anomalies = par_type.most_common()
    max_type = types_anomalies[0][1] if types_anomalies else 1

    for m in liste[:25]:
        m.niveau = _niveau_risque(m.dernier_score_anomalie)

    # --- Graphiques supplémentaires (tous suivent les filtres) ---
    from .models import Soumission

    # Gravité des anomalies
    par_gravite = Counter()
    for m in liste:
        for a in (m.dernieres_anomalies or []):
            g = str(a.get('gravite') or 'moyenne').lower().replace('é', 'e') if isinstance(a, dict) else 'moyenne'
            par_gravite[g if g in ('elevee', 'moyenne', 'faible') else 'moyenne'] += 1
    max_grav = max(par_gravite.values()) if par_gravite else 1
    gravites = [
        (cle, lib, par_gravite.get(cle, 0), par_gravite.get(cle, 0) / max_grav * 100)
        for cle, lib in (('elevee', 'Élevée'), ('moyenne', 'Moyenne'), ('faible', 'Faible'))
    ]

    # Répartition des scores par tranche de 10 points
    tranches = [0] * 10
    for sc in scores:
        tranches[min(int(sc // 10), 9)] += 1

    # Activité : analyses réalisées (détection et conformité), par mois ou par semaine
    taches_periode = AnalysisTask.objects.filter(statut='TERMINE')
    if f['periode'] in {p for p, _ in _PERIODES if p}:
        taches_periode = taches_periode.filter(date_creation__gte=timezone.now() - timedelta(days=int(f['periode'])))
    activite = {'labels': [], 'anomalie': [], 'conformite': [], 'unite': 'mois'}
    lignes = [(timezone.localtime(d).date(), t) for d, t in taches_periode.values_list('date_creation', 'type_tache')]
    if lignes:
        dmin = min(d for d, _ in lignes)
        dmax = max(d for d, _ in lignes)
        par_semaine = (dmax - dmin).days <= 62
        activite['unite'] = 'semaine' if par_semaine else 'mois'
        mois_fr = ['janv.', 'févr.', 'mars', 'avr.', 'mai', 'juin', 'juil.', 'août', 'sept.', 'oct.', 'nov.', 'déc.']
        cle_de = (lambda d: d - timedelta(days=d.weekday())) if par_semaine else (lambda d: (d.year, d.month))
        # toutes les périodes entre la première et la dernière, même vides
        cles = []
        c = cle_de(dmin)
        while c <= cle_de(dmax):
            cles.append(c)
            if par_semaine:
                c = c + timedelta(days=7)
            else:
                c = (c[0] + (c[1] // 12), c[1] % 12 + 1)
        compte = Counter((cle_de(d), t) for d, t in lignes)
        for c in cles:
            activite['labels'].append(f"sem. du {c.strftime('%d/%m')}" if par_semaine else f"{mois_fr[c[1] - 1]} {c[0]}")
            activite['anomalie'].append(compte.get((c, 'ANOMALIE'), 0))
            activite['conformite'].append(compte.get((c, 'CONFORMITE'), 0))

    # Marchés similaires retrouvés lors des détections
    sim_nb, sim_best = [], []
    sim_refs = Counter()
    for res in taches_periode.filter(type_tache='ANOMALIE', marche_id__in=[m.id for m in liste]).values_list('marches_similaires', flat=True):
        res = res or []
        sim_nb.append(len(res))
        pcts = [float(x.get('score_pct') or 0) for x in res if isinstance(x, dict)]
        if pcts:
            sim_best.append(max(pcts))
        for x in res:
            if isinstance(x, dict) and x.get('marche') and x['marche'].get('reference'):
                sim_refs[str(x['marche']['reference']).split(',')[0].strip()] += 1
    similaires = {
        'analyses': len(sim_nb),
        'moyenne': round(sum(sim_nb) / len(sim_nb), 1) if sim_nb else 0,
        'meilleure': round(sum(sim_best) / len(sim_best)) if sim_best else 0,
        'plus_frequents': sim_refs.most_common(5),
    }
    max_sim = similaires['plus_frequents'][0][1] if similaires['plus_frequents'] else 1
    similaires['plus_frequents'] = [(r, n, n / max_sim * 100) for r, n in similaires['plus_frequents']]

    # Conformité des avis (seul le filtre de période s'applique)
    _CATEGORIES_NC = [
        ('Garanties', ('garantie', 'caution', 'cautionnement')),
        ('Délais', ('délai', 'delai', 'date', 'jours', 'validité', 'validite')),
        ('Seuils et procédure', ('seuil', 'procédure', 'procedure', 'mode de passation', 'montant')),
        ('Pièces exigées', ('pièce', 'piece', 'document', 'attestation', 'agrément', 'agrement', 'certificat')),
        ('Publication et mentions', ('publication', 'mention', 'avis', 'publicité', 'publicite')),
        ('Qualification des candidats', ('qualification', 'expérience', 'experience', 'capacité', 'capacite', 'chiffre')),
    ]
    conf_taches = list(taches_periode.filter(type_tache='CONFORMITE').values_list('resultat', flat=True))
    nb_conf_ok = 0
    nb_nc = 0
    cat_nc = Counter()
    textes_nc = Counter()
    for res in conf_taches:
        anomalies = conformity_checker.nettoyer_resultat(res or {}).get('anomalies') or []
        if not anomalies:
            nb_conf_ok += 1
        nb_nc += len(anomalies)
        for a in anomalies:
            if not isinstance(a, dict):
                continue
            critere = str(a.get('critere') or '').lower()
            cat = next((nom for nom, mots in _CATEGORIES_NC if any(m in critere for m in mots)), 'Autres points')
            cat_nc[cat] += 1
            texte = re.sub(r'\.(pdf|docx?|txt)$', '', str(a.get('reference_reglementaire') or '').strip(), flags=re.I)
            if texte:
                textes_nc[texte.replace('_', ' ')[:70]] += 1
    nb_conf = len(conf_taches)
    cat_top = cat_nc.most_common(6)
    max_cat = cat_top[0][1] if cat_top else 1
    textes_top = textes_nc.most_common(5)
    max_txt = textes_top[0][1] if textes_top else 1
    conformite = {
        'total': nb_conf,
        'conformes': nb_conf_ok,
        'non_conformes': nb_conf - nb_conf_ok,
        'pct_conformes': round(nb_conf_ok / nb_conf * 100) if nb_conf else 0,
        'pct_non_conformes': (100 - round(nb_conf_ok / nb_conf * 100)) if nb_conf else 0,
        'nb_nc': nb_nc,
        'nc_par_avis': (nb_nc / nb_conf) if nb_conf else 0,
        'categories': [(c, n, n / max_cat * 100) for c, n in cat_top],
        'textes': [(t, n, n / max_txt * 100) for t, n in textes_top],
    }

    # Score moyen par procédure
    par_proc = {}
    for m in liste:
        par_proc.setdefault(m.type_procedure or 'Non renseignée', []).append(m.dernier_score_anomalie)
    procedures = sorted(
        ((p, round(sum(v) / len(v)), len(v)) for p, v in par_proc.items()),
        key=lambda x: x[1],
    )[:8]
    procedures = [(p, moy, n, _niveau_risque(moy)) for p, moy, n in procedures]

    # Concurrence : nombre de soumissionnaires et score
    ids = [m.id for m in liste]
    nb_soum = dict(
        Soumission.objects.filter(lot__marche_id__in=ids)
        .values('lot__marche_id').annotate(n=Count('nom', distinct=True)).values_list('lot__marche_id', 'n')
    )
    concurrence = []
    for m in liste:
        n = m.nombre_plis or nb_soum.get(m.id)
        if n:
            concurrence.append({'x': n, 'y': round(float(m.dernier_score_anomalie), 1),
                                'ref': (m.reference or 'Sans référence').split(',')[0][:40]})

    # Attributaires les plus fréquents
    attrib = Counter()
    for nom, mid in Soumission.objects.filter(lot__marche_id__in=ids, est_attributaire=True).values_list('nom', 'lot__marche_id').distinct():
        attrib[nom.strip().upper()] += 1
    top_attrib = attrib.most_common(7)
    max_attrib = top_attrib[0][1] if top_attrib else 1


    context = {
        'page_title': 'Tableau de bord',
        'active_page': 'dashboard',
        'marches_analyses_exist': analyses.exists(),
        'filtres': f,
        'nb_filtres_actifs': nb_filtres_actifs,
        'choix_periodes': _PERIODES,
        'choix_risques': _RISQUES,
        'choix_entites': sorted({e for e in analyses.values_list('entite', flat=True) if e}),
        'choix_procedures': sorted({p for p in analyses.values_list('type_procedure', flat=True) if p}),
        'statistiques': {
            'total_marches': tous.count(),
            'total_analyses': analyses.count(),
            'marches_analyses': nb,
            'score_moyen': score_moyen,
            'niveau_moyen': _niveau_risque(score_moyen) if nb else '',
            'total_anomalies': total_anomalies,
            'anomalies_par_marche': (total_anomalies / nb) if nb else 0,
            'pourcentage_analyse': (analyses.count() / tous.count() * 100) if tous.count() else 0,
            'nb_bon': nb_bon, 'nb_moyen': nb_moyen, 'nb_faible': nb_faible,
            'pourcentage_bon': pct(nb_bon), 'pourcentage_moyen': pct(nb_moyen), 'pourcentage_faible': pct(nb_faible),
        },
        'top_entites': [(e, n, n / max_entite * 100) for e, n in top_entites],
        'types_anomalies': [(t, n, n / max_type * 100, _EXPLICATIONS_ANOMALIES.get(t, '')) for t, n in types_anomalies],
        'dernieres_analyses': liste[:25],
        'nb_resultats': nb,
        'chart_labels': json.dumps(chart_labels, ensure_ascii=False),
        'chart_dates': json.dumps(chart_dates),
        'chart_scores': json.dumps(chart_scores),
        'gravites': gravites,
        'total_gravites': sum(par_gravite.values()),
        'procedures': procedures,
        'top_attributaires': [(a, n, n / max_attrib * 100) for a, n in top_attrib],
        'chart_tranches': json.dumps(tranches),
        'chart_activite': json.dumps(activite, ensure_ascii=False),
        'activite_unite': activite['unite'],
        'similaires': similaires,
        'conformite': conformite,
        'chart_concurrence': json.dumps(concurrence, ensure_ascii=False),
        'nb_concurrence': len(concurrence),
    }
    return render(request, 'dashboard/dashboard.html', context)


def _get_attr_or_key(obj, key, default=None):
    """Lit `key` que `obj` soit un dict ou un objet (utile car on ne connaît
    pas à l'avance le format exact renvoyé par find_similar_marches)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _serialiser_marches_similaires(marches_similaires):
    """Transforme les résultats de find_similar_marches en structures
    JSON-sérialisables, pour pouvoir les stocker en base (AnalysisTask)."""
    resultats = []
    for ms in marches_similaires or []:
        item = {
            'score_pct': _get_attr_or_key(ms, 'score_pct'),
            'source': _get_attr_or_key(ms, 'source'),
        }
        lien = _get_attr_or_key(ms, 'lien')
        if lien:
            from .services.source_links import source_url
            item['url'] = source_url(lien)
        ms_marche = _get_attr_or_key(ms, 'marche')
        if ms_marche:
            item['marche'] = {
                'id': str(_get_attr_or_key(ms_marche, 'id')),
                'reference': _get_attr_or_key(ms_marche, 'reference'),
                'entite': _get_attr_or_key(ms_marche, 'entite'),
                'objet': _get_attr_or_key(ms_marche, 'objet'),
            }
        else:
            item['text'] = _get_attr_or_key(ms, 'text')
        resultats.append(item)
    return resultats


def _fusionner_anomalies(*listes):
    """Fusionne les anomalies des différentes détections : supprime les doublons
    (même texte) et trie par gravité (élevée, moyenne, faible)."""
    import re
    ordre = {'elevee': 0, 'élevée': 0, 'moyenne': 1, 'faible': 2}
    vues, resultat = set(), []
    for liste in listes:
        for a in liste or []:
            if not isinstance(a, dict) or not a.get('description'):
                continue
            cle = re.sub(r'\W+', ' ', str(a['description']).lower()).strip()[:160]
            if cle in vues:
                continue
            vues.add(cle)
            a['gravite'] = str(a.get('gravite') or 'moyenne').lower().replace('é', 'e')
            resultat.append(a)
    resultat = _sans_doublons_ia(resultat)
    resultat.sort(key=lambda a: ordre.get(a['gravite'], 1))
    return resultat


# Natures vérifiées par calcul : une anomalie de l'analyse IA sur la même nature est un doublon
# (et parfois une erreur de lecture du document) quand le calcul a déjà tranché.
_NATURES_CALCULEES = (
    'IFU ou RCCM différents pour une même entreprise',
    'Même attributaire sur plusieurs lots',
    'Identifiants partagés (IFU, RCCM, téléphone)',
    'Offres de couverture',
    'Montant atypique',
)


def _sans_doublons_ia(anomalies):
    calculees = {_categorie_anomalie(a) for a in anomalies
                 if str(a.get('type') or '').lower() in ('collusion', 'statistique')}
    garder = []
    for a in anomalies:
        est_ia = str(a.get('type') or 'ia').lower() in ('ia', 'rag')
        nature = _categorie_anomalie(a)
        if est_ia and nature in _NATURES_CALCULEES and nature in calculees:
            continue
        garder.append(a)
    return garder


_LIBELLES_TYPE = {
    'collusion': ('Collusion', 'fa-people-arrows'),
    'statistique': ('Montant atypique', 'fa-chart-bar'),
    'rag': ('Analyse IA', 'fa-robot'),
    'ia': ('Analyse IA', 'fa-robot'),
}


# Étiquette affichée sur chaque anomalie calculée : sa nature, plutôt que « Collusion »
_ETIQUETTES_NATURE = {
    'Identifiants partagés (IFU, RCCM, téléphone)': ('Société-écran possible', 'fa-id-card'),
    'IFU ou RCCM différents pour une même entreprise': ('IFU incohérent', 'fa-fingerprint'),
    'Même attributaire sur plusieurs lots': ('Plusieurs lots', 'fa-layer-group'),
    'Offres de couverture': ('Offres de couverture', 'fa-stairs'),
    'Rotation / concentration des attributaires': ('Concentration des attributions', 'fa-rotate'),
    'Montant atypique': ('Montant atypique', 'fa-chart-bar'),
    'Entente / collusion': ('Entente possible', 'fa-people-arrows'),
}


def _montants_a_la_francaise(texte: str) -> str:
    """Anciens résultats : « 13,200,000 FCFA » -> « 13 200 000 F CFA », « 176% » -> « 176 % »."""
    import re
    texte = re.sub(r"(\d{1,3}(?:,\d{3})+)(?:\.\d+)?\s*FCFA",
                   lambda m: m.group(1).replace(",", "\u202f") + "\u00a0F\u00a0CFA", str(texte))
    texte = re.sub(r"(\d)\s*FCFA\b", "\\1\u00a0F\u00a0CFA", texte)
    texte = re.sub(r"(\d)%", "\\1\u00a0%", texte)
    texte = re.sub(r"(\d)\.(\d)(\u00a0%)", "\\1,\\2\\3", texte)
    return texte.replace("marchés similaires en base", "marchés comparables en base")


def _preparer_affichage_resultat(resultat):
    """Dédoublonne/trie les anomalies (y compris des anciens résultats) et ajoute
    les libellés d'affichage."""
    resultat = dict(resultat or {})
    anomalies = _fusionner_anomalies(resultat.get('anomalies_detail', []))
    for a in anomalies:
        type_ = str(a.get('type') or 'ia').lower()
        libelle, icone = _LIBELLES_TYPE.get(type_, ('Analyse IA', 'fa-robot'))
        if type_ in ('collusion', 'statistique'):
            libelle, icone = _ETIQUETTES_NATURE.get(_categorie_anomalie(a), (libelle, icone))
        a['type_label'], a['type_icon'] = libelle, icone
        a['description'] = _montants_a_la_francaise(a.get('description', ''))
        if not a.get('titre'):
            # « Titre : explication » -> titre séparé
            desc = str(a.get('description', ''))
            if ' : ' in desc[:90]:
                a['titre'], a['description'] = desc.split(' : ', 1)
    resultat['anomalies_detail'] = anomalies
    resultat['nb_par_gravite'] = {
        g: sum(1 for a in anomalies if a.get('gravite') == g) for g in ('elevee', 'moyenne', 'faible')
    }
    return resultat


def _dedoublonner_similaires(similaires, marche=None):
    from .services.similar_marches_service import _norm_ref
    courante = _norm_ref(getattr(marche, 'reference', '') or '')
    vus, sortie = set(), []
    for ms in similaires or []:
        ref = ((ms.get('marche') or {}).get('reference') or '') if isinstance(ms, dict) else ''
        k = _norm_ref(ref)
        if k and (k == courante or k in vus):
            continue
        if k:
            vus.add(k)
        sortie.append(ms)
    return sortie


def _traiter_anomalie(tache_id):
    """
    Exécuté dans un thread séparé (voir detection_anomalie_view).
    Reprend exactement la logique d'analyse qui était auparavant en ligne
    dans la vue : extraction, ingestion, détection statistique + RAG,
    recherche de marchés similaires.
    """
    tache = AnalysisTask.objects.get(id=tache_id)
    try:
        fichier_like = SimpleNamespace(name=tache.nom_fichier)
        contenu = document_processor.extraire_texte(fichier_like, tache.fichier_path)

        if not contenu or len(contenu.strip()) < 30:
            tache.statut = 'ERREUR'
            tache.erreur = "Impossible d'extraire du texte exploitable de ce document."
            tache.date_fin = timezone.now()
            tache.save()
            return

        # Les deux appels au modèle sont indépendants : on les lance EN PARALLÈLE
        # (détection RAG/LLM en arrière-plan pendant l'extraction structurée).
        executor = ThreadPoolExecutor(max_workers=1)
        futur_rag = executor.submit(_avec_connexion_db_fermee, anomaly_detector.detect_anomalies, contenu)
        executor.shutdown(wait=False)

        extraction = extract_structured_data(contenu)

        ingestion = ingest_marche(extraction, user=tache.user, document_source=tache.nom_fichier)
        marche = ingestion['marche']

        Document.objects.create(
            user=tache.user,
            nom=tache.nom_fichier,
            type_document='OFFRE',
            fichier=tache.fichier_path,
            contenu_text=contenu,
            statut='ANALYSE',
            date_analyse=timezone.now(),
        )

        # Détection statistique/similarité (indépendante du LLM)
        resultat_similarite = similarity_detector.detect_similarity_anomalies(marche)

        # Détection RAG/LLM
        resultat_rag = futur_rag.result()

        # Fusion — on garde les vraies gravité/type de chaque source, pas de valeurs placeholder
        anomalies_combinees = _fusionner_anomalies(
            resultat_similarite.get('anomalies_detail', []),
            resultat_rag.get('anomalies_detail', []),
        )
        score_final = min(
            resultat_similarite.get('score', 100),
            resultat_rag.get('score') if resultat_rag.get('score') is not None else 100,
        )

        resultat_combine = {
            'score': score_final,
            'anomalies_detail': anomalies_combinees,
            'resume': resultat_rag.get('resume') or resultat_similarite.get('resume', ''),
            'recommandations': resultat_rag.get('recommandations', ''),
            'rag_context_used': resultat_rag.get('rag_context_used', False),
        }

        marche.dernier_score_anomalie = score_final
        marche.dernieres_anomalies = anomalies_combinees
        marche.derniere_analyse_date = timezone.now()
        marche.save()

        # Marchés similaires par cosinus similarité
        marches_similaires = find_similar_marches(marche, top_n=5)

        tache.marche = marche
        tache.resultat = resultat_combine
        tache.marches_similaires = _serialiser_marches_similaires(marches_similaires)
        tache.statut = 'TERMINE'
        tache.date_fin = timezone.now()
        tache.save()

    except Exception as e:
        logger.error(f"Erreur détection anomalie (tâche {tache_id}): {str(e)}")
        tache.statut = 'ERREUR'
        tache.erreur = str(e)
        tache.date_fin = timezone.now()
        tache.save()


@login_required
def detection_anomalie_view(request):
    """
    Upload d'un document -> lance l'analyse dans un thread séparé et
    redirige aussitôt. La page affiche l'état de la dernière tâche de
    l'utilisateur (EN_COURS avec polling, TERMINE avec résultat, ou
    ERREUR), qu'il ait navigué ailleurs entre-temps ou non.
    """
    context = {
        'page_title': 'Détection d\'anomalies',
        'active_page': 'detection_anomalie',
        'resultat': None,
        'marche': None,
        'marches_similaires': None,
        'tache': None,
    }

    if request.method == 'POST' and request.FILES.get('fichier'):
        fichier = request.FILES['fichier']

        try:
            fs = FileSystemStorage(location='media/documents/')
            filename = fs.save(fichier.name, fichier)
            file_path = fs.path(filename)

            tache = AnalysisTask.objects.create(
                user=request.user,
                type_tache='ANOMALIE',
                nom_fichier=fichier.name,
                fichier_path=file_path,
            )
            _lancer_tache(_traiter_anomalie, tache.id)

            messages.info(request, f"Analyse de « {fichier.name} » lancée. Vous pouvez naviguer sur d'autres pages, le résultat apparaîtra ici dès qu'il sera prêt.")
            return redirect('dashboard:detection_anomalie')

        except Exception as e:
            logger.error(f"Erreur lancement analyse anomalie: {str(e)}")
            messages.error(request, f"Erreur lors du lancement de l'analyse: {str(e)}")
            return render(request, 'dashboard/detection_anomalie.html', context)

    # Pas d'upload dans cette requête : on affiche l'état de la dernière tâche
    _nettoyer_taches_orphelines(request.user)
    taches = AnalysisTask.objects.filter(user=request.user, type_tache='ANOMALIE')
    tache = taches.filter(id=request.GET['tache']).first() if _uuid_valide(request.GET.get('tache')) else None
    tache = tache or taches.first()
    if tache:
        context['tache'] = tache
        if tache.statut == 'TERMINE':
            context['resultat'] = _preparer_affichage_resultat(tache.resultat)
            context['marche'] = tache.marche
            context['marches_similaires'] = _dedoublonner_similaires(tache.marches_similaires, tache.marche)

    return render(request, 'dashboard/detection_anomalie.html', context)


@login_required
def statut_tache_view(request, tache_id):
    """
    Endpoint JSON interrogé en polling par le JS des pages détection
    d'anomalie / conformité, pour savoir si la tâche en cours est terminée.
    """
    _nettoyer_taches_orphelines(request.user)
    tache = get_object_or_404(AnalysisTask, id=tache_id, user=request.user)
    return JsonResponse({
        'statut': tache.statut,
        'erreur': tache.erreur,
    })


@login_required
def export_excel_view(request, marche_id):
    """Exporte les résultats d'analyse au format Excel"""
    marche = get_object_or_404(Marche, id=marche_id)

    if marche.dernier_score_anomalie is None:
        messages.error(request, "Ce marché n'a pas encore été analysé.")
        return redirect('dashboard:detection_anomalie')

    resultat = {
        'score': marche.dernier_score_anomalie,
        'anomalies_detail': marche.dernieres_anomalies or [],
        'resume': '',
        'recommandations': '',
    }

    excel_bytes = build_excel_report(marche, resultat)

    response = HttpResponse(
        excel_bytes,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    safe_ref = "".join(c if c.isalnum() else "_" for c in marche.reference)[:50]
    response['Content-Disposition'] = f'attachment; filename="analyse_{safe_ref}_{marche.derniere_analyse_date.strftime("%Y%m%d")}.xlsx"'
    return response


@login_required
def export_csv_view(request, marche_id):
    """
    Exporte les résultats d'analyse d'un marché au format CSV
    """
    marche = get_object_or_404(Marche, id=marche_id)

    if marche.dernier_score_anomalie is None:
        messages.error(request, "Ce marché n'a pas encore été analysé.")
        return redirect('dashboard:detection_anomalie')

    # Créer la réponse CSV
    response = HttpResponse(content_type='text/csv; charset=utf-8')
    safe_ref = "".join(c if c.isalnum() else "_" for c in marche.reference)[:50]
    response['Content-Disposition'] = f'attachment; filename="analyse_{safe_ref}_{marche.derniere_analyse_date.strftime("%Y%m%d")}.csv"'
    
    # Ajouter le BOM pour UTF-8 (compatibilité Excel)
    response.write('\ufeff')
    
    writer = csv.writer(response, delimiter=';')
    
    # En-têtes
    writer.writerow([
        'Référence du marché',
        'Entité',
        'Score (sur 100)',
        "Date d'analyse",
        "Nombre d'anomalies",
        "Type d'anomalie",
        "Gravité",
        "Description de l'anomalie",
        "Recommandations"
    ])
    
    anomalies = marche.dernieres_anomalies if marche.dernieres_anomalies else []
    
    if anomalies:
        for anomalie in anomalies:
            writer.writerow([
                marche.reference,
                marche.entite,
                marche.dernier_score_anomalie,
                marche.derniere_analyse_date.strftime('%d/%m/%Y %H:%M'),
                len(anomalies),
                anomalie.get('type', 'rag') if isinstance(anomalie, dict) else 'rag',
                anomalie.get('gravite', 'non spécifiée') if isinstance(anomalie, dict) else 'non spécifiée',
                anomalie.get('description', '') if isinstance(anomalie, dict) else str(anomalie),
                ''  # Pas de recommandations dans les anomalies individuelles
            ])
    else:
        # Si pas d'anomalies, une ligne avec les infos de base
        writer.writerow([
            marche.reference,
            marche.entite,
            marche.dernier_score_anomalie,
            marche.derniere_analyse_date.strftime('%d/%m/%Y %H:%M'),
            '0',
            '-',
            '-',
            'Aucune anomalie détectée',
            ''
        ])
    
    return response


def _repondre_en_arriere_plan(conversation_id, attente_id, question, historique, user_id):
    """Interroge le modèle puis remplace la réponse en attente dans la conversation."""
    from django.contrib.auth import get_user_model
    from django.db import connection
    try:
        try:
            user = get_user_model().objects.filter(id=user_id).first()
            response = ollama_service.chat_marche_public(question, historique, user=user)
            texte = response.get('response') or "Je n'ai pas pu traiter votre demande."
        except Exception as e:
            logger.exception(f"Erreur assistant : {e}")
            texte = "Une erreur est survenue pendant la préparation de la réponse. Veuillez reposer la question."
        conversation = Conversation.objects.filter(id=conversation_id).first()
        if conversation:
            messages_list = list(conversation.messages or [])
            for m in messages_list:
                if m.get('id') == attente_id:
                    m.update({'message': texte, 'pending': False, 'timestamp': timezone.now().isoformat()})
                    break
            conversation.messages = messages_list
            conversation.date_modification = timezone.now()
            conversation.save(update_fields=['messages', 'date_modification'])
    finally:
        with _TACHES_LOCK:
            _TACHES_ACTIVES.discard(attente_id)
        connection.close()


def _cloturer_reponses_orphelines(conversation):
    """Réponse restée « en attente » alors qu'aucun traitement ne tourne (serveur redémarré)."""
    if not conversation or not conversation.messages:
        return
    with _TACHES_LOCK:
        actives = set(_TACHES_ACTIVES)
    modifie = False
    for m in conversation.messages:
        if m.get('pending') and m.get('id') not in actives:
            m.update({'pending': False, 'message': "La réponse a été interrompue (le serveur a redémarré). Veuillez reposer la question."})
            modifie = True
    if modifie:
        conversation.save(update_fields=['messages'])


@login_required
def chat_etat_view(request, conversation_id):
    """Interrogé par la page de l'assistant : la réponse en attente est-elle prête ?"""
    from .templatetags.dashboard_extras import markdownify, sans_sources
    conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
    _cloturer_reponses_orphelines(conversation)
    attente_id = request.GET.get('id', '')
    for m in conversation.messages or []:
        if m.get('id') == attente_id:
            if m.get('pending'):
                return JsonResponse({'pending': True})
            return JsonResponse({'pending': False, 'message_html': str(markdownify(sans_sources(m.get('message', ''))))})
    return JsonResponse({'pending': False, 'message_html': ''})


@login_required
def chat_view(request):
    conversation_id = request.GET.get('conversation_id')
    conversation = None

    if conversation_id:
        conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
    elif request.GET.get('nouvelle'):
        # Nouvelle conversation : on réutilise une conversation encore vide plutôt que d'en empiler
        conversation = next((c for c in Conversation.objects.filter(user=request.user)[:20] if not c.messages), None) \
            or Conversation.objects.create(user=request.user, titre="Nouvelle conversation")
        return redirect(f"{request.path}?conversation_id={conversation.id}")
    else:
        conversation = Conversation.objects.filter(user=request.user).order_by('-date_modification').first()
        if not conversation:
            conversation = Conversation.objects.create(user=request.user, titre="Nouvelle conversation")

    context = {
        'page_title': 'Assistant',
        'active_page': 'chat',
        'conversation': conversation,
        'conversations_list': Conversation.objects.filter(user=request.user).order_by('-date_modification'),
        # Nommé 'chat_messages' et NON 'messages' : base.html affiche déjà
        # les notifications flash de Django sous la clé 'messages'.
        'chat_messages': conversation.messages if conversation else [],
    }

    if request.method == 'POST':
        user_message = request.POST.get('message', '').strip()
        is_ajax = request.headers.get('x-requested-with') == 'XMLHttpRequest'

        if user_message:
            import uuid as _uuid
            attente_id = str(_uuid.uuid4())
            messages_list = list(conversation.messages or [])
            historique = messages_list[-5:]
            messages_list.append({'sender': 'user', 'message': user_message,
                                  'timestamp': timezone.now().isoformat()})
            # Réponse en attente : enregistrée tout de suite, complétée en arrière-plan.
            # Changer de page ne fait donc rien perdre.
            messages_list.append({'sender': 'ai', 'message': '', 'pending': True, 'id': attente_id,
                                  'timestamp': timezone.now().isoformat()})
            conversation.messages = messages_list
            conversation.date_modification = timezone.now()
            if sum(1 for m in messages_list if m.get('sender') == 'user') == 1:
                conversation.titre = user_message[:50] + ('...' if len(user_message) > 50 else '')
            conversation.save()

            with _TACHES_LOCK:
                _TACHES_ACTIVES.add(attente_id)
            threading.Thread(target=_repondre_en_arriere_plan, daemon=True,
                             args=(conversation.id, attente_id, user_message, historique, request.user.id)).start()

            if is_ajax:
                return JsonResponse({
                    'attente_id': attente_id,
                    'conversation_id': str(conversation.id),
                    'conversation_titre': conversation.titre,
                })
            return redirect(f"{request.path}?conversation_id={conversation.id}")

        elif is_ajax:
            return JsonResponse({'error': 'message vide'}, status=400)

    _cloturer_reponses_orphelines(conversation)
    context['chat_messages'] = conversation.messages if conversation else []
    return render(request, 'dashboard/chat.html', context)

@login_required
def renommer_conversation(request, conversation_id):
    """Renomme une conversation (titre affiché dans la liste de l'assistant)."""
    conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
    if request.method == 'POST':
        titre = ' '.join((request.POST.get('titre') or '').split())[:120]
        if titre:
            conversation.titre = titre
            conversation.save(update_fields=['titre'])
        if request.headers.get('x-requested-with') == 'XMLHttpRequest':
            return JsonResponse({'ok': bool(titre), 'titre': conversation.titre})
    return redirect(f"{reverse('dashboard:chat')}?conversation_id={conversation.id}")


@login_required
def supprimer_conversation(request, conversation_id):
    if request.method == 'POST':
        conversation = get_object_or_404(Conversation, id=conversation_id, user=request.user)
        conversation.delete()
        messages.success(request, 'La conversation a été supprimée.')

    return redirect('dashboard:chat')


def _traiter_conformite(tache_id):
    """Exécuté dans un thread séparé (voir conformite_view)."""
    tache = AnalysisTask.objects.get(id=tache_id)
    try:
        fichier_like = SimpleNamespace(name=tache.nom_fichier)
        contenu = document_processor.extraire_texte(fichier_like, tache.fichier_path)

        if not contenu or len(contenu.strip()) < 30:
            tache.statut = 'ERREUR'
            tache.erreur = "Impossible d'extraire du texte exploitable de ce document."
            tache.date_fin = timezone.now()
            tache.save()
            return

        resultat = conformity_checker.check_conformity(contenu)

        tache.resultat = resultat
        tache.statut = 'TERMINE'
        tache.date_fin = timezone.now()
        tache.save()

    except Exception as e:
        logger.error(f"Erreur vérification conformité (tâche {tache_id}): {str(e)}")
        tache.statut = 'ERREUR'
        tache.erreur = str(e)
        tache.date_fin = timezone.now()
        tache.save()


@login_required
def conformite_view(request):
    context = {
        'page_title': 'Conformité réglementaire',
        'active_page': 'conformite',
        'resultat': None,
        'nom_fichier': None,
        'tache': None,
    }

    if request.method == 'POST' and request.FILES.get('fichier'):
        fichier = request.FILES['fichier']
        try:
            fs = FileSystemStorage(location='media/documents/')
            filename = fs.save(fichier.name, fichier)
            file_path = fs.path(filename)

            tache = AnalysisTask.objects.create(
                user=request.user,
                type_tache='CONFORMITE',
                nom_fichier=fichier.name,
                fichier_path=file_path,
            )
            _lancer_tache(_traiter_conformite, tache.id)

            messages.info(request, f"Vérification de « {fichier.name} » lancée. Vous pouvez naviguer sur d'autres pages, le résultat apparaîtra ici dès qu'il sera prêt.")
            return redirect('dashboard:conformite')

        except Exception as e:
            logger.error(f"Erreur lancement vérification conformité: {str(e)}")
            messages.error(request, f"Erreur lors du lancement de la vérification: {str(e)}")
            return render(request, 'dashboard/conformite.html', context)

    _nettoyer_taches_orphelines(request.user)
    taches = AnalysisTask.objects.filter(user=request.user, type_tache='CONFORMITE')
    tache = taches.filter(id=request.GET['tache']).first() if _uuid_valide(request.GET.get('tache')) else None
    tache = tache or taches.first()
    if tache:
        context['tache'] = tache
        context['nom_fichier'] = tache.nom_fichier
        if tache.statut == 'TERMINE':
            context['resultat'] = conformity_checker.nettoyer_resultat(tache.resultat)

    return render(request, 'dashboard/conformite.html', context)

# ============================================================
# SOURCES CLIQUABLES
# ============================================================

def _int_ou_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


@login_required
def source_view(request):
    """
    Affiche une source citée par le chatbot ou l'analyse : le PDF à la bonne page
    s'il est présent localement, et dans tous les cas le texte indexé, avec le
    passage utilisé mis en évidence.
    """
    from urllib.parse import urlencode
    from django.urls import reverse
    from .services.source_links import trouver_fichier
    from .services.rag_utils import _label_fichier

    kind = request.GET.get('kind', '')
    fichier = request.GET.get('file', '')
    page = _int_ou_none(request.GET.get('page'))
    idx = _int_ou_none(request.GET.get('idx'))
    chunk = _int_ou_none(request.GET.get('chunk'))
    doc_id = request.GET.get('id', '')

    passages = []   # liste de dicts {texte, page, cible}
    article_titre, article_texte = None, None
    titre = _label_fichier(fichier) if fichier else "Source"
    type_libelle = {'reglementation': 'Texte réglementaire', 'corpus': 'Quotidien des marchés publics',
                    'historique': 'Marché historique'}.get(kind, 'Source')

    try:
        if kind == 'reglementation' and fichier:
            from .services.vector_store import get_collection, REGLEMENTATION_COLLECTION
            data = get_collection(REGLEMENTATION_COLLECTION).get(
                where={"filename": fichier}, include=["documents", "metadatas"])
            lignes = sorted(
                zip(data.get('ids') or [], data.get('documents') or [], data.get('metadatas') or []),
                key=lambda t: _int_ou_none((t[2] or {}).get('chunk_id')) or 0)
            from .services import texte_reglementaire as tr
            titre = tr.joli_titre(fichier)
            morceaux = {}
            for cid, txt, meta in lignes:
                c = _int_ou_none((meta or {}).get('chunk_id'))
                if c is not None:
                    morceaux[c] = txt
                cible = (doc_id and cid == doc_id) or (chunk is not None and c == chunk)
                if cible and chunk is None:
                    chunk = c
                passages.append({'texte': tr.structurer(tr.nettoyer_texte(txt)), 'page': None, 'cible': cible})
            if chunk is not None and chunk in morceaux:
                page = page or tr.page_estimee(morceaux, chunk)
                complet = tr.structurer(tr.nettoyer_texte(tr.article_complet(morceaux, chunk)))
                article_titre, article_texte = tr.separer_titre(complet)
                from django.utils.safestring import mark_safe
                article_texte = mark_safe(tr.en_html(article_texte))

        elif kind == 'corpus':
            from .services.faiss_rag_service import load_faiss_data
            documents, _emb, metadata = load_faiss_data()
            nom = (fichier or '').lower()
            for i, meta in enumerate(metadata):
                meta = meta or {}
                src = (meta.get('source_pdf') or meta.get('source') or meta.get('pdf') or '').lower()
                if (nom and src == nom) or (not nom and i == idx):
                    passages.append({'texte': documents[i], 'page': meta.get('page'), 'cible': i == idx})
            passages.sort(key=lambda p: _int_ou_none(p['page']) or 0)

        elif kind == 'historique' and doc_id:
            from .services.vector_store import get_collection, HISTORIQUE_COLLECTION
            data = get_collection(HISTORIQUE_COLLECTION).get(ids=[doc_id], include=["documents"])
            for txt in data.get('documents') or []:
                passages.append({'texte': txt, 'page': None, 'cible': True})
            marche = Marche.objects.filter(id=doc_id).first() if doc_id else None
            if marche:
                titre = f"{marche.reference or 'Marché'} — {marche.entite or ''}".strip(' —')
    except Exception as e:
        logger.exception(f"Erreur affichage source : {e}")

    chemin = trouver_fichier(fichier) if fichier else None
    pdf_url = None
    if chemin and chemin.suffix.lower() == '.pdf':
        pdf_url = reverse('dashboard:source_fichier') + '?' + urlencode({'file': chemin.name})
        if page:
            pdf_url += f'#page={page}'

    return render(request, 'dashboard/source.html', {
        'page_title': 'Source',
        'active_page': 'chat',
        'titre': titre,
        'type_libelle': type_libelle,
        'fichier': fichier,
        'page': page,
        'passages': passages,
        'article_titre': article_titre,
        'article_texte': article_texte,
        'pdf_url': pdf_url,
        'fichier_trouve': bool(chemin),
    })


@xframe_options_sameorigin
@login_required
def source_fichier_view(request):
    """Sert le fichier source (PDF) — uniquement depuis les dossiers de sources autorisés."""
    from django.http import FileResponse, Http404
    from .services.source_links import trouver_fichier
    chemin = trouver_fichier(request.GET.get('file', ''))
    if not chemin:
        raise Http404("Fichier source introuvable")
    content_type = 'application/pdf' if chemin.suffix.lower() == '.pdf' else None
    return FileResponse(open(chemin, 'rb'), content_type=content_type, filename=chemin.name)

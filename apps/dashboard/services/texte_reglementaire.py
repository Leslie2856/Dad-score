"""
Mise en forme des textes réglementaires indexés (issus d'une reconnaissance de caractères) :
correction des erreurs courantes, structure lisible (points 1, 2, a, b…), article complet
reconstitué à partir des morceaux indexés, titre de fichier remis en français correct.
"""
import re

# Mots où l'apostrophe a disparu (« lautorité », « dappel », « doffres »…)
_MOTS_ELIDES = (
    "autorité", "autorités", "autorite", "appel", "appels", "offre", "offres", "exécution", "execution",
    "État", "Etat", "Etats", "Économie", "Economie", "économie", "entité", "entités", "établissement",
    "établissements", "article", "articles", "administration", "application", "avance", "avances",
    "attribution", "ouverture", "ordre", "objet", "origine", "un", "une", "intérêt", "interet", "acompte",
    "acomptes", "assurance", "institution", "ensemble", "avis", "emploi", "expiration", "information",
    "infrastructure", "œuvre", "oeuvre", "ouvrage", "Union", "UEMOA", "ARCOP", "agrément", "agrement",
    "évaluation", "evaluation", "engagement", "examen", "exception", "achat", "achats", "approbation",
    "éthique", "ethique", "équipement", "équipements", "urgence", "usage", "utilisation", "arrêté",
    "alinéa", "annexe", "office", "organe", "organisme", "organismes", "allotissement", "amendement",
    "architecture", "architectes", "architecturaux", "attributaire", "attributaires", "accord", "accords",
    "adjudication", "affaires", "ajustement", "avenant", "avenants", "écart", "échéance", "élaboration",
    "enveloppe", "envoi", "estimation", "habilitation", "homologation", "honoraires", "immatriculation",
    "importance", "inscription", "insertion", "invitation", "objectif", "obligation", "observation",
    "opération", "opérations", "ouvrages", "unité", "il", "ils", "elle", "elles",
)
_PREFIXES_ELISION = ("l", "d", "qu", "n", "s", "j", "jusqu", "lorsqu", "puisqu")

_CORRECTIONS = [
    (r"\b1\s?['’]?\s?(Etat|État)\b", "l'État"),
    (r"\b[FP](autorité|autorités|article|information|expiration|exécution|entité|ensemble|Etat|État|Economie|Économie|administration|attributaire|offre|Union|ouverture|objet)\b", r"l'\1"),
    (r"\bfoumi", "fourni"),
    (r"\bfoumit", "fournit"),
    (r"supériëur", "supérieur"),
    (r"\bdcembre\b", "décembre"),
    (r"\bEtat\b", "État"),
    (r"\bEconomie\b", "Économie"),
    (r"\bdEtat\b", "d'État"),
    (r"\blEtat\b", "l'État"),
    (r"\bsoci[ée]t[ée]s dEtat\b", "sociétés d'État"),
    (r":\s*_", " :"),
    (r"(\w)\s*['*]\s*(à|égal)\b", r"\1 \2"),           # « égal'à », « ou*égal »
    (r"prévisionnel\s*-\s*(supérieur|inférieur)", r"prévisionnel \1"),
    (r"collectivités\s*-\s*territoriales", "collectivités territoriales"),
    (r"\)\s*\.\s*de\s+francs\s*\.\s*CFA", ") de francs CFA"),
    (r"\bde\s+francs\s*\.\s*CFA", "de francs CFA"),
    (r"\ba\s*,\s*(Pour|pour)\b", r"a. \1"),
    (r"\b(à|égal)\s*'(?=\s)", r"\1"),
    (r"\bmontànt\b", "montant"),
    (r"\bJes\b", "les"),
    (r"\bpublîcs\b", "publics"),
    (r"\bdë\s*-\s*", "de "),
    (r"\bune-seule\b", "une seule"),
    (r"\bb\s*,\s*(Pour|pour)\b", r"b. \1"),
]

# Montants abîmés entre parenthèses : « (100'000*000) », « (200-000 000) » -> « (100 000 000) »
_MONTANT_ABIME = re.compile(r"\((\d{1,3})(?:[\s'’*\-.,]+(\d{3}))(?:[\s'’*\-.,]+(\d{3}))?(?:[\s'’*\-.,]+(\d{3}))?\)")

# Numéros de page isolés au milieu d'une phrase (« cotations 35 La procédure », « les 11 collectivités »)
_MOTS_AVANT_NOMBRE = (
    "article", "articles", "alinéa", "alinéas", "point", "points", "chapitre", "section", "titre", "n°", "no",
    "décret", "decret", "loi", "annexe", "paragraphe", "livre", "lot", "lots", "arrêté", "directive",
    "circulaire", "décision", "page", "pages", "tableau", "le", "du", "au", "et", "à", "de", "des",
)
_MOTS_APRES_NOMBRE = (
    "jours", "jour", "mois", "ans", "an", "années", "heures", "%", "pour", "millions", "million", "francs",
    "f", "fcfa", "cfa", "membres", "ouvrables", "calendaires", "et", "ou", "à", "au", "du", "de", "bis",
)


def _corriger_elisions(texte: str) -> str:
    mots = "|".join(sorted({re.escape(m) for m in _MOTS_ELIDES}, key=len, reverse=True))
    prefixes = "|".join(sorted(_PREFIXES_ELISION, key=len, reverse=True))
    motif = re.compile(rf"\b({prefixes})({mots})\b", re.I)

    def remplacer(m):
        prefixe, mot = m.group(1), m.group(2)
        return f"{prefixe}'{mot}"
    return motif.sub(remplacer, texte)


def _retirer_numeros_de_page(texte: str) -> str:
    motif = re.compile(r"\b([A-Za-zÀ-ÿ']{2,})\s+(\d{1,3})\s*\n*\s*(?=([A-Za-zÀ-ÿ%]+))", re.U)
    # la lookahead ne consomme pas le mot suivant : on reconstruit avec group(3) sans le dupliquer
    resultat, pos = [], 0
    for m in motif.finditer(texte):
        avant, nombre, apres = m.group(1), m.group(2), m.group(3)
        if avant.lower() in _MOTS_AVANT_NOMBRE or apres.lower().strip(".,;:") in _MOTS_APRES_NOMBRE:
            continue
        if int(nombre) == 0 or (int(nombre) <= 12 and re.match(r"\s*(La|Le|Les)\s+procédure", texte[m.start(3):m.start(3) + 20])):
            continue
        resultat.append(texte[pos:m.start()])
        resultat.append(avant + " ")
        pos = m.end()
    resultat.append(texte[pos:])
    return "".join(resultat)


def nettoyer_texte(texte: str) -> str:
    """Corrige les erreurs de reconnaissance de caractères les plus fréquentes."""
    t = str(texte or "")
    t = t.replace("\r", "")
    t = _MONTANT_ABIME.sub(lambda m: "(" + " ".join(g for g in m.groups() if g) + ")", t)
    for motif, remplacement in _CORRECTIONS:
        t = re.sub(motif, remplacement, t)
    t = _corriger_elisions(t)
    t = _retirer_numeros_de_page(t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r"\s+([,.;])", r"\1", t)
    t = re.sub(r"\s+:", " :", t)
    return t.strip()


def structurer(texte: str) -> str:
    """Retours à la ligne avant « Article N », les points « 1. », « 2. » et les sous-points « a. », « b. »."""
    t = re.sub(r"\n(?!\n)", " ", texte)                                   # recolle les lignes coupées
    t = re.sub(r"\s*\b(Article\s+\d+\s*(?:bis|ter)?\s*[:.\-–]?)\s*", r"\n\n\1 ", t)
    t = re.sub(r"(?<=[\s.:;])(\d{1,2})\s*\.\s+(?=(?:La|Le|Les|L'|Pour|En|Lorsque|Dans|Sont|Est)\b)", r"\n\n\1. ", t)
    t = re.sub(r"(?<=[\s.:;])(\d{1,2})\s+(?=La procédure\b)", r"\n\n\1. ", t)
    t = re.sub(r"(?<=[\s.:;])([a-h])\s*[.)]\s+(?=(?:Pour|pour|La|Le|Les|Lorsque|Dans|En)\b)", r"\n    \1. ", t)
    t = re.sub(r"\s*;\s*(montant\s+prévisionnel)", r" ;\n        – \1", t)   # énumérations de seuils
    t = re.sub(r"(?<=[:.])\s*(montant\s+prévisionnel)", r"\n        – \1", t)
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def _numero_article(texte: str):
    m = re.match(r"\s*Article\s+(\d+)", texte or "", re.I)
    return m.group(1) if m else None


_DEBUT_ARTICLE = re.compile(r"\bArticle\s+([0-9IlZOSB]{1,4})\s*(?:bis|ter)?\s*[:.\-–]?(?=\s)")


def article_complet(morceaux: dict, depart: int) -> str:
    """Recolle les morceaux à partir de `depart` jusqu'au début de l'article suivant."""
    from .conformity_checker import _fusionner
    if depart not in morceaux:
        return ""
    texte = morceaux[depart]
    m = _DEBUT_ARTICLE.search(texte)
    numero = m.group(1) if m else None
    if m:
        texte = texte[m.start():]
    suite = [texte]
    n = depart + 1
    while n in morceaux and len(suite) < 6:
        prochain = morceaux[n]
        autre = None
        for a in _DEBUT_ARTICLE.finditer(prochain):
            if a.group(1) != numero:
                autre = a
                break
        if autre:
            suite.append(prochain[:autre.start()])
            break
        suite.append(prochain)
        n += 1
    complet = _fusionner(suite)
    if numero:
        # coupe aussi un éventuel article suivant déjà présent dans le premier morceau
        for a in _DEBUT_ARTICLE.finditer(complet):
            if a.start() > 0 and a.group(1) != numero:
                complet = complet[:a.start()]
                break
    return complet.strip()


def separer_titre(texte: str):
    """« Article 6 : Les seuils… » -> (« Article 6 », « Les seuils… »)."""
    m = re.match(r"\s*(Article\s+\d+\s*(?:bis|ter)?)\s*[:.\-–]?\s*", texte or "", re.I)
    if not m:
        return None, texte
    return m.group(1).strip(), texte[m.end():].strip()


def titre_article(texte: str):
    m = re.search(r"\bArticle\s+(\d+\s*(?:bis|ter)?)", texte or "", re.I)
    return f"Article {m.group(1).strip()}" if m else None


# --- Titres de fichiers (accents perdus dans les noms) ---
_MOTS_TITRE = {
    "dcret": "Décret", "decret": "Décret", "arrt": "Arrêté", "arrete": "Arrêté", "dcision": "Décision",
    "procdures": "procédures", "procdure": "procédure", "dexcution": "d'exécution", "excution": "exécution",
    "rglement": "règlement", "marchs": "marchés", "publicses": "publics", "dcembre": "décembre",
    "dlgations": "délégations", "dlgation": "délégation", "dlgue": "déléguée", "rglementation": "réglementation",
    "prvention": "prévention", "rpression": "répression", "thique": "éthique", "lthique": "l'éthique",
    "dontologie": "déontologie", "autorit": "autorité", "lautorit": "l'Autorité", "rgulation": "régulation",
    "ducatives": "éducatives", "matrise": "maîtrise", "douvrage": "d'ouvrage", "doeuvre": "d'œuvre",
    "dun": "d'un", "dune": "d'une", "conomique": "économique", "montaire": "monétaire", "priv": "privé",
    "modalits": "modalités", "qualit": "qualité", "matire": "matière", "lassistance": "l'assistance",
    "dapplication": "d'application", "dutilisation": "d'utilisation", "dadoption": "d'adoption",
    "dc": "déc.", "prvention": "prévention", "publicprive": "public-privé", "lunion": "l'Union",
    "relative": "relative", "commission": "commission", "communaut": "communauté", "lconomie": "l'Économie",
}


def joli_titre(nom_fichier: str) -> str:
    t = re.sub(r"\.(pdf|docx?|txt)$", "", str(nom_fichier or ""), flags=re.I)
    t = re.sub(r"(\d{4}-\d{2,5})_", r"\1/", t)
    t = re.sub(r"(?<=[A-Z0-9])_(?=[A-Z])", "/", t)
    t = t.replace("_", " ")
    t = re.sub(r"\bN\s*°?\s*(?=\d)", "n° ", t)
    t = re.sub(r"\bn\s*(?=\d)", "n° ", t)
    mots = []
    for mot in re.split(r"(\s+)", t):
        cle = re.sub(r"[^a-z]", "", mot.lower())
        if cle in _MOTS_TITRE and mot.strip():
            remplacement = _MOTS_TITRE[cle]
            if mot[:1].isupper() and remplacement[:1].islower() and not mots:
                remplacement = remplacement[:1].upper() + remplacement[1:]
            mots.append(remplacement)
        else:
            mots.append(mot)
    t = "".join(mots)
    t = re.sub(r"\s{2,}", " ", t).strip()
    t = re.sub(r"\bpassation d'exécution\b", "passation, d'exécution", t)
    return t[:1].upper() + t[1:]


def en_html(texte: str) -> str:
    """Texte structuré -> HTML : points numérotés, sous-points a/b et tirets en retrait."""
    from django.utils.html import escape
    blocs = []
    for ligne in str(texte or "").split("\n"):
        brut = ligne.strip()
        if not brut:
            continue
        m_point = re.match(r"^(\d{1,2})\.\s+(.*)$", brut)
        m_sous = re.match(r"^([a-h])\.\s+(.*)$", brut)
        if m_point:
            corps = escape(m_point.group(2))
            if len(m_point.group(2)) <= 70:
                corps = f"<strong>{corps}</strong>"
            blocs.append(f'<p class="pt"><span class="num">{m_point.group(1)}.</span> {corps}</p>')
        elif m_sous:
            blocs.append(f'<p class="sous"><span class="num">{m_sous.group(1)}.</span> {escape(m_sous.group(2))}</p>')
        elif brut.startswith("–"):
            blocs.append(f'<p class="tiret">{escape(brut)}</p>')
        else:
            blocs.append(f"<p>{escape(brut)}</p>")
    return "\n".join(blocs)


def page_estimee(morceaux: dict, depart: int):
    """Page du PDF où se trouve le morceau `depart`, d'après les numéros de page restés dans
    le texte numérisé (« …\n11\n\n… » = fin de la page 11)."""
    marque = re.compile(r"(?:^|\n|[ \t])(\d{1,3})[ \t]*\n\s*\n")
    texte = morceaux.get(depart) or ""
    debut_article = _DEBUT_ARTICLE.search(texte)
    pos = debut_article.start() if debut_article else 0
    avant = [int(m.group(1)) for m in marque.finditer(texte[:pos])]
    if avant:
        return avant[-1] + 1
    for n in range(depart - 1, max(depart - 8, -1), -1):
        vus = [int(m.group(1)) for m in marque.finditer(morceaux.get(n) or "")]
        if vus:
            return vus[-1] + 1
    apres = [int(m.group(1)) for m in marque.finditer(texte[pos:])]
    if apres:
        return apres[0]
    return None

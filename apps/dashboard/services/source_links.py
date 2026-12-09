"""
Sources cliquables : transforme les citations [S1], [S2]… produites par le modèle
en liens vers la page « source » (le PDF à la bonne page s'il est disponible,
sinon le texte indexé de la source, avec le passage utilisé mis en évidence).
"""
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode

from django.conf import settings
from django.urls import reverse

_CITATION = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S?\d+)*)\s*\]")


def source_url(src: dict) -> str:
    params = {"kind": src.get("kind", "")}
    for k in ("file", "page", "idx", "chunk", "id"):
        v = src.get(k)
        if v not in (None, ""):
            params[k] = v
    return reverse("dashboard:source") + "?" + urlencode(params)


def link_citations(text: str, sources: list, max_listed: int = 8) -> str:
    """Remplace [S1] / [S1, S3] par des liens Markdown et ajoute la liste des sources citées."""
    if not text or not sources:
        return text or ""
    by_id = {s["sid"]: s for s in sources}
    cited = []

    # Filet de sécurité : si le modèle nomme un texte (« décret 2024-1748 ») sans
    # citer son identifiant, on ajoute la citation après la 1re mention.
    deja = set(re.findall(r"S\d+", " ".join(m.group(1) for m in _CITATION.finditer(text))))
    for src in sources:
        if src["kind"] != "reglementation" or src["sid"] in deja:
            continue
        for num in re.findall(r"\d{4}-\d{2,5}", src.get("file") or ""):
            m = re.search(re.escape(num) + r"[^\s,;.)\]]*", text)
            if m:
                text = text[:m.end()] + f" [{src['sid']}]" + text[m.end():]
                deja.add(src["sid"])
                break

    def _repl(m):
        ids = [("S" + x.strip().lstrip("Ss")) for x in re.split(r"[,;]", m.group(1))]
        liens = []
        for sid in ids:
            src = by_id.get(sid)
            if not src:
                continue
            if sid not in cited:
                cited.append(sid)
            liens.append(f"[{sid[1:]}]({source_url(src)})")
        return ("<sup>" + ", ".join(liens) + "</sup>") if liens else ""

    linked = _CITATION.sub(_repl, text)
    liste = [by_id[s] for s in cited] or [s for s in sources if s["kind"] != "historique"][:max_listed]
    if not liste:
        return linked
    lignes = ["", "", "---", "", "**Sources**" if cited else "**Sources consultées**", ""]
    for s in liste[:max_listed]:
        lignes.append(f"- **{s['sid'][1:]}.** [{s['label']}]({source_url(s)})")
    return linked.rstrip() + "\n".join(lignes)


# ------------------------------------------------------------------ fichiers
def source_dirs():
    base = Path(settings.BASE_DIR)
    defaut = [base / "data" / "sources", base / "data" / "pdfs", base / "data" / "arcop", base / "media" / "documents"]
    extra = [Path(p) for p in getattr(settings, "SOURCE_DIRS", [])]
    return [d for d in extra + defaut if d.is_dir()]


@lru_cache(maxsize=1)
def _index_fichiers():
    index = {}
    for d in source_dirs():
        for f in d.rglob("*"):
            if f.is_file() and f.suffix.lower() in (".pdf", ".docx", ".txt"):
                index.setdefault(f.name.lower(), f)
    return index


def trouver_fichier(nom: str):
    """Chemin local du fichier source (recherche par nom, dossiers autorisés uniquement)."""
    if not nom:
        return None
    nom = Path(nom.replace("\\", "/")).name.lower()
    return _index_fichiers().get(nom)


_BLOC_SOURCES = re.compile(r"\n\s*---\s*\n+\s*\*\*Sources[^*]*\*\*.*\Z", re.S)
_MENTIONS = [
    re.compile(r"\s*<sup>.*?</sup>", re.S),                          # anciennes citations liées
    re.compile(r"\s*\[\s*S\d+(?:\s*[,;]\s*S?\d+)*\s*\]"),            # [S1], [S1, S2]
    re.compile(r"\s*[\[(]\s*(?:Document|Source|Sources|Fichier)\s*:[^\])\n]*[\])]", re.I),
    re.compile(r"\s*\(\s*[,;\s]*\)"),                              # « (,) » laissé après retrait
    re.compile(r"^\s*[-*]?\s*\**(?:Source|Sources)\s*\**\s*:.*$", re.I | re.M),  # lignes « Source : … »
]


def retirer_sources(text: str) -> str:
    """Supprime toute mention de source d'une réponse du chatbot."""
    if not text:
        return text or ""
    text = _BLOC_SOURCES.sub("", text)
    for rx in _MENTIONS:
        text = rx.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()

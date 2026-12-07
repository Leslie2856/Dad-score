"""
Filtre de template pour convertir le markdown généré par le LLM en HTML propre
(listes, gras, tableaux) au lieu de l'afficher en texte brut.
"""
import markdown as md
from django import template
from django.utils.safestring import mark_safe

register = template.Library()


@register.filter(name='markdownify')
def markdownify(text):
    if not text:
        return ""
    html = md.markdown(
        text,
        extensions=['tables', 'fenced_code', 'nl2br', 'sane_lists'],
    )
    return mark_safe(html)


@register.filter(name='sans_sources')
def sans_sources(text):
    """Retire les sources des réponses déjà enregistrées."""
    from apps.dashboard.services.source_links import retirer_sources
    return retirer_sources(text)


@register.filter(name='heure_message')
def heure_message(value):
    """« 2026-11-20T10:03:02.808973+00:00 » -> « 20/11/2026 à 10:03 » (heure locale)."""
    from datetime import datetime
    from django.utils import timezone
    if not value:
        return ""
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return value
    if timezone.is_aware(dt):
        dt = timezone.localtime(dt)
    if dt.date() == timezone.localdate():
        return dt.strftime("Aujourd'hui à %H:%M")
    return dt.strftime("%d/%m/%Y à %H:%M")

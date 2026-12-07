import logging
import os
import sys
import threading

from django.apps import AppConfig

logger = logging.getLogger(__name__)


def _prechauffer():
    """Charge en mémoire, dès le démarrage, tout ce que la 1re analyse chargerait sinon."""
    etapes = [
        ("modèle d'embeddings", "apps.dashboard.services.embedding_model", "get_model"),
        ("corpus FAISS", "apps.dashboard.services.faiss_rag_service", "load_faiss_data"),
        ("compatibilité des index", "apps.dashboard.services.e5_embeddings_service", "check_embeddings_compatibility"),
    ]
    import importlib
    from django.conf import settings
    from pathlib import Path
    if not (Path(settings.BASE_DIR) / "data" / "faiss_rag" / "documents.json").exists():
        logger.warning(
            "Corpus des quotidiens absent (data/faiss_rag) : recherche dans les quotidiens "
            "désactivée. Le reste de DAD-SCORE fonctionne normalement."
        )
        etapes = [e for e in etapes if e[0] not in ("corpus FAISS", "compatibilité des index")]
    for nom, module, fonction in etapes:
        try:
            getattr(importlib.import_module(module), fonction)()
            logger.info("Préchargement %s : OK", nom)
        except Exception as e:  # le préchargement ne doit jamais bloquer le serveur
            logger.warning("Préchargement %s impossible : %s", nom, e)
    try:
        from apps.dashboard.services.embedding_model import embed_query
        from apps.dashboard.services.conformity_checker import REQUETES_CRITERES
        for q in REQUETES_CRITERES:
            embed_query(q)
    except Exception as e:
        logger.warning("Préchauffage des requêtes de conformité impossible : %s", e)


class DashboardConfig(AppConfig):
    default_auto_field = 'django.db.models.BigAutoField'
    name = 'apps.dashboard'
    verbose_name = 'Tableau de bord'

    def ready(self):
        argv = sys.argv
        if len(argv) > 1 and argv[0].endswith('manage.py'):
            if argv[1] != 'runserver':
                return  # migrate, shell, commandes… : pas de préchargement
            if os.environ.get('RUN_MAIN') != 'true':
                return  # processus surveillant de l'autoreload
        threading.Thread(target=_prechauffer, name="prechauffage-modeles", daemon=True).start()

"""
Commande de diagnostic : affiche les extraits réglementaires réellement
retournés par la recherche vectorielle pour un fichier texte donné.

Usage :
    python manage.py debug_conformite_retrieval chemin/vers/test_4_garantie_hors_regle.txt
"""
from django.core.management.base import BaseCommand
from apps.dashboard.services.vector_store import query_collection, REGLEMENTATION_COLLECTION
from apps.dashboard.services.bge_embeddings_service import embed_query as embed_query_bge


class Command(BaseCommand):
    help = "Affiche les hits de REGLEMENTATION_COLLECTION pour un document donné"

    def add_arguments(self, parser):
        parser.add_argument("fichier", type=str)
        parser.add_argument("--n", type=int, default=8)

    def handle(self, *args, **options):
        with open(options["fichier"], encoding="utf-8") as f:
            texte = f.read()

        self.stdout.write(f"--- Requête directe sur le document entier (comme dans check_conformity) ---")
        hits = query_collection(
            REGLEMENTATION_COLLECTION, texte, n_results=options["n"], embed_fn=embed_query_bge
        )
        self._print_hits(hits)

        # Requêtes ciblées par critère, pour comparaison
        requetes_ciblees = {
            "garantie de soumission": "montant garantie de soumission pourcentage taux marché",
            "garantie et demande de cotation": "garantie de soumission obligatoire demande de cotations",
            "procédure vs montant": "seuils procédure passation demande de cotation appel offres",
        }

        for label, q in requetes_ciblees.items():
            self.stdout.write(f"\n--- Requête ciblée : {label} ({q!r}) ---")
            hits = query_collection(
                REGLEMENTATION_COLLECTION, q, n_results=options["n"], embed_fn=embed_query_bge
            )
            self._print_hits(hits)

    def _print_hits(self, hits):
        if not hits:
            self.stdout.write(self.style.WARNING("  Aucun résultat."))
            return
        for h in hits:
            meta = h.get("metadata", {})
            score = h.get("score", h.get("distance", "?"))
            self.stdout.write(f"  [{meta.get('filename', '?')}] score={score}")
            self.stdout.write(f"    {h['text'][:200]}...")
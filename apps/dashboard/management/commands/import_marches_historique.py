"""
Importe marches_publics_normalise.json dans Marche/Lot/Soumission ET les indexe
dans HISTORIQUE_COLLECTION avec le même UUID (cohérence SQL <-> vectoriel).
Usage : python manage.py import_marches_historique --file marches_publics_normalise.json
"""
import json
from django.core.management.base import BaseCommand
from django.db import transaction
from apps.dashboard.models import Marche, Lot, Soumission
from apps.dashboard.services.ingestion_service import index_marche_for_rag


class Command(BaseCommand):
    help = "Importe marches_publics_normalise.json dans Marche/Lot/Soumission + HISTORIQUE_COLLECTION"

    def add_arguments(self, parser):
        parser.add_argument("--file", type=str, required=True)

    def handle(self, *args, **options):
        with open(options["file"], encoding="utf-8") as f:
            data = json.load(f)

        marches = data["marches"]
        crees, deja_existants, erreurs = 0, 0, 0

        for m in marches:
            reference = (m.get("reference") or "").strip()
            entite = (m.get("entite") or "").strip()

            if Marche.objects.filter(reference=reference, entite=entite).exists():
                deja_existants += 1
                continue

            try:
                with transaction.atomic():
                    marche = Marche.objects.create(
                        reference=reference,
                        entite=entite,
                        objet=m.get("objet") or "",
                        type_procedure=m.get("type_procedure") or "",
                        financement=m.get("financement"),
                        nombre_plis=m.get("nombre_plis"),
                        date_depouillement=(m.get("dates") or {}).get("depouillement"),
                        document_source=m.get("document_source") or "",
                        raw_data=m,
                    )
                    for lot_data in m.get("lots") or []:
                        lot = Lot.objects.create(
                            marche=marche,
                            nom_lot=lot_data.get("nom_lot") or "Lot unique",
                            objet=lot_data.get("objet"),
                        )
                        for s in lot_data.get("soumissionnaires") or []:
                            montants = s.get("montants") or {}
                            Soumission.objects.create(
                                lot=lot,
                                nom=(s.get("nom") or "").strip(),
                                ifu=s.get("ifu"),
                                rccm=s.get("rccm"),
                                telephone=s.get("telephone"),
                                representant=s.get("representant"),
                                rang=s.get("rang"),
                                est_attributaire=bool(s.get("est_attributaire")),
                                statut=s.get("statut") or "",
                                observation=s.get("observation"),
                                montant_min=montants.get("ht_lu_min"),
                                montant_max=montants.get("ht_lu_max"),
                            )
                index_marche_for_rag(marche, m)
                crees += 1
            except Exception as e:
                erreurs += 1
                self.stdout.write(self.style.WARNING(f"Erreur sur {reference}: {e}"))

            if crees % 50 == 0 and crees:
                self.stdout.write(f"{crees} marchés importés...")

        self.stdout.write(self.style.SUCCESS(
            f"Import terminé : {crees} créés (+ indexés RAG), {deja_existants} déjà en base, {erreurs} erreurs."
        ))
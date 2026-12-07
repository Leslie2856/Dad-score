"""Ancienne commande, conservée par compatibilité : utilisez rebuild_embeddings."""
from django.core.management import call_command
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Alias de : python manage.py rebuild_embeddings (tous les index)."

    def handle(self, *args, **options):
        call_command("rebuild_embeddings")

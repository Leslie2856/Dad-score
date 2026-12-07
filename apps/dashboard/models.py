"""
Modèles de données pour DAD-SCORE.
"""
from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone
import uuid


class Document(models.Model):
    """
    Modèle pour les documents importés.
    """
    DOCUMENT_TYPES = [
        ('APPEL_OFFRE', 'Appel d\'offre'),
        ('OFFRE', 'Offre de service'),
        ('JURIDIQUE', 'Document juridique'),
        ('RAPPORT', 'Rapport d\'activité'),
        ('AUTRE', 'Autre'),
    ]
    
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='documents')
    nom = models.CharField(max_length=255, verbose_name="Nom du document")
    type_document = models.CharField(max_length=20, choices=DOCUMENT_TYPES, verbose_name="Type")
    fichier = models.FileField(upload_to='documents/%Y/%m/%d/', verbose_name="Fichier")
    contenu_text = models.TextField(blank=True, verbose_name="Contenu texte")
    analyse = models.JSONField(default=dict, blank=True, verbose_name="Analyse")
    anomalies = models.JSONField(default=dict, blank=True, verbose_name="Anomalies")
    statut = models.CharField(max_length=50, default='EN_ATTENTE', verbose_name="Statut")
    date_import = models.DateTimeField(auto_now_add=True, verbose_name="Date d'import")
    date_analyse = models.DateTimeField(null=True, blank=True, verbose_name="Date d'analyse")
    
    class Meta:
        verbose_name = "Document"
        verbose_name_plural = "Documents"
        ordering = ['-date_import']
    
    def __str__(self):
        return f"{self.nom} - {self.get_type_document_display()}"
    
    def est_analyse(self):
        return self.statut == 'ANALYSE'


class Analyse(models.Model):
    """
    Modèle pour stocker les analyses effectuées.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='analyses')
    type_analyse = models.CharField(max_length=50, verbose_name="Type d'analyse")
    resultats = models.JSONField(verbose_name="Résultats")
    score = models.FloatField(null=True, blank=True, verbose_name="Score")
    recommandations = models.JSONField(default=list, blank=True, verbose_name="Recommandations")
    date_creation = models.DateTimeField(auto_now_add=True, verbose_name="Date de création")
    
    class Meta:
        verbose_name = "Analyse"
        verbose_name_plural = "Analyses"
        ordering = ['-date_creation']


class Conversation(models.Model):
    """
    Modèle pour les conversations du chat.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='conversations')
    titre = models.CharField(max_length=255, default="Nouvelle conversation", verbose_name="Titre")
    messages = models.JSONField(default=list, verbose_name="Messages")
    date_creation = models.DateTimeField(auto_now_add=True, verbose_name="Date de création")
    date_modification = models.DateTimeField(auto_now=True, verbose_name="Date de modification")
    
    class Meta:
        verbose_name = "Conversation"
        verbose_name_plural = "Conversations"
        ordering = ['-date_modification']


class Rapport(models.Model):
    """
    Modèle pour les rapports générés.
    """
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='rapports')
    titre = models.CharField(max_length=255, verbose_name="Titre")
    type_rapport = models.CharField(max_length=50, verbose_name="Type de rapport")
    contenu = models.TextField(verbose_name="Contenu")
    donnees = models.JSONField(default=dict, verbose_name="Données source")
    fichier = models.FileField(upload_to='rapports/%Y/%m/%d/', null=True, blank=True, verbose_name="Fichier")
    date_creation = models.DateTimeField(auto_now_add=True, verbose_name="Date de création")
    
    class Meta:
        verbose_name = "Rapport"
        verbose_name_plural = "Rapports"
        ordering = ['-date_creation']
    
    def __str__(self):
        return f"{self.titre} - {self.date_creation.strftime('%d/%m/%Y')}"



class Marche(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.SET_NULL, null=True, blank=True, related_name='marches_importes')
    reference = models.CharField(max_length=255, verbose_name="Référence")
    entite = models.CharField(max_length=255, blank=True, verbose_name="Entité")
    objet = models.TextField(blank=True, verbose_name="Objet")
    type_procedure = models.CharField(max_length=100, blank=True)
    financement = models.CharField(max_length=255, blank=True, null=True)
    nombre_plis = models.IntegerField(null=True, blank=True)
    date_depouillement = models.CharField(max_length=50, blank=True, null=True)
    document_source = models.CharField(max_length=255, blank=True)
    raw_data = models.JSONField(default=dict, blank=True)
    date_import = models.DateTimeField(auto_now_add=True)
    dernier_score_anomalie = models.FloatField(null=True, blank=True)
    dernieres_anomalies = models.JSONField(default=list, blank=True)
    derniere_analyse_date = models.DateTimeField(null=True, blank=True)
    
    class Meta:
        unique_together = [('reference', 'entite')]
        ordering = ['-date_import']

    def __str__(self):
        return f"{self.reference} - {self.entite}"


class Lot(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    marche = models.ForeignKey(Marche, on_delete=models.CASCADE, related_name='lots')
    nom_lot = models.CharField(max_length=255, default="Lot unique")
    objet = models.TextField(blank=True, null=True)

    class Meta:
        unique_together = [('marche', 'nom_lot')]


class Soumission(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    lot = models.ForeignKey(Lot, on_delete=models.CASCADE, related_name='soumissions')
    nom = models.CharField(max_length=255)
    ifu = models.CharField(max_length=50, blank=True, null=True)
    rccm = models.CharField(max_length=50, blank=True, null=True)
    telephone = models.CharField(max_length=50, blank=True, null=True)
    representant = models.CharField(max_length=255, blank=True, null=True)
    rang = models.IntegerField(null=True, blank=True)
    est_attributaire = models.BooleanField(default=False)
    statut = models.CharField(max_length=50, blank=True)
    observation = models.TextField(blank=True, null=True)
    montant_min = models.FloatField(null=True, blank=True)
    montant_max = models.FloatField(null=True, blank=True)

    class Meta:
        unique_together = [('lot', 'nom', 'montant_min', 'montant_max')]

    @property
    def montant_moyen(self):
        vals = [v for v in [self.montant_min, self.montant_max] if v]
        return sum(vals) / len(vals) if vals else None

    def __str__(self):
        return f"{self.nom} ({self.lot.nom_lot})"


class AnalysisTask(models.Model):
    """
    Suivi d'une analyse (détection d'anomalie ou conformité) lancée en
    arrière-plan (thread séparé), pour permettre à l'utilisateur de
    naviguer ailleurs pendant le traitement et revenir voir le résultat
    dès qu'il est prêt, sans dépendre de la session ni de l'onglet resté
    ouvert.
    """
    STATUT_CHOICES = [
        ('EN_COURS', 'En cours'),
        ('TERMINE', 'Terminé'),
        ('ERREUR', 'Erreur'),
    ]
    TYPE_CHOICES = [
        ('ANOMALIE', 'Détection anomalie'),
        ('CONFORMITE', 'Conformité'),
    ]

    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name='taches_analyse')
    type_tache = models.CharField(max_length=20, choices=TYPE_CHOICES)
    statut = models.CharField(max_length=20, choices=STATUT_CHOICES, default='EN_COURS')
    nom_fichier = models.CharField(max_length=255)
    fichier_path = models.CharField(max_length=500, blank=True)
    marche = models.ForeignKey(Marche, on_delete=models.SET_NULL, null=True, blank=True)
    resultat = models.JSONField(default=dict, blank=True)
    marches_similaires = models.JSONField(default=list, blank=True)
    erreur = models.TextField(blank=True)
    date_creation = models.DateTimeField(auto_now_add=True)
    date_fin = models.DateTimeField(null=True, blank=True)

    class Meta:
        verbose_name = "Tâche d'analyse"
        verbose_name_plural = "Tâches d'analyse"
        ordering = ['-date_creation']

    def __str__(self):
        return f"{self.get_type_tache_display()} - {self.nom_fichier} ({self.statut})"
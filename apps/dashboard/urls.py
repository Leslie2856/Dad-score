"""
URLs pour l'application dashboard de DAD-SCORE — accueil, dashboard, détection d'anomalies, chat.
"""
from django.urls import path
from . import views

app_name = 'dashboard'

urlpatterns = [
    path('', views.accueil_view, name='accueil'),
    path('tableau-de-bord/', views.dashboard_view, name='dashboard'),
    path('historique/', views.historique_view, name='historique'),
    path('detection-anomalie/', views.detection_anomalie_view, name='detection_anomalie'),
    path('detection-anomalie/export/excel/<uuid:marche_id>/', views.export_excel_view, name='export_excel'),
    path('detection-anomalie/export/csv/<uuid:marche_id>/', views.export_csv_view, name='export_csv'),
    path('chat/', views.chat_view, name='chat'),
    path('chat/<uuid:conversation_id>/etat/', views.chat_etat_view, name='chat_etat'),
    path('supprimer-conversation/<uuid:conversation_id>/', views.supprimer_conversation, name='supprimer_conversation'),
    path('renommer-conversation/<uuid:conversation_id>/', views.renommer_conversation, name='renommer_conversation'),
    path('conformite/', views.conformite_view, name='conformite'),
    path('tache/<uuid:tache_id>/statut/', views.statut_tache_view, name='statut_tache'),
    path('source/', views.source_view, name='source'),
    path('source/fichier/', views.source_fichier_view, name='source_fichier'),
]
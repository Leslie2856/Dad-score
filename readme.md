# DAD-SCORE

## Description du projet
DAD-SCORE est une application web développée avec Django pour gérer la connexion à un espace d'administration et faciliter l'analyse des données liées aux marchés publics. Le projet intègre une interface d'authentification, un tableau de bord et une architecture organisée en applications Django.

## Installation des dépendances
Pour installer les packages listés dans le fichier requirements.txt, exécutez les commandes suivantes :

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Ensuite, appliquez les migrations :

```bash
python manage.py migrate
```

## Création d'un utilisateur
Pour créer un utilisateur administrateur, exécutez :

```bash
python manage.py createsuperuser
```

Suivez les instructions dans le terminal pour saisir le nom d'utilisateur, l'email et le mot de passe.

## Connexion
La connexion à l'application se fait avec l'adresse email et le mot de passe associé.

Pour démarrer le serveur local :

```bash
python manage.py runserver
```

Puis ouvrez l'adresse suivante dans votre navigateur :

```text
http://127.0.0.1:8002/
```

# DAD-SCORE

Système intelligent de détection d'anomalies et de vérification de conformité réglementaire pour les marchés publics du Burkina Faso.

DAD-SCORE combine :
- une **détection d'anomalies statistique** (écarts de prix, collusion, offres de couverture, rotation d'attributaires),
- une **analyse contextuelle RAG/LLM** (Ollama) appuyée sur la réglementation, l'historique des marchés et un corpus de journaux officiels,
- une **vérification de conformité réglementaire** automatisée,
- un **chat intelligent** connecté à ces mêmes sources,
- un **tableau de bord** avec export Excel des résultats.

---

## Sommaire

1. [Prérequis](#1-prérequis)
2. [Cloner le projet](#2-cloner-le-projet)
3. [Environnement virtuel Python](#3-environnement-virtuel-python)
4. [Installer les dépendances Python](#4-installer-les-dépendances-python)
5. [Installer et configurer Ollama](#5-installer-et-configurer-ollama)
6. [Configurer la base de données Django](#6-configurer-la-base-de-données-django)
7. [Placer les fichiers de données](#7-placer-les-fichiers-de-données)
8. [Indexer les données dans le RAG](#8-indexer-les-données-dans-le-rag)
9. [Lancer le serveur](#9-lancer-le-serveur)
10. [Variables d'environnement (optionnel)](#10-variables-denvironnement-optionnel)
11. [Résumé express (copier-coller)](#11-résumé-express-copier-coller)
12. [Dépannage](#12-dépannage)

---

## 1. Prérequis

- **Python 3.11** (recommandé — le projet a été développé et testé avec cette version)
- **Git**
- **Ollama** installé sur la machine (voir étape 5) — [https://ollama.com](https://ollama.com)
- Environ **5 Go d'espace disque libre** (modèles Ollama + modèles d'embeddings HuggingFace + corpus indexé)
- Une connexion internet pour le premier lancement (téléchargement des modèles d'embeddings HuggingFace, sauf si vous disposez déjà des modèles en local — voir étape 4bis)

---

## 2. Cloner le projet

```bash
git clone <URL_DU_REPO_GITHUB>
cd Projet-Athena-eph
```

---

## 3. Environnement virtuel Python

**Windows (PowerShell) :**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS :**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

## 4. Installer les dépendances Python

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> Le `requirements.txt` fourni couvre l'essentiel (Django, extraction de documents, ChromaDB, embeddings, export Excel, rendu markdown). Si certains paquets manquent après un `git pull` sur une branche plus ancienne, réinstallez-les individuellement :
> ```bash
> pip install chromadb sentence-transformers PyMuPDF PyPDF2 python-docx openpyxl Markdown requests
> ```

### 4bis. (Optionnel mais recommandé) Modèles d'embeddings en local

Par défaut, `sentence-transformers` télécharge automatiquement les modèles depuis HuggingFace au premier lancement (`intfloat/multilingual-e5-base` et `BAAI/bge-m3`), et les met en cache. Si vous voulez éviter ce téléchargement (fonctionnement hors-ligne, ou pour accélérer le premier démarrage), placez les modèles pré-téléchargés dans :

```
data/embedding_model/     ← multilingual-e5-base (corpus PDF)
data/bge_model/           ← BAAI/bge-m3 (réglementation ARCOP)
```

Sinon, ignorez cette étape — le téléchargement se fera automatiquement (nécessite juste une connexion internet la première fois).

---

## 5. Installer et configurer Ollama

1. Téléchargez et installez Ollama : [https://ollama.com/download](https://ollama.com/download)
2. Vérifiez qu'il tourne :
   ```bash
   ollama serve
   ```
   (sur Windows, il démarre souvent automatiquement en arrière-plan — si `ollama serve` renvoie une erreur "port déjà utilisé", c'est bon signe, il tourne déjà)

3. Téléchargez les modèles nécessaires :
   ```bash
   ollama pull qwen2.5:3b
   ollama pull nomic-embed-text
   ```

   > `qwen2.5:3b` est le modèle par défaut configuré (léger, adapté à un poste de développement). Vous pouvez utiliser un autre modèle Ollama (ex : `qwen2.5:7b`, ou un modèle cloud comme `nemotron-3-super:cloud` si vous avez un compte Ollama) en changeant la variable d'environnement `OLLAMA_MODEL` (voir étape 10).
   >
   > `nomic-embed-text` est utilisé pour les embeddings de l'historique des marchés (indépendant des modèles HuggingFace ci-dessus).

---

## 6. Configurer la base de données Django

Depuis la racine du projet (là où se trouve `manage.py`) :

```bash
python manage.py makemigrations
python manage.py migrate
```

Créez un compte administrateur pour vous connecter à la plateforme :

```bash
python manage.py createsuperuser
```

---

## 7. Placer les fichiers de données

Le dépôt Git ne contient pas les fichiers de données volumineux (corpus, embeddings) — ils doivent être transmis séparément (ex : lien de partage, disque partagé) et placés à ces emplacements exacts :

```
data/
├── marches_publics_normalise.json      ← historique structuré des marchés (JSON)
├── faiss_rag/
│   ├── documents.json                  ← corpus PDF (textes des pages)
│   ├── embeddings.npy                  ← embeddings multilingual-e5-base (768 dim)
│   └── metadata.json                   ← métadonnées (nom PDF, page)
└── arcop/
    ├── arcop_embeddings.npy            ← embeddings BGE-M3 (1024 dim)
    └── arcop_metadata.json             ← textes réglementaires (arrêtés, décrets, circulaires)
```

Créez les dossiers si besoin :
```bash
mkdir -p data/faiss_rag data/arcop
```
*(sur Windows PowerShell : `mkdir data\faiss_rag`, `mkdir data\arcop`)*

---

## 8. Indexer les données dans le RAG

Ces commandes ne sont à lancer **qu'une seule fois** (elles remplissent la base vectorielle Chroma et la base SQLite). Elles peuvent prendre plusieurs minutes selon le volume de données.

```bash
# 1. Historique des marchés (SQLite + index vectoriel)
python manage.py import_marches_historique --file data\marches_publics_normalise.json

# 2. Corpus PDF (journaux des marchés publics) — embeddings déjà calculés
python manage.py import_faiss_corpus --dir data\faiss_rag

# 3. Corpus réglementaire ARCOP (arrêtés, décrets, circulaires)
python manage.py import_arcop_corpus --dir data\arcop
```

*(sur Linux/macOS, remplacez les `\` par `/` dans les chemins)*

Vérifiez que chaque commande se termine par un message `Import terminé : ... créés/importés`.

---

## 9. Lancer le serveur

```bash
python manage.py runserver
```

Ouvrez [http://127.0.0.1:8000](http://127.0.0.1:8000) et connectez-vous avec le compte créé à l'étape 6.

---

## 10. Variables d'environnement (optionnel)

Le projet lit ces variables d'environnement si elles sont définies (sinon, valeurs par défaut dans `dad_score/settings.py`) :

| Variable | Défaut | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | URL du serveur Ollama |
| `OLLAMA_MODEL` | `qwen2.5:3b` | Modèle Ollama utilisé pour la génération |

Exemple (PowerShell) :
```powershell
$env:OLLAMA_MODEL = "qwen2.5:7b"
python manage.py runserver
```

⚠️ **Avant tout déploiement en production** : changez `SECRET_KEY` dans `dad_score/settings.py` (actuellement une valeur de développement en clair) et passez `DEBUG = False`.

---

## 11. Résumé express (copier-coller)

Pour quelqu'un qui veut aller vite, une fois les fichiers de données obtenus et placés dans `data/` (étape 7) :

```powershell
git clone <URL_DU_REPO_GITHUB>
cd Projet-Athena-eph
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
ollama pull qwen2.5:3b
ollama pull nomic-embed-text
python manage.py makemigrations
python manage.py migrate
python manage.py createsuperuser
python manage.py import_marches_historique --file data\marches_publics_normalise.json
python manage.py import_faiss_corpus --dir data\faiss_rag
python manage.py import_arcop_corpus --dir data\arcop
python manage.py runserver
```

---

## 12. Dépannage

- **`Unknown command` sur une commande `import_...`** : vérifiez que le fichier correspondant est bien dans `apps/dashboard/management/commands/` (pas dans `services/`), avec un `__init__.py` dans `management/` et dans `management/commands/`.
- **`no such column` après une modification d'un modèle** : relancez `python manage.py makemigrations` puis `python manage.py migrate`.
- **Erreur de connexion Ollama (`dial tcp` / `no such host`)** : vérifiez qu'Ollama tourne (`ollama serve` ou vérifiez qu'il est déjà lancé en arrière-plan) et que `OLLAMA_BASE_URL` pointe vers la bonne adresse.
- **Téléchargement de modèle HuggingFace bloqué / lent** : voir l'étape 4bis pour utiliser des modèles en local.
- **`Failed to send telemetry event` dans les logs** : message inoffensif de ChromaDB, sans impact sur le fonctionnement.

---

## Structure du projet (aperçu)

```
apps/
├── authentication/       # Connexion par email
└── dashboard/
    ├── models.py          # Document, Marche, Lot, Soumission, Conversation...
    ├── views.py           # Accueil, Dashboard, Détection anomalies, Conformité, Chat
    ├── services/          # RAG, détection statistique, extraction, embeddings...
    └── management/commands/  # Commandes d'import (historique, corpus, ARCOP)
data/                      # Fichiers de données (non versionnés — voir étape 7)
rag_store/                 # Base vectorielle Chroma (générée automatiquement)
templates/dashboard/       # Accueil, dashboard, détection, conformité, chat
```

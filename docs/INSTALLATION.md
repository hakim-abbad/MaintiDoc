# Guide d'installation de MaintiDoc

Deux façons d'installer MaintiDoc : **Docker Compose** (recommandé, tout en une commande) ou
**Google Colab** (GPU T4 gratuit, sans rien installer sur son PC).

## 1. Avec Docker Compose

### Prérequis

- Docker Desktop (Windows, macOS) ou Docker Engine 24+ avec le plugin Compose (Linux).
- Environ 25 Go libres : l'image Python (~2,5 Go), les modèles Ollama (~10 Go), l'index Qdrant et le corpus.
- Facultatif : un GPU NVIDIA avec le NVIDIA Container Toolkit. Sans GPU, Ollama tourne sur le processeur (lent).

### Étapes

```bash
git clone https://github.com/hakim-abbad/MaintiDoc.git
cd MaintiDoc
cp .env.example .env
```

Ouvrir `.env` et renseigner au minimum :

| Variable | Rôle | Comment l'obtenir |
|---|---|---|
| `MAINTIDOC_SECRET` | signe les jetons d'approbation et les sessions | `python -c "import secrets; print(secrets.token_hex(32))"` |
| `MAINTIDOC_CLE_BOT` | clé partagée entre l'API et le bot | même commande |
| `TELEGRAM_TOKEN` | jeton du bot (facultatif) | conversation avec `@BotFather` sur Telegram, commande `/newbot` |

Puis :

```bash
docker compose up -d --build                     # Qdrant, Ollama (+ modèles), MCP, API, Streamlit, MLflow
docker compose --profile outils run --rm indexation   # 1re fois : télécharge et indexe les 34 manuels
docker compose exec api python scripts/identites.py demo   # crée 2 comptes de démo (mots de passe affichés)
docker compose --profile bot up -d                # facultatif : bot Telegram
```

Avec un GPU NVIDIA : `docker compose -f compose.yaml -f compose.gpu.yaml up -d`.

Le premier démarrage télécharge les modèles (`ollama-modeles` : bge-m3, qwen3.5:4b, qwen2.5vl:3b) ;
suivre l'avancement avec `docker compose logs -f ollama-modeles`.

### Adresses (toutes liées à 127.0.0.1)

| Service | Adresse |
|---|---|
| Interface Streamlit | http://127.0.0.1:8501 |
| API et documentation interactive | http://127.0.0.1:8000/docs |
| Versions (modèles, prompts, commit) | http://127.0.0.1:8000/version |
| Tableau de bord Qdrant | http://127.0.0.1:6333/dashboard |
| MLflow | http://127.0.0.1:5000 |

### Comptes

```bash
docker compose exec api python scripts/identites.py ajouter amine --nom "Amine B." --role technicien
docker compose exec api python scripts/identites.py lister
docker compose exec api python scripts/identites.py desactiver amine
```

### Arrêter, mettre à jour

```bash
docker compose down                 # arrête ; les volumes (index, modèles, base) sont conservés
git pull && docker compose up -d --build
docker compose down -v              # ATTENTION : supprime aussi les volumes
```

## 2. Sur Google Colab (GPU T4)

Ouvrir `colab/MaintiDoc_Colab.ipynb` dans Colab (Fichier > Importer > GitHub), choisir *Exécution > Modifier le type d'exécution > GPU T4*,
puis *Tout exécuter*. Le notebook installe les dépendances, démarre Ollama, Qdrant, le serveur MCP et
l'API, restaure l'index depuis Google Drive, crée les comptes de démo, et peut lancer le bot Telegram et
le banc de 150 scénarios (étapes 16 et 17). Pour le bot, ajouter le secret Colab `TELEGRAM_TOKEN`
(icône clé à gauche).

## 3. Démonstration sans GPU (sur un PC ordinaire)

Pour montrer le fonctionnement sans Ollama, Qdrant ni GPU : tout le vrai code tourne (API, comptes et
sessions, agent LangGraph avec approbation, serveur MCP, garde-fous). Seuls le LLM, la recherche dans les
manuels et l'analyse de photo donnent des réponses préenregistrées, marquées « [démo] ».

```bash
python scripts/demo_sans_gpu.py              # scénario commenté en 13 étapes dans la console
python scripts/demo_sans_gpu.py --serveur    # API de démo sur le port 8000, comptes affichés
streamlit run scripts/app.py                 # dans un 2e terminal, avec --serveur
```

Les données vont dans un dossier temporaire ; la vraie base n'est pas modifiée.

## 4. Installation manuelle (développement)

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt   # Windows : .venv\Scripts\...
python scripts/serveur_mcp.py &                                       # MCP sur :23000
python -m uvicorn api:app --app-dir scripts --port 8000 &
python -m streamlit run scripts/app.py
python -m unittest discover -s tests                                  # 184 tests, sans GPU ni réseau
```

## Dépannage

| Symptôme | Cause probable | Solution |
|---|---|---|
| `401` sur toutes les routes | pas de jeton, ou jeton expiré (8 h) | se reconnecter |
| `/sante` : Ollama sans modèles | `ollama-modeles` pas terminé | `docker compose logs ollama-modeles` |
| Le bot répond « compte non lié » | compte Telegram pas lié | Streamlit > « Code pour le bot Telegram », puis `/start CODE` |
| `429 Trop de requêtes` | limite par utilisateur (30/min) | attendre une minute, ou `MAINTIDOC_LIMITE_MINUTE` |
| Réponses très lentes | Ollama sur processeur | surcouche `compose.gpu.yaml`, ou Colab |

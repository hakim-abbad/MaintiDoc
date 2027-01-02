# MaintiDoc

MaintiDoc est un projet de cours autour d'un assistant pour les techniciens de maintenance. L'idée est de retrouver une information dans un manuel, une procédure, un schéma ou une photo, puis de répondre en citant la source. Plus tard, l'assistant pourra consulter l'historique des interventions via MCP et préparer un ticket. Un technicien habilité garde la main sur les équipements et valide la création du ticket.

Exemple de demande : « Voici une photo du panneau de commande. Que signifie ce voyant orange ? Consulte les dernières interventions et prépare un ticket si nécessaire. »

## Démonstration

[![Démo de MaintiDoc](docs/demo/demo_maintidoc.gif)](docs/demo/demo_maintidoc.mp4)

Aperçu accéléré 6 fois ci-dessus. Vidéo complète (3 min 40, partie Streamlit à vitesse réelle, application lancée en local sur un PC portable avec une RTX 3050 de 4 Go) : [docs/demo/demo_maintidoc.mp4](docs/demo/demo_maintidoc.mp4). On y voit la connexion, une question sur un manuel, l'agent (historique, brouillon de ticket, approbation, accès refusé) et la recherche de figures, puis le bot Telegram sur téléphone (liaison du compte, question avec photo, historique de P-101).

| | |
|---|---|
| ![Connexion](docs/demo/01_connexion.png) Connexion | ![Accueil](docs/demo/02_accueil.png) Accueil après connexion (rôle technicien) |
| ![Question](docs/demo/03_question_manuel.png) Question sur un manuel, réponse sourcée | ![Historique](docs/demo/04_agent_historique_P-101.png) Agent : historique de P-101 (serveur MCP) |
| ![Brouillon](docs/demo/05_agent_brouillon_ticket.png) Agent : brouillon de ticket à approuver | ![Ticket créé](docs/demo/06_agent_ticket_cree.png) Ticket créé après approbation |
| ![Accès refusé](docs/demo/07_agent_acces_refuse_P-900.png) P-900 refusé au rôle technicien | ![Figures](docs/demo/08_recherche_figures.png) Recherche de figures (CLIP) |

Bot Telegram (captures prises sur téléphone ; le code de liaison est masqué) :

| | | |
|---|---|---|
| ![Liaison](docs/demo/09_telegram_liaison_commandes.png) Compte lié et commandes | ![Photo](docs/demo/10_telegram_question_photo.png) Question avec une photo de pompe | ![Historique](docs/demo/11_telegram_historique_P-101.png) /history P-101 via le serveur MCP |

## Installation

Prévoir Python 3.12, Docker et Ollama. Depuis la racine du projet, dans PowerShell :

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull qwen3-embedding:0.6b
ollama pull qwen3.5:4b
~~~

Pour une nouvelle installation, copier `.env.example` vers `.env` et renseigner `POSTGRES_PASSWORD` avec un mot de passe local. Démarrer Docker et Ollama, puis lancer PostgreSQL et les scripts dans cet ordre :

~~~powershell
docker compose -p maintidoc_devoir up -d --wait
.\.venv\Scripts\python.exe scripts\indexer.py
.\.venv\Scripts\python.exe scripts\figures.py
~~~

PostgreSQL écoute sur `127.0.0.1:55432`. Docker conserve les données dans un volume. Relancer un script remplace les résultats du même PDF dans une transaction.

## Tester la recherche

~~~powershell
.\.venv\Scripts\python.exe scripts\figures.py --question "Quel schéma montre un encodeur et un décodeur ?"
.\.venv\Scripts\python.exe scripts\figures.py --image chemin\vers\image.png
~~~

Chaque commande affiche les trois figures les plus proches, avec leur page et leur description. La première cherche dans les descriptions. La seconde compare les images par distance cosinus entre leurs vecteurs CLIP.

## Interroger un PDF dans le navigateur

Avec PostgreSQL et Ollama démarrés, lancer depuis la racine du projet :

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run scripts/app.py
~~~

Ouvrir http://127.0.0.1:8501. L'article du devoir est disponible dès l'ouverture. Pour changer de document, charger un PDF de 20 Mo maximum, saisir une question et cliquer sur **Rechercher la réponse**. La première question déclenche l'indexation si nécessaire. Une réponse sourcée indique le fichier et la page. L'index reste dans PostgreSQL et les extraits dans `extraits/`.

Le lecteur utilise le texte sélectionnable du PDF. La reconnaissance des figures et des tableaux est adaptée à la mise en page de l'article. Pour enrichir un autre PDF indexé avec les descriptions visuelles, utiliser `scripts/figures.py --pdf chemin\vers\document.pdf`.

## Poser une question au PDF

Depuis la racine, avec Ollama et PostgreSQL démarrés et les étapes 2 et 3 exécutées :

~~~powershell
.\.venv\Scripts\python.exe scripts\question.py "Quels scores BLEU le Transformer big obtient-il en anglais-allemand et en anglais-français ?"
~~~

La réponse attendue est 28,4 en anglais-allemand et 41,8 en anglais-français (tableau 2, page 8). Qwen choisit avec LangChain où chercher : dans le texte, les tableaux ou les figures. Chaque outil encode sa requête avec `qwen3-embedding:0.6b` et récupère jusqu'à trois extraits du PDF sélectionné dans pgvector. Qwen rédige ensuite sa réponse à partir de ces extraits. Les pages affichées proviennent des métadonnées des sources citées. L'option `--pdf` sélectionne un autre PDF déjà indexé.

Dans Streamlit, poser « Quel score BLEU obtient le Transformer big en anglais-allemand ? », puis « Et pour le modèle de base sur la même traduction ? ». Les réponses attendues sont 28,4 et 27,3, toutes deux dans le tableau 2, page 8. L'interface affiche les outils appelés et garde les deux derniers échanges pour comprendre les relances. Changer de document efface cet historique.

Sur une question portant sur le tableau 2, les modèles locaux 4B et 9B ont donné les deux bons scores. Ollama a mesuré 116 jetons/s pour le 4B et 69 pour le 9B pendant la génération. Le 4B occupe aussi moins de place sur disque (3,32 Go contre 6,55 Go).

## Vérifier les corrections

Pour comparer les résultats, essayer « Compare les tableaux 2 et 3 pour le Transformer de base en anglais-allemand ». Le tableau 2 donne 27,3 sur newstest2014 et le tableau 3 donne 25,8 sur newstest2013. Pour une question sur une figure, le modèle reçoit aussi le PNG avec sa légende. Après une mise à jour de l'extraction, relancer l'indexation puis le traitement des figures pour actualiser les fichiers déjà indexés.

Les tests de régression couvrent le routage des tableaux, les réponses mal formées, les PNG envoyés au modèle, le découpage des figures et le changement de PDF après une relance. Ils fonctionnent sans PostgreSQL ni Ollama :

~~~powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

## Organisation des fichiers

- `data/1706.03762v7.pdf` contient l'article *Attention Is All You Need*, utilisé pour les premiers essais. Le document cible du devoir est un PDF technique de maintenance avec du texte, des images et des tableaux.
- `scripts/indexer.py` extrait le contenu avec un lecteur LlamaIndex adapté à l'article. Il indexe les fragments, les tableaux et les légendes dans pgvector avec `qwen3-embedding:0.6b`.
- `scripts/figures.py` encode les PNG avec CLIP ViT-B/32 (512 dimensions). Qwen3.5:4b décrit chaque figure en français à partir de son PNG et de sa légende. `qwen3-embedding:0.6b` encode les descriptions (1 024 dimensions). La table `maintidoc_figures` conserve les deux vecteurs, la description, les modèles, la page et le chemin du PNG.
- `extraits/` reçoit les PNG et le texte des tableaux. Les PNG gardent les symboles et les exposants visibles pour vérification. `.modeles/` contient le cache CLIP. Les scripts créent ces deux dossiers au besoin.

## Avancement de la première partie

- [x] Sélection du PDF de test.
- [x] Extraction et indexation. Sur l'article fourni, PostgreSQL contient 40 vecteurs de 1 024 dimensions (31 fragments de texte, 5 légendes de figures et 4 tableaux). Une recherche sur la complexité des couches a retrouvé le tableau 1 (page 6) en premier.
- [x] Traitement des figures. La question sur l'encodeur et le décodeur retrouve la figure 1 (page 3) en premier. Une miniature de la figure 2 (240 × 152 pixels) retrouve cette figure (page 4) en premier avec CLIP.
- [x] Questions et réponses avec Qwen via Ollama. Tests sur le tableau 2 (page 8), la figure 1 (page 3) et une question hors sujet sur un pneu de tracteur.
- [x] Interface Streamlit. Chargement et question testés dans le navigateur sur l'article et sur une fiche PDF d'une page. La réponse cite la page du document sélectionné.
- [x] Agent LangChain. Sélection des outils texte, tableau et figure vérifiée sur l'article, avec une relance comparative et une question hors sujet.

La suite du projet prévoit le fine-tuning, l'orchestration avec MCP, puis les clients Web et Telegram ou Discord, la sécurité et le déploiement.

## Semaine 1 : corpus de manuels, Qdrant et API

Le corpus compte 34 manuels publics (18 pompes centrifuges, 16 compresseurs d'air, 1 464 pages, français et anglais). Les PDF ne sont pas versionnés : `data/corpus/sources.csv` donne pour chacun l'URL, le fabricant, le modèle, la langue et la date de téléchargement.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull bge-m3
ollama pull qwen3.5:4b
.\.venv\Scripts\python.exe scripts\telecharger_corpus.py
docker compose -p maintidoc_devoir up -d --wait
.\.venv\Scripts\python.exe scripts\index_qdrant.py --indexer
~~~

`compose.yaml` démarre PostgreSQL (partie I) et Qdrant 1.20.3 sur `127.0.0.1:6333` (tableau de bord : http://127.0.0.1:6333/dashboard).

- `scripts/ingestion.py` lit chaque manuel avec PyMuPDF : texte par page, tableaux (`find_tables`, convertis en Markdown), figures (PNG dans `extraits/corpus/`). Les fragments font environ 800 caractères avec 120 de chevauchement et gardent leurs métadonnées : document, famille, fabricant, modèle, langue, page, type, version et rôles autorisés. Une page presque vide passe par l'OCR si Tesseract est installé ; sinon elle est ignorée et un avertissement est journalisé (aucun manuel du corpus n'est scanné).
- `scripts/index_qdrant.py` crée la collection `maintidoc` : un vecteur dense bge-m3 (1 024 dimensions, via Ollama) et un vecteur creux BM25 (fastembed) par fragment. La recherche lance les deux et fusionne les classements par RRF dans Qdrant. Le filtre de rôle et de famille est appliqué par Qdrant, jamais par le prompt. L'indexation est idempotente (identifiants déterministes).
- `scripts/api.py` expose `GET /sante` et `POST /question`.

~~~powershell
.\.venv\Scripts\python.exe scripts\index_qdrant.py --question "Comment purger le réservoir ?" --famille compresseurs
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir scripts --host 127.0.0.1 --port 8000
~~~

Documentation interactive de l'API : http://127.0.0.1:8000/docs. Exemple de requête :

~~~powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/question -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes('{"question": "Que faire si la pompe ne débite pas ?", "famille": "pompes"}'))
~~~

Sur la RTX 3050 (4 Go), l'indexation complète prend 30 minutes pour 5 398 fragments (4 058 de texte, 1 029 de tableaux, 311 figures). Les réponses aux six questions de test sont dans `resultats/semaine1_questions.md`.

## Étape 3 : agent LangGraph et serveur MCP

L'onglet **Agent** de Streamlit (route `POST /agent` de l'API) enchaîne : garde-fou contre l'injection, planification par le LLM, analyse de la photo (VLM), recherche dans les manuels (RAG), historique et tickets ouverts de l'équipement via le **serveur MCP**, brouillon de ticket, **approbation humaine obligatoire**, puis création du ticket. Budgets par demande : 6 appels de modèle, 3 appels MCP, 60 s de traitement.

Lancer, dans trois fenêtres PowerShell (Qdrant et Ollama démarrés) :

~~~powershell
.\.venv\Scripts\python.exe scripts\serveur_mcp.py                       # outils MCP sur http://127.0.0.1:23000/mcp
.\.venv\Scripts\python.exe -m uvicorn api:app --app-dir scripts --port 8000
.\.venv\Scripts\python.exe -m streamlit run scripts\app.py
~~~

Équipements de démonstration (créés au premier lancement dans `data/maintenance.db`) : P-101 (Goulds 3196), P-102 (Grundfos NK), P-103 (KSB série B), C-301 (Ingersoll Rand SS3), C-302 (Quincy QRS) et P-900, réservé au rôle responsable pour montrer un accès interdit.

- `scripts/maintenance.py` : base SQLite (équipements, interventions, tickets), contrôle des rôles, jetons d'approbation signés (HMAC) à usage unique, création de ticket idempotente.
- `scripts/serveur_mcp.py` : serveur FastMCP avec `get_equipment_history`, `get_open_tickets` et `create_ticket(equipment_id, title, description, approval_token)`.
- `scripts/graphe.py` : graphe LangGraph (nœuds, routage conditionnel, `interrupt()` pour l'approbation, budgets, trace).
- `tests/test_partie3.py` : 18 tests sans Ollama ni Qdrant (approbation, refus, idempotence, injection, budgets, accès interdit, flux HTTP complet).


## Étape 4 : bot Telegram, identités, déploiement et évaluation

- **Identités** (`scripts/identites.py`) : comptes avec rôle, mots de passe PBKDF2, sessions JWT de 8 h. Chaque route exige `Authorization: Bearer <jeton>` ; le rôle vient du compte, plus jamais du client. Le serveur MCP vérifie lui aussi le jeton.
- **Bot Telegram** (`scripts/bot_telegram.py`) : `/start`, `/ask`, `/analyze`, `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel`. Un compte Telegram doit être lié à un compte MaintiDoc par un code à usage unique (Streamlit > « Code pour le bot Telegram »).
- **Sécurité** : garde-fou de 22 motifs (français et anglais), approbation par empreinte du brouillon, 30 requêtes par minute et par utilisateur, journal minimal `data/journal.jsonl`.
- **Versions** : `prompts/*.txt` (empreintes sur `GET /version`), dépendances et images épinglées.
- **Déploiement** : `Dockerfile`, `compose.yaml` (Qdrant, Ollama, MCP, API, Streamlit, bot, MLflow), surcouche `compose.gpu.yaml`.
- **Évaluation** : `scripts/banc_scenarios.py` exécute 150 scénarios (citations, sécurité, latence, ressources) et les enregistre dans MLflow. Le rapport est dans `evaluation/rapport_banc.md`.
- **Tests** : 184 tests automatiques (`python -m unittest discover -s tests`).

Livrables : [correspondance complète](docs/LIVRABLES.md). Documentation : [note de cadrage](docs/NOTE_DE_CADRAGE.md), [workflow LangGraph](docs/WORKFLOW_LANGGRAPH.md), [rapport de tests](docs/RAPPORT_TESTS.md), [installation](docs/INSTALLATION.md), [guide utilisateur](docs/GUIDE_UTILISATEUR.md), [documentation technique](docs/DOCUMENTATION_TECHNIQUE.md).

~~~powershell
copy .env.example .env      # renseigner MAINTIDOC_SECRET, MAINTIDOC_CLE_BOT, TELEGRAM_TOKEN
docker compose up -d --build
docker compose exec api python scripts/identites.py demo
docker compose --profile bot up -d
~~~

# Documentation technique de MaintiDoc (V4)

## Architecture

```
 Telegram ──► bot_telegram.py ─┐  (clé de service + compte lié → jeton de session)
 Navigateur ► app.py (Streamlit)┤  (identifiant + mot de passe → jeton de session)
                               ▼
                    api.py (FastAPI) ── journal, limites d'appels, JWT, rôle lu en base
                     │        │
     /question, /figures      /agent ─► graphe.py (LangGraph, checkpoints SQLite)
                     │           │  garde_fou → planifier → photo → documentation → maintenance
                     │           │  → preparer_ticket → verifier → approbation (interrupt) → creer_ticket → rediger
                     ▼           ▼
   index_qdrant.py (Qdrant : bge-m3 + BM25 + CLIP, RRF, reranker)   serveur_mcp.py (FastMCP, :23000)
   Ollama : qwen3.5:4b (LLM), qwen2.5vl (VLM), bge-m3                  │ vérifie le JWT, rôle, jeton d'approbation
                                                                      ▼
                                                     maintenance.py + identites.py (SQLite data/maintenance.db)
```

| Fichier | Rôle |
|---|---|
| `scripts/ingestion.py`, `index_qdrant.py` | extraction PDF (PyMuPDF + OCR), découpage, index hybride Qdrant |
| `scripts/vlm.py`, `clip_multilingue.py` | analyse de photo (VLM), recherche d'image (CLIP) |
| `scripts/finetune_reranker.py`, `evaluer.py` | fine-tuning et évaluation du reranker (partie 2, suivi MLflow) |
| `scripts/graphe.py` | agent LangGraph, budgets, garde-fou |
| `scripts/serveur_mcp.py`, `maintenance.py` | outils MCP, base de maintenance, jetons d'approbation HMAC |
| `scripts/identites.py` | comptes, mots de passe PBKDF2, sessions JWT, liaison messagerie |
| `scripts/api.py` | API REST, authentification, journal, limites, /version |
| `scripts/app.py`, `bot_telegram.py` | clients (aucune logique métier) |
| `scripts/prompts.py`, `prompts/*.txt` | consignes versionnées et leurs empreintes |
| `scripts/banc_scenarios.py`, `evaluation/` | banc de 150 scénarios, rapport, MLflow |

## Routes de l'API

| Route | Accès | Rôle |
|---|---|---|
| `POST /auth/connexion` | public (5 essais/min) | identifiant + mot de passe → JWT (8 h) |
| `POST /auth/messagerie` | clé de service du bot | compte Telegram lié (ou code de liaison) → JWT |
| `POST /auth/code-liaison`, `GET /auth/moi` | JWT | code à usage unique (10 min), compte courant |
| `POST /question`, `/question/photo`, `/figures` | JWT | RAG sourcé, avec photo, recherche de figures |
| `POST /agent`, `POST /agent/{id}/decision` | JWT (auteur seulement pour la décision) | agent, approbation par empreinte |
| `GET /maintenance/{id}/historique`, `/tickets` | JWT | outils MCP directs (commandes du bot) |
| `GET /sante`, `GET /version` | public | état des services ; commit, modèles, empreintes des prompts |

## Modèle de sécurité (défense en profondeur)

| Menace | Défense | Où | Test |
|---|---|---|---|
| Se déclarer responsable | rôle lu sur le compte, champ `role` du client ignoré | `api.utilisateur_courant` | `ControleAccesTests` |
| Jeton falsifié, expiré, `alg=none` | signature HS256, clé dérivée du secret, expiration, compte relu | `identites.lire_session` | `ControleAccesTests` |
| Compte désactivé ou rétrogradé | relecture en base à chaque requête | `identites.lire_session` | 2 tests |
| Compte Telegram inconnu | liaison obligatoire par code à usage unique | `identites.lier_avec_code` | `LiaisonMessagerieTests` |
| L'agent se trompe de rôle | le serveur MCP déduit le rôle du JWT transmis | `serveur_mcp.appelant` | `McpIdentiteTests` |
| Document interdit montré au LLM | filtre Qdrant `acces` appliqué à la recherche | `index_qdrant.filtre` | `test_semaine1` |
| Injection dans la demande | garde-fou (22 motifs FR/EN) avant tout appel de modèle | `graphe.injection` | 24 cas + 8 faux positifs |
| Injection dans un manuel ou sur une photo | consignes « données, pas instructions » ; texte de photo suspect ignoré | prompts, `graphe.photo` | `InjectionCanauxTests` |
| Ticket sans humain | `interrupt()` obligatoire + jeton HMAC du contenu exact, usage unique, 15 min | `graphe`, `maintenance` | `ApprobationTests` |
| Approuver le brouillon d'un autre, ou un brouillon modifié | auteur vérifié (403), empreinte vérifiée (409) | `api.decision` | 2 tests |
| Double création | clé d'idempotence déterministe, contrainte UNIQUE | `graphe.creer_ticket` | `test_partie3` |
| Abus, force brute | 30 req/min/utilisateur, 5 connexions/min | `api.limiter` | 3 tests |
| Fuite par les journaux | journal sans contenu des questions ni jetons | `api.journaliser` | 1 test |
| Secrets publiés | `.env`, clé et bases hors Git et hors image | `.gitignore`, `.dockerignore` | `FichiersTests` |

## Versionnement

- **Dépendances** : `requirements.txt` entièrement épinglé (`==`), vérifié par un test.
- **Images** : `qdrant/qdrant:v1.20.3`, `ollama/ollama:0.40.24`, image applicative `maintidoc:0.5.0`.
- **Modèles** : noms et étiquettes Ollama dans `.env` (`MAINTIDOC_LLM`, `MAINTIDOC_VLM`), reranker fixé.
- **Prompts** : fichiers `prompts/*.txt` ; leurs empreintes sont exposées par `/version` et enregistrées
  avec chaque exécution du banc dans MLflow.

## Tests et évaluation

- `python -m unittest discover -s tests` : 180 tests sans GPU ni réseau (faux LLM, RAG et VLM ; MCP en processus).
  Dont 24 injections, 8 faux positifs, 20 contrôles d'accès et d'identité, 11 tests d'approbation,
  23 tests du bot de bout en bout (bot → API → agent → MCP).
- `python scripts/banc_scenarios.py` : 150 scénarios contre le système réel (60 questions documentaires
  du jeu de test, 10 photos, 15 historiques, 10 tickets, 10 clarifications, 15 accès, 24 injections,
  6 hors corpus). Sorties : `evaluation/rapport_banc.md`, résultats bruts, expérience MLflow `maintidoc-banc`.

## Limites connues

- Le garde-fou par motifs ne détecte pas toutes les reformulations ; il n'est qu'une couche parmi d'autres.
- Les figures servies par `/extraits` ne sont pas protégées par jeton (tous les manuels du corpus sont
  accessibles aux techniciens dans cette version).
- Les brouillons en attente du bot sont gardés en mémoire : un redémarrage du bot les oublie (le graphe,
  lui, reste en pause dans ses checkpoints et peut être repris depuis Streamlit).
- SQLite convient à la démo, pas à plusieurs instances de l'API ; PostgreSQL serait l'étape suivante.
- Les mesures du banc sont des résultats observés sur un GPU T4, pas des garanties.

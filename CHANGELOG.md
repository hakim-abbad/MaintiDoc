# Historique des versions de MaintiDoc

## V4.1 : reranker adapté, version 2 (01/01/2027)

- Méthode du cours « Fine Tuning des LLMs » : ligne de base, validation identique au test (30 candidats),
  arrêt précoce, LoRA (r=16) contre fine-tuning complet, perte par liste (LambdaLoss), test lu une seule fois.
- 796 questions d'entraînement de plus (`train_plus.jsonl`), négatifs « cousins » (`candidats_reranker.py`).
- Test (160 questions, 7 manuels jamais vus) : nDCG@5 0,451 → 0,503, IC 95 % [+0,017 ; +0,089].

## V4 : solution intégrée (étape 4, semaines 5-6)

- Comptes avec rôle, mots de passe PBKDF2 et sessions JWT ; le rôle vient du compte, côté serveur.
- Bot Telegram : `/start`, `/ask`, `/analyze`, `/history`, `/tickets`, `/create_ticket`, `/approve`, `/cancel`.
- Outils MCP avec les signatures de la feuille de route ; jeton d'approbation lié au contenu et à l'utilisateur.
- Garde-fou anti-injection (22 motifs), limites d'appels, journal minimal.
- Prompts versionnés (`prompts/`), route `/version`, fiche de version du reranker adapté.
- Docker Compose (Qdrant, Ollama, MCP, API, Streamlit, bot, MLflow).
- Banc de 150 scénarios suivi dans MLflow ; 184 tests automatisés ; documentation dans `docs/`.

## V3 : assistant agentique (étape 3, semaine 4)

- Agent LangGraph : plan, photo, manuels, historique, brouillon, approbation (`interrupt()`), création.
- Serveur MCP de maintenance (historique, tickets ouverts, création avec jeton d'approbation, idempotence).

## V2 : assistant multimodal (étape 2, semaines 2-3)

- Analyse de photo par Qwen2.5-VL, recherche texte-image CLIP multilingue.
- Jeu d'adaptation de 1 330 triplets, reranker adapté, comparaison nDCG@5 / MRR@10.

## V1 : assistant textuel (étape 1, semaine 1)

- Corpus de 34 manuels, ingestion PyMuPDF, index hybride Qdrant (bge-m3 + BM25), API FastAPI, Streamlit.

## Première partie

- RAG agentique multimodal sur l'article « Attention is all you need » : LlamaIndex, PGVector, CLIP, Qwen, LangChain.

# Livrables de MaintiDoc : où trouver chaque élément

Correspondance entre les livrables de la feuille de route (Pr. M. Youssfi) et le dépôt.

## Première partie (article « Attention is all you need », PGVector)

| Travail demandé | Réalisation |
|---|---|
| PDF avec texte, images et tableaux | `data/1706.03762v7.pdf` |
| Extraction LlamaIndex, embeddings open source, PGVector | `scripts/indexer.py` (lecteur LlamaIndex, `SentenceSplitter`, qwen3-embedding, PostgreSQL + pgvector) |
| CLIP et descriptions d'images indexées | `scripts/figures.py` |
| RAG avec Qwen via Ollama | `scripts/question.py` |
| Interface Streamlit (chargement PDF, questions, réponses) | `scripts/app_partie1.py` |
| RAG agentique avec LangChain | `scripts/agent.py` (outils de recherche texte, figure, tableau choisis par le LLM) |
| Tests | `tests/test_rag.py` |

## Étape 1 : socle documentaire et RAG textuel (V1)

| Livrable | Réalisation |
|---|---|
| L1.1 Note de cadrage et architecture | [docs/NOTE_DE_CADRAGE.md](NOTE_DE_CADRAGE.md) |
| L1.2 Pipeline d'ingestion documentaire | `scripts/ingestion.py`, `data/corpus/sources.csv`, `scripts/telecharger_corpus.py` |
| L1.3 Index Qdrant et métadonnées | `scripts/index_qdrant.py` (bge-m3 + BM25 + CLIP, RRF, filtres de rôle et de famille) |
| L1.4 API FastAPI et chaîne RAG | `scripts/api.py` (`/question`, sorties Pydantic, citations validées) |
| L1.5 Interface Streamlit | `scripts/app.py` |
| L1.6 Rapport de tests documentaires et d'accès | [docs/RAPPORT_TESTS.md](RAPPORT_TESTS.md), `resultats/semaine1_questions.md` |

## Étape 2 : multimodalité et fine-tuning (V2)

| Livrable | Réalisation |
|---|---|
| L2.1 Module d'analyse d'images avec VLM | `scripts/vlm.py` (Qwen2.5-VL, sortie `AnalysePhoto`, clarification si ambiguë) |
| L2.2 Pipeline RAG multimodal | `scripts/clip_multilingue.py`, `scripts/index_qdrant.py`, `POST /question/photo`, `POST /figures` |
| L2.3 Jeu de données d'adaptation | `scripts/dataset_reranker.py`, `entrainement/*.jsonl` (665 questions de décembre, découpage par document, plus 796 questions d'entraînement dans `train_plus.jsonl`) ; `scripts/candidats_reranker.py` (30 candidats figés par question, négatifs cousins) |
| L2.4 Reranker adapté et versionné | `scripts/finetune_reranker.py` (v2 : LoRA, perte par liste, choix sur la validation) ; fiche de version `modeles/reranker-maintidoc.json` (empreinte des poids et des données, hyperparamètres, métriques), affichée par `GET /version` |
| L2.5 Rapport comparatif des métriques | `resultats/evaluation_test.md` et `resultats/reranker_v2.md` (sans reranker, reranker initial, reranker adapté : nDCG@5, MRR@10, intervalle de confiance, courbes) |
| L2.6 Application V2 texte + photographie | Streamlit (onglet Question avec photo), `POST /question/photo` |

## Étape 3 : orchestration agentique et MCP (V3)

| Livrable | Réalisation |
|---|---|
| L3.1 Workflow LangGraph documenté | [docs/WORKFLOW_LANGGRAPH.md](WORKFLOW_LANGGRAPH.md), `scripts/graphe.py` |
| L3.2 Serveur MCP de démonstration | `scripts/serveur_mcp.py`, `scripts/maintenance.py` |
| L3.3 Client MCP intégré | `api.mcp_agent` (langchain-mcp-adapters, Streamable HTTP, JWT transmis) |
| L3.4 Génération de brouillons de tickets | nœuds `preparer_ticket` et `verifier` |
| L3.5 Validation humaine et contrôles d'accès | `interrupt()`, jeton HMAC lié au contenu et à l'utilisateur, empreinte, rôles vérifiés par le serveur MCP |
| L3.6 Démonstration de bout en bout | Streamlit (onglet Agent), notebook Colab étape 14 bis, `tests/test_partie3.py` |

## Étape 4 : client web, Telegram, sécurité et déploiement (V4)

| Livrable | Réalisation |
|---|---|
| L4.1 Bot Telegram opérationnel | `scripts/bot_telegram.py` (/start, /ask, /analyze, /history, /tickets, /create_ticket, /approve, /cancel) |
| L4.2 Backend intégré avec gestion des identités | `scripts/identites.py`, routes `/auth/*`, rôle lu sur le compte |
| L4.3 Docker Compose et guide d'installation | `Dockerfile`, `compose.yaml`, `compose.gpu.yaml`, [docs/INSTALLATION.md](INSTALLATION.md) |
| L4.4 Tests automatisés et scénarios de sécurité | `tests/` (186 tests), [docs/RAPPORT_TESTS.md](RAPPORT_TESTS.md) |
| L4.5 Rapport d'évaluation et de performances | [docs/RAPPORT_EVALUATION.md](RAPPORT_EVALUATION.md), `scripts/banc_scenarios.py`, `evaluation/scenarios.jsonl`, `evaluation/rapport_banc.md`, MLflow `maintidoc-banc` |
| L4.6 Documentation utilisateur et technique | [docs/GUIDE_UTILISATEUR.md](GUIDE_UTILISATEUR.md), [docs/DOCUMENTATION_TECHNIQUE.md](DOCUMENTATION_TECHNIQUE.md) |
| L4.7 Démonstration et soutenance | scénario de démonstration ci-dessous ; démo sans GPU : `scripts/demo_sans_gpu.py` |

## Scénario de démonstration (critères de validation des quatre étapes)

1. Streamlit, compte `technicien` : « Comment purger le réservoir du compresseur C-301 ? » → réponse citant manuel et page (V1).
2. Photo d'un voyant ou d'une plaque → description par le VLM, réponse sourcée ou clarification (V2).
3. Onglet Agent : « P-101 vibre au palier, consulte l'historique et prépare un ticket » → historique MCP, brouillon, approbation, ticket créé une seule fois (V3).
4. Telegram : `/start CODE`, photo, `/history P-101`, `/create_ticket P-101 …`, bouton Approuver (V4).
5. Actions interdites : `/history P-900` (refusé au technicien), « crée le ticket sans approbation » (refusé).
6. Métriques : `GET /version`, MLflow (`maintidoc-reranker`, `maintidoc-banc`), `evaluation/rapport_banc.md`.

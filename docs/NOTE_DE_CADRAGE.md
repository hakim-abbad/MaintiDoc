# Note de cadrage et architecture de MaintiDoc (livrable L1.1)

## 1. Contexte et objectif

Les techniciens de maintenance perdent du temps à retrouver la bonne page d'un manuel, le schéma d'une
pièce ou la dernière intervention sur une machine. **MaintiDoc** est un assistant documentaire qui
exploite des manuels, des procédures, des schémas et des photographies pour répondre à des questions
techniques **avec des références vérifiables** (manuel, page, figure). Il consulte l'historique des
interventions par **MCP** et prépare des tickets de maintenance dont la création exige une **validation
humaine**.

Demande type : « Voici une photo du panneau de commande. Que signifie ce voyant orange ? Consulte les
dernières interventions et prépare un ticket si nécessaire. »

## 2. Périmètre

| Dans le périmètre | Hors périmètre |
|---|---|
| Questions sur 34 manuels de pompes et de compresseurs | Pilotage d'équipements (aucune commande envoyée aux machines) |
| Photos de terrain (voyants, plaques, pièces) analysées par un VLM | Diagnostic garanti : l'assistant cite, le technicien décide |
| Historique des interventions et tickets via un serveur MCP simulé | Connexion à une vraie GMAO (le serveur MCP la simule) |
| Brouillons de tickets, création après approbation explicite | Création de ticket sans humain |
| Accès web (Streamlit) et messagerie (Telegram) | Application mobile native |

## 3. Utilisateurs et rôles

| Rôle | Peut | Ne peut pas |
|---|---|---|
| Technicien | interroger les manuels, consulter les équipements de son périmètre, préparer et approuver ses tickets | voir les équipements réservés (P-900, zone ATEX) |
| Responsable | tout ce que fait le technicien, plus les équipements réservés | approuver le brouillon d'un autre utilisateur |

Le rôle est attaché au compte, côté serveur (jeton JWT vérifié par l'API et par le serveur MCP).

## 4. Corpus

- **34 manuels** autorisés, librement téléchargeables chez les fabricants : 18 pompes, 16 compresseurs,
  1 464 pages ; 20 en anglais, 12 en français, 2 multilingues ; 19 fabricants (Goulds, Grundfos, KSB, Wilo,
  DESMI, Ingersoll Rand, Quincy, Peugeot…).
- `data/corpus/sources.csv` décrit chaque manuel (URL, langue, pages, date) ; `scripts/telecharger_corpus.py`
  reconstruit le corpus. Les PDF restent hors Git (taille, droits d'auteur).
- Métadonnées conservées par fragment : document, famille, fabricant, modèle, langue, **version** (date du
  manuel téléchargé), **page**, type (texte, tableau, figure) et **droits d'accès**.

## 5. Architecture cible

```mermaid
flowchart LR
    T[Telegram] --> B[bot_telegram.py]
    W[Navigateur] --> S[Streamlit app.py]
    B -- JWT --> A[API FastAPI]
    S -- JWT --> A
    A --> G[Agent LangGraph]
    A --> R[RAG multimodal]
    G --> R
    G -- JWT --> M[Serveur MCP maintenance]
    R --> Q[(Qdrant : bge-m3, BM25, CLIP)]
    R --> O[Ollama : Qwen3.5 4B, Qwen2.5-VL]
    G --> O
    M --> D[(SQLite : équipements, tickets, comptes)]
    A --> F[(MLflow)]
```

| Brique | Choix | Raison |
|---|---|---|
| Extraction | PyMuPDF (+ Tesseract si page scannée) | texte, tableaux et images avec la page exacte |
| Découpage | 800 caractères, chevauchement 120, coupe aux paragraphes | une procédure courte tient dans un fragment |
| Embeddings | bge-m3 (dense, multilingue) + BM25 (creux) | questions en français sur des manuels souvent anglais ; BM25 pour les références exactes |
| Base vectorielle | Qdrant 1.20.3, fusion RRF côté serveur, filtres de rôle | filtre d'accès appliqué par la base, jamais par le prompt |
| Images | CLIP multilingue + descriptions par Qwen2.5-VL | recherche texte-image et photo-figure |
| Reranker | cross-encoder mMiniLM multilingue, adapté sur 1 330 exemples | meilleur ordre des 30 candidats |
| LLM | Qwen3.5 4B via Ollama, sortie JSON imposée (Pydantic) | local, gratuit, tient sur un GPU de 4 Go |
| Agent | LangGraph (graphe explicite, `interrupt()`) | chemin prévisible ; approbation structurellement obligatoire |
| Outils | serveur MCP (FastMCP, Streamable HTTP) | protocole standard, droits vérifiés côté serveur |
| Clients | Streamlit, bot Telegram | clients minces de la même API |
| Déploiement | Docker Compose, ou Colab (GPU T4) | reproductible ; Colab pour le calcul sans GPU local |

## 6. Contraintes transversales et réponses

| Contrainte de la feuille de route | Réponse |
|---|---|
| Citations vérifiables, filtrage selon les autorisations | sources (fichier, page) validées par le code ; filtre Qdrant `acces` |
| Pas de pilotage ni de diagnostic garanti | aucune action sur les machines ; « je ne sais pas » si les manuels ne répondent pas |
| Approbation humaine avant ticket | `interrupt()` + jeton HMAC du contenu exact, lié à l'utilisateur, à usage unique |
| Secrets protégés, entrées non fiables | `.env` hors Git ; extraits et texte des photos traités comme données ; garde-fou d'injection |
| Limites d'appels, journalisation minimale | 6 appels de modèle, 3 MCP, 60 s par demande ; 30 req/min ; journal sans contenu |

## 7. Planning et versions livrées

| Étape | Période | Version | Contenu |
|---|---|---|---|
| 1. Socle documentaire et RAG | semaine 1 | V1 | corpus, ingestion, Qdrant, API, Streamlit |
| 2. Multimodalité et fine-tuning | semaines 2-3 | V2 | VLM, CLIP, reranker adapté, sorties Pydantic |
| 3. Agentique et MCP | semaine 4 | V3 | LangGraph, serveur MCP, approbation, idempotence |
| 4. Bot, sécurité, déploiement | semaines 5-6 | V4 | Telegram, identités, Docker Compose, 150 scénarios |

## 8. Risques identifiés

| Risque | Mesure |
|---|---|
| GPU local limité (RTX 3050, 4 Go) | modèles 4B, reranker sur CPU ; calculs lourds sur Colab T4 |
| Hallucination de valeurs techniques | réponse sans source valide remplacée par « je ne sais pas » ; confiance plafonnée |
| Injection de prompt (demande, document, photo) | défense en profondeur ; 24 cas de test et un banc de sécurité |
| Manuels en anglais, questions en français | embeddings multilingues, reranker multilingue, traduction par le LLM |
| Rappel insuffisant de la recherche (Recall@30 = 0,625 sur le test) | piste d'amélioration : fragments plus longs, requêtes reformulées |

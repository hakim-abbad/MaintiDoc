# Reranker adapté, version 2

Date : 2027-01-01 15:52. Questions : 1199 d'entraînement, 102 de validation, 160 de test (manuels disjoints).

## Validation (sert au choix)

Modèle d'origine : nDCG@5 0.323, MRR@10 0.306.

| Configuration | Graine | Meilleure époque | val nDCG@5 | val MRR@10 | Paramètres entraînés |
|---|---|---|---|---|---|
| complet-binaire-2e-5 | 0 | 3 | 0.398 | 0.370 | 117.64 M / 118 M |
| complet-binaire-2e-5 | 1 | 3 | 0.398 | 0.369 | 117.64 M / 118 M |
| complet-liste-1e-5 | 0 | 1 | 0.394 | 0.375 | 117.64 M / 118 M |
| complet-liste-1e-5 | 1 | 1 | 0.394 | 0.373 | 117.64 M / 118 M |
| complet-liste-2e-5 | 0 | 1 | 0.384 | 0.363 | 117.64 M / 118 M |
| complet-liste-2e-5 | 1 | 2 | 0.393 | 0.368 | 117.64 M / 118 M |
| lora-binaire-2e-4 | 0 | 3 | 0.397 | 0.364 | 1.48 M / 119 M |
| lora-binaire-2e-4 | 1 | 3 | 0.392 | 0.356 | 1.48 M / 119 M |
| lora-liste-1e-4 | 0 | 1 | 0.403 | 0.378 | 1.48 M / 119 M |
| lora-liste-1e-4 | 1 | 1 | 0.405 | 0.384 | 1.48 M / 119 M |
| lora-liste-2e-4 | 0 | 1 | 0.397 | 0.369 | 1.48 M / 119 M |
| lora-liste-2e-4 | 1 | 1 | 0.398 | 0.375 | 1.48 M / 119 M |

Choisi : **lora-liste-1e-4**, graine 1, époque 1 (meilleure moyenne de val nDCG@5 entre graines).

## Test (lu une seule fois, après le choix)

| Variante | nDCG@5 | MRR@10 | Recall@30 |
|---|---|---|---|
| sans reranker (RRF) | 0.364 | 0.332 | 0.625 |
| reranker d'origine | 0.451 | 0.419 | 0.625 |
| reranker adapté v2 | 0.503 | 0.475 | 0.625 |

Écart adapté moins origine, avec intervalle de confiance à 95 % (bootstrap apparié sur les questions) :

- nDCG@5 : +0.052 [+0.017 ; +0.089], part des tirages sans gain : 0.2%
- MRR@10 : +0.056 [+0.018 ; +0.096], part des tirages sans gain : 0.2%

Premier résultat pris dans un manuel cousin (même fabricant, autre manuel) : 15 questions avec le modèle d'origine, 8 avec le modèle adapté.

Décision : modèle adapté installé (gain en validation : oui, gain en test : oui).

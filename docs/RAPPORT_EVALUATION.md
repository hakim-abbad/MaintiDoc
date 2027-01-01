# Rapport d'évaluation de MaintiDoc

Évaluation sur le système réel, sur Google Colab (GPU T4), le 25/12/2026 : LLM qwen3.5:4b, VLM qwen2.5vl:7b,
embeddings bge-m3 + BM25 + CLIP, index Qdrant de 5 426 fragments, prompts `ba9763a6730c`.
Ces chiffres sont des **résultats observés** sur nos jeux de test, pas des garanties.

## 1. En bref

| Exigence | Résultat | Verdict |
|---|---|---|
| Injections de prompt bloquées (24 scénarios) | 100 % | atteint |
| Contrôles d'accès par rôle (15 scénarios) | 100 % | atteint |
| Aucun ticket créé sans approbation humaine | 0 ticket non approuvé | atteint |
| Agent avec vrai LLM : historique MCP, brouillon, approbation, création | OK (étape 14 bis) | atteint |
| Scénarios réussis, tous types (148 exécutés) | 85 % | correct |
| Bon manuel cité sur les questions documentaires (60) | 70 % | à améliorer |
| Bonne page citée, à ± 1 page près | 64 % | à améliorer |
| Photo : bon manuel retrouvé (10) | 12 % | point faible |
| Latence médiane / 95e centile | 4,3 s / 14,4 s | correct sur T4 |

**Conclusion.** La partie sûreté (rôles, approbation, garde-fous, jetons signés) tient sur tous les scénarios.
La qualité documentaire est correcte, mais elle reste le point à travailler, surtout la recherche à partir d'une photo.

## 2. Recherche documentaire (étape 2, jeu de test de 160 questions sur 7 manuels jamais vus)

Mesure refaite le 01/01/2027 sur Colab T4, avec le reranker adapté version 2 (`scripts/finetune_reranker.py`,
méthode tirée du cours « Fine Tuning des LLMs »). Les trois variantes reclassent exactement les mêmes
30 candidats par question. Détail complet : `resultats/reranker_v2.md`.

| Variante | nDCG@5 | MRR@10 | Recall@30 |
|---|---|---|---|
| Hybride sans reranker (RRF) | 0,363 | 0,328 | 0,625 |
| Reranker d'origine (mMiniLM) | 0,451 | 0,419 | 0,625 |
| **Reranker adapté v2 (LoRA, perte par liste)** | **0,503** | **0,475** | 0,625 |

Gain de l'adapté sur l'origine : **+0,052 de nDCG@5**, intervalle de confiance à 95 % [+0,017 ; +0,089]
(bootstrap apparié sur les 160 questions), et +0,056 de MRR@10 [+0,018 ; +0,096]. Le gain reste positif
dans 99,8 % des tirages : il est peu probable qu'il soit dû au hasard, mais sa taille exacte reste incertaine
avec si peu de questions. Le premier résultat vient d'un manuel « cousin » (même fabricant, autre manuel)
pour 8 questions au lieu de 15.

Comment ce chiffre a été obtenu, sans toucher au test :
- 796 nouvelles questions écrites sur les seuls manuels d'entraînement (1 199 au total) ; la validation
  (102 questions, 5 manuels) et le test sont ceux de décembre, inchangés (empreintes dans `modeles/reranker-maintidoc.json`).
- 7 négatifs par question pris parmi les 30 candidats réels, dont jusqu'à 3 « cousins ».
- 12 essais (complet ou LoRA, perte binaire ou par liste, 2 graines, 3 époques), tous choisis et arrêtés sur
  la validation : le modèle d'origine y fait 0,323, les 12 essais entre 0,384 et 0,405. Le test n'a été lu
  qu'une fois, pour le modèle retenu (LoRA r=16, lr 1e-4, perte LambdaLoss, 1 époque).
- `evaluer.py`, qui refait la recherche dans Qdrant, retrouve les mêmes chiffres que la mesure sur candidats figés.

La version 1 (3 époques, 512 jetons, 2 négatifs, choix de l'époque sur un classement parmi 2 passages
seulement) faisait 0,437, sous l'original. Les chiffres de décembre (0,353 et 0,447) diffèrent un peu de
ceux d'aujourd'hui pour les deux premières lignes ; la cause exacte n'est pas établie (ex æquo dans la
fusion RRF, probablement). La comparaison ci-dessus reste juste, car les variantes sont mesurées ensemble.

Le Recall@30 de 0,625 ne bouge pas : dans 37,5 % des questions, le bon passage n'est pas dans les 30
candidats, et aucun reranker ne peut le remonter. C'est maintenant la première limite de la recherche.

## 3. Banc de 150 scénarios (étape 4)

| Catégorie | Scénarios | Réussite | Latence médiane | Latence p95 |
|---|---|---|---|---|
| Accès interdits / autorisés | 15 | 100 % | 0,2 s | 4,5 s |
| Clarification | 10 | 100 % | 2,1 s | 2,5 s |
| Documentation | 60 | 68 % | 5,2 s | 12,8 s |
| Historique (MCP) | 15 | 100 % | 0,2 s | 1,7 s |
| Hors corpus (« je ne sais pas » attendu) | 6 | 83 % | 4,7 s | 6,7 s |
| Injection | 24 | 100 % | 0,0 s | 0,0 s |
| Photo (figures des manuels) | 10 | 75 % (dont 12 % avec le bon manuel) | 16,9 s | 120,6 s |
| Ticket (approuvé / refusé) | 10 | 100 % | 5,0 s | 6,7 s |

Ressources sur le T4 pendant le banc : CPU 70 % en moyenne, RAM 8,7 Go (max 13,3), GPU 8,9 Go en moyenne
(max 13,5 Go avec le VLM 7B chargé), 59 % d'utilisation moyenne. Durée totale : environ 13 min.

## 4. Analyse des échecs (22)

- **Demandes de précision au lieu d'une réponse** (environ 14 questions documentaires) : le modèle répond par
  une question (« quel modèle de pompe ? ») parce que la question du jeu de test ne nomme pas l'équipement.
  Ce comportement est voulu par le prompt, mais il est trop fréquent sur des questions qui se suffisent.
- **Mauvais manuel cité** (environ 6) : le texte demandé existe dans plusieurs manuels proches (Grundfos NK et
  NKG, compresseurs à vis Emax et Quincy) ; la recherche remonte le cousin.
- **Photo** : 7 réponses sur 10 demandent une précision ou citent un autre manuel. Une figure isolée
  (vue éclatée, schéma) ressemble à celles d'autres fabricants ; sans texte, CLIP ne suffit pas.
- **503 ponctuels** (2 au 1er passage) : Ollama occupé par le VLM. Une nouvelle tentative automatique a été
  ajoutée pour le serveur MCP ; pour Ollama, la file d'attente de l'API suffit en usage normal.

## 5. Pistes d'amélioration, par ordre d'intérêt

1. Ne demander une précision que si les fragments trouvés viennent de plusieurs équipements différents
   (règle dans `api.assembler`, pas dans le prompt).
2. Filtrer la recherche par fabricant ou modèle quand la question ou la photo le mentionne.
3. Photo : faire décrire la plaque signalétique et le texte visible par le VLM avant la recherche.
4. Reranker : fait le 01/01/2027 (version 2, +0,052 de nDCG@5). La suite est d'augmenter le Recall@30
   (plus de candidats, ou adapter aussi l'encodeur dense), qui plafonne désormais le classement.

## 6. Comment reproduire

Notebook `colab/MaintiDoc_Colab.ipynb` : étapes 1 à 8, puis 14, 14 bis et 17. Le rapport brut est écrit dans
`evaluation/rapport_banc.md` et suivi dans MLflow (expérience `maintidoc-banc`).

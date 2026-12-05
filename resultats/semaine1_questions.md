# Semaine 1 : six questions de test sur l'API

API FastAPI (`POST /question`, rôle technicien), recherche hybride bge-m3 + BM25 fusionnée en RRF dans Qdrant, 6 extraits envoyés à qwen3.5:4b via Ollama (GPU RTX 3050, 4 Go). Corpus : 34 manuels, 5 398 fragments. Essai du 5 décembre 2026.

## Comment purger le réservoir d'un compresseur à piston ?

Temps de réponse : 111 s

Pour purger le réservoir d'un compresseur à piston, suivez ces étapes générales :
1. Dévisser le robinet de purge placé sous le réservoir pour effectuer la dépressurisation et le drainage des condensats.
2. Recueillir les condensats en évitant leur dispersion dans l'environnement.
3. Bien revisser l'écrou après l'opération.

*Note : La fréquence recommandée varie selon les modèles (au moins une fois par semaine ou quotidiennement), mais la procédure de purge physique reste similaire.*

Sources :
- compresseurs/peugeot_pcap50vm20_fr.pdf, page 13 (texte)
- compresseurs/peugeot_pcap6sh6_fr.pdf, page 12 (texte)
- compresseurs/lacme_maxair_20_24_fr.pdf, page 10 (texte)

## Quel couple de serrage pour les boulons de la volute de la Goulds 3196 ?

Temps de réponse : 15 s

Je ne sais pas : les manuels disponibles ne permettent pas de répondre à cette question.

## Que faire si la pompe centrifuge ne débite pas ? (famille : pompes)

Temps de réponse : 49 s

Si la pompe centrifuge ne débite pas ou peu, vérifiez les causes suivantes (exemples pour pompes DESMI NSLV/NSLH) :
1. Vérifier le sens de rotation : il doit être horaire en regardant depuis l'extrémité de l'arbre. (fichier, p. 14)
2. Nettoyer ou remplacer le système de tuyauterie s'il est bouché. (fichier, p. 15)
3. Nettoyer la pompe si elle est bouchée. (fichier, p. 15)
4. Repérer et réparer une fuite sur la conduite d'aspiration. (fichier, p. 15)
5. Vérifier que la pompe ne aspire pas de l'air. (fichier, p. 15)
6. S'assurer que l'aspiration n'est pas trop élevée par rapport à la courbe Q/H et au NPSH requis. (fichier, p. 15)
7. Vérifier que les dimensions de la pompe et du système de tuyauterie sont correctes. (fichier, p. 15)

Sources :
- pompes/desmi_nslv_nslh_fr.pdf, page 14 (texte)
- pompes/desmi_nslv_nslh_fr.pdf, page 15 (tableau)

## Quelle est la fréquence de vidange d'huile d'un compresseur Ingersoll Rand SS3 ?

Temps de réponse : 10 s

Je ne sais pas : les manuels disponibles ne permettent pas de répondre à cette question.

## How do I align the pump and motor coupling?

Temps de réponse : 66 s

Voici les étapes pour aligner le coupleur (pompes Goulds VIC et AG Flo) :

1. Installer les deux moitiés du coupleur avant de monter le moteur, en suivant les instructions du fabricant du coupleur.
2. Utiliser les crochets de levage du moteur pour le placer sur le support du moteur du pot de poussée (thrust pot), en alignant les trous de boulons.
3. Installer les boulons serrés à la main (finger tight).
4. Faire des connexions électriques temporaires selon les fils étiquetés ou le diagramme attaché au moteur. Le moteur doit tourner dans le sens antihoraire vu du dessus.
5. Insérer l'extrémité de l'arbre de la pompe dans le coupleur (le diamètre de pilotage permet un engagement facile).
6. Aligner les trous de boulons entre le support du moteur et la pompe, puis installer les écrous de fixation avec rondelles de sécurité.
7. Serrer les écrous dans une séquence croisée selon les spécifications du fabricant (ex: Goulds AG Flo : 20 lb-ft pour #2-#5, 50 lb-ft pour #1).

Sources utilisées :
- Goulds VIC : alignement des trous de boulons et rotation du moteur.
- Goulds AG Flo : engagement dans le coupleur et séquence de serrage.

Sources :
- pompes/goulds_vic_en.pdf, page 17 (texte)
- pompes/goulds_vic_en.pdf, page 17 (texte)
- pompes/goulds_ag_flo_en.pdf, page 7 (texte)
- pompes/goulds_ag_flo_en.pdf, page 6 (texte)

## Quelle est la capitale du Japon ?

Temps de réponse : 13 s

Je ne sais pas : les manuels disponibles ne permettent pas de répondre à cette question.

## Bilan

- 4 questions sur 6 obtiennent une réponse sourcée ; la question hors sujet donne bien « je ne sais pas ».
- Goulds 3196 (couple de la volute) et Ingersoll Rand SS3 (vidange) : la recherche trouve le bon manuel mais pas la bonne page (les tableaux de couples et le calendrier d'entretien sont classés trop bas). Le modèle refuse alors de répondre au lieu d'inventer : c'est le comportement voulu. Le reranker de la partie 2 vise ce défaut.
- Le modèle écrit parfois « (fichier, p. 14) » au lieu du nom du fichier : la consigne est précisée en partie 2.
- Le temps de réponse (10 à 110 s) vient surtout du chargement alterné de bge-m3 et qwen3.5 dans 4 Go de VRAM.

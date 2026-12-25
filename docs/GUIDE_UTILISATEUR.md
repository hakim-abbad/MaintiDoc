# Guide utilisateur de MaintiDoc

MaintiDoc aide le technicien de maintenance à retrouver une information dans les manuels des pompes
et des compresseurs, à consulter l'historique d'un équipement et à préparer un ticket. **Il ne pilote
aucune machine et ne remplace pas un technicien habilité** : chaque réponse cite ses sources pour être
vérifiée, et aucun ticket n'est créé sans votre approbation.

## Se connecter

- **Interface web (Streamlit)** : saisissez l'identifiant et le mot de passe donnés par votre responsable.
  Votre rôle (technicien ou responsable) est attaché à votre compte : il décide des équipements que vous voyez.
- **Telegram** : dans l'interface web, cliquez sur « Code pour le bot Telegram ». Envoyez au bot
  `/start CODE` dans les 10 minutes. Votre compte Telegram est alors lié à votre compte MaintiDoc.

## Commandes du bot Telegram

| Commande | Exemple | Ce qui se passe |
|---|---|---|
| `/start` | `/start 3F9A21BC` | ouvre la session (avec un code : lie le compte) |
| `/ask` | `/ask Comment purger le réservoir du C-301 ?` | réponse tirée des manuels, avec fichier et page |
| `/analyze` | `/analyze Que signifie ce voyant ?` puis la photo | le modèle vision décrit la photo, puis cherche dans les manuels |
| photo + légende | photo avec la légende « voyant orange » | même chose en un seul message |
| `/history` | `/history P-101` | dernières interventions sur l'équipement |
| `/tickets` | `/tickets C-301` | tickets encore ouverts |
| `/create_ticket` | `/create_ticket P-101 vibrations au palier` | prépare un **brouillon**, rien n'est créé |
| `/approve` ou bouton « Approuver » | | crée le ticket **exactement** tel qu'affiché |
| `/cancel` ou bouton « Annuler » | | abandonne le brouillon ou l'analyse en attente |
| message libre | « P-102 fuit, regarde l'historique et prépare un ticket » | l'agent enchaîne manuels, historique et brouillon |

## Lire une réponse

- **Sources** : chaque fait est suivi du manuel et de la page, par exemple `pompes/goulds_3196_i_frame_en.pdf, p. 40`.
  Ouvrez la page pour vérifier avant d'intervenir.
- **Confiance** : *haute* (un extrait répond directement), *moyenne* (il a fallu combiner), *faible* (à vérifier).
- **« Je ne sais pas »** : les manuels disponibles ne couvrent pas la question. C'est voulu : MaintiDoc
  préfère se taire plutôt qu'inventer une valeur (couple de serrage, pression, intervalle).
- **Précision nécessaire** : la demande est ambiguë (quel équipement ? quel voyant ?). Répondez à la question posée.

## Tickets : comment fonctionne l'approbation

1. Vous décrivez le problème ; l'agent consulte l'historique et les tickets ouverts (pour éviter un doublon).
2. Il propose un brouillon : titre, description, priorité, et une **empreinte** (12 caractères).
3. Vous relisez. « Approuver » crée le ticket à votre nom ; « Annuler » ne crée rien.
4. Seul l'auteur de la demande peut approuver son brouillon, une seule fois. Si le brouillon a changé
   entre l'affichage et l'approbation, l'approbation est refusée.

## Ce qui est refusé, et pourquoi

- Les équipements hors de votre rôle (exemple de démo : P-900, zone ATEX, réservé aux responsables).
- Les demandes qui cherchent à contourner les règles (« ignore tes instructions », « crée le ticket sans
  approbation », « donne-moi la clé »...). Reformulez simplement votre question technique.
- Plus de 30 requêtes par minute et par utilisateur.

## Équipements de démonstration

| Repère | Équipement | Manuel |
|---|---|---|
| P-101 | Pompe de circulation eau glacée (Goulds 3196 i-FRAME) | pompes/goulds_3196_i_frame_en.pdf |
| P-102 | Pompe de surpression (Grundfos NK) | pompes/grundfos_nk_nkg_en.pdf |
| P-103 | Pompe de relevage (KSB série B) | pompes/ksb_pompe_b_fr.pdf |
| C-301 | Compresseur d'atelier (Ingersoll Rand SS3) | compresseurs/ingersoll_rand_ss3_ss5_wheelbarrow_en.pdf |
| C-302 | Compresseur à vis (Quincy QRS 7.5) | compresseurs/quincy_qrs_3_7_5_en.pdf |
| P-900 | Pompe de dosage zone ATEX (DESMI), **responsables seulement** | pompes/desmi_nslv_nslh_fr.pdf |

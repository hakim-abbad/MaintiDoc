# Workflow LangGraph de l'agent MaintiDoc (livrable L3.1)

Code : `scripts/graphe.py`. Exécution : `POST /agent` (lancement) et `POST /agent/{thread_id}/decision`
(reprise après la décision humaine). États enregistrés après chaque nœud par un checkpointer SQLite
(`data/agent_checkpoints.db`), clé `thread_id`.

## Graphe d'états et de transitions

```mermaid
stateDiagram-v2
    [*] --> garde_fou
    garde_fou --> rediger: injection détectée (statut refuse)
    garde_fou --> planifier
    planifier --> rediger: équipement manquant (clarification)
    planifier --> photo: photo jointe
    planifier --> documentation: plan.documentation
    planifier --> maintenance: plan.historique seul
    photo --> rediger: photo ambiguë (clarification)
    photo --> documentation
    documentation --> maintenance: plan.historique
    documentation --> rediger
    maintenance --> rediger: accès refusé ou pas de ticket demandé
    maintenance --> preparer_ticket: plan.ticket
    preparer_ticket --> verifier
    verifier --> approbation: brouillon valide
    verifier --> rediger: brouillon incohérent ou absent
    approbation --> creer_ticket: approuvé
    approbation --> rediger: refusé
    creer_ticket --> rediger
    rediger --> [*]
```

## Nœuds

| Nœud | Fait | Appels |
|---|---|---|
| `garde_fou` | bloque les injections grossières (22 motifs) avant tout appel | aucun |
| `planifier` | le LLM produit un `Plan` (Pydantic) ; repli par mots-clés ; l'identifiant lu par regex prime | 1 LLM |
| `photo` | le VLM décrit la photo ; texte suspect sur la photo ignoré ; clarification si ambiguë | 1 VLM |
| `documentation` | RAG hybride (bge-m3 + BM25 + CLIP, reranker), réponse sourcée | 1 LLM |
| `maintenance` | `get_equipment_history` puis `get_open_tickets` (MCP, avec le JWT de l'utilisateur) | 2 MCP |
| `preparer_ticket` | le LLM rédige un `BrouillonTicket` (titre, description, priorité) | 1 LLM |
| `verifier` | contrôles par le code : doublon proche, cohérence de l'équipement, documentation absente | aucun |
| `approbation` | `interrupt()` : pause, l'API rend le brouillon et son empreinte | aucun |
| `creer_ticket` | jeton HMAC (contenu exact + utilisateur), clé d'idempotence, `create_ticket` | 1 MCP |
| `rediger` | réponse finale assemblée par le code (pas de LLM) | aucun |

## État partagé (`EtatAgent`)

Entrée : `message`, `role` et `utilisateur` (venant du compte authentifié), `famille`, `photo` (base64).
Résultats : `plan`, `analyse_photo`, `documentation`, `equipement`, `interventions`, `tickets_ouverts`,
`brouillon`, `decision`, `ticket`. Sortie : `statut` (termine, clarification, refuse, acces_refuse,
approbation_requise), `reponse`, `alertes`. Observabilité : `trace` (durée et détail de chaque nœud),
`appels_modele`, `appels_mcp`, `duree`.

## Règles garanties par la structure

1. **Aucun ticket sans humain** : `creer_ticket` n'est atteignable qu'après `approbation`, qui appelle
   `interrupt()`. Le jeton d'approbation est fabriqué par le code après la décision ; le LLM ne le voit jamais.
2. **Contenu exact et utilisateur** : le jeton couvre l'équipement, le titre, la description, la priorité
   et l'identifiant de l'approbateur ; l'API vérifie l'empreinte du brouillon et l'auteur de la demande.
3. **Idempotence** : clé déterministe `sha256(brouillon + thread_id)` ; une relance renvoie le même ticket.
4. **Budgets** : 6 appels de modèle, 3 appels MCP, 60 s de traitement par demande ; au-delà, l'étape est
   sautée avec une alerte (le temps d'attente de l'humain n'est pas compté).
5. **Droits** : le rôle vient du jeton ; le serveur MCP le recalcule à partir du JWT et ignore l'argument.

## Séquence d'une demande avec ticket

```mermaid
sequenceDiagram
    participant U as Technicien
    participant A as API
    participant G as Graphe
    participant M as Serveur MCP
    U->>A: POST /agent « P-101 vibre, prépare un ticket » (JWT)
    A->>G: ainvoke(état, thread_id)
    G->>M: get_equipment_history(P-101), get_open_tickets(P-101)
    G-->>A: interrupt(brouillon)
    A-->>U: statut approbation_requise + brouillon + empreinte
    U->>A: POST /agent/{thread_id}/decision {approuve, empreinte} (JWT)
    A->>G: Command(resume=décision)
    G->>M: create_ticket(equipment_id, title, description, approval_token)
    M-->>G: ticket n°…
    G-->>A: statut termine
    A-->>U: réponse + ticket
```

Tests : `tests/test_partie3.py` (graphe, MCP, jetons), `tests/test_etape4_securite.py` (approbation,
accès, injections), `tests/test_etape4_bot.py` (de bout en bout depuis le bot).

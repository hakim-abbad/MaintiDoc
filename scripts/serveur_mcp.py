"""Serveur MCP « maintenance » : historique des équipements et tickets.

MCP (Model Context Protocol) est un protocole standard pour exposer des outils à un
agent. L'agent (le client) découvre les outils avec tools/list, puis les appelle avec
tools/call, en JSON-RPC. Avantage : le même serveur sert l'agent LangGraph, l'inspecteur
MCP, ou demain un autre client, sans réécrire les outils.

Lancer (Streamable HTTP, port 23000 comme dans le cours) :
    .\\.venv\\Scripts\\python.exe scripts\\serveur_mcp.py
Inspecter les outils :
    npx @modelcontextprotocol/inspector   puis URL http://127.0.0.1:23000/mcp

Sécurité :
- le rôle est vérifié ici, côté serveur, à chaque appel ;
- create_ticket exige un jeton d'approbation signé par l'API après validation humaine
  et une clé d'idempotence (voir maintenance.py).
Étape 4 : en HTTP, chaque appel doit porter le jeton de session de l'utilisateur
(« Authorization: Bearer … », transmis par l'API). Le serveur vérifie ce JWT et en
déduit le rôle lui-même : l'argument « role » n'est alors qu'une indication, ignorée.
Sans requête HTTP (transport stdio, ou appel direct dans les tests), l'appelant est
un processus local de confiance et l'argument « role » est utilisé.
"""
import argparse
import os
from typing import Literal

from mcp.server.fastmcp import Context, FastMCP

import identites
import maintenance

PORT = int(os.getenv("MAINTIDOC_MCP_PORT", "23000"))

# Dans un conteneur, écouter sur 0.0.0.0 (MAINTIDOC_MCP_HOST) ; en local, 127.0.0.1 seulement.
mcp = FastMCP("maintidoc-maintenance", host=os.getenv("MAINTIDOC_MCP_HOST", "127.0.0.1"), port=PORT, instructions=(
    "Outils de maintenance de MaintiDoc : historique des interventions, tickets ouverts, "
    "création de ticket avec jeton d'approbation humaine."))

Role = Literal["technicien", "responsable"]
Priorite = Literal["basse", "normale", "haute", "urgente"]


def _erreur(exc):
    """Erreur métier renvoyée proprement à l'agent plutôt qu'une trace Python."""
    code = {maintenance.AccesRefuse: "acces_refuse", maintenance.JetonInvalide: "jeton_invalide",
            identites.IdentiteRefusee: "acces_refuse", KeyError: "inconnu", ValueError: "invalide"}
    for type_, nom in code.items():
        if isinstance(exc, type_):
            return dict(erreur=nom, message=str(exc).strip("'\""))
    raise exc


def appelant(ctx, role):
    """(rôle, nom) de l'appelant. En HTTP, ils viennent du JWT ; sinon, de l'argument."""
    try:
        requete = ctx.request_context.request
    except (ValueError, AttributeError, LookupError):
        requete = None
    if requete is None or not hasattr(requete, "headers"):
        return role, "assistant MaintiDoc"
    entete = requete.headers.get("authorization", "")
    if not entete.lower().startswith("bearer "):
        raise identites.IdentiteRefusee("Jeton de session requis pour appeler ce serveur MCP")
    with identites.connexion() as conn:
        compte = identites.lire_session(conn, entete.split(" ", 1)[1].strip())
    return compte["role"], compte["nom"]


@mcp.tool()
def get_equipment_history(equipement_id: str, ctx: Context, role: Role = "technicien", limite: int = 5) -> dict:
    """Dernières interventions sur un équipement (date, technicien, type, description)."""
    try:
        role, _ = appelant(ctx, role)
        with maintenance.connexion() as conn:
            return maintenance.historique(conn, equipement_id, role, min(max(limite, 1), 20))
    except (maintenance.AccesRefuse, identites.IdentiteRefusee, KeyError) as exc:
        return _erreur(exc)


@mcp.tool()
def get_open_tickets(equipement_id: str, ctx: Context, role: Role = "technicien") -> dict:
    """Tickets encore ouverts sur un équipement, pour éviter de créer un doublon."""
    try:
        role, _ = appelant(ctx, role)
        with maintenance.connexion() as conn:
            return dict(equipement_id=equipement_id.upper(),
                        tickets=maintenance.tickets_ouverts(conn, equipement_id, role))
    except (maintenance.AccesRefuse, identites.IdentiteRefusee, KeyError) as exc:
        return _erreur(exc)


@mcp.tool()
def create_ticket(equipement_id: str, titre: str, description: str, priorite: Priorite,
                  approval_token: str, cle_idempotence: str, ctx: Context, role: Role = "technicien") -> dict:
    """Crée un ticket de maintenance. Exige le jeton d'approbation délivré après validation humaine.

    Le jeton couvre le contenu exact (équipement, titre, description, priorité) ;
    la même cle_idempotence renvoie toujours le même ticket.
    """
    try:
        role, demandeur = appelant(ctx, role)
        with maintenance.connexion() as conn:
            ticket = maintenance.creer_ticket(conn, equipement_id, titre, description, priorite,
                                              approval_token, cle_idempotence, role, demandeur=demandeur)
        return dict(ticket=ticket)
    except (maintenance.AccesRefuse, maintenance.JetonInvalide, identites.IdentiteRefusee, KeyError,
            ValueError) as exc:
        return _erreur(exc)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--transport", choices=["streamable-http", "stdio"], default="streamable-http")
    args = parser.parse_args()
    mcp.run(transport=args.transport)

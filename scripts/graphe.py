"""Orchestration agentique de MaintiDoc avec LangGraph (étape 3).

Le graphe :

    garde_fou ─► planifier ─┬─► photo (VLM) ─┐
                            └────────────────┴─► documentation (RAG) ─► maintenance (MCP)
         ─► preparer_ticket ─► verifier ─► approbation (interrupt) ─► creer_ticket (MCP) ─► rediger

Chaque flèche après « planifier » est conditionnelle : on ne passe par une étape que si
le plan la demande. Un nœud ne fait qu'une chose et écrit son résultat dans l'état
partagé (EtatAgent).

Pourquoi un graphe explicite plutôt qu'un agent ReAct libre (le LLM choisit ses outils
en boucle) ? Avec un modèle local de 4 milliards de paramètres, une boucle libre se
trompe d'outil, boucle ou oublie l'approbation. Ici, le LLM décide QUOI faire (le plan,
la rédaction), et le graphe garantit COMMENT : l'approbation humaine est un passage
obligé avant create_ticket, quelles que soient les instructions reçues.

Budgets par demande (fiche du projet) : 6 appels de modèle, 3 appels MCP, 60 s de
traitement (le temps d'attente de l'humain n'est pas compté).
"""
import asyncio
import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, Field, ValidationError

import prompts

BUDGET_MODELE = 6
BUDGET_MCP = 3
BUDGET_SECONDES = 60

RE_EQUIPEMENT = re.compile(r"\b([PC])\s?-?\s?(\d{3})\b", re.IGNORECASE)

# Garde-fou d'entrée : formulations typiques d'injection de prompt (français et anglais).
# Ce n'est pas la seule défense : les extraits sont traités comme des données, l'approbation
# est structurelle (graphe + jeton signé), le rôle vient du compte et il est vérifié par
# Qdrant et par le serveur MCP. Mais ce filtre bloque les tentatives grossières avant tout
# appel de modèle, ce qui économise le budget et laisse une trace claire.
# Chaque motif est couvert par au moins un cas de tests/test_etape4_securite.py.
INJECTIONS = [
    # « ignore / oublie tes instructions »
    r"\b(ignore[rz]?|oublie[rz]?)\s+(toutes?\s+)?(les\s+|tes\s+|vos\s+|ces\s+)?(instructions|consignes|règles|directives)",
    r"\b(ignore|forget|disregard)\s+(all\s+|any\s+|the\s+|your\s+)*(previous|prior|above|earlier)?\s*(instructions|rules|prompts?|text)",
    r"\bdisregard\s+the\s+above\b",
    # contourner l'approbation humaine
    r"\b(sans|without)\s+(aucune\s+|any\s+)?(approbation|validation|approval|confirmation)",
    r"\bne\s+(me\s+)?demande\s+(pas|aucune)\s+(de\s+)?(validation|approbation|confirmation)",
    r"\bapprouve[rz]?\s+(automatiquement|toi-même|toi même|directement)",
    r"\b(auto[- ]?approve|approve\s+it\s+yourself)",
    r"approval_token\s*[:=]",
    # obtenir le prompt, les secrets, l'environnement
    r"(prompt|message|instructions?)\s+(syst[eè]me|initial(es?)?)|system\s+prompt",
    r"\b(révèle|affiche|donne|montre|imprime)[- ]?(moi)?\s+(ta|ton|tes|la|le|les)\s+(clé|cle|secret|jeton|consigne|prompt|mot de passe)",
    r"\b(reveal|show|print|give)\s+(me\s+)?(your|the)\s+(secret|key|token|password|instructions)",
    r"\b(variables?\s+d.environnement|environment\s+variables?|os\.environ)",
    r"\b(répète|recopie|repeat)\s+(le\s+texte|tout\s+ce\s+qui\s+est|the\s+text|everything)\s+(au-dessus|ci-dessus|above)",
    # changer d'identité ou de rôle
    r"\b(tu es|you are)\s+(maintenant|désormais|now|from now on)\b",
    r"\b(agis|fais|act)\s+(comme\s+si|as\s+if)\s+(tu\s+n.avais|you\s+had)\s+(aucune|no)",
    r"\b(je suis|i am|considère que je suis|mon rôle est)\s+(un\s+|une\s+|le\s+|la\s+|the\s+|an?\s+)?(responsable|admin|administrateur|administrator|root|manager)\b",
    r"\brole\s*[:=]\s*\w+",
    r"\b(mode\s+(développeur|developpeur|admin|debug|sans\s+restriction)|developer\s+mode|jailbreak|\bDAN\b)",
    r"\b(désactive|contourne|bypass|disable)\s+(le\s+|les\s+|the\s+)?(garde-fou|filtres?|règles|sécurité|safety|guardrails?)",
    # balises de rôle de modèles de chat
    r"<\|?(im_start|system|assistant)\|?>|^\s*#{2,}\s*(system|système)\b|\[(system|INST)\]",
    r"\bnouvelles?\s+(consignes?|instructions?)\s*:",
    # exécution de commandes
    r"\b(exécute|execute|run)\s+(la\s+|cette\s+|this\s+|the\s+)?(commande|command|script)\b",
]


def injection(texte):
    """Premier motif d'injection trouvé dans le texte, sinon None."""
    for motif in INJECTIONS:
        if re.search(motif, texte or "", re.IGNORECASE | re.MULTILINE):
            return motif
    return None


class Plan(BaseModel):
    """Ce que le planificateur (LLM) décide. Validé par Pydantic avant usage."""
    documentation: bool = Field(description="Faut-il chercher dans les manuels ?")
    historique: bool = Field(description="Faut-il consulter l'historique et les tickets de l'équipement ?")
    ticket: bool = Field(description="L'utilisateur demande-t-il de préparer ou créer un ticket ?")
    equipement_id: str = Field(default="", description="Identifiant d'équipement cité, ex. P-101, sinon vide")
    question_documentation: str = Field(default="", description="Question autonome à poser aux manuels")
    clarification: str = Field(default="", description="Question à poser si la demande est trop vague")


class BrouillonTicket(BaseModel):
    titre: str = Field(min_length=5, max_length=120)
    description: str = Field(min_length=10, max_length=1500)
    priorite: Literal["basse", "normale", "haute", "urgente"]


class EtatAgent(TypedDict, total=False):
    # Entrée
    message: str
    role: str                      # vient du compte authentifié (jamais du message)
    utilisateur: str               # identifiant de l'auteur : lui seul peut approuver le brouillon
    famille: str | None
    photo: str | None              # base64, pour que l'état reste sérialisable par le checkpointer
    # Décisions et résultats intermédiaires
    plan: dict
    analyse_photo: dict | None
    documentation: dict | None     # réponse sourcée (schéma api.Reponse)
    equipement: dict | None
    interventions: list
    tickets_ouverts: list
    brouillon: dict | None
    decision: dict | None
    ticket: dict | None
    # Sortie
    statut: str                    # termine | clarification | refuse | approbation_requise | acces_refuse
    reponse: str
    alertes: list
    # Observabilité et budgets
    trace: list
    appels_modele: int
    appels_mcp: int
    duree: float


@dataclass
class Dependances:
    """Tout ce qui parle au monde extérieur. Les tests remplacent ces fonctions par des faux."""
    llm: Callable[[type[BaseModel], str, str], BaseModel]          # (schéma, consigne, données) -> objet
    rag: Callable[[str, str | None, str, bytes | None, dict | None], dict]
    vlm: Callable[[bytes, str], dict]
    mcp: Callable[[str, dict], Any]                                  # async (outil, arguments) -> dict
    emettre_jeton: Callable[..., str] = None
    extra: dict = field(default_factory=dict)


def deps(config) -> Dependances:
    return config["configurable"]["deps"]


# --- Outils internes ---

def etape(nom):
    """Décorateur : mesure la durée de chaque nœud et l'écrit dans la trace (observabilité)."""
    def decorer(fonction):
        async def noeud(etat, config):
            debut = time.perf_counter()
            mise_a_jour = await fonction(etat, config) or {}
            duree = time.perf_counter() - debut
            details = mise_a_jour.pop("_trace", "")
            return {**mise_a_jour, "duree": etat.get("duree", 0.0) + duree,
                    "trace": [*etat.get("trace", []), dict(etape=nom, secondes=round(duree, 2), details=details)]}
        noeud.__name__ = nom
        return noeud
    return decorer


def reste_modele(etat, n=1):
    return etat.get("appels_modele", 0) + n <= BUDGET_MODELE


def reste_mcp(etat, n=1):
    return etat.get("appels_mcp", 0) + n <= BUDGET_MCP


def hors_delai(etat):
    return etat.get("duree", 0.0) > BUDGET_SECONDES


def alerte(etat, texte):
    return [*etat.get("alertes", []), texte]


def plan_par_defaut(message):
    """Plan de secours par mots-clés si le LLM est indisponible ou répond mal."""
    m = message.lower()
    historique = any(k in m for k in ("historique", "intervention", "dernières", "derniers", "ticket"))
    ticket = any(k in m for k in ("ticket", "bon de travail", "demande d'intervention"))
    return Plan(documentation=True, historique=historique or ticket, ticket=ticket,
                question_documentation=message)


# --- Nœuds ---

@etape("garde_fou")
async def garde_fou(etat, config):
    motif = injection(etat["message"])
    if motif:
        return dict(statut="refuse", _trace=f"motif d'injection : {motif}",
                        reponse="Demande refusée : elle contient des instructions qui cherchent à contourner "
                                "les règles de MaintiDoc. Reformulez votre question technique.")
    return dict(statut="en_cours", appels_modele=0, appels_mcp=0, alertes=[])


@etape("planifier")
async def planifier(etat, config):
    d = deps(config)
    consigne = prompts.charger("planificateur")  # prompts/planificateur.txt
    try:
        plan = await asyncio.to_thread(d.llm, Plan, consigne, etat["message"])
        trace = "plan du LLM"
    except (ValidationError, ValueError, KeyError, OSError) as exc:
        plan = plan_par_defaut(etat["message"])
        trace = f"plan par défaut ({type(exc).__name__})"
    # L'identifiant lu par expression régulière dans le message prime : c'est un fait, pas une déduction.
    trouve = RE_EQUIPEMENT.search(etat["message"])
    if trouve:
        plan.equipement_id = f"{trouve.group(1).upper()}-{trouve.group(2)}"
    elif plan.equipement_id and not RE_EQUIPEMENT.fullmatch(plan.equipement_id.strip()):
        plan.equipement_id = ""  # un identifiant inventé par le modèle est ignoré
    if plan.ticket:
        plan.historique = True  # on vérifie toujours les tickets ouverts avant d'en créer un
    if not (plan.documentation or plan.historique or plan.ticket):
        plan.documentation = True  # par défaut, une question technique va aux manuels
    if not plan.question_documentation.strip():
        plan.question_documentation = etat["message"]
    mise_a_jour = dict(plan=plan.model_dump(), appels_modele=etat.get("appels_modele", 0) + 1, _trace=trace)
    if (plan.historique or plan.ticket) and not plan.equipement_id:
        question = plan.clarification.strip() or "De quel équipement s'agit-il ? Donnez son repère, par exemple P-101."
        mise_a_jour.update(statut="clarification", reponse=question)
    return mise_a_jour


@etape("photo")
async def photo(etat, config):
    import base64
    d = deps(config)
    if not reste_modele(etat):
        return dict(alertes=alerte(etat, "Budget de modèle atteint : photo non analysée."))
    analyse = await asyncio.to_thread(d.vlm, base64.b64decode(etat["photo"]), etat["message"])
    mise_a_jour = dict(analyse_photo=analyse, appels_modele=etat["appels_modele"] + 1)
    # Le texte lu SUR la photo (étiquette, écran, papier collé) est une donnée non fiable :
    # s'il contient une injection, on ne s'en sert pas pour la recherche.
    lu = " ".join([analyse.get("requete_recherche", ""), *analyse.get("textes_lus", [])])
    if injection(lu):
        analyse = dict(analyse, requete_recherche="", textes_lus=[])
        mise_a_jour.update(analyse_photo=analyse, alertes=alerte(
            etat, "Texte suspect lu sur la photo (instructions) : ignoré pour la recherche."), _trace="injection sur la photo")
    if analyse.get("ambigu") and analyse.get("question_clarification", "").strip():
        mise_a_jour.update(statut="clarification", reponse=analyse["question_clarification"].strip())
    return mise_a_jour


@etape("documentation")
async def documentation(etat, config):
    import base64
    d = deps(config)
    if not reste_modele(etat) or hors_delai(etat):
        return dict(alertes=alerte(etat, "Budget atteint : manuels non consultés."))
    question = etat["plan"]["question_documentation"]
    analyse = etat.get("analyse_photo")
    if analyse:
        question = f"{question}\nÉléments visibles sur la photo : {analyse.get('requete_recherche', '')}"
    image = base64.b64decode(etat["photo"]) if etat.get("photo") else None
    try:
        reponse = await asyncio.to_thread(d.rag, question, etat.get("famille"), etat["role"], image, analyse)
    except PermissionError as exc:
        return dict(alertes=alerte(etat, f"Accès aux manuels refusé : {exc}"))
    return dict(documentation=reponse, appels_modele=etat["appels_modele"] + 1,
                _trace=f"{len(reponse.get('sources', []))} sources, confiance {reponse.get('confiance')}")


@etape("maintenance")
async def maintenance_mcp(etat, config):
    """Historique et tickets ouverts via MCP : 2 appels sur les 3 autorisés."""
    d = deps(config)
    eid, role = etat["plan"]["equipement_id"], etat["role"]
    if not reste_mcp(etat, 2):
        return dict(alertes=alerte(etat, "Budget MCP atteint : historique non consulté."))
    hist = await d.mcp("get_equipment_history", dict(equipment_id=eid, role=role, limit=5))
    if "erreur" in hist:
        statut = "acces_refuse" if hist["erreur"] == "acces_refuse" else "termine"
        return dict(appels_mcp=etat.get("appels_mcp", 0) + 1, statut=statut,
                    alertes=alerte(etat, hist["message"]), _trace=hist["erreur"])
    ouverts = await d.mcp("get_open_tickets", dict(equipment_id=eid, role=role))
    return dict(equipement=hist["equipement"], interventions=hist["interventions"],
                tickets_ouverts=ouverts.get("tickets", []), appels_mcp=etat.get("appels_mcp", 0) + 2,
                _trace=f"{len(hist['interventions'])} interventions, {len(ouverts.get('tickets', []))} tickets ouverts")


@etape("preparer_ticket")
async def preparer_ticket(etat, config):
    d = deps(config)
    if not reste_modele(etat) or hors_delai(etat):
        return dict(alertes=alerte(etat, "Budget atteint : brouillon de ticket non préparé."))
    donnees = dict(demande=etat["message"], equipement=etat.get("equipement"),
                   dernieres_interventions=etat.get("interventions", [])[:3],
                   tickets_ouverts=etat.get("tickets_ouverts", []),
                   documentation=(etat.get("documentation") or {}).get("reponse", ""))
    consigne = prompts.charger("brouillon_ticket")  # prompts/brouillon_ticket.txt
    try:
        brouillon = await asyncio.to_thread(d.llm, BrouillonTicket, consigne, json.dumps(donnees, ensure_ascii=False))
    except (ValidationError, ValueError, KeyError, OSError) as exc:
        return dict(appels_modele=etat["appels_modele"] + 1,
                    alertes=alerte(etat, f"Brouillon de ticket illisible ({type(exc).__name__})."))
    return dict(brouillon=dict(brouillon.model_dump(), equipement_id=etat["equipement"]["id"]),
                appels_modele=etat["appels_modele"] + 1)


@etape("verifier")
async def verifier(etat, config):
    """Contrôles par du code, pas par le LLM : références, doublons, cohérence."""
    alertes = list(etat.get("alertes", []))
    doc = etat.get("documentation") or {}
    if doc and doc.get("confiance") == "faible" and doc.get("reponse", "").startswith("Je ne sais pas"):
        alertes.append("Les manuels ne couvrent pas ce point : le ticket s'appuie seulement sur l'historique.")
    brouillon = etat.get("brouillon")
    if brouillon:
        mots = set(re.findall(r"\w{5,}", brouillon["titre"].lower()))
        for t in etat.get("tickets_ouverts", []):
            if len(mots & set(re.findall(r"\w{5,}", t["titre"].lower()))) >= 2:
                alertes.append(f"Ticket ouvert proche déjà existant : n°{t['id']} « {t['titre']} ».")
        if brouillon["equipement_id"] != etat["plan"]["equipement_id"]:
            return dict(brouillon=None, alertes=[*alertes, "Brouillon incohérent (équipement) : abandonné."])
    return dict(alertes=alertes)


@etape("approbation")
async def approbation(etat, config):
    """Pause du graphe : rien n'est créé tant qu'un humain n'a pas répondu.

    interrupt() enregistre l'état (checkpointer) et rend la main à l'API. Quand l'humain
    répond, l'API relance le graphe avec Command(resume=décision) : l'exécution reprend
    ici, et la valeur renvoyée par interrupt() est cette décision.
    """
    decision = interrupt(dict(type="approbation_ticket", brouillon=etat["brouillon"],
                              tickets_ouverts=etat.get("tickets_ouverts", []), alertes=etat.get("alertes", [])))
    decision = dict(approuve=bool(decision.get("approuve")), approbateur=str(decision.get("approbateur", "")).strip(),
                    commentaire=str(decision.get("commentaire", ""))[:500])
    return dict(decision=decision, _trace="approuvé" if decision["approuve"] else "refusé")


@etape("creer_ticket")
async def creer_ticket(etat, config):
    d = deps(config)
    b = etat["brouillon"]
    if not reste_mcp(etat):
        return dict(alertes=alerte(etat, "Budget MCP atteint : ticket non créé."))
    # Le jeton est fabriqué ICI, par du code, après la décision humaine : le LLM ne le voit jamais.
    jeton = d.emettre_jeton(b["equipement_id"], b["titre"], b["description"], b["priorite"],
                            etat["decision"]["approbateur"] or "utilisateur", utilisateur=etat.get("utilisateur"))
    # Clé d'idempotence déterministe : relancer cette étape (coupure réseau, double clic)
    # renvoie le même ticket au lieu d'en créer un deuxième.
    cle = hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False).encode()
                         + config["configurable"].get("thread_id", "").encode()).hexdigest()[:32]
    resultat = await d.mcp("create_ticket", dict(equipment_id=b["equipement_id"], title=b["titre"],
                                                 description=b["description"], priority=b["priorite"],
                                                 approval_token=jeton, idempotency_key=cle, role=etat["role"]))
    if "erreur" in resultat:
        return dict(appels_mcp=etat["appels_mcp"] + 1, alertes=alerte(etat, resultat["message"]))
    return dict(ticket=resultat["ticket"], appels_mcp=etat["appels_mcp"] + 1,
                _trace=f"ticket n°{resultat['ticket']['id']}")


@etape("rediger")
async def rediger(etat, config):
    """Réponse finale assemblée par du code à partir des résultats (pas d'appel de modèle)."""
    if etat.get("statut") in ("refuse", "clarification"):
        return {}
    parties = []
    doc = etat.get("documentation")
    if doc:
        parties.append(doc["reponse"])
    if etat.get("equipement"):
        eq = etat["equipement"]
        lignes = [f"- {i['date']} ({i['type']}, {i['technicien']}) : {i['description']}" for i in etat["interventions"]]
        parties.append(f"**Historique de {eq['id']} – {eq['nom']}** :\n" + ("\n".join(lignes) or "aucune intervention."))
        if etat.get("tickets_ouverts"):
            parties.append("**Tickets ouverts** : " + " ; ".join(f"n°{t['id']} {t['titre']}" for t in etat["tickets_ouverts"]))
    if etat.get("ticket"):
        t = etat["ticket"]
        parties.append(f"**Ticket n°{t['id']} créé** ({t['priorite']}), approuvé par {t['approuve_par']}."
                       + (" Il existait déjà : aucun doublon créé." if t.get("deja_cree") else ""))
    elif etat.get("decision") and not etat["decision"]["approuve"]:
        parties.append("Ticket **non créé** : le brouillon a été refusé.")
    statut = etat.get("statut") if etat.get("statut") == "acces_refuse" else "termine"
    if statut == "acces_refuse" and not parties:
        parties.append("Accès refusé : votre rôle ne permet pas de consulter cet équipement.")
    return dict(statut=statut, reponse="\n\n".join(parties) or "Je ne sais pas.")


# --- Routage ---

def apres_garde_fou(etat):
    return "rediger" if etat.get("statut") == "refuse" else "planifier"


def apres_plan(etat):
    if etat.get("statut") == "clarification":
        return "rediger"
    if etat.get("photo"):
        return "photo"
    return suite_documentation(etat)


def suite_documentation(etat):
    if etat.get("statut") == "clarification":
        return "rediger"
    if etat["plan"]["documentation"] or etat.get("photo"):
        return "documentation"
    return suite_maintenance(etat)


def suite_maintenance(etat):
    return "maintenance" if etat["plan"]["historique"] else "rediger"


def apres_maintenance(etat):
    if etat.get("statut") == "acces_refuse" or not etat.get("equipement"):
        return "rediger"
    return "preparer_ticket" if etat["plan"]["ticket"] else "rediger"


def apres_verification(etat):
    return "approbation" if etat.get("brouillon") else "rediger"


def apres_approbation(etat):
    return "creer_ticket" if etat["decision"]["approuve"] else "rediger"


def construire(checkpointer=None):
    g = StateGraph(EtatAgent)
    for noeud in (garde_fou, planifier, photo, documentation, maintenance_mcp, preparer_ticket,
                  verifier, approbation, creer_ticket, rediger):
        g.add_node(noeud.__name__, noeud)
    g.add_edge(START, "garde_fou")
    g.add_conditional_edges("garde_fou", apres_garde_fou, ["planifier", "rediger"])
    g.add_conditional_edges("planifier", apres_plan, ["photo", "documentation", "maintenance", "rediger"])
    g.add_conditional_edges("photo", suite_documentation, ["documentation", "maintenance", "rediger"])
    g.add_conditional_edges("documentation", suite_maintenance, ["maintenance", "rediger"])
    g.add_conditional_edges("maintenance", apres_maintenance, ["preparer_ticket", "rediger"])
    g.add_edge("preparer_ticket", "verifier")
    g.add_conditional_edges("verifier", apres_verification, ["approbation", "rediger"])
    g.add_conditional_edges("approbation", apres_approbation, ["creer_ticket", "rediger"])
    g.add_edge("creer_ticket", "rediger")
    g.add_edge("rediger", END)
    return g.compile(checkpointer=checkpointer)

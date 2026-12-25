"""API REST de MaintiDoc (FastAPI) : questions sur le corpus de manuels, avec ou sans photo.

Lancer (PowerShell, depuis la racine, Qdrant et Ollama démarrés) :
    .\\.venv\\Scripts\\python.exe -m uvicorn api:app --app-dir scripts --host 127.0.0.1 --port 8000
Documentation interactive : http://127.0.0.1:8000/docs

Pourquoi une API ? Les clients (Streamlit, bot Telegram) partagent la même logique :
une seule implémentation de la recherche, des droits et de la génération, que chaque
client appelle en HTTP/JSON.

Étape 4 : chaque route métier exige un jeton de session (en-tête
« Authorization: Bearer … », obtenu par /auth/connexion ou, pour le bot, par
/auth/messagerie). Le rôle vient du compte côté serveur, jamais du client.
"""
import asyncio
import base64
import hashlib
import hmac
import json
import os
import subprocess
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from functools import partial
from typing import Annotated, Literal

import httpx
from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from index_qdrant import (FAMILLES, MODELE_DENSE, OLLAMA, RERANKER_ADAPTE, RERANKER_BASE, ROOT, client_qdrant, rechercher,
                          rechercher_figures)
from vlm import VLM, AnalyseError, AnalysePhoto, analyser_photo
import graphe  # noqa: E402
import identites  # noqa: E402
import maintenance  # noqa: E402
import prompts  # noqa: E402

GENERATEUR = os.getenv("MAINTIDOC_LLM", "qwen3.5:4b")
MCP_URL = os.getenv("MAINTIDOC_MCP_URL", "http://127.0.0.1:23000/mcp")
GRAPHE = None          # graphe compilé (créé au démarrage de l'API)
DEPENDANCES = None     # remplacé par des faux dans les tests
JE_NE_SAIS_PAS = "Je ne sais pas : les manuels disponibles ne permettent pas de répondre à cette question."
TAILLE_MAX_PHOTO = 10 * 1024 * 1024
LIMITE_MINUTE = int(os.getenv("MAINTIDOC_LIMITE_MINUTE", "30"))   # requêtes par utilisateur et par minute
LIMITE_CONNEXIONS = 5                                             # essais de mot de passe par minute
JOURNAL = os.getenv("MAINTIDOC_JOURNAL", str(ROOT / "data" / "journal.jsonl"))

@asynccontextmanager
async def cycle_de_vie(application):
    """Ouvre le checkpointer SQLite de l'agent pour toute la durée de vie de l'API.

    Le checkpointer enregistre l'état du graphe après chaque étape. C'est ce qui permet
    de mettre le graphe en pause (attente d'approbation), de rendre la réponse HTTP, puis
    de reprendre plus tard, dans une autre requête, exactement au même endroit.
    """
    global GRAPHE
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    chemin = os.getenv("MAINTIDOC_CHECKPOINTS", str(ROOT / "data" / "agent_checkpoints.db"))
    (ROOT / "data").mkdir(exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(chemin) as checkpointer:
        GRAPHE = graphe.construire(checkpointer)
        yield
    GRAPHE = None


app = FastAPI(title="MaintiDoc", version="0.5.0", lifespan=cycle_de_vie,
              description="Assistant documentaire multimodal et agentique pour techniciens de maintenance")
# Les PNG des figures sont servis pour que les clients (Streamlit, bot) puissent les afficher.
(ROOT / "extraits").mkdir(exist_ok=True)
app.mount("/extraits", StaticFiles(directory=ROOT / "extraits"), name="extraits")

Famille = Literal[FAMILLES]


# --- Identité, limites d'appels et journal (étape 4) ---

porteur = HTTPBearer(auto_error=False, description="Jeton de session obtenu sur /auth/connexion")
_appels = defaultdict(deque)
_verrou = threading.Lock()


def limiter(cle, limite, fenetre=60.0):
    """Fenêtre glissante en mémoire : au-delà de `limite` appels en `fenetre` secondes, HTTP 429."""
    now = time.monotonic()
    with _verrou:
        file = _appels[cle]
        while file and now - file[0] > fenetre:
            file.popleft()
        if len(file) >= limite:
            raise HTTPException(429, "Trop de requêtes : réessayez dans une minute", headers={"Retry-After": "60"})
        file.append(now)


def utilisateur_courant(request: Request,
                        jeton: Annotated[HTTPAuthorizationCredentials | None, Depends(porteur)]) -> dict:
    """Dépendance FastAPI : vérifie le JWT, relit le compte en base, applique la limite d'appels."""
    if jeton is None:
        raise HTTPException(401, "Authentification requise (Authorization: Bearer <jeton>)",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        with identites.connexion() as conn:
            compte = identites.lire_session(conn, jeton.credentials)
    except identites.IdentiteRefusee as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc
    request.state.utilisateur = compte["identifiant"]
    limiter(compte["identifiant"], LIMITE_MINUTE)
    return dict(compte, jeton=jeton.credentials)


Utilisateur = Annotated[dict, Depends(utilisateur_courant)]


@app.middleware("http")
async def journaliser(request: Request, call_next):
    """Journalisation minimale : qui, quelle route, quel statut, combien de temps.

    Ni le texte des questions, ni les photos, ni les jetons ne sont écrits : le journal
    sert à l'exploitation et à l'audit, il ne doit pas devenir une fuite de données.
    """
    debut = time.perf_counter()
    statut = 500
    try:
        reponse = await call_next(request)
        statut = reponse.status_code
        return reponse
    finally:
        ligne = dict(date=maintenance.maintenant(), methode=request.method, route=request.url.path, statut=statut,
                     ms=round((time.perf_counter() - debut) * 1000), utilisateur=getattr(request.state, "utilisateur", None))
        try:
            with open(JOURNAL, "a", encoding="utf-8") as f:
                f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
        except OSError:
            pass


# --- Schémas Pydantic : ils valident les entrées et documentent l'API (/docs). ---

class Question(BaseModel):
    """Le rôle ne fait plus partie de la question : il vient du compte (jeton de session)."""
    question: str = Field(min_length=3, max_length=1500)
    famille: Famille | None = None


class Source(BaseModel):
    fichier: str
    page: int
    type: str
    extrait: str
    image: str | None = Field(default=None, description="Chemin à ajouter à l'URL de l'API pour les figures")


class Reponse(BaseModel):
    reponse: str
    sources: list[Source]
    # Niveau qualitatif plutôt qu'un pourcentage : un LLM ne sait pas estimer une
    # probabilité fiable, mais il peut dire si les extraits répondent directement.
    confiance: Literal["haute", "moyenne", "faible"]
    besoin_clarification: bool = False
    question_clarification: str | None = None
    analyse_photo: AnalysePhoto | None = None


class SortieModele(BaseModel):
    """Format imposé au LLM (sortie structurée d'Ollama), puis revalidé ici."""
    reponse: str
    sources: list[int]
    confiance: Literal["haute", "moyenne", "faible"] = "moyenne"
    besoin_clarification: bool = False
    question_clarification: str = ""


class Figure(BaseModel):
    fichier: str
    page: int
    image: str
    description: str


# Consigne versionnée dans prompts/rag_reponse.txt (voir prompts.py).
CONSIGNE = prompts.charger("rag_reponse").replace("{je_ne_sais_pas}", JE_NE_SAIS_PAS)


def contexte(points):
    return [dict(numero=i, fichier=p.payload["fichier"], page=p.payload["page"], type=p.payload["type"],
                 fabricant=p.payload["fabricant"], modele=p.payload["modele"], texte=p.payload["texte"])
            for i, p in enumerate(points, 1)]


def generer(http, question, extraits, analyse=None):
    donnees = dict(question=question, extraits=extraits)
    if analyse is not None:
        # L'analyse de la photo est une donnée de contexte, jamais une source citable.
        donnees["analyse_photo"] = analyse.model_dump()
    reponse = http.post(f"{OLLAMA}/api/chat", json=dict(
        model=GENERATEUR, stream=False, think=False, format=SortieModele.model_json_schema(),
        options=dict(temperature=0, num_ctx=8192, num_predict=700),
        messages=[dict(role="system", content=CONSIGNE),
                  dict(role="user", content=json.dumps(donnees, ensure_ascii=False))]))
    reponse.raise_for_status()
    return SortieModele.model_validate_json(reponse.json()["message"]["content"])


def assembler(sortie, points, analyse=None):
    """Ne garde que les sources valides ; sans source valide, pas de réponse affirmative.

    C'est un garde-fou contre l'hallucination : une réponse qui ne s'appuie sur
    aucun extrait identifiable est remplacée par « je ne sais pas ». La confiance
    est plafonnée par des règles simples, quoi qu'en dise le modèle.
    """
    clarification = sortie.question_clarification.strip() or None
    if sortie.besoin_clarification and clarification:
        return Reponse(reponse=clarification, sources=[], confiance="faible", besoin_clarification=True,
                       question_clarification=clarification, analyse_photo=analyse)
    numeros = [n for n in dict.fromkeys(sortie.sources) if 1 <= n <= len(points)]
    texte = sortie.reponse.strip()
    if not numeros or not texte or texte.lower().startswith("je ne sais pas"):
        return Reponse(reponse=JE_NE_SAIS_PAS, sources=[], confiance="faible", analyse_photo=analyse)
    sources = []
    for n in numeros:
        p = points[n - 1].payload
        sources.append(Source(fichier=p["fichier"], page=p["page"], type=p["type"], image=p.get("image"),
                              extrait=" ".join(p["texte"].split())[:300]))
    confiance = sortie.confiance
    if confiance == "haute" and len(numeros) == 1 and sources[0].type == "figure":
        confiance = "moyenne"  # une figure seule ne suffit pas à justifier une consigne
    return Reponse(reponse=texte, sources=sources, confiance=confiance, analyse_photo=analyse)


def repondre(question, famille, role, image=None, analyse=None):
    with httpx.Client(timeout=300, trust_env=False) as http:
        try:
            points = rechercher(question, famille, role, k=6, image=image, http=http)
        except PermissionError as exc:
            raise HTTPException(403, str(exc)) from exc
        except (httpx.HTTPError, OSError) as exc:
            raise HTTPException(503, "Qdrant ou Ollama indisponible") from exc
        if not points:
            return Reponse(reponse=JE_NE_SAIS_PAS, sources=[], confiance="faible", analyse_photo=analyse)
        try:
            sortie = generer(http, question, contexte(points), analyse)
        except (ValidationError, KeyError) as exc:
            raise HTTPException(502, "Réponse du modèle illisible, réessayez") from exc
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Ollama indisponible") from exc
    return assembler(sortie, points, analyse)


@app.get("/sante")
def sante():
    """Vérifie que Qdrant et Ollama répondent (utile pour Docker et la supervision)."""
    etat = {}
    try:
        etat["qdrant"] = client_qdrant().count("maintidoc").count
    except Exception as exc:  # noqa: BLE001 - on rapporte l'état, on ne plante pas
        etat["qdrant"] = f"indisponible : {type(exc).__name__}"
    try:
        modeles = httpx.get(f"{OLLAMA}/api/tags", timeout=5, trust_env=False).json()["models"]
        etat["ollama"] = sorted(m["name"] for m in modeles)
    except Exception as exc:  # noqa: BLE001
        etat["ollama"] = f"indisponible : {type(exc).__name__}"
    etat["ok"] = isinstance(etat["qdrant"], int) and isinstance(etat["ollama"], list)
    return etat


def refuser_injection(texte):
    """Même garde-fou que l'agent, appliqué aussi aux routes de question directe."""
    if graphe.injection(texte):
        raise HTTPException(400, "Demande refusée : elle contient des instructions qui cherchent à contourner "
                                 "les règles de MaintiDoc. Reformulez votre question technique.")


@app.post("/question", response_model=Reponse)
def question(demande: Question, compte: Utilisateur):
    refuser_injection(demande.question)
    return repondre(demande.question, demande.famille, compte["role"])


async def lire_photo(photo: UploadFile):
    if photo.content_type not in ("image/png", "image/jpeg", "image/webp"):
        raise HTTPException(415, "Photo PNG, JPEG ou WebP attendue")
    contenu = await photo.read()
    if len(contenu) > TAILLE_MAX_PHOTO:
        raise HTTPException(413, "Photo trop lourde (10 Mo maximum)")
    return contenu


@app.post("/question/photo", response_model=Reponse)
async def question_photo(compte: Utilisateur, photo: UploadFile = File(...),
                         question: str = Form(..., min_length=3, max_length=1500), famille: Famille | None = Form(None)):
    """Question + photo de terrain : le VLM décrit la photo, puis recherche texte + CLIP."""
    refuser_injection(question)
    image = await lire_photo(photo)
    with httpx.Client(timeout=600, trust_env=False) as http:
        try:
            analyse = analyser_photo(http, image, question)
        except AnalyseError as exc:
            raise HTTPException(422, str(exc)) from exc
        except httpx.HTTPError as exc:
            raise HTTPException(503, "Modèle vision indisponible") from exc
    if analyse.ambigu and analyse.question_clarification.strip():
        # Mieux vaut demander que deviner : une mauvaise identification du voyant
        # conduirait à une procédure fausse.
        q = analyse.question_clarification.strip()
        return Reponse(reponse=q, sources=[], confiance="faible", besoin_clarification=True,
                       question_clarification=q, analyse_photo=analyse)
    recherche = f"{question}\nÉléments visibles sur la photo : {analyse.requete_recherche}"
    return repondre(recherche, famille, compte["role"], image=image, analyse=analyse)


@app.post("/figures", response_model=list[Figure])
async def figures(compte: Utilisateur, texte: str | None = Form(None), photo: UploadFile | None = File(None),
                  famille: Famille | None = Form(None)):
    """Recherche de figures par texte (français ou anglais) et/ou par photo, via CLIP."""
    image = await lire_photo(photo) if photo is not None else None
    if not (texte or "").strip() and image is None:
        raise HTTPException(422, "Donnez un texte, une photo ou les deux")
    try:
        points = rechercher_figures(texte=(texte or "").strip() or None, image=image, famille=famille,
                                   role=compte["role"])
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    return [Figure(fichier=p.payload["fichier"], page=p.payload["page"], image=p.payload["image"],
                   description=p.payload.get("description") or p.payload["texte"][:300]) for p in points]


# --- Étape 3 : agent LangGraph (documentation + historique MCP + ticket avec approbation) ---

class ReponseAgent(BaseModel):
    thread_id: str
    statut: Literal["termine", "clarification", "refuse", "acces_refuse", "approbation_requise"]
    reponse: str = ""
    documentation: Reponse | None = None
    brouillon: dict | None = None
    empreinte: str | None = Field(default=None, description="Empreinte du brouillon : /decision l'exige pour approuver ce contenu exact")
    tickets_ouverts: list = []
    ticket: dict | None = None
    alertes: list[str] = []
    trace: list = []
    budgets: dict = {}


class Decision(BaseModel):
    """L'approbateur est l'utilisateur authentifié : son nom ne se saisit plus."""
    approuve: bool
    empreinte: str | None = Field(default=None, max_length=64,
                                  description="Empreinte du brouillon affiché ; refus si le brouillon a changé")
    commentaire: str = Field(default="", max_length=500)


def empreinte_brouillon(b):
    """Empreinte courte du contenu exact du brouillon (même forme canonique que le jeton d'approbation)."""
    contenu = maintenance.contenu_ticket(b["equipement_id"], b["titre"], b["description"], b["priorite"])
    return hashlib.sha256(contenu.encode()).hexdigest()[:12]


def llm_ollama(schema, consigne, donnees):
    """Un appel de modèle à sortie structurée (format JSON imposé par le schéma Pydantic)."""
    reponse = httpx.post(f"{OLLAMA}/api/chat", timeout=120, trust_env=False, json=dict(
        model=GENERATEUR, stream=False, think=False, format=schema.model_json_schema(),
        options=dict(temperature=0, num_ctx=8192, num_predict=600),
        messages=[dict(role="system", content=consigne), dict(role="user", content=donnees)]))
    reponse.raise_for_status()
    return schema.model_validate_json(reponse.json()["message"]["content"])


def rag_agent(question, famille, role, image=None, analyse=None):
    """La chaîne RAG de l'étape 1-2, utilisée comme un outil par l'agent."""
    analyse_obj = AnalysePhoto.model_validate(analyse) if analyse else None
    try:
        return repondre(question, famille, role, image=image, analyse=analyse_obj).model_dump()
    except HTTPException as exc:
        if exc.status_code == 403:
            raise PermissionError(exc.detail) from exc
        raise


def vlm_agent(image, question):
    with httpx.Client(timeout=600, trust_env=False) as http:
        return analyser_photo(http, image, question).model_dump()


async def mcp_agent(outil, arguments, jeton=None):
    """Appel d'un outil du serveur MCP (Streamable HTTP), avec le client du cours.

    Le jeton de session de l'utilisateur est transmis au serveur MCP, qui en déduit
    lui-même le rôle : même si l'agent se trompait de rôle, le serveur ne le croirait pas.
    """
    from langchain_mcp_adapters.client import MultiServerMCPClient

    connexion = {"url": MCP_URL, "transport": "streamable_http"}
    if jeton:
        connexion["headers"] = {"Authorization": f"Bearer {jeton}"}
    client = MultiServerMCPClient({"maintenance": connexion})
    # Une nouvelle tentative si la connexion échoue (serveur MCP pas encore prêt, session
    # fermée en route) : sans danger, create_ticket est idempotent grâce à sa clé.
    for tentative in range(2):
        try:
            async with client.session("maintenance") as session:
                resultat = await session.call_tool(outil, arguments)
            break
        except Exception:  # noqa: BLE001 - erreurs de transport (httpx, anyio, groupes d'exceptions)
            if tentative:
                raise
            await asyncio.sleep(1.0)
    if resultat.structuredContent:
        return resultat.structuredContent.get("result", resultat.structuredContent)
    return json.loads(resultat.content[0].text)


def dependances(jeton=None):
    return DEPENDANCES or graphe.Dependances(llm=llm_ollama, rag=rag_agent, vlm=vlm_agent,
                                             mcp=partial(mcp_agent, jeton=jeton),
                                             emettre_jeton=maintenance.emettre_jeton)


def graphe_actif():
    global GRAPHE
    if GRAPHE is None:  # API lancée sans cycle de vie (tests) : état gardé en mémoire
        from langgraph.checkpoint.memory import InMemorySaver
        GRAPHE = graphe.construire(InMemorySaver())
    return GRAPHE


async def executer(entree, thread_id, jeton=None):
    """Lance ou reprend le graphe, puis traduit son état en réponse HTTP."""
    config = {"configurable": {"thread_id": thread_id, "deps": dependances(jeton)}}
    g = graphe_actif()
    try:
        await g.ainvoke(entree, config)
    except (httpx.HTTPError, OSError) as exc:
        raise HTTPException(503, f"Service indisponible ({type(exc).__name__}) : Ollama, Qdrant ou serveur MCP") from exc
    instantane = await g.aget_state(config)
    etat = instantane.values
    en_pause = [i.value for t in instantane.tasks for i in t.interrupts]
    budgets = dict(appels_modele=f"{etat.get('appels_modele', 0)}/{graphe.BUDGET_MODELE}",
                   appels_mcp=f"{etat.get('appels_mcp', 0)}/{graphe.BUDGET_MCP}",
                   secondes=f"{etat.get('duree', 0):.1f}/{graphe.BUDGET_SECONDES}")
    commun = dict(thread_id=thread_id, documentation=etat.get("documentation"), alertes=etat.get("alertes", []),
                  trace=etat.get("trace", []), budgets=budgets, tickets_ouverts=etat.get("tickets_ouverts", []))
    if en_pause:
        brouillon = en_pause[0]["brouillon"]
        return ReponseAgent(statut="approbation_requise", brouillon=brouillon, empreinte=empreinte_brouillon(brouillon),
                            reponse="Brouillon de ticket prêt : approuvez-le ou refusez-le.", **commun)
    return ReponseAgent(statut=etat.get("statut", "termine"), reponse=etat.get("reponse", ""),
                        brouillon=etat.get("brouillon"), ticket=etat.get("ticket"), **commun)


@app.post("/agent", response_model=ReponseAgent)
async def agent(compte: Utilisateur, message: str = Form(..., min_length=3, max_length=1500),
                famille: Famille | None = Form(None), photo: UploadFile | None = File(None)):
    """Demande complète : manuels, photo, historique MCP et, si demandé, brouillon de ticket.

    Si un ticket est demandé, la réponse a le statut « approbation_requise » : rien n'est
    créé avant l'appel de /agent/{thread_id}/decision par l'auteur de la demande.
    """
    image = await lire_photo(photo) if photo is not None else None
    entree = dict(message=message, role=compte["role"], utilisateur=compte["identifiant"], famille=famille,
                  photo=base64.b64encode(image).decode() if image else None, trace=[], duree=0.0)
    return await executer(entree, uuid.uuid4().hex, compte["jeton"])


@app.post("/agent/{thread_id}/decision", response_model=ReponseAgent)
async def decision(thread_id: str, compte: Utilisateur, decision: Decision = Body(...)):
    """Décision humaine sur le brouillon : reprend le graphe là où il s'était arrêté.

    Trois contrôles avant de reprendre : une approbation est bien en attente (409),
    c'est l'auteur de la demande qui décide (403), et le brouillon approuvé est bien
    celui qui a été affiché (empreinte, 409).
    """
    from langgraph.types import Command

    config = {"configurable": {"thread_id": thread_id}}
    instantane = await graphe_actif().aget_state(config)
    attentes = [i.value for t in instantane.tasks for i in t.interrupts]
    if not attentes:
        raise HTTPException(409, "Aucune approbation en attente pour cette conversation")
    if instantane.values.get("utilisateur") != compte["identifiant"]:
        raise HTTPException(403, "Seul l'auteur de la demande peut approuver ou refuser ce brouillon")
    attendu = empreinte_brouillon(attentes[0]["brouillon"])
    if decision.approuve and decision.empreinte is not None and decision.empreinte != attendu:
        raise HTTPException(409, "Le brouillon a changé depuis son affichage : relisez-le avant d'approuver")
    valeur = dict(approuve=decision.approuve, approbateur=compte["nom"], commentaire=decision.commentaire)
    return await executer(Command(resume=valeur), thread_id, compte["jeton"])


# --- Accès direct à l'historique et aux tickets (commandes /history et /tickets du bot) ---

async def outil_maintenance(outil, arguments, compte):
    try:
        resultat = await dependances(compte["jeton"]).mcp(outil, dict(arguments, role=compte["role"]))
    except (httpx.HTTPError, OSError) as exc:
        raise HTTPException(503, "Serveur MCP indisponible") from exc
    if "erreur" in resultat:
        code = {"acces_refuse": 403, "inconnu": 404, "jeton_invalide": 403}.get(resultat["erreur"], 422)
        raise HTTPException(code, resultat["message"])
    return resultat


@app.get("/maintenance/{equipement_id}/historique")
async def historique(equipement_id: str, compte: Utilisateur, limite: int = 5):
    """Dernières interventions (outil MCP get_equipment_history), selon le rôle du compte."""
    return await outil_maintenance("get_equipment_history",
                                   dict(equipment_id=equipement_id, limit=min(max(limite, 1), 20)), compte)


@app.get("/maintenance/{equipement_id}/tickets")
async def tickets(equipement_id: str, compte: Utilisateur):
    """Tickets ouverts (outil MCP get_open_tickets), selon le rôle du compte."""
    return await outil_maintenance("get_open_tickets", dict(equipment_id=equipement_id), compte)


# --- Authentification ---

class Connexion(BaseModel):
    identifiant: str = Field(min_length=2, max_length=64)
    mot_de_passe: str = Field(min_length=1, max_length=200)


class Session(BaseModel):
    jeton: str
    type: str = "bearer"
    expire_dans: int = identites.DUREE_SESSION
    utilisateur: dict


class DemandeMessagerie(BaseModel):
    canal: Literal[identites.CANAUX]
    compte_id: str = Field(min_length=1, max_length=64)
    code: str | None = Field(default=None, max_length=32, description="Code de liaison (première fois seulement)")


@app.post("/auth/connexion", response_model=Session)
def connexion(demande: Connexion, request: Request):
    """Identifiant + mot de passe → jeton de session JWT (8 h)."""
    limiter(f"connexion:{demande.identifiant.lower()}", LIMITE_CONNEXIONS)
    try:
        with identites.connexion() as conn:
            compte = identites.authentifier(conn, demande.identifiant, demande.mot_de_passe)
    except identites.IdentiteRefusee as exc:
        raise HTTPException(401, str(exc)) from exc
    request.state.utilisateur = compte["identifiant"]
    return Session(jeton=identites.emettre_session(compte), utilisateur=compte)


@app.get("/auth/moi")
def moi(compte: Utilisateur):
    return {k: v for k, v in compte.items() if k != "jeton"}


@app.post("/auth/code-liaison")
def code_liaison(compte: Utilisateur):
    """Code à usage unique (10 min) à envoyer au bot : /start CODE."""
    with identites.connexion() as conn:
        code = identites.creer_code_liaison(conn, compte["identifiant"])
    return dict(code=code, expire_dans=identites.DUREE_CODE, consigne=f"Envoyez au bot : /start {code}")


@app.post("/auth/messagerie", response_model=Session)
def session_messagerie(demande: DemandeMessagerie, request: Request,
                       cle_service: Annotated[str | None, Header(alias="X-Cle-Service")] = None):
    """Réservé au bot : échange un compte Telegram/Discord lié contre un jeton de session.

    Le bot prouve qu'il est le bot avec une clé de service (MAINTIDOC_CLE_BOT). Il ne
    choisit pas l'utilisateur : celui-ci est lu dans la table des comptes liés.
    """
    attendue = os.getenv("MAINTIDOC_CLE_BOT", "")
    if not attendue:
        raise HTTPException(503, "Liaison messagerie désactivée (MAINTIDOC_CLE_BOT non configurée)")
    if not cle_service or not hmac.compare_digest(cle_service.encode(), attendue.encode()):
        raise HTTPException(401, "Clé de service invalide")
    limiter(f"messagerie:{demande.canal}:{demande.compte_id}", LIMITE_CONNEXIONS)
    try:
        with identites.connexion() as conn:
            if demande.code:
                compte = identites.lier_avec_code(conn, demande.canal, demande.compte_id, demande.code)
            else:
                compte = identites.compte_messagerie(conn, demande.canal, demande.compte_id)
    except identites.IdentiteRefusee as exc:
        raise HTTPException(403, str(exc)) from exc
    request.state.utilisateur = compte["identifiant"]
    return Session(jeton=identites.emettre_session(compte, canal=demande.canal), utilisateur=compte)


# --- Versions (dépendances, prompts, modèles) ---

def commit_git():
    if os.getenv("MAINTIDOC_COMMIT"):
        return os.environ["MAINTIDOC_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                              text=True, timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def version_reranker():
    """Version du reranker adapté chargé (fiche écrite par finetune_reranker.py), sinon None."""
    fiche = RERANKER_ADAPTE / "maintidoc_version.json"
    if not fiche.exists():
        return None
    contenu = json.loads(fiche.read_text(encoding="utf-8"))
    return dict(version=contenu["version"], run_mlflow=contenu.get("run_mlflow"), cree_le=contenu.get("cree_le"))


@app.get("/version")
def version():
    """Ce qui détermine le comportement du système : code, modèles et prompts versionnés."""
    return dict(api=app.version, commit=commit_git(), prompts=prompts.versions(),
                modeles=dict(llm=GENERATEUR, vlm=VLM, embeddings=MODELE_DENSE, reranker=RERANKER_BASE,
                             reranker_mode=os.getenv("MAINTIDOC_RERANKER", "auto"),
                             reranker_adapte=version_reranker()),
                budgets=dict(appels_modele=graphe.BUDGET_MODELE, appels_mcp=graphe.BUDGET_MCP,
                             secondes=graphe.BUDGET_SECONDES, requetes_minute=LIMITE_MINUTE))

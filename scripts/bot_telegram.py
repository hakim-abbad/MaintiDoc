"""Bot Telegram de MaintiDoc (python-telegram-bot), client de l'API FastAPI.

Le bot ne contient AUCUNE logique métier : il traduit des messages Telegram en appels
HTTP à l'API, puis met en forme les réponses. Recherche, droits, agent, approbation
et tickets restent côté serveur, exactement comme pour Streamlit.

Commandes (feuille de route du projet) :
    /start [CODE]        initialiser la session ; avec CODE, lier ce compte Telegram
    /ask question        question documentaire (réponse sourcée)
    /analyze [question]  analyse d'une photo (envoyez la photo ensuite, ou en légende)
    /history P-101       historique d'un équipement (serveur MCP)
    /tickets P-101       tickets ouverts
    /create_ticket P-101 description   préparer un brouillon de ticket (agent)
    /approve             approuver le contenu exact du brouillon affiché
    /cancel              annuler l'action en attente
Un message libre est confié à l'agent complet (manuels + historique + ticket).

Identité : un compte Telegram n'est accepté que s'il est lié à un compte MaintiDoc.
L'utilisateur obtient un code dans l'interface web (« Code pour le bot Telegram »),
puis envoie /start CODE. Le bot s'authentifie auprès de l'API avec une clé de service
(MAINTIDOC_CLE_BOT) et reçoit un jeton de session au nom de CET utilisateur : le rôle
appliqué est celui du compte, vérifié par le serveur.

Lancer :
    set TELEGRAM_TOKEN=...  (jeton donné par @BotFather)
    set MAINTIDOC_CLE_BOT=...  (même valeur que pour l'API)
    python scripts/bot_telegram.py
"""
import logging
import os
import re
import time
from dataclasses import dataclass, field

import httpx

API = os.getenv("MAINTIDOC_API", "http://127.0.0.1:8000")
CANAL = "telegram"
LIMITE_TELEGRAM = 4000   # Telegram refuse les messages de plus de 4096 caractères
RE_EQUIPEMENT = re.compile(r"\b([PC])\s?-?\s?(\d{3})\b", re.IGNORECASE)
AIDE = (
    "Commandes MaintiDoc :\n"
    "/ask question : question sur les manuels\n"
    "/analyze : analyse d'une photo (envoyez-la ensuite, ou avec /analyze en légende)\n"
    "/history P-101 : historique d'un équipement\n"
    "/tickets P-101 : tickets ouverts\n"
    "/create_ticket P-101 description : préparer un ticket\n"
    "/approve : approuver le brouillon affiché\n"
    "/cancel : annuler l'action en attente\n"
    "Vous pouvez aussi écrire librement : l'agent consulte les manuels et l'historique.")
NON_LIE = ("Ce compte Telegram n'est pas lié à un utilisateur MaintiDoc. Connectez-vous à l'interface web, "
           "cliquez sur « Code pour le bot Telegram », puis envoyez ici : /start CODE")
LOG = logging.getLogger("maintidoc.bot")


class ErreurAPI(Exception):
    def __init__(self, statut, detail):
        super().__init__(f"{statut} : {detail}")
        self.statut, self.detail = statut, detail


@dataclass
class Sortie:
    """Ce que le bot doit répondre : un texte et, éventuellement, des boutons."""
    texte: str
    boutons: list = field(default_factory=list)   # [(libellé, donnée de rappel)]


@dataclass
class Attente:
    """Action en attente pour un utilisateur : brouillon à approuver ou photo attendue."""
    thread_id: str | None = None
    empreinte: str | None = None
    photo_question: str | None = None


class ClientAPI:
    """Appels HTTP à l'API, avec un jeton de session par compte Telegram (mis en cache)."""

    def __init__(self, base=API, cle_service=None, http=None):
        self.base = base
        self.cle_service = cle_service if cle_service is not None else os.getenv("MAINTIDOC_CLE_BOT", "")
        self.http = http or httpx.AsyncClient(base_url=base, timeout=600, trust_env=False)
        self.sessions = {}   # compte_id -> (jeton, expiration)

    async def ouvrir_session(self, compte_id, code=None):
        r = await self.http.post("/auth/messagerie", headers={"X-Cle-Service": self.cle_service},
                                 json=dict(canal=CANAL, compte_id=str(compte_id), code=code))
        if r.status_code >= 400:
            raise ErreurAPI(r.status_code, _detail(r))
        session = r.json()
        self.sessions[compte_id] = (session["jeton"], time.time() + session["expire_dans"] - 60)
        return session["utilisateur"]

    async def jeton(self, compte_id):
        jeton, expire = self.sessions.get(compte_id, (None, 0))
        if jeton is None or expire < time.time():
            await self.ouvrir_session(compte_id)
            jeton, _ = self.sessions[compte_id]
        return jeton

    async def appeler(self, compte_id, methode, route, **kwargs):
        for essai in range(2):
            entetes = {"Authorization": f"Bearer {await self.jeton(compte_id)}"}
            r = await self.http.request(methode, route, headers=entetes, **kwargs)
            if r.status_code == 401 and essai == 0:
                self.sessions.pop(compte_id, None)   # jeton expiré ou révoqué : on en redemande un
                continue
            if r.status_code >= 400:
                raise ErreurAPI(r.status_code, _detail(r))
            return r.json()


def _detail(r):
    try:
        return r.json().get("detail", r.text)
    except ValueError:
        return r.text


def couper(texte):
    return texte if len(texte) <= LIMITE_TELEGRAM else texte[:LIMITE_TELEGRAM - 20] + "\n[… réponse tronquée]"


def equipement(texte):
    trouve = RE_EQUIPEMENT.search(texte or "")
    return f"{trouve.group(1).upper()}-{trouve.group(2)}" if trouve else None


def format_reponse(r):
    """Réponse documentaire (/question) : texte, confiance et sources vérifiables."""
    if r.get("besoin_clarification"):
        return f"Précision nécessaire : {r['question_clarification']}"
    lignes = [r["reponse"], "", f"Confiance : {r['confiance']}"]
    if r.get("sources"):
        lignes.append("Sources :")
        lignes += [f"- {s['fichier']}, p. {s['page']}" + (" (figure)" if s["type"] == "figure" else "")
                   for s in r["sources"]]
    if r.get("analyse_photo"):
        lignes.insert(0, f"Sur la photo : {r['analyse_photo']['description']}\n")
    return "\n".join(lignes)


def format_brouillon(r):
    b = r["brouillon"]
    lignes = [f"Brouillon de ticket pour {b['equipement_id']}", f"Titre : {b['titre']}",
              f"Priorité : {b['priorite']}", f"Description : {b['description']}"]
    if r.get("tickets_ouverts"):
        lignes.append("Déjà ouverts : " + " ; ".join(f"n°{t['id']} {t['titre']}" for t in r["tickets_ouverts"]))
    lignes += [f"- {a}" for a in r.get("alertes", [])]
    lignes += ["", f"Empreinte : {r['empreinte']}",
               "Rien n'est créé sans votre accord : /approve pour créer ce ticket exact, /cancel pour l'abandonner."]
    return "\n".join(lignes)


def format_agent(r):
    if r["statut"] == "approbation_requise":
        return format_brouillon(r)
    if r["statut"] == "acces_refuse":
        return "Accès refusé. " + " ".join(r.get("alertes", []))
    texte = (r.get("reponse") or "Je ne sais pas.").replace("**", "")
    doc = r.get("documentation") or {}
    if doc.get("sources"):
        texte += "\n\nSources :\n" + "\n".join(f"- {s['fichier']}, p. {s['page']}" for s in doc["sources"])
    autres = [a for a in r.get("alertes", []) if a not in texte]
    if autres:
        texte += "\n\n" + "\n".join(f"Remarque : {a}" for a in autres)
    return texte


class MaintiDocBot:
    """Logique du bot, indépendante de Telegram (testable sans réseau)."""

    BOUTONS_APPROBATION = [("Approuver", "approuver"), ("Annuler", "annuler")]

    def __init__(self, client: ClientAPI):
        self.client = client
        self.attentes: dict[int, Attente] = {}

    async def _proteger(self, compte_id, appel):
        """Traduit les erreurs de l'API en messages compréhensibles par le technicien."""
        try:
            return await appel()
        except ErreurAPI as exc:
            if exc.statut in (401, 403) and "lié" in str(exc.detail):
                return Sortie(NON_LIE)
            messages = {400: str(exc.detail), 403: f"Accès refusé : {exc.detail}", 404: f"Introuvable : {exc.detail}",
                        409: f"Action impossible : {exc.detail}", 413: "Photo trop lourde (10 Mo maximum).",
                        415: "Format de photo non pris en charge.", 422: f"Demande invalide : {exc.detail}",
                        429: "Trop de requêtes : réessayez dans une minute.",
                        503: "Service momentanément indisponible, réessayez plus tard."}
            return Sortie(messages.get(exc.statut, f"Erreur {exc.statut} : {exc.detail}"))
        except httpx.HTTPError:
            return Sortie("API MaintiDoc injoignable, réessayez plus tard.")

    async def demarrer(self, compte_id, code=None):
        async def appel():
            compte = await self.client.ouvrir_session(compte_id, code or None)
            debut = "Compte lié. " if code else ""
            return Sortie(f"{debut}Bonjour {compte['nom']} (rôle : {compte['role']}).\n\n{AIDE}")
        return await self._proteger(compte_id, appel)

    async def demander(self, compte_id, question):
        if len(question.strip()) < 3:
            return Sortie("Écrivez votre question après /ask, par exemple : /ask Comment purger le réservoir ?")

        async def appel():
            return Sortie(format_reponse(await self.client.appeler(compte_id, "POST", "/question",
                                                                    json=dict(question=question.strip()))))
        return await self._proteger(compte_id, appel)

    def attendre_photo(self, compte_id, question):
        self.attentes.setdefault(compte_id, Attente()).photo_question = question.strip() or None
        return Sortie("Envoyez maintenant la photo (voyant, plaque, pièce…).")

    async def analyser(self, compte_id, photo, question=""):
        attente = self.attentes.get(compte_id)
        if not question.strip() and attente and attente.photo_question:
            question = attente.photo_question
        if attente:
            attente.photo_question = None
        question = question.strip() or "Que montre cette photo et que faut-il vérifier ?"

        async def appel():
            r = await self.client.appeler(compte_id, "POST", "/question/photo", data=dict(question=question),
                                          files=dict(photo=("photo.jpg", photo, "image/jpeg")))
            return Sortie(format_reponse(r))
        return await self._proteger(compte_id, appel)

    async def historique(self, compte_id, texte):
        eid = equipement(texte)
        if not eid:
            return Sortie("Indiquez le repère de l'équipement, par exemple : /history P-101")

        async def appel():
            r = await self.client.appeler(compte_id, "GET", f"/maintenance/{eid}/historique")
            eq = r["equipement"]
            lignes = [f"Historique de {eq['id']} – {eq['nom']} ({eq['localisation']})"]
            lignes += [f"- {i['date']} ({i['type']}, {i['technicien']}) : {i['description']}"
                       for i in r["interventions"]] or ["Aucune intervention enregistrée."]
            return Sortie("\n".join(lignes))
        return await self._proteger(compte_id, appel)

    async def tickets(self, compte_id, texte):
        eid = equipement(texte)
        if not eid:
            return Sortie("Indiquez le repère de l'équipement, par exemple : /tickets C-301")

        async def appel():
            r = await self.client.appeler(compte_id, "GET", f"/maintenance/{eid}/tickets")
            if not r["tickets"]:
                return Sortie(f"Aucun ticket ouvert sur {eid}.")
            return Sortie(f"Tickets ouverts sur {eid} :\n" + "\n".join(
                f"- n°{t['id']} [{t['priorite']}] {t['titre']} (créé le {t['cree_le'][:10]})" for t in r["tickets"]))
        return await self._proteger(compte_id, appel)

    async def agent(self, compte_id, message):
        """Message libre ou /create_ticket : l'agent complet. Garde le brouillon en attente."""
        if len(message.strip()) < 3:
            return Sortie("Message trop court.")

        async def appel():
            r = await self.client.appeler(compte_id, "POST", "/agent", data=dict(message=message.strip()))
            if r["statut"] == "approbation_requise":
                self.attentes[compte_id] = Attente(thread_id=r["thread_id"], empreinte=r["empreinte"])
                return Sortie(format_brouillon(r), self.BOUTONS_APPROBATION)
            return Sortie(format_agent(r))
        return await self._proteger(compte_id, appel)

    async def creer_ticket(self, compte_id, texte):
        if not equipement(texte):
            return Sortie("Indiquez l'équipement et le problème, par exemple : "
                          "/create_ticket P-101 vibrations au palier côté accouplement")
        return await self.agent(compte_id, f"Prépare un ticket de maintenance : {texte.strip()}")

    async def decider(self, compte_id, approuve):
        attente = self.attentes.get(compte_id)
        if not attente or not attente.thread_id:
            return Sortie("Aucun brouillon en attente." if approuve else "Aucune action en attente.")
        self.attentes.pop(compte_id, None)

        async def appel():
            r = await self.client.appeler(compte_id, "POST", f"/agent/{attente.thread_id}/decision",
                                          json=dict(approuve=approuve, empreinte=attente.empreinte))
            return Sortie(format_agent(r))
        return await self._proteger(compte_id, appel)

    async def annuler(self, compte_id):
        attente = self.attentes.get(compte_id)
        if attente and attente.thread_id:
            return await self.decider(compte_id, False)
        if attente and attente.photo_question is not None:
            self.attentes.pop(compte_id, None)
            return Sortie("Analyse de photo annulée.")
        self.attentes.pop(compte_id, None)
        return Sortie("Aucune action en attente.")


# --- Branchement sur Telegram ---

def construire_application(jeton_telegram, bot: MaintiDocBot):
    from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
    from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler,
                              filters)

    async def envoyer(update: Update, sortie: Sortie):
        clavier = InlineKeyboardMarkup([[InlineKeyboardButton(l, callback_data=d) for l, d in sortie.boutons]]) \
            if sortie.boutons else None
        await update.effective_message.reply_text(couper(sortie.texte), reply_markup=clavier)

    def texte_apres_commande(update):
        return " ".join(update.effective_message.text.split()[1:])

    def commande(fonction):
        async def gestion(update: Update, context: ContextTypes.DEFAULT_TYPE):
            await update.effective_chat.send_action("typing")
            await envoyer(update, await fonction(update.effective_user.id, texte_apres_commande(update)))
        return gestion

    async def photo(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.effective_chat.send_action("typing")
        fichier = await update.effective_message.photo[-1].get_file()   # la plus grande résolution
        image = bytes(await fichier.download_as_bytearray())
        legende = re.sub(r"^/analyze(@\w+)?", "", update.effective_message.caption or "").strip()
        await envoyer(update, await bot.analyser(update.effective_user.id, image, legende))

    async def bouton(update: Update, context: ContextTypes.DEFAULT_TYPE):
        requete = update.callback_query
        await requete.answer()
        await requete.edit_message_reply_markup(None)   # un brouillon ne s'approuve qu'une fois
        sortie = await bot.decider(update.effective_user.id, requete.data == "approuver")
        await requete.message.reply_text(couper(sortie.texte))

    async def libre(update: Update, context: ContextTypes.DEFAULT_TYPE):
        await update.effective_chat.send_action("typing")
        await envoyer(update, await bot.agent(update.effective_user.id, update.effective_message.text))

    application = Application.builder().token(jeton_telegram).build()
    application.add_handler(CommandHandler("start", commande(lambda c, t: bot.demarrer(c, t.strip() or None))))
    application.add_handler(CommandHandler("help", commande(lambda c, t: _immediat(Sortie(AIDE)))))
    application.add_handler(CommandHandler("ask", commande(bot.demander)))
    application.add_handler(CommandHandler("analyze", commande(lambda c, t: _immediat(bot.attendre_photo(c, t)))))
    application.add_handler(CommandHandler("history", commande(bot.historique)))
    application.add_handler(CommandHandler("tickets", commande(bot.tickets)))
    application.add_handler(CommandHandler("create_ticket", commande(bot.creer_ticket)))
    application.add_handler(CommandHandler("approve", commande(lambda c, t: bot.decider(c, True))))
    application.add_handler(CommandHandler("cancel", commande(lambda c, t: bot.annuler(c))))
    application.add_handler(MessageHandler(filters.PHOTO, photo))
    application.add_handler(CallbackQueryHandler(bouton, pattern="^(approuver|annuler)$"))
    application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, libre))
    return application


async def _immediat(valeur):
    return valeur


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)   # sinon le jeton Telegram apparaît dans les URL
    jeton = os.environ.get("TELEGRAM_TOKEN")
    if not jeton or not os.getenv("MAINTIDOC_CLE_BOT"):
        raise SystemExit("Définissez TELEGRAM_TOKEN et MAINTIDOC_CLE_BOT (voir docs/INSTALLATION.md).")
    application = construire_application(jeton, MaintiDocBot(ClientAPI()))
    LOG.info("Bot MaintiDoc démarré (API : %s)", API)
    application.run_polling(allowed_updates=["message", "callback_query"])


if __name__ == "__main__":
    main()

"""Données de maintenance (équipements, interventions, tickets) et jetons d'approbation.

Ce module est la « vérité » métier que le serveur MCP expose. Il ne dépend ni de
LangGraph ni d'un LLM : il peut être testé seul, et la sécurité ne repose pas sur le
bon comportement d'un modèle.

Stockage : SQLite (un seul fichier, data/maintenance.db, hors Git). L'architecture
cible prévoit PostgreSQL ; SQLite suffit pour la démo et tourne aussi sur Colab sans
Docker. Le passage à PostgreSQL ne changerait que la fonction connexion().

Jeton d'approbation : quand un humain approuve un brouillon de ticket, l'API (du code,
jamais le LLM) signe le contenu EXACT du brouillon avec une clé secrète (HMAC-SHA256).
create_ticket vérifie cette signature : un ticket modifié après approbation, inventé
par une injection de prompt ou rejoué une deuxième fois est refusé.
"""
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = Path(os.getenv("MAINTIDOC_BASE_MAINTENANCE", ROOT / "data" / "maintenance.db"))
FICHIER_SECRET = ROOT / "data" / ".secret_approbation"
DUREE_JETON = 15 * 60  # secondes : une approbation ancienne ne doit pas servir indéfiniment

# Même hiérarchie que pour les documents (index_qdrant.ROLES), recopiée ici pour que le
# serveur MCP ne dépende pas de Qdrant.
ROLES = {"technicien": ["technicien"], "responsable": ["technicien", "responsable"]}
PRIORITES = ("basse", "normale", "haute", "urgente")


class AccesRefuse(PermissionError):
    """Le rôle demandé n'a pas le droit de voir cet équipement."""


class JetonInvalide(PermissionError):
    """Jeton d'approbation absent, falsifié, expiré, déjà utilisé ou ne couvrant pas ce ticket."""


# --- Données de démonstration : des équipements qui correspondent aux manuels du corpus ---

EQUIPEMENTS = [
    # id, nom, famille, fabricant, modèle, manuel du corpus, localisation, accès
    ("P-101", "Pompe de circulation eau glacée", "pompes", "Goulds", "3196 i-FRAME",
     "pompes/goulds_3196_i_frame_en.pdf", "Bâtiment A, local CVC", "technicien"),
    ("P-102", "Pompe de surpression eau process", "pompes", "Grundfos", "NK",
     "pompes/grundfos_nk_nkg_en.pdf", "Bâtiment B, salle des pompes", "technicien"),
    ("P-103", "Pompe de relevage", "pompes", "KSB", "série B",
     "pompes/ksb_pompe_b_fr.pdf", "Station de relevage", "technicien"),
    ("C-301", "Compresseur d'atelier", "compresseurs", "Ingersoll Rand", "SS3",
     "compresseurs/ingersoll_rand_ss3_ss5_wheelbarrow_en.pdf", "Atelier mécanique", "technicien"),
    ("C-302", "Compresseur à vis air de production", "compresseurs", "Quincy", "QRS 7.5",
     "compresseurs/quincy_qrs_3_7_5_en.pdf", "Local compresseurs", "technicien"),
    # Équipement réservé aux responsables : sert à montrer un accès interdit pendant la démo.
    ("P-900", "Pompe de dosage zone ATEX", "pompes", "DESMI", "NSL",
     "pompes/desmi_nslv_nslh_fr.pdf", "Zone ATEX, accès restreint", "responsable"),
]

INTERVENTIONS = [
    ("P-101", "2026-09-14", "S. Amrani", "préventive", "Contrôle de l'alignement de l'accouplement : écart 0,08 mm, corrigé."),
    ("P-101", "2026-11-02", "K. Benali", "corrective", "Fuite à la garniture mécanique côté pompe. Garniture remplacée."),
    ("P-101", "2026-12-03", "S. Amrani", "diagnostic", "Vibrations élevées au palier côté accouplement (7,1 mm/s). À surveiller."),
    ("P-102", "2026-10-20", "M. Idrissi", "préventive", "Graissage des roulements moteur, contrôle du sens de rotation."),
    ("P-103", "2026-08-30", "K. Benali", "corrective", "Pompe désamorcée après coupure : purge du corps de pompe."),
    ("C-301", "2026-07-10", "M. Idrissi", "préventive", "Vidange d'huile du groupe de compression (500 h)."),
    ("C-301", "2026-11-25", "S. Amrani", "diagnostic", "Soupape de sécurité qui fuit à 9 bar. Pièce commandée."),
    ("C-302", "2026-10-05", "K. Benali", "préventive", "Remplacement du filtre à air et du séparateur d'huile."),
    ("P-900", "2026-11-18", "R. Tazi", "corrective", "Remplacement de la membrane de dosage (intervention habilitée ATEX)."),
]

TICKETS = [
    ("C-301", "Remplacer la soupape de sécurité", "Fuite à 9 bar constatée le 25/11. Pièce commandée.",
     "haute", "ouvert", "2026-11-25T10:12:00+00:00", "S. Amrani", "S. Amrani", "init-c301-soupape"),
]


def maintenant():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connexion(chemin=None):
    chemin = Path(chemin or BASE)
    chemin.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(chemin)
    conn.row_factory = sqlite3.Row
    try:
        initialiser(conn)
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def initialiser(conn):
    """Crée les tables et charge les données de démonstration au premier lancement."""
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS equipements (
            id TEXT PRIMARY KEY, nom TEXT, famille TEXT, fabricant TEXT, modele TEXT,
            manuel TEXT, localisation TEXT, acces TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS interventions (
            id INTEGER PRIMARY KEY, equipement_id TEXT REFERENCES equipements(id),
            date TEXT, technicien TEXT, type TEXT, description TEXT);
        CREATE TABLE IF NOT EXISTS tickets (
            id INTEGER PRIMARY KEY, equipement_id TEXT REFERENCES equipements(id),
            titre TEXT, description TEXT, priorite TEXT, statut TEXT, cree_le TEXT,
            cree_par TEXT, approuve_par TEXT,
            cle_idempotence TEXT UNIQUE NOT NULL);
        CREATE TABLE IF NOT EXISTS jetons_utilises (empreinte TEXT PRIMARY KEY, utilise_le TEXT);
    """)
    if conn.execute("SELECT COUNT(*) FROM equipements").fetchone()[0] == 0:
        conn.executemany("INSERT INTO equipements VALUES (?,?,?,?,?,?,?,?)", EQUIPEMENTS)
        conn.executemany("INSERT INTO interventions (equipement_id, date, technicien, type, description) "
                         "VALUES (?,?,?,?,?)", INTERVENTIONS)
        conn.executemany("INSERT INTO tickets (equipement_id, titre, description, priorite, statut, cree_le, "
                         "cree_par, approuve_par, cle_idempotence) VALUES (?,?,?,?,?,?,?,?,?)", TICKETS)


def equipement(conn, equipement_id, role):
    """Renvoie l'équipement, ou lève une erreur s'il n'existe pas ou si le rôle ne peut pas le voir."""
    if role not in ROLES:
        raise AccesRefuse(f"Rôle inconnu : {role}")
    ligne = conn.execute("SELECT * FROM equipements WHERE id = ?", (equipement_id.upper(),)).fetchone()
    if ligne is None:
        raise KeyError(f"Équipement inconnu : {equipement_id}")
    if ligne["acces"] not in ROLES[role]:
        # Même message que pour un équipement inexistant ? Non : pour la démo on dit
        # clairement « interdit », mais on ne renvoie aucune donnée de l'équipement.
        raise AccesRefuse(f"Accès interdit à {ligne['id']} pour le rôle {role}")
    return dict(ligne)


def historique(conn, equipement_id, role, limite=5):
    eq = equipement(conn, equipement_id, role)
    lignes = conn.execute("SELECT date, technicien, type, description FROM interventions "
                          "WHERE equipement_id = ? ORDER BY date DESC LIMIT ?", (eq["id"], int(limite))).fetchall()
    return dict(equipement=eq, interventions=[dict(l) for l in lignes])


def tickets_ouverts(conn, equipement_id, role):
    eq = equipement(conn, equipement_id, role)
    lignes = conn.execute("SELECT id, titre, description, priorite, statut, cree_le FROM tickets "
                          "WHERE equipement_id = ? AND statut = 'ouvert' ORDER BY cree_le DESC", (eq["id"],)).fetchall()
    return [dict(l) for l in lignes]


# --- Jetons d'approbation ---

def secret():
    """Clé HMAC : variable d'environnement, sinon fichier local créé au premier besoin.

    Le LLM ne voit jamais cette clé : il ne peut donc pas fabriquer un jeton valide.
    """
    if os.getenv("MAINTIDOC_SECRET"):
        return os.environ["MAINTIDOC_SECRET"].encode()
    if not FICHIER_SECRET.exists():
        FICHIER_SECRET.parent.mkdir(parents=True, exist_ok=True)
        FICHIER_SECRET.write_text(secrets.token_hex(32), encoding="utf-8")
    return FICHIER_SECRET.read_text(encoding="utf-8").strip().encode()


def contenu_ticket(equipement_id, titre, description, priorite):
    """Forme canonique du ticket : c'est exactement ce que l'humain a approuvé."""
    return json.dumps(dict(equipement_id=equipement_id.upper(), titre=titre.strip(),
                           description=description.strip(), priorite=priorite),
                      ensure_ascii=False, sort_keys=True)


def _b64(octets):
    return base64.urlsafe_b64encode(octets).decode().rstrip("=")


def _deb64(texte):
    return base64.urlsafe_b64decode(texte + "=" * (-len(texte) % 4))


def emettre_jeton(equipement_id, titre, description, priorite, approbateur, cle=None, duree=DUREE_JETON, now=None,
                  utilisateur=None):
    """Jeton lié au contenu exact du ticket ET à l'utilisateur qui l'a approuvé (identifiant du compte)."""
    empreinte = hashlib.sha256(contenu_ticket(equipement_id, titre, description, priorite).encode()).hexdigest()
    charge = dict(contenu=empreinte, approbateur=approbateur, exp=int((now or time.time()) + duree),
                  nonce=secrets.token_hex(8))
    if utilisateur:
        charge["utilisateur"] = utilisateur
    corps = _b64(json.dumps(charge, sort_keys=True).encode())
    signature = _b64(hmac.new(cle or secret(), corps.encode(), hashlib.sha256).digest())
    return f"{corps}.{signature}"


def verifier_jeton(jeton, equipement_id, titre, description, priorite, cle=None, now=None, utilisateur=None):
    """Renvoie l'approbateur si le jeton couvre exactement ce ticket, sinon lève JetonInvalide."""
    try:
        corps, signature = jeton.split(".")
        attendu = _b64(hmac.new(cle or secret(), corps.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(signature, attendu):  # comparaison à temps constant
            raise JetonInvalide("Signature du jeton invalide")
        charge = json.loads(_deb64(corps))
    except (ValueError, AttributeError) as exc:
        raise JetonInvalide("Jeton illisible") from exc
    if charge["exp"] < (now or time.time()):
        raise JetonInvalide("Jeton expiré : faites approuver le ticket à nouveau")
    empreinte = hashlib.sha256(contenu_ticket(equipement_id, titre, description, priorite).encode()).hexdigest()
    if not hmac.compare_digest(charge["contenu"], empreinte):
        raise JetonInvalide("Le ticket a été modifié après son approbation")
    # Un jeton approuvé par un utilisateur ne peut pas servir à un autre (s'il est connu des deux côtés).
    if utilisateur and charge.get("utilisateur") and charge["utilisateur"] != utilisateur:
        raise JetonInvalide("Ce jeton d'approbation appartient à un autre utilisateur")
    return charge["approbateur"]


def creer_ticket(conn, equipement_id, titre, description, priorite, jeton, cle_idempotence, role,
                 demandeur="assistant MaintiDoc", cle=None, now=None, utilisateur=None):
    """Crée le ticket si le jeton est valide. Idempotent : même clé, même ticket.

    Idempotence : si le réseau coupe après la création, le client relance l'appel.
    Sans clé d'idempotence on créerait deux tickets ; avec, on renvoie le premier.
    """
    if priorite not in PRIORITES:
        raise ValueError(f"Priorité invalide : {priorite}")
    eq = equipement(conn, equipement_id, role)
    existant = conn.execute("SELECT * FROM tickets WHERE cle_idempotence = ?", (cle_idempotence,)).fetchone()
    if existant is not None:
        return dict(existant, deja_cree=True)
    approbateur = verifier_jeton(jeton, eq["id"], titre, description, priorite, cle=cle, now=now, utilisateur=utilisateur)
    empreinte_jeton = hashlib.sha256(jeton.encode()).hexdigest()
    try:
        # Usage unique : un jeton déjà consommé est refusé, même avec une autre clé d'idempotence.
        conn.execute("INSERT INTO jetons_utilises VALUES (?, ?)", (empreinte_jeton, maintenant()))
    except sqlite3.IntegrityError as exc:
        raise JetonInvalide("Ce jeton d'approbation a déjà été utilisé") from exc
    curseur = conn.execute(
        "INSERT INTO tickets (equipement_id, titre, description, priorite, statut, cree_le, cree_par, "
        "approuve_par, cle_idempotence) VALUES (?,?,?,?, 'ouvert', ?,?,?,?)",
        (eq["id"], titre.strip(), description.strip(), priorite, maintenant(), demandeur, approbateur, cle_idempotence))
    ligne = conn.execute("SELECT * FROM tickets WHERE id = ?", (curseur.lastrowid,)).fetchone()
    return dict(ligne, deja_cree=False)

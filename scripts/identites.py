"""Identités applicatives de MaintiDoc : comptes, sessions (JWT) et comptes de messagerie liés.

Pourquoi ce module ? Jusqu'à l'étape 3, le client envoyait lui-même son rôle
(« technicien » ou « responsable ») : n'importe qui pouvait se déclarer responsable.
À l'étape 4, le rôle est une propriété du COMPTE, stockée côté serveur :

1. un utilisateur se connecte (identifiant + mot de passe) et reçoit un jeton de
   session JWT signé par le serveur ;
2. chaque requête porte ce jeton (en-tête « Authorization: Bearer … ») ;
3. le serveur vérifie la signature, relit le compte en base et en déduit le rôle.
   Ce que le client écrit dans un champ « role » est ignoré.

Un compte Telegram ou Discord n'est pas une identité en soi : il doit être LIÉ à un
compte applicatif autorisé. La liaison se fait avec un code à usage unique que
l'utilisateur obtient une fois connecté (Streamlit ou API), puis envoie au bot
(/start CODE). Le bot, lui, s'authentifie auprès de l'API avec une clé de service.

Mots de passe : PBKDF2-HMAC-SHA256 (bibliothèque standard), sel aléatoire, 200 000
itérations. Jamais de mot de passe en clair en base ni dans les journaux.

Gestion des comptes (ligne de commande) :
    python scripts/identites.py ajouter hakim --nom "Hakim" --role responsable
    python scripts/identites.py demo          # deux comptes de démo, mots de passe affichés une fois
    python scripts/identites.py lister
    python scripts/identites.py lier hakim telegram 123456789
    python scripts/identites.py desactiver hakim
    python scripts/identites.py reinitialiser hakim   # nouveau mot de passe aléatoire, affiché une fois
"""
import argparse
import getpass
import hashlib
import hmac
import secrets
import time
import uuid
from contextlib import contextmanager

import jwt

import maintenance

ROLES = tuple(maintenance.ROLES)            # ("technicien", "responsable")
CANAUX = ("telegram", "discord")
DUREE_SESSION = 8 * 3600                    # une journée de travail
DUREE_CODE = 10 * 60                        # code de liaison du bot
ITERATIONS = 200_000
ALGORITHME = "HS256"
EMETTEUR = "maintidoc"


class IdentiteRefusee(PermissionError):
    """Connexion, jeton ou compte de messagerie refusé."""


def initialiser(conn):
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS utilisateurs (
            identifiant TEXT PRIMARY KEY, nom TEXT NOT NULL, role TEXT NOT NULL,
            mot_de_passe TEXT NOT NULL, actif INTEGER NOT NULL DEFAULT 1, cree_le TEXT);
        CREATE TABLE IF NOT EXISTS comptes_messagerie (
            canal TEXT NOT NULL, compte_id TEXT NOT NULL,
            identifiant TEXT NOT NULL REFERENCES utilisateurs(identifiant), lie_le TEXT,
            PRIMARY KEY (canal, compte_id));
        CREATE TABLE IF NOT EXISTS codes_liaison (
            empreinte TEXT PRIMARY KEY, identifiant TEXT NOT NULL, expire INTEGER NOT NULL,
            utilise INTEGER NOT NULL DEFAULT 0);
    """)


@contextmanager
def connexion(chemin=None):
    """Même base SQLite que la maintenance (data/maintenance.db), avec trois tables en plus."""
    with maintenance.connexion(chemin) as conn:
        initialiser(conn)
        yield conn


# --- Mots de passe ---

def hacher(mot_de_passe, sel=None, iterations=None):
    sel = sel or secrets.token_hex(16)
    iterations = iterations or ITERATIONS
    h = hashlib.pbkdf2_hmac("sha256", mot_de_passe.encode(), sel.encode(), iterations).hex()
    return f"pbkdf2_sha256${iterations}${sel}${h}"


def verifier_mot_de_passe(mot_de_passe, stocke):
    try:
        _, iterations, sel, attendu = stocke.split("$")
    except ValueError:
        return False
    calcule = hacher(mot_de_passe, sel, int(iterations)).split("$")[3]
    return hmac.compare_digest(calcule, attendu)


# --- Comptes ---

def publique(ligne):
    """Ce qu'on peut montrer d'un compte (jamais le hachage du mot de passe)."""
    return dict(identifiant=ligne["identifiant"], nom=ligne["nom"], role=ligne["role"], actif=bool(ligne["actif"]))


def ajouter(conn, identifiant, nom, role, mot_de_passe):
    identifiant = identifiant.strip().lower()
    if role not in ROLES:
        raise ValueError(f"Rôle inconnu : {role!r}")
    if len(mot_de_passe) < 8:
        raise ValueError("Mot de passe trop court (8 caractères minimum)")
    if not identifiant.replace("-", "").replace("_", "").replace(".", "").isalnum():
        raise ValueError("Identifiant invalide (lettres, chiffres, . - _)")
    conn.execute("INSERT INTO utilisateurs VALUES (?,?,?,?,1,?)",
                 (identifiant, nom.strip(), role, hacher(mot_de_passe), maintenance.maintenant()))
    return utilisateur(conn, identifiant)


def utilisateur(conn, identifiant, actif_seulement=True):
    ligne = conn.execute("SELECT * FROM utilisateurs WHERE identifiant = ?", (identifiant.strip().lower(),)).fetchone()
    if ligne is None or (actif_seulement and not ligne["actif"]):
        raise IdentiteRefusee("Compte inconnu ou désactivé")
    return publique(ligne)


def authentifier(conn, identifiant, mot_de_passe):
    ligne = conn.execute("SELECT * FROM utilisateurs WHERE identifiant = ?", (identifiant.strip().lower(),)).fetchone()
    # On calcule un hachage même si le compte n'existe pas : le temps de réponse ne
    # révèle pas quels identifiants existent.
    stocke = ligne["mot_de_passe"] if ligne else hacher("leurre")
    if not verifier_mot_de_passe(mot_de_passe, stocke) or ligne is None or not ligne["actif"]:
        raise IdentiteRefusee("Identifiant ou mot de passe incorrect")
    return publique(ligne)


def changer_mot_de_passe(conn, identifiant, mot_de_passe):
    if len(mot_de_passe) < 8:
        raise ValueError("Mot de passe trop court (8 caractères minimum)")
    utilisateur(conn, identifiant, actif_seulement=False)
    conn.execute("UPDATE utilisateurs SET mot_de_passe = ? WHERE identifiant = ?",
                 (hacher(mot_de_passe), identifiant.strip().lower()))


def desactiver(conn, identifiant):
    conn.execute("UPDATE utilisateurs SET actif = 0 WHERE identifiant = ?", (identifiant.strip().lower(),))


# --- Sessions (JWT) ---

def cle_jwt():
    """Clé dérivée du secret du serveur : distincte de celle des jetons d'approbation."""
    return hmac.new(maintenance.secret(), b"maintidoc-session-jwt", hashlib.sha256).digest()


def emettre_session(compte, duree=DUREE_SESSION, now=None, canal="web"):
    now = int(now or time.time())
    charge = dict(sub=compte["identifiant"], nom=compte["nom"], role=compte["role"], canal=canal,
                  iss=EMETTEUR, iat=now, exp=now + duree, jti=uuid.uuid4().hex)
    return jwt.encode(charge, cle_jwt(), algorithm=ALGORITHME)


def lire_session(conn, jeton, now=None):
    """Vérifie le JWT puis relit le compte : un compte désactivé ou rétrogradé perd l'accès tout de suite."""
    try:
        charge = jwt.decode(jeton, cle_jwt(), algorithms=[ALGORITHME], issuer=EMETTEUR,
                            options={"require": ["exp", "sub", "role"], "verify_exp": now is None})
    except jwt.PyJWTError as exc:
        raise IdentiteRefusee(f"Jeton de session invalide ({type(exc).__name__})") from exc
    if now is not None and charge["exp"] < now:
        raise IdentiteRefusee("Jeton de session expiré")
    compte = utilisateur(conn, charge["sub"])
    if compte["role"] != charge["role"]:
        raise IdentiteRefusee("Le rôle du compte a changé : reconnectez-vous")
    return dict(compte, canal=charge.get("canal", "web"))


# --- Comptes de messagerie ---

def creer_code_liaison(conn, identifiant, now=None):
    """Code à 8 caractères, valable 10 minutes, à envoyer au bot avec /start CODE."""
    utilisateur(conn, identifiant)
    code = secrets.token_hex(4).upper()
    conn.execute("INSERT INTO codes_liaison VALUES (?,?,?,0)",
                 (hashlib.sha256(code.encode()).hexdigest(), identifiant, int((now or time.time()) + DUREE_CODE)))
    return code


def lier_avec_code(conn, canal, compte_id, code, now=None):
    if canal not in CANAUX:
        raise ValueError(f"Canal inconnu : {canal!r}")
    empreinte = hashlib.sha256(code.strip().upper().encode()).hexdigest()
    ligne = conn.execute("SELECT * FROM codes_liaison WHERE empreinte = ?", (empreinte,)).fetchone()
    if ligne is None or ligne["utilise"] or ligne["expire"] < (now or time.time()):
        raise IdentiteRefusee("Code de liaison inconnu, expiré ou déjà utilisé")
    conn.execute("UPDATE codes_liaison SET utilise = 1 WHERE empreinte = ?", (empreinte,))
    return lier(conn, canal, compte_id, ligne["identifiant"])


def lier(conn, canal, compte_id, identifiant):
    if canal not in CANAUX:
        raise ValueError(f"Canal inconnu : {canal!r}")
    compte = utilisateur(conn, identifiant)
    conn.execute("INSERT OR REPLACE INTO comptes_messagerie VALUES (?,?,?,?)",
                 (canal, str(compte_id), compte["identifiant"], maintenance.maintenant()))
    return compte


def compte_messagerie(conn, canal, compte_id):
    ligne = conn.execute("SELECT identifiant FROM comptes_messagerie WHERE canal = ? AND compte_id = ?",
                         (canal, str(compte_id))).fetchone()
    if ligne is None:
        raise IdentiteRefusee("Compte de messagerie non lié à un utilisateur MaintiDoc")
    return utilisateur(conn, ligne["identifiant"])


def delier(conn, canal, compte_id):
    conn.execute("DELETE FROM comptes_messagerie WHERE canal = ? AND compte_id = ?", (canal, str(compte_id)))


# --- Ligne de commande ---

def main():
    parser = argparse.ArgumentParser(description="Comptes MaintiDoc")
    sous = parser.add_subparsers(dest="commande", required=True)
    a = sous.add_parser("ajouter")
    a.add_argument("identifiant")
    a.add_argument("--nom", required=True)
    a.add_argument("--role", choices=ROLES, default="technicien")
    a.add_argument("--mot-de-passe", help="sinon demandé au clavier")
    sous.add_parser("demo")
    sous.add_parser("lister")
    li = sous.add_parser("lier")
    li.add_argument("identifiant")
    li.add_argument("canal", choices=CANAUX)
    li.add_argument("compte_id")
    d = sous.add_parser("desactiver")
    d.add_argument("identifiant")
    r = sous.add_parser("reinitialiser")
    r.add_argument("identifiant")
    args = parser.parse_args()
    with connexion() as conn:
        if args.commande == "ajouter":
            mdp = args.mot_de_passe or getpass.getpass("Mot de passe : ")
            print(ajouter(conn, args.identifiant, args.nom, args.role, mdp))
        elif args.commande == "demo":
            for ident, nom, role in (("technicien", "Technicien de démo", "technicien"),
                                     ("responsable", "Responsable de démo", "responsable")):
                try:
                    utilisateur(conn, ident, actif_seulement=False)
                    print(f"{ident} existe déjà")
                except IdentiteRefusee:
                    mdp = secrets.token_urlsafe(9)
                    ajouter(conn, ident, nom, role, mdp)
                    print(f"{ident} ({role}) : mot de passe {mdp}")
        elif args.commande == "lister":
            for ligne in conn.execute("SELECT * FROM utilisateurs ORDER BY identifiant"):
                comptes = [f"{c['canal']}:{c['compte_id']}" for c in conn.execute(
                    "SELECT * FROM comptes_messagerie WHERE identifiant = ?", (ligne["identifiant"],))]
                print(publique(ligne), comptes)
        elif args.commande == "lier":
            print(lier(conn, args.canal, args.compte_id, args.identifiant))
        elif args.commande == "reinitialiser":
            mdp = secrets.token_urlsafe(9)
            changer_mot_de_passe(conn, args.identifiant, mdp)
            print(f"{args.identifiant} : nouveau mot de passe {mdp}")
        elif args.commande == "desactiver":
            desactiver(conn, args.identifiant)
            print("désactivé")


if __name__ == "__main__":
    main()

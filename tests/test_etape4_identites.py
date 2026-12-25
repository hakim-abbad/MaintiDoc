"""Tests des identités (étape 4) : mots de passe, sessions JWT, liaison des comptes de messagerie."""
import time
import unittest

import outils
from fastapi.testclient import TestClient

import api
import identites


class MotDePasseTests(unittest.TestCase):
    def test_hash_is_salted_and_verifiable(self):
        a, b = identites.hacher("secret-123"), identites.hacher("secret-123")
        self.assertNotEqual(a, b)                      # sel différent à chaque fois
        self.assertTrue(identites.verifier_mot_de_passe("secret-123", a))
        self.assertFalse(identites.verifier_mot_de_passe("secret-124", a))

    def test_password_is_never_stored_in_clear(self):
        self.assertNotIn("secret-123", identites.hacher("secret-123"))

    def test_malformed_hash_is_rejected(self):
        self.assertFalse(identites.verifier_mot_de_passe("x", "pas-un-hachage"))


class ComptesTests(outils.BaseTemporaire):
    def test_login_returns_public_fields_only(self):
        with identites.connexion() as conn:
            compte = identites.authentifier(conn, "TECH", outils.MDP)   # identifiant insensible à la casse
        self.assertEqual(compte, dict(identifiant="tech", nom="Technicien Test", role="technicien", actif=True))

    def test_wrong_password_or_unknown_user_gives_same_error(self):
        with identites.connexion() as conn:
            for ident, mdp in (("tech", "mauvais"), ("inconnu", outils.MDP)):
                with self.assertRaisesRegex(identites.IdentiteRefusee, "incorrect"):
                    identites.authentifier(conn, ident, mdp)

    def test_invalid_accounts_are_rejected(self):
        with identites.connexion() as conn:
            for args in (("x1", "X", "admin", "motdepasse"), ("x2", "X", "technicien", "court"),
                         ("x 3", "X", "technicien", "motdepasse")):
                with self.assertRaises(ValueError):
                    identites.ajouter(conn, *args)

    def test_duplicate_account_is_rejected(self):
        import sqlite3
        with self.assertRaises(sqlite3.IntegrityError), identites.connexion() as conn:
            identites.ajouter(conn, "tech", "Doublon", "technicien", outils.MDP)

    def test_password_can_be_reset(self):
        with identites.connexion() as conn:
            identites.changer_mot_de_passe(conn, "tech", "nouveau-mot-de-passe")
            self.assertEqual(identites.authentifier(conn, "tech", "nouveau-mot-de-passe")["identifiant"], "tech")
            with self.assertRaises(identites.IdentiteRefusee):
                identites.authentifier(conn, "tech", outils.MDP)

    def test_deactivated_account_cannot_log_in(self):
        with identites.connexion() as conn:
            identites.desactiver(conn, "tech")
            with self.assertRaises(identites.IdentiteRefusee):
                identites.authentifier(conn, "tech", outils.MDP)


class SessionTests(outils.BaseTemporaire):
    def test_session_round_trip(self):
        with identites.connexion() as conn:
            compte = identites.lire_session(conn, self.jeton_resp)
        self.assertEqual((compte["identifiant"], compte["role"], compte["canal"]), ("resp", "responsable", "web"))

    def test_session_expires(self):
        jeton = identites.emettre_session(self.tech, duree=60, now=time.time() - 3600)
        with self.assertRaisesRegex(identites.IdentiteRefusee, "invalide"), identites.connexion() as conn:
            identites.lire_session(conn, jeton)

    def test_session_key_differs_from_approval_key(self):
        import maintenance
        self.assertNotEqual(identites.cle_jwt(), maintenance.secret())

    def test_garbage_token_is_refused(self):
        with self.assertRaises(identites.IdentiteRefusee), identites.connexion() as conn:
            identites.lire_session(conn, "pas.un.jwt")


class LiaisonMessagerieTests(outils.BaseTemporaire):
    def test_link_code_binds_account_once(self):
        with identites.connexion() as conn:
            code = identites.creer_code_liaison(conn, "tech")
            self.assertEqual(identites.lier_avec_code(conn, "telegram", 42, code.lower())["identifiant"], "tech")
            self.assertEqual(identites.compte_messagerie(conn, "telegram", "42")["role"], "technicien")
            with self.assertRaises(identites.IdentiteRefusee):
                identites.lier_avec_code(conn, "telegram", 43, code)     # usage unique

    def test_expired_code_is_refused(self):
        with identites.connexion() as conn:
            code = identites.creer_code_liaison(conn, "tech", now=time.time() - 3600)
            with self.assertRaises(identites.IdentiteRefusee):
                identites.lier_avec_code(conn, "telegram", 42, code)

    def test_unlinked_or_unlinked_again_account_is_refused(self):
        with identites.connexion() as conn:
            identites.lier(conn, "discord", "7", "resp")
            identites.delier(conn, "discord", "7")
            with self.assertRaises(identites.IdentiteRefusee):
                identites.compte_messagerie(conn, "discord", "7")

    def test_unknown_channel_is_rejected(self):
        with self.assertRaises(ValueError), identites.connexion() as conn:
            identites.lier(conn, "whatsapp", "1", "tech")


class AuthApiTests(outils.BaseTemporaire):
    def setUp(self):
        super().setUp()
        self.client = TestClient(api.app)

    def messagerie(self, cle="cle-bot-de-test", **corps):
        return self.client.post("/auth/messagerie", headers={"X-Cle-Service": cle},
                                json=dict(dict(canal="telegram", compte_id="42"), **corps))

    def test_login_then_me(self):
        session = self.client.post("/auth/connexion", json=dict(identifiant="resp", mot_de_passe=outils.MDP)).json()
        moi = self.client.get("/auth/moi", headers=self.entete(session["jeton"])).json()
        self.assertEqual((moi["identifiant"], moi["role"]), ("resp", "responsable"))
        self.assertNotIn("jeton", moi)

    def test_bad_login_gives_401(self):
        r = self.client.post("/auth/connexion", json=dict(identifiant="resp", mot_de_passe="non"))
        self.assertEqual(r.status_code, 401)

    def test_bot_session_needs_service_key(self):
        self.assertEqual(self.messagerie(cle="mauvaise").status_code, 401)
        self.assertEqual(self.client.post("/auth/messagerie", json=dict(canal="telegram", compte_id="42")).status_code, 401)

    def test_bot_session_disabled_without_configured_key(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ, {"MAINTIDOC_CLE_BOT": ""}):
            self.assertEqual(self.messagerie().status_code, 503)

    def test_bot_link_flow_over_http(self):
        self.assertEqual(self.messagerie().status_code, 403)                  # pas encore lié
        code = self.client.post("/auth/code-liaison", headers=self.h_tech).json()["code"]
        session = self.messagerie(code=code).json()
        self.assertEqual((session["utilisateur"]["identifiant"], session["utilisateur"]["role"]), ("tech", "technicien"))
        self.assertEqual(self.messagerie().status_code, 200)                  # lié : plus besoin de code
        with identites.connexion() as conn:
            self.assertEqual(identites.lire_session(conn, session["jeton"])["canal"], "telegram")


if __name__ == "__main__":
    unittest.main()

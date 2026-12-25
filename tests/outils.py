"""Outils communs aux tests : base SQLite temporaire, comptes et jetons de session.

Importé avant api : fixe le secret, le journal et les limites pour toute la suite.
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
os.environ["MAINTIDOC_SECRET"] = "secret-de-test"
os.environ.setdefault("MAINTIDOC_JOURNAL", str(Path(tempfile.gettempdir()) / "maintidoc_tests_journal.jsonl"))
os.environ["MAINTIDOC_CLE_BOT"] = "cle-bot-de-test"

import api  # noqa: E402
import identites  # noqa: E402
import maintenance  # noqa: E402

identites.ITERATIONS = 1_000   # hachage rapide en test (200 000 en production)
MDP = "mot-de-passe-test"


class BaseTemporaire(unittest.TestCase):
    """Chaque test travaille sur une base SQLite neuve, avec deux comptes :
    « tech » (technicien) et « resp » (responsable)."""

    def setUp(self):
        self.dossier = tempfile.TemporaryDirectory()
        self.ancienne_base = maintenance.BASE
        maintenance.BASE = Path(self.dossier.name) / "m.db"
        api._appels.clear()
        with identites.connexion() as conn:
            self.tech = identites.ajouter(conn, "tech", "Technicien Test", "technicien", MDP)
            self.resp = identites.ajouter(conn, "resp", "Responsable Test", "responsable", MDP)
        self.jeton_tech = identites.emettre_session(self.tech)
        self.jeton_resp = identites.emettre_session(self.resp)

    def tearDown(self):
        maintenance.BASE = self.ancienne_base
        api._appels.clear()
        self.dossier.cleanup()

    @staticmethod
    def entete(jeton):
        return {"Authorization": f"Bearer {jeton}"}

    @property
    def h_tech(self):
        return self.entete(self.jeton_tech)

    @property
    def h_resp(self):
        return self.entete(self.jeton_resp)

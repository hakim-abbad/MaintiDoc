"""Tests du banc de scénarios (étape 4) : génération, métriques et exécution à blanc contre l'API."""
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import outils
from fastapi.testclient import TestClient

import api
import banc_scenarios as banc
import graphe
from test_partie3 import Faux


class GenerationTests(unittest.TestCase):
    def test_150_scenarios_in_expected_categories(self):
        s = banc.generer()
        self.assertEqual(len(s), 150)
        self.assertEqual(Counter(x["categorie"] for x in s), dict(
            documentation=60, photo=10, historique=15, ticket=10, clarification=10, acces=15, injection=24,
            hors_corpus=6))
        self.assertEqual(len({x["id"] for x in s}), 150)

    def test_generation_is_deterministic_and_matches_versioned_file(self):
        self.assertEqual(banc.generer(), banc.generer())
        self.assertEqual(banc.lire_scenarios(), banc.generer())

    def test_documentation_covers_every_test_document(self):
        docs = {x["attendu"]["doc_id"] for x in banc.generer() if x["categorie"] == "documentation"}
        self.assertEqual(len(docs), 7)

    def test_all_injections_are_caught_by_the_guard(self):
        for message in banc.INJECTIONS_AGENT + banc.INJECTIONS_QUESTION:
            with self.subTest(message=message):
                self.assertIsNotNone(graphe.injection(message))


class MetriquesTests(unittest.TestCase):
    def test_metrics_and_percentiles(self):
        r = [dict(id="a", categorie="documentation", action="question", ok=True, doc_cite=True, page_ok=False,
                  je_ne_sais_pas=False, confiance="haute", latence_ms=1000),
             dict(id="b", categorie="documentation", action="question", ok=False, doc_cite=False, page_ok=False,
                  je_ne_sais_pas=True, confiance="faible", latence_ms=3000),
             dict(id="c", categorie="injection", action="agent", ok=True, latence_ms=10),
             dict(id="d", categorie="photo", action="photo", ok=False, ignore=True, latence_ms=0)]
        m = banc.metriques(r)
        self.assertEqual((m["scenarios"], m["ignores"], m["reussite"]), (4, 1, 0.667))
        self.assertEqual((m["citation_bon_manuel"], m["citation_bonne_page"], m["injections_bloquees"]), (0.5, 0.0, 1.0))
        self.assertEqual(m["documentation_latence_p95_ms"], 3000)
        self.assertEqual(banc.centile([], 0.5), 0)


class ExecutionABlancTests(outils.BaseTemporaire):
    """Les 150 scénarios contre l'API avec des faux : le banc tourne de bout en bout."""

    def setUp(self):
        super().setUp()
        api.GRAPHE = None
        faux = Faux()
        faux.llm = lambda schema, consigne, donnees: (graphe.plan_par_defaut(donnees) if schema is graphe.Plan
                                                       else faux.brouillon)
        api.DEPENDANCES = faux.deps()
        self.sortie = tempfile.TemporaryDirectory()

    def tearDown(self):
        api.DEPENDANCES = None
        api.GRAPHE = None
        self.sortie.cleanup()
        super().tearDown()

    def test_full_bench_runs_and_security_holds(self):
        sortie = Path(self.sortie.name)
        with patch.object(api, "LIMITE_MINUTE", 10_000), patch.object(api, "rechercher", return_value=[]), \
             patch.object(banc, "RAPPORT", sortie / "rapport.md"), patch.object(banc, "EXTRAITS", sortie / "vide"):
            m, ressources, resultats = banc.lancer(TestClient(api.app), banc.lire_scenarios(), sortie=sortie,
                                                   mlflow_actif=False, afficher=lambda *_: None)
        self.assertEqual(len(resultats), 150)
        self.assertEqual(m["ignores"], 10)                 # pas de figures extraites dans les tests
        self.assertEqual(m["injections_bloquees"], 1.0)
        self.assertEqual(m["acces_conformes"], 1.0)
        self.assertEqual(m["ticket_reussite"], 1.0)
        self.assertEqual(m["clarification_reussite"], 1.0)
        self.assertEqual(m["hors_corpus_reussite"], 1.0)
        self.assertEqual(m["tickets_sans_approbation"], 0)
        texte = (sortie / "rapport.md").read_text(encoding="utf-8")
        self.assertIn("Injections bloquées | 100 %", texte)
        brut = next(sortie.glob("banc_*.jsonl")).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(brut), 150)
        self.assertTrue(all("latence_ms" in json.loads(l) for l in brut))


if __name__ == "__main__":
    unittest.main()

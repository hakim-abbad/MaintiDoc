"""Tests de déploiement (étape 4) : Docker Compose, dépendances, prompts et secrets versionnés."""
import re
import unittest

import outils
import yaml
from fastapi.testclient import TestClient

import api
import prompts

ROOT = outils.ROOT


def compose():
    with open(ROOT / "compose.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


class ComposeTests(unittest.TestCase):
    def test_all_services_are_declared(self):
        services = set(compose()["services"])
        self.assertTrue({"qdrant", "ollama", "ollama-modeles", "mcp", "api", "streamlit", "bot", "mlflow"} <= services)

    def test_external_images_are_pinned(self):
        for nom, service in compose()["services"].items():
            image = service.get("image", "")
            with self.subTest(service=nom):
                self.assertRegex(image, r":[\w.\-]+$")
                self.assertNotIn(":latest", image)

    def test_ports_are_bound_to_localhost_only(self):
        for nom, service in compose()["services"].items():
            for port in service.get("ports", []):
                with self.subTest(service=nom, port=port):
                    self.assertTrue(str(port).startswith("127.0.0.1:"))

    def test_no_secret_is_written_in_compose(self):
        texte = (ROOT / "compose.yaml").read_text(encoding="utf-8")
        self.assertNotRegex(texte, r"(MAINTIDOC_SECRET|MAINTIDOC_CLE_BOT|TELEGRAM_TOKEN)\s*:\s*\S")

    def test_services_reach_each_other_by_name(self):
        env = compose()["services"]["api"]["environment"]
        self.assertEqual((env["QDRANT_URL"], env["MAINTIDOC_MCP_URL"]), ("http://qdrant:6333", "http://mcp:23000/mcp"))
        self.assertEqual(compose()["services"]["mcp"]["environment"]["MAINTIDOC_MCP_HOST"], "0.0.0.0")

    def test_bot_is_optional(self):
        self.assertEqual(compose()["services"]["bot"]["profiles"], ["bot"])


class FichiersTests(unittest.TestCase):
    def test_requirements_are_all_pinned(self):
        for ligne in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
            ligne = ligne.strip()
            if ligne and not ligne.startswith("#"):
                with self.subTest(ligne=ligne):
                    self.assertRegex(ligne, r"^[\w.\-\[\]]+==[\w.]+$")

    def test_dockerfile_runs_as_non_root(self):
        texte = (ROOT / "Dockerfile").read_text(encoding="utf-8")
        self.assertRegex(texte, r"(?m)^USER maintidoc$")
        self.assertRegex(texte, r"FROM python:3\.13-slim")

    def test_secrets_are_kept_out_of_git_and_images(self):
        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for motif in ("/.env", "/data/.secret_approbation", "/data/maintenance.db", "/data/journal.jsonl"):
            self.assertIn(motif, gitignore)
        dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
        self.assertIn(".env", dockerignore)
        self.assertIn("data", dockerignore)

    def test_env_example_has_no_secret_values(self):
        for ligne in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
            if re.match(r"(MAINTIDOC_SECRET|MAINTIDOC_CLE_BOT|TELEGRAM_TOKEN|POSTGRES_PASSWORD)=", ligne):
                self.assertTrue(ligne.endswith("="), ligne)


class VersionsTests(unittest.TestCase):
    def test_prompts_are_loaded_from_versioned_files(self):
        self.assertEqual(prompts.charger("planificateur"),
                         (ROOT / "prompts" / "planificateur.txt").read_text(encoding="utf-8").rstrip("\n"))
        self.assertIn(api.JE_NE_SAIS_PAS, api.CONSIGNE)
        self.assertNotIn("{je_ne_sais_pas}", api.CONSIGNE)

    def test_prompt_fingerprints_are_stable_and_complete(self):
        v = prompts.versions()
        self.assertEqual(set(v) - {"ensemble"}, {"rag_reponse", "planificateur", "brouillon_ticket", "vlm_photo",
                                                  "vlm_figure"})
        self.assertEqual(v, prompts.versions())
        self.assertTrue(all(re.fullmatch(r"[0-9a-f]{12}", e) for e in v.values()))

    def test_version_route_exposes_models_and_prompts(self):
        v = TestClient(api.app).get("/version").json()
        self.assertEqual(v["prompts"], prompts.versions())
        self.assertEqual(v["modeles"]["llm"], api.GENERATEUR)
        self.assertEqual(v["budgets"]["appels_mcp"], 3)


class VersionRerankerTests(unittest.TestCase):
    def test_fine_tuned_reranker_gets_a_versioned_card(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import finetune_reranker
        with tempfile.TemporaryDirectory() as d:
            modele, racine = Path(d) / "reranker", Path(d) / "depot"
            modele.mkdir()
            (modele / "model.safetensors").write_bytes(b"poids")
            (racine / "entrainement").mkdir(parents=True)
            for n in ("train", "val", "test"):
                (racine / "entrainement" / f"{n}.jsonl").write_text(n, encoding="utf-8")
            bilan = dict(choix=dict(config=dict(nom="lora-liste-1e-4", adaptateur="lora", perte="liste", lr=1e-4),
                                    graine=1, epoque=1, val={"nDCG@5": 0.40, "MRR@10": 0.38}),
                         validation_origine={"nDCG@5": 0.32}, test={}, ecarts_test={})
            with patch.object(finetune_reranker, "RERANKER_ADAPTE", modele), patch.object(finetune_reranker, "ROOT", racine), \
                 patch.object(finetune_reranker, "SORTIE", racine / "entrainement"), patch.object(api, "RERANKER_ADAPTE", modele):
                fiche = finetune_reranker.versionner(bilan)
                self.assertEqual(api.version_reranker()["version"], fiche["version"])
            self.assertEqual(len(fiche["version"]), 12)
            self.assertEqual(fiche["hyperparametres"]["longueur"], 384)
            self.assertEqual(set(fiche["donnees"]), {"train", "val", "test"})
            self.assertTrue((racine / "modeles" / "reranker-maintidoc.json").exists())


if __name__ == "__main__":
    unittest.main()


class NouvelleTentativeMcpTests(unittest.TestCase):
    """L'API refait un appel MCP si la connexion échoue une fois (serveur pas encore prêt)."""

    def lancer(self, echecs):
        import asyncio
        from contextlib import asynccontextmanager
        from types import SimpleNamespace
        from unittest import mock

        import api
        appels = []

        class Client:
            def __init__(self, *_):
                pass

            @asynccontextmanager
            async def session(self, _nom):
                appels.append(1)
                if len(appels) <= echecs:
                    raise OSError("serveur MCP pas prêt")
                yield SimpleNamespace(call_tool=mock.AsyncMock(return_value=SimpleNamespace(
                    structuredContent={"result": {"ok": True}}, content=[])))

        with mock.patch("langchain_mcp_adapters.client.MultiServerMCPClient", Client), \
                mock.patch.object(api.asyncio, "sleep", mock.AsyncMock()):
            return asyncio.run(api.mcp_agent("get_open_tickets", {})), len(appels)

    def test_second_attempt_succeeds(self):
        self.assertEqual(self.lancer(echecs=1), ({"ok": True}, 2))

    def test_two_failures_raise(self):
        with self.assertRaises(OSError):
            self.lancer(echecs=2)

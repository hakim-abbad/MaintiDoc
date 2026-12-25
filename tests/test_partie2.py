"""Tests de la partie 2 (multimodal, reranker, API) : sans Qdrant, Ollama ni GPU."""
import json
import sys
import unittest
from pathlib import Path
from random import Random
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import outils  # noqa: E402  (secret, journal et comptes de test)
import api  # noqa: E402
import dataset_reranker  # noqa: E402
import evaluer  # noqa: E402
import index_qdrant  # noqa: E402
import ingestion  # noqa: E402
import vlm  # noqa: E402


def point(id_, doc="a", page=1, texte="t", type_="texte"):
    return SimpleNamespace(id=id_, payload=dict(doc_id=doc, page=page, texte=texte, type=type_))


class DecoupageJeuxTests(unittest.TestCase):
    def test_split_by_document_and_family(self):
        familles = {"pompes": {f"p{i}" for i in range(18)}, "compresseurs": {f"c{i}" for i in range(16)}}
        jeux = dataset_reranker.decouper_documents(familles)
        self.assertEqual(set(jeux), familles["pompes"] | familles["compresseurs"])  # un seul jeu par document
        for docs in familles.values():
            valeurs = [jeux[d] for d in docs]
            self.assertGreaterEqual(valeurs.count("test"), 3)
            self.assertGreaterEqual(valeurs.count("val"), 2)
        self.assertEqual(jeux, dataset_reranker.decouper_documents(familles))  # déterministe

    def test_sampling_keeps_small_documents(self):
        par_doc = {"gros": [{"g": i} for i in range(500)], "petit": [{"p": i} for i in range(6)]}
        choisis = dataset_reranker.echantillonner(par_doc, 100, Random(0))
        self.assertEqual(sum(1 for c in choisis if c in par_doc["petit"]), 4)
        self.assertGreater(len(choisis), 90)

    def test_hard_negatives_skip_positive_and_neighbour_pages(self):
        positif = dict(id="p", doc_id="a", page=10, texte="purger le réservoir")
        candidats = [point("p", "a", 10), point("x", "a", 11), point("y", "b", 10, "purger le réservoir"),
                     point("z", "a", 14), point("w", "c", 2)]
        self.assertEqual([p.id for p in dataset_reranker.negatifs_difficiles(candidats, positif, 2)], ["z", "w"])


class MetriquesTests(unittest.TestCase):
    def test_ranking_metrics(self):
        m = evaluer.resumer([1, 2, None, 11])
        self.assertAlmostEqual(m["MRR@10"], 1.5 / 4)
        self.assertAlmostEqual(m["nDCG@5"], (1 + 1 / evaluer.math.log2(3)) / 4)
        self.assertAlmostEqual(m["Recall@30"], 0.75)
        self.assertEqual(evaluer.rang(["a", "b"], "b"), 2)
        self.assertIsNone(evaluer.rang(["a"], "b"))


class RechercheTests(unittest.TestCase):
    def test_clip_prefetches_are_restricted_to_figures_and_rights(self):
        conditions = index_qdrant.filtre("pompes", "technicien")
        liste = index_qdrant.prefetches(conditions, [0.1] * 4, "creux", clip_texte=[0.2] * 2, clip_image=[0.3] * 2)
        self.assertEqual([p.using for p in liste], ["dense", "bm25", "clip", "clip"])
        cles = [c.key for c in liste[2].filter.must]
        self.assertEqual(cles, ["acces", "famille", "type"])
        self.assertEqual(liste[2].filter.must[-1].match.value, "figure")
        self.assertEqual(len(index_qdrant.prefetches(conditions, [0.1], "creux")), 2)

    def test_reranker_reorders_and_none_mode_keeps_order(self):
        points = [point("a", texte="x"), point("b", texte="y")]
        for p in points:
            p.payload.update(fabricant="f", modele="m", famille="pompes")
        self.assertEqual(index_qdrant.reordonner("q", list(points), "aucun"), points)
        faux = MagicMock()
        faux.predict.return_value = [0.1, 0.9]
        with patch.object(index_qdrant, "reranker", return_value=faux):
            self.assertEqual([p.id for p in index_qdrant.reordonner("q", list(points), "base")], ["b", "a"])

    def test_figure_description_is_added_to_indexed_text(self):
        frag = ingestion.Fragment("Figure page 3 du manuel x. Texte autour de la figure : roue",
                                  dict(type="figure", image="extraits/corpus/d/p003-f1.png"))
        enrichi = index_qdrant.enrichir_figure(frag, {"p003-f1.png": "Vue éclatée de la pompe"})
        self.assertIn("Description (modèle vision) : Vue éclatée de la pompe", enrichi.texte)
        self.assertEqual(enrichi.metadata["description"], "Vue éclatée de la pompe")
        self.assertIs(index_qdrant.enrichir_figure(frag, {}), frag)

    def test_vectors_are_reused_only_when_encoded_text_is_unchanged(self):
        meta = dict(fabricant="f", modele="m", famille="pompes", type="texte", page=1)
        frag = ingestion.Fragment("texte", meta)
        ancien = SimpleNamespace(vector={"dense": [1.0], "bm25": "s"}, payload=dict(meta, texte="texte"))
        self.assertEqual(index_qdrant.vecteurs_reutilisables(frag, ancien), {"dense": [1.0], "bm25": "s"})
        ancien.payload["texte"] = "autre"
        self.assertIsNone(index_qdrant.vecteurs_reutilisables(frag, ancien))
        self.assertIsNone(index_qdrant.vecteurs_reutilisables(frag, None))


class ApiPartie2Tests(outils.BaseTemporaire):
    points = [point("1", texte="Schéma de la roue", type_="figure"),
              point("2", texte="Aligner l'accouplement.")]

    def setUp(self):
        super().setUp()
        for p in self.points:
            p.payload.update(fichier="pompes/a.pdf", image="extraits/x.png" if p.payload["type"] == "figure" else None)

    def test_structured_answer_with_confidence_rules(self):
        sortie = api.SortieModele(reponse="Voir le schéma", sources=[1], confiance="haute")
        self.assertEqual(api.assembler(sortie, self.points).confiance, "moyenne")  # figure seule
        sortie = api.SortieModele(reponse="Aligner", sources=[2], confiance="haute")
        r = api.assembler(sortie, self.points)
        self.assertEqual((r.confiance, r.sources[0].page, r.besoin_clarification), ("haute", 1, False))
        r = api.assembler(api.SortieModele(reponse="Tokyo", sources=[]), self.points)
        self.assertEqual((r.reponse, r.confiance), (api.JE_NE_SAIS_PAS, "faible"))

    def test_clarification_is_returned_without_sources(self):
        sortie = api.SortieModele(reponse="", sources=[2], besoin_clarification=True,
                                  question_clarification="Quel modèle de pompe ?")
        r = api.assembler(sortie, self.points)
        self.assertTrue(r.besoin_clarification)
        self.assertEqual((r.reponse, r.sources), ("Quel modèle de pompe ?", []))

    def test_photo_route_validates_type_and_asks_when_ambiguous(self):
        client = TestClient(api.app, headers=self.h_tech)
        r = client.post("/question/photo", data={"question": "Que signifie ce voyant ?"},
                        files={"photo": ("a.txt", b"texte", "text/plain")})
        self.assertEqual(r.status_code, 415)
        analyse = vlm.AnalysePhoto(description="Photo floue", requete_recherche="voyant", ambigu=True,
                                   question_clarification="Le voyant de gauche ou de droite ?")
        with patch.object(api, "analyser_photo", return_value=analyse), patch.object(api, "rechercher") as cherche:
            r = client.post("/question/photo", data={"question": "Que signifie ce voyant ?"},
                            files={"photo": ("a.png", b"\x89PNG", "image/png")})
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["besoin_clarification"])
        cherche.assert_not_called()

    def test_photo_route_searches_with_image_and_role(self):
        analyse = vlm.AnalysePhoto(description="Voyant orange", requete_recherche="voyant orange défaut", ambigu=False)
        with patch.object(api, "analyser_photo", return_value=analyse), \
             patch.object(api, "rechercher", return_value=[]) as cherche:
            # Le rôle vient du jeton (responsable), pas du champ envoyé par le client.
            r = TestClient(api.app, headers=self.h_resp).post(
                "/question/photo", data={"question": "Ce voyant ?", "role": "technicien"},
                files={"photo": ("a.jpg", b"jpeg", "image/jpeg")})
        self.assertEqual(r.json()["reponse"], api.JE_NE_SAIS_PAS)
        args, kwargs = cherche.call_args
        self.assertIn("voyant orange défaut", args[0])
        self.assertEqual((args[2], kwargs["image"]), ("responsable", b"jpeg"))

    def test_figures_route_needs_text_or_photo_and_authentication(self):
        self.assertEqual(TestClient(api.app).post("/figures", data={"texte": "roue"}).status_code, 401)
        client = TestClient(api.app, headers=self.h_tech)
        self.assertEqual(client.post("/figures", data={}).status_code, 422)


class StreamlitTests(unittest.TestCase):
    def test_app_requires_login_then_sends_token_and_family(self):
        from streamlit.testing.v1 import AppTest

        reponse = dict(reponse="Ouvrir la purge (a.pdf, p. 3)", confiance="haute", besoin_clarification=False,
                       question_clarification=None, analyse_photo=None,
                       sources=[dict(fichier="compresseurs/a.pdf", page=3, type="texte", extrait="Ouvrir", image=None)])
        sante = MagicMock()
        sante.json.return_value = {"ok": True, "qdrant": 10, "ollama": []}
        with patch("httpx.get", return_value=sante), patch("httpx.Client") as client:
            client.return_value.__enter__.return_value.post.return_value = MagicMock(
                status_code=200, json=MagicMock(return_value=reponse))
            app = AppTest.from_file(str(ROOT / "scripts" / "app.py"), default_timeout=60).run()
            self.assertEqual(len(app.text_area), 0)          # pas de question sans connexion
            self.assertEqual(app.sidebar.text_input[0].label, "Identifiant")
            app.session_state["jeton"] = "jeton-de-test"
            app.session_state["compte"] = dict(identifiant="resp", nom="Resp", role="responsable")
            app.run()
            app.selectbox[0].set_value("compresseurs")
            app.text_area[0].set_value("Comment purger le réservoir ?")
            app.button[0].click().run()
            self.assertFalse(app.exception)
            route, = client.return_value.__enter__.return_value.post.call_args.args
            corps = client.return_value.__enter__.return_value.post.call_args.kwargs["json"]
            entetes = client.call_args.kwargs["headers"]
        self.assertEqual(route, "/question")
        self.assertEqual(corps, dict(question="Comment purger le réservoir ?", famille="compresseurs"))
        self.assertEqual(entetes["Authorization"], "Bearer jeton-de-test")  # le rôle vient du jeton
        self.assertIn("Ouvrir la purge", app.markdown[-1].value if app.markdown else "")


class VlmTests(unittest.TestCase):
    def test_photo_analysis_is_validated(self):
        client = MagicMock()
        contenu = {"description": "Panneau avec un voyant orange.", "equipement": "Compresseur",
                   "textes_lus": ["DEFAUT", "DEFAUT", " "], "voyants": [{"couleur": "orange", "etat": "allumé"}],
                   "requete_recherche": "voyant orange compresseur", "ambigu": False}
        client.post.return_value.json.return_value = {"message": {"content": json.dumps(contenu)}}
        analyse = vlm.analyser_photo(client, b"png", "Que signifie ce voyant ?")
        self.assertEqual(analyse.textes_lus, ["DEFAUT"])
        self.assertEqual(client.post.call_args.kwargs["json"]["format"]["title"], "AnalysePhoto")
        client.post.return_value.json.return_value = {"message": {"content": '{"description": 3}'}}
        with self.assertRaises(vlm.AnalyseError):
            vlm.analyser_photo(client, b"png")

    def test_large_figures_are_downscaled_before_vlm(self):
        import io
        from PIL import Image

        def png(taille):
            sortie = io.BytesIO()
            Image.new("RGB", taille, "white").save(sortie, format="PNG")
            return sortie.getvalue()

        petite = png((300, 200))
        self.assertIs(vlm.reduire(petite), petite)
        with Image.open(io.BytesIO(vlm.reduire(png((2000, 1000))))) as img:
            self.assertEqual(img.size, (768, 384))


if __name__ == "__main__":
    unittest.main()

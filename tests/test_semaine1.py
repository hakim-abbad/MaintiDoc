"""Tests de la semaine 1 : ils tournent sans Qdrant ni Ollama (fonctions pures et PDF synthétiques)."""
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pymupdf
from PIL import Image
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import api  # noqa: E402
import index_qdrant  # noqa: E402
import ingestion  # noqa: E402

SOURCE = dict(fabricant="goulds", modele="3196_i_frame", langue="en", telecharge_le="2026-12-05")


class DecoupageTests(unittest.TestCase):
    def test_fragments_respect_size_and_overlap(self):
        phrases = [f"Phrase numéro {i} sur l'entretien de la garniture mécanique." for i in range(60)]
        fragments = ingestion.decouper(" ".join(phrases), taille=800, chevauchement=120)
        self.assertGreater(len(fragments), 3)
        self.assertTrue(all(len(f) <= 800 for f in fragments))
        # Le chevauchement : chaque fragment commence par la fin du précédent.
        for precedent, suivant in zip(fragments, fragments[1:]):
            debut = suivant.split("\n")[0]
            self.assertIn(debut, precedent)
        # Aucun contenu perdu.
        self.assertIn("Phrase numéro 59", fragments[-1])

    def test_paragraphs_are_kept_together_when_possible(self):
        texte = "Étape 1 : couper l'alimentation.\n\nÉtape 2 : purger le réservoir."
        self.assertEqual(ingestion.decouper(texte), ["Étape 1 : couper l'alimentation.\nÉtape 2 : purger le réservoir."])

    def test_long_unbroken_text_is_cut_and_empty_text_ignored(self):
        fragments = ingestion.decouper("x" * 2000, taille=800, chevauchement=0)
        self.assertEqual([len(f) for f in fragments], [800, 800, 400])
        self.assertEqual(ingestion.decouper("  \n\n "), [])

    def test_cleaning_removes_table_of_contents_dots(self):
        self.assertEqual(ingestion.nettoyer("Installation ........... 12"), "Installation ... 12")


class MetadonneesTests(unittest.TestCase):
    def test_document_metadata(self):
        meta = ingestion.metadonnees_document("pompes/goulds_3196_i_frame_en.pdf", SOURCE)
        self.assertEqual(meta["famille"], "pompes")
        self.assertEqual(meta["doc_id"], "goulds_3196_i_frame_en")
        self.assertEqual(meta["version"], "2026-12-05")
        self.assertEqual(meta["acces"], ["technicien"])

    def test_ids_are_deterministic_and_distinct(self):
        base = dict(doc_id="d", page=3, type="texte")
        a = ingestion.Fragment("a", dict(base, numero="x1"))
        self.assertEqual(a.id, ingestion.Fragment("autre texte", dict(base, numero="x1")).id)
        self.assertNotEqual(a.id, ingestion.Fragment("a", dict(base, numero="x2")).id)

    def test_encoded_text_carries_document_context(self):
        frag = ingestion.Fragment("Serrer à 40 N.m", dict(ingestion.metadonnees_document(
            "pompes/goulds_3196_i_frame_en.pdf", SOURCE), page=7, type="texte", numero="x1"))
        texte = ingestion.texte_a_encoder(frag)
        self.assertTrue(texte.startswith("goulds 3196 i frame (pompes, texte, page 7)"))
        self.assertTrue(texte.endswith("Serrer à 40 N.m"))

    def test_synthetic_pdf_gives_text_and_figure_with_page(self):
        with TemporaryDirectory() as tmp, patch.object(ingestion, "ROOT", Path(tmp)):
            with pymupdf.open() as doc:
                doc.new_page()
                page = doc.new_page()
                page.insert_text((50, 80), "Vidanger l'huile toutes les 500 heures de fonctionnement.")
                buf = io.BytesIO()
                Image.new("RGB", (300, 300), "red").save(buf, format="PNG")
                page.insert_image((50, 120, 250, 320), stream=buf.getvalue())
                chemin = Path(tmp) / "c.pdf"
                doc.save(chemin)
            meta = ingestion.metadonnees_document("compresseurs/c.pdf", SOURCE)
            with patch.object(ingestion, "EXTRAITS", Path(tmp) / "extraits"):
                fragments = ingestion.extraire_document(chemin, meta)
            types = {f.metadata["type"]: f for f in fragments}
            self.assertEqual(set(types), {"texte", "figure"})
            self.assertEqual(types["texte"].metadata["page"], 2)
            self.assertIn("500 heures", types["texte"].texte)
            self.assertTrue((Path(tmp) / types["figure"].metadata["image"]).exists())
            self.assertIn("Vidanger", types["figure"].texte)  # texte voisin = légende approximative


class FiltreTests(unittest.TestCase):
    def test_role_filter_is_always_present(self):
        f = index_qdrant.filtre()
        self.assertEqual(len(f.must), 1)
        self.assertEqual(f.must[0].key, "acces")
        self.assertEqual(f.must[0].match.any, ["technicien"])

    def test_manager_sees_technician_documents_and_family_filter(self):
        f = index_qdrant.filtre("pompes", "responsable")
        self.assertEqual(f.must[0].match.any, ["technicien", "responsable"])
        self.assertEqual((f.must[1].key, f.must[1].match.value), ("famille", "pompes"))

    def test_unknown_role_or_family_is_refused(self):
        with self.assertRaises(PermissionError):
            index_qdrant.filtre(role="admin")
        with self.assertRaises(ValueError):
            index_qdrant.filtre(famille="turbines")


class ApiTests(unittest.TestCase):
    points = [SimpleNamespace(payload=dict(fichier="pompes/a.pdf", page=4, type="texte", texte="Aligner l'accouplement."))]

    def test_answer_keeps_only_valid_sources(self):
        r = api.assembler(api.SortieModele(reponse="Aligner (a.pdf, p. 4)", sources=[1, 1, 9]), self.points)
        self.assertEqual([(s.fichier, s.page) for s in r.sources], [("pompes/a.pdf", 4)])

    def test_answer_without_valid_source_becomes_i_dont_know(self):
        for sortie in (api.SortieModele(reponse="Tokyo", sources=[]),
                       api.SortieModele(reponse="Tokyo", sources=[7]),
                       api.SortieModele(reponse="Je ne sais pas.", sources=[1])):
            self.assertEqual(api.assembler(sortie, self.points).reponse, api.JE_NE_SAIS_PAS)

    def test_request_validation(self):
        # Étape 4 : le rôle ne fait plus partie de la question (il vient du compte) ;
        # un champ « role » envoyé par le client est ignoré.
        self.assertNotIn("role", api.Question(question="Comment purger ?", role="responsable").model_dump())
        with self.assertRaises(ValidationError):
            api.Question(question="Comment purger ?", famille="turbines")


if __name__ == "__main__":
    unittest.main()

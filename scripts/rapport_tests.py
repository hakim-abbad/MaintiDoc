"""Rapport des tests automatisés (livrables L1.6 et L4.4) : exécute la suite et écrit docs/RAPPORT_TESTS.md.

    python scripts/rapport_tests.py

Chaque test est rangé dans une catégorie (documentaire, accès, injection, approbation…) d'après
son module et sa classe, avec son résultat. Le rapport se régénère à chaque version.
"""
import io
import platform
import sys
import time
import unittest
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SORTIE = ROOT / "docs" / "RAPPORT_TESTS.md"

CATEGORIES = [  # (motif dans « module.Classe », catégorie) : le premier qui correspond gagne
    ("InjectionGraphe", "Injection de prompt"), ("InjectionCanaux", "Injection de prompt"),
    ("ControleAcces", "Contrôle d'accès"), ("McpIdentite", "Contrôle d'accès"), ("Filtre", "Contrôle d'accès"),
    ("Approbation", "Approbation et tickets"), ("Jeton", "Approbation et tickets"),
    ("ServeurMcp", "Serveur MCP et base de maintenance"), ("Maintenance", "Serveur MCP et base de maintenance"), ("Graphe", "Agent LangGraph"), ("ApiAgent", "Agent LangGraph"),
    ("test_etape4_identites", "Identités et sessions"), ("test_etape4_bot", "Bot Telegram"),
    ("test_etape4_deploiement", "Déploiement et versions"), ("test_etape4_banc", "Banc de scénarios"),
    ("Streamlit", "Interfaces"), ("Vlm", "Multimodal (VLM, CLIP)"), ("Recherche", "Recherche et reranking"),
    ("Metriques", "Recherche et reranking"), ("DecoupageJeux", "Jeu d'adaptation du reranker"),
    ("test_partie2.Api", "RAG documentaire (réponses, citations)"), ("test_semaine1.Api", "RAG documentaire (réponses, citations)"),
    ("Decoupage", "Ingestion documentaire"), ("Metadonnees", "Ingestion documentaire"),
    ("test_rag", "Partie I (article, PGVector)"),
]


class Collecteur(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.resultats = []

    def _noter(self, test, statut):
        self.resultats.append((test.id(), statut, (test.shortDescription() or "").strip()))

    def addSuccess(self, test):
        super().addSuccess(test)
        self._noter(test, "réussi")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self._noter(test, "ÉCHEC")

    def addError(self, test, err):
        super().addError(test, err)
        self._noter(test, "ERREUR")

    def addSkip(self, test, raison):
        super().addSkip(test, raison)
        self._noter(test, "ignoré")


def categorie(test_id):
    module_classe = ".".join(test_id.split(".")[:2])
    for motif, nom in CATEGORIES:
        if motif in module_classe:
            return nom
    return "Autres"


def main():
    sys.path.insert(0, str(ROOT / "tests"))
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"), top_level_dir=str(ROOT / "tests"))
    debut = time.perf_counter()
    resultat = unittest.TextTestRunner(stream=io.StringIO(), resultclass=Collecteur, verbosity=0).run(suite)
    duree = time.perf_counter() - debut
    groupes = defaultdict(list)
    for test_id, statut, _ in resultat.resultats:
        groupes[categorie(test_id)].append((test_id, statut))
    total, reussis = len(resultat.resultats), sum(s == "réussi" for _, s, _ in resultat.resultats)
    lignes = ["# Rapport des tests automatisés de MaintiDoc", "",
              f"Généré le {time.strftime('%Y-%m-%d %H:%M')} par `scripts/rapport_tests.py` "
              f"(Python {platform.python_version()}, {duree:.1f} s, sans GPU ni réseau).", "",
              f"**{reussis} tests réussis sur {total}.** Les appels au monde extérieur (LLM, VLM, Qdrant) sont "
              "remplacés par des faux ; le serveur MCP et l'API tournent réellement, dans le processus.", "",
              "| Catégorie | Tests | Réussis |", "|---|---|---|"]
    for nom in sorted(groupes, key=lambda n: -len(groupes[n])):
        lignes.append(f"| {nom} | {len(groupes[nom])} | {sum(s == 'réussi' for _, s in groupes[nom])} |")
    lignes += ["", "Tests documentaires sur le système réel : `resultats/semaine1_questions.md` (questions sur le "
               "corpus, temps de réponse, sources) et `resultats/evaluation_test.md` (nDCG@5, MRR@10 des trois "
               "configurations de recherche). Banc de 150 scénarios : `evaluation/rapport_banc.md`.", ""]
    for nom in sorted(groupes):
        lignes += [f"## {nom}", ""]
        lignes += [f"- {'✓' if s == 'réussi' else '✗'} `{t.split('.', 1)[1]}`" + ("" if s == "réussi" else f" : {s}")
                   for t, s in sorted(groupes[nom])]
        lignes.append("")
    SORTIE.write_text("\n".join(lignes), encoding="utf-8")
    print(f"{reussis}/{total} tests réussis, rapport : {SORTIE}")
    return 0 if resultat.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

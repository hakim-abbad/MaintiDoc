"""Retélécharger les manuels du corpus listés dans data/corpus/sources.csv.

Pourquoi ce script ? Les PDF des fabricants ne sont pas versionnés (taille et droits
d'auteur). Le fichier sources.csv garde la trace de chaque document (URL, date,
fabricant, modèle) : n'importe qui peut reconstruire le même corpus avec :

    .\\.venv\\Scripts\\python.exe scripts\\telecharger_corpus.py

Les fichiers déjà présents sont ignorés, ce qui rend le script relançable.
"""
import csv
import sys
from pathlib import Path

import httpx
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "data" / "corpus"


def telecharger(client, url, cible):
    reponse = client.get(url)
    reponse.raise_for_status()
    # Certains sites renvoient une page HTML (erreur, consentement) avec un code 200 :
    # on vérifie que l'on a bien reçu un PDF lisible avant de l'enregistrer.
    if not reponse.content.startswith(b"%PDF"):
        raise ValueError("la réponse n'est pas un PDF")
    with pymupdf.open(stream=reponse.content, filetype="pdf") as doc:
        if doc.page_count == 0:
            raise ValueError("PDF vide")
    temporaire = cible.with_suffix(".part")
    temporaire.write_bytes(reponse.content)
    temporaire.replace(cible)  # écriture atomique : pas de PDF tronqué en cas d'arrêt


def main():
    lignes = list(csv.DictReader((CORPUS / "sources.csv").open(encoding="utf-8")))
    echecs = 0
    with httpx.Client(timeout=90, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0"}) as client:
        for ligne in lignes:
            cible = CORPUS / ligne["fichier"]
            if cible.exists():
                continue
            cible.parent.mkdir(parents=True, exist_ok=True)
            try:
                telecharger(client, ligne["url"], cible)
                print(f"OK     {ligne['fichier']}")
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                echecs += 1
                print(f"ECHEC  {ligne['fichier']} : {exc}", file=sys.stderr)
    print(f"{len(lignes) - echecs}/{len(lignes)} documents disponibles dans {CORPUS}")
    return 1 if echecs else 0


if __name__ == "__main__":
    sys.exit(main())

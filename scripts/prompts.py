"""Prompts versionnés de MaintiDoc.

Les consignes données aux modèles sont des fichiers texte du dossier prompts/,
versionnés par Git comme le code. Chaque consigne a une empreinte (SHA-256, 12
caractères) : l'API l'affiche sur /version et l'évaluation l'enregistre dans MLflow.
On sait ainsi avec quelle version exacte des prompts un résultat a été obtenu, et une
modification de prompt se voit dans l'historique Git comme un changement de code.
"""
import hashlib
from functools import cache
from pathlib import Path

DOSSIER = Path(__file__).resolve().parent.parent / "prompts"


@cache
def charger(nom):
    """Texte exact de la consigne (le saut de ligne final du fichier est retiré)."""
    return (DOSSIER / f"{nom}.txt").read_text(encoding="utf-8").rstrip("\n")


def empreinte(texte):
    return hashlib.sha256(texte.encode()).hexdigest()[:12]


def versions():
    """Empreinte de chaque consigne, plus une empreinte globale de l'ensemble."""
    detail = {f.stem: empreinte(charger(f.stem)) for f in sorted(DOSSIER.glob("*.txt"))}
    return dict(detail, ensemble=empreinte("".join(f"{k}={v};" for k, v in detail.items())))

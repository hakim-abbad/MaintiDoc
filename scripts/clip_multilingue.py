"""Encodeurs CLIP pour la recherche de figures : images et texte multilingue.

Pourquoi deux modèles ? CLIP (clip-ViT-B-32) a été entraîné à placer une image et sa
légende anglaise au même endroit de l'espace vectoriel (512 dimensions). Le modèle
clip-ViT-B-32-multilingual-v1 est un encodeur de texte « élève » entraîné à imiter
l'encodeur texte de CLIP dans plus de 50 langues : une question en français tombe donc
près des images correspondantes, sans réentraîner l'encodeur d'images.

On peut ainsi chercher une figure :
- par du texte français (« vue éclatée de la garniture mécanique ») ;
- par une photo de terrain (photo → vecteur image → figures les plus proches).
"""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
CLIP_IMAGE = "clip-ViT-B-32"
CLIP_TEXTE = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
DIMENSION_CLIP = 512


def _peripherique():
    """CPU par défaut : l'API tourne à côté d'Ollama qui occupe la carte de 4 Go.
    L'indexation et l'entraînement demandent le GPU via MAINTIDOC_DEVICE=cuda."""
    import os

    import torch

    voulu = os.getenv("MAINTIDOC_DEVICE", "cpu")
    return "cuda" if voulu == "cuda" and torch.cuda.is_available() else "cpu"


@lru_cache(maxsize=1)
def encodeur_image():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(CLIP_IMAGE, cache_folder=str(ROOT / ".modeles"), device=_peripherique())


@lru_cache(maxsize=1)
def encodeur_texte():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(CLIP_TEXTE, cache_folder=str(ROOT / ".modeles"), device=_peripherique())


def ouvrir(image):
    """Accepte un chemin, des octets ou une image PIL ; renvoie une image RGB."""
    if isinstance(image, (bytes, bytearray)):
        image = Image.open(BytesIO(image))
    elif isinstance(image, (str, Path)):
        image = Image.open(image)
    return image.convert("RGB")


def vecteurs_images(images, lot=16):
    # normalize_embeddings : vecteurs de norme 1, la distance cosinus devient un produit scalaire.
    return encodeur_image().encode([ouvrir(i) for i in images], batch_size=lot,
                                   normalize_embeddings=True).tolist()


def vecteur_texte(texte):
    return encodeur_texte().encode([texte], normalize_embeddings=True)[0].tolist()

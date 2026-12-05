"""Index Qdrant du corpus et recherche hybride multimodale (bge-m3 + BM25 + CLIP, RRF, reranker).

Pourquoi deux vecteurs par fragment ?
- le vecteur dense (bge-m3, 1 024 dimensions, multilingue) capture le SENS : une
  question en français retrouve un passage anglais qui dit la même chose ;
- le vecteur creux BM25 capture les MOTS EXACTS : références (« 3196 », « SS3 »),
  codes d'erreur, valeurs, que l'embedding dense a tendance à lisser.
Partie 2 : les figures ont en plus un vecteur « clip » (512 dimensions) qui permet de
les retrouver par une question en français ou par une photo, et une description produite
par le modèle vision (qwen2.5vl), indexée comme du texte.

Qdrant interroge chaque vecteur puis fusionne les classements par Reciprocal Rank Fusion
(score = somme de 1/(k + rang)) : pas besoin de calibrer des scores incomparables
(cosinus bge-m3, score BM25, cosinus CLIP). Un cross-encoder réordonne enfin les
30 meilleurs candidats : il lit la question ET le passage ensemble, ce qui est plus
précis que comparer deux vecteurs calculés séparément, mais trop lent pour tout le corpus.

Utilisation (PowerShell, depuis la racine, Qdrant et Ollama démarrés) :
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --decrire-figures
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --indexer
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --question "Comment purger le réservoir ?" --famille compresseurs
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --question "vue éclatée de la garniture" --photo photo.jpg
"""
import argparse
import json
import logging
import os
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import httpx
from qdrant_client import QdrantClient, models

from ingestion import ROOT, Fragment, documents, extraire_document, texte_a_encoder

COLLECTION = "maintidoc"
QDRANT = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODELE_DENSE = "bge-m3"
DIMENSION = 1024
DIMENSION_CLIP = 512
RERANKER_BASE = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"   # 118 M paramètres, multilingue
RERANKER_ADAPTE = ROOT / ".modeles" / "reranker-maintidoc"       # produit par finetune_reranker.py
CANDIDATS = 30
FAMILLES = ("pompes", "compresseurs")

# Les rôles sont hiérarchiques : un responsable voit tout ce que voit un technicien.
# Le filtre est construit ici puis exécuté par Qdrant : un document interdit n'est
# jamais renvoyé au programme, donc jamais montré au LLM. Le mettre dans le prompt
# (« n'utilise pas les documents confidentiels ») serait contournable par injection.
ROLES = {
    "technicien": ["technicien"],
    "responsable": ["technicien", "responsable"],
}

log = logging.getLogger("maintidoc.qdrant")


def filtre(famille=None, role="technicien"):
    """Filtre Qdrant : rôle obligatoire, famille facultative. Rôle inconnu = refus."""
    if role not in ROLES:
        raise PermissionError(f"Rôle inconnu : {role!r}")
    conditions = [models.FieldCondition(key="acces", match=models.MatchAny(any=ROLES[role]))]
    if famille is not None:
        if famille not in FAMILLES:
            raise ValueError(f"Famille inconnue : {famille!r} (attendu : {', '.join(FAMILLES)})")
        conditions.append(models.FieldCondition(key="famille", match=models.MatchValue(value=famille)))
    return models.Filter(must=conditions)


def client_qdrant():
    return QdrantClient(url=QDRANT, timeout=60)


def encoder_dense(http, textes):
    """bge-m3 via Ollama (GPU si disponible). Vecteurs normalisés, distance cosinus."""
    reponse = http.post(f"{OLLAMA}/api/embed", json=dict(model=MODELE_DENSE, input=textes, truncate=True))
    reponse.raise_for_status()
    return reponse.json()["embeddings"]


@lru_cache(maxsize=1)
def modele_bm25():
    """BM25 de fastembed : la tokenisation est faite ici, la pondération IDF par Qdrant.

    Le corpus mélange français et anglais : on désactive la racinisation (un
    raciniseur anglais abîmerait les mots français) et on retire les mots vides
    des deux langues, qui ne portent pas d'information.
    """
    from fastembed import SparseTextEmbedding

    cache = ROOT / ".modeles"
    mots_vides = set()
    for langue in ("english", "french"):
        for fichier in cache.glob(f"models--Qdrant--bm25/snapshots/*/{langue}.txt"):
            mots_vides |= set(fichier.read_text(encoding="utf-8").split())
    return SparseTextEmbedding("Qdrant/bm25", cache_dir=str(cache), disable_stemmer=True,
                               stopwords=mots_vides or None)


def creux(embedding):
    return models.SparseVector(indices=embedding.indices.tolist(), values=embedding.values.tolist())


def sauvegarder_vecteurs(client):
    """Lit tous les points (vecteurs compris) pour pouvoir les réutiliser après recréation."""
    anciens, decalage = {}, None
    while True:
        points, decalage = client.scroll(COLLECTION, limit=512, offset=decalage,
                                         with_payload=True, with_vectors=True)
        anciens.update({str(p.id): p for p in points})
        if decalage is None:
            return anciens


def creer_collection(client):
    """Crée la collection ; la recrée si elle date de la semaine 1 (sans vecteur clip).

    Qdrant ne permet pas d'ajouter un vecteur nommé à une collection existante. Plutôt
    que tout recalculer, on garde les anciens vecteurs en mémoire : l'indexation les
    réutilise pour tout fragment dont le texte n'a pas changé.
    """
    anciens = {}
    if client.collection_exists(COLLECTION):
        vecteurs = client.get_collection(COLLECTION).config.params.vectors
        if "clip" in vecteurs:
            return anciens
        log.info("Collection sans vecteur CLIP : sauvegarde des vecteurs puis recréation")
        anciens = sauvegarder_vecteurs(client)
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DIMENSION, distance=models.Distance.COSINE),
                        "clip": models.VectorParams(size=DIMENSION_CLIP, distance=models.Distance.COSINE)},
        # modifier=IDF : Qdrant calcule l'IDF sur toute la collection, ce qui complète
        # le TF produit par fastembed pour obtenir un vrai score BM25.
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Index de payload : sans eux, chaque filtre parcourrait tous les points.
    for champ in ("famille", "acces", "doc_id", "type", "langue"):
        client.create_payload_index(COLLECTION, champ, models.PayloadSchemaType.KEYWORD)
    return anciens


# --- Figures : descriptions par le modèle vision (étape séparée, voir decrire_figures) ---

def fichier_descriptions(doc_id):
    return ROOT / "extraits" / "corpus" / doc_id / "descriptions.json"


def lire_descriptions(doc_id):
    chemin = fichier_descriptions(doc_id)
    return json.loads(chemin.read_text(encoding="utf-8")) if chemin.exists() else {}


def enrichir_figure(fragment, descriptions):
    """Ajoute la description du VLM au texte indexé de la figure, si elle existe."""
    description = descriptions.get(Path(fragment.metadata["image"]).name)
    if not description:
        return fragment
    texte = fragment.texte.replace("Texte autour de la figure",
                                   f"Description (modèle vision) : {description}\nTexte autour de la figure", 1)
    return Fragment(texte, dict(fragment.metadata, description=description))


def decrire_figures():
    """Décrit toutes les figures avec qwen2.5vl et met les descriptions en cache.

    Étape séparée de l'indexation pour une raison matérielle : avec 4 Go de VRAM,
    Ollama ne peut pas garder à la fois le modèle vision et bge-m3 ; alterner les
    deux à chaque document rechargerait les modèles des centaines de fois.
    """
    from vlm import VLM, decrire_figure

    debut, total = time.perf_counter(), 0
    with httpx.Client(timeout=600, trust_env=False) as http:
        for chemin, meta in documents():
            descriptions = lire_descriptions(meta["doc_id"])
            figures = [f for f in extraire_document(chemin, meta) if f.metadata["type"] == "figure"]
            nouvelles = 0
            for f in figures:
                nom = Path(f.metadata["image"]).name
                if nom in descriptions:
                    continue
                contexte = f"{meta['fabricant']} {meta['modele']}, page {f.metadata['page']}".replace("_", " ")
                try:
                    descriptions[nom] = decrire_figure(http, (ROOT / f.metadata["image"]).read_bytes(), contexte)
                except httpx.HTTPError as exc:
                    log.warning("Figure %s non décrite : %s", nom, exc)
                    continue
                nouvelles += 1
                # Écriture après chaque figure : une interruption ne perd rien.
                fichier_descriptions(meta["doc_id"]).write_text(
                    json.dumps(descriptions, ensure_ascii=False, indent=1), encoding="utf-8")
            total += nouvelles
            print(f"{meta['doc_id']:50s} {len(figures):3d} figures, {nouvelles} nouvelles descriptions", flush=True)
    print(f"{total} figures décrites avec {VLM} en {time.perf_counter() - debut:.0f} s")


def vecteurs_reutilisables(fragment, ancien):
    """Les vecteurs d'un ancien point sont réutilisables si le texte encodé est identique."""
    if ancien is None or not ancien.vector or "dense" not in ancien.vector or "bm25" not in ancien.vector:
        return None
    if texte_a_encoder(Fragment(ancien.payload.get("texte", ""), ancien.payload)) != texte_a_encoder(fragment):
        return None
    return {"dense": ancien.vector["dense"], "bm25": ancien.vector["bm25"]}


def indexer(lot=16):
    os.environ.setdefault("MAINTIDOC_DEVICE", "cuda")  # CLIP sur GPU pendant l'indexation
    from clip_multilingue import vecteurs_images

    client = client_qdrant()
    anciens = creer_collection(client)
    bm25 = modele_bm25()
    compte, reutilises, debut = Counter(), 0, time.perf_counter()
    with httpx.Client(timeout=600, trust_env=False) as http:
        for chemin, meta in documents():
            t0 = time.perf_counter()
            descriptions = lire_descriptions(meta["doc_id"])
            fragments = [enrichir_figure(f, descriptions) if f.metadata["type"] == "figure" else f
                         for f in extraire_document(chemin, meta)]
            ids = [f.id for f in fragments]
            if not anciens and ids:
                existants = {str(p.id): p for p in client.retrieve(COLLECTION, ids, with_payload=True,
                                                                     with_vectors=True)}
            else:
                existants = anciens
            # Idempotence : on efface d'abord les points du document, puis on réinsère
            # avec des identifiants déterministes. Relancer ne crée jamais de doublon,
            # même si le découpage a changé entre deux versions du code.
            client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=meta["doc_id"]))])))
            for i in range(0, len(fragments), lot):
                paquet = fragments[i:i + lot]
                vecteurs = [vecteurs_reutilisables(f, existants.get(f.id)) for f in paquet]
                a_encoder = [j for j, v in enumerate(vecteurs) if v is None]
                if a_encoder:
                    textes = [texte_a_encoder(paquet[j]) for j in a_encoder]
                    denses = encoder_dense(http, textes)
                    creuxs = list(bm25.embed(textes))
                    for j, d, s in zip(a_encoder, denses, creuxs, strict=True):
                        vecteurs[j] = {"dense": d, "bm25": creux(s)}
                reutilises += len(paquet) - len(a_encoder)
                figures = [j for j, f in enumerate(paquet) if f.metadata["type"] == "figure"]
                if figures:
                    images = vecteurs_images([ROOT / paquet[j].metadata["image"] for j in figures])
                    for j, v in zip(figures, images, strict=True):
                        vecteurs[j]["clip"] = v
                client.upsert(COLLECTION, points=[
                    models.PointStruct(id=f.id, vector=v, payload=dict(f.metadata, texte=f.texte))
                    for f, v in zip(paquet, vecteurs, strict=True)])
            types = Counter(f.metadata["type"] for f in fragments)
            compte[meta["famille"]] += len(fragments)
            compte.update({f"{meta['famille']}/{t}": n for t, n in types.items()})
            print(f"{meta['fichier']:60s} {len(fragments):5d} fragments {dict(types)} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"Terminé en {time.perf_counter() - debut:.0f} s : {dict(compte)} ; "
          f"{reutilises} fragments ont réutilisé leurs vecteurs")
    print("Points dans la collection :", client.count(COLLECTION).count)


# --- Reranker : cross-encoder qui lit (question, passage) ensemble ---

def texte_reranker(payload):
    """Texte montré au reranker : même en-tête documentaire que pour l'encodage dense."""
    return texte_a_encoder(Fragment(payload["texte"], payload))[:2000]


def mode_reranker():
    """auto = reranker adapté s'il existe, sinon celui d'origine ; aucun = RRF seul."""
    mode = os.getenv("MAINTIDOC_RERANKER", "auto")
    if mode == "auto":
        return "adapte" if (RERANKER_ADAPTE / "config.json").exists() else "base"
    return mode


@lru_cache(maxsize=2)
def reranker(mode):
    from sentence_transformers import CrossEncoder

    chemin = str(RERANKER_ADAPTE) if mode == "adapte" else RERANKER_BASE
    # CPU par défaut : la carte de 4 Go est occupée par les modèles d'Ollama.
    return CrossEncoder(chemin, max_length=384, cache_folder=str(ROOT / ".modeles"),
                        device=os.getenv("MAINTIDOC_DEVICE", "cpu"))


def reordonner(question, points, mode):
    if mode == "aucun" or len(points) < 2:
        return list(points)
    scores = reranker(mode).predict([(question, texte_reranker(p.payload)) for p in points], batch_size=16)
    for p, s in zip(points, scores, strict=True):
        p.score = float(s)
    return sorted(points, key=lambda p: -p.score)


def filtre_figures(conditions):
    """Même filtre de droits, restreint aux figures (seules à avoir un vecteur clip)."""
    return models.Filter(must=[*conditions.must, models.FieldCondition(
        key="type", match=models.MatchValue(value="figure"))])


def prefetches(conditions, dense, sparse, clip_texte=None, clip_image=None, candidats=CANDIDATS):
    """Une pré-requête par signal ; Qdrant fusionne ensuite leurs classements en RRF.

    - dense et bm25 : tout le texte (paragraphes, tableaux, descriptions de figures) ;
    - clip_texte : la question encodée par CLIP multilingue, comparée aux images ;
    - clip_image : la photo du technicien, comparée aux images des manuels.
    Chaque pré-requête porte le filtre de droits : rien d'interdit n'entre dans la fusion.
    """
    liste = [models.Prefetch(query=dense, using="dense", limit=candidats, filter=conditions),
             models.Prefetch(query=sparse, using="bm25", limit=candidats, filter=conditions)]
    figures = filtre_figures(conditions)
    # Moins de candidats pour CLIP : une figure n'est qu'un indice, le texte reste la preuve.
    for vecteur in (clip_texte, clip_image):
        if vecteur is not None:
            liste.append(models.Prefetch(query=vecteur, using="clip", limit=candidats // 3, filter=figures))
    return liste


def rechercher(question, famille=None, role="technicien", k=6, candidats=CANDIDATS, image=None,
               reranker_mode=None, avec_clip=True, client=None, http=None):
    """Recherche hybride multimodale, fusion RRF côté Qdrant, puis reranker."""
    conditions = filtre(famille, role)  # levée d'erreur avant tout appel réseau si rôle invalide
    client = client or client_qdrant()
    fermer = http is None
    http = http or httpx.Client(timeout=120, trust_env=False)
    try:
        dense = encoder_dense(http, [question])[0]
    finally:
        if fermer:
            http.close()
    sparse = creux(next(iter(modele_bm25().query_embed([question]))))
    clip_texte = clip_image = None
    if avec_clip and "clip" in client.get_collection(COLLECTION).config.params.vectors:
        from clip_multilingue import vecteur_texte, vecteurs_images

        clip_texte = vecteur_texte(question)
        clip_image = vecteurs_images([image])[0] if image is not None else None
    resultat = client.query_points(
        COLLECTION,
        prefetch=prefetches(conditions, dense, sparse, clip_texte, clip_image, candidats),
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=conditions,  # redondant mais explicite : le filtre s'applique au résultat final
        limit=candidats, with_payload=True,
    )
    return reordonner(question, resultat.points, reranker_mode or mode_reranker())[:k]


def rechercher_figures(texte=None, image=None, famille=None, role="technicien", k=6, client=None):
    """Recherche de figures seule, par texte (CLIP multilingue) et/ou par photo, fusion RRF."""
    from clip_multilingue import vecteur_texte, vecteurs_images

    if texte is None and image is None:
        raise ValueError("Donnez un texte, une photo ou les deux")
    figures = filtre_figures(filtre(famille, role))
    client = client or client_qdrant()
    liste = []
    if texte:
        liste.append(models.Prefetch(query=vecteur_texte(texte), using="clip", limit=k * 3, filter=figures))
    if image is not None:
        liste.append(models.Prefetch(query=vecteurs_images([image])[0], using="clip", limit=k * 3, filter=figures))
    return client.query_points(COLLECTION, prefetch=liste, query=models.FusionQuery(fusion=models.Fusion.RRF),
                               query_filter=figures, limit=k, with_payload=True).points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--indexer", action="store_true", help="indexer tout le corpus (idempotent)")
    mode.add_argument("--decrire-figures", action="store_true", help="décrire les figures avec le VLM")
    mode.add_argument("--question")
    parser.add_argument("--photo", type=Path, help="photo de terrain à comparer aux figures")
    parser.add_argument("--reranker", choices=["auto", "aucun", "base", "adapte"], default=None)
    parser.add_argument("--famille", choices=FAMILLES)
    parser.add_argument("--role", default="technicien", choices=list(ROLES))
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # une ligne par requête HTTP noierait la progression
    if args.indexer:
        indexer()
        return
    if args.decrire_figures:
        decrire_figures()
        return
    image = args.photo.read_bytes() if args.photo else None
    mode = None if args.reranker in (None, "auto") else args.reranker
    for point in rechercher(args.question, args.famille, args.role, args.k, image=image, reranker_mode=mode):
        p = point.payload
        apercu = " ".join(p["texte"].split())[:160]
        print(f"{point.score:.3f}  {p['fichier']} p.{p['page']} [{p['type']}]  {apercu}")


if __name__ == "__main__":
    main()

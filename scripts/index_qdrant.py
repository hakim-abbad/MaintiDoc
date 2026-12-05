"""Index Qdrant du corpus et recherche hybride (dense bge-m3 + BM25, fusion RRF).

Pourquoi deux vecteurs par fragment ?
- le vecteur dense (bge-m3, 1 024 dimensions, multilingue) capture le SENS : une
  question en français retrouve un passage anglais qui dit la même chose ;
- le vecteur creux BM25 capture les MOTS EXACTS : références (« 3196 », « SS3 »),
  codes d'erreur, valeurs, que l'embedding dense a tendance à lisser.
Qdrant interroge les deux puis fusionne les classements par Reciprocal Rank Fusion
(score = somme de 1/(k + rang)) : pas besoin de calibrer des scores incomparables.

Utilisation (PowerShell, depuis la racine, Qdrant et Ollama démarrés) :
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --indexer
    .\\.venv\\Scripts\\python.exe scripts\\index_qdrant.py --question "Comment purger le réservoir ?" --famille compresseurs
"""
import argparse
import logging
import os
import time
from collections import Counter
from functools import lru_cache

import httpx
from qdrant_client import QdrantClient, models

from ingestion import ROOT, documents, extraire_document, texte_a_encoder

COLLECTION = "maintidoc"
QDRANT = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODELE_DENSE = "bge-m3"
DIMENSION = 1024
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


def creer_collection(client):
    if client.collection_exists(COLLECTION):
        return
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": models.VectorParams(size=DIMENSION, distance=models.Distance.COSINE)},
        # modifier=IDF : Qdrant calcule l'IDF sur toute la collection, ce qui complète
        # le TF produit par fastembed pour obtenir un vrai score BM25.
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    # Index de payload : sans eux, chaque filtre parcourrait tous les points.
    for champ in ("famille", "acces", "doc_id", "type", "langue"):
        client.create_payload_index(COLLECTION, champ, models.PayloadSchemaType.KEYWORD)


def indexer(lot=16):
    client = client_qdrant()
    creer_collection(client)
    bm25 = modele_bm25()
    compte, debut = Counter(), time.perf_counter()
    with httpx.Client(timeout=600, trust_env=False) as http:
        for chemin, meta in documents():
            t0 = time.perf_counter()
            fragments = extraire_document(chemin, meta)
            # Idempotence : on efface d'abord les points du document, puis on réinsère
            # avec des identifiants déterministes. Relancer ne crée jamais de doublon,
            # même si le découpage a changé entre deux versions du code.
            client.delete(COLLECTION, points_selector=models.FilterSelector(filter=models.Filter(
                must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=meta["doc_id"]))])))
            for i in range(0, len(fragments), lot):
                paquet = fragments[i:i + lot]
                textes = [texte_a_encoder(f) for f in paquet]
                denses = encoder_dense(http, textes)
                creuxs = list(bm25.embed(textes))
                client.upsert(COLLECTION, points=[
                    models.PointStruct(id=f.id, vector={"dense": d, "bm25": creux(s)},
                                       payload=dict(f.metadata, texte=f.texte))
                    for f, d, s in zip(paquet, denses, creuxs, strict=True)])
            types = Counter(f.metadata["type"] for f in fragments)
            compte[meta["famille"]] += len(fragments)
            compte.update({f"{meta['famille']}/{t}": n for t, n in types.items()})
            print(f"{meta['fichier']:60s} {len(fragments):5d} fragments {dict(types)} "
                  f"({time.perf_counter() - t0:.0f} s)", flush=True)
    print(f"Terminé en {time.perf_counter() - debut:.0f} s : {dict(compte)}")
    print("Points dans la collection :", client.count(COLLECTION).count)


def rechercher(question, famille=None, role="technicien", k=6, candidats=30, client=None, http=None):
    """Recherche hybride : deux pré-requêtes filtrées, fusion RRF côté Qdrant."""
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
    resultat = client.query_points(
        COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using="dense", limit=candidats, filter=conditions),
            models.Prefetch(query=sparse, using="bm25", limit=candidats, filter=conditions),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=conditions,  # redondant mais explicite : le filtre s'applique au résultat final
        limit=k, with_payload=True,
    )
    return resultat.points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--indexer", action="store_true", help="indexer tout le corpus (idempotent)")
    mode.add_argument("--question")
    parser.add_argument("--famille", choices=FAMILLES)
    parser.add_argument("--role", default="technicien", choices=list(ROLES))
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # une ligne par requête HTTP noierait la progression
    if args.indexer:
        indexer()
        return
    for point in rechercher(args.question, args.famille, args.role, args.k):
        p = point.payload
        apercu = " ".join(p["texte"].split())[:160]
        print(f"{point.score:.3f}  {p['fichier']} p.{p['page']} [{p['type']}]  {apercu}")


if __name__ == "__main__":
    main()

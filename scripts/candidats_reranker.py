"""Figer, pour chaque question, les 30 candidats de la recherche hybride (Colab, Qdrant + Ollama).

Pourquoi figer les candidats ?
Le reranker ne cherche pas : il réordonne les 30 passages que la recherche hybride
(bge-m3 + BM25, fusion RRF) lui donne. On enregistre donc ces 30 passages une fois pour toutes.
Ensuite, l'entraînement et l'évaluation du reranker n'ont plus besoin de Qdrant ni d'Ollama,
et toutes les variantes (modèle d'origine, adaptations) sont jugées sur exactement les mêmes
listes : c'est la condition d'une comparaison honnête.

Pour les questions d'entraînement, on ajoute des « cousins » : les passages les plus proches
de la question dans les AUTRES manuels du même fabricant (Grundfos NK contre Grundfos NKG,
Ingersoll Rand SS3 contre SS5...). Le rapport d'évaluation montre que le reranker confond
souvent ces manuels : ce sont les négatifs qui lui apprennent à lire le modèle exact.
Ils ne servent qu'à l'entraînement, jamais à la mesure.

Entrée : entrainement/{train,train_plus,val,test}.jsonl
Sortie : entrainement/candidats/<split>.jsonl (hors Git : environ 40 Mo de texte)

    python scripts/candidats_reranker.py
"""
import argparse
import json

import httpx
from qdrant_client import models

from index_qdrant import (COLLECTION, CANDIDATS, client_qdrant, creux, encoder_dense, filtre, modele_bm25,
                          prefetches, texte_reranker)
from ingestion import ROOT

SORTIE = ROOT / "entrainement"
DOSSIER = SORTIE / "candidats"
SPLITS = ("train", "train_plus", "val", "test")


def resume(point):
    p = point.payload
    return dict(id=str(point.id), doc_id=p["doc_id"], fabricant=p.get("fabricant", ""), page=p["page"],
                type=p["type"], texte=texte_reranker(p))


def chercher(client, dense, sparse, conditions, limite):
    """Même fusion RRF que index_qdrant.rechercher, sans CLIP ni reranker, avec un filtre au choix."""
    return client.query_points(COLLECTION, prefetch=prefetches(conditions, dense, sparse, candidats=limite),
                               query=models.FusionQuery(fusion=models.Fusion.RRF), query_filter=conditions,
                               limit=limite, with_payload=True).points


def filtre_cousins(fabricant, doc_id):
    """Autres manuels du même fabricant (droits du technicien, comme la recherche réelle)."""
    base = filtre(None, "technicien")
    return models.Filter(must=[*base.must, models.FieldCondition(key="fabricant", match=models.MatchValue(value=fabricant))],
                         must_not=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cousins", type=int, default=5, help="passages cousins par question d'entraînement")
    args = parser.parse_args()
    DOSSIER.mkdir(exist_ok=True)
    client = client_qdrant()
    # Fabricant de chaque document, lu dans l'index (le jeu de questions ne le stocke pas).
    fabricants, decalage = {}, None
    while True:
        points, decalage = client.scroll(COLLECTION, limit=1024, offset=decalage, with_payload=["doc_id", "fabricant"])
        for p in points:
            fabricants.setdefault(p.payload["doc_id"], p.payload.get("fabricant", ""))
        if decalage is None:
            break
    conditions = filtre(None, "technicien")
    bm25 = modele_bm25()
    with httpx.Client(timeout=600, trust_env=False) as http:
        for split in SPLITS:
            source = SORTIE / f"{split}.jsonl"
            if not source.exists():
                continue
            lignes = [json.loads(l) for l in source.read_text(encoding="utf-8").splitlines() if l.strip()]
            dans_top, sortie = 0, []
            for i, l in enumerate(lignes, 1):
                dense = encoder_dense(http, [l["question"]])[0]
                sparse = creux(next(iter(bm25.query_embed([l["question"]]))))
                candidats = [resume(p) for p in chercher(client, dense, sparse, conditions, CANDIDATS)]
                item = dict(question=l["question"], positif_id=l["positif_id"], positif=l["positif"],
                            doc_id=l["doc_id"], famille=l["famille"], page=l["page"],
                            fabricant=fabricants.get(l["doc_id"], ""), candidats=candidats)
                dans_top += any(c["id"] == l["positif_id"] for c in candidats)
                if split.startswith("train") and args.cousins and item["fabricant"]:
                    item["cousins"] = [resume(p) for p in chercher(
                        client, dense, sparse, filtre_cousins(item["fabricant"], l["doc_id"]), args.cousins)]
                sortie.append(item)
                if i % 100 == 0:
                    print(f"{split} : {i}/{len(lignes)}", flush=True)
            with (DOSSIER / f"{split}.jsonl").open("w", encoding="utf-8") as f:
                for item in sortie:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            print(f"{split:10s}: {len(sortie)} questions, passage pertinent dans les {CANDIDATS} candidats "
                  f"pour {dans_top / max(1, len(sortie)):.1%} d'entre elles (Recall@{CANDIDATS})")


if __name__ == "__main__":
    main()

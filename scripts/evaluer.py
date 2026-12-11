"""Comparer les rerankers sur le jeu de test : nDCG@5, MRR@10, Recall@30.

Variantes, toutes sur les mêmes 30 candidats de la recherche hybride (bge-m3 + BM25, RRF) :
- sans reranker : l'ordre de la fusion RRF ;
- reranker d'origine : cross-encoder multilingue tel que publié ;
- reranker adapté : le même après fine-tuning sur le corpus (documents différents du test).
Chaque question a un seul passage pertinent : celui qui a servi à la générer.

Sorties : resultats/evaluation_<split>.csv et .md, et un essai MLflow par variante.

    .\\.venv\\Scripts\\python.exe scripts\\evaluer.py
"""
import argparse
import csv
import json
import math

import httpx

from index_qdrant import RERANKER_ADAPTE, ROOT, rechercher, reordonner

SORTIE = ROOT / "entrainement"
RESULTATS = ROOT / "resultats"
MLRUNS = ROOT / "mlruns"
# MLflow 3 abandonne le stockage en fichiers : base SQLite locale (un seul fichier),
# les artefacts restent dans mlruns/.
MLFLOW_URI = f"sqlite:///{(MLRUNS / 'mlflow.db').as_posix()}"


def rang(identifiants, cible):
    return identifiants.index(cible) + 1 if cible in identifiants else None


def ndcg_at(r, k=5):
    # Un seul document pertinent : l'IDCG vaut 1 et nDCG = 1 / log2(rang + 1).
    return 1 / math.log2(r + 1) if r is not None and r <= k else 0.0


def mrr_at(r, k=10):
    return 1 / r if r is not None and r <= k else 0.0


def recall_at(r, k=30):
    return 1.0 if r is not None and r <= k else 0.0


def resumer(rangs):
    n = len(rangs) or 1
    return {"nDCG@5": sum(map(ndcg_at, rangs)) / n, "MRR@10": sum(map(mrr_at, rangs)) / n,
            "Recall@30": sum(map(recall_at, rangs)) / n, "questions": len(rangs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()
    lignes = [json.loads(l) for l in (SORTIE / f"{args.split}.jsonl").read_text(encoding="utf-8").splitlines()]
    variantes = ["sans reranker (RRF)", "reranker d'origine"]
    if (RERANKER_ADAPTE / "config.json").exists():
        variantes.append("reranker adapté")
    rangs = {v: [] for v in variantes}
    with httpx.Client(timeout=600, trust_env=False) as http:
        for i, l in enumerate(lignes, 1):
            candidats = rechercher(l["question"], k=30, reranker_mode="aucun", avec_clip=False, http=http)
            ids = lambda points: [str(p.id) for p in points]  # noqa: E731
            rangs["sans reranker (RRF)"].append(rang(ids(candidats), l["positif_id"]))
            rangs["reranker d'origine"].append(rang(ids(reordonner(l["question"], list(candidats), "base")),
                                                    l["positif_id"]))
            if "reranker adapté" in rangs:
                rangs["reranker adapté"].append(rang(ids(reordonner(l["question"], list(candidats), "adapte")),
                                                     l["positif_id"]))
            if i % 25 == 0:
                print(f"{i}/{len(lignes)} questions évaluées", flush=True)

    resultats = {v: resumer(r) for v, r in rangs.items()}
    RESULTATS.mkdir(exist_ok=True)
    with (RESULTATS / f"evaluation_{args.split}.csv").open("w", newline="", encoding="utf-8") as f:
        ecrivain = csv.writer(f)
        ecrivain.writerow(["variante", "nDCG@5", "MRR@10", "Recall@30", "questions"])
        for v, m in resultats.items():
            ecrivain.writerow([v, f"{m['nDCG@5']:.4f}", f"{m['MRR@10']:.4f}", f"{m['Recall@30']:.4f}", m["questions"]])
    tableau = ["| Variante | nDCG@5 | MRR@10 | Recall@30 |", "|---|---|---|---|"]
    tableau += [f"| {v} | {m['nDCG@5']:.3f} | {m['MRR@10']:.3f} | {m['Recall@30']:.3f} |" for v, m in resultats.items()]
    docs = sorted({l["doc_id"] for l in lignes})
    texte = ("\n".join(tableau) + f"\n\n{len(lignes)} questions ({args.split}), {len(docs)} documents jamais vus "
             f"à l'entraînement : {', '.join(docs)}.\n")
    (RESULTATS / f"evaluation_{args.split}.md").write_text(texte, encoding="utf-8")
    print(texte)

    import mlflow

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("maintidoc-reranker")
    for v, m in resultats.items():
        with mlflow.start_run(run_name=f"evaluation {args.split} : {v}"):
            mlflow.log_params(dict(variante=v, split=args.split))
            mlflow.log_metrics({k.replace("@", "_at_"): val for k, val in m.items()})


if __name__ == "__main__":
    main()

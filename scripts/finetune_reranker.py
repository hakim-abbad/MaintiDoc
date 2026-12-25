"""Adapter le reranker multilingue au corpus MaintiDoc (GPU, fp16) et suivre l'essai dans MLflow.

Pourquoi adapter le reranker et pas le modèle vision ou le LLM ?
Le reranker est petit (mMiniLM, 118 M de paramètres) : il s'entraîne en quelques minutes
sur une carte de 4 Go, et son effet se mesure directement (nDCG@5, MRR@10). Les modèles
de 3 à 7 milliards de paramètres restent inchangés.

Entrée : entrainement/train.jsonl et val.jsonl (dataset_reranker.py).
Sortie : .modeles/reranker-maintidoc, utilisé automatiquement par index_qdrant.rechercher.
Suivi : mlruns/ (voir les essais avec : .\\.venv\\Scripts\\mlflow.exe ui --backend-store-uri sqlite:///mlruns/mlflow.db)

    .\\.venv\\Scripts\\python.exe scripts\\finetune_reranker.py
"""
import argparse
import hashlib
import json
import os
import time

import httpx

from index_qdrant import OLLAMA, RERANKER_ADAPTE, RERANKER_BASE, ROOT

SORTIE = ROOT / "entrainement"
MLRUNS = ROOT / "mlruns"
# MLflow 3 abandonne le stockage en fichiers : base SQLite locale (un seul fichier),
# les artefacts restent dans mlruns/.
MLFLOW_URI = f"sqlite:///{(MLRUNS / 'mlflow.db').as_posix()}"


def lire(nom):
    return [json.loads(l) for l in (SORTIE / f"{nom}.jsonl").read_text(encoding="utf-8").splitlines()]


def paires(lignes):
    """Un exemple positif (label 1) et un exemple par négatif (label 0) pour chaque question."""
    questions, passages, labels = [], [], []
    for l in lignes:
        for texte, label in [(l["positif"], 1.0)] + [(n, 0.0) for n in l["negatifs"]]:
            questions.append(l["question"])
            passages.append(texte)
            labels.append(label)
    return dict(question=questions, passage=passages, label=labels)


def liberer_gpu():
    """Demande à Ollama de décharger ses modèles : la carte de 4 Go ne suffit pas aux deux."""
    try:
        modeles = httpx.get(f"{OLLAMA}/api/ps", timeout=5, trust_env=False).json().get("models", [])
        for m in modeles:
            httpx.post(f"{OLLAMA}/api/generate", json=dict(model=m["name"], keep_alive=0),
                       timeout=30, trust_env=False)
    except httpx.HTTPError:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)  # passages tronqués : entraînement 2 fois plus court
    args = parser.parse_args()

    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI
    os.environ["MLFLOW_EXPERIMENT_NAME"] = "maintidoc-reranker"
    import mlflow
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import (CrossEncoder, CrossEncoderTrainer,
                                                     CrossEncoderTrainingArguments)
    from sentence_transformers.cross_encoder.evaluation import CrossEncoderRerankingEvaluator
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    liberer_gpu()
    train, val = lire("train"), lire("val")
    negatifs = max(1, round(sum(len(l["negatifs"]) for l in train) / len(train)))
    gpu = torch.cuda.is_available()
    print(f"train : {len(train)} questions, val : {len(val)} questions, GPU : {gpu}")

    modele = CrossEncoder(RERANKER_BASE, num_labels=1, max_length=args.max_length,
                          cache_folder=str(ROOT / ".modeles"), device="cuda" if gpu else "cpu")
    # Évaluateur : pour chaque question de validation, classe le positif parmi ses négatifs.
    evaluateur = CrossEncoderRerankingEvaluator(
        samples=[dict(query=l["question"], positive=[l["positif"]], negative=l["negatifs"]) for l in val],
        at_k=10, name="val", batch_size=32, always_rerank_positives=True)

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("maintidoc-reranker")
    with mlflow.start_run(run_name="finetune-mMiniLM"):
        mlflow.log_params(dict(modele_base=RERANKER_BASE, epochs=args.epochs, lr=args.lr, batch=args.batch,
                               max_length=args.max_length, questions_train=len(train), questions_val=len(val),
                               triplets_train=sum(len(l["negatifs"]) for l in train), fp16=gpu))
        avant = evaluateur(modele)
        mlflow.log_metrics({f"avant_{k.replace('@', '_at_')}": v for k, v in avant.items()})
        print("Avant adaptation :", {k: round(v, 4) for k, v in avant.items()})

        # pos_weight compense le déséquilibre : il y a plusieurs négatifs pour un positif.
        perte = BinaryCrossEntropyLoss(modele, pos_weight=torch.tensor(float(negatifs)))
        arguments = CrossEncoderTrainingArguments(
            output_dir=str(ROOT / ".modeles" / "reranker-entrainement"), num_train_epochs=args.epochs,
            learning_rate=args.lr, per_device_train_batch_size=args.batch, per_device_eval_batch_size=32,
            warmup_ratio=0.1, fp16=gpu, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
            load_best_model_at_end=True, metric_for_best_model="eval_val_ndcg@10", logging_steps=10,
            seed=0, report_to=["mlflow"], dataloader_num_workers=0)
        trainer = CrossEncoderTrainer(model=modele, args=arguments, train_dataset=Dataset.from_dict(paires(train)),
                                      eval_dataset=Dataset.from_dict(paires(val)), loss=perte, evaluator=evaluateur)
        trainer.train()
        apres = evaluateur(modele)
        mlflow.log_metrics({f"apres_{k.replace('@', '_at_')}": v for k, v in apres.items()})
        print("Après adaptation :", {k: round(v, 4) for k, v in apres.items()})
        modele.save_pretrained(str(RERANKER_ADAPTE))
        mlflow.log_param("sortie", str(RERANKER_ADAPTE))
        fiche = versionner(args, avant, apres, mlflow.active_run().info.run_id)
        mlflow.log_dict(fiche, "reranker_version.json")
        mlflow.log_artifacts(str(RERANKER_ADAPTE), artifact_path="reranker-maintidoc")
    print(f"Reranker adapté enregistré dans {RERANKER_ADAPTE}, version {fiche['version']}")


def empreinte_fichier(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def versionner(args, avant, apres, run_id):
    """Fiche de version du reranker adapté (livrable L2.4 « reranker adapté et versionné »).

    Les poids (environ 470 Mo) restent hors Git ; la fiche, elle, est versionnée dans
    modeles/reranker-maintidoc.json : elle identifie les poids par leur empreinte SHA-256,
    les données d'entraînement par la leur, et renvoie à l'essai MLflow qui les a produits.
    L'API l'affiche sur /version.
    """
    poids = next(RERANKER_ADAPTE.glob("*.safetensors"))
    fiche = dict(
        version=empreinte_fichier(poids)[:12], modele_base=RERANKER_BASE, poids=poids.name,
        sha256_poids=empreinte_fichier(poids), cree_le=time.strftime("%Y-%m-%dT%H:%M:%S%z"), run_mlflow=run_id,
        donnees={n: empreinte_fichier(ROOT / "entrainement" / f"{n}.jsonl")[:12] for n in ("train", "val", "test")},
        hyperparametres=dict(epochs=args.epochs, lr=args.lr, batch=args.batch, max_length=args.max_length),
        validation_avant={k: round(v, 4) for k, v in avant.items()},
        validation_apres={k: round(v, 4) for k, v in apres.items()})
    texte = json.dumps(fiche, ensure_ascii=False, indent=2) + "\n"
    (RERANKER_ADAPTE / "maintidoc_version.json").write_text(texte, encoding="utf-8")
    (ROOT / "modeles").mkdir(exist_ok=True)
    (ROOT / "modeles" / "reranker-maintidoc.json").write_text(texte, encoding="utf-8")
    return fiche


if __name__ == "__main__":
    main()

"""Adapter le reranker multilingue au corpus MaintiDoc, version 2 (GPU Colab, suivi MLflow).

Pourquoi adapter le reranker et pas le modèle vision ou le LLM ?
Le reranker est petit (mMiniLM, 118 M de paramètres) : il s'entraîne en quelques minutes,
et son effet se mesure directement (nDCG@5, MRR@10). Les modèles de 3 à 7 milliards de
paramètres restent inchangés. Le cours « Fine Tuning des LLMs » le dit aussi : le RAG apporte
les connaissances, le fine-tuning apprend un comportement. Ici, le comportement appris est
« classer le bon passage de manuel en tête ».

Ce que la version 1 faisait mal, et ce que le cours conseille à la place :

1. Ligne de base d'abord (cours, feuille de route, étape 2). Le modèle d'origine est mesuré
   sur les mêmes listes que les modèles adaptés. S'il n'est pas battu nettement, on le garde.
2. Une validation qui ressemble au test. La v1 jugeait chaque époque en classant le bon passage
   parmi 2 négatifs seulement, alors que le test classe parmi 30 candidats : le « meilleur »
   modèle n'était pas celui qui réussit le vrai exercice. Ici, la validation (5 manuels jamais vus
   à l'entraînement, ni au test) reclasse les 30 candidats figés par candidats_reranker.py et
   calcule le même nDCG@5 que le test.
3. Surveiller la validation, arrêt précoce (cours, pièges : surapprentissage). On mesure après
   chaque époque et on garde la meilleure, pas la dernière.
4. LoRA contre oubli catastrophique (cours, pièges). Avec 400 questions, tout réentraîner
   (118 M de poids, lr 2e-5) peut effacer ce que le modèle savait de mMARCO. LoRA gèle la base
   et n'entraîne que de petites matrices A et B (rang r=16, alpha=32, dropout 0,05, lr 1e-4 à
   2e-4, comme dans le cours), plus la tête de classement. On fusionne ensuite l'adaptateur dans
   la base (merge_and_unload) : l'application charge un modèle ordinaire.
5. Le bon signal d'apprentissage (cours, méthodes). La v1 apprenait « pertinent / pas pertinent »
   passage par passage (perte binaire). Le reranker sert à CLASSER : on essaie aussi une perte
   par liste (LambdaLoss, qui optimise directement le nDCG). C'est l'idée des préférences du
   cours (DPO : une réponse préférée à une autre), appliquée à des passages.
6. De meilleures données (cours, données). 7 négatifs par question au lieu de 2, tirés des
   30 candidats réels, dont des « cousins » (autres manuels du même fabricant), plus les
   questions de train_plus.jsonl si elles existent.
7. Même longueur à l'entraînement et en service : 384 jetons, comme index_qdrant.reranker (la v1
   s'entraînait sur 512 et servait sur 384).

Choix du modèle : sur la validation uniquement. Le test n'est lu qu'une fois à la fin, pour
comparer le modèle d'origine et le modèle retenu, avec un intervalle de confiance (bootstrap
apparié) : 160 questions, c'est peu, un écart de 1 point peut être du hasard.
Le modèle adapté n'est installé dans .modeles/reranker-maintidoc que s'il bat le modèle
d'origine sur la validation ET sur le test. Sinon, l'ancien adapté est retiré et l'application
revient au modèle d'origine.

Entrée : entrainement/candidats/{train,train_plus,val,test}.jsonl (candidats_reranker.py)
Sorties : .modeles/reranker-maintidoc (si retenu), resultats/reranker_v2.md et .json,
resultats/reranker_v2_courbes.png, modeles/reranker-maintidoc.json, essais MLflow.

    python scripts/finetune_reranker.py                 # grille complète (Colab T4, ~30 min)
    python scripts/finetune_reranker.py --grille rapide # essai de plomberie, quelques secondes
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import time
from pathlib import Path

from index_qdrant import RERANKER_ADAPTE, RERANKER_BASE, ROOT

SORTIE = ROOT / "entrainement"
RESULTATS = ROOT / "resultats"
MLRUNS = ROOT / "mlruns"
MLFLOW_URI = os.getenv("MAINTIDOC_MLFLOW", f"sqlite:///{(MLRUNS / 'mlflow.db').as_posix()}")
LONGUEUR = 384  # identique à index_qdrant.reranker

# Chaque configuration est entraînée avec 2 graines, au plus 3 époques (cours : 1 à 3).
# lr : 1e-5 à 2e-5 en complet, 1e-4 à 2e-4 en LoRA (tableau « points de départ » du cours).
GRILLES = {
    "complete": [
        dict(nom="complet-binaire-2e-5", adaptateur="complet", perte="binaire", lr=2e-5),
        dict(nom="complet-liste-1e-5", adaptateur="complet", perte="liste", lr=1e-5),
        dict(nom="complet-liste-2e-5", adaptateur="complet", perte="liste", lr=2e-5),
        dict(nom="lora-binaire-2e-4", adaptateur="lora", perte="binaire", lr=2e-4),
        dict(nom="lora-liste-1e-4", adaptateur="lora", perte="liste", lr=1e-4),
        dict(nom="lora-liste-2e-4", adaptateur="lora", perte="liste", lr=2e-4),
    ],
    "rapide": [
        dict(nom="lora-liste-2e-4", adaptateur="lora", perte="liste", lr=2e-4),
        dict(nom="complet-binaire-2e-5", adaptateur="complet", perte="binaire", lr=2e-5),
    ],
}


# --- Données ----------------------------------------------------------------

def lire(split, dossier):
    chemin = dossier / f"{split}.jsonl"
    if not chemin.exists():
        return []
    return [json.loads(l) for l in chemin.read_text(encoding="utf-8").splitlines() if l.strip()]


def faux_negatif(c, item):
    """Même règle que dataset_reranker.negatifs_difficiles : le passage lui-même, une page voisine
    du même manuel (souvent la même information) ou un texte identique ne sont pas des négatifs."""
    return (c["id"] == item["positif_id"] or c["texte"] == item["positif"]
            or (c["doc_id"] == item["doc_id"] and abs(c["page"] - item["page"]) <= 1))


def exemples(items, n_negatifs, n_cousins, rng):
    """Une liste par question : le passage pertinent puis n négatifs (cousins d'abord).

    Les négatifs viennent des 30 candidats que la recherche hybride propose vraiment : ce sont
    exactement les passages que le reranker devra écarter en service.
    """
    requetes, documents, etiquettes = [], [], []
    for item in items:
        vus, negatifs = {item["positif_id"]}, []
        cousins = [c for c in item.get("cousins", []) if not faux_negatif(c, item)][:n_cousins]
        durs = [c for c in item["candidats"] if not faux_negatif(c, item)]
        # Les mieux classés par la fusion sont les plus trompeurs ; on en garde la moitié en tête,
        # le reste est tiré au hasard dans les 30 pour varier.
        tete, reste = durs[:n_negatifs // 2], durs[n_negatifs // 2:]
        for c in cousins + tete + rng.sample(reste, len(reste)):
            if c["id"] not in vus and len(negatifs) < n_negatifs:
                vus.add(c["id"])
                negatifs.append(c["texte"])
        if not negatifs:
            continue
        requetes.append(item["question"])
        documents.append([item["positif"]] + negatifs)
        etiquettes.append([1.0] + [0.0] * len(negatifs))
    return requetes, documents, etiquettes


# --- Mesure (mêmes formules que evaluer.py) ---------------------------------

def ndcg_at(r, k=5):
    return 1 / math.log2(r + 1) if r is not None and r <= k else 0.0


def mrr_at(r, k=10):
    return 1 / r if r is not None and r <= k else 0.0


def rangs(modele, items, taille_lot=64):
    """Rang du passage pertinent après reclassement des 30 candidats (None s'il n'y est pas)."""
    paires, bornes = [], []
    for item in items:
        debut = len(paires)
        paires += [(item["question"], c["texte"]) for c in item["candidats"]]
        bornes.append((debut, len(paires)))
    scores = modele.predict(paires, batch_size=taille_lot, show_progress_bar=False) if paires else []
    resultat, premiers = [], []
    for item, (a, b) in zip(items, bornes, strict=True):
        ordre = sorted(range(b - a), key=lambda i: -float(scores[a + i]))
        ids = [item["candidats"][i]["id"] for i in ordre]
        resultat.append(ids.index(item["positif_id"]) + 1 if item["positif_id"] in ids else None)
        premiers.append(item["candidats"][ordre[0]] if ordre else None)
    return resultat, premiers


def rangs_rrf(items):
    """Sans reranker : l'ordre de la fusion RRF, tel qu'enregistré."""
    return [next((i for i, c in enumerate(item["candidats"], 1) if c["id"] == item["positif_id"]), None)
            for item in items]


def metriques(r):
    n = len(r) or 1
    return {"nDCG@5": sum(map(ndcg_at, r)) / n, "MRR@10": sum(map(mrr_at, r)) / n,
            "Recall@30": sum(x is not None for x in r) / n}


def bootstrap_apparie(a, b, tirages=10000, graine=0):
    """Intervalle à 95 % de la différence moyenne b - a, en rééchantillonnant les QUESTIONS.

    Apparié : chaque tirage prend les mêmes questions pour les deux modèles ; on mesure donc
    l'écart entre modèles, pas la difficulté variable des questions.
    """
    rng = random.Random(graine)
    d = [y - x for x, y in zip(a, b, strict=True)]
    n = len(d)
    moyennes = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(tirages))
    pire = sum(m <= 0 for m in moyennes) / tirages  # part des tirages où l'adapté ne fait pas mieux
    return sum(d) / n, moyennes[int(0.025 * tirages)], moyennes[int(0.975 * tirages) - 1], pire


# --- Entraînement -----------------------------------------------------------

def creer_modele(config, gpu):
    from sentence_transformers.cross_encoder import CrossEncoder

    modele = CrossEncoder(RERANKER_BASE, num_labels=1, max_length=LONGUEUR,
                          cache_folder=str(ROOT / ".modeles"), device="cuda" if gpu else "cpu")
    if config["adaptateur"] == "lora":
        from peft import LoraConfig, get_peft_model

        # Réglages du cours. Cibles : les projections de l'attention (query, key, value) et les
        # couches denses des 12 blocs ; la tête de classement (classifier) est entraînée en entier,
        # car elle est propre à la tâche (modules_to_save).
        lora = LoraConfig(task_type="SEQ_CLS", r=16, lora_alpha=32, lora_dropout=0.05,
                          target_modules=r".*encoder\.layer\.\d+\..*(query|key|value|dense)$",
                          modules_to_save=["classifier"])
        modele[0].model = get_peft_model(modele[0].model, lora)
    return modele


def parametres_entraines(modele):
    total = sum(p.numel() for p in modele.parameters())
    entraines = sum(p.numel() for p in modele.parameters() if p.requires_grad)
    return entraines, total


def fusionner(modele):
    """Cours, « fusionner pour déployer » : W' = W + (alpha/r)·B·A, puis on retire PEFT."""
    if hasattr(modele[0].model, "merge_and_unload"):
        modele[0].model = modele[0].model.merge_and_unload()
    return modele


def entrainer(config, graine, train, val, args, gpu, mlflow):
    import torch
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss, LambdaLoss
    from transformers import TrainerCallback, set_seed

    set_seed(graine)
    modele = creer_modele(config, gpu)
    entraines, total = parametres_entraines(modele)
    requetes, documents, etiquettes = exemples(train, args.negatifs, args.cousins, random.Random(graine))
    if config["perte"] == "liste":
        donnees = Dataset.from_dict(dict(query=requetes, docs=documents, labels=etiquettes))
        perte = LambdaLoss(modele, mini_batch_size=args.lot)
        lot = max(1, args.lot // (args.negatifs + 1))  # lot en QUESTIONS : chacune porte 1 + n passages
    else:
        paires = [(q, d, e) for q, ds, es in zip(requetes, documents, etiquettes) for d, e in zip(ds, es)]
        donnees = Dataset.from_dict(dict(query=[p[0] for p in paires], passage=[p[1] for p in paires],
                                         label=[p[2] for p in paires]))
        # pos_weight compense le déséquilibre : n négatifs pour un positif.
        perte = BinaryCrossEntropyLoss(modele, pos_weight=torch.tensor(float(args.negatifs)))
        lot = args.lot

    historique, meilleur = [], {"nDCG@5": -1.0}

    class Validation(TrainerCallback):
        """Cours : « surveillez toujours la validation ». Mesure à chaque fin d'époque,
        on garde une copie des poids de la meilleure (arrêt précoce)."""

        def on_epoch_end(self, _args, state, control, **kwargs):
            modele.eval()
            with torch.no_grad():
                m = metriques(rangs(modele, val)[0])
            modele.train()
            perte_train = next((h["loss"] for h in reversed(state.log_history) if "loss" in h), None)
            historique.append(dict(epoque=max(1, math.ceil(state.epoch - 1e-9)), perte_train=perte_train, **m))
            mlflow.log_metrics({"val_ndcg_at_5": m["nDCG@5"], "val_mrr_at_10": m["MRR@10"],
                                **({"perte_train": perte_train} if perte_train is not None else {})},
                               step=max(1, math.ceil(state.epoch - 1e-9)))
            print(f"    époque {max(1, math.ceil(state.epoch - 1e-9))} : perte {perte_train}, val nDCG@5 {m['nDCG@5']:.4f}, "
                  f"MRR@10 {m['MRR@10']:.4f}", flush=True)
            if m["nDCG@5"] > meilleur["nDCG@5"]:
                meilleur.update(m, epoque=max(1, math.ceil(state.epoch - 1e-9)),
                                poids={k: v.detach().cpu().clone() for k, v in modele.state_dict().items()})

    etapes = math.ceil(len(donnees) / lot) * args.epochs
    arguments = CrossEncoderTrainingArguments(
        output_dir=str(ROOT / ".modeles" / "reranker-entrainement"), num_train_epochs=args.epochs,
        learning_rate=config["lr"], per_device_train_batch_size=lot,
        lr_scheduler_type="cosine", warmup_steps=max(1, round(0.03 * etapes)),  # cours : cosinus, ~3 %
        fp16=gpu, eval_strategy="no", save_strategy="no", logging_steps=10, seed=graine,
        report_to=[], dataloader_num_workers=0, max_steps=args.max_etapes or -1)
    trainer = CrossEncoderTrainer(model=modele, args=arguments, train_dataset=donnees, loss=perte,
                                  callbacks=[Validation()])
    debut = time.perf_counter()
    trainer.train()
    if not historique:  # max_etapes < une époque (essai de plomberie) : mesure finale quand même
        Validation().on_epoch_end(None, trainer.state, None)
    modele.load_state_dict(meilleur.pop("poids"))
    return modele, dict(meilleur, historique=historique, parametres_entraines=entraines,
                        parametres_total=total, exemples=len(requetes), duree_s=round(time.perf_counter() - debut))


# --- Programme principal ----------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--grille", choices=list(GRILLES), default="complete")
    parser.add_argument("--graines", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--negatifs", type=int, default=7, help="négatifs par question")
    parser.add_argument("--cousins", type=int, default=3, help="dont, au plus, négatifs cousins")
    parser.add_argument("--lot", type=int, default=64, help="paires (question, passage) par pas")
    parser.add_argument("--candidats", type=Path, default=SORTIE / "candidats")
    parser.add_argument("--limite", type=int, default=0, help="questions par jeu (essai de plomberie)")
    parser.add_argument("--max-etapes", type=int, default=0, help="arrêter après N pas (essai de plomberie)")
    parser.add_argument("--sans-installer", action="store_true", help="ne pas toucher .modeles/reranker-maintidoc")
    args = parser.parse_args()

    os.environ["MLFLOW_TRACKING_URI"] = MLFLOW_URI
    import mlflow
    import torch
    from sentence_transformers.cross_encoder import CrossEncoder

    gpu = torch.cuda.is_available()
    train = lire("train", args.candidats) + lire("train_plus", args.candidats)
    val, test = lire("val", args.candidats), lire("test", args.candidats)
    if args.limite:
        train, val, test = train[:args.limite], val[:args.limite], test[:args.limite]
    if not (train and val and test):
        raise SystemExit(f"Candidats manquants dans {args.candidats} : lancer d'abord candidats_reranker.py")
    fuite = {i["doc_id"] for i in train} & ({i["doc_id"] for i in val} | {i["doc_id"] for i in test})
    if fuite:  # cours, pièges : fuite de données entre entraînement et test
        raise SystemExit(f"Manuels présents à la fois en entraînement et en mesure : {sorted(fuite)}")
    print(f"train : {len(train)} questions ({len({i['doc_id'] for i in train})} manuels), "
          f"val : {len(val)} ({len({i['doc_id'] for i in val})}), test : {len(test)} "
          f"({len({i['doc_id'] for i in test})}), GPU : {gpu}")

    MLRUNS.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    mlflow.set_experiment("maintidoc-reranker")

    # 1. Ligne de base : le modèle d'origine, sur la validation.
    base = CrossEncoder(RERANKER_BASE, num_labels=1, max_length=LONGUEUR, cache_folder=str(ROOT / ".modeles"),
                        device="cuda" if gpu else "cpu")
    val_base = metriques(rangs(base, val)[0])
    print(f"Modèle d'origine, validation : nDCG@5 {val_base['nDCG@5']:.4f}, MRR@10 {val_base['MRR@10']:.4f}")

    # 2. Grille : chaque configuration, chaque graine, meilleure époque sur la validation.
    essais, meilleurs = [], {}
    for config in GRILLES[args.grille]:
        for graine in args.graines:
            print(f"== {config['nom']}, graine {graine}", flush=True)
            with mlflow.start_run(run_name=f"v2 {config['nom']} graine {graine}"):
                mlflow.log_params(dict(config, graine=graine, epochs_max=args.epochs, negatifs=args.negatifs,
                                       cousins=args.cousins, lot=args.lot, longueur=LONGUEUR,
                                       questions_train=len(train), modele_base=RERANKER_BASE))
                modele, resultat = entrainer(config, graine, train, val, args, gpu, mlflow)
                mlflow.log_metrics({"meilleur_val_ndcg_at_5": resultat["nDCG@5"], "meilleure_epoque": resultat["epoque"],
                                    "parametres_entraines": resultat["parametres_entraines"]})
            precedents = [e["nDCG@5"] for e in essais if e["config"]["nom"] == config["nom"]]
            essais.append(dict(config=config, graine=graine, **resultat))
            if not precedents or resultat["nDCG@5"] > max(precedents):
                # Meilleure graine de cette configuration : gardée en mémoire vive (pas sur le GPU).
                meilleurs[config["nom"]] = fusionner(modele).to("cpu")
            del modele
            if gpu:
                torch.cuda.empty_cache()

    # 3. Choix sur la validation seule : meilleure moyenne entre graines (plus stable qu'un seul tirage).
    par_config = {}
    for e in essais:
        par_config.setdefault(e["config"]["nom"], []).append(e["nDCG@5"])
    choix = max(GRILLES[args.grille], key=lambda c: statistics.mean(par_config[c["nom"]]))
    retenu = max((e for e in essais if e["config"]["nom"] == choix["nom"]), key=lambda e: e["nDCG@5"])
    modele = meilleurs[choix["nom"]].to("cuda" if gpu else "cpu")
    print(f"Choisi sur la validation : {choix['nom']} (graine {retenu['graine']}, époque {retenu['epoque']}), "
          f"val nDCG@5 {retenu['nDCG@5']:.4f} contre {val_base['nDCG@5']:.4f} pour le modèle d'origine")

    # 4. Test, lu une seule fois : origine contre retenu, mêmes 30 candidats par question.
    r_rrf = rangs_rrf(test)
    r_base, premiers_base = rangs(base, test)
    r_adapte, premiers_adapte = rangs(modele, test)
    test_m = {"sans reranker (RRF)": metriques(r_rrf), "reranker d'origine": metriques(r_base),
              "reranker adapté v2": metriques(r_adapte)}
    ecarts = {nom: bootstrap_apparie([f(x) for x in r_base], [f(x) for x in r_adapte])
              for nom, f in (("nDCG@5", ndcg_at), ("MRR@10", mrr_at))}

    def cousins(premiers):  # erreur « manuel cousin » : 1er résultat pris dans un autre manuel du même fabricant
        return sum(1 for item, p in zip(test, premiers, strict=True)
                   if p and p["doc_id"] != item["doc_id"] and item["fabricant"] and p["fabricant"] == item["fabricant"])

    gain_val = retenu["nDCG@5"] > val_base["nDCG@5"]
    gain_test = test_m["reranker adapté v2"]["nDCG@5"] > test_m["reranker d'origine"]["nDCG@5"]
    installe = gain_val and gain_test and not args.sans_installer
    bilan = dict(
        date=time.strftime("%Y-%m-%d %H:%M"), grille=args.grille, graines=args.graines,
        questions=dict(train=len(train), val=len(val), test=len(test)),
        validation_origine=val_base, essais=[{k: v for k, v in e.items() if k != "config"} | {"config": e["config"]["nom"]}
                                             for e in essais],
        choix=dict(config=choix, graine=retenu["graine"], epoque=retenu["epoque"], val=retenu),
        test=test_m, ecarts_test=ecarts, erreurs_cousins=dict(origine=cousins(premiers_base), adapte=cousins(premiers_adapte)),
        gain_validation=gain_val, gain_test=gain_test, installe=installe)
    rapport(bilan, test)
    courbes(essais, val_base)

    # 5. Installation seulement si le gain est réel ; sinon retour au modèle d'origine.
    if args.sans_installer:
        print("--sans-installer : .modeles/reranker-maintidoc n'est pas modifié")
    elif installe:
        if RERANKER_ADAPTE.exists():
            shutil.rmtree(RERANKER_ADAPTE)
        modele.save_pretrained(str(RERANKER_ADAPTE))
        fiche = versionner(bilan)
        with mlflow.start_run(run_name="v2 retenu"):
            mlflow.log_dict(fiche, "reranker_version.json")
            mlflow.log_artifacts(str(RERANKER_ADAPTE), artifact_path="reranker-maintidoc")
        print(f"Reranker adapté installé dans {RERANKER_ADAPTE}, version {fiche['version']}")
    else:
        if RERANKER_ADAPTE.exists():
            shutil.rmtree(RERANKER_ADAPTE)
        fiche_pas_de_gain(bilan)
        print("Pas de gain honnête : l'application utilise le reranker d'origine")


def rapport(bilan, test):
    RESULTATS.mkdir(exist_ok=True)
    (RESULTATS / "reranker_v2.json").write_text(json.dumps(bilan, ensure_ascii=False, indent=1, default=str) + "\n",
                                                encoding="utf-8")
    t = bilan["test"]
    lignes = ["| Variante | nDCG@5 | MRR@10 | Recall@30 |", "|---|---|---|---|"]
    lignes += [f"| {v} | {m['nDCG@5']:.3f} | {m['MRR@10']:.3f} | {m['Recall@30']:.3f} |" for v, m in t.items()]
    essais = ["| Configuration | Graine | Meilleure époque | val nDCG@5 | val MRR@10 | Paramètres entraînés |",
              "|---|---|---|---|---|---|"]
    essais += [f"| {e['config']} | {e['graine']} | {e['epoque']} | {e['nDCG@5']:.3f} | {e['MRR@10']:.3f} | "
               f"{e['parametres_entraines'] / 1e6:.2f} M / {e['parametres_total'] / 1e6:.0f} M |" for e in bilan["essais"]]
    ec = bilan["ecarts_test"]
    c = bilan["choix"]
    texte = "\n".join([
        "# Reranker adapté, version 2", "",
        f"Date : {bilan['date']}. Questions : {bilan['questions']['train']} d'entraînement, "
        f"{bilan['questions']['val']} de validation, {bilan['questions']['test']} de test (manuels disjoints).", "",
        "## Validation (sert au choix)", "",
        f"Modèle d'origine : nDCG@5 {bilan['validation_origine']['nDCG@5']:.3f}, "
        f"MRR@10 {bilan['validation_origine']['MRR@10']:.3f}.", "", *essais, "",
        f"Choisi : **{c['config']['nom']}**, graine {c['graine']}, époque {c['epoque']} "
        "(meilleure moyenne de val nDCG@5 entre graines).", "",
        "## Test (lu une seule fois, après le choix)", "", *lignes, "",
        f"Écart adapté moins origine, avec intervalle de confiance à 95 % (bootstrap apparié sur les questions) :", "",
        f"- nDCG@5 : {ec['nDCG@5'][0]:+.3f} [{ec['nDCG@5'][1]:+.3f} ; {ec['nDCG@5'][2]:+.3f}], "
        f"part des tirages sans gain : {ec['nDCG@5'][3]:.1%}",
        f"- MRR@10 : {ec['MRR@10'][0]:+.3f} [{ec['MRR@10'][1]:+.3f} ; {ec['MRR@10'][2]:+.3f}], "
        f"part des tirages sans gain : {ec['MRR@10'][3]:.1%}", "",
        f"Premier résultat pris dans un manuel cousin (même fabricant, autre manuel) : "
        f"{bilan['erreurs_cousins']['origine']} questions avec le modèle d'origine, "
        f"{bilan['erreurs_cousins']['adapte']} avec le modèle adapté.", "",
        f"Décision : {'modèle adapté installé' if bilan['installe'] else 'modèle d’origine conservé'} "
        f"(gain en validation : {'oui' if bilan['gain_validation'] else 'non'}, "
        f"gain en test : {'oui' if bilan['gain_test'] else 'non'}).", ""])
    (RESULTATS / "reranker_v2.md").write_text(texte, encoding="utf-8")
    print(texte)


def courbes(essais, val_base):
    """Cours, « visualisation du loss » : perte d'entraînement et nDCG@5 de validation par époque."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    for e in essais:
        h = e["historique"]
        nom = f"{e['config']['nom']} g{e['graine']}"
        a.plot([x["epoque"] for x in h], [x["perte_train"] for x in h], marker="o", label=nom)
        b.plot([x["epoque"] for x in h], [x["nDCG@5"] for x in h], marker="o", label=nom)
    b.axhline(val_base["nDCG@5"], color="black", linestyle="--", label="modèle d'origine")
    a.set(title="Perte d'entraînement", xlabel="époque")
    b.set(title="nDCG@5 de validation (30 candidats)", xlabel="époque")
    b.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(RESULTATS / "reranker_v2_courbes.png", dpi=120)


def empreinte_fichier(chemin):
    h = hashlib.sha256()
    with open(chemin, "rb") as f:
        for bloc in iter(lambda: f.read(1 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def donnees():
    return {n: empreinte_fichier(SORTIE / f"{n}.jsonl")[:12]
            for n in ("train", "train_plus", "val", "test") if (SORTIE / f"{n}.jsonl").exists()}


def versionner(bilan):
    """Fiche de version du reranker adapté (livrable L2.4 « reranker adapté et versionné »).

    Les poids (environ 470 Mo) restent hors Git ; la fiche, elle, est versionnée dans
    modeles/reranker-maintidoc.json : elle identifie les poids par leur empreinte SHA-256,
    les données d'entraînement par la leur. L'API l'affiche sur /version.
    """
    poids = next(RERANKER_ADAPTE.glob("*.safetensors"))
    c = bilan["choix"]
    fiche = dict(
        version=empreinte_fichier(poids)[:12], modele_base=RERANKER_BASE, poids=poids.name,
        sha256_poids=empreinte_fichier(poids), cree_le=time.strftime("%Y-%m-%dT%H:%M:%S%z"), retenu=True,
        donnees=donnees(), hyperparametres=dict(c["config"], graine=c["graine"], epoque=c["epoque"], longueur=LONGUEUR),
        validation=dict(origine=bilan["validation_origine"], adapte={k: c["val"][k] for k in ("nDCG@5", "MRR@10")}),
        test=bilan["test"], ecarts_test=bilan["ecarts_test"])
    ecrire_fiche(fiche)
    (RERANKER_ADAPTE / "maintidoc_version.json").write_text(json.dumps(fiche, ensure_ascii=False, indent=2) + "\n",
                                                           encoding="utf-8")
    return fiche


def fiche_pas_de_gain(bilan):
    ecrire_fiche(dict(version=None, modele_base=RERANKER_BASE, retenu=False, cree_le=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      raison="aucune adaptation ne bat le modèle d'origine sur la validation et le test",
                      donnees=donnees(), meilleur_essai=dict(bilan["choix"]["config"], graine=bilan["choix"]["graine"]),
                      test=bilan["test"], ecarts_test=bilan["ecarts_test"]))


def ecrire_fiche(fiche):
    (ROOT / "modeles").mkdir(exist_ok=True)
    (ROOT / "modeles" / "reranker-maintidoc.json").write_text(
        json.dumps(fiche, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

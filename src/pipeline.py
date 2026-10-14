"""Execute a partir da raiz: python -m src.pipeline."""
import argparse
import copy
import json
import logging
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, log_loss, ConfusionMatrixDisplay)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from .data import load_data, split_data, COLUMNS

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger(__name__)


def metrics(y, probability):
    prediction = (probability >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, prediction), "f1": f1_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction), "roc_auc": roc_auc_score(y, probability),
            "log_loss": log_loss(y, np.column_stack([1-probability, probability]))}


def train(config, splits, metadata, batch_id, evidence):
    experiment = mlflow.get_experiment_by_name(config["experiment_name"])
    if experiment is None:
        mlflow.create_experiment(config["experiment_name"], artifact_location=(ROOT / "mlartifacts").as_uri())
    mlflow.set_experiment(config["experiment_name"])
    with mlflow.start_run(run_name=f"{batch_id}-train") as run:
        started = time.perf_counter()
        mlflow.set_tags({"question": config["question"], "batch_id": batch_id, "phase": "training"})
        mlflow.log_params({k: v for k, v in config.items() if k != "question"})
        mlflow.log_params({"split_seed": 42, "train_fraction": 0.6, "validation_fraction": 0.2,
                           "test_fraction": 0.2, "threshold": 0.5, "python": platform.python_version()})
        mlflow.log_dict(metadata, "dataset.json")
        mlflow.log_dict(config, "config.json")
        for name in ["train", "validation"]:
            mlflow.log_input(mlflow.data.from_pandas(splits[name], source=metadata["source"],
                                                    targets="class", name=f"banknote-{name}"), context=name)
        mlflow.log_dict({k: list(map(int, v.index)) for k, v in splits.items()}, "split_indices.json")
        mlflow.log_artifacts(str(ROOT / "src"), "source")
        mlflow.log_artifact(str(ROOT / "requirements.txt"))
        scaler = StandardScaler() if config["standardize"] else None
        X = splits["train"][COLUMNS[:-1]]
        V = splits["validation"][COLUMNS[:-1]]
        train_x = scaler.fit_transform(X) if scaler else X.to_numpy()
        val_x = scaler.transform(V) if scaler else V.to_numpy()
        classifier = MLPClassifier(hidden_layer_sizes=tuple(config["hidden_layer_sizes"]),
            learning_rate_init=config["learning_rate_init"], alpha=config["alpha"],
            batch_size=config["batch_size"], random_state=config["seed"], solver="adam",
            early_stopping=False)
        history, best_loss, best_model, best_epoch = [], float("inf"), None, None
        for epoch in range(1, config["epochs"] + 1):
            classifier.partial_fit(train_x, splits["train"]["class"], classes=np.array([0, 1]))
            val_metrics = metrics(splits["validation"]["class"], classifier.predict_proba(val_x)[:, 1])
            row = {"epoch": epoch, "train_loss": classifier.loss_,
                   "validation_log_loss": val_metrics["log_loss"], "validation_f1": val_metrics["f1"]}
            history.append(row)
            mlflow.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
            if val_metrics["log_loss"] < best_loss:
                best_loss, best_model, best_epoch = val_metrics["log_loss"], copy.deepcopy(classifier), epoch
        model = Pipeline([("scaler", scaler or "passthrough"), ("mlp", best_model)])
        final = metrics(splits["validation"]["class"], model.predict_proba(V)[:, 1])
        mlflow.log_metrics({f"best_validation_{k}": v for k, v in final.items()})
        mlflow.log_metrics({"best_epoch": best_epoch, "duration_seconds": time.perf_counter()-started})
        for k, v in splits.items():
            mlflow.log_param(f"{k}_rows", len(v))
        info = mlflow.sklearn.log_model(model, name="model", input_example=X.iloc[:3],
                                       signature=infer_signature(X, model.predict(X)))
        folder = evidence / config["experiment_name"]
        folder.mkdir(parents=True)
        pd.DataFrame(history).to_csv(folder / "history.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot([r["epoch"] for r in history], [r["train_loss"] for r in history], label="Treino (com regularização)")
        ax.plot([r["epoch"] for r in history], [r["validation_log_loss"] for r in history], label="Validação (log loss)")
        ax.set(xlabel="Época", ylabel="Loss", title=config["experiment_name"])
        ax.legend(); fig.tight_layout(); fig.savefig(folder / "loss.png"); plt.close(fig)
        mlflow.log_artifacts(str(folder), "evidence")
        LOG.info("%s: validation F1=%.4f", config["experiment_name"], final["f1"])
        return {"experiment": config["experiment_name"], "run_id": run.info.run_id,
                "model_uri": info.model_uri, "best_epoch": best_epoch, **final}, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", type=Path, default=sorted((ROOT / "configs").glob("*.json")))
    args = parser.parse_args()
    configs = [json.loads(p.read_text(encoding="utf-8")) for p in args.configs]
    if len(configs) < 2 or len({c["experiment_name"] for c in configs}) != len(configs):
        raise ValueError("Forneça pelo menos duas configurações com nomes distintos")
    if any(c["epochs"] < 1 for c in configs):
        raise ValueError("epochs deve ser positivo")
    batch_id = time.strftime("%Y%m%d-%H%M%S") + "-" + __import__("uuid").uuid4().hex[:6]
    evidence = ROOT / "reports" / batch_id
    evidence.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.StreamHandler(),
                        logging.FileHandler(evidence / "execution.log", encoding="utf-8")])
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    frame, metadata = load_data(ROOT)
    splits = split_data(frame)
    LOG.info("Dataset: %s; divisões: %s", metadata, {k: len(v) for k, v in splits.items()})
    results = [train(c, splits, metadata, batch_id, evidence) for c in configs]
    selected, model = sorted(results, key=lambda r: (-r[0]["f1"], r[0]["log_loss"], r[0]["experiment"]))[0]
    # O conjunto de teste só é avaliado depois da seleção pela validação.
    mlflow.set_experiment(selected["experiment"])
    with mlflow.start_run(run_name=f"{batch_id}-final-test") as run:
        mlflow.set_tags({"phase": "final_test", "batch_id": batch_id, "selected_run_id": selected["run_id"]})
        test = splits["test"]
        probability = model.predict_proba(test[COLUMNS[:-1]])[:, 1]
        final = metrics(test["class"], probability)
        mlflow.log_metrics({f"test_{k}": v for k, v in final.items()})
        mlflow.log_input(mlflow.data.from_pandas(test, source=metadata["source"], targets="class", name="banknote-test"), context="test")
        mlflow.log_param("model_uri", selected["model_uri"])
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(test["class"], (probability >= .5).astype(int), ax=ax)
        ax.set_title("Teste final — classes originais UCI")
        fig.tight_layout(); fig.savefig(evidence / "test_confusion_matrix.png"); plt.close(fig)
        pd.DataFrame({"row_id": test.index, "true": test["class"], "probability_class_1": probability,
                      "predicted": (probability >= .5).astype(int)}).to_csv(evidence / "test_predictions.csv", index=False)
        summary = {"batch_id": batch_id, "dataset": metadata, "split_sizes": {k: len(v) for k,v in splits.items()},
                   "selection_rule": "Maior F1 de validação; desempate: menor log_loss e nome",
                   "experiments": [r[0] for r in results], "selected_experiment": selected["experiment"],
                   "selected_model_uri": selected["model_uri"], "test_run_id": run.info.run_id, "test": final}
        (evidence / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        pd.DataFrame(summary["experiments"]).to_csv(evidence / "comparison.csv", index=False)
        mlflow.log_artifacts(str(evidence), "report")
    (ROOT / "reports" / "latest.txt").write_text(batch_id, encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Verifica persistência das runs, histórico e reprodução do modelo salvo."""
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from .pipeline import ROOT
from .data import load_data, split_data, COLUMNS


def main():
    mlflow.set_tracking_uri("sqlite:///" + (ROOT / "mlflow.db").as_posix())
    folder = ROOT / "reports" / (ROOT / "reports/latest.txt").read_text().strip()
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    client = MlflowClient()
    for experiment in summary["experiments"]:
        run = client.get_run(experiment["run_id"])
        assert run.info.status == "FINISHED", run.info.status
        history = client.get_metric_history(run.info.run_id, "validation_f1")
        assert len(history) == int(run.data.params["epochs"])
    assert client.get_run(summary["test_run_id"]).info.status == "FINISHED"
    model = mlflow.sklearn.load_model(summary["selected_model_uri"])
    frame, _ = load_data(ROOT)
    test = split_data(frame)["test"]
    predictions = pd.read_csv(folder / "test_predictions.csv")
    np.testing.assert_allclose(model.predict_proba(test[COLUMNS[:-1]])[:, 1],
                               predictions["probability_class_1"], rtol=1e-12, atol=1e-12)
    message = "OK: duas runs de treino e teste FINISHED; histórico completo; modelo recarregado reproduz as probabilidades."
    (folder / "verification.txt").write_text(message, encoding="utf-8")
    print(message)


if __name__ == "__main__":
    main()

"""Evaluate the frozen submission on the exact team CSV. No fitting is performed."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import auc, precision_recall_curve

from ..config import PROJECT_ROOT
from ..predict import predict_cancellations
from ..preprocessing.logistic_inputs import prepare
from ..preprocessing.preprocessing import engineer_features
from ..utils import metric_row
from .saved_models import load_artifact

FINAL = "Logistic Regression Final 050"
BASELINE = "Logistic Regression Baseline 050"


def evaluate(data_path, artifact_dir):
    support = artifact_dir.parent/"logistic_regression"
    lock = json.loads((support/"locked_configuration.json").read_text(encoding="utf-8"))
    if sha256(data_path.read_bytes()).hexdigest() != lock["development_data_sha256"]:
        raise ValueError("Use the original team H2_clean.csv. Its SHA-256 does not match the submission.")
    raw = pd.read_csv(data_path)
    roster = pd.read_csv(support/"evaluation_rows.csv")
    np.testing.assert_array_equal(np.sort(roster.Row), np.arange(len(raw)))
    records = []
    for name in (BASELINE, FINAL):
        file = artifact_dir/(name.lower().replace(" ","_")+".joblib")
        if name == FINAL:
            assert sha256(file.read_bytes()).hexdigest() == lock["model_sha256"]
        artifact = load_artifact(file)
        model, fields = artifact["model"], artifact["feature_names"]
        assert fields == lock["features"] and artifact["threshold"] == .50
        for split, indices in roster.groupby("Partition", sort=False):
            rows = engineer_features(raw.loc[indices.Row])
            y = rows.IsCanceled.to_numpy()
            p = model.predict_proba(prepare(rows,fields))[:,list(model.classes_).index(1)]
            shared = predict_cancellations(rows[fields[::-1]].iloc[:50],name,artifact_dir)
            assert shared["threshold"] == .50
            np.testing.assert_allclose(shared["probability_cancel"],p[:50],rtol=0,atol=1e-12)
            np.testing.assert_array_equal(shared["predicted_is_canceled"],p[:50]>=.50)
            row = metric_row(y,p,.50)
            row["AP"] = row.pop("PR_AUC")
            precision, recall, _ = precision_recall_curve(y,p)
            row["PR_AUC_trapezoidal"] = auc(recall,precision)
            records.append(dict(Model=name,Partition=split,Rows=len(y),**row))
    results = pd.DataFrame(records)
    expected = pd.read_csv(support/"final_metrics.csv")
    final = results[results.Model.eq(FINAL)].set_index("Partition").loc[expected.Partition]
    numeric = results.columns.drop(["Model","Partition","Confusion_Matrix_TN_FP_FN_TP"])
    np.testing.assert_allclose(final[numeric],expected[numeric],rtol=0,atol=1e-12)
    assert final.Confusion_Matrix_TN_FP_FN_TP.tolist() == [
        json.loads(value) for value in expected.Confusion_Matrix_TN_FP_FN_TP
    ]
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=PROJECT_ROOT/"notebooks/data/H2_clean.csv")
    parser.add_argument("--artifact-dir",type=Path,required=True)
    args = parser.parse_args()
    print(evaluate(args.data,args.artifact_dir).to_string(index=False))
    print("PASS: final published metrics and confusion matrices reproduced. Shared prediction passed for both models.")


if __name__ == "__main__":
    main()

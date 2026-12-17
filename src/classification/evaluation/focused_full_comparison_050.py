"""Score the locked Focused 1 artifact on the complete recorded partitions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..tuned.random_forest_final_050 import measure, verify_data
from .saved_models import load_artifact

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
LIMIT = .02


def compare(data, development_roster, evaluation_roster, lock_path, model_path):
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    verify_data(data, lock)
    if lock["selected"] != "Focused 1" or sha256(model_path.read_bytes()).hexdigest() != lock["model_sha256"]:
        raise ValueError("The model must match the locked Focused 1 artifact.")
    artifact = load_artifact(model_path)
    assert artifact["threshold"] == .50 and artifact["feature_names"] == lock["features"]
    assert len(lock["features"]) == 13

    raw = pd.read_csv(data)
    development = pd.read_csv(development_roster)
    held = pd.read_csv(evaluation_roster)
    partitions = {
        "Train": development.row_index,
        "Validation": held.loc[held.Partition.eq("Validation"), "Row"],
        "Test (historical H2)": held.loc[held.Partition.eq("H2 retrospective holdout"), "Row"],
    }
    assert [len(rows) for rows in partitions.values()] == [37130, 5304, 10608]
    assert sum(map(len, partitions.values())) == len(set().union(*map(set, partitions.values())))
    metrics = pd.DataFrame([
        measure("Final Focused 1", label, artifact, raw.loc[indices])[0]
        for label, indices in partitions.items()
    ]).set_index("Partition")
    gap = (metrics.loc["Train", METRICS] - metrics.loc["Validation", METRICS]).abs()
    gaps = pd.DataFrame({"Absolute_Train_Validation_gap": gap, "Limit": LIMIT,
                         "Below_0.02": gap.lt(LIMIT)})
    gaps.index.name = "Metric"
    return metrics, gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("data", "development-roster", "evaluation-roster", "lock", "model"):
        parser.add_argument(f"--{argument}", required=True, type=Path)
    args = parser.parse_args()
    metrics, gaps = compare(args.data, args.development_roster, args.evaluation_roster, args.lock, args.model)
    print(metrics[["Rows", *METRICS]].to_string())
    print(gaps.to_string())


if __name__ == "__main__":
    main()

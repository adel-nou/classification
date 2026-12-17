"""Optional reproduction of a frozen pipeline. This module never fits on import."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import make_column_selector
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from ..baseline_models.logistic_baseline_050 import make_baseline
from ..preprocessing.logistic_extension_features import BookingFeatures
from ..preprocessing.logistic_inputs import prepare, split
from ..preprocessing.preprocessing import engineer_features


THRESHOLD = 0.50
REPRESENTATIONS = {
    "Current": (), "Logs": ("log",), "Splines": ("spline",), "Logs + Splines": ("log", "spline"),
}


def training_inputs(data, support):
    lock = json.loads((support/"locked_configuration.json").read_text(encoding="utf-8"))
    if lock["threshold"] != THRESHOLD:
        raise ValueError("The locked threshold must be 0.50.")
    if sha256(data.read_bytes()).hexdigest() != lock["development_data_sha256"]:
        raise ValueError("Use the exact team H2_clean.csv recorded in the manifest.")
    roster = pd.read_csv(support/"development_folds.csv")
    fields = lock["features"]
    rows = engineer_features(pd.read_csv(data).loc[roster.row_index])
    X, y = prepare(rows, fields), rows.IsCanceled.to_numpy()
    folds = split(X,y,roster.group.to_numpy(dtype="uint64"),5)
    for number, (_,held) in enumerate(folds,1):
        np.testing.assert_array_equal(held,np.flatnonzero(roster.fold == number))
    return X,y,lock


def make_representation(X, name):
    """Add historical log and spline terms without changing the original inputs."""
    model = make_baseline(X)
    methods = REPRESENTATIONS[name]
    model.set_params(model__class_weight={0:1.,1:1.1})
    if not methods:
        return model
    columns = model.named_steps["preprocessor"]
    columns.set_params(transformers=[
        (name, steps, make_column_selector(dtype_include=np.number) if name=="numeric"
         else make_column_selector(dtype_exclude=np.number))
        for name,steps,_ in columns.transformers
    ])
    return Pipeline([("booking_features",BookingFeatures(methods)),*model.steps])


def train(data, support, variant, output):
    if output.exists():
        raise FileExistsError(output)
    X,y,lock = training_inputs(data,support)
    pipeline = make_baseline(X)
    if variant == "final":
        pipeline = make_representation(X,lock["representation"])
        params = lock["parameters"].copy()
        if isinstance(params["class_weight"],dict):
            params["class_weight"] = {int(label):weight for label,weight in params["class_weight"].items()}
        pipeline[-1].set_params(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        pipeline.fit(X,y)
    with output.open("xb") as stream:
        joblib.dump(dict(model=pipeline,feature_names=lock["features"],threshold=THRESHOLD),
                    stream,compress=3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--support",type=Path,required=True)
    parser.add_argument("--variant",choices=["baseline","final"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    train(args.data,args.support,args.variant,args.output)


if __name__ == "__main__":
    main()

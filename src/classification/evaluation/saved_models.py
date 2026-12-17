"""Load archived LR/RF artifacts without changing their pickle class names."""
import importlib
import json
import sys

import joblib
import numpy as np

from ..preprocessing.logistic_booking_validation import validate_booking_rows


def load_artifact(path_or_stream):
    for name in ("logistic_extension_features", "logistic_refinement_features", "logistic_f1_interactions"):
        if name not in sys.modules:
            sys.modules[name] = importlib.import_module(f"src.classification.preprocessing.{name}")
    return joblib.load(path_or_stream)


def save_random_forest(run_dir, name, model, fields, threshold):
    """Save a new experiment with standard prediction metadata."""
    path = run_dir / "models" / (name.lower().replace(" ", "_") + ".joblib")
    if path.exists():
        raise FileExistsError(f"Model artifact already exists: {path}")
    metadata_path = run_dir / "model_metadata.json"
    metadata = (json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.is_file() else
                {"default_model": name, "explicit_only": True, "thresholds": {},
                 "input_profiles": {}, "target": "IsCanceled", "positive_class": 1})
    if not metadata.get("explicit_only"):
        raise ValueError("Use a new experiment run instead of writing to a shared model run.")
    joblib.dump({"model": model, "feature_names": fields, "threshold": threshold}, path, compress=3)
    metadata["thresholds"][name] = threshold
    metadata["input_profiles"][name] = "random_forest"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path


def score_saved_model(rows, artifact, profile):
    """Keep each imported model's original input preparation and cutoff."""
    model = artifact["model"]
    fields = artifact["feature_names"]
    if profile == "logistic_regression":
        prepared = validate_booking_rows(rows, fields)
    elif profile == "random_forest":
        missing = sorted(set(fields) - set(rows.columns))
        if missing:
            raise ValueError(f"Missing required booking columns: {', '.join(missing)}.")
        prepared = rows[fields]
    else:
        raise ValueError(f"Unknown saved input profile: {profile!r}.")
    probability = model.predict_proba(prepared)[:, list(model.classes_).index(1)]
    threshold = float(artifact["threshold"])
    return {
        "threshold": threshold,
        "probability_cancel": probability,
        "predicted_is_canceled": (probability >= threshold).astype(np.int8),
    }

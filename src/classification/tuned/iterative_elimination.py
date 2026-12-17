"""Grouped, one-at-a-time backward elimination for the frozen Random Forest."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from src.classification.evaluation.grouped_experiments import METRICS, RANK_METRICS, OUTPUTS, evaluate, summarize
from src.classification.preprocessing.preprocessing import build_preprocessor


TOLERANCES = {
    "Accuracy": .010, "Balanced_Accuracy": .0075, "Precision": .020, "Recall": .020,
    "F1": .0075, "ROC_AUC": .005, "AP": .010, "PR_AUC_trapezoidal": .010,
}
COMPOSITE_TOLERANCE = .004
FOLD_TOLERANCE = .010
GAP_TOLERANCE = .015
SMALLEST_MARGIN = .003
RANKING_ROWS = 512
SHAP_ROWS = 24
BACKGROUND_ROWS = 12
PERMUTATION_REPEATS = 2


def fit_forest(forest, X, y):
    preprocessor = build_preprocessor(X)
    preprocessor.set_params(numeric__scaler="passthrough")
    return Pipeline([("preprocessor", preprocessor), ("model", clone(forest))]).fit(X, y)


def scores(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def balanced_at_cutoff(model, X, y):
    return balanced_accuracy_score(y, scores(model, X) >= .50)


def fit_and_score(forest, X, y, folds, fields, label):
    """Fit only on each fitting group partition and keep its held-out scores."""
    models, records = [], []
    for number, (fit, held) in enumerate(folds, 1):
        model = fit_forest(forest, X.iloc[fit][fields], y[fit])
        models.append(model)
        for partition, rows in [("Train fitted", fit), ("CV held-out", held)]:
            records.append({"Model": label, "Fold": number, "Partition": partition,
                            **evaluate(y[rows], scores(model, X.iloc[rows][fields]))})
    return pd.DataFrame(records), models


def importance(models, X, y, folds, fields):
    """Average held-out permutation and grouped TreeSHAP across the inner folds."""
    import shap

    rows = []
    for number, (model, (fit, held)) in enumerate(zip(models, folds), 1):
        X_held = X.iloc[held][fields]
        ranking_rows = X_held.sample(n=min(RANKING_ROWS, len(held)), random_state=42)
        ranking_y = pd.Series(y[held], index=X_held.index).loc[ranking_rows.index]
        result = permutation_importance(model, ranking_rows, ranking_y, scoring=balanced_at_cutoff,
                                        n_repeats=PERMUTATION_REPEATS, random_state=42, n_jobs=1)
        pre = model.named_steps["preprocessor"]
        forest = model.named_steps["model"]
        original_names = []
        for name in pre.get_feature_names_out():
            part, encoded = name.split("__", 1)
            source = encoded if part == "numeric" else next(
                field for field in sorted(fields, key=len, reverse=True) if encoded.startswith(field + "_"))
            original_names.append(source)
        mdi = pd.Series(forest.feature_importances_, index=original_names).groupby(level=0).sum()
        shap_rows = ranking_rows.sample(n=min(SHAP_ROWS, len(ranking_rows)), random_state=42)
        X_background = X.iloc[fit][fields].sample(n=BACKGROUND_ROWS, random_state=42)
        explainer = shap.TreeExplainer(forest, data=pre.transform(X_background),
                                       model_output="probability", feature_perturbation="interventional")
        explained = explainer(pre.transform(shap_rows))
        positive = list(forest.classes_).index(1)
        grouped = pd.DataFrame(explained.values[:, :, positive], columns=original_names).T.groupby(level=0).sum().T
        np.testing.assert_allclose(explained.base_values[:, positive] + grouped.sum(axis=1),
                                   scores(model, shap_rows), atol=1e-5, rtol=0)
        fold_table = pd.DataFrame({"Permutation": pd.Series(result.importances_mean, index=fields),
                                   "SHAP": grouped.abs().mean(), "MDI": mdi}).reindex(fields).fillna(0)
        rows.append(fold_table.assign(Fold=number))
    average = pd.concat(rows).groupby(level=0)[["Permutation", "SHAP", "MDI"]].mean()
    return average.sort_values(["Permutation", "SHAP", "MDI"])


def compare(candidate, reference, label):
    """Allow small differences only when individual metrics and paired folds agree."""
    cand = summarize(candidate).iloc[0]
    ref = summarize(reference).iloc[0]
    reasons = []
    for metric in METRICS:
        if cand[f"CV_{metric}"] - ref[f"CV_{metric}"] < -TOLERANCES[metric]:
            reasons.append(f"{label}: {metric} loss")
    columns = [f"CV_{metric}" for metric in RANK_METRICS]
    if (cand[columns] - ref[columns]).mean() < -COMPOSITE_TOLERANCE:
        reasons.append(f"{label}: balanced score loss")
    left = candidate[candidate.Partition.eq("CV held-out")].set_index("Fold")
    right = reference[reference.Partition.eq("CV held-out")].set_index("Fold")
    deltas = (left[RANK_METRICS] - right[RANK_METRICS]).mean(axis=1)
    stable = int(deltas.ge(-FOLD_TOLERANCE).sum())
    if stable < int(np.ceil(len(deltas) * .60)):
        reasons.append(f"{label}: unstable held-out folds")
    for metric in ("Balanced_Accuracy", "F1"):
        if cand[f"Gap_{metric}"] - ref[f"Gap_{metric}"] > GAP_TOLERANCE:
            reasons.append(f"{label}: {metric} gap increased")
    return reasons, stable, int(deltas.gt(1e-10).sum())


def eliminate(forest, X, y, folds, run_name, out):
    """Try one removal at a time, restarting the ranking after each accepted change."""
    features = X.columns.tolist()
    reference, models = fit_and_score(forest, X, y, folds, features, "reference")
    current = reference
    path = [(features.copy(), current)]
    history, rankings, individual_folds = [], [], []
    iteration = 0
    while len(features) > 1:
        iteration += 1
        ranking = importance(models, X, y, folds, features)
        rankings.append(ranking.assign(Iteration=iteration, Count=len(features)))
        print(f"{run_name}: ranking {len(features)} features", flush=True)
        removed = False
        for order, (feature, weights) in enumerate(ranking.iterrows(), 1):
            candidate_fields = [name for name in features if name != feature]
            attempt = len(history) + 1
            candidate, candidate_models = fit_and_score(
                forest, X, y, folds, candidate_fields, f"attempt_{attempt}")
            reasons_current, stable_current, better_current = compare(candidate, current, "current")
            reasons_original, stable_original, better_original = compare(candidate, reference, "original")
            reasons = reasons_current + reasons_original
            before, after, original = [summarize(frame).iloc[0] for frame in (current, candidate, reference)]
            record = {"Iteration": iteration, "Attempt": attempt, "Rank": order, "Feature_tested": feature,
                      **weights.to_dict(), "Accepted": not reasons,
                      "Reason": "All acceptance checks passed" if not reasons else "; ".join(reasons),
                      "Stable_vs_current": stable_current, "Stable_vs_original": stable_original,
                      "Improved_vs_current": better_current, "Improved_vs_original": better_original,
                      "Candidate_count": len(candidate_fields), "Candidate_features": "|".join(candidate_fields),
                      "Remaining_count": len(candidate_fields) if not reasons else len(features),
                      "Remaining_features": "|".join(candidate_fields if not reasons else features)}
            for key in before.index:
                record[f"Before_{key}"] = before[key]
                record[f"After_{key}"] = after[key]
                record[f"Delta_{key}"] = after[key] - before[key]
                record[f"Delta_original_{key}"] = after[key] - original[key]
            history.append(record)
            individual_folds.append(candidate.assign(Attempt=attempt, Removed=feature, Accepted=not reasons))
            if not reasons:
                features, current, models = candidate_fields, candidate, candidate_models
                path.append((features.copy(), current))
                removed = True
                print(f"{run_name}: removed {feature}; {len(features)} remain", flush=True)
                break
        if not removed:
            break

    def composite(item):
        summary = summarize(item[1])
        return float(summary[[f"CV_{metric}" for metric in RANK_METRICS]].mean(axis=1).iloc[0])

    strongest = max(path, key=composite)
    smallest = path[-1]
    recommended = smallest if composite(strongest) - composite(smallest) <= SMALLEST_MARGIN else strongest
    path_summary = []
    for fields, data in path:
        row = summarize(data).iloc[0].to_dict()
        path_summary.append({**row, "Feature_count": len(fields), "Features": "|".join(fields),
                             "Balanced_score": composite((fields, data))})
    pd.DataFrame(history).to_csv(out / f"{run_name}_history.csv", index=False)
    pd.concat(individual_folds, ignore_index=True).to_csv(out / f"{run_name}_fold_metrics.csv", index=False)
    reference.to_csv(out / f"{run_name}_reference_folds.csv", index=False)
    pd.concat(rankings).rename_axis("Feature").reset_index().to_csv(out / f"{run_name}_importance.csv", index=False)
    pd.DataFrame(path_summary).to_csv(out / f"{run_name}_accepted_path.csv", index=False)
    return {"smallest": smallest[0], "strongest": strongest[0], "recommended": recommended[0],
            "attempts": len(history), "stop": "No acceptable single-feature deletion" if len(features) > 1 else
            "One feature remains; the classifier requires an input"}


def inner_folds(X, y, groups):
    folds = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42).split(X, y, groups))
    for fit, held in folds:
        assert set(groups[fit]).isdisjoint(groups[held])
    return folds

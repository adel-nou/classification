"""Controlled Random Forest regularization on preprocessed grouped folds."""
from math import ceil
from time import perf_counter

import pandas as pd
from sklearn.base import clone

from ..evaluation.grouped_experiments import RANK_METRICS, evaluate, held_folds, summarize


GRID = {
    "max_depth": [10, 15, 20, 25, 30],
    "min_samples_split": [10, 15, 20, 30],
    "min_samples_leaf": [2, 3, 5, 10],
    "max_features": [.20, .30, .50, "sqrt"],
    "max_samples": [.60, .75, .90],
    "ccp_alpha": [.00001, .00005, .0001],
}
LIMITS = {
    "Accuracy": .005, "Balanced_Accuracy": .005,
    "Precision": .015, "Recall": .015, "F1": .005,
    "ROC_AUC": .005, "AP": .008, "PR_AUC_trapezoidal": .008,
}
BASELINE_NAME = "Compact baseline"
MIN_F1_GAP_REDUCTION = .020
MAX_COMPOSITE_LOSS = .0025
MAX_FOLD_LOSS = .010
MIN_STABLE_FOLD_FRACTION = .80


def score_folds(forest, matrices, y, folds, name):
    """Record class-1 predictions, fitted scores and tree complexity for each split."""
    records = []
    for number, ((fit, held), (fit_X, held_X)) in enumerate(zip(folds, matrices), 1):
        start = perf_counter()
        model = clone(forest).fit(fit_X, y[fit])
        elapsed = perf_counter() - start
        positive = list(model.classes_).index(1)
        structure = {
            "Mean_tree_depth": sum(tree.tree_.max_depth for tree in model.estimators_) / len(model.estimators_),
            "Mean_leaf_nodes": sum(tree.tree_.n_leaves for tree in model.estimators_) / len(model.estimators_),
            "Forest_fit_seconds": elapsed,
        }
        for partition, matrix, labels in [
            ("Train fitted", fit_X, y[fit]), ("CV held-out", held_X, y[held]),
        ]:
            probability = model.predict_proba(matrix)[:, positive]
            records.append({"Model": name, "Fold": number, "Partition": partition,
                            **evaluate(labels, probability), **structure})
    return pd.DataFrame(records)


def compare_candidates(scores):
    """Apply the same balanced performance and overfitting gate in every search."""
    table = summarize(scores)
    reference = table.loc[BASELINE_NAME]
    baseline_folds = held_folds(scores, BASELINE_NAME)[RANK_METRICS].mean(axis=1)
    composite_columns = [f"CV_{metric}" for metric in RANK_METRICS]
    table["Composite"] = table[composite_columns].mean(axis=1)
    table["F1_gap_reduction"] = reference.Gap_F1 - table.Gap_F1
    required = ceil(len(baseline_folds) * MIN_STABLE_FOLD_FRACTION)
    for name in table.index:
        held = held_folds(scores, name)[RANK_METRICS].mean(axis=1)
        delta = held - baseline_folds
        stable = int(delta.ge(-MAX_FOLD_LOSS).sum())
        table.loc[name, "Stable_folds"] = stable
        table.loc[name, "Improved_folds"] = int(delta.gt(1e-10).sum())
        failures = [key for key, limit in LIMITS.items()
                    if table.loc[name, f"CV_{key}"] < reference[f"CV_{key}"] - limit]
        if table.loc[name, "Composite"] < reference[composite_columns].mean() - MAX_COMPOSITE_LOSS:
            failures.append("balanced composite")
        if table.loc[name, "F1_gap_reduction"] < MIN_F1_GAP_REDUCTION:
            failures.append("F1 gap reduction")
        if stable < required:
            failures.append("paired fold stability")
        table.loc[name, "Eligible"] = not failures
        table.loc[name, "Reason"] = "; ".join(failures) if failures else "Passed all gates"

    structure = scores[scores.Partition.eq("CV held-out")].groupby("Model")[
        ["Mean_tree_depth", "Mean_leaf_nodes", "Forest_fit_seconds"]].mean()
    return table.join(structure)


def search(forest, matrices, y, folds, output):
    """Screen the fixed grid, then try three pairwise combinations of family leaders."""
    rows = [score_folds(forest, matrices, y, folds, BASELINE_NAME)]
    settings = {BASELINE_NAME: {}}
    families = {}
    for parameter, values in GRID.items():
        for value in values:
            name = f"{parameter}={value}"
            settings[name] = {parameter: value}
            families[name] = parameter
            rows.append(score_folds(clone(forest).set_params(**settings[name]), matrices, y, folds, name))

    single = pd.concat(rows, ignore_index=True)
    single.to_csv(output / "individual_fold_metrics.csv", index=False)
    ranked = compare_candidates(single).loc[list(families)].assign(Family=pd.Series(families))
    ranked = ranked.sort_values(["Eligible", "Composite", "F1_gap_reduction"], ascending=False)
    leaders = ranked.drop_duplicates("Family").head(3).index.tolist()
    for left, right in [(0, 1), (0, 2), (1, 2)]:
        name = f"{leaders[left]} + {leaders[right]}"
        settings[name] = settings[leaders[left]] | settings[leaders[right]]
        rows.append(score_folds(clone(forest).set_params(**settings[name]), matrices, y, folds, name))

    scores = pd.concat(rows, ignore_index=True)
    summary = compare_candidates(scores)
    ranked = summary[summary.Eligible.eq(True)].sort_values(
        ["Composite", "F1_gap_reduction", "Mean_leaf_nodes"], ascending=[False, False, True])
    selected = ranked.index[0] if not ranked.empty else BASELINE_NAME
    scores.to_csv(output / "all_fold_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv")
    return scores, summary, settings, selected

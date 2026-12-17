"""Small shared helpers for the Random Forest development notebooks."""
from ..config import PROJECT_ROOT, IMPORTED_RUN, LR_RF_CV_SPLITS, RANDOM_STATE, find_data_path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import StratifiedGroupKFold

from src.classification.preprocessing.preprocessing import build_preprocessor, engineer_features, _group_signatures
from src.classification.utils import metric_row


PROJECT = PROJECT_ROOT
OUTPUTS = IMPORTED_RUN / "random_forest"
BASELINE = IMPORTED_RUN / "models/random_forest_baseline.joblib"
RANK_METRICS = ["Balanced_Accuracy", "F1", "ROC_AUC", "AP"]
METRICS = ["Accuracy", "Balanced_Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "AP", "PR_AUC_trapezoidal"]


def load_training():
    """Load the archived training rows and confirm the five original held-out groups."""
    saved = joblib.load(BASELINE)
    features = saved["feature_names"]
    assert len(features) == 21 and saved["threshold"] == .50
    roster = pd.read_csv(IMPORTED_RUN / "logistic_regression/logistic_ap_tpe100/training_folds.csv")
    source = pd.read_csv(find_data_path())
    booking = source.loc[roster.row_index]
    X, y = booking[features], booking.IsCanceled.to_numpy()
    group_columns = [name for name in features if name != "TotalOfSpecialRequests"] + ["total_guests"]
    groups = _group_signatures(engineer_features(booking)[group_columns])
    np.testing.assert_array_equal(groups, roster.group.to_numpy(dtype="uint64"))
    folds = list(StratifiedGroupKFold(n_splits=LR_RF_CV_SPLITS, shuffle=True,
                                    random_state=RANDOM_STATE).split(X, y, groups))
    for number, (fit, held) in enumerate(folds, 1):
        np.testing.assert_array_equal(held, np.flatnonzero(roster.fold == number))
        assert set(groups[fit]).isdisjoint(groups[held])
    return X, y, folds, saved


def transformed_folds(X, y, folds):
    """Fit the baseline preprocessing on each training fold only."""
    result = []
    for fit, held in folds:
        pre = build_preprocessor(X.iloc[fit])
        pre.set_params(numeric__scaler="passthrough")
        result.append((pre.fit_transform(X.iloc[fit], y[fit]), pre.transform(X.iloc[held])))
    return result


def evaluate(y, prob):
    result = metric_row(y, prob, .50)
    result["AP"] = result.pop("PR_AUC")
    precision, recall, _ = precision_recall_curve(y, prob)
    result["PR_AUC_trapezoidal"] = auc(recall, precision)
    return result


def evaluate_folds(model, matrices, labels, folds, name):
    scores = []
    for number, ((fit, held), (fit_X, held_X)) in enumerate(zip(folds, matrices), 1):
        estimator = clone(model).fit(fit_X, labels[fit])
        positive = list(estimator.classes_).index(1)
        for partition, matrix, truth in [
            ("Train fitted", fit_X, labels[fit]), ("CV held-out", held_X, labels[held]),
        ]:
            probability = estimator.predict_proba(matrix)[:, positive]
            scores.append({"Model": name, "Fold": number, "Partition": partition,
                           **evaluate(truth, probability)})
    return pd.DataFrame(scores)


def summarize(scores):
    means = scores.groupby(["Model", "Partition"], sort=False)[METRICS].mean()
    held = means.xs("CV held-out", level="Partition")
    trained = means.xs("Train fitted", level="Partition")
    gaps = trained - held
    sd = scores[scores.Partition.eq("CV held-out")].groupby("Model")[METRICS].std()
    return pd.concat([held.add_prefix("CV_"), trained.add_prefix("Train_"),
                      gaps.add_prefix("Gap_"), sd.add_prefix("CV_SD_")], axis=1)


def held_folds(scores, model):
    return scores[(scores.Model == model) & (scores.Partition == "CV held-out")].set_index("Fold")


def plot_curves(fig, path):
    import matplotlib.pyplot as plt
    from IPython.display import display

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    display(fig)
    plt.close(fig)

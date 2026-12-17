"""Focused fixed-fold regularization ladder for the compact Random Forest."""
import json

import pandas as pd
from sklearn.base import clone

from ..evaluation.grouped_experiments import RANK_METRICS, held_folds, summarize
from .compact_regularization import LIMITS, score_folds
from .compact_optuna_050 import configuration_key


CURRENT = "Current"
START = "Starting candidate"
TARGET_GAP = .010
COMPOSITE_TOLERANCE = .0025
FOLD_TOLERANCE = .010
LEVELS = [
    (17, 2, 10, .000070),
    (15, 3, 12, .000095),
    (13, 4, 16, .000120),
    (11, 5, 20, .000145),
    (9, 6, 24, .000175),
    (8, 8, 30, .000210),
]
PARAMETERS = ["max_depth","min_samples_leaf","min_samples_split","ccp_alpha"]


def compare(scores):
    table = summarize(scores)
    brier = scores.groupby(["Model","Partition"]).Brier.mean().unstack()
    table["CV_Brier"] = brier["CV held-out"]
    table["Train_Brier"] = brier["Train fitted"]
    table["Gap_Brier"] = table.Train_Brier - table.CV_Brier
    combined = [f"CV_{metric}" for metric in RANK_METRICS]
    table["Composite"] = table[combined].mean(axis=1)
    table["Absolute_F1_gap"] = table.Gap_F1.abs()
    start_folds = held_folds(scores, START)[RANK_METRICS].mean(axis=1)
    for name in table.index:
        held = held_folds(scores,name)[RANK_METRICS].mean(axis=1)
        stable = int((held-start_folds >= -FOLD_TOLERANCE).sum())
        reasons = [metric for metric,limit in LIMITS.items()
                   if table.loc[name,f"CV_{metric}"] < table.loc[[CURRENT,START],f"CV_{metric}"].max()-limit]
        if table.loc[name,"Composite"] < table.loc[[CURRENT,START],"Composite"].max()-COMPOSITE_TOLERANCE:
            reasons.append("composite")
        if stable < 4:
            reasons.append("fold stability")
        table.loc[name,"Comparable"] = not reasons
        table.loc[name,"Stable_folds"] = stable
        table.loc[name,"Reason"] = ", ".join(reasons) or "Pass"
    table["Target_met"] = table.Absolute_F1_gap.le(TARGET_GAP) & table.Comparable.eq(True)
    return table


def search(start, matrices, y, folds, references, old_keys, out):
    pieces = [references.assign(Evidence="Archived five-fold results")]
    settings = {}
    for number, values in enumerate(LEVELS,1):
        name = f"Focused {number}"
        params = dict(zip(PARAMETERS,values))
        estimator = clone(start).set_params(**params)
        assert configuration_key(estimator.get_params()) not in old_keys
        settings[name] = params
        pieces.append(score_folds(estimator,matrices,y,folds,name).assign(Evidence="New grouped fit"))
        scores = pd.concat(pieces,ignore_index=True)
        comparison = compare(scores)
        if comparison.loc[name,"Target_met"]:
            break
    eligible = comparison[comparison.Comparable.eq(True)]
    chosen = eligible.sort_values(["Absolute_F1_gap","Composite"],ascending=[True,False]).index[0]
    scores.to_csv(out/"fold_metrics.csv",index=False)
    comparison.to_csv(out/"comparison.csv")
    (out/"tested_configurations.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    return chosen,settings,comparison,scores

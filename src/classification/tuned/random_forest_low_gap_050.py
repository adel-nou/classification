"""Assess practical limits on all five train–CV gaps."""
import pandas as pd

from ..evaluation.grouped_experiments import summarize

MEASURES = ["Accuracy","F1","ROC_AUC","Precision","Recall"]
TARGET = .01
CEILING = .02
# Allow a modest predictive trade-off, while guarding more strongly against lost discrimination.
LOSS_LIMIT = {"Accuracy":.03,"F1":.045,"ROC_AUC":.025,"Precision":.045,"Recall":.085}
RANK = ["F1","ROC_AUC","Precision","Recall"]
TRIALS = [
    (12,3,16,.000160),
    (11,3,18,.000150),
    (10,3,18,.000150),
    (12,5,22,.000190),
    (11,5,22,.000170),
    (10,5,24,.000180),
]
PARAMETERS = ["max_depth","min_samples_leaf","min_samples_split","ccp_alpha"]
CURRENT = "Current weighted"


def rank(scores):
    table = summarize(scores)
    old = table.loc[CURRENT]
    table["Max_abs_gap"] = table[[f"Gap_{metric}" for metric in MEASURES]].abs().max(axis=1)
    gaps = table["Max_abs_gap"]
    table["CV_score"] = table[[f"CV_{metric}" for metric in RANK]].mean(axis=1)
    for name,row in table.iterrows():
        losses = [metric for metric,limit in LOSS_LIMIT.items() if row[f"CV_{metric}"] < old[f"CV_{metric}"]-limit]
        table.loc[name,"Performance_pass"] = not losses
        table.loc[name,"Performance_notes"] = ", ".join(losses) or "Pass"
    table["Acceptable"] = gaps.le(CEILING) & table.Performance_pass.eq(True)
    table["Target"] = gaps.le(TARGET) & table.Performance_pass.eq(True)
    return table.sort_values(["Target","Acceptable","CV_score","Max_abs_gap"],
                             ascending=[False,False,False,True])

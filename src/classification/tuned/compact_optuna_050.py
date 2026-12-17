"""Six-trial Optuna comparison on the frozen compact Random Forest inputs."""
import json

import optuna
import pandas as pd
from sklearn.base import clone

from ..evaluation.grouped_experiments import RANK_METRICS, held_folds, summarize
from .compact_regularization import LIMITS, score_folds


BUDGET = 6
DEPTHS = [18, 21, 24]
LEAVES = [1, 2, 3]
SPLITS = [5, 7, 10, 12]
ALPHA = (.000025, .00009)
MIN_GAIN = .0005
MIN_GAP_REDUCTION = .010
FOLD_LOSS = .010
PRUNE_LOSS = -.008
GAP_WEIGHT = .02
REFERENCE = "Trial 0"


def configuration_key(params):
    return tuple(params[key] for key in ("max_depth","min_samples_leaf","min_samples_split","ccp_alpha"))


def objective_score(scores):
    table = summarize(scores).iloc[0]
    return table[[f"CV_{metric}" for metric in RANK_METRICS]].mean() - GAP_WEIGHT * table.Gap_F1


def compare(scores, reference):
    table = summarize(scores).iloc[0]
    old = summarize(reference).iloc[0]
    columns = [f"CV_{metric}" for metric in RANK_METRICS]
    gain = float((table[columns] - old[columns]).mean())
    reduction = float(old.Gap_F1 - table.Gap_F1)
    held = held_folds(scores,scores.Model.iloc[0])[RANK_METRICS].mean(axis=1)
    old_held = held_folds(reference,REFERENCE)[RANK_METRICS].mean(axis=1)
    stable = int((held-old_held >= -FOLD_LOSS).sum())
    reasons = [metric for metric, limit in LIMITS.items() if table[f"CV_{metric}"] < old[f"CV_{metric}"]-limit]
    if gain < MIN_GAIN:
        reasons.append("composite gain")
    if reduction < MIN_GAP_REDUCTION:
        reasons.append("F1 gap reduction")
    if stable < 4:
        reasons.append("paired fold stability")
    return dict(table.to_dict(),Composite=float(table[columns].mean()),Composite_gain=gain,
                F1_gap_reduction=reduction,Stable_folds=stable,Eligible=not reasons,
                Reason=", ".join(reasons) or "Pass")


def search(forest, matrices, y, folds, archived, old_settings, out):
    """Reuse the exact current configuration, then score at most five new ones."""
    reference = archived.assign(Model=REFERENCE)
    assert set(reference.Fold)==set(range(1,6)) and len(reference)==10
    assert reference.Threshold.eq(.50).all()
    base = forest.get_params()
    prior_keys = {configuration_key(params) for params in old_settings}
    prior_keys.add(configuration_key(base))
    rows, comparisons, candidates = [reference.assign(Evidence="Archived exact match")], [], {}
    study = optuna.create_study(study_name="compact_rf_optuna_050",direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=3),
        pruner=optuna.pruners.ThresholdPruner(lower=PRUNE_LOSS,n_warmup_steps=2),
        storage="sqlite:///"+(out/"study.sqlite3").as_posix())

    def objective(trial):
        name = f"Trial {trial.number}"
        if trial.number == 0:
            params = {key:base[key] for key in ("max_depth","min_samples_leaf","min_samples_split","ccp_alpha")}
            trial.set_user_attr("configuration",params)
            trial.set_user_attr("evidence","Archived exact match")
            scores = reference
        else:
            params = dict(max_depth=trial.suggest_categorical("max_depth",DEPTHS),
                          min_samples_leaf=trial.suggest_categorical("min_samples_leaf",LEAVES),
                          min_samples_split=trial.suggest_categorical("min_samples_split",SPLITS),
                          ccp_alpha=trial.suggest_float("ccp_alpha",*ALPHA))
            trial.set_user_attr("configuration",params)
            key = configuration_key(params)
            if key in prior_keys:
                trial.set_user_attr("pruning_reason","Configuration already evaluated")
                raise optuna.TrialPruned()
            prior_keys.add(key)
            estimator = clone(forest).set_params(**params)
            scored = []
            for number,(fold,matrix) in enumerate(zip(folds,matrices),1):
                part = score_folds(estimator,[matrix],y,[fold],name).assign(Fold=number)
                rows.append(part.assign(Evidence="New grouped fit"))
                scored.append(part)
                scores = pd.concat(scored,ignore_index=True)
                paired_value = float(objective_score(scores)-objective_score(reference[reference.Fold.le(number)]))
                trial.report(paired_value,step=number)
                if number < len(folds) and trial.should_prune():
                    trial.set_user_attr("pruning_reason","Paired score fell more than 0.008 below reference")
                    trial.set_user_attr("completed_folds",number)
                    raise optuna.TrialPruned()
        result = compare(scores,reference)
        comparisons.append(dict(Trial=trial.number,Parameters=json.dumps(params),**result))
        candidates[trial.number] = params
        trial.set_user_attr("eligible",result["Eligible"])
        trial.set_user_attr("reason",result["Reason"])
        trial.set_user_attr("completed_folds",len(folds))
        return float(objective_score(scores))

    study.optimize(objective,n_trials=BUDGET)
    assert len(study.trials)==BUDGET
    summary = pd.DataFrame(comparisons).set_index("Trial")
    eligible = summary[summary.Eligible].sort_values(["Composite","F1_gap_reduction"],ascending=False)
    selected = int(eligible.index[0]) if not eligible.empty else 0
    summary.to_csv(out/"comparison.csv")
    detailed = pd.concat(rows,ignore_index=True)
    detailed.to_csv(out/"fold_metrics.csv",index=False)
    study.trials_dataframe().to_csv(out/"trials.csv",index=False)
    return selected,candidates[selected],summary,detailed,study

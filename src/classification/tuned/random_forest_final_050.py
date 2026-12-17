"""Train, evaluate, or demonstrate the frozen compact Random Forest."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay
from sklearn.pipeline import Pipeline

from ..evaluation.grouped_experiments import evaluate, summarize
from ..evaluation.saved_models import load_artifact, save_random_forest
from ..predict import predict_cancellations
from ..preprocessing.input_validation import reject
from ..preprocessing.logistic_booking_validation import validate_booking_rows
from ..preprocessing.preprocessing import build_preprocessor


NAME = "Random Forest Final 050"
BASELINE_NAME = "Random Forest Original Baseline 050"
THRESHOLD = .50
FOCUSED_1 = dict(max_depth=12,min_samples_leaf=3,min_samples_split=16,ccp_alpha=.00016)


def write_json(path, value):
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2)


def verify_data(path, lock):
    if sha256(path.read_bytes()).hexdigest() != lock["data_sha256"]:
        raise ValueError("Use the exact team H2_clean.csv recorded in the lock.")
    if lock["threshold"] != THRESHOLD:
        raise ValueError("The frozen cutoff must be 0.50.")
    if lock.get("selected") == "Focused 1":
        params = lock["parameters"]
        if any(params.get(key) != value for key,value in FOCUSED_1.items()):
            raise ValueError("The lock does not match the selected Focused 1 configuration.")


def fit_locked(data, roster, lock, run):
    """Fit the one frozen model using the original development training roster."""
    verify_data(data,lock)
    indices = pd.read_csv(roster).row_index
    assert len(indices)==37130 and indices.is_unique
    frame = pd.read_csv(data).loc[indices]
    X,y = frame[lock["features"]],frame.IsCanceled
    params = lock["parameters"].copy()
    params["class_weight"] = {int(label):weight for label,weight in params["class_weight"].items()}
    assert params["class_weight"]=={0:1,1:1.15} and params["random_state"]==42
    pre = build_preprocessor(X).set_params(numeric__scaler="passthrough")
    pipeline = Pipeline([("preprocessor",pre),("model",RandomForestClassifier(**params))])
    start = perf_counter()
    pipeline.fit(X,y)
    elapsed = perf_counter()-start
    (run/"models").mkdir(parents=True,exist_ok=True)
    path = save_random_forest(run,NAME,pipeline,lock["features"],THRESHOLD)
    return path,elapsed,pipeline


def validated_predict(rows, artifact_dir, model_name=NAME):
    """Validate RF booking fields before calling the team's shared predictor."""
    if model_name not in {NAME, BASELINE_NAME}:
        raise ValueError(f"Unsupported Random Forest model: {model_name!r}.")
    filename = model_name.lower().replace(" ", "_") + ".joblib"
    artifact = load_artifact(Path(artifact_dir)/filename)
    if artifact["threshold"] != THRESHOLD:
        raise ValueError("The saved Random Forest cutoff must be 0.50.")
    fields = artifact["feature_names"]
    prepared = validate_booking_rows(rows,fields).copy()
    week = prepared.ArrivalDateWeekNumber
    valid = week.map(lambda value: isinstance(value,(int,float,np.integer,np.floating))
                     and not isinstance(value,(bool,np.bool_))
                     and np.isfinite(value) and value==int(value) and 1<=value<=53)
    reject(prepared,week.notna() & ~valid,"ArrivalDateWeekNumber must be an integer from 1 to 53 or null.")
    prepared["ArrivalDateWeekNumber"] = pd.to_numeric(week)
    for field in ("Meal","DistributionChannel"):
        column = prepared[field]
        okay = column.map(lambda value: isinstance(value,str) and bool(value.strip()))
        reject(prepared,column.notna() & ~okay,f"{field} must be non-empty text or null.")
    if "IsRepeatedGuest" in prepared:
        repeated = prepared["IsRepeatedGuest"]
        reject(prepared,repeated.notna() & ~repeated.isin([0,1]),
               "IsRepeatedGuest must be 0, 1 or null.")
    result = predict_cancellations(prepared,model_name,artifact_dir)
    assert result["threshold"]==THRESHOLD
    return result


def verify_prediction(rows, artifact_dir):
    direct = predict_cancellations(rows,NAME,artifact_dir)
    checked = validated_predict(rows[rows.columns[::-1]],artifact_dir)
    np.testing.assert_allclose(direct["probability_cancel"],checked["probability_cancel"],rtol=0,atol=1e-12)
    np.testing.assert_array_equal(direct["predicted_is_canceled"],checked["predicted_is_canceled"])
    for field,value in [("LeadTime",-1),("StaysInWeekNights",-1),("ArrivalDateMonth","Smarch"),
                        ("ArrivalDateWeekNumber",54),("Meal",123),("LeadTime",np.inf)]:
        invalid = rows.iloc[:1].copy().astype(object)
        invalid[field] = value
        try:
            validated_predict(invalid,artifact_dir)
        except ValueError as error:
            assert field in str(error)
        else:
            raise AssertionError(f"Invalid {field} was accepted")
    try:
        validated_predict(rows.drop(columns="LeadTime"),artifact_dir)
    except ValueError as error:
        assert "LeadTime" in str(error)
    else:
        raise AssertionError("Missing LeadTime was accepted")
    supported = rows.iloc[:1].copy().astype(object)
    supported["Meal"] = "__unseen_meal__"
    supported["LeadTime"] = np.nan
    assert np.isfinite(validated_predict(supported,artifact_dir)["probability_cancel"]).all()
    return "PASS"


def measure(label, partition, artifact, rows):
    model = artifact["model"]
    X,y = rows[artifact["feature_names"]],rows.IsCanceled
    assert artifact["threshold"]==THRESHOLD
    probability = model.predict_proba(X)[:,list(model.classes_).index(1)]
    return dict(Model=label,Partition=partition,Rows=len(rows),**evaluate(y,probability)),probability


def cv_comparison(records):
    summary = summarize(records)
    more = records.groupby(["Model","Partition"]).Brier.mean().unstack()
    summary["Train_Brier"] = more["Train fitted"]
    summary["CV_Brier"] = more["CV held-out"]
    summary["Gap_Brier"] = summary.Train_Brier-summary.CV_Brier
    summary["Mean_forest_fold_seconds"] = records[records.Partition.eq("CV held-out")].groupby("Model").Forest_fit_seconds.mean()
    return summary


def importance(artifact, validation, output):
    model,fields = artifact["model"],artifact["feature_names"]
    values = permutation_importance(model,validation[fields],validation.IsCanceled,
        scoring="average_precision",n_repeats=5,random_state=42)
    encoded = model["preprocessor"].get_feature_names_out()
    totals = dict.fromkeys(fields,0.)
    for name, value in zip(encoded,model["model"].feature_importances_):
        feature = name.split("__",1)[1]
        source = next(field for field in sorted(fields,key=len,reverse=True)
                      if feature==field or feature.startswith(field+"_"))
        totals[source] += value
    result = pd.DataFrame(dict(Feature=fields,MDI=[totals[f] for f in fields],
        Permutation_AP=values.importances_mean,Permutation_SD=values.importances_std))
    result = result.sort_values("Permutation_AP",ascending=False)
    result.to_csv(output/"feature_importance.csv",index=False)
    ax = result.iloc[::-1].plot.barh(x="Feature",y="Permutation_AP",xerr="Permutation_SD",
                                     legend=False,figsize=(8,6))
    ax.set_xlabel("Historical validation AP decrease after permutation")
    ax.figure.savefig(output/"feature_importance.png",dpi=150,bbox_inches="tight")
    plt.close(ax.figure)
    return result


def evaluate_models(artifacts, partitions, out):
    rows = []
    for partition, bookings in partitions.items():
        figure, axes = plt.subplots(1,2,figsize=(12,5))
        matrices, plots = plt.subplots(1,len(artifacts),figsize=(4*len(artifacts),4),squeeze=False)
        for ax,(name,artifact) in zip(plots[0],artifacts.items()):
            row,p = measure(name,partition,artifact,bookings)
            rows.append(row)
            RocCurveDisplay.from_predictions(bookings.IsCanceled,p,name=name,ax=axes[0])
            PrecisionRecallDisplay.from_predictions(bookings.IsCanceled,p,name=name,ax=axes[1])
            counts = np.array(row["Confusion_Matrix_TN_FP_FN_TP"]).reshape(2,2)
            ConfusionMatrixDisplay(counts).plot(ax=ax,colorbar=False)
            ax.set_title(name)
        slug = "validation" if partition=="Validation" else "historical_holdout"
        figure.savefig(out/f"{slug}_roc_pr.png",dpi=150,bbox_inches="tight")
        matrices.savefig(out/f"{slug}_confusion.png",dpi=140,bbox_inches="tight")
        plt.close(figure)
        plt.close(matrices)
    result = pd.DataFrame(rows)
    result[["TN","FP","FN","TP"]] = result.Confusion_Matrix_TN_FP_FN_TP.tolist()
    result.to_csv(out/"evaluation_metrics.csv",index=False)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode",required=True)
    train = modes.add_parser("train",help="Fit the locked pipeline with no tuning.")
    for key in ("data","roster","lock","run"):
        train.add_argument(f"--{key}",required=True,type=Path)
    demo = modes.add_parser("demo",help="Validate and score a booking JSON.")
    for key in ("booking","artifact-dir"):
        demo.add_argument(f"--{key}",required=True,type=Path)
    demo.add_argument("--model",default=NAME,choices=[NAME,BASELINE_NAME])
    check = modes.add_parser("evaluate",help="Score the frozen model with the team CSV and saved roster.")
    for key in ("data","lock","roster","artifact-dir"):
        check.add_argument(f"--{key}",required=True,type=Path)
    args = parser.parse_args()
    if args.mode=="train":
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        path,elapsed,_ = fit_locked(args.data,args.roster,lock,args.run)
        print(f"{path} | pipeline fit seconds: {elapsed:.3f}")
    elif args.mode=="demo":
        result = validated_predict(pd.DataFrame([json.loads(args.booking.read_text(encoding="utf-8"))]),
                                   args.artifact_dir, args.model)
        print(json.dumps({key:value.tolist() if isinstance(value,np.ndarray) else value
                          for key,value in result.items()},indent=2))
    else:
        lock = json.loads(args.lock.read_text(encoding="utf-8"))
        verify_data(args.data,lock)
        dataset = pd.read_csv(args.data)
        roster = pd.read_csv(args.roster)
        artifact = load_artifact(args.artifact_dir/"random_forest_final_050.joblib")
        assert artifact["feature_names"]==lock["features"]
        rows = [measure(NAME,label,artifact,dataset.loc[part.Row])[0]
                for label,part in roster.groupby("Partition",sort=False)]
        print(pd.DataFrame(rows).to_json(orient="records"))


if __name__ == "__main__":
    main()

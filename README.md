# Final Random Forest — Focused 1 at threshold 0.50

Extract to a short path on Windows and start from the extracted root.
Use Python 3.14 and install the pinned dependencies.

    python -m pip install -r src/classification/requirements.txt

The team H2_clean.csv is supplied separately. The submission omits joblib model files.
To reproduce the frozen fit with no search, use a fresh destination:

    python -m src.classification.tuned.random_forest_final_050 train --data "path/to/H2_clean.csv" --roster outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/development_folds.csv --lock outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/locked_configuration.json --run fresh_rf_run

For a live demo, pass the separately supplied models directory. Keep its parent
model_metadata.json next to models/. A freshly fitted artifact also works.

    python -m src.classification.tuned.random_forest_final_050 demo --booking src/classification/evaluation/examples/random_forest_final_booking.json --artifact-dir "path/to/run/models"
    python -m src.classification.tuned.random_forest_final_050 evaluate --data "path/to/H2_clean.csv" --lock outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/locked_configuration.json --roster outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/evaluation_rows.csv --artifact-dir "path/to/run/models"

The wrapper validates RF booking input and delegates to the shared predict_cancellations
function. Keep the team's config.py and run_all.py on integration and pass the explicit
artifact directory to avoid changing the team default. The cutoff is fixed at 0.50.
Past validation and H2 scores are retrospective. See the evidence ZIP for the complete
notebook and previous experiments.

## Full Train–Validation–Test verification

The full partition scores and the five absolute Train–Validation gaps are in
outputs/classification_optuna_20261217_003545_707219/random_forest/final_050. All five gaps are strictly below 0.02. The H2 scores are historical.
To reproduce the comparison without fitting, use the original team CSV plus
the verified Joblib from the separate Integration Artifacts ZIP:

    python -m src.classification.evaluation.focused_full_comparison_050 --data "path/to/H2_clean.csv" --development-roster outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/development_folds.csv --evaluation-roster outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/evaluation_rows.csv --lock outputs/classification_optuna_20261217_003545_707219/random_forest/final_050/locked_configuration.json --model "path/to/models/random_forest_final_050.joblib"


## Team integration and the archived baseline

Keep the team config.py, predict.py, baseline_models/common.py, and run_all.py when
integrating. The Submission ZIP is an isolated runnable copy. It has no run_all.py
replacement and its copied config.py is for standalone use. Install only new
model-specific modules when integrating into an existing checkout. Use the team's
unchanged predict_cancellations(rows, model_name=None, artifact_dir=None) and
point artifact_dir at the separate Integration ZIP's models directory.
Focused 1 is the default within that explicit directory. The integration metadata
does not override the default model of the shared project.

Use the official baseline name with the separate Integration ZIP:

    python -m src.classification.tuned.random_forest_final_050 demo --model "Random Forest Original Baseline 050" --booking src/classification/evaluation/examples/random_forest_baseline_booking.json --artifact-dir "path/to/integration/models"

Both artifacts retain threshold 0.50. Historical notebooks and their source
dependencies are included for reproducibility, and original experimental notebooks
may also require earlier project artifacts. The Experiment Evidence requirements
include SHAP for historical feature-importance cells. Frozen prediction and
verification do not require SHAP or any new training.

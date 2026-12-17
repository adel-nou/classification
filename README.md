# Logistic Regression submission at 0.50

Extract to a short path on Windows and run from the extracted root. Use Python 3.14.

    python -m pip install -r src/classification/requirements.txt
    python -m src.classification.run_all --data "path/to/H2_clean.csv" --artifact-dir outputs/classification_optuna_20261216_230700_316973/models
    python -m src.classification.predict src/classification/evaluation/examples/logistic_classification_booking.json --artifact-dir outputs/classification_optuna_20261216_230700_316973/models

The team CSV is provided separately. Its exact content is verified against the stored SHA-256 and the saved row roster is used for evaluation. Model scoring is read-only.

The default in this explicit artifact directory is Logistic Regression Final 050. Pass --model "Logistic Regression Baseline 050" for the unweighted reference. Both use threshold 0.50. The standard API is predict_cancellations(rows, model_name=None, artifact_dir=None). Pass the explicit artifact directory in the team project to preserve the team's default. The wrapper run_all.py in this archive evaluates Logistic Regression only. For integration keep the team's existing run_all.py and use the evaluation module and explicit model directory.

Both historical evaluation partitions have been seen before. TotalOfSpecialRequests is assumed known at booking time. The evidence ZIP contains the grouped CV results and decision history.

## Notebooks and optional training

Install Notebook dependencies with python -m pip install -r requirements-notebooks.txt.
Open the baseline and feature engineering notebooks from VS Code with a kernel rooted
at the extracted repository. Set LR050_TEAM_CSV or put H2_clean.csv in notebooks/data.
The notebooks verify the frozen pipelines and replay the archived grouped scores without fitting.

The following commands explicitly fit a new copy of the already selected configuration on the
37,130 development rows. They do not run any tuning or overwrite an existing output.

    python -m src.classification.tuned.train_logistic_locked_050 --data "path/to/H2_clean.csv" --support outputs/classification_optuna_20261216_230700_316973/logistic_regression --variant baseline --output fresh_baseline.joblib
    python -m src.classification.tuned.train_logistic_locked_050 --data "path/to/H2_clean.csv" --support outputs/classification_optuna_20261216_230700_316973/logistic_regression --variant final --output fresh_final.joblib

Keep the team config.py and run_all.py during integration. The config and wrapper here
are distribution copies. Use this artifact directory explicitly when invoking the team API.

"""Run settings and paths for the modular classification project."""

from datetime import datetime
from functools import lru_cache
from pathlib import Path

RANDOM_STATE = 42
TARGET = "IsCanceled"
N_SPLITS = 3
N_TRIALS = 6
MIN_CANCEL_RECALL = 0.65
DECISION_THRESHOLD = 0.50
MIN_GROUP_SIZE = 30
RUN_OPTUNA_SEARCH = True
RUN_MLP = True
RUN_STACKING = True
RUN_PCA_LDA = True
RUN_PERMUTATION_IMPORTANCE = True
RUN_TEMPORAL_CHECK = True
PREVIOUSLY_EVALUATED_TEST_SET = True
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_ROOT = PROJECT_ROOT / "outputs"

# Logistic Regression reproduction uses the five original development folds.
# N_SPLITS and DECISION_THRESHOLD above still configure the shared workflow.
LR_RF_CV_SPLITS = 5
LR_THRESHOLD = DECISION_THRESHOLD
RF_THRESHOLD = 0.50
IMPORTED_RUN = OUTPUTS_ROOT / "classification_optuna_20261216_lr_rf_import"


def find_data_path():
    path = PROJECT_ROOT / "notebooks" / "data" / "H2_clean.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned classification dataset not found: {path}")
    return path


@lru_cache(maxsize=1)
def get_output_dir():
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_dir = OUTPUTS_ROOT / f"classification_optuna_{run_id}"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "models").mkdir()
    print("Run outputs:", output_dir.resolve())
    return output_dir

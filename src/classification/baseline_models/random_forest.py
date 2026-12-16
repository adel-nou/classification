"""Untuned Random Forest reference pipeline."""

from sklearn.ensemble import RandomForestClassifier

from ..config import RANDOM_STATE
from .common import report, train_baseline

NAME = "Random Forest"
SCALE_ENCODED = False


def make_model():
    return RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    min_samples_split=10,
    min_samples_leaf=5,
    max_features="sqrt",
    random_state=RANDOM_STATE,
    n_jobs=-1
)


def train():
    return train_baseline(NAME, make_model(), SCALE_ENCODED)


if __name__ == "__main__":
    report(train())

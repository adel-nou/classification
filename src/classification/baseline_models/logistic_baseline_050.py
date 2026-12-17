"""Construct the exact unweighted 15-feature Logistic Regression baseline."""
from sklearn.linear_model import LogisticRegression

from ..preprocessing.preprocessing import build_pipeline


def make_baseline(X):
    estimator = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs",
                                   l1_ratio=0.0, max_iter=3000, random_state=42)
    return build_pipeline(estimator, X, scale_encoded=True)

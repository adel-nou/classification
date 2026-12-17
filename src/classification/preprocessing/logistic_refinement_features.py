"""Group-aware feature representations and probability calibration for Logistic Regression."""
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import SplineTransformer

from .logistic_inputs import split


HIGH_CARDINALITY = ("Agent", "Company", "Country")


class RefinedFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, modes, spline, encoding, smoothing=25):
        self.modes = modes
        self.spline = spline
        self.encoding = encoding
        self.smoothing = smoothing

    @staticmethod
    def category(column):
        return column.astype("string").fillna("__missing__")

    def target_maps(self, X, y):
        prior = float(np.mean(y))
        maps = {}
        for name in self.target_columns_:
            stats = pd.Series(y).groupby(self.category(X[name]).to_numpy()).agg(["sum", "count"])
            maps[name] = (stats["sum"] + self.smoothing * prior) / (stats["count"] + self.smoothing)
        return prior, maps

    def fit(self, X, y=None):
        self.splines_ = {}
        n_knots, degree, strategy = self.spline
        for name, mode in self.modes:
            if "spline" not in mode:
                continue
            column = X[name].astype(float)
            median = column.median()
            values = column.fillna(median).to_numpy().reshape(-1, 1)
            knots = strategy
            if strategy == "quantile":
                knots = np.unique(np.quantile(values, np.linspace(0, 1, n_knots)))[:, None]
            if np.ptp(values) == 0:
                self.splines_[name] = None
            else:
                self.splines_[name] = (
                    median, SplineTransformer(n_knots=n_knots, degree=degree, knots=knots,
                                              extrapolation="constant", include_bias=False).fit(values),
                )
        cats = X.select_dtypes(exclude=np.number).columns
        self.target_columns_ = (
            tuple(cats) if self.encoding == "target" else
            tuple(name for name in HIGH_CARDINALITY if name in cats) if self.encoding == "hybrid"
            else ()
        )
        self.prior_, self.maps_ = self.target_maps(X, y) if self.target_columns_ else (None, {})
        return self

    def representation(self, X, prior, maps):
        values = {}
        modes = dict(self.modes)
        for name in X:
            column = X[name]
            mode = modes.get(name, "original")
            if name in maps:
                values[name] = self.category(column).map(maps[name]).fillna(prior).astype(float)
                continue
            if mode == "original" or "raw" in mode:
                values[name] = column
            if "log" in mode:
                values[f"log_{name}"] = np.log1p(column.clip(lower=0))
            if "spline" in mode:
                spline = self.splines_[name]
                if spline is None:
                    if name not in values:
                        values[name] = column
                    continue
                median, transform = spline
                block = transform.transform(column.fillna(median).to_numpy().reshape(-1, 1))
                for i in range(block.shape[1]):
                    values[f"{name}_sp_{i}"] = block[:, i]
        return pd.DataFrame(values, index=X.index)

    def fit_transform(self, X, y=None, *, groups=None):
        self.fit(X, y)
        result = self.transform(X)
        if self.target_columns_:
            if groups is None:
                raise ValueError("Grouped cross-fitting is required for supervised encoding.")
            for train, held in split(X, y, np.asarray(groups), 3):
                prior, maps = self.target_maps(X.iloc[train], y[train])
                for name, mapping in maps.items():
                    result.iloc[held, result.columns.get_loc(name)] = (
                        self.category(X.iloc[held][name]).map(mapping).fillna(prior).astype(float)
                    )
        return result

    def transform(self, X):
        return self.representation(X, self.prior_, self.maps_)


class CalibratedPipeline:
    """Frozen fitted pipeline plus its grouped out-of-fold calibration map."""
    def __init__(self, model, calibrator, method):
        self.model = model
        self.calibrator = calibrator
        self.method = method
        self.classes_ = model.classes_

    def predict_proba(self, X):
        positive = apply_calibration(self.calibrator, self.method, self.model.predict_proba(X)[:, 1])
        return np.column_stack((1 - positive, positive))


def log_odds(probability):
    return logit(np.clip(probability, 1e-8, 1 - 1e-8)).reshape(-1, 1)


def fit_calibration(method, probability, truth):
    if method == "sigmoid":
        return LogisticRegression(C=1e6).fit(log_odds(probability), truth)
    return IsotonicRegression(out_of_bounds="clip").fit(probability, truth)


def apply_calibration(calibrator, method, probability):
    if method == "sigmoid":
        return calibrator.predict_proba(log_odds(probability))[:, 1]
    return calibrator.predict(probability)

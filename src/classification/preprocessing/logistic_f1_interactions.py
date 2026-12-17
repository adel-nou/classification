"""Fold-fitted spline interaction bases for prediction-time booking fields."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import SplineTransformer


class SplineInteractions(TransformerMixin, BaseEstimator):
    def __init__(self, pairs=()):
        self.pairs = pairs

    def fit(self, X, y=None):
        self.bases_ = {}
        for field in dict.fromkeys(field for pair in self.pairs for field in pair):
            column = X[field].astype(float)
            median = column.median()
            values = column.fillna(median).to_numpy()[:, None]
            knots = np.unique(np.quantile(values, [0, .5, .9, 1]))[:, None]
            if len(knots) < 2:
                self.bases_[field] = median, None
                continue
            basis = SplineTransformer(degree=1, knots=knots, include_bias=False,
                                      extrapolation="constant").fit(values)
            self.bases_[field] = median, basis
        return self

    def transform(self, X):
        frame = X.copy()
        blocks = {}
        for field, (median, basis) in self.bases_.items():
            values = X[field].fillna(median).to_numpy()[:, None]
            blocks[field] = basis.transform(values) if basis is not None else np.zeros((len(X), 1))
        for first, second in self.pairs:
            products = (blocks[first][:, :, None] * blocks[second][:, None, :]).reshape(len(X), -1)
            for i, values in enumerate(products.T):
                frame[f"interaction_{first}_{second}_{i}"] = values
        return frame

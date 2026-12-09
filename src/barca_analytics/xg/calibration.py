"""Post-hoc calibration: beta calibration (Kull, Silva Filho & Flach 2017) and isotonic regression."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


class BetaCalibrator:
    """Three-parameter beta calibration: logit(q) = a*ln(p) - b*ln(1-p) + c, with a, b >= 0."""

    def fit(self, p, y):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        X = np.column_stack([np.log(p), -np.log(1 - p)])
        lr = LogisticRegression(C=1e6, max_iter=2000).fit(X, y)
        a, b = lr.coef_[0]
        if a < 0 or b < 0:  # fall back to the 2-parameter (logistic on logit) version, as in the paper
            Z = (np.log(p) - np.log(1 - p)).reshape(-1, 1)
            lr2 = LogisticRegression(C=1e6, max_iter=2000).fit(Z, y)
            a = b = float(lr2.coef_[0, 0])
            self.c = float(lr2.intercept_[0])
        else:
            self.c = float(lr.intercept_[0])
        self.a, self.b = float(a), float(b)
        return self

    def predict(self, p):
        p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
        z = self.a * np.log(p) - self.b * np.log(1 - p) + self.c
        return 1 / (1 + np.exp(-z))


class IsotonicCalibrator:
    def fit(self, p, y):
        self.iso = IsotonicRegression(y_min=EPS, y_max=1 - EPS, out_of_bounds="clip").fit(p, y)
        return self

    def predict(self, p):
        return self.iso.predict(p)

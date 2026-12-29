"""
Baseline models for astronomical classification.
Implements Logistic Regression with proper feature scaling, regularization,
and class weighting to handle astronomical sample imbalance.
"""

import logging
from typing import Dict, Any, Optional
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

logger = logging.getLogger(__name__)


class AstronomicalLogisticRegression:
    """
    Standardized multinomial Logistic Regression classifier for astronomical tabular features.
    """

    def __init__(
        self,
        C: float = 1.0,
        max_iter: int = 1000,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42
    ):
        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(
                C=self.C,
                max_iter=self.max_iter,
                class_weight=self.class_weight,
                random_state=self.random_state,
                solver="lbfgs"
            ))
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AstronomicalLogisticRegression":
        logger.info("Fitting Astronomical Logistic Regression baseline...")
        self.pipeline.fit(X, y)
        logger.info("Logistic Regression training complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipeline.predict_proba(X)

    @property
    def classes_(self) -> np.ndarray:
        return self.pipeline.named_steps["classifier"].classes_

    def save(self, filepath: str):
        joblib.dump(self.pipeline, filepath)
        logger.info(f"Saved Logistic Regression model to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "AstronomicalLogisticRegression":
        instance = cls()
        instance.pipeline = joblib.load(filepath)
        return instance

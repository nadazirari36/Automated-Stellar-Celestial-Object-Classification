"""
Random Forest classification module for astronomical observations.
Provides ensemble learning, out-of-bag validation, and feature importance analysis.
"""

import logging
from typing import Dict, Any, Optional, List
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

logger = logging.getLogger(__name__)


class AstronomicalRandomForest:
    """
    Tuned Random Forest classifier for astronomical survey observations.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: Optional[int] = 20,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        class_weight: Optional[str] = "balanced",
        n_jobs: int = -1,
        random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
            oob_score=True
        )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AstronomicalRandomForest":
        logger.info(f"Fitting Random Forest with {self.n_estimators} trees...")
        self.model.fit(X, y)
        logger.info(f"Random Forest fit complete. OOB Score: {self.model.oob_score_:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.feature_importances_

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_

    def save(self, filepath: str):
        joblib.dump(self.model, filepath)
        logger.info(f"Saved Random Forest model to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "AstronomicalRandomForest":
        instance = cls()
        instance.model = joblib.load(filepath)
        return instance

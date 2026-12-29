"""
Gradient Boosting classifier for astronomical tabular features.
Uses LightGBM (with HistGradientBoosting fallback) for state-of-the-art tree boosting.
"""

import logging
from typing import Dict, Any, Optional
import numpy as np
import joblib

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False

from sklearn.ensemble import HistGradientBoostingClassifier

logger = logging.getLogger(__name__)


class AstronomicalGradientBoosting:
    """
    Gradient Boosting classifier optimized for astronomical surveys.
    """

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.08,
        num_leaves: int = 31,
        class_weight: Optional[str] = "balanced",
        random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self.class_weight = class_weight
        self.random_state = random_state

        if HAS_LIGHTGBM:
            self.model = lgb.LGBMClassifier(
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                class_weight=self.class_weight,
                random_state=self.random_state,
                n_jobs=-1,
                verbosity=-1
            )
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=self.n_estimators,
                learning_rate=self.learning_rate,
                class_weight=self.class_weight,
                random_state=self.random_state
            )

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AstronomicalGradientBoosting":
        logger.info(f"Fitting Gradient Boosting ({'LightGBM' if HAS_LIGHTGBM else 'HistGradientBoosting'})...")
        self.model.fit(X, y)
        logger.info("Gradient Boosting fit complete.")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    @property
    def feature_importances_(self) -> Optional[np.ndarray]:
        if hasattr(self.model, "feature_importances_"):
            return self.model.feature_importances_
        return None

    @property
    def classes_(self) -> np.ndarray:
        return self.model.classes_

    def save(self, filepath: str):
        joblib.dump(self.model, filepath)
        logger.info(f"Saved Gradient Boosting model to {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "AstronomicalGradientBoosting":
        instance = cls()
        instance.model = joblib.load(filepath)
        return instance

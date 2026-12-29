"""
Rare astronomical object discovery and unsupervised anomaly detection module.
Implements Isolation Forest, Gaussian Mixture Models, and PCA for identifying
out-of-distribution celestial objects, rare spectral types, and potential misclassifications.
"""

import logging
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class AstronomicalAnomalyDetector:
    """
    Identifies rare and anomalous astronomical objects using unsupervised machine learning.
    """

    def __init__(
        self,
        contamination: float = 0.02,  # Expected proportion of rare/anomalous objects (2%)
        n_components_pca: int = 4,
        random_state: int = 42
    ):
        self.contamination = contamination
        self.n_components_pca = n_components_pca
        self.random_state = random_state

        self.scaler = StandardScaler()
        self.pca = PCA(n_components=self.n_components_pca, random_state=self.random_state)
        self.iso_forest = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1
        )
        self.gmm = GaussianMixture(
            n_components=5,
            covariance_type="full",
            random_state=self.random_state
        )

    def fit_transform(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Fit anomaly detection models and transform data into latent PCA space.

        Returns:
        - anomaly_flags: -1 for anomalies / rare objects, 1 for inliers
        - anomaly_scores: Float anomaly score (lower is more anomalous)
        - pca_embeddings: Low-dimensional PCA projection
        """
        logger.info(f"Fitting Anomaly Detection models (contamination={self.contamination:.2%})...")
        X_scaled = self.scaler.fit_transform(X)
        pca_embeddings = self.pca.fit_transform(X_scaled)

        self.iso_forest.fit(X_scaled)
        anomaly_flags = self.iso_forest.predict(X_scaled)
        anomaly_scores = self.iso_forest.decision_function(X_scaled)

        self.gmm.fit(pca_embeddings)
        gmm_clusters = self.gmm.predict(pca_embeddings)

        n_anomalies = int((anomaly_flags == -1).sum())
        logger.info(f"Identified {n_anomalies:,} anomalous objects ({n_anomalies / len(X):.2%}).")
        return anomaly_flags, anomaly_scores, pca_embeddings

    def predict_anomaly(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Inference on new observations: return anomaly flag (-1 = anomalous, 1 = normal)
        and anomaly score.
        """
        X_scaled = self.scaler.transform(X)
        flags = self.iso_forest.predict(X_scaled)
        scores = self.iso_forest.decision_function(X_scaled)
        return flags, scores

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        return self.pca.explained_variance_ratio_

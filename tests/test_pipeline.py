"""
Unit tests for the automated astronomical inference pipeline.
"""

import pytest
import numpy as np
import pandas as pd

from src.models.baselines import AstronomicalLogisticRegression
from src.features.engineering import AstronomicalFeatureEngineer
from src.pipeline import AutomatedStellarClassifierPipeline


def test_pipeline_inference():
    # Synthetic small dataset for pipeline test
    np.random.seed(42)
    N = 60
    X = np.random.randn(N, 5)
    y = np.array(["STAR"] * 20 + ["GALAXY"] * 20 + ["QSO"] * 20)

    model = AstronomicalLogisticRegression(max_iter=100)
    model.fit(X, y)

    pipeline = AutomatedStellarClassifierPipeline(
        classifier=model,
        feature_names=["u", "g", "r", "i", "z"],
        include_redshift=False
    )

    observation = {
        "alpha": 180.0,
        "delta": 25.0,
        "u": 19.5,
        "g": 18.2,
        "r": 17.6,
        "i": 17.2,
        "z": 16.9,
        "redshift": 0.04
    }

    result = pipeline.classify_observation(observation)
    assert "predicted_class" in result
    assert result["predicted_class"] in ["STAR", "GALAXY", "QSO"]
    assert "probabilities" in result
    assert "STAR" in result["probabilities"]
    assert "confidence" in result
    assert "astrophysical_interpretation" in result

"""
Unit tests for astronomical data preprocessing and extinction correction.
"""

import pytest
import numpy as np
import pandas as pd

from src.preprocessing.cleaning import AstronomicalDataCleaner
from src.preprocessing.extinction import (
    ExtinctionCorrector,
    ra_dec_to_galactic,
    estimate_ebv_from_galactic_lat
)
from src.features.engineering import AstronomicalFeatureEngineer


def test_data_cleaner_sentinels():
    df = pd.DataFrame({
        "u": [20.0, -9999.0, 22.0],
        "g": [19.0, 19.5, 21.0],
        "r": [18.0, 18.5, 20.0],
        "i": [17.5, 18.0, 19.5],
        "z": [17.0, 17.5, 19.0],
        "redshift": [0.05, 0.10, 0.45],
        "class": ["GALAXY", "GALAXY", "QSO"]
    })
    cleaner = AstronomicalDataCleaner(drop_sentinels=True)
    cleaned = cleaner.fit_transform(df)
    assert len(cleaned) == 2
    assert -9999.0 not in cleaned["u"].values


def test_extinction_corrector():
    df = pd.DataFrame({
        "alpha": [150.0, 210.0],
        "delta": [2.0, 35.0],
        "u": [20.0, 21.0],
        "g": [19.0, 20.0],
        "r": [18.0, 19.0],
        "i": [17.5, 18.5],
        "z": [17.0, 18.0]
    })
    corrector = ExtinctionCorrector(survey="sdss")
    corrected = corrector.correct_photometry(df)
    assert "E_BV" in corrected.columns
    assert "u_dered" in corrected.columns
    # Dereddened magnitude should be brighter (smaller numerical value) than observed
    assert (corrected["u_dered"] < corrected["u"]).all()


def test_feature_engineer():
    df = pd.DataFrame({
        "u": [20.0], "g": [19.0], "r": [18.0], "i": [17.5], "z": [17.0],
        "redshift": [0.05]
    })
    fe = AstronomicalFeatureEngineer(include_redshift=True)
    df_feat, names = fe.fit_transform(df)
    assert "u_g" in names
    assert "g_r" in names
    assert "redshift" in names
    assert df_feat["u_g"].iloc[0] == pytest.approx(1.0)
    assert df_feat["g_r"].iloc[0] == pytest.approx(1.0)

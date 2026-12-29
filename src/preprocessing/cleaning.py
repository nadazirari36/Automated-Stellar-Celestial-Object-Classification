"""
Data cleaning and outlier validation module for astronomical survey data.
"""

import logging
from typing import Tuple, Dict, Any
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AstronomicalDataCleaner:
    """
    Cleans and validates astronomical survey data according to astrophysical standards.
    """

    def __init__(
        self,
        mag_min: float = 5.0,
        mag_max: float = 32.0,
        z_min: float = -0.015,  # Allows for blueshifted Milky Way halo stars / local group
        drop_sentinels: bool = True
    ):
        self.mag_min = mag_min
        self.mag_max = mag_max
        self.z_min = z_min
        self.drop_sentinels = drop_sentinels
        self.cleaning_report: Dict[str, Any] = {}

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Execute full astronomical cleaning pipeline on the raw dataset.
        """
        n_initial = len(df)
        cleaned_df = df.copy()

        # Step 1: Detect and handle sentinel missing values (-9999 in SDSS photometry)
        mag_cols = [c for c in ["u", "g", "r", "i", "z"] if c in cleaned_df.columns]
        sentinel_mask = np.zeros(len(cleaned_df), dtype=bool)
        for col in mag_cols:
            col_sentinel = cleaned_df[col] < -100.0
            sentinel_mask |= col_sentinel
            n_sentinels = int(col_sentinel.sum())
            if n_sentinels > 0:
                logger.warning(f"Detected {n_sentinels} sentinel missing values in column '{col}'.")

        if self.drop_sentinels and sentinel_mask.any():
            cleaned_df = cleaned_df[~sentinel_mask].reset_index(drop=True)
            logger.info(f"Removed {int(sentinel_mask.sum())} rows containing sentinel missing values.")

        # Step 2: Astrophysical range validation
        # Photometric magnitudes outside [5, 32] represent severe detector saturation or noise artifacts
        valid_mag_mask = np.ones(len(cleaned_df), dtype=bool)
        for col in mag_cols:
            valid_mag_mask &= (cleaned_df[col] >= self.mag_min) & (cleaned_df[col] <= self.mag_max)

        # Redshift validation: valid spectroscopic redshifts are > -0.015
        if "redshift" in cleaned_df.columns:
            valid_z_mask = cleaned_df["redshift"] >= self.z_min
        else:
            valid_z_mask = np.ones(len(cleaned_df), dtype=bool)

        valid_total = valid_mag_mask & valid_z_mask
        n_outliers = int((~valid_total).sum())
        if n_outliers > 0:
            logger.info(f"Identified {n_outliers} observations outside physical photometric/redshift bounds.")
            cleaned_df = cleaned_df[valid_total].reset_index(drop=True)

        n_final = len(cleaned_df)
        self.cleaning_report = {
            "initial_observations": n_initial,
            "sentinels_removed": int(sentinel_mask.sum()),
            "physical_outliers_removed": n_outliers,
            "final_observations": n_final,
            "retention_rate": round(n_final / n_initial * 100, 3)
        }
        logger.info(f"Cleaning complete: {n_final:,} of {n_initial:,} rows retained ({self.cleaning_report['retention_rate']}%).")
        return cleaned_df

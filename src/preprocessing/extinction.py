"""
Interstellar extinction correction module.
Applies dust reddening corrections using standard astronomical extinction laws
(Cardelli, Clayton & Mathis 1989; O'Donnell 1994; Fitzpatrick 1999; Schlafly & Finkbeiner 2011).
"""

import logging
from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Standard extinction coefficients R_lambda = A_lambda / E(B-V)
# Source: Schlafly & Finkbeiner (2011), assuming Fitzpatrick (1999) dust law with R_V = 3.1
SDSS_EXTINCTION_COEFFS = {
    "u": 4.239,
    "g": 3.303,
    "r": 2.285,
    "i": 1.698,
    "z": 1.263,
}

# Gaia DR3 extinction coefficients
# Source: Gaia Collaboration / Babusiaux et al. (2018), Casagrande & VandenBerg (2018)
GAIA_EXTINCTION_COEFFS = {
    "G": 2.740,
    "BP": 3.374,
    "RP": 2.035,
}


def estimate_ebv_from_galactic_lat(b_deg: np.ndarray) -> np.ndarray:
    """
    Empirical Galactic extinction estimator based on Galactic latitude |b|.
    In the absence of a local FITS dust map, this models the plane-parallel
    Galactic dust disk: E(B-V) ~ E_pole / sin(|b|), with softening near the plane.
    """
    abs_b_rad = np.radians(np.clip(np.abs(b_deg), 1.0, 90.0))
    # E(B-V) at Galactic poles is ~0.02 mag, scaling toward disk
    ebv = 0.025 / np.sin(abs_b_rad)
    return np.clip(ebv, 0.01, 1.5)


def ra_dec_to_galactic(ra_deg: np.ndarray, dec_deg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform J2000 Equatorial coordinates (RA, Dec) to Galactic coordinates (l, b).
    Uses IAU 1958 standard transformation parameters.
    North Galactic Pole: RA = 192.85948 deg, Dec = 27.12825 deg, l_0 = 32.93192 deg.
    """
    alpha_p = np.radians(192.85948)
    delta_p = np.radians(27.12825)
    l_0 = np.radians(32.93192)

    alpha = np.radians(ra_deg)
    delta = np.radians(dec_deg)

    sin_b = np.sin(delta) * np.sin(delta_p) + np.cos(delta) * np.cos(delta_p) * np.cos(alpha - alpha_p)
    b_rad = np.arcsin(np.clip(sin_b, -1.0, 1.0))

    cos_b = np.cos(b_rad)
    sin_l_diff = (np.cos(delta) * np.sin(alpha - alpha_p)) / np.where(cos_b == 0, 1e-9, cos_b)
    cos_l_diff = (np.cos(delta_p) * np.sin(delta) - np.sin(delta_p) * np.cos(delta) * np.cos(alpha - alpha_p)) / np.where(cos_b == 0, 1e-9, cos_b)

    l_rad = l_0 - np.arctan2(sin_l_diff, cos_l_diff)
    l_deg = np.degrees(l_rad) % 360.0
    b_deg = np.degrees(b_rad)

    return l_deg, b_deg


class ExtinctionCorrector:
    """
    Applies interstellar extinction corrections to photometric bands.
    """

    def __init__(self, survey: str = "sdss"):
        self.survey = survey.lower()
        if self.survey == "sdss":
            self.coeffs = SDSS_EXTINCTION_COEFFS
            self.bands = ["u", "g", "r", "i", "z"]
        elif self.survey == "gaia":
            self.coeffs = GAIA_EXTINCTION_COEFFS
            self.bands = ["G", "BP", "RP"]
        else:
            raise ValueError(f"Unsupported survey: {survey}")

    def correct_photometry(
        self,
        df: pd.DataFrame,
        ra_col: str = "alpha",
        dec_col: str = "delta",
        ebv_col: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Compute interstellar extinction A_lambda and subtract from observed magnitudes:
            m_dereddened = m_observed - A_lambda
        """
        df_corr = df.copy()

        # Compute or extract E(B-V)
        if ebv_col and ebv_col in df_corr.columns:
            ebv = df_corr[ebv_col].values
        else:
            l_deg, b_deg = ra_dec_to_galactic(df_corr[ra_col].values, df_corr[dec_col].values)
            df_corr["galactic_l"] = l_deg
            df_corr["galactic_b"] = b_deg
            ebv = estimate_ebv_from_galactic_lat(b_deg)
            df_corr["E_BV"] = ebv

        # Apply correction to each available band
        for band in self.bands:
            if band in df_corr.columns:
                r_val = self.coeffs[band]
                a_band = r_val * ebv
                df_corr[f"A_{band}"] = a_band
                df_corr[f"{band}_dered"] = df_corr[band] - a_band

        logger.info(f"Applied extinction correction across {len(self.bands)} bands. Mean E(B-V): {np.mean(ebv):.4f} mag.")
        return df_corr

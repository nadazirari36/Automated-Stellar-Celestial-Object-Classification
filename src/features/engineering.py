"""
Feature engineering module for astronomical classification.
Constructs physically motivated photometric, color, flux, and coordinate features.
"""

import logging
from typing import List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AstronomicalFeatureEngineer:
    """
    Computes astrophysically grounded features from photometric, astrometric,
    and spectroscopic measurements.
    """

    def __init__(self, include_redshift: bool = True):
        self.include_redshift = include_redshift
        self.feature_names_: List[str] = []

    def fit_transform(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Generate feature dataframe and return list of engineered feature names.
        """
        df_feat = df.copy()

        # 1. Base photometric bands (using de-reddened if available, else observed)
        u = df_feat["u_dered"] if "u_dered" in df_feat.columns else df_feat["u"]
        g = df_feat["g_dered"] if "g_dered" in df_feat.columns else df_feat["g"]
        r = df_feat["r_dered"] if "r_dered" in df_feat.columns else df_feat["r"]
        i = df_feat["i_dered"] if "i_dered" in df_feat.columns else df_feat["i"]
        z = df_feat["z_dered"] if "z_dered" in df_feat.columns else df_feat["z"]

        # 2. Adjacent color indices (spectral slope proxies)
        df_feat["u_g"] = u - g
        df_feat["g_r"] = g - r
        df_feat["r_i"] = r - i
        df_feat["i_z"] = i - z

        # 3. Non-adjacent color indices (broadband spans)
        df_feat["u_r"] = u - r
        df_feat["g_i"] = g - i
        df_feat["r_z"] = r - z
        df_feat["u_z"] = u - z

        # 4. Color curvatures (second differences across wavelength)
        # Highly sensitive to spectral breaks (e.g. 4000 A break in galaxies, Balmer jump in stars, power-law in QSOs)
        df_feat["color_curve_ugr"] = (u - g) - (g - r)
        df_feat["color_curve_gri"] = (g - r) - (r - i)
        df_feat["color_curve_riz"] = (r - i) - (i - z)

        # 5. Flux conversion and flux ratios (Pogson relation: F ~ 10^(-0.4 * m))
        # Relative to arbitrary zero-point F_0
        flux_u = 10.0 ** (-0.4 * u)
        flux_g = 10.0 ** (-0.4 * g)
        flux_r = 10.0 ** (-0.4 * r)
        flux_i = 10.0 ** (-0.4 * i)
        flux_z = 10.0 ** (-0.4 * z)

        df_feat["flux_ratio_ug"] = flux_u / (flux_g + 1e-12)
        df_feat["flux_ratio_gr"] = flux_g / (flux_r + 1e-12)
        df_feat["flux_ratio_ri"] = flux_r / (flux_i + 1e-12)
        df_feat["flux_ratio_iz"] = flux_i / (flux_z + 1e-12)
        df_feat["total_optical_flux"] = flux_u + flux_g + flux_r + flux_i + flux_z

        # 6. Spatial / Galactic geometry
        if "galactic_b" in df_feat.columns:
            df_feat["sin_galactic_b"] = np.sin(np.radians(df_feat["galactic_b"]))
            df_feat["cos_galactic_b"] = np.cos(np.radians(df_feat["galactic_b"]))

        # 7. Redshift feature (with explicit data leakage isolation)
        base_features = [
            "u", "g", "r", "i", "z",
            "u_g", "g_r", "r_i", "i_z",
            "u_r", "g_i", "r_z", "u_z",
            "color_curve_ugr", "color_curve_gri", "color_curve_riz",
            "flux_ratio_ug", "flux_ratio_gr", "flux_ratio_ri", "flux_ratio_iz",
            "total_optical_flux"
        ]
        if "sin_galactic_b" in df_feat.columns:
            base_features.extend(["sin_galactic_b", "cos_galactic_b"])

        if self.include_redshift and "redshift" in df_feat.columns:
            # Add spectroscopic redshift
            base_features.append("redshift")

        self.feature_names_ = base_features
        logger.info(f"Engineered {len(self.feature_names_)} astronomical features (include_redshift={self.include_redshift}).")
        return df_feat, self.feature_names_

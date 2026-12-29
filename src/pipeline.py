"""
Automated Astronomical Classification Pipeline.
Provides an end-to-end production inference pipeline:
Raw Observation -> Validation -> Extinction Correction -> Feature Extraction
-> Anomaly Detection -> ML Model Prediction -> Confidence Assessment -> Astrophysical Interpretation.
"""

import os
import logging
from typing import Dict, Any, Union, List, Optional
import numpy as np
import pandas as pd
import joblib

from src.preprocessing.cleaning import AstronomicalDataCleaner
from src.preprocessing.extinction import ExtinctionCorrector
from src.features.engineering import AstronomicalFeatureEngineer

logger = logging.getLogger(__name__)


class AutomatedStellarClassifierPipeline:
    """
    End-to-end automated classification system for celestial objects.
    """

    def __init__(
        self,
        classifier=None,
        anomaly_detector=None,
        feature_names: Optional[List[str]] = None,
        survey: str = "sdss",
        include_redshift: bool = True
    ):
        self.classifier = classifier
        self.anomaly_detector = anomaly_detector
        self.feature_names = feature_names
        self.survey = survey
        self.include_redshift = include_redshift

        self.cleaner = AstronomicalDataCleaner(drop_sentinels=False)
        self.extinction_corrector = ExtinctionCorrector(survey=self.survey)
        self.feature_engineer = AstronomicalFeatureEngineer(include_redshift=self.include_redshift)

    def classify_observation(self, observation: Union[Dict[str, Any], pd.DataFrame]) -> Dict[str, Any]:
        """
        Predict celestial object class from a raw astronomical observation.
        """
        if isinstance(observation, dict):
            df_obs = pd.DataFrame([observation])
        else:
            df_obs = observation.copy()

        # Step 1: Validation
        mag_cols = [c for c in ["u", "g", "r", "i", "z"] if c in df_obs.columns]
        for col in mag_cols:
            val = df_obs[col].iloc[0]
            if val < -100:
                return {
                    "status": "REJECTED",
                    "error": f"Invalid sentinel missing value in band '{col}': {val}",
                    "recommendation": "Observation has bad photometric flag. Retake or discard."
                }
            if val < 5.0 or val > 32.0:
                return {
                    "status": "WARNING",
                    "warning": f"Magnitude '{col}'={val:.2f} is outside nominal survey limits [5, 32].",
                }

        # Step 2: Extinction Correction
        ra_col = "alpha" if "alpha" in df_obs.columns else "ra"
        dec_col = "delta" if "delta" in df_obs.columns else "dec"
        df_corr = self.extinction_corrector.correct_photometry(df_obs, ra_col=ra_col, dec_col=dec_col)

        # Step 3: Feature Extraction
        df_features, feat_cols = self.feature_engineer.fit_transform(df_corr)

        # Align features with training specification
        if self.feature_names is not None:
            missing = [c for c in self.feature_names if c not in df_features.columns]
            if missing:
                raise ValueError(f"Missing required features: {missing}")
            X = df_features[self.feature_names].values
        else:
            X = df_features[feat_cols].values

        # Step 4: Out-of-Distribution / Anomaly Detection
        is_anomaly = False
        anomaly_score = 0.0
        if self.anomaly_detector is not None:
            try:
                flags, scores = self.anomaly_detector.predict_anomaly(X)
                is_anomaly = bool(flags[0] == -1)
                anomaly_score = float(scores[0])
            except Exception as e:
                logger.warning(f"Anomaly check failed: {e}")

        # Step 5: Classification Prediction & Probabilities
        probs = self.classifier.predict_proba(X)[0]
        classes = self.classifier.classes_
        prob_dict = {str(cls): float(round(probs[idx], 4)) for idx, cls in enumerate(classes)}

        best_idx = int(np.argmax(probs))
        predicted_class = str(classes[best_idx])
        confidence_prob = float(probs[best_idx])

        if confidence_prob >= 0.85:
            confidence = "HIGH"
        elif confidence_prob >= 0.60:
            confidence = "MODERATE"
        else:
            confidence = "LOW / UNCERTAIN"

        # Step 6: Astrophysical Interpretation
        u_g = float(df_features["u_g"].iloc[0]) if "u_g" in df_features.columns else None
        g_r = float(df_features["g_r"].iloc[0]) if "g_r" in df_features.columns else None
        z = float(df_obs["redshift"].iloc[0]) if "redshift" in df_obs.columns else None

        interpretation = self._generate_astrophysical_interpretation(
            predicted_class=predicted_class,
            u_g=u_g,
            g_r=g_r,
            redshift=z,
            is_anomaly=is_anomaly
        )

        return {
            "predicted_class": predicted_class,
            "probabilities": prob_dict,
            "confidence": confidence,
            "confidence_probability": round(confidence_prob, 4),
            "is_anomaly": is_anomaly,
            "anomaly_score": round(anomaly_score, 4),
            "astrophysical_interpretation": interpretation,
            "photometry": {
                "u": float(df_obs["u"].iloc[0]),
                "g": float(df_obs["g"].iloc[0]),
                "r": float(df_obs["r"].iloc[0]),
                "i": float(df_obs["i"].iloc[0]),
                "z": float(df_obs["z"].iloc[0]),
                "color_u_g": round(u_g, 3) if u_g is not None else None,
                "color_g_r": round(g_r, 3) if g_r is not None else None,
            },
            "redshift": round(z, 4) if z is not None else None
        }

    def _generate_astrophysical_interpretation(
        self,
        predicted_class: str,
        u_g: Optional[float],
        g_r: Optional[float],
        redshift: Optional[float],
        is_anomaly: bool
    ) -> str:
        parts = []
        if is_anomaly:
            parts.append("WARNING: Object flagged as an astrophysical outlier / out-of-distribution observation.")

        if predicted_class == "QSO":
            parts.append("Classified as QUASAR (Active Galactic Nucleus).")
            if redshift is not None and redshift > 0.1:
                parts.append(f"Significant cosmological redshift z = {redshift:.3f} indicates extreme extragalactic distance.")
            if u_g is not None and u_g < 0.6:
                parts.append(f"Pronounced UV excess (u - g = {u_g:.2f}) consistent with accretion disk power-law continuum.")
        elif predicted_class == "GALAXY":
            parts.append("Classified as GALAXY (Extended composite stellar population).")
            if redshift is not None:
                parts.append(f"Redshift z = {redshift:.3f} confirms extragalactic origin outside the Milky Way.")
            if g_r is not None and g_r > 0.8:
                parts.append(f"Red optical color (g - r = {g_r:.2f}) indicates older stellar population with prominent 4000 A break.")
        elif predicted_class == "STAR":
            parts.append("Classified as STAR (Point-source stellar body within the Milky Way Galaxy).")
            if redshift is not None:
                parts.append(f"Near-zero Doppler shift (z = {redshift:.4f}) reflects Galactic stellar kinematics (v_rad << c).")
            if g_r is not None:
                if g_r < 0.3:
                    parts.append(f"Blue color (g - r = {g_r:.2f}) indicates high effective temperature (hot O/B/A star or White Dwarf).")
                elif g_r > 1.0:
                    parts.append(f"Red color (g - r = {g_r:.2f}) indicates cool surface temperature (K/M dwarf or red giant).")

        return " ".join(parts)

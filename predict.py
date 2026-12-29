"""
Command-line inference script for the Automated Stellar Classification Pipeline.
Accepts celestial coordinates, photometric magnitudes, and redshift to classify observations.
"""

import sys
import os
import argparse
import json
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl_config")

import joblib
from src.models.random_forest import AstronomicalRandomForest
from src.models.clustering_anomaly import AstronomicalAnomalyDetector
from src.pipeline import AutomatedStellarClassifierPipeline


def main():
    parser = argparse.ArgumentParser(description="Predict celestial object class (STAR, GALAXY, QSO).")
    parser.add_argument("--u", type=float, required=True, help="u-band magnitude [mag]")
    parser.add_argument("--g", type=float, required=True, help="g-band magnitude [mag]")
    parser.add_argument("--r", type=float, required=True, help="r-band magnitude [mag]")
    parser.add_argument("--i", type=float, required=True, help="i-band magnitude [mag]")
    parser.add_argument("--z", type=float, required=True, help="z-band magnitude [mag]")
    parser.add_argument("--redshift", type=float, default=0.0, help="Spectroscopic redshift z")
    parser.add_argument("--ra", type=float, default=180.0, help="Right Ascension [deg]")
    parser.add_argument("--dec", type=float, default=25.0, help="Declination [deg]")
    parser.add_argument("--model_path", type=str, default="models/random_forest.joblib", help="Path to saved model")

    args = parser.parse_args()

    # Load trained model
    rf = AstronomicalRandomForest.load(args.model_path)

    # Feature names expected by the trained model
    feature_names = [
        "u", "g", "r", "i", "z",
        "u_g", "g_r", "r_i", "i_z",
        "u_r", "g_i", "r_z", "u_z",
        "color_curve_ugr", "color_curve_gri", "color_curve_riz",
        "flux_ratio_ug", "flux_ratio_gr", "flux_ratio_ri", "flux_ratio_iz",
        "total_optical_flux", "sin_galactic_b", "cos_galactic_b", "redshift"
    ]

    pipeline = AutomatedStellarClassifierPipeline(
        classifier=rf,
        feature_names=feature_names,
        include_redshift=True
    )

    obs = {
        "alpha": args.ra,
        "delta": args.dec,
        "u": args.u,
        "g": args.g,
        "r": args.r,
        "i": args.i,
        "z": args.z,
        "redshift": args.redshift
    }

    result = pipeline.classify_observation(obs)

    print("\n" + "=" * 55)
    print("   AUTOMATED STELLAR CLASSIFICATION RESULT")
    print("=" * 55)
    print(f"Predicted Class : {result['predicted_class']}")
    print(f"Confidence      : {result['confidence']} ({result['confidence_probability'] * 100:.1f}%)")
    print(f"Anomaly Flag    : {'YES (Outlier)' if result['is_anomaly'] else 'NO (Nominal)'}")
    print("\nClass Probabilities:")
    for cls, prob in sorted(result["probabilities"].items()):
        bar = "█" * int(prob * 25)
        print(f"  {cls:8s} : {prob:.4f}  |{bar:<25}|")
    print("\nAstrophysical Interpretation:")
    print(f"  {result['astrophysical_interpretation']}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()

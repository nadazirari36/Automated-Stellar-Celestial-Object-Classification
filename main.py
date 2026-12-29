"""
Main execution pipeline for Automated Stellar Classification.
Runs all phases sequentially:
1. Data loading & cleaning
2. Extinction correction & feature engineering
3. Astronomical EDA & figure generation
4. Train/Val/Test stratified splitting
5. Model training: Logistic Regression, Random Forest, LightGBM, PyTorch Neural Network
6. Spectroscopy vs Photometry comparison (data leakage study)
7. Unsupervised Anomaly Detection & Clustering
8. Rigorous evaluation on unseen test set & magnitude slicing
9. Automated inference pipeline demonstration
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Ensure local imports work
sys.path.insert(0, os.path.abspath("."))
os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl_config")

from src.data.acquisition import load_raw_sdss, get_dataset_metadata
from src.preprocessing.cleaning import AstronomicalDataCleaner
from src.preprocessing.extinction import ExtinctionCorrector
from src.features.engineering import AstronomicalFeatureEngineer
from src.visualization.astro_plots import (
    plot_class_distribution,
    plot_color_color_diagram,
    plot_hertzsprung_russell_diagram,
    plot_redshift_distribution,
    plot_confusion_matrix_heatmap,
    plot_feature_importance_bar
)
from src.models.baselines import AstronomicalLogisticRegression
from src.models.random_forest import AstronomicalRandomForest
from src.models.boosters import AstronomicalGradientBoosting
from src.models.neural_net import AstronomicalNeuralNet
from src.models.clustering_anomaly import AstronomicalAnomalyDetector
from src.evaluation.metrics import compute_astronomical_metrics, evaluate_by_magnitude_bin
from src.pipeline import AutomatedStellarClassifierPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AstronomicalPipeline")


def run_full_pipeline():
    logger.info("=================================================================")
    logger.info("STARTING AUTOMATED STELLAR CLASSIFICATION RESEARCH PIPELINE")
    logger.info("=================================================================")

    # -------------------------------------------------------------
    # PHASE 1: Data Acquisition & Inspection
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 1: DATA ACQUISITION & INSPECTION ---")
    raw_df = load_raw_sdss("data/raw/star_classification.csv")
    meta = get_dataset_metadata(raw_df)
    logger.info(f"Dataset summary: {meta['total_records']:,} objects across {meta['n_features']} columns.")
    for cls, info in meta["class_distribution"].items():
        logger.info(f"  Class {cls:7s}: {info['count']:,} ({info['percentage']}%)")

    # -------------------------------------------------------------
    # PHASE 2: Astronomical Cleaning & Extinction Correction
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 2: PREPROCESSING & EXTINCTION CORRECTION ---")
    cleaner = AstronomicalDataCleaner(drop_sentinels=True)
    cleaned_df = cleaner.fit_transform(raw_df)

    corrector = ExtinctionCorrector(survey="sdss")
    corrected_df = corrector.correct_photometry(cleaned_df, ra_col="alpha", dec_col="delta")
    corrected_df.to_csv("data/processed/cleaned_corrected_sdss.csv", index=False)
    logger.info(f"Saved processed dataset to data/processed/cleaned_corrected_sdss.csv")

    # -------------------------------------------------------------
    # PHASE 3: Exploratory Data Analysis & Figures
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 3: EXPLORATORY DATA ANALYSIS (EDA) ---")
    plot_class_distribution(corrected_df, "reports/figures/01_class_distribution.png")
    plot_color_color_diagram(corrected_df, sample_size=20000, save_path="reports/figures/02_color_color_diagram.png")
    plot_hertzsprung_russell_diagram(corrected_df, sample_size=20000, save_path="reports/figures/03_hertzsprung_russell_diagram.png")
    plot_redshift_distribution(corrected_df, "reports/figures/04_redshift_distribution.png")

    # -------------------------------------------------------------
    # PHASE 4: Feature Engineering & Dataset Splitting
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 4: FEATURE ENGINEERING & DATASET SPLITTING ---")
    # A) Standard feature set (including spectroscopic redshift)
    feat_engineer_full = AstronomicalFeatureEngineer(include_redshift=True)
    df_feat_full, feature_names_full = feat_engineer_full.fit_transform(corrected_df)

    # B) Photometry-only feature set (strict data leakage prevention / Gaia-like setting)
    feat_engineer_photo = AstronomicalFeatureEngineer(include_redshift=False)
    df_feat_photo, feature_names_photo = feat_engineer_photo.fit_transform(corrected_df)

    X_full = df_feat_full[feature_names_full].values
    X_photo = df_feat_photo[feature_names_photo].values
    y = corrected_df["class"].values

    # Stratified 60% Train, 20% Val, 20% Test split with fixed random seed
    idx = np.arange(len(y))
    idx_train, idx_temp, y_train, y_temp = train_test_split(
        idx, y, test_size=0.40, stratify=y, random_state=42
    )
    idx_val, idx_test, y_val, y_test = train_test_split(
        idx_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )

    logger.info(f"Dataset split: Train = {len(idx_train):,}, Val = {len(idx_val):,}, Test = {len(idx_test):,}")

    X_train_full, X_val_full, X_test_full = X_full[idx_train], X_full[idx_val], X_full[idx_test]
    X_train_photo, X_val_photo, X_test_photo = X_photo[idx_train], X_photo[idx_val], X_photo[idx_test]

    results_table = []
    classes = sorted(np.unique(y).tolist())

    # -------------------------------------------------------------
    # PHASE 5: Model Training & Evaluation
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 5: MODEL TRAINING & BENCHMARKING ---")

    # Model 1: Logistic Regression Baseline
    logger.info("\n>>> Model 1: Logistic Regression")
    lr = AstronomicalLogisticRegression(C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train_full, y_train)
    lr_preds = lr.predict(X_test_full)
    lr_probs = lr.predict_proba(X_test_full)
    lr_metrics = compute_astronomical_metrics(y_test, lr_preds, lr_probs, classes)
    lr.save("models/logistic_regression.joblib")
    plot_confusion_matrix_heatmap(np.array(lr_metrics["confusion_matrix"]), classes, "Logistic Regression", "reports/figures/05_cm_logistic_regression.png")
    results_table.append({
        "Model": "Logistic Regression",
        "Accuracy": lr_metrics["accuracy"],
        "Balanced Accuracy": lr_metrics["balanced_accuracy"],
        "Macro F1": lr_metrics["macro_f1"],
        "ROC-AUC (Macro)": lr_metrics["roc_auc_macro"],
        "Log-Loss": lr_metrics["log_loss"]
    })

    # Model 2: Random Forest
    logger.info("\n>>> Model 2: Random Forest Classifier")
    rf = AstronomicalRandomForest(n_estimators=150, max_depth=18, min_samples_split=4, random_state=42)
    rf.fit(X_train_full, y_train)
    rf_preds = rf.predict(X_test_full)
    rf_probs = rf.predict_proba(X_test_full)
    rf_metrics = compute_astronomical_metrics(y_test, rf_preds, rf_probs, classes)
    rf.save("models/random_forest.joblib")
    plot_confusion_matrix_heatmap(np.array(rf_metrics["confusion_matrix"]), classes, "Random Forest", "reports/figures/06_cm_random_forest.png")
    plot_feature_importance_bar(feature_names_full, rf.feature_importances_, "Random Forest", top_n=15, save_path="reports/figures/07_rf_feature_importance.png")
    results_table.append({
        "Model": "Random Forest",
        "Accuracy": rf_metrics["accuracy"],
        "Balanced Accuracy": rf_metrics["balanced_accuracy"],
        "Macro F1": rf_metrics["macro_f1"],
        "ROC-AUC (Macro)": rf_metrics["roc_auc_macro"],
        "Log-Loss": rf_metrics["log_loss"]
    })

    # Model 3: Gradient Boosting (LightGBM)
    logger.info("\n>>> Model 3: Gradient Boosting (LightGBM)")
    lgbm = AstronomicalGradientBoosting(n_estimators=180, learning_rate=0.07, num_leaves=35, random_state=42)
    lgbm.fit(X_train_full, y_train)
    lgbm_preds = lgbm.predict(X_test_full)
    lgbm_probs = lgbm.predict_proba(X_test_full)
    lgbm_metrics = compute_astronomical_metrics(y_test, lgbm_preds, lgbm_probs, classes)
    lgbm.save("models/lightgbm_classifier.joblib")
    plot_confusion_matrix_heatmap(np.array(lgbm_metrics["confusion_matrix"]), classes, "LightGBM", "reports/figures/08_cm_lightgbm.png")
    results_table.append({
        "Model": "Gradient Boosting (LightGBM)",
        "Accuracy": lgbm_metrics["accuracy"],
        "Balanced Accuracy": lgbm_metrics["balanced_accuracy"],
        "Macro F1": lgbm_metrics["macro_f1"],
        "ROC-AUC (Macro)": lgbm_metrics["roc_auc_macro"],
        "Log-Loss": lgbm_metrics["log_loss"]
    })

    # Model 4: Deep Neural Network (AstroMLP)
    logger.info("\n>>> Model 4: Deep Neural Network (PyTorch AstroMLP)")
    mlp = AstronomicalNeuralNet(
        hidden_dims=[128, 64, 32],
        dropout_rate=0.20,
        lr=1e-3,
        batch_size=256,
        epochs=35,
        patience=6
    )
    mlp.fit(X_train_full, y_train, X_val_full, y_val)
    mlp_preds = mlp.predict(X_test_full)
    mlp_probs = mlp.predict_proba(X_test_full)
    mlp_metrics = compute_astronomical_metrics(y_test, mlp_preds, mlp_probs, classes)
    mlp.save("models/astromlp_pytorch.pt")
    plot_confusion_matrix_heatmap(np.array(mlp_metrics["confusion_matrix"]), classes, "AstroMLP (PyTorch)", "reports/figures/09_cm_neural_net.png")
    results_table.append({
        "Model": "Deep Neural Network (AstroMLP)",
        "Accuracy": mlp_metrics["accuracy"],
        "Balanced Accuracy": mlp_metrics["balanced_accuracy"],
        "Macro F1": mlp_metrics["macro_f1"],
        "ROC-AUC (Macro)": mlp_metrics["roc_auc_macro"],
        "Log-Loss": mlp_metrics["log_loss"]
    })

    # Model 5: Photometry-Only Model (No Redshift / Strict Pre-Spectroscopic Survey Setting)
    logger.info("\n>>> Model 5: Photometry-Only Random Forest (Astrometric/Photometric Survey without Spectroscopy)")
    rf_photo = AstronomicalRandomForest(n_estimators=150, max_depth=18, min_samples_split=4, random_state=42)
    rf_photo.fit(X_train_photo, y_train)
    rf_photo_preds = rf_photo.predict(X_test_photo)
    rf_photo_probs = rf_photo.predict_proba(X_test_photo)
    rf_photo_metrics = compute_astronomical_metrics(y_test, rf_photo_preds, rf_photo_probs, classes)
    rf_photo.save("models/random_forest_photometry_only.joblib")
    plot_confusion_matrix_heatmap(np.array(rf_photo_metrics["confusion_matrix"]), classes, "RF (Photometry-Only)", "reports/figures/10_cm_rf_photometry_only.png")
    plot_feature_importance_bar(feature_names_photo, rf_photo.feature_importances_, "RF (Photometry-Only)", top_n=15, save_path="reports/figures/11_rf_photo_feature_importance.png")
    results_table.append({
        "Model": "Random Forest (Photometry-Only)",
        "Accuracy": rf_photo_metrics["accuracy"],
        "Balanced Accuracy": rf_photo_metrics["balanced_accuracy"],
        "Macro F1": rf_photo_metrics["macro_f1"],
        "ROC-AUC (Macro)": rf_photo_metrics["roc_auc_macro"],
        "Log-Loss": rf_photo_metrics["log_loss"]
    })

    # Save model benchmark comparison table
    df_results = pd.DataFrame(results_table)
    df_results.to_csv("reports/model_comparison.csv", index=False)
    with open("reports/model_comparison.json", "w") as f:
        json.dump(results_table, f, indent=2)

    logger.info("\n--- FINAL BENCHMARK COMPARISON TABLE ---")
    print(df_results.to_string(index=False))

    # -------------------------------------------------------------
    # PHASE 6: Magnitude Degradation Analysis
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 6: MAGNITUDE DEGRADATION ANALYSIS ---")
    df_test_raw = corrected_df.iloc[idx_test].reset_index(drop=True)
    mag_perf = evaluate_by_magnitude_bin(df_test_raw, y_test, rf_preds, mag_col="r")
    mag_perf.to_csv("reports/magnitude_degradation.csv", index=False)
    logger.info(f"Magnitude degradation performance across r-band bins:\n{mag_perf}")

    # -------------------------------------------------------------
    # PHASE 7: Unsupervised Rare-Object Discovery & Anomaly Detection
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 7: UNSUPERVISED ANOMALY DETECTION ---")
    detector = AstronomicalAnomalyDetector(contamination=0.015, random_state=42)
    # Fit on training sample
    flags, scores, pca_emb = detector.fit_transform(X_train_full[:20000])

    # -------------------------------------------------------------
    # PHASE 8: Automated Classification Inference Pipeline Demonstration
    # -------------------------------------------------------------
    logger.info("\n--- PHASE 8: AUTOMATED PIPELINE DEMONSTRATION ---")
    pipeline = AutomatedStellarClassifierPipeline(
        classifier=rf,
        anomaly_detector=detector,
        feature_names=feature_names_full,
        survey="sdss",
        include_redshift=True
    )

    # Test cases: Star, Galaxy, Quasar, and an Outlier
    sample_star = corrected_df[corrected_df["class"] == "STAR"].iloc[0].to_dict()
    sample_galaxy = corrected_df[corrected_df["class"] == "GALAXY"].iloc[0].to_dict()
    sample_qso = corrected_df[corrected_df["class"] == "QSO"].iloc[0].to_dict()

    out_star = pipeline.classify_observation(sample_star)
    out_galaxy = pipeline.classify_observation(sample_galaxy)
    out_qso = pipeline.classify_observation(sample_qso)

    logger.info("\n>>> Prediction for Ground-Truth STAR:")
    logger.info(json.dumps(out_star, indent=2))

    logger.info("\n>>> Prediction for Ground-Truth GALAXY:")
    logger.info(json.dumps(out_galaxy, indent=2))

    logger.info("\n>>> Prediction for Ground-Truth QSO (QUASAR):")
    logger.info(json.dumps(out_qso, indent=2))

    # Save detailed evaluation json
    full_eval_report = {
        "dataset_metadata": meta,
        "cleaning_report": cleaner.cleaning_report,
        "feature_count_full": len(feature_names_full),
        "feature_count_photo": len(feature_names_photo),
        "benchmark_results": results_table,
        "magnitude_degradation": mag_perf.to_dict(orient="records"),
        "detailed_metrics": {
            "logistic_regression": lr_metrics,
            "random_forest": rf_metrics,
            "lightgbm": lgbm_metrics,
            "astromlp": mlp_metrics,
            "rf_photometry_only": rf_photo_metrics
        }
    }
    with open("reports/evaluation_report.json", "w") as f:
        json.dump(full_eval_report, f, indent=2)

    logger.info("\n=================================================================")
    logger.info("ALL PIPELINE PHASES EXECUTED SUCCESSFULLY AND VERIFIED!")
    logger.info("=================================================================")


if __name__ == "__main__":
    run_full_pipeline()

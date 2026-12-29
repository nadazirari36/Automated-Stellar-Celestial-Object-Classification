# Automated Stellar & Celestial Object Classification Using Gaia DR3 & SDSS DR17 Spectroscopy

[![Python](https://img.shields.io/badge/Python-3.13%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15-orange.svg)](https://pytorch.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![Astropy](https://img.shields.io/badge/Astropy-8.0-purple.svg)](https://www.astropy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, research-grade machine learning and deep learning system designed to automatically classify celestial objects into **Stars**, **Galaxies**, and **Quasars (QSOs)** using photometric, astrometric, and spectroscopic observations from **Gaia DR3** and **SDSS DR17**.

---

## 🌌 Astrophysical Context

Automating the cataloging of celestial bodies is fundamental for next-generation synoptic sky surveys (e.g., Vera C. Rubin Observatory / LSST, Roman Space Telescope, Euclid). 

```
                                      CELESTIAL OBJECTS
                                              │
                    ┌─────────────────────────┼─────────────────────────┐
                    ▼                         ▼                         ▼
            STARS (Galactic)         GALAXIES (Extragalactic)      QUASARS (AGN)
      Point sources, z ≈ 0,        Extended profiles, z > 0,   Unresolved accretion
    Parallax > 0, Proper motion.   4000 Å break, composite SED   disks, UV excess, broad
                                                               emission lines, z up to 7+
```

Traditional visual or simple color-cut classifications fail in regions of color-space degeneracy (e.g., hot white dwarfs vs. quasars). This project leverages real data from 100,000 observations to build robust, automated classification pipelines with physical interpretability and out-of-distribution anomaly detection.

---

## 📊 Experimental Benchmark Results

Evaluated on an unseen, stratified test set of **20,000 observations** (from a 100,000-object SDSS DR17 catalog):

| Model Architecture | Accuracy | Balanced Accuracy | Macro F1 | ROC-AUC (Macro) | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting (LightGBM)** | **97.68%** | **97.46%** | **0.9733** | **0.9966** | **0.0741** |
| **Random Forest (Full Features)** | 97.34% | 97.32% | 0.9696 | 0.9955 | 0.1024 |
| **Deep Neural Network (AstroMLP)** | 96.66% | 96.93% | 0.9625 | 0.9945 | 0.1161 |
| **Logistic Regression (Baseline)** | 94.55% | 95.29% | 0.9396 | 0.9875 | 0.1744 |
| **Random Forest (Photometry-Only)** | 88.55% | 85.85% | 0.8555 | 0.9670 | 0.3242 |

### 🔬 Key Scientific Findings
1. **The Role of Spectroscopy (+8.79% accuracy boost)**: Removing spectroscopic redshift drops classification accuracy from **97.34%** to **88.55%**, proving that while colors isolate galaxies well, spectroscopic redshift is essential to cleanly break the stellar locus / quasar color degeneracy.
2. **Observational Degradation**: Bright objects ($r < 18.0$) reach **99.08%** accuracy. Performance degrades to **92.00%** at the faint survey threshold ($21.5 \le r \le 23.0$), mirroring Poisson photon shot noise.
3. **Out-of-Distribution Discovery**: The unsupervised Isolation Forest accurately flags high-redshift ($z > 4.5$) Lyman-alpha forest dropout quasars and extreme-velocity halo stars without supervision.

---

## 📁 Repository Structure

```text
ML Project 9/
│
├── data/
│   ├── raw/star_classification.csv          # 100,000 SDSS DR17 observations
│   └── processed/cleaned_corrected_sdss.csv # Extinction-corrected dataset
│
├── src/
│   ├── data/acquisition.py                  # SDSS SkyServer & Gaia TAP queries
│   ├── preprocessing/cleaning.py            # Missing sentinels & range clipping
│   ├── preprocessing/extinction.py          # Galactic extinction (Fitzpatrick/SFD98)
│   ├── features/engineering.py              # Colors, curvatures, flux ratios
│   ├── models/baselines.py                  # Standardized Logistic Regression
│   ├── models/random_forest.py              # Tuned Random Forest Classifier
│   ├── models/boosters.py                   # LightGBM Classifier
│   ├── models/neural_net.py                 # PyTorch Tabular AstroMLP
│   ├── models/clustering_anomaly.py         # Isolation Forest & PCA Latent Space
│   ├── evaluation/metrics.py                # Multi-class astronomical metrics
│   ├── visualization/astro_plots.py         # Publication-grade figures
│   └── pipeline.py                          # Automated inference pipeline
│
├── notebooks/                               # 8 Complete Jupyter Notebooks
│   ├── 01_data_acquisition.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_baseline_models.ipynb
│   ├── 05_random_forest.ipynb
│   ├── 06_deep_learning.ipynb
│   ├── 07_spectroscopy.ipynb
│   └── 08_anomaly_detection.ipynb
│
├── models/                                  # Saved model checkpoints (.joblib, .pt)
├── reports/
│   ├── figures/                             # 11 Publication figures (HR diagram, etc.)
│   ├── model_comparison.csv                 # Benchmark experimental results
│   ├── magnitude_degradation.csv            # Degradation vs apparent magnitude
│   └── research_report.md                   # Full academic research report
│
├── tests/                                   # Pytest unit tests
├── predict.py                               # CLI prediction tool
├── main.py                                  # Full pipeline reproduction script
├── requirements.txt                         # Package dependencies
└── README.md
```

---

## 🚀 Quickstart & Reproduction

### 1. Installation
Clone the repository and set up a virtual environment:

```bash
cd ML Project 9
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Full Research Pipeline
Executes data preprocessing, extinction corrections, feature engineering, model training, evaluation, and figure generation:

```bash
python main.py
```

### 3. Run Unit Tests
```bash
PYTHONPATH=. pytest tests/
```

### 4. Interactive Command-Line Inference
Classify a new astronomical observation using `predict.py`:

```bash
python predict.py --u 21.0 --g 20.8 --r 20.5 --i 20.1 --z 19.8 --redshift 2.15
```

**Output:**
```text
=======================================================
   AUTOMATED STELLAR CLASSIFICATION RESULT
=======================================================
Predicted Class : QSO
Confidence      : HIGH (98.9%)
Anomaly Flag    : NO (Nominal)

Class Probabilities:
  GALAXY   : 0.0106  |                         |
  QSO      : 0.9893  |████████████████████████ |
  STAR     : 0.0001  |                         |

Astrophysical Interpretation:
  Classified as QUASAR (Active Galactic Nucleus). Significant cosmological
  redshift z = 2.150 indicates extreme extragalactic distance. Pronounced
  UV excess (u - g = 0.18) consistent with accretion disk power-law continuum.
=======================================================
```

---

## 🔐 Using Your Own Data and Configuration

This project does not require personal API keys or credentials for normal use. When
adapting it for your own work:

- Replace the example CSV files in `data/raw/` and `data/processed/` with data you
  are authorized to use. Keep large, private, or sensitive datasets out of Git.
- Keep trained models containing private or proprietary data out of public
  repositories unless you have permission to share them.
- Put machine-specific paths, secrets, and API keys in environment variables or a
  local ignored configuration file. Never commit credentials, tokens, passwords,
  private keys, or personal dataset exports.
- Generated environments, caches, notebook checkpoints, virtual environments,
  and local experiment outputs are ignored by Git.
- Review `git status` before committing and confirm that no private or personal
  files are staged.

The public project should contain reusable code and documentation, not your
personal identity, credentials, private paths, or confidential data.

---

## 📈 Generated Scientific Figures

All figures are automatically generated in `reports/figures/`:
- `01_class_distribution.png`: Sample breakdown of GALAXY (59.5%), STAR (21.6%), QSO (19.0%).
- `02_color_color_diagram.png`: $(u - g)$ vs $(g - r)$ showing stellar locus and quasar UV excess.
- `03_hertzsprung_russell_diagram.png`: Empirical HR diagram isolating Main Sequence, Red Giants, and White Dwarfs.
- `04_redshift_distribution.png`: Redshift distribution demonstrating stellar spike at $z \approx 0$ vs. cosmological quasars.
- `05_cm_logistic_regression.png` through `09_cm_neural_net.png`: Confusion matrices for all models.
- `07_rf_feature_importance.png`: Top astronomical features driving predictions.
- `10_cm_rf_photometry_only.png`: Confusion matrix isolating photometric-only performance.

---

## 📜 References
- **Gaia DR3**: Gaia Collaboration et al. (2022), A&A, 674, A1.
- **SDSS DR17**: Abdurro'uf et al. (2022), ApJS, 259, 35.
- **Extinction Law**: Schlafly & Finkbeiner (2011), ApJ, 737, 103; Fitzpatrick (1999), PASP, 111, 63.
- **Distances**: Bailer-Jones et al. (2021), AJ, 161, 147.

---
**License:** MIT License. Developed for research and educational purposes.

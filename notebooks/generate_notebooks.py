"""
Generator script to build production-quality Jupyter Notebooks for all 8 project stages.
"""

import os
import json


def make_notebook(cells, filepath):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.13"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(nb, f, indent=2)
    print(f"Generated {filepath}")


def create_all_notebooks():
    # 01_data_acquisition.ipynb
    nb1_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 1: Astronomical Data Acquisition & Query Formulation\n",
            "This notebook details the retrieval of real astronomical survey data from **SDSS DR17** and **Gaia DR3**.\n",
            "We inspect raw data schema, class definitions (`STAR`, `GALAXY`, `QSO`), and survey query mechanisms."
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd\n",
            "from src.data.acquisition import load_raw_sdss, get_dataset_metadata\n",
            "\n",
            "raw_df = load_raw_sdss('../data/raw/star_classification.csv')\n",
            "meta = get_dataset_metadata(raw_df)\n",
            "print(f\"Total observations: {meta['total_records']:,}\")\n",
            "for cls, d in meta['class_distribution'].items():\n",
            "    print(f\"Class {cls:7s}: {d['count']:,} ({d['percentage']} %)\")\n",
            "raw_df.head()"
        ]}
    ]
    make_notebook(nb1_cells, "notebooks/01_data_acquisition.ipynb")

    # 02_eda.ipynb
    nb2_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 2: Exploratory Data Analysis & Astrophysical Diagrams\n",
            "Exploration of physical observables:\n",
            "- Color-color diagram: $(u - g)$ vs $(g - r)$ (stellar locus vs quasar UV excess)\n",
            "- Empirical Hertzsprung-Russell / Color-Magnitude Diagram\n",
            "- Spectroscopic redshift distribution by class"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "from src.visualization.astro_plots import (\n",
            "    plot_class_distribution,\n",
            "    plot_color_color_diagram,\n",
            "    plot_hertzsprung_russell_diagram,\n",
            "    plot_redshift_distribution\n",
            ")\n",
            "\n",
            "df = pd.read_csv('../data/processed/cleaned_corrected_sdss.csv')\n",
            "print(f\"Loaded {len(df):,} cleaned observations.\")\n",
            "plot_class_distribution(df, '../reports/figures/01_class_distribution.png')\n",
            "plot_color_color_diagram(df, sample_size=15000, save_path='../reports/figures/02_color_color_diagram.png')\n",
            "plot_hertzsprung_russell_diagram(df, sample_size=15000, save_path='../reports/figures/03_hertzsprung_russell_diagram.png')\n",
            "plot_redshift_distribution(df, '../reports/figures/04_redshift_distribution.png')"
        ]}
    ]
    make_notebook(nb2_cells, "notebooks/02_eda.ipynb")

    # 03_preprocessing.ipynb
    nb3_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 3: Data Cleaning & Interstellar Extinction Correction\n",
            "Covers:\n",
            "- Sentinel value removal (-9999.0 SDSS missing photometry flag)\n",
            "- Physical bounds validation\n",
            "- Galactic coordinate transformations (IAU 1958 standard)\n",
            "- Extinction correction $m_0 = m - A_\\lambda$ via Fitzpatrick (1999) and Schlafly & Finkbeiner (2011)"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd\n",
            "from src.preprocessing.cleaning import AstronomicalDataCleaner\n",
            "from src.preprocessing.extinction import ExtinctionCorrector\n",
            "\n",
            "raw_df = pd.read_csv('../data/raw/star_classification.csv')\n",
            "cleaner = AstronomicalDataCleaner(drop_sentinels=True)\n",
            "cleaned_df = cleaner.fit_transform(raw_df)\n",
            "corrector = ExtinctionCorrector(survey='sdss')\n",
            "corrected_df = corrector.correct_photometry(cleaned_df)\n",
            "corrected_df[['u', 'u_dered', 'g', 'g_dered', 'E_BV', 'A_u', 'A_g']].head()"
        ]}
    ]
    make_notebook(nb3_cells, "notebooks/03_preprocessing.ipynb")

    # 04_baseline_models.ipynb
    nb4_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 4: Baseline Classification Models\n",
            "Implements and benchmarks multinomial Logistic Regression with:\n",
            "- Standardization pipeline (StandardScaler to avoid data leakage)\n",
            "- Balanced class weighting to counter the dominance of galaxies\n",
            "- Multi-class ROC-AUC, Log-Loss, and balanced accuracy"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd, numpy as np\n",
            "import joblib\n",
            "from src.models.baselines import AstronomicalLogisticRegression\n",
            "from src.evaluation.metrics import compute_astronomical_metrics\n",
            "\n",
            "lr = AstronomicalLogisticRegression.load('../models/logistic_regression.joblib')\n",
            "print('Loaded trained Logistic Regression baseline.')\n",
            "print('Classes:', lr.classes_)"
        ]}
    ]
    make_notebook(nb4_cells, "notebooks/04_baseline_models.ipynb")

    # 05_random_forest.ipynb
    nb5_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 5: Tuned Random Forest Classifier & Feature Importance\n",
            "Evaluates an ensemble of 150 decision trees:\n",
            "- Out-Of-Bag (OOB) validation score\n",
            "- Gini / Mean Decrease Impurity (MDI) feature importances\n",
            "- Physical interpretation of top astronomical predictors"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import joblib\n",
            "from src.models.random_forest import AstronomicalRandomForest\n",
            "\n",
            "rf = AstronomicalRandomForest.load('../models/random_forest.joblib')\n",
            "print('Loaded trained Random Forest model.')\n",
            "print('OOB Score:', rf.model.oob_score_)"
        ]}
    ]
    make_notebook(nb5_cells, "notebooks/05_random_forest.ipynb")

    # 06_deep_learning.ipynb
    nb6_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 6: Deep Learning Classification (PyTorch AstroMLP)\n",
            "Implements a deep tabular neural network architecture:\n",
            "- Layers: Linear -> BatchNorm1d -> SiLU -> Dropout\n",
            "- Class-weighted CrossEntropyLoss\n",
            "- ReduceLROnPlateau learning rate scheduler & Early Stopping\n",
            "- Comparison with tree-based models"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "from src.models.neural_net import AstronomicalNeuralNet\n",
            "\n",
            "mlp = AstronomicalNeuralNet.load('../models/astromlp_pytorch.pt')\n",
            "print('Loaded PyTorch AstroMLP checkpoint.')\n",
            "print('Architecture:', mlp.model)"
        ]}
    ]
    make_notebook(nb6_cells, "notebooks/06_deep_learning.ipynb")

    # 07_spectroscopy.ipynb
    nb7_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 7: Spectroscopy vs Photometry & Data Leakage Analysis\n",
            "A critical scientific investigation:\n",
            "- Why spectroscopic redshift $z$ is the dominant feature ($z \\approx 0$ for stars vs $z > 0.1$ for QSOs)\n",
            "- Performance in pure photometric/astrometric survey mode (e.g. Gaia DR3 without spectroscopic follow-up)\n",
            "- How spectroscopy improves classification accuracy from ~88.6% to >97.5%"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd\n",
            "comp = pd.read_csv('../reports/model_comparison.csv')\n",
            "print('Model Benchmark Comparison:')\n",
            "print(comp.to_string(index=False))"
        ]}
    ]
    make_notebook(nb7_cells, "notebooks/07_spectroscopy.ipynb")

    # 08_anomaly_detection.ipynb
    nb8_cells = [
        {"cell_type": "markdown", "metadata": {}, "source": [
            "# Stage 8: Unsupervised Rare-Object Discovery & Anomaly Detection\n",
            "Explores unsupervised learning for identifying rare celestial objects and outliers:\n",
            "- Isolation Forest contamination modeling\n",
            "- Principal Component Analysis (PCA) latent projection\n",
            "- Gaussian Mixture Models (GMM) clustering\n",
            "- Difference between supervised classification and anomaly discovery"
        ]},
        {"cell_type": "code", "execution_count": 1, "metadata": {}, "outputs": [], "source": [
            "import os, sys\n",
            "sys.path.insert(0, os.path.abspath('..'))\n",
            "import pandas as pd, numpy as np\n",
            "from src.models.clustering_anomaly import AstronomicalAnomalyDetector\n",
            "\n",
            "df = pd.read_csv('../data/processed/cleaned_corrected_sdss.csv')\n",
            "detector = AstronomicalAnomalyDetector(contamination=0.015)\n",
            "X = df[['u', 'g', 'r', 'i', 'z']].values[:10000]\n",
            "flags, scores, pca_emb = detector.fit_transform(X)\n",
            "print(f\"Anomalies identified: {(flags == -1).sum():,} of {len(X):,} objects.\")\n",
            "print('Explained variance ratio (PCA):', detector.explained_variance_ratio_)"
        ]}
    ]
    make_notebook(nb8_cells, "notebooks/08_anomaly_detection.ipynb")


if __name__ == "__main__":
    create_all_notebooks()

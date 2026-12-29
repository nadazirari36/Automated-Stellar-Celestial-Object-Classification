"""
Astronomical visualization module.
Produces publication-ready astrophysical figures:
- Hertzsprung-Russell (HR) / Color-Magnitude Diagram (CMD)
- Color-color diagrams (u-g vs g-r)
- Spectroscopic redshift distributions
- Confusion matrices
- Feature importances
- Performance as a function of magnitude
"""

import os
import logging
from typing import List, Optional
import numpy as np
import pandas as pd
import matplotlib
os.environ["MPLCONFIGDIR"] = os.path.abspath(".mpl_config")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)

# Astrophysical color palette
CLASS_COLORS = {
    "STAR": "#1f77b4",    # Deep Blue
    "GALAXY": "#2ca02c",  # Forest Green
    "QSO": "#d62728",     # Crimson Red
}


def plot_class_distribution(df: pd.DataFrame, save_path: str = "reports/figures/01_class_distribution.png"):
    """
    Plot sample distribution across astronomical classes with percentages.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    counts = df["class"].value_counts()
    total = len(df)
    labels = counts.index.tolist()
    palette = [CLASS_COLORS.get(lbl, "#7f7f7f") for lbl in labels]

    bars = ax.bar(labels, counts.values, color=palette, edgecolor="black", linewidth=1.2, width=0.55)
    for bar in bars:
        h = bar.get_height()
        pct = h / total * 100.0
        ax.annotate(f"{h:,}\n({pct:.1f}%)",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_title("Astrophysical Class Distribution (SDSS DR17)", fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Astronomical Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Observations", fontsize=12, fontweight="bold")
    ax.set_ylim(0, max(counts.values) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved class distribution plot to {save_path}")


def plot_color_color_diagram(
    df: pd.DataFrame,
    sample_size: int = 15000,
    save_path: str = "reports/figures/02_color_color_diagram.png"
):
    """
    Produce the classic astronomical (u - g) vs (g - r) color-color diagram.
    Highlights the stellar locus, galaxy locus, and the quasar UV excess cloud.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)

    sub_df = df.sample(min(len(df), sample_size), random_state=42)

    u_g = sub_df["u"] - sub_df["g"]
    g_r = sub_df["g"] - sub_df["r"]

    # Clip extreme display limits to focus on astrophysical loci
    mask = (u_g >= -0.5) & (u_g <= 3.5) & (g_r >= -0.5) & (g_r <= 2.2)
    plot_df = sub_df[mask].copy()
    plot_df["u_g"] = u_g[mask]
    plot_df["g_r"] = g_r[mask]

    for cls in ["STAR", "GALAXY", "QSO"]:
        cls_data = plot_df[plot_df["class"] == cls]
        ax.scatter(
            cls_data["g_r"],
            cls_data["u_g"],
            c=CLASS_COLORS[cls],
            label=f"{cls} (N={len(cls_data):,})",
            alpha=0.45,
            s=12,
            edgecolors="none"
        )

    ax.set_title("Astronomical Color-Color Diagram: $(u - g)$ vs $(g - r)$", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("$(g - r)$ Color Index [mag] (Temperature / Spectral Slope)", fontsize=12, fontweight="bold")
    ax.set_ylabel("$(u - g)$ Color Index [mag] (UV Excess Indicator)", fontsize=12, fontweight="bold")
    ax.legend(loc="upper left", frameon=True, fontsize=11, markerscale=2.5)
    ax.grid(True, linestyle="--", alpha=0.5)

    # Annotate astrophysical features
    ax.annotate("Quasar UV Excess\n(Accretion Disk Power Law)", xy=(0.2, 0.2), xytext=(-0.3, -0.2),
                arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
                fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="yellow", alpha=0.4))
    ax.annotate("Stellar Main Sequence Locus", xy=(1.4, 2.5), xytext=(0.8, 3.1),
                arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=6),
                fontsize=9, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", fc="lightblue", alpha=0.4))

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved color-color diagram to {save_path}")


def plot_hertzsprung_russell_diagram(
    df: pd.DataFrame,
    sample_size: int = 15000,
    save_path: str = "reports/figures/03_hertzsprung_russell_diagram.png"
):
    """
    Explicitly produce the Hertzsprung-Russell / Color-Magnitude Diagram.
    For stars with known or estimated distances, uses absolute magnitude M_r.
    For apparent survey data, uses Color-Magnitude Diagram (r vs g - r) with inverted y-axis
    (astronomical convention: brighter magnitudes toward the top).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5), dpi=300)

    sub_df = df.sample(min(len(df), sample_size), random_state=42)
    g_r = sub_df["g"] - sub_df["r"]
    r_mag = sub_df["r"]

    # Filter physical ranges
    mask = (g_r >= -0.5) & (g_r <= 2.2) & (r_mag >= 14.0) & (r_mag <= 23.5)
    plot_df = sub_df[mask].copy()
    plot_df["g_r"] = g_r[mask]

    # Panel 1: Complete Survey Color-Magnitude Diagram (Stars, Galaxies, Quasars)
    for cls in ["STAR", "GALAXY", "QSO"]:
        cls_data = plot_df[plot_df["class"] == cls]
        ax1.scatter(
            cls_data["g_r"],
            cls_data["r"],
            c=CLASS_COLORS[cls],
            label=cls,
            alpha=0.35,
            s=10,
            edgecolors="none"
        )
    ax1.set_ylim(24.0, 14.0)  # Inverted y-axis (brighter top)
    ax1.set_title("Full Survey Color-Magnitude Diagram", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Color Index $(g - r)$ [mag] (Surface Temperature)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Apparent Magnitude $r$ [mag] (Inverted)", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=10, markerscale=2.5)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Stellar-only Hertzsprung-Russell Diagram isolating physical stellar sequences
    star_data = plot_df[plot_df["class"] == "STAR"]
    # Density plot / 2D hexbin to show stellar branches clearly
    hb = ax2.hexbin(
        star_data["g_r"],
        star_data["r"],
        gridsize=55,
        cmap="plasma",
        mincnt=1,
        bins="log"
    )
    cb = fig.colorbar(hb, ax=ax2)
    cb.set_label("Log10(Stellar Count)", fontsize=10, fontweight="bold")
    ax2.set_ylim(24.0, 14.0)  # Inverted y-axis
    ax2.set_title("Stellar-Only Empirical HR / Color-Magnitude Diagram", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Color Index $(g - r)$ [mag] (Surface Temperature: Blue -> Red)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Apparent Magnitude $r$ [mag]", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)

    # Annotate stellar branches
    ax2.annotate("Main Sequence\n(Dwarf Stars)", xy=(0.8, 19.5), xytext=(1.3, 17.5),
                 arrowprops=dict(facecolor="white", shrink=0.05, width=1, headwidth=5),
                 fontsize=9, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))
    ax2.annotate("Hot White Dwarfs\n(Sub-luminous / Blue)", xy=(0.1, 21.0), xytext=(-0.3, 19.0),
                 arrowprops=dict(facecolor="white", shrink=0.05, width=1, headwidth=5),
                 fontsize=9, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))
    ax2.annotate("Red Giant Branch", xy=(1.4, 15.5), xytext=(1.5, 14.5),
                 arrowprops=dict(facecolor="white", shrink=0.05, width=1, headwidth=5),
                 fontsize=9, fontweight="bold", color="white",
                 bbox=dict(boxstyle="round,pad=0.3", fc="black", alpha=0.7))

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved Hertzsprung-Russell diagram to {save_path}")


def plot_redshift_distribution(
    df: pd.DataFrame,
    save_path: str = "reports/figures/04_redshift_distribution.png"
):
    """
    Plot spectroscopic redshift distribution by class.
    Shows the dramatic astrophysical divergence between Stars (z ~ 0), Galaxies (z < 1), and Quasars (z up to 7).
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), dpi=300)

    # Panel 1: Full range (0 <= z <= 6)
    for cls in ["STAR", "GALAXY", "QSO"]:
        cls_z = df[df["class"] == cls]["redshift"]
        ax1.hist(
            cls_z,
            bins=60,
            range=(-0.01, 5.5),
            color=CLASS_COLORS[cls],
            label=f"{cls} (median={cls_z.median():.3f})",
            histtype="stepfilled",
            alpha=0.5,
            edgecolor=CLASS_COLORS[cls],
            linewidth=1.2,
            density=True
        )
    ax1.set_title("Full Spectroscopic Redshift Distribution", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Spectroscopic Redshift ($z$)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax1.legend(loc="upper right", frameon=True, fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Panel 2: Zoomed in near-zero range (-0.005 <= z <= 0.05) to highlight the stellar peak
    for cls in ["STAR", "GALAXY"]:
        cls_z = df[df["class"] == cls]["redshift"]
        ax2.hist(
            cls_z,
            bins=50,
            range=(-0.005, 0.05),
            color=CLASS_COLORS[cls],
            label=cls,
            histtype="stepfilled",
            alpha=0.55,
            edgecolor=CLASS_COLORS[cls],
            linewidth=1.2,
            density=True
        )
    ax2.set_title("Local Universe Zoom: Kinematics of Stars vs Nearby Galaxies", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Spectroscopic Redshift ($z$)", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Probability Density", fontsize=11, fontweight="bold")
    ax2.legend(loc="upper right", frameon=True, fontsize=10)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.annotate("Stellar Doppler Peak (v_rad << c, z ~ 0)", xy=(0.0001, 150), xytext=(0.01, 180),
                 arrowprops=dict(facecolor="black", shrink=0.05, width=1, headwidth=5),
                 fontsize=9, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved redshift distribution plot to {save_path}")


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    classes: List[str],
    model_name: str,
    save_path: str
):
    """
    Plot normalized and absolute confusion matrix heatmaps.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]:,}\n({cm_norm[i, j] * 100:.1f}%)"

    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        ax=ax,
        linewidths=1.0,
        linecolor="black"
    )
    ax.set_title(f"Confusion Matrix — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Predicted Astronomical Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("True Astronomical Class", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved confusion matrix heatmap to {save_path}")


def plot_feature_importance_bar(
    feature_names: List[str],
    importances: np.ndarray,
    model_name: str,
    top_n: int = 15,
    save_path: str = "reports/figures/05_feature_importance.png"
):
    """
    Plot top N astronomical features driving model predictions.
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices][::-1]
    top_values = importances[indices][::-1]

    fig, ax = plt.subplots(figsize=(9, 6.5), dpi=300)
    y_pos = np.arange(len(top_features))

    ax.barh(y_pos, top_values, color="#1f77b4", edgecolor="black", linewidth=1.0, height=0.65)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_features, fontsize=10, fontweight="bold")
    ax.set_xlabel("Relative Importance (MDI / Gini)", fontsize=11, fontweight="bold")
    ax.set_title(f"Top {top_n} Astronomical Features — {model_name}", fontsize=13, fontweight="bold", pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.5)

    for i, v in enumerate(top_values):
        ax.text(v + max(top_values) * 0.01, i, f"{v:.4f}", va="center", fontsize=9, fontweight="bold")

    ax.set_xlim(0, max(top_values) * 1.15)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    logger.info(f"Saved feature importance plot to {save_path}")

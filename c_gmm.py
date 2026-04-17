"""
GMM Eye-Gaze Analysis
=====================
Based on the methodology from:
  Sawahata et al. (2008) - "Determining comprehension and quality of
  TV programs using eye-gaze tracking", Pattern Recognition 41, 1610-1626.
 
This script fits Gaussian Mixture Models (GMMs) to 2D eye-gaze (x, y)
data pooled across participants for each bin, then computes entropy as a
measure of gaze dispersion.  Lower entropy = more focused gaze.
 
Expected input CSV format:
    participant_id, bin, x, y
    1, bin_1, 320.4, 240.1
    1, bin_1, 318.7, 241.5
    ...
    
    - participant_id : any integer or string label
    - bin            : label for the time-window / scene / question segment
    - x, y           : gaze coordinates in pixels (or degrees of visual angle)
    
If your data uses different column names, update COLUMN_NAMES below.
"""
 
# =============================================================================
# 0.  IMPORTS
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import chi2
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
 
# =============================================================================
# 1.  CONFIGURATION  – edit these to match your data
# =============================================================================
 
DATA_FILE = "your_data.csv"        # path to your CSV
 
COLUMN_NAMES = {                   # map to your actual column names
    "participant": "participant_id",
    "bin":         "bin",
    "x":           "x",
    "y":           "y",
}
 
MAX_COMPONENTS = 5                 # Sawahata et al. tested 1-5 mixtures
SCREEN_WIDTH   = 1920              # pixels – used for entropy grid & plots
SCREEN_HEIGHT  = 1080
GRID_POINTS    = 100               # resolution of the entropy integration grid
 
# =============================================================================
# 2.  LOAD DATA
# =============================================================================
 
def load_data(filepath: str) -> pd.DataFrame:
    """
    Read the CSV and rename columns to standard internal names.
    Drops rows where x or y is NaN (blink / tracking loss artefacts).
    """
    df = pd.read_csv(filepath)
    df = df.rename(columns={v: k for k, v in COLUMN_NAMES.items()})
    
    # Remove blink / missing-data rows
    df = df.dropna(subset=["x", "y"])
    
    print(f"Loaded {len(df)} gaze samples from {df['participant'].nunique()} "
          f"participants across {df['bin'].nunique()} bins.")
    return df
 
 
# =============================================================================
# 3.  FIT GMMs WITH BIC MODEL SELECTION
# =============================================================================
 
def fit_best_gmm(points: np.ndarray,
                 max_components: int = MAX_COMPONENTS) -> GaussianMixture:
    """
    Fit GMMs with 1 … max_components Gaussian components and select the
    best number of components using BIC (Bayesian Information Criterion).
 
    Sawahata et al. used BIC specifically because it penalises model
    complexity more than AIC, which prevents over-fitting when gaze data
    are noisy (head movements, blinks, measurement error).
 
    Parameters
    ----------
    points : np.ndarray, shape (N, 2)
        Pooled (x, y) gaze coordinates for one bin.
    max_components : int
        Maximum number of Gaussian components to try.
 
    Returns
    -------
    best_gmm : GaussianMixture
        Fitted GMM with the component count that minimised BIC.
    """
    best_bic = np.inf
    best_gmm = None
 
    for n in range(1, max_components + 1):
        gmm = GaussianMixture(
            n_components   = n,
            covariance_type= "spherical",   # isotropic, as in Sawahata eq.(8)
            n_init         = 10,            # multiple random initialisations
            max_iter       = 300,
            random_state   = 42,
        )
        gmm.fit(points)
        bic = gmm.bic(points)
 
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm
 
    return best_gmm
 
 
# =============================================================================
# 4.  COMPUTE ENTROPY OF A FITTED GMM
# =============================================================================
 
def compute_entropy(gmm: GaussianMixture,
                    width: int  = SCREEN_WIDTH,
                    height: int = SCREEN_HEIGHT,
                    n_grid: int = GRID_POINTS) -> float:
    """
    Numerically integrate the differential entropy of the GMM's probability
    density function (PDF) over the screen area.
 
        H = - ∫ p(x) * log(p(x)) dx
 
    This mirrors Sawahata et al. Eq. (17)-(18).
 
    A lower H means gaze is concentrated (viewers focused on the same region).
    A higher H means gaze is dispersed (viewers looking in different places).
 
    Parameters
    ----------
    gmm    : fitted GaussianMixture
    width  : screen width in pixels
    height : screen height in pixels
    n_grid : number of grid points per dimension for numerical integration
 
    Returns
    -------
    entropy : float  (in nats; multiply by log2(e) ≈ 1.4427 for bits)
    """
    # Build a regular grid across the screen
    xs = np.linspace(0, width,  n_grid)
    ys = np.linspace(0, height, n_grid)
    xx, yy = np.meshgrid(xs, ys)
    grid   = np.column_stack([xx.ravel(), yy.ravel()])
 
    # Evaluate log-probability on the grid
    log_p = gmm.score_samples(grid)   # shape: (n_grid^2,)
    p     = np.exp(log_p)
 
    # Pixel area element for the Riemann sum
    dx = xs[1] - xs[0]
    dy = ys[1] - ys[0]
    cell_area = dx * dy
 
    # H = - sum( p * log(p) ) * cell_area   [avoiding log(0)]
    mask    = p > 1e-300
    entropy = -np.sum(p[mask] * log_p[mask]) * cell_area
 
    return entropy
 
 
# =============================================================================
# 5.  PROCESS ALL BINS
# =============================================================================
 
def analyse_all_bins(df: pd.DataFrame) -> pd.DataFrame:
    """
    Loop over every unique bin, pool gaze data from all participants,
    fit the best GMM, and compute entropy.
 
    Returns a DataFrame with one row per bin containing:
        bin, n_samples, n_components, bic, entropy
    """
    results = []
 
    for bin_label, group in df.groupby("bin"):
        points = group[["x", "y"]].values
 
        # Skip if too few samples (Sawahata et al. found ~13 subjects minimum)
        if len(points) < 13:
            print(f"  [WARNING] Bin '{bin_label}' has only {len(points)} "
                  f"samples – skipping (need ≥13 for reliable GMM estimation).")
            continue
 
        # Fit GMM with BIC-based component selection
        best_gmm = fit_best_gmm(points)
        n_comp   = best_gmm.n_components
        bic      = best_gmm.bic(points)
 
        # Compute gaze entropy
        entropy  = compute_entropy(best_gmm)
 
        results.append({
            "bin":          bin_label,
            "n_samples":    len(points),
            "n_components": n_comp,
            "bic":          round(bic, 2),
            "entropy":      round(entropy, 4),
        })
 
        print(f"  Bin '{bin_label}': {len(points)} samples | "
              f"{n_comp} components | entropy = {entropy:.4f}")
 
    return pd.DataFrame(results)
 
 
# =============================================================================
# 6.  OPTIONAL – ADD COMPREHENSION SCORES & COMPUTE CORRELATION
# =============================================================================
 
def add_comprehension_and_correlate(results_df: pd.DataFrame,
                                     comprehension: dict) -> pd.DataFrame:
    """
    If you have a comprehension score per bin (e.g. % of participants who
    answered correctly), merge it with the entropy results and compute
    the Pearson correlation – replicating Sawahata et al. Figure 18.
 
    Parameters
    ----------
    results_df    : output of analyse_all_bins()
    comprehension : dict mapping bin label → correct-answer rate (0–100)
                    e.g. {"bin_1": 96, "bin_2": 57, ...}
 
    Returns
    -------
    merged DataFrame with a 'comprehension' column and printed correlation.
    """
    results_df["comprehension"] = results_df["bin"].map(comprehension)
    results_df = results_df.dropna(subset=["comprehension"])
 
    if len(results_df) >= 2:
        corr = results_df["entropy"].corr(results_df["comprehension"])
        print(f"\nPearson correlation (entropy vs comprehension): r = {corr:.4f}")
        print("  Negative r means lower entropy → higher comprehension "
              "(replicates Sawahata et al. finding of r ≈ −0.6)")
    return results_df
 
 
# =============================================================================
# 7.  VISUALISATION
# =============================================================================
 
def plot_gaze_distribution(df: pd.DataFrame,
                           bin_label: str,
                           gmm: GaussianMixture,
                           width:  int = SCREEN_WIDTH,
                           height: int = SCREEN_HEIGHT) -> None:
    """
    Plot the raw gaze scatter overlaid with the GMM probability density
    contours for a single bin – similar to Sawahata et al. Figure 16.
    """
    points = df[df["bin"] == bin_label][["x", "y"]].values
 
    # Evaluate PDF on a grid
    xs = np.linspace(0, width,  200)
    ys = np.linspace(0, height, 200)
    xx, yy = np.meshgrid(xs, ys)
    grid   = np.column_stack([xx.ravel(), yy.ravel()])
    log_p  = gmm.score_samples(grid)
    Z      = np.exp(log_p).reshape(len(ys), len(xs))
 
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#1a1a2e")
 
    # PDF heat-map
    cf = ax.contourf(xx, yy, Z, levels=20, cmap="plasma", alpha=0.7)
    plt.colorbar(cf, ax=ax, label="Probability density")
 
    # Raw gaze scatter
    ax.scatter(points[:, 0], points[:, 1],
               s=8, c="white", alpha=0.25, linewidths=0, label="Gaze points")
 
    # GMM component centres
    ax.scatter(gmm.means_[:, 0], gmm.means_[:, 1],
               s=120, c="cyan", marker="x", linewidths=2,
               label="GMM centres")
 
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)          # screen origin is top-left
    ax.set_xlabel("X (px)", color="white")
    ax.set_ylabel("Y (px)", color="white")
    ax.tick_params(colors="white")
    ax.set_title(f"Gaze distribution – {bin_label}  "
                 f"({gmm.n_components} components)",
                 color="white", fontsize=13)
    ax.legend(facecolor="#2a2a4e", labelcolor="white", fontsize=9)
    plt.tight_layout()
    plt.savefig(f"gaze_distribution_{bin_label}.png", dpi=150,
                facecolor=fig.get_facecolor())
    plt.show()
 
 
def plot_entropy_by_bin(results_df: pd.DataFrame) -> None:
    """
    Bar chart of entropy per bin – lets you see at a glance which bins had
    focused vs. dispersed gaze.
    """
    fig, ax = plt.subplots(figsize=(max(8, len(results_df)), 4))
    colours = plt.cm.RdYlGn_r(
        (results_df["entropy"] - results_df["entropy"].min()) /
        (results_df["entropy"].max() - results_df["entropy"].min() + 1e-9)
    )
    bars = ax.bar(results_df["bin"].astype(str),
                  results_df["entropy"],
                  color=colours, edgecolor="white", linewidth=0.5)
    ax.set_xlabel("Bin", fontsize=12)
    ax.set_ylabel("Entropy (nats)", fontsize=12)
    ax.set_title("Gaze Entropy per Bin\n"
                 "(red = dispersed gaze  |  green = focused gaze)", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig("entropy_by_bin.png", dpi=150)
    plt.show()
 
 
def plot_entropy_vs_comprehension(results_df: pd.DataFrame) -> None:
    """
    Scatter plot of entropy vs comprehension rate – replicates
    Sawahata et al. Figure 18.  Only runs if 'comprehension' column exists.
    """
    if "comprehension" not in results_df.columns:
        print("No comprehension data – skipping scatter plot.")
        return
 
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(results_df["entropy"], results_df["comprehension"],
               s=70, c="#e63946", edgecolors="black", linewidths=0.6, zorder=3)
 
    # Trend line
    m, b = np.polyfit(results_df["entropy"], results_df["comprehension"], 1)
    xline = np.linspace(results_df["entropy"].min(),
                        results_df["entropy"].max(), 100)
    ax.plot(xline, m * xline + b, "--", color="#457b9d", linewidth=1.5,
            label=f"Trend  (slope={m:.2f})")
 
    ax.set_xlabel("Entropy (nats)", fontsize=12)
    ax.set_ylabel("Comprehension (%)", fontsize=12)
    ax.set_title("Entropy vs Comprehension\n"
                 "(replicates Sawahata et al. Fig. 18)", fontsize=13)
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("entropy_vs_comprehension.png", dpi=150)
    plt.show()
 
 
# =============================================================================
# 8.  MAIN  – wire everything together
# =============================================================================
 
if __name__ == "__main__":
 
    # ── Step 1: Load your data ────────────────────────────────────────────────
    df = load_data(DATA_FILE)
 
    # ── Step 2: Fit GMMs and compute entropy for every bin ───────────────────
    print("\nFitting GMMs per bin …")
    results = analyse_all_bins(df)
    print("\nResults summary:")
    print(results.to_string(index=False))
    results.to_csv("gmm_results.csv", index=False)
    print("\nResults saved to gmm_results.csv")
 
    # ── Step 3 (optional): Add comprehension scores & correlate ──────────────
    # Replace the dict below with your actual per-bin comprehension scores
    # (percentage of participants who answered correctly).
    # Comment out this block if you have no comprehension data.
    comprehension_scores = {
        # "bin_1": 96,
        # "bin_2": 57,
        # "bin_3": 35,
        # ...
    }
    if comprehension_scores:
        results = add_comprehension_and_correlate(results, comprehension_scores)
 
    # ── Step 4: Visualise ────────────────────────────────────────────────────
    plot_entropy_by_bin(results)
 
    if comprehension_scores:
        plot_entropy_vs_comprehension(results)
 
    # Plot gaze distribution for the first bin as an example
    # (change "bin_1" to any bin label in your data)
    first_bin   = df["bin"].unique()[0]
    first_group = df[df["bin"] == first_bin][["x", "y"]].values
    best_gmm    = fit_best_gmm(first_group)
    plot_gaze_distribution(df, first_bin, best_gmm)
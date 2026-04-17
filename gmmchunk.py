"""
GMM Eye-Gaze Analysis — grav1_clean.csv
=========================================
Based on: Sawahata et al. (2008), Pattern Recognition 41, 1610-1626.

HOW TO USE
----------
This script is split into two modes, controlled by the RUN_MODE variable:

  RUN_MODE = "chunk"    → process one 1000-bin chunk and save a partial CSV
  RUN_MODE = "combine"  → merge all partial CSVs and generate the final plot

WORKFLOW
--------
1. Set RUN_MODE = "chunk" and CHUNK_INDEX = 0, then run.
2. Increment CHUNK_INDEX (1, 2, 3, …) and re-run for each chunk.
   There are 8 chunks total for 7143 bins (chunks 0-7).
3. Once all chunks are done, set RUN_MODE = "combine" and run once.
   This merges all partial CSVs into gmm_results_ALL.csv and plots entropy.
"""

# =============================================================================
# 0.  IMPORTS
# =============================================================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.mixture import GaussianMixture

# =============================================================================
# 1.  CONFIGURATION  ← edit these
# =============================================================================

DATA_FILE    = "/Users/amritajain/Downloads/whip3_clean.csv"    # path to your CSV
OUTPUT_DIR   = "/Users/amritajain/Downloads/gmm_chunks"         # folder where partial results are saved
FINAL_CSV    = "gmm_results_ALL.csv"
PLOT_FILE    = "entropy_by_bin.png"

# --- Run mode -----------------------------------------------------------------
RUN_MODE     = "combine"   # "chunk"  or  "combine"
CHUNK_INDEX  = 7         # 0-based; increment each run when RUN_MODE="chunk"
CHUNK_SIZE   = 1000      # bins per chunk

# --- GMM / screen settings ----------------------------------------------------
MAX_COMPONENTS = 7
SCREEN_WIDTH   = 1920
SCREEN_HEIGHT  = 1080
GRID_POINTS    = 100     # resolution for entropy integration (lower = faster)

# --- Column mapping (CSV col name → internal name) ----------------------------
COLUMN_NAMES = {
    "participant": "pid",
    "bin":         "bin",
    "x":           "x",
    "y":           "y",
}

# =============================================================================
# 2.  LOAD & PREPARE DATA
# =============================================================================

def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath)
    df = df.rename(columns={v: k for k, v in COLUMN_NAMES.items()})
    df = df.dropna(subset=["x", "y"])
    print(f"Loaded {len(df):,} gaze samples | "
          f"{df['participant'].nunique()} participants | "
          f"{df['bin'].nunique()} bins")
    return df

# =============================================================================
# 3.  FIT GMM WITH BIC MODEL SELECTION
# =============================================================================

def fit_best_gmm(points: np.ndarray,
                 max_components: int = MAX_COMPONENTS) -> GaussianMixture:
    """
    Fit GMMs with 1…max_components and return the one with lowest BIC.
    Uses spherical covariance (isotropic), as in Sawahata et al. Eq.(8).
    """
    best_bic = np.inf
    best_gmm = None

    for n in range(1, max_components + 1):
        gmm = GaussianMixture(
            n_components    = n,
            covariance_type = "spherical",
            n_init          = 10,
            max_iter        = 300,
            random_state    = 42,
        )
        gmm.fit(points)
        bic = gmm.bic(points)
        if bic < best_bic:
            best_bic = bic
            best_gmm = gmm

    return best_gmm

# =============================================================================
# 4.  COMPUTE GMM ENTROPY
# =============================================================================

def compute_entropy(gmm: GaussianMixture,
                    width:  int = SCREEN_WIDTH,
                    height: int = SCREEN_HEIGHT,
                    n_grid: int = GRID_POINTS) -> float:
    """
    Numerically integrate H = -∫ p(x) log p(x) dx over the screen area.
    Mirrors Sawahata et al. Eq. (17)-(18).
    Lower H = more focused gaze; higher H = more dispersed gaze.
    """
    xs   = np.linspace(0, width,  n_grid)
    ys   = np.linspace(0, height, n_grid)
    xx, yy = np.meshgrid(xs, ys)
    grid = np.column_stack([xx.ravel(), yy.ravel()])

    log_p     = gmm.score_samples(grid)
    p         = np.exp(log_p)
    cell_area = (xs[1] - xs[0]) * (ys[1] - ys[0])

    mask    = p > 1e-300
    entropy = -np.sum(p[mask] * log_p[mask]) * cell_area
    return entropy

# =============================================================================
# 5.  ANALYSE A LIST OF BINS
# =============================================================================

def analyse_bins(df: pd.DataFrame, bin_labels) -> pd.DataFrame:
    """
    Fit GMMs and compute entropy for a given list of bin labels.
    Skips bins with fewer than 13 gaze samples.
    """
    results = []
    total   = len(bin_labels)

    for i, bin_label in enumerate(bin_labels, 1):
        group  = df[df["bin"] == bin_label]
        points = group[["x", "y"]].values

        if len(points) < 13:
            print(f"  [{i}/{total}] Bin {bin_label}: only {len(points)} samples – skipped.")
            continue

        gmm     = fit_best_gmm(points)
        entropy = compute_entropy(gmm)

        results.append({
            "bin":          bin_label,
            "n_samples":    len(points),
            "n_components": gmm.n_components,
            "bic":          round(gmm.bic(points), 2),
            "entropy":      round(entropy, 4),
        })

        if i % 50 == 0 or i == total:
            print(f"  [{i}/{total}] Bin {bin_label}: "
                  f"{len(points)} samples | {gmm.n_components} components | "
                  f"entropy = {entropy:.4f}")

    return pd.DataFrame(results)

# =============================================================================
# 6.  PLOT ENTROPY BY BIN
# =============================================================================

def plot_entropy_by_bin(results_df: pd.DataFrame,
                        save_path: str = PLOT_FILE) -> None:
    """
    Bar chart of entropy per bin, colour-coded from green (focused) to red
    (dispersed).  Bins are sorted by their numeric index.
    """
    df_sorted = results_df.sort_values("bin").reset_index(drop=True)

    norm = (df_sorted["entropy"] - df_sorted["entropy"].min()) / \
           (df_sorted["entropy"].max() - df_sorted["entropy"].min() + 1e-9)
    colours = plt.cm.RdYlGn_r(norm)

    fig, ax = plt.subplots(figsize=(max(12, len(df_sorted) // 20), 5))
    ax.bar(df_sorted["bin"].astype(str), df_sorted["entropy"],
           color=colours, edgecolor="none", linewidth=0)

    ax.set_xlabel("Bin index", fontsize=12)
    ax.set_ylabel("Entropy (nats)", fontsize=12)
    ax.set_title("Gaze Entropy per Bin  (red = dispersed | green = focused)",
                 fontsize=13)

    # Only label every N-th tick so the x-axis stays readable
    tick_step = max(1, len(df_sorted) // 40)
    tick_positions = range(0, len(df_sorted), tick_step)
    ax.set_xticks([df_sorted["bin"].astype(str).iloc[p] for p in tick_positions])
    ax.set_xticklabels(
        [str(df_sorted["bin"].iloc[p]) for p in tick_positions],
        rotation=45, ha="right", fontsize=8
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Plot saved to {save_path}")

# =============================================================================
# 7.  MAIN
# =============================================================================

if __name__ == "__main__":

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── MODE A: process one chunk ─────────────────────────────────────────────
    if RUN_MODE == "chunk":

        df         = load_data(DATA_FILE)
        all_bins   = sorted(df["bin"].unique())
        total_bins = len(all_bins)
        n_chunks   = (total_bins + CHUNK_SIZE - 1) // CHUNK_SIZE

        start = CHUNK_INDEX * CHUNK_SIZE
        end   = min(start + CHUNK_SIZE, total_bins)

        if start >= total_bins:
            print(f"CHUNK_INDEX {CHUNK_INDEX} is out of range. "
                  f"There are only {n_chunks} chunks (0–{n_chunks-1}).")
        else:
            chunk_bins = all_bins[start:end]
            print(f"\n── Chunk {CHUNK_INDEX + 1}/{n_chunks}: "
                  f"bins {all_bins[start]} → {all_bins[end-1]} "
                  f"({len(chunk_bins)} bins) ──")

            results = analyse_bins(df, chunk_bins)

            out_path = os.path.join(OUTPUT_DIR,
                                    f"gmm_chunk_{CHUNK_INDEX:03d}.csv")
            results.to_csv(out_path, index=False)
            print(f"\nChunk {CHUNK_INDEX} saved → {out_path}  "
                  f"({len(results)} rows)")
            print(f"\nNext step: set CHUNK_INDEX = {CHUNK_INDEX + 1} and re-run,")
            print(f"or set RUN_MODE = 'combine' when all {n_chunks} chunks are done.")

    # ── MODE B: combine all chunks and plot ───────────────────────────────────
    elif RUN_MODE == "combine":

        chunk_files = sorted([
            os.path.join(OUTPUT_DIR, f)
            for f in os.listdir(OUTPUT_DIR)
            if f.startswith("gmm_chunk_") and f.endswith(".csv")
        ])

        if not chunk_files:
            print(f"No chunk CSVs found in '{OUTPUT_DIR}/'. "
                  "Run in 'chunk' mode first.")
        else:
            print(f"Found {len(chunk_files)} chunk files – combining …")
            combined = pd.concat(
                [pd.read_csv(f) for f in chunk_files],
                ignore_index=True
            )
            combined = combined.sort_values("bin").reset_index(drop=True)
            combined.to_csv(FINAL_CSV, index=False)
            print(f"Combined results saved → {FINAL_CSV}  "
                  f"({len(combined)} bins total)")
            print(combined.describe())

            plot_entropy_by_bin(combined, save_path=PLOT_FILE)

    else:
        print(f"Unknown RUN_MODE '{RUN_MODE}'. Set to 'chunk' or 'combine'.")
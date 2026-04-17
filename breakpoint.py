"""
Entropy Breakpoint & Regime Detection
======================================
Detects changepoints in per-bin GMM entropy (from frgmm_results_*.csv)
using PELT with an RBF kernel, then labels each regime with summary stats.

Requirements:
    pip install ruptures pandas numpy matplotlib scipy
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.ndimage import uniform_filter1d
import ruptures as rpt

# =============================================================================
# 1.  CONFIGURATION
# =============================================================================

CSV_PATH       = "/Users/amritajain/Downloads/whipgmm_results_3.csv"   # path to your GMM results CSV
CLIP_DURATION  = 5 * 60                  # total clip length in seconds (5 min)
SMOOTH_WINDOW  = 7                       # bins to average for noise reduction
                                         # (set to 1 to disable)

# PELT parameters
PELT_MODEL     = "rbf"    # "rbf" detects distribution shifts (best for entropy)
                           # alternatives: "l2" (mean shifts), "l1" (robust)
PELT_PENALTY   = 9        # higher = fewer breakpoints; tune this first
                           # try 1–10; plot results and adjust

OUTPUT_PLOT    = "/Users/amritajain/Downloads/whip3entropy_regimes.png"

# =============================================================================
# 2.  LOAD DATA
# =============================================================================

def load_entropy(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.sort_values("bin").reset_index(drop=True)
    print(f"Loaded {len(df)} bins | "
          f"entropy range: {df['entropy'].min():.3f} – {df['entropy'].max():.3f}")
    return df


# =============================================================================
# 3.  SMOOTH SIGNAL
# =============================================================================

def smooth_signal(entropy: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return entropy.copy()
    return uniform_filter1d(entropy, size=window)


# =============================================================================
# 4.  DETECT BREAKPOINTS WITH PELT
# =============================================================================

def detect_breakpoints(signal: np.ndarray, penalty: float, model: str) -> list[int]:
    """
    Run PELT changepoint detection.

    Returns a list of bin *indices* (into the signal array) where each new
    regime begins. The final value (len(signal)) is excluded — it's a
    ruptures convention meaning 'end of signal', not a real changepoint.
    """
    algo = rpt.Pelt(model=model, min_size=10, jump=1).fit(signal.reshape(-1, 1))
    result = algo.predict(pen=penalty)

    # ruptures always appends len(signal) as a sentinel — remove it
    breakpoints = result[:-1]
    print(f"PELT found {len(breakpoints)} breakpoints "
          f"(penalty={penalty}, model='{model}')")
    return breakpoints


# =============================================================================
# 5.  BUILD REGIME TABLE
# =============================================================================

def build_regimes(df: pd.DataFrame,
                  breakpoints: list[int],
                  clip_duration: float) -> pd.DataFrame:
    """
    Given a list of breakpoint indices, slice the dataframe into regimes
    and compute summary statistics for each.
    """
    n_bins   = len(df)
    # regime boundaries as bin indices: 0, bp1, bp2, ..., n_bins
    edges    = [0] + breakpoints + [n_bins]
    bin_dur  = clip_duration / n_bins   # seconds per bin

    records = []
    for i in range(len(edges) - 1):
        start_idx = edges[i]
        end_idx   = edges[i + 1]
        chunk     = df.iloc[start_idx:end_idx]

        start_bin = int(chunk["bin"].iloc[0])
        end_bin   = int(chunk["bin"].iloc[-1])
        start_sec = start_bin * bin_dur
        end_sec   = (end_bin + 1) * bin_dur

        mean_e = chunk["entropy"].mean()
        std_e  = chunk["entropy"].std()
        trend  = np.polyfit(np.arange(len(chunk)), chunk["entropy"].values, 1)[0]

        # label regime by entropy level relative to global stats
        global_mean = df["entropy"].mean()
        global_std  = df["entropy"].std()
        if mean_e < global_mean - 0.5 * global_std:
            label = "focused"
        elif mean_e > global_mean + 0.5 * global_std:
            label = "dispersed"
        else:
            label = "moderate"

        records.append({
            "regime":      i + 1,
            "start_bin":   start_bin,
            "end_bin":     end_bin,
            "start_time":  _fmt_time(start_sec),
            "end_time":    _fmt_time(end_sec),
            "duration_s":  round(end_sec - start_sec, 1),
            "n_bins":      len(chunk),
            "mean_entropy": round(mean_e, 4),
            "std_entropy":  round(std_e, 4),
            "trend":        round(trend, 5),   # positive = rising entropy
            "label":        label,
        })

    return pd.DataFrame(records)


def _fmt_time(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


# =============================================================================
# 6.  PLOT
# =============================================================================

REGIME_COLORS = {
    "focused":    "#9FE1CB",   # teal-100
    "moderate":   "#B5D4F4",   # blue-100
    "dispersed":  "#F5C4B3",   # coral-100
}

def plot_regimes(df: pd.DataFrame,
                 smoothed: np.ndarray,
                 regimes: pd.DataFrame,
                 breakpoints: list[int],
                 save_path: str) -> None:

    fig, ax = plt.subplots(figsize=(16, 5))

    # shade regime backgrounds
    for _, row in regimes.iterrows():
        ax.axvspan(row["start_bin"], row["end_bin"],
                   color=REGIME_COLORS[row["label"]], alpha=0.35, lw=0)

    # raw entropy (faint)
    ax.plot(df["bin"], df["entropy"],
            color="#B4B2A9", lw=0.8, alpha=0.6, label="Raw entropy")

    # smoothed entropy
    ax.plot(df["bin"], smoothed,
            color="#185FA5", lw=1.8, label=f"Smoothed (w={SMOOTH_WINDOW})")

    # breakpoint vertical lines
    for bp in breakpoints:
        ax.axvline(df["bin"].iloc[bp], color="#D85A30",
                   lw=1.2, ls="--", alpha=0.8)

    # regime mean lines
    for _, row in regimes.iterrows():
        ax.hlines(row["mean_entropy"],
                  row["start_bin"], row["end_bin"],
                  colors="#2C2C2A", lw=1.5, ls=":")

    ax.set_xlabel("Bin index", fontsize=12)
    ax.set_ylabel("Entropy (nats)", fontsize=12)
    ax.set_title("Gaze entropy — PELT breakpoints & regimes", fontsize=13)

    legend_patches = [
        mpatches.Patch(color=REGIME_COLORS["focused"],    label="Focused"),
        mpatches.Patch(color=REGIME_COLORS["moderate"],   label="Moderate"),
        mpatches.Patch(color=REGIME_COLORS["dispersed"],  label="Dispersed"),
    ]
    ax.legend(handles=legend_patches + [
        plt.Line2D([0],[0], color="#B4B2A9", lw=0.8, label="Raw"),
        plt.Line2D([0],[0], color="#185FA5", lw=1.8, label="Smoothed"),
        plt.Line2D([0],[0], color="#D85A30", lw=1.2, ls="--", label="Breakpoint"),
        plt.Line2D([0],[0], color="#2C2C2A", lw=1.5, ls=":", label="Regime mean"),
    ], loc="upper right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.show()
    print(f"Plot saved → {save_path}")


# =============================================================================
# 7.  MAIN
# =============================================================================

if __name__ == "__main__":

    # --- load ---
    df      = load_entropy(CSV_PATH)
    entropy = df["entropy"].values

    # --- smooth ---
    smoothed = smooth_signal(entropy, SMOOTH_WINDOW)

    # --- detect ---
    breakpoints = detect_breakpoints(smoothed, PELT_PENALTY, PELT_MODEL)

    # --- regimes ---
    regimes = build_regimes(df, breakpoints, CLIP_DURATION)

    print("\n── Regime summary ──────────────────────────────────────────────")
    print(regimes.to_string(index=False))
    print()

    # --- export regimes CSV ---
    regimes.to_csv("/Users/amritajain/Downloads/whip3regimes.csv", index=False)
    print("Regimes saved → regimes.csv")

    # --- export breakpoints CSV ---
    bin_dur = CLIP_DURATION / len(df)
    bp_records = []
    for bp in breakpoints:
        bin_idx = int(df["bin"].iloc[bp])
        bp_records.append({
            "breakpoint_index": bp,
            "bin":              bin_idx,
            "time":             _fmt_time(bin_idx * bin_dur),
            "entropy_before":   round(df["entropy"].iloc[max(0, bp - 1)], 4),
            "entropy_after":    round(df["entropy"].iloc[min(len(df) - 1, bp)], 4),
            "delta":            round(
                df["entropy"].iloc[min(len(df) - 1, bp)] -
                df["entropy"].iloc[max(0, bp - 1)], 4
            ),
        })

    bp_df = pd.DataFrame(bp_records)
    bp_df.to_csv("/Users/amritajain/Downloads/whip3breakpoints.csv", index=False)
    print("Breakpoints saved → breakpoints.csv")

    print("\n── Breakpoint summary ──────────────────────────────────────────")
    print(bp_df.to_string(index=False))

    # --- plot ---
    plot_regimes(df, smoothed, regimes, breakpoints, OUTPUT_PLOT)
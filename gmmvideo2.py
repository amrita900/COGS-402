import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

# ── Config ──────────────────────────────────────────────────────────────
BIN_DURATION_MS  = 42
BIN_DURATION_S   = 0.042
SOURCE_VIDEO     = "/Users/amritajain/Downloads/G_clip1.mp4"       # ← change this
ENTROPY_CSV      = "/Users/amritajain/Downloads/gravgmm_results_1.csv"
OUTPUT_VIDEO     = "/Users/amritajain/Downloads/grav1_with_entropy.mp4"
SIDEBAR_WIDTH    = 210                    # pixels wide for the entropy bar

# ── Load entropy ─────────────────────────────────────────────────────────
df_entropy     = pd.read_csv(ENTROPY_CSV)
bin_indices    = df_entropy["bin"].values
entropy_values = df_entropy["entropy"].values
e_min, e_max   = entropy_values.min(), entropy_values.max()
e_mean         = entropy_values.mean()
e_std          = entropy_values.std()

# ── Map bin_index → entropy (fast lookup) ────────────────────────────────
bin_to_entropy = dict(zip(bin_indices, entropy_values))

# ── Open source video ────────────────────────────────────────────────────
cap     = cv2.VideoCapture(SOURCE_VIDEO)
fps     = cap.get(cv2.CAP_PROP_FPS)
width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

out_width = width + SIDEBAR_WIDTH

writer = cv2.VideoWriter(
    OUTPUT_VIDEO,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (out_width, height)
)

# ── Pre-render the static entropy timeline sidebar background ─────────────
def make_sidebar_bg(entropy_values, bin_indices, height, sidebar_width, e_min, e_max, e_mean, e_std):
    """
    Renders a tall thin plot: entropy over time (rotated 90°).
    Returns a BGR uint8 image of shape (height, sidebar_width, 3).
    """
    fig, ax = plt.subplots(figsize=(sidebar_width / 100, height / 100), dpi=100)
    fig.patch.set_facecolor("#111111")
    ax.set_facecolor("#111111")

    times = bin_indices * BIN_DURATION_S

    ax.fill_betweenx(times, entropy_values, e_min, alpha=0.4, color="steelblue")
    ax.plot(entropy_values, times, color="steelblue", linewidth=2.1)

    # threshold lines
    ax.axvline(e_mean,         color="orange", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.axvline(e_mean + e_std, color="red",    linestyle="--", linewidth=0.6, alpha=0.6)
    ax.axvline(e_mean - e_std, color="green",  linestyle="--", linewidth=0.6, alpha=0.6)

    ax.set_xlim(e_min, e_max)
    ax.set_ylim(times.max(), 0)   # top = 0s, bottom = end of clip
    ax.axis("off")

    fig.tight_layout(pad=0)
    fig.canvas.draw()

    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    w_px, h_px = fig.canvas.get_width_height()
    actual_h = len(buf) // (w_px * 4)
    img = buf.reshape(actual_h, w_px, 4)[:, :, :3]
    plt.close(fig)

    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img_bgr = cv2.resize(img_bgr, (sidebar_width, height))
    return img_bgr


print("Pre-rendering entropy sidebar...")
sidebar_bg = make_sidebar_bg(
    entropy_values, bin_indices, height, SIDEBAR_WIDTH, e_min, e_max, e_mean, e_std
)


def draw_sidebar(sidebar_bg, current_time_s, total_time_s, height, sidebar_width):
    """Composite the current-time indicator line onto the sidebar."""
    sidebar = sidebar_bg.copy()

    # Current position as fraction of total height
    y_pos = int((current_time_s / total_time_s) * height)
    y_pos = max(0, min(height - 1, y_pos))

    # Draw indicator line + glow
    cv2.line(sidebar, (0, y_pos), (sidebar_width, y_pos), (255, 255, 255), 2)
    cv2.line(sidebar, (0, y_pos), (sidebar_width, y_pos), (200, 200, 255), 1)

    # Small label showing current time
    mins = int(current_time_s // 60)
    secs = current_time_s % 60
    label = f"{mins}m{secs:04.1f}s"
    cv2.putText(
        sidebar, label,
        (2, max(y_pos - 5, 12)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.28, (255, 255, 255), 1, cv2.LINE_AA
    )

    return sidebar


# ── Total duration of the clip ────────────────────────────────────────────
total_time_s = bin_indices.max() * BIN_DURATION_S

# ── Process video frame by frame ─────────────────────────────────────────
print(f"Processing {n_frames} frames...")
frame_num = 0
bar_width = 40

while True:
    ret, frame = cap.read()
    if not ret:
        break

    current_time_s = frame_num / fps

    # Find the closest bin for this frame
    current_bin = int(current_time_s / BIN_DURATION_S)
    entropy_now = bin_to_entropy.get(current_bin, e_mean)

    # Draw sidebar with moving indicator
    sidebar = draw_sidebar(sidebar_bg, current_time_s, total_time_s, height, SIDEBAR_WIDTH)

    # Highlight current entropy value on sidebar with a colored dot
    y_pos = int((current_time_s / total_time_s) * height)
    y_pos = max(0, min(height - 1, y_pos))

    # Color the dot by entropy level: green (low) → red (high)
    t = (entropy_now - e_min) / (e_max - e_min)
    dot_color = (
        int((1 - t) * 50),    # B
        int((1 - t) * 200),   # G
        int(t * 255),         # R
    )
    cv2.circle(sidebar, (SIDEBAR_WIDTH // 2, y_pos), 9, dot_color, -1)
    cv2.circle(sidebar, (SIDEBAR_WIDTH // 2, y_pos), 12, (255, 255, 255), 1)

    # Combine frame + sidebar
    combined = np.hstack([frame, sidebar])
    writer.write(combined)

    # Progress bar
    frame_num += 1
    filled  = int(bar_width * frame_num / n_frames)
    bar     = "█" * filled + "░" * (bar_width - filled)
    print(f"\r  [{bar}] {frame_num}/{n_frames}  {100*frame_num/n_frames:5.1f}%", end="", flush=True)

cap.release()
writer.release()
print(f"\n\nDone! Saved to: {OUTPUT_VIDEO}")
print(f"  Resolution : {out_width}×{height}  (original + {SIDEBAR_WIDTH}px sidebar)")
print(f"  Duration   : {n_frames/fps:.1f}s")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cv2
import os

# ── Config ──────────────────────────────────────────────────────────────
BIN_DURATION_MS = 42
BIN_DURATION_S  = 0.042
SOURCE_VIDEO    = "/Users/amritajain/Downloads/G_clip1.mp4"   # ← change this
OUT_DIR         = "/Users/amritajain/Downloads"

# ── Load entropy directly from your CSV ──────────────────────────────────
df_entropy = pd.read_csv("/Users/amritajain/Downloads/gravgmm_results_1.csv")
# columns: bin, n_samples, n_components, bic, entropy

bin_indices    = df_entropy["bin"].values      # 7191 values, 0 → 7190
entropy_values = df_entropy["entropy"].values  # aligned 1:1

# ── Map to timestamps ────────────────────────────────────────────────────
def map_entropy(bin_indices, entropy_values, bin_dur_s=BIN_DURATION_S):
    segments = []
    for bin_idx, entropy in zip(bin_indices, entropy_values):
        start_s = bin_idx * bin_dur_s
        end_s   = (bin_idx + 1) * bin_dur_s
        segments.append({
            "bin_index" : bin_idx,
            "start_sec" : round(start_s, 4),
            "end_sec"   : round(end_s, 4),
            "timestamp" : f"{int(start_s//60):02d}m{start_s%60:06.3f}s",
            "entropy"   : entropy,
        })
    return pd.DataFrame(segments)

seg = map_entropy(bin_indices, entropy_values)

# ── Inspect ──────────────────────────────────────────────────────────────
print(f"Bins mapped    : {len(seg)}")
print(f"Time coverage  : 0s → {seg['end_sec'].max():.2f}s ({seg['end_sec'].max()/60:.2f} min)")
print(f"Missing bins   : {7200 - len(seg)} ({(7200 - len(seg)) * BIN_DURATION_MS}ms)")
print(f"\nEntropy stats  :\n{seg['entropy'].describe().round(4)}")

print("\nTOP 10 HIGH entropy (dispersed gaze):")
print(seg.nlargest(10, "entropy")[["bin_index", "timestamp", "entropy"]].to_string(index=False))

print("\nTOP 10 LOW entropy (focused gaze):")
print(seg.nsmallest(10, "entropy")[["bin_index", "timestamp", "entropy"]].to_string(index=False))

# ── Plot ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 4))
ax.plot(seg["start_sec"], seg["entropy"], color="steelblue", linewidth=0.8)
ax.fill_between(seg["start_sec"], seg["entropy"], alpha=0.3, color="steelblue")

mean, std = seg["entropy"].mean(), seg["entropy"].std()
ax.axhline(mean,       color="orange", linestyle="--", linewidth=1, label=f"Mean ({mean:.3f})")
ax.axhline(mean + std, color="red",    linestyle="--", linewidth=1, label=f"+1σ ({mean+std:.3f})")
ax.axhline(mean - std, color="green",  linestyle="--", linewidth=1, label=f"-1σ ({mean-std:.3f})")

ax.set_xticks(range(0, 310, 30))
ax.set_xticklabels([f"{s//60}m{s%60:02d}s" for s in range(0, 310, 30)])
ax.set_xlabel("Time in clip")
ax.set_ylabel("Entropy")
ax.set_title("Gaze Entropy over 5-minute clip (42ms bins)")
ax.legend()
plt.tight_layout()
plt.savefig("entropy_timeline.png", dpi=150)
plt.show()

# ── Extract clips (OpenCV) ───────────────────────────────────────────────
def extract_clip_cv2(video_path, start_sec, end_sec, label, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)

    cap    = cv2.VideoCapture(video_path)
    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = int(start_sec * fps)
    end_frame   = int(end_sec * fps)

    out_path = f"{out_dir}/{label}.mp4"
    writer = cv2.VideoWriter(
        out_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    for _ in range(end_frame - start_frame):
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)

    cap.release()
    writer.release()
    print(f"  Saved: {out_path}  ({start_sec:.3f}s → {end_sec:.3f}s)")

# ── Extract top 5 high + low entropy clips ───────────────────────────────
padding      = 0.5
max_clip_end = seg["end_sec"].max()

print("\nExtracting HIGH entropy clips...")
for _, row in seg.nlargest(5, "entropy").iterrows():
    extract_clip_cv2(
        SOURCE_VIDEO,
        max(0, row["start_sec"] - padding),
        min(max_clip_end, row["end_sec"] + padding),
        f"HIGH_bin{row['bin_index']:04d}_{row['timestamp']}"
    )

print("\nExtracting LOW entropy clips...")
for _, row in seg.nsmallest(5, "entropy").iterrows():
    extract_clip_cv2(
        SOURCE_VIDEO,
        max(0, row["start_sec"] - padding),
        min(max_clip_end, row["end_sec"] + padding),
        f"LOW_bin{row['bin_index']:04d}_{row['timestamp']}"
    )

print("\nDone! All clips saved to:", OUT_DIR)
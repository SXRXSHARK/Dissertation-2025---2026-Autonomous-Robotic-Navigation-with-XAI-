#!/usr/bin/env python3
import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAMP = "20260422_015024"
LIVE_ROOT = Path(f"/home/saras/slam_ws/datasets/live_prepared_{STAMP}/samples")
OUT_DIR = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}/chapter7_figures/live_retraining_samples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LABELS = ["Hole_1", "Hole_9", "Hole_10", "Section_1"]

for label in TARGET_LABELS:
    label_dir = LIVE_ROOT / label
    if not label_dir.is_dir():
        print(f"Missing label dir: {label_dir}")
        continue

    npy_files = sorted(label_dir.glob("*.npy"))
    if not npy_files:
        print(f"No samples for {label}")
        continue

    sample_path = npy_files[0]
    d = np.load(sample_path, allow_pickle=True).item()
    pts = np.asarray(d["points"], dtype=np.float32)

    fig = plt.figure(figsize=(9,7))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(pts[:,0], pts[:,1], pts[:,2], s=8, alpha=0.8)
    ax.set_title(f"Live retraining sample: {label}", fontsize=15)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    out_path = OUT_DIR / f"live_sample_{label}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved:", out_path)

print("Done.")
print("Output dir:", OUT_DIR)

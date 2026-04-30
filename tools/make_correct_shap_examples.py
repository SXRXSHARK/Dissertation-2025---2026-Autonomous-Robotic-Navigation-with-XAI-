#!/usr/bin/env python3
import json
import math
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAMP = "20260422_015024"

XAI_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_eval_retrained_{STAMP}/xai")
OUT_DIR = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}/chapter7_figures/correct_shap_examples")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Choose labels you want examples for
TARGET_LABELS = ["Hole_1", "Hole_9", "Hole_10", "Section_1"]

def pick_text(d, keys, default="Unknown"):
    for key in keys:
        if key in d:
            try:
                v = d[key]
                if isinstance(v, np.ndarray):
                    if v.shape == ():
                        v = v.item()
                    else:
                        v = v.reshape(-1)[0]
                txt = str(v).strip()
                if txt:
                    return txt
            except Exception:
                pass
    return default

def pick_scalar(d, keys, default=None):
    for key in keys:
        if key in d:
            try:
                v = np.asarray(d[key]).reshape(-1)[0]
                v = float(v)
                if math.isfinite(v):
                    return v
            except Exception:
                pass
    return default

def normalize_xyz(xyz):
    xyz = np.asarray(xyz, dtype=np.float32)
    xyz = xyz[:, :3]
    center = xyz.mean(axis=0)
    centered = xyz - center[None, :]
    radius = float(np.max(np.linalg.norm(centered, axis=1)))
    if not math.isfinite(radius) or radius <= 1e-8:
        radius = 1.0
    return centered / radius

def pick_xyz(d):
    for key in [
        "xyz_norm",
        "xyz_clustered_norm",
        "xyz_cropped_norm",
        "xyz_aligned_norm",
        "xyz_clustered",
        "xyz_cropped",
        "xyz_aligned",
        "xyz",
        "points",
    ]:
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    if "norm" in key:
                        return arr[:, :3]
                    return normalize_xyz(arr[:, :3])
            except Exception:
                pass
    return None

def pick_shap(d, n_expected):
    for key in [
        "point_abs_pred",
        "point_abs",
        "point_shap_abs",
        "shap_abs",
        "point_importance",
        "point_contrib_abs",
    ]:
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32).reshape(-1)
                if arr.size == n_expected:
                    return arr
            except Exception:
                pass
    return None

best_for_label = {}

for npz_path in sorted(XAI_DIR.glob("*.npz")):
    try:
        d = np.load(npz_path, allow_pickle=True)
        expected_region = pick_text(d, ["expected_region", "expected_class", "target_region", "true_class"])
        predicted_class = pick_text(d, ["predicted_class", "predicted_region", "pred_class", "top1_class"])
        confidence = pick_scalar(d, [
            "pred_confidence", "prediction_confidence", "confidence",
            "top1_confidence", "top1_conf", "accepted_confidence"
        ], default=0.0)

        if expected_region != predicted_class:
            continue
        if TARGET_LABELS and expected_region not in TARGET_LABELS:
            continue

        xyz = pick_xyz(d)
        if xyz is None:
            continue

        shap_vals = pick_shap(d, len(xyz))
        if shap_vals is None:
            continue

        current = best_for_label.get(expected_region)
        if current is None or confidence > current["confidence"]:
            best_for_label[expected_region] = {
                "path": npz_path,
                "xyz": xyz,
                "shap": shap_vals,
                "confidence": confidence,
                "label": expected_region,
            }
    except Exception as e:
        print(f"Skipping {npz_path.name}: {e}")

for label, item in sorted(best_for_label.items()):
    xyz = item["xyz"]
    shap_vals = item["shap"]
    conf = item["confidence"]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    sc = ax.scatter(xyz[:,0], xyz[:,1], xyz[:,2], c=shap_vals, cmap="viridis", s=22, alpha=0.85)
    plt.colorbar(sc, label="Per-point |SHAP|", pad=0.08)

    ax.set_title(f"SHAP explanation (correct prediction): {label} -> {label}\nconfidence={conf:.4f}", fontsize=15)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")

    out_path = OUT_DIR / f"correct_shap_{label}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("Saved:", out_path)

print("Done.")
print("Correct SHAP output dir:", OUT_DIR)

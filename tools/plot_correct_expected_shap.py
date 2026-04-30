#!/usr/bin/env python3
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAMP = "20260422_015024"

# Post-retraining XAI folder
XAI_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_eval_retrained_{STAMP}/xai")

# Output folder
OUT_DIR = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}/chapter7_figures/correct_expected_shap")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Change this list to make more correct SHAP plots
TARGET_LABELS = ["Hole_10"]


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
                text = str(v).strip()
                if text:
                    return text
            except Exception:
                pass
    return default


def pick_scalar(d, keys, default=float("nan")):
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
    if xyz.ndim != 2 or xyz.shape[1] < 3 or xyz.shape[0] == 0:
        return None
    xyz = xyz[:, :3]
    center = xyz.mean(axis=0)
    centered = xyz - center[None, :]
    radius = float(np.max(np.linalg.norm(centered, axis=1)))
    if not math.isfinite(radius) or radius <= 1e-8:
        radius = 1.0
    return centered / radius


def pick_xyz(d):
    # Prefer original-space arrays if available, so the image looks like your earlier figures
    for key in (
        "xyz_clustered",
        "xyz_cropped",
        "xyz_aligned",
        "xyz_norm",
        "xyz_clustered_norm",
        "xyz_cropped_norm",
        "xyz_aligned_norm",
        "xyz",
        "points",
    ):
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    return arr[:, :3], key
            except Exception:
                pass
    return None, None


def pick_shap(d, n_expected):
    for key in (
        "point_abs_pred",
        "point_abs",
        "point_shap_abs",
        "shap_abs",
        "point_importance",
        "point_contrib_abs",
    ):
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32).reshape(-1)
                if arr.size == n_expected:
                    return arr, key
            except Exception:
                pass
    return None, None


def find_best_correct_sample(label):
    best = None
    for npz_path in sorted(XAI_DIR.glob("*.npz")):
        try:
            d = np.load(npz_path, allow_pickle=True)

            expected_label = pick_text(
                d,
                ["expected_region", "expected_class", "target_region", "true_class"],
                default="Unknown",
            )
            predicted_label = pick_text(
                d,
                ["predicted_class", "predicted_region", "pred_class", "top1_class"],
                default="Unknown",
            )

            if expected_label != label:
                continue
            if predicted_label != label:
                continue

            xyz, xyz_key = pick_xyz(d)
            if xyz is None:
                continue

            shap_vals, shap_key = pick_shap(d, len(xyz))
            if shap_vals is None:
                continue

            conf = pick_scalar(
                d,
                [
                    "pred_confidence",
                    "prediction_confidence",
                    "confidence",
                    "top1_confidence",
                    "top1_conf",
                    "accepted_confidence",
                    "pred_prob",
                    "probability",
                ],
                default=float("nan"),
            )

            candidate = {
                "path": npz_path,
                "expected": expected_label,
                "predicted": predicted_label,
                "xyz": xyz,
                "shap": shap_vals,
                "confidence": conf,
                "xyz_key": xyz_key,
                "shap_key": shap_key,
            }

            # Keep the highest-confidence correct example
            if best is None:
                best = candidate
            else:
                old_conf = best["confidence"]
                new_conf = candidate["confidence"]
                if (not math.isfinite(old_conf) and math.isfinite(new_conf)) or (
                    math.isfinite(old_conf) and math.isfinite(new_conf) and new_conf > old_conf
                ):
                    best = candidate

        except Exception:
            pass

    return best


for label in TARGET_LABELS:
    sample = find_best_correct_sample(label)

    if sample is None:
        print(f"No correct SHAP sample found for {label}")
        continue

    xyz = sample["xyz"]
    shap_vals = sample["shap"]
    conf = sample["confidence"]

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        c=shap_vals,
        cmap="viridis",
        s=26,
        alpha=0.9,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.08)
    cbar.set_label("Per-point |SHAP|", fontsize=14)

    if math.isfinite(conf):
        title = f"SHAP explanation (expected class): {label} -> {label}\nconfidence={conf:.4f}"
    else:
        title = f"SHAP explanation (expected class): {label} -> {label}"

    ax.set_title(title, fontsize=20, pad=18)
    ax.set_xlabel("X", fontsize=16, labelpad=10)
    ax.set_ylabel("Y", fontsize=16, labelpad=10)
    ax.set_zlabel("Z", fontsize=16, labelpad=10)
    ax.tick_params(labelsize=12)

    # Match the visual style of your earlier figures
    ax.view_init(elev=30, azim=-60)

    out_path = OUT_DIR / f"correct_expected_shap_{label}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path}")
    print(f"  source npz : {sample['path']}")
    print(f"  xyz key    : {sample['xyz_key']}")
    print(f"  shap key   : {sample['shap_key']}")
    if math.isfinite(conf):
        print(f"  confidence : {conf:.4f}")

print("Done.")
print(f"Output dir: {OUT_DIR}")

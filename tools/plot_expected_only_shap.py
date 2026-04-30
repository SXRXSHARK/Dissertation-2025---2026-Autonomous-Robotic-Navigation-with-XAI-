#!/usr/bin/env python3
import math
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAMP = "20260422_015024"

# Use post-retraining XAI files by default
XAI_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_collect_retrain_{STAMP}/xai")

OUT_DIR = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}/chapter7_figures/expected_only_shap")
OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_LABELS = [f"Hole_{i}" for i in range(1, 21)] + [f"Section_{i}" for i in range(1, 5)]


def maybe_load_sidecar_json(npz_path):
    sidecar = Path(npz_path).with_suffix(".json")
    if sidecar.is_file():
        try:
            with open(sidecar, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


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


def try_denorm(arr, d):
    try:
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] < 3:
            return None

        centroid = None
        scale = None

        if "centroid" in d:
            c = np.asarray(d["centroid"], dtype=np.float32).reshape(-1)
            if c.size >= 3:
                centroid = c[:3]

        if "scale" in d:
            scale = float(np.asarray(d["scale"]).reshape(-1)[0])

        if centroid is not None and math.isfinite(scale) and scale > 0:
            return arr[:, :3] * scale + centroid[None, :]
    except Exception:
        pass

    return None


def pick_xyz_consistent(d):
    for key in ("xyz_clustered", "xyz_cropped", "xyz_aligned", "xyz"):
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    return arr[:, :3], key
            except Exception:
                pass

    for key in ("xyz_norm", "xyz_clustered_norm", "xyz_cropped_norm", "xyz_aligned_norm", "points"):
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    denorm = try_denorm(arr[:, :3], d)
                    if denorm is not None:
                        return denorm, f"{key}_denorm"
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


def load_sample(npz_path):
    try:
        d = np.load(npz_path, allow_pickle=True)
        sidecar = maybe_load_sidecar_json(npz_path)

        expected_label = pick_text(
            d,
            ["expected_region", "expected_class", "target_region", "true_class"],
            default=str(sidecar.get("expected_region", "Unknown")).strip() or "Unknown",
        )
        predicted_label = pick_text(
            d,
            ["predicted_class", "predicted_region", "pred_class", "top1_class"],
            default=str(sidecar.get("predicted_class", sidecar.get("predicted_region", "Unknown"))).strip() or "Unknown",
        )

        xyz, xyz_key = pick_xyz_consistent(d)
        if xyz is None:
            return None

        shap_vals, shap_key = pick_shap(d, len(xyz))
        if shap_vals is None:
            return None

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
            default=float(sidecar.get("confidence", float("nan"))),
        )

        return {
            "path": str(npz_path),
            "expected": expected_label,
            "predicted": predicted_label,
            "xyz": xyz,
            "xyz_key": xyz_key,
            "shap": shap_vals,
            "shap_key": shap_key,
            "confidence": conf,
        }
    except Exception:
        return None


def best_sample_for_expected_label(label):
    best = None

    for npz_path in sorted(XAI_DIR.glob("*.npz")):
        sample = load_sample(npz_path)
        if sample is None:
            continue
        if sample["expected"] != label:
            continue

        if best is None:
            best = sample
        else:
            old_conf = best["confidence"]
            new_conf = sample["confidence"]
            if (not math.isfinite(old_conf) and math.isfinite(new_conf)) or (
                math.isfinite(old_conf) and math.isfinite(new_conf) and new_conf > old_conf
            ):
                best = sample

    return best


def plot_sample(sample, out_path):
    xyz = sample["xyz"]
    shap_vals = sample["shap"]
    expected_label = sample["expected"]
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
        title = f"SHAP explanation (expected class): {expected_label}\nconfidence={conf:.4f}"
    else:
        title = f"SHAP explanation (expected class): {expected_label}"

    ax.set_title(title, fontsize=20, pad=18)
    ax.set_xlabel("X", fontsize=16, labelpad=10)
    ax.set_ylabel("Y", fontsize=16, labelpad=10)
    ax.set_zlabel("Z", fontsize=16, labelpad=10)
    ax.tick_params(labelsize=12)
    ax.view_init(elev=30, azim=-60)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


saved = 0
missing = []

summary_lines = []
summary_lines.append("Expected-only SHAP generation summary")
summary_lines.append("=" * 72)
summary_lines.append("")

for label in TARGET_LABELS:
    sample = best_sample_for_expected_label(label)

    if sample is None:
        missing.append(label)
        print(f"No expected-only SHAP sample found for {label}")
        summary_lines.append(f"{label} -> missing")
        summary_lines.append("")
        continue

    out_path = OUT_DIR / f"expected_only_shap_{label}.png"
    plot_sample(sample, out_path)
    saved += 1

    print(f"Saved: {out_path}")
    print(f"  source npz : {sample['path']}")
    print(f"  predicted  : {sample['predicted']}")
    print(f"  xyz key    : {sample['xyz_key']}")
    print(f"  shap key   : {sample['shap_key']}")
    if math.isfinite(sample["confidence"]):
        print(f"  confidence : {sample['confidence']:.4f}")

    summary_lines.append(f"{label}")
    summary_lines.append(f"  file       : {out_path}")
    summary_lines.append(f"  source npz : {sample['path']}")
    summary_lines.append(f"  predicted  : {sample['predicted']}")
    summary_lines.append(f"  xyz key    : {sample['xyz_key']}")
    summary_lines.append(f"  shap key   : {sample['shap_key']}")
    if math.isfinite(sample["confidence"]):
        summary_lines.append(f"  confidence : {sample['confidence']:.4f}")
    summary_lines.append("")
    summary_lines.append("-" * 72)
    summary_lines.append("")

summary_lines.append(f"Saved figures : {saved}")
summary_lines.append(f"Missing labels: {len(missing)}")
summary_lines.append("")

if missing:
    summary_lines.append("Missing labels:")
    for label in missing:
        summary_lines.append(f"- {label}")

summary_path = OUT_DIR / "summary.txt"
with open(summary_path, "w") as f:
    f.write("\n".join(summary_lines) + "\n")

print("\nDone.")
print(f"Saved figures : {saved}")
print(f"Missing labels: {len(missing)}")
print(f"Output dir    : {OUT_DIR}")
print(f"Summary file  : {summary_path}")

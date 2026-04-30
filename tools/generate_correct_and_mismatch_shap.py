#!/usr/bin/env python3
import csv
import json
import math
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAMP = "20260422_015024"

# Post-retraining run: use this for CORRECT examples
POST_XAI_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_eval_retrained_{STAMP}/xai")

# Pre-retraining run: use this for MISMATCH examples
PRE_XAI_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_collect_retrain_{STAMP}/xai")

BASE_OUT = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}/chapter7_figures")
CORRECT_OUT = BASE_OUT / "correct_shap_all_labels"
MISMATCH_OUT = BASE_OUT / "mismatch_shap_all_labels"
CORRECT_OUT.mkdir(parents=True, exist_ok=True)
MISMATCH_OUT.mkdir(parents=True, exist_ok=True)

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
                val = np.asarray(d[key]).reshape(-1)[0]
                val = float(val)
                if math.isfinite(val):
                    return val
            except Exception:
                pass
    return default


def get_xyz_for_plot(d):
    # Prefer real/aligned coordinates first
    for key in [
        "xyz_aligned",
        "xyz_cropped",
        "xyz_clustered",
        "xyz",
        "points",
    ]:
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    return arr[:, :3], key
            except Exception:
                pass

    # Fall back to de-normalising xyz_norm
    for key in ["xyz_norm", "xyz_clustered_norm", "xyz_cropped_norm", "xyz_aligned_norm"]:
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if not (arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0):
                    continue
                xyz = arr[:, :3]

                centroid = None
                scale = None

                if "centroid" in d:
                    try:
                        centroid = np.asarray(d["centroid"], dtype=np.float32).reshape(-1)[:3]
                    except Exception:
                        centroid = None
                if "scale" in d:
                    try:
                        scale = float(np.asarray(d["scale"]).reshape(-1)[0])
                    except Exception:
                        scale = None

                if centroid is not None and scale is not None and math.isfinite(scale) and scale > 0:
                    xyz_denorm = xyz * scale + centroid[None, :]
                    return xyz_denorm, key + "_denorm"

                return xyz, key
            except Exception:
                pass

    return None, None


def get_shap_values(d, n_points):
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
                vals = np.asarray(d[key], dtype=np.float32).reshape(-1)
                if vals.size == n_points:
                    return vals, key
            except Exception:
                pass
    return None, None


def load_candidates(xai_dir):
    rows = []
    if not xai_dir.is_dir():
        return rows

    for npz_path in sorted(xai_dir.glob("*.npz")):
        try:
            d = np.load(npz_path, allow_pickle=True)
            sidecar = maybe_load_sidecar_json(npz_path)

            expected_region = pick_text(
                d,
                ["expected_region", "expected_class", "target_region", "true_class"],
                default=str(sidecar.get("expected_region", "Unknown")).strip() or "Unknown",
            )
            predicted_region = pick_text(
                d,
                ["predicted_class", "predicted_region", "pred_class", "top1_class"],
                default=str(sidecar.get("predicted_class", sidecar.get("predicted_region", "Unknown"))).strip() or "Unknown",
            )

            confidence = pick_scalar(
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

            xyz, xyz_key = get_xyz_for_plot(d)
            if xyz is None:
                continue

            shap_vals, shap_key = get_shap_values(d, len(xyz))
            if shap_vals is None:
                continue

            rows.append({
                "npz_path": npz_path,
                "expected_region": expected_region,
                "predicted_region": predicted_region,
                "confidence": confidence,
                "xyz": xyz,
                "shap_vals": shap_vals,
                "xyz_key": xyz_key,
                "shap_key": shap_key,
            })
        except Exception as e:
            print(f"Skipping {npz_path.name}: {e}")

    return rows


def save_plot(row, out_path, mode="correct"):
    xyz = row["xyz"]
    shap_vals = row["shap_vals"]
    exp_label = row["expected_region"]
    pred_label = row["predicted_region"]
    conf = row["confidence"]

    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    sc = ax.scatter(
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        c=shap_vals,
        cmap="viridis",
        s=28,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.08, shrink=0.8)
    cbar.set_label("Per-point |SHAP|", fontsize=16)
    cbar.ax.tick_params(labelsize=12)

    if mode == "correct":
        title = f"SHAP explanation (expected class): {exp_label} -> {pred_label}\nconfidence={conf:.4f}"
    else:
        title = f"SHAP explanation (predicted class): {exp_label} -> {pred_label}\nconfidence={conf:.4f}"

    ax.set_title(title, fontsize=22, pad=22)
    ax.set_xlabel("X", fontsize=16, labelpad=12)
    ax.set_ylabel("Y", fontsize=16, labelpad=12)
    ax.set_zlabel("Z", fontsize=16, labelpad=12)
    ax.tick_params(axis="both", which="major", labelsize=12)

    # Similar look to your earlier plots
    ax.view_init(elev=28, azim=-58)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def choose_best_correct(rows, label):
    candidates = [r for r in rows if r["expected_region"] == label and r["predicted_region"] == label]
    if not candidates:
        return None
    candidates.sort(key=lambda r: (-(r["confidence"] if math.isfinite(r["confidence"]) else -1.0), str(r["npz_path"])))
    return candidates[0]


def choose_best_mismatch(rows, label):
    candidates = [r for r in rows if r["expected_region"] == label and r["predicted_region"] != label]
    if not candidates:
        return None
    candidates.sort(key=lambda r: (-(r["confidence"] if math.isfinite(r["confidence"]) else -1.0), str(r["npz_path"])))
    return candidates[0]


def write_index_csv(index_rows, out_csv):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "label",
            "expected_region",
            "predicted_region",
            "confidence",
            "source_npz",
            "xyz_key",
            "shap_key",
            "output_png",
        ])
        for r in index_rows:
            w.writerow(r)


def main():
    print("Loading correct candidates from:", POST_XAI_DIR)
    correct_rows = load_candidates(POST_XAI_DIR)

    print("Loading mismatch candidates from:", PRE_XAI_DIR)
    mismatch_rows = load_candidates(PRE_XAI_DIR)

    correct_index = []
    mismatch_index = []

    # ---- Correct images ----
    for label in TARGET_LABELS:
        best = choose_best_correct(correct_rows, label)
        if best is None:
            print(f"[CORRECT] No correct example found for {label}")
            continue

        out_png = CORRECT_OUT / f"correct_shap_{label}.png"
        save_plot(best, out_png, mode="correct")
        print(f"[CORRECT] Saved {out_png}")

        correct_index.append([
            label,
            best["expected_region"],
            best["predicted_region"],
            f"{best['confidence']:.6f}" if math.isfinite(best["confidence"]) else "",
            str(best["npz_path"]),
            best["xyz_key"],
            best["shap_key"],
            str(out_png),
        ])

    # ---- Mismatch images ----
    for label in TARGET_LABELS:
        best = choose_best_mismatch(mismatch_rows, label)
        if best is None:
            print(f"[MISMATCH] No mismatch example found for {label}")
            continue

        out_png = MISMATCH_OUT / f"mismatch_shap_{label}_to_{best['predicted_region']}.png"
        save_plot(best, out_png, mode="mismatch")
        print(f"[MISMATCH] Saved {out_png}")

        mismatch_index.append([
            label,
            best["expected_region"],
            best["predicted_region"],
            f"{best['confidence']:.6f}" if math.isfinite(best["confidence"]) else "",
            str(best["npz_path"]),
            best["xyz_key"],
            best["shap_key"],
            str(out_png),
        ])

    write_index_csv(correct_index, CORRECT_OUT / "correct_shap_index.csv")
    write_index_csv(mismatch_index, MISMATCH_OUT / "mismatch_shap_index.csv")

    print("\nDone.")
    print("Correct SHAP output dir : ", CORRECT_OUT)
    print("Mismatch SHAP output dir: ", MISMATCH_OUT)


if __name__ == "__main__":
    main()

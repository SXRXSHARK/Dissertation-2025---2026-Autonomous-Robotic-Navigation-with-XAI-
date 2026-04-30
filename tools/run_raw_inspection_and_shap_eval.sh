#!/usr/bin/env bash
set -eo pipefail

export COLCON_TRACE="${COLCON_TRACE-}"
export AMENT_TRACE_SETUP_FILES="${AMENT_TRACE_SETUP_FILES-}"

# Do NOT use the venv for ros2 run wrappers
unset VIRTUAL_ENV || true
unset PYTHONHOME || true
unset PYTHONNOUSERSITE || true

# Keep Python clean and system-based
export PATH="/usr/bin:/bin:/usr/sbin:/sbin:$PATH"
export PYTHONPATH="$HOME/.local/lib/python3.10/site-packages"

# ROS setup scripts are not always safe under inherited nounset
set +u
unset AMENT_PYTHON_EXECUTABLE || true
source /opt/ros/humble/setup.bash
source /home/saras/slam_ws/install/setup.bash
set -u

/usr/bin/python3 - <<'PY'
import sys
print("python =", sys.executable)

import torch
print("torch ok:", torch.__file__)

import open3d
print("open3d ok:", open3d.__file__)

import coverage
print("coverage ok:", coverage.__file__)

cov_types = getattr(coverage, "types", None)
if cov_types is None:
    class _CoverageTypes:
        pass
    coverage.types = _CoverageTypes()
    cov_types = coverage.types

if not hasattr(cov_types, "Tracer"):
    tracer_alias = getattr(cov_types, "TTracer", None)
    if tracer_alias is not None:
        setattr(cov_types, "Tracer", tracer_alias)
    else:
        class _DummyTracer:
            pass
        setattr(cov_types, "Tracer", _DummyTracer)

import shap
print("shap ok:", shap.__file__)

import matplotlib
print("matplotlib ok:", matplotlib.__file__)
PY

echo "python3 path: $(which python3)"
/usr/bin/python3 -c "import sys; print('system python =', sys.executable)"

# -----------------------------------------------------------------------------
# USER SETTINGS
# -----------------------------------------------------------------------------
BASE_MODEL_PATH="/home/saras/slam_ws/pt_runs/run7/best.pt"
TRAIN_SCRIPT="/home/saras/slam_ws/tools/train_point_transformer_classifier.py"
REGIONS_JSON="/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json"
POSE_IN="/drone/odom"
POSE_MODE="odom"

# Optional: set this to an already-prepared clean dataset root that contains:
#   splits.yaml, label_to_id.json, and .npy dict samples compatible with
#   train_point_transformer_classifier.py.
# Leave blank to train on live-only data.
CLEAN_PREPARED_DATA_ROOT=""

# Future-run collection prefix. The script will aggregate ALL matching runs.
COLLECT_PREFIX="collect_retrain"
COLLECT_GLOB="/home/saras/slam_ws/logs/live_inference_clouds_${COLLECT_PREFIX}_*"

# Gemini consolidated run-level summaries
RUN_GEMINI=true

# Threshold rule: even 1 mismatch is enough to justify retraining again
RETRAIN_ON_MISMATCH_GTE=1

# Confidence policy
COLLECTION_ACCEPT_CONF=0.70
EVALUATION_ACCEPT_CONF=0.70

# Training hyperparameters
TRAIN_EPOCHS=25
TRAIN_BATCH_SIZE=16
TRAIN_LR=5e-4
TRAIN_WEIGHT_DECAY=1e-4
TRAIN_DIM=96
TRAIN_DEPTH=6
TRAIN_K=16
TRAIN_NUM_WORKERS=4
TRAIN_PATIENCE=10
TRAIN_DROPOUT=0.3

STAMP="$(date +%Y%m%d_%H%M%S)"
COLLECT_RUN_NAME="${COLLECT_PREFIX}_${STAMP}"
EVAL_RUN_NAME="eval_retrained_${STAMP}"

NEW_MODEL_DIR="/home/saras/slam_ws/pt_runs/retrain_${STAMP}"
LIVE_PREPARED_ROOT="/home/saras/slam_ws/datasets/live_prepared_${STAMP}"
MERGED_PREPARED_ROOT="/home/saras/slam_ws/datasets/merged_prepared_${STAMP}"
NEW_MODEL_PATH="${NEW_MODEL_DIR}/best.pt"

mkdir -p "${NEW_MODEL_DIR}" "${LIVE_PREPARED_ROOT}" "${MERGED_PREPARED_ROOT}"

INSPECTION_PID=""
FOLLOWER_PID=""
MISSION_PID=""
CURRENT_DEBUG_DIR=""
CURRENT_OUT_DIR=""
CURRENT_XAI_DIR=""
CURRENT_PLOT_DATA_DIR=""
CURRENT_IMAGE_OUT_DIR=""
CURRENT_AI_TEXT_DIR=""
CURRENT_MISSION_LOG=""
CURRENT_MISSION_STOP_FLAG=""

COLLECT_DEBUG_DIR=""
COLLECT_OUT_DIR=""
EVAL_DEBUG_DIR=""
EVAL_OUT_DIR=""
COLLECT_SUMMARY_JSON=""
EVAL_SUMMARY_JSON=""
COLLECT_GEMINI_SUMMARY=""
EVAL_GEMINI_SUMMARY=""

# Retrain decision mode:
#   ask  = prompt after collection results
#   auto = use mismatch rule as normal
#   yes  = always retrain
#   no   = never retrain after collection
RETRAIN_DECISION_MODE="ask"
XAI_MODE="always"
# -----------------------------------------------------------------------------
# TABLE 4 VERIFICATION SETTINGS
# -----------------------------------------------------------------------------
TABLE4_T1_ATTENTION_THRESHOLD=0.20
TABLE4_T2_CONF_WEIGHT_THRESHOLD=0.50
TABLE4_T3_VARIANCE_THRESHOLD=0.05
TABLE4_T4_RMSE_THRESHOLD=0.30
TABLE4_T5_COVERAGE_THRESHOLD=0.50

# -----------------------------------------------------------------------------
# HELPERS
# -----------------------------------------------------------------------------
graceful_stop() {
  local pid="$1"
  [[ -z "${pid}" ]] && return 0

  kill -INT "${pid}" 2>/dev/null || true
  for _ in {1..20}; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      return 0
    fi
    sleep 0.2
  done

  kill "${pid}" 2>/dev/null || true
  wait "${pid}" 2>/dev/null || true
}

stop_ros_nodes() {
  set +e
  graceful_stop "${MISSION_PID}"
  graceful_stop "${FOLLOWER_PID}"
  graceful_stop "${INSPECTION_PID}"

  pkill -f waypoint_mission_node || true
  pkill -f inspection_classifier_node || true
  pkill -f waypoint_follower_node || true

  INSPECTION_PID=""
  FOLLOWER_PID=""
  MISSION_PID=""
}

full_cleanup() {
  set +e
  stop_ros_nodes

  pkill -f gzserver || true
  pkill -f gzclient || true
  pkill -f "ign gazebo" || true
  pkill -f "gz sim" || true
  pkill -f rviz2 || true
}
trap full_cleanup EXIT

require_alive() {
  local name="$1"
  local pid="$2"
  if ! kill -0 "${pid}" 2>/dev/null; then
    echo "${name} exited unexpectedly."
    exit 1
  fi
}

postprocess_xai() {
  local out_dir="$1"
  local xai_dir="$2"
  local plot_data_dir="$3"
  local image_out_dir="$4"
  local ai_text_dir="$5"
  local run_gemini="$6"
  local run_label="$7"
  local accept_conf_threshold="$8"
  local compare_summary_json="${9:-}"

  mkdir -p "${plot_data_dir}" "${image_out_dir}" "${ai_text_dir}"

  local summary_csv="${out_dir}/mismatch_summary.csv"
  local summary_json="${out_dir}/mismatch_summary.json"
  local summary_txt="${out_dir}/mismatch_summary.txt"
  local matlab_script="${out_dir}/plot_mismatches_matlab.m"
  local gemini_summary_txt="${ai_text_dir}/${run_label}_gemini_summary.txt"

  echo "Summarising saved SHAP mismatch results and extracting plot data..."
  /usr/bin/python3 - <<PY
import csv
import json
import math
import os
import re
from collections import Counter, defaultdict

import numpy as np

xai_dir = "${xai_dir}"
plot_data_dir = "${plot_data_dir}"
image_out_dir = "${image_out_dir}"
summary_csv = "${summary_csv}"
summary_json = "${summary_json}"
summary_txt = "${summary_txt}"
run_label = "${run_label}"
accept_conf_threshold = float("${accept_conf_threshold}")
retrain_threshold = int("${RETRAIN_ON_MISMATCH_GTE}")
out_dir = "${out_dir}"
mission_log_path = os.path.join(out_dir, "waypoint_mission_stdout.log")

os.makedirs(plot_data_dir, exist_ok=True)
os.makedirs(image_out_dir, exist_ok=True)

def pick_text(d, keys, default="Unknown"):
    for key in keys:
        if key in d:
            try:
                value = d[key]
                if isinstance(value, np.ndarray):
                    if value.shape == ():
                        value = value.item()
                    else:
                        value = value.reshape(-1)[0]
                text = str(value).strip()
                if text:
                    return text, key
            except Exception:
                pass
    return default, None

def pick_scalar(d, keys, default=float("nan")):
    for key in keys:
        if key in d:
            try:
                value = np.asarray(d[key]).reshape(-1)[0]
                value = float(value)
                if math.isfinite(value):
                    return value, key
            except Exception:
                pass
    return default, None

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
    return (centered / radius).astype(np.float32)

def pick_xyz(d):
    for key in (
        "xyz_norm",
        "xyz_clustered_norm",
        "xyz_cropped_norm",
        "xyz_aligned_norm",
        "xyz_clustered",
        "xyz_cropped",
        "xyz_aligned",
        "xyz",
        "points",
    ):
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32)
                if arr.ndim == 2 and arr.shape[1] >= 3 and arr.shape[0] > 0:
                    if "norm" in key:
                        return arr[:, :3].astype(np.float32), key
                    norm = normalize_xyz(arr[:, :3])
                    if norm is not None:
                        return norm, key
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

def maybe_load_sidecar_json(npz_path):
    sidecar = os.path.splitext(npz_path)[0] + ".json"
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def parse_shap_recovery_from_mission_log(mission_log_path):
    summary = {
        "mission_log": mission_log_path,
        "rescan_cases": 0,
        "fixed_by_shap": 0,
        "not_fixed_by_shap": 0,
        "fix_rate": None,
        "cases": [],
    }

    if not os.path.isfile(mission_log_path):
        return summary

    start_wp_re = re.compile(
        r"Starting waypoint\s+(\\d+)/(\\d+)\\s+\\|\\s+([^|]+)\\s+\\|\\s+([^|]+)\\s+\\|\\s+expected=([^|]+)\\s+\\|"
    )
    rescan_start_re = re.compile(r"Starting rescan at\\s+([^:]+):")
    rescan_success_early_re = re.compile(r"Rescan succeeded early at\\s+([^:]+):")
    rescan_success_final_re = re.compile(r"Rescan validation succeeded at\\s+([^;]+);")

    current = None

    def finalize_case(case):
        if not case or not case.get("had_rescan", False):
            return

        outcome = "fixed_by_shap" if case.get("rescan_success", False) else "not_fixed_by_shap"
        case["outcome"] = outcome

        summary["rescan_cases"] += 1
        if outcome == "fixed_by_shap":
            summary["fixed_by_shap"] += 1
        else:
            summary["not_fixed_by_shap"] += 1

        summary["cases"].append(case)

    with open(mission_log_path, "r", errors="ignore") as f:
        for raw_line in f:
            line = raw_line.strip()

            m = start_wp_re.search(line)
            if m:
                finalize_case(current)
                current = {
                    "waypoint_seq": int(m.group(1)),
                    "waypoint_total": int(m.group(2)),
                    "bag": m.group(3).strip(),
                    "waypoint_name": m.group(4).strip(),
                    "expected_region": m.group(5).strip(),
                    "had_rescan": False,
                    "rescan_attempts": 0,
                    "rescan_success": False,
                    "success_mode": "",
                }
                continue

            if current is None:
                continue

            m = rescan_start_re.search(line)
            if m and m.group(1).strip() == current["expected_region"]:
                current["had_rescan"] = True
                current["rescan_attempts"] += 1
                continue

            m = rescan_success_early_re.search(line)
            if m and m.group(1).strip() == current["expected_region"]:
                current["had_rescan"] = True
                current["rescan_success"] = True
                current["success_mode"] = "early"
                continue

            m = rescan_success_final_re.search(line)
            if m and m.group(1).strip() == current["expected_region"]:
                current["had_rescan"] = True
                current["rescan_success"] = True
                current["success_mode"] = "final"
                continue

    finalize_case(current)

    if summary["rescan_cases"] > 0:
        summary["fix_rate"] = float(summary["fixed_by_shap"]) / float(summary["rescan_cases"])

    return summary

xai_files = []
if os.path.isdir(xai_dir):
    xai_files = sorted(
        os.path.join(xai_dir, f)
        for f in os.listdir(xai_dir)
        if f.endswith(".npz")
    )

records = []
pair_counts = Counter()
pair_confidences = defaultdict(list)
confidence_values = []

for path in xai_files:
    try:
        d = np.load(path, allow_pickle=True)
        sidecar = maybe_load_sidecar_json(path)

        expected_region, _ = pick_text(
            d,
            ["expected_region", "expected_class", "target_region", "true_class"],
            default=str(sidecar.get("expected_region", "Unknown")).strip() or "Unknown",
        )
        predicted_class, _ = pick_text(
            d,
            ["predicted_class", "predicted_region", "pred_class", "top1_class"],
            default=str(sidecar.get("predicted_class", sidecar.get("predicted_region", "Unknown"))).strip() or "Unknown",
        )

        xyz_norm, xyz_key = pick_xyz(d)
        if xyz_norm is None:
            continue

        shap_vals, shap_key = pick_shap(d, len(xyz_norm))
        if shap_vals is None:
            continue

        confidence, conf_key = pick_scalar(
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

        expected_confidence, exp_conf_key = pick_scalar(
            d,
            [
                "expected_confidence",
                "expected_class_confidence",
                "true_class_confidence",
                "expected_prob",
            ],
            default=float(sidecar.get("expected_confidence", float("nan"))),
        )

        if expected_region == predicted_class:
            continue

        sample_id = os.path.splitext(os.path.basename(path))[0]
        plot_csv = os.path.join(plot_data_dir, f"{sample_id}.csv")
        plot_png = os.path.join(image_out_dir, f"{sample_id}.png")

        out = np.column_stack((xyz_norm[:, 0], xyz_norm[:, 1], xyz_norm[:, 2], shap_vals))
        np.savetxt(plot_csv, out, delimiter=",", header="X,Y,Z,SHAP", comments="")

        record = {
            "sample_id": sample_id,
            "expected_region": expected_region,
            "predicted_class": predicted_class,
            "confidence": None if not math.isfinite(confidence) else float(confidence),
            "expected_confidence": None if not math.isfinite(expected_confidence) else float(expected_confidence),
            "xai_npz": path,
            "plot_csv": plot_csv,
            "plot_png": plot_png,
            "xyz_key": xyz_key,
            "shap_key": shap_key,
            "confidence_key": conf_key or "",
            "expected_confidence_key": exp_conf_key or "",
        }
        records.append(record)

        pair_key = f"{expected_region} -> {predicted_class}"
        pair_counts[pair_key] += 1
        if math.isfinite(confidence):
            pair_confidences[pair_key].append(float(confidence))
            confidence_values.append(float(confidence))
    except Exception as e:
        print(f"Skipping {os.path.basename(path)} due to error: {e}")

records = sorted(records, key=lambda r: (r["expected_region"], r["predicted_class"], r["sample_id"]))

with open(summary_csv, "w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "sample_id",
            "expected_region",
            "predicted_class",
            "confidence",
            "expected_confidence",
            "xai_npz",
            "plot_csv",
            "plot_png",
            "xyz_key",
            "shap_key",
            "confidence_key",
            "expected_confidence_key",
        ],
    )
    writer.writeheader()
    writer.writerows(records)

pair_summary = []
for pair_key, count in sorted(pair_counts.items()):
    confs = pair_confidences.get(pair_key, [])
    avg_conf = float(np.mean(confs)) if confs else None
    med_conf = float(np.median(confs)) if confs else None
    expected_region, predicted_class = [x.strip() for x in pair_key.split("->", 1)]
    pair_summary.append({
        "expected_region": expected_region,
        "predicted_class": predicted_class,
        "count": int(count),
        "avg_confidence": avg_conf,
        "median_confidence": med_conf,
    })

num_at_or_above_threshold = 0
for r in records:
    c = r["confidence"]
    if c is not None and c >= accept_conf_threshold:
        num_at_or_above_threshold += 1

shap_rescan_summary = parse_shap_recovery_from_mission_log(mission_log_path)

summary = {
    "run_label": run_label,
    "xai_dir": xai_dir,

    # Frame/file-level count
    "mismatch_frame_count": len(records),

    # Unique mission-level mismatch count
    "unique_mismatch_cases": int(shap_rescan_summary.get("rescan_cases", 0)),

    "total_xai_files_seen": len(xai_files),
    "accept_conf_threshold": accept_conf_threshold,
    "num_mismatch_frames_at_or_above_threshold": num_at_or_above_threshold,
    "average_confidence": float(np.mean(confidence_values)) if confidence_values else None,
    "median_confidence": float(np.median(confidence_values)) if confidence_values else None,
    "retrain_trigger_threshold": retrain_threshold,

    # Retraining should use unique cases, not frame count
    "retrain_required": int(shap_rescan_summary.get("rescan_cases", 0)) >= retrain_threshold,

    "pairs": pair_summary,
    "mismatches": records,
    "shap_rescan_summary": shap_rescan_summary,
}
with open(summary_json, "w") as f:
    json.dump(summary, f, indent=2)

lines = []
lines.append(f"Run label: {run_label}")
lines.append(f"Total XAI files seen: {len(xai_files)}")
lines.append(f"Unique mismatch cases: {int(shap_rescan_summary.get('rescan_cases', 0))}")
lines.append(f"Mismatch XAI frames saved: {len(records)}")
lines.append(f"Acceptance threshold used for this run: {accept_conf_threshold:.2f}")
lines.append(f"Mismatch frames at or above threshold: {num_at_or_above_threshold}")
if confidence_values:
    lines.append(f"Average mismatch confidence: {float(np.mean(confidence_values)):.4f}")
    lines.append(f"Median mismatch confidence: {float(np.median(confidence_values)):.4f}")
else:
    lines.append("Average mismatch confidence: n/a")
    lines.append("Median mismatch confidence: n/a")
unique_cases = int(shap_rescan_summary.get("rescan_cases", 0))
lines.append(f"Retrain rule: unique_mismatch_cases >= {retrain_threshold}")
lines.append(f"Retrain required by rule: {'yes' if unique_cases >= retrain_threshold else 'no'}")
lines.append("")

if pair_summary:
    lines.append("Mismatch pairs:")
    for p in pair_summary:
        avg_txt = "n/a" if p["avg_confidence"] is None else f"{p['avg_confidence']:.4f}"
        lines.append(f"  - {p['expected_region']} -> {p['predicted_class']}: count={p['count']}, avg_confidence={avg_txt}")
else:
    lines.append("No mismatches found.")

lines.append("")
lines.append("SHAP-guided rescan recovery:")
lines.append(f"  - Rescan mismatch cases: {int(shap_rescan_summary.get('rescan_cases', 0))}")
lines.append(f"  - Fixed by SHAP: {int(shap_rescan_summary.get('fixed_by_shap', 0))}")
lines.append(f"  - Not fixed by SHAP: {int(shap_rescan_summary.get('not_fixed_by_shap', 0))}")
fix_rate = shap_rescan_summary.get("fix_rate", None)
if fix_rate is None:
    lines.append("  - SHAP fix rate: n/a")
else:
    lines.append(f"  - SHAP fix rate: {100.0 * float(fix_rate):.1f}%")

with open(summary_txt, "w") as f:
    f.write("\\n".join(lines) + "\\n")

print(f"Extracted {len(records)} mismatches.")
print(f"Summary CSV : {summary_csv}")
print(f"Summary JSON: {summary_json}")
print(f"Summary TXT : {summary_txt}")
PY

  echo "Generating mismatch images via Python Matplotlib..."
  /usr/bin/python3 - <<PY
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import matplotlib.pyplot as plt

summary_csv = "${summary_csv}"
image_out_dir = "${image_out_dir}"

if not os.path.isfile(summary_csv):
    print("No mismatch_summary.csv found.")
else:
    table = pd.read_csv(summary_csv)
    if table.empty:
        print("No mismatches found to plot.")
    else:
        print(f"Generating Python images for {len(table)} mismatches...")
        for row in table.itertuples(index=False):
            if not os.path.isfile(row.plot_csv):
                continue
            df = pd.read_csv(row.plot_csv)

            fig = plt.figure(figsize=(8, 6))
            ax = fig.add_subplot(111, projection="3d")
            sc = ax.scatter(df["X"], df["Y"], df["Z"], c=df["SHAP"], cmap="jet", s=20, alpha=0.85)
            plt.colorbar(sc, label="SHAP Attribution (Feature Importance)", pad=0.1)

            title = f"{str(row.expected_region).replace('_', ' ')} predicted as {str(row.predicted_class).replace('_', ' ')}"
            try:
                conf = float(row.confidence)
                if np.isfinite(conf):
                    title += f" | conf={conf:.3f}"
            except Exception:
                pass

            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("X (Normalized)")
            ax.set_ylabel("Y (Normalized)")
            ax.set_zlabel("Z (Normalized)")
            ax.view_init(elev=20, azim=45)

            os.makedirs(os.path.dirname(row.plot_png), exist_ok=True)
            plt.savefig(row.plot_png, dpi=150, bbox_inches="tight")
            plt.close(fig)

        print(f"Saved Python mismatch images in {image_out_dir}")
PY

  echo "Writing MATLAB mismatch plotting script..."
  /usr/bin/python3 - <<PY
matlab_script = r"""% Auto-generated MATLAB script for dissertation mismatch figures
clear; clc;

summary_csv = '${summary_csv}';
matlab_out_dir = fullfile('${out_dir}', 'matlab_mismatch_images');
if ~exist(matlab_out_dir, 'dir')
    mkdir(matlab_out_dir);
end

if ~isfile(summary_csv)
    fprintf('No mismatch summary CSV found: %s\n', summary_csv);
    return;
end

T = readtable(summary_csv, 'TextType', 'string');

if isempty(T)
    fprintf('No mismatches found in summary CSV.\n');
    return;
end

fprintf('Generating MATLAB mismatch plots for %d mismatches...\n', height(T));

for i = 1:height(T)
    csv_path = T.plot_csv(i);
    if ~isfile(csv_path)
        fprintf('Skipping missing CSV: %s\n', csv_path);
        continue;
    end

    D = readmatrix(csv_path);
    if size(D,2) < 4
        fprintf('Skipping malformed CSV: %s\n', csv_path);
        continue;
    end

    fig = figure('Visible', 'off', 'Position', [100 100 900 650]);
    scatter3(D(:,1), D(:,2), D(:,3), 22, D(:,4), 'filled');
    colorbar;
    xlabel('X (Normalized)');
    ylabel('Y (Normalized)');
    zlabel('Z (Normalized)');
    grid on;
    axis vis3d;

    exp_name = strrep(T.expected_region(i), '_', ' ');
    pred_name = strrep(T.predicted_class(i), '_', ' ');
    conf_val = T.confidence(i);

    if ismissing(conf_val) || isnan(conf_val)
        title(sprintf('%s predicted as %s', exp_name, pred_name), 'Interpreter', 'none');
    else
        title(sprintf('%s predicted as %s | conf=%.3f', exp_name, pred_name, conf_val), 'Interpreter', 'none');
    end

    view(45, 20);
    out_png = fullfile(matlab_out_dir, sprintf('%s_matlab.png', T.sample_id(i)));
    exportgraphics(fig, out_png, 'Resolution', 200);
    close(fig);
end

valid_conf = ~ismissing(T.confidence) & ~isnan(T.confidence);
if any(valid_conf)
    fig2 = figure('Visible', 'off', 'Position', [100 100 1100 500]);
    bar(T.confidence(valid_conf));
    hold on;
    yline(${accept_conf_threshold}, '--', 'Acceptance threshold', 'LineWidth', 1.5);
    hold off;
    xlabel('Mismatch index');
    ylabel('Prediction confidence');
    title('Mismatch confidence levels');
    grid on;
    exportgraphics(fig2, fullfile(matlab_out_dir, 'mismatch_confidence_levels.png'), 'Resolution', 200);
    close(fig2);
end

fprintf('MATLAB outputs saved to: %s\n', matlab_out_dir);
"""
with open("${matlab_script}", "w") as f:
    f.write(matlab_script)
print("MATLAB script written to: ${matlab_script}")
PY

  if [[ "${run_gemini}" != "true" ]]; then
    echo "Skipping Gemini consolidated summary (RUN_GEMINI=${run_gemini})."
    return 0
  fi

  echo "Generating one consolidated Gemini summary for run: ${run_label}"
  /usr/bin/python3 - <<PY
import json
import os
import sys
import time

summary_json_path = "${summary_json}"
compare_summary_json = "${compare_summary_json}"
gemini_summary_txt = "${gemini_summary_txt}"
run_label = "${run_label}"
accept_conf_threshold = float("${accept_conf_threshold}")

if not os.path.isfile(summary_json_path):
    print(f"Summary JSON missing: {summary_json_path}")
    sys.exit(0)

try:
    from google import genai
except ImportError:
    print("ERROR: 'google-genai' not installed.")
    sys.exit(0)

api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    print("ERROR: GEMINI_API_KEY is not set.")
    sys.exit(0)

with open(summary_json_path, "r") as f:
    current_summary = json.load(f)

compare_summary = None
if compare_summary_json and os.path.isfile(compare_summary_json):
    try:
        with open(compare_summary_json, "r") as f:
            compare_summary = json.load(f)
    except Exception:
        compare_summary = None

def compact_run_summary(d):
    if not d:
        return "No summary available."

    shap = d.get("shap_rescan_summary", {}) or {}

    lines = []
    lines.append(f"run_label: {d.get('run_label')}")
    lines.append(f"mismatch_frame_count: {d.get('mismatch_frame_count')}")
    lines.append(f"unique_mismatch_cases: {d.get('unique_mismatch_cases')}")
    lines.append(f"accept_conf_threshold: {d.get('accept_conf_threshold')}")
    lines.append(f"num_mismatches_at_or_above_threshold: {d.get('num_mismatches_at_or_above_threshold')}")
    lines.append(f"average_confidence: {d.get('average_confidence')}")
    lines.append(f"median_confidence: {d.get('median_confidence')}")
    lines.append(f"retrain_required: {d.get('retrain_required')}")
    lines.append(f"shap_rescan_cases: {shap.get('rescan_cases')}")
    lines.append(f"shap_fixed_by_shap: {shap.get('fixed_by_shap')}")
    lines.append(f"shap_not_fixed_by_shap: {shap.get('not_fixed_by_shap')}")
    lines.append(f"shap_fix_rate: {shap.get('fix_rate')}")
    lines.append("pairs:")
    for p in d.get("pairs", []):
        lines.append(
            f"  - {p.get('expected_region')} -> {p.get('predicted_class')}: "
            f"count={p.get('count')}, avg_confidence={p.get('avg_confidence')}, "
            f"median_confidence={p.get('median_confidence')}"
        )
    return "\\n".join(lines)

current_block = compact_run_summary(current_summary)
compare_block = compact_run_summary(compare_summary) if compare_summary else "No comparison run provided."

if compare_summary is None:
    prompt = f"""
You are writing a dissertation-ready consolidated analysis for the PRE-RETRAINING inspection run.

Use ONLY the statistics below. Do not invent numbers. Use clear academic but human language.

PRE-RETRAINING RUN SUMMARY
{current_block}

Requirements:
1. Write one consolidated result text for the entire run, not one file per mismatch.
2. Explain how many mismatches occurred, which expected/predicted pairs appeared, and what the confidence pattern suggests.
3. Explain likely reasons the mismatches happened based on SHAP-style spatial evidence and geometric ambiguity.
4. Explicitly state that in this framework even a single mismatch (mismatch_count >= 1) is enough to justify retraining the Point Transformer classifier again.
5. Explain the next steps being conducted immediately after this run: preparing the live dataset, merging data if available, retraining the classifier, rerunning the mission, and generating MATLAB-ready mismatch figures and confidence plots.
6. Explicitly report how many SHAP-guided mismatch cases were fixed by rescanning and how many were not fixed.
7. Mention that the confidence threshold used in this run was {accept_conf_threshold:.2f}.
8. Write 4 to 6 short paragraphs total.
"""
else:
    prompt = f"""
You are writing a dissertation-ready consolidated analysis for the POST-RETRAINING evaluation run.

Use ONLY the statistics below. Do not invent numbers. Compare the pre-retraining and post-retraining runs clearly.

PRE-RETRAINING SUMMARY
{compare_block}

POST-RETRAINING SUMMARY
{current_block}

Requirements:
1. Write one consolidated result text for the entire post-retraining run, not one file per mismatch.
2. Explain what improved after retraining: mismatch count, pair behaviour, and confidence trends.
3. Explain what was done in the framework: mismatch harvesting, dataset preparation, retraining the Point Transformer classifier, rerunning evaluation, and generating SHAP-based evidence.
4. Explain why SHAP helped: it highlighted the spatial regions driving wrong predictions before retraining and supported interpretation of improvements after retraining.
5. Compare how many SHAP-guided mismatch cases were fixed versus not fixed before and after retraining, whenever those numbers are available.
6. Explicitly mention that the post-retraining acceptance threshold was {accept_conf_threshold:.2f}.
7. Mention any remaining mismatches honestly and explain that even one remaining mismatch is still treated seriously for future retraining cycles.
8. Write 4 to 6 short paragraphs total.
"""

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=[prompt]
    )
    text = getattr(response, "text", "") or "No text returned."
    os.makedirs(os.path.dirname(gemini_summary_txt), exist_ok=True)
    with open(gemini_summary_txt, "w") as f:
        f.write(f"Run label: {run_label}\n")
        f.write("=" * 80 + "\n")
        f.write(text.strip() + "\n")
    print(f"Saved consolidated Gemini summary to: {gemini_summary_txt}")
    time.sleep(2)
except Exception as e:
    print(f"Gemini summary generation failed: {e}")
PY
}

write_table4_verification_outputs() {
  local out_dir="$1"
  local xai_dir="$2"
  local debug_dir="$3"
  local run_label="$4"
  local accept_conf_threshold="$5"
  local min_saved_samples_hole="$6"
  local min_saved_samples_section="$7"

  local summary_json="${out_dir}/mismatch_summary.json"
  local table4_csv="${out_dir}/table4_results.csv"
  local table4_json="${out_dir}/table4_results.json"
  local table4_txt="${out_dir}/table4_results.txt"
  local table4_md="${out_dir}/table4_results.md"
  local table4_frame_csv="${out_dir}/table4_frame_metrics.csv"
  local table4_coverage_csv="${out_dir}/table4_region_coverage.csv"

  echo "Writing Table 4 verification outputs for ${run_label}..."
  /usr/bin/python3 - <<PY
import csv
import json
import math
import os
from collections import Counter

import numpy as np

out_dir = "${out_dir}"
xai_dir = "${xai_dir}"
debug_dir = "${debug_dir}"
run_label = "${run_label}"
summary_json_path = "${summary_json}"
table4_csv = "${table4_csv}"
table4_json = "${table4_json}"
table4_txt = "${table4_txt}"
table4_md = "${table4_md}"
table4_frame_csv = "${table4_frame_csv}"
table4_coverage_csv = "${table4_coverage_csv}"

accept_conf_threshold = float("${accept_conf_threshold}")
t1_thr = float("${TABLE4_T1_ATTENTION_THRESHOLD}")
t2_thr = float("${TABLE4_T2_CONF_WEIGHT_THRESHOLD}")
t3_thr = float("${TABLE4_T3_VARIANCE_THRESHOLD}")
t4_thr = float("${TABLE4_T4_RMSE_THRESHOLD}")
t5_thr = float("${TABLE4_T5_COVERAGE_THRESHOLD}")
hole_target = int("${min_saved_samples_hole}")
section_target = int("${min_saved_samples_section}")

os.makedirs(out_dir, exist_ok=True)

def pick_text(d, keys, default="Unknown"):
    for key in keys:
        if key in d:
            try:
                value = d[key]
                if isinstance(value, np.ndarray):
                    if value.shape == ():
                        value = value.item()
                    else:
                        value = value.reshape(-1)[0]
                text = str(value).strip()
                if text:
                    return text, key
            except Exception:
                pass
    return default, None

def pick_scalar(d, keys):
    for key in keys:
        if key in d:
            try:
                value = np.asarray(d[key]).reshape(-1)[0]
                value = float(value)
                if math.isfinite(value):
                    return value, key
            except Exception:
                pass
    return None, None

def pick_1d(d, keys):
    for key in keys:
        if key in d:
            try:
                arr = np.asarray(d[key], dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    arr = arr[np.isfinite(arr)]
                    if arr.size > 0:
                        return arr.astype(np.float32), key
            except Exception:
                pass
    return None, None

def maybe_load_sidecar_json(npz_path):
    sidecar = os.path.splitext(npz_path)[0] + ".json"
    if os.path.isfile(sidecar):
        try:
            with open(sidecar, "r") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}

def fmt_float(x, nd=4):
    if x is None:
        return "n/a"
    try:
        x = float(x)
    except Exception:
        return "n/a"
    if not math.isfinite(x):
        return "n/a"
    return f"{x:.{nd}f}"

# ------------------------------------------------------------------
# Per-frame metrics for Table 4
# ------------------------------------------------------------------
frame_rows = []
xai_files = []
if os.path.isdir(xai_dir):
    xai_files = sorted(
        os.path.join(xai_dir, f)
        for f in os.listdir(xai_dir)
        if f.endswith(".npz")
    )

for npz_path in xai_files:
    try:
        d = np.load(npz_path, allow_pickle=True)
        sidecar = maybe_load_sidecar_json(npz_path)

        expected_region, _ = pick_text(
            d,
            ["expected_region", "expected_class", "target_region", "true_class"],
            default=str(sidecar.get("expected_region", "Unknown")).strip() or "Unknown",
        )
        predicted_class, _ = pick_text(
            d,
            ["predicted_class", "predicted_region", "pred_class", "top1_class"],
            default=str(sidecar.get("predicted_class", sidecar.get("predicted_region", "Unknown"))).strip() or "Unknown",
        )

        confidence, conf_key = pick_scalar(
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
        )

        shap_vals, shap_key = pick_1d(
            d,
            [
                "point_abs_pred",
                "point_abs",
                "point_shap_abs",
                "shap_abs",
                "point_importance",
                "point_contrib_abs",
            ],
        )
        if shap_vals is None:
            continue

        shap_abs = np.abs(shap_vals.astype(np.float32))
        max_abs = float(np.max(shap_abs)) if shap_abs.size > 0 else 0.0
        if max_abs > 1e-12:
            shap_norm = shap_abs / max_abs
        else:
            shap_norm = np.zeros_like(shap_abs)

        k = max(1, int(round(0.10 * len(shap_norm))))
        topk = np.sort(shap_norm)[-k:]
        top10_mean = float(np.mean(topk)) if topk.size else 0.0
        mean_norm = float(np.mean(shap_norm)) if shap_norm.size else 0.0
        var_norm = float(np.var(shap_norm)) if shap_norm.size else 0.0
        support_ratio = float(np.mean(shap_norm >= 0.5)) if shap_norm.size else 0.0

        combined_conf_weight = top10_mean
        if confidence is not None:
            combined_conf_weight = 0.5 * (float(confidence) + top10_mean)

        residuals, residuals_key = pick_1d(
            d,
            [
                "icp_point_residuals",
                "point_residuals",
                "residuals",
                "nn_dists",
                "cad_dists",
            ],
        )

        rmse, rmse_key = pick_scalar(
            d,
            [
                "icp_rmse",
                "rmse",
                "registration_rmse",
                "point_rmse",
            ],
        )

        if rmse is None and residuals is not None and residuals.size > 0:
            rmse = float(np.sqrt(np.mean(np.square(residuals.astype(np.float64)))))
            rmse_key = residuals_key + "_derived_rmse"

        fitness, fitness_key = pick_scalar(
            d,
            [
                "icp_fitness",
                "fitness",
                "registration_fitness",
            ],
        )

        low_attention_flag = top10_mean < t1_thr
        low_conf_weight_flag = combined_conf_weight < t2_thr
        high_variance_flag = var_norm > t3_thr
        rmse_outlier_flag = (rmse is not None and rmse > t4_thr)
        fitness_fail_flag = (fitness is not None and fitness < 0.60)

        frame_rows.append({
            "sample_id": os.path.splitext(os.path.basename(npz_path))[0],
            "expected_region": expected_region,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "confidence_key": conf_key or "",
            "shap_key": shap_key or "",
            "top10_mean_importance": top10_mean,
            "mean_importance": mean_norm,
            "importance_variance": var_norm,
            "support_ratio_ge_0p5": support_ratio,
            "combined_conf_weight_score": combined_conf_weight,
            "rmse": rmse,
            "rmse_key": rmse_key or "",
            "fitness": fitness,
            "fitness_key": fitness_key or "",
            "low_attention_flag": int(low_attention_flag),
            "low_conf_weight_flag": int(low_conf_weight_flag),
            "high_variance_flag": int(high_variance_flag),
            "rmse_outlier_flag": int(rmse_outlier_flag),
            "fitness_fail_flag": int(fitness_fail_flag),
            "xai_npz": npz_path,
        })
    except Exception as e:
        print(f"Skipping {npz_path}: {e}")

frame_fieldnames = [
    "sample_id",
    "expected_region",
    "predicted_class",
    "confidence",
    "confidence_key",
    "shap_key",
    "top10_mean_importance",
    "mean_importance",
    "importance_variance",
    "support_ratio_ge_0p5",
    "combined_conf_weight_score",
    "rmse",
    "rmse_key",
    "fitness",
    "fitness_key",
    "low_attention_flag",
    "low_conf_weight_flag",
    "high_variance_flag",
    "rmse_outlier_flag",
    "fitness_fail_flag",
    "xai_npz",
]
with open(table4_frame_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=frame_fieldnames)
    w.writeheader()
    w.writerows(frame_rows)

# ------------------------------------------------------------------
# Region coverage proxy for T5
# ------------------------------------------------------------------
label_counts = Counter()
if os.path.isdir(debug_dir):
    for fn in sorted(os.listdir(debug_dir)):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(debug_dir, fn)
        try:
            with open(path, "r") as f:
                meta = json.load(f)
        except Exception:
            continue
        label = str(
            meta.get("expected_region", "") or
            meta.get("expected_class", "") or
            meta.get("target_region", "")
        ).strip()
        if label:
            label_counts[label] += 1

coverage_rows = []
for label, count in sorted(label_counts.items()):
    target = hole_target if label.startswith("Hole_") else section_target
    frac = float(count) / float(max(target, 1))
    coverage_rows.append({
        "region": label,
        "saved_samples": int(count),
        "target_samples": int(target),
        "coverage_fraction_of_target": frac,
        "coverage_percent_of_target": 100.0 * frac,
        "below_50pct_threshold": int(frac < t5_thr),
    })

with open(table4_coverage_csv, "w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "region",
            "saved_samples",
            "target_samples",
            "coverage_fraction_of_target",
            "coverage_percent_of_target",
            "below_50pct_threshold",
        ],
    )
    w.writeheader()
    w.writerows(coverage_rows)

# ------------------------------------------------------------------
# Aggregate summary
# ------------------------------------------------------------------
summary = {}
if os.path.isfile(summary_json_path):
    try:
        with open(summary_json_path, "r") as f:
            summary = json.load(f)
    except Exception:
        summary = {}

shap_rescan = summary.get("shap_rescan_summary", {}) or {}
rescan_cases = int(shap_rescan.get("rescan_cases", 0) or 0)
fixed_by_shap = int(shap_rescan.get("fixed_by_shap", 0) or 0)
not_fixed_by_shap = int(shap_rescan.get("not_fixed_by_shap", 0) or 0)

n_frames = len(frame_rows)
avg_conf = None
conf_vals = [r["confidence"] for r in frame_rows if r["confidence"] is not None]
if conf_vals:
    avg_conf = float(np.mean(conf_vals))

avg_top10 = float(np.mean([r["top10_mean_importance"] for r in frame_rows])) if frame_rows else None
avg_var = float(np.mean([r["importance_variance"] for r in frame_rows])) if frame_rows else None
t1_count = sum(r["low_attention_flag"] for r in frame_rows)
t2_count = sum(r["low_conf_weight_flag"] for r in frame_rows)
t3_count = sum(r["high_variance_flag"] for r in frame_rows)

rmse_available_rows = [r for r in frame_rows if r["rmse"] is not None]
t4_count = sum(r["rmse_outlier_flag"] for r in rmse_available_rows)
fitness_fail_count = sum(r["fitness_fail_flag"] for r in frame_rows if r["fitness"] is not None)

low_cov_labels = [r["region"] for r in coverage_rows if r["coverage_fraction_of_target"] < t5_thr]
total_regions_seen = len(coverage_rows)

def status_from_count(count, total):
    if total <= 0:
        return "n/a"
    return "triggered" if count > 0 else "pass"

results_rows = []

results_rows.append({
    "Test ID": "T1",
    "Test Description": "Pose Failure Diagnosis",
    "XAI Metric / Input": "Top-10% normalized point SHAP mean per mismatch frame",
    "Threshold / Criteria": f"< {t1_thr:.2f} => likely misalignment",
    "Automatic Action / Pipeline Response": "Do not accept pose immediately; request fresh prediction/XAI and allow rescan or extra observation before progressing.",
    "Observed Value": f"{t1_count}/{n_frames} frames below threshold",
    "Observed Impact on Localisation / Navigation": (
        f"{t1_count}/{n_frames} mismatch frames showed weak spatial evidence. "
        f"Mission rescan summary: {fixed_by_shap}/{rescan_cases} mismatch cases were recovered by SHAP-guided rescanning."
        if n_frames > 0 else
        "No mismatch XAI frames were available for this run."
    ),
    "Status": status_from_count(t1_count, n_frames),
})

results_rows.append({
    "Test ID": "T2",
    "Test Description": "Confidence-Weighted Navigation",
    "XAI Metric / Input": "Combined confidence-weight score = 0.5 * (prediction confidence + top-10% normalized SHAP mean)",
    "Threshold / Criteria": f"< {t2_thr:.2f} => lower trust / keep navigation cautious",
    "Automatic Action / Pipeline Response": f"Keep confidence gating active (min_accept_confidence={accept_conf_threshold:.2f}); low-score cases should continue rescanning or defer acceptance.",
    "Observed Value": f"{t2_count}/{n_frames} frames below threshold; avg_conf={fmt_float(avg_conf, 3)}",
    "Observed Impact on Localisation / Navigation": (
        f"{t2_count}/{n_frames} mismatch frames had low confidence-weight scores. "
        f"Average mismatch confidence was {fmt_float(avg_conf, 3)}, so these are the cases where navigation trust should be reduced and more views requested."
        if n_frames > 0 else
        "No mismatch XAI frames were available for this run."
    ),
    "Status": status_from_count(t2_count, n_frames),
})

results_rows.append({
    "Test ID": "T3",
    "Test Description": "Reliable Feature Selection",
    "XAI Metric / Input": "Variance of normalized point SHAP scores",
    "Threshold / Criteria": f"> {t3_thr:.2f} => unstable feature distribution",
    "Automatic Action / Pipeline Response": "Treat the frame as feature-unstable; rely on the most stable/high-importance points only and prefer additional views under partial visibility.",
    "Observed Value": f"{t3_count}/{n_frames} frames above threshold; avg_var={fmt_float(avg_var, 4)}",
    "Observed Impact on Localisation / Navigation": (
        f"{t3_count}/{n_frames} mismatch frames had high importance variance, indicating less stable point support and higher sensitivity to partial visibility."
        if n_frames > 0 else
        "No mismatch XAI frames were available for this run."
    ),
    "Status": status_from_count(t3_count, n_frames),
})

if rmse_available_rows:
    t4_status = status_from_count(t4_count, len(rmse_available_rows))
    t4_observed = f"{t4_count}/{len(rmse_available_rows)} frames with RMSE > {t4_thr:.2f} m"
    t4_impact = (
        f"{t4_count}/{len(rmse_available_rows)} frames exceeded the outlier threshold. "
        f"Fitness failures (<0.60) observed in {fitness_fail_count} frames where fitness was available. "
        f"These frames should be excluded or reprocessed before dataset use."
    )
else:
    t4_status = "n/a"
    t4_observed = "n/a"
    t4_impact = (
        "No ICP RMSE or point-wise residual field was found in the saved outputs, "
        "so strict Table 4 T4 cannot be computed automatically from the current files. "
        "Export icp_rmse or point_residuals from the registration stage to enable this."
    )

results_rows.append({
    "Test ID": "T4",
    "Test Description": "Outlier / Error Detection",
    "XAI Metric / Input": "ICP RMSE / point-wise residuals after ICP",
    "Threshold / Criteria": f"RMSE > {t4_thr:.2f} m => mark frame as outlier",
    "Automatic Action / Pipeline Response": "Exclude the frame from dataset use or reprocess it before merging into retraining data.",
    "Observed Value": t4_observed,
    "Observed Impact on Localisation / Navigation": t4_impact,
    "Status": t4_status,
})

if total_regions_seen > 0:
    low_cov_preview = ", ".join(low_cov_labels[:10]) if low_cov_labels else "none"
    t5_status = "triggered" if low_cov_labels else "pass"
    t5_observed = f"{len(low_cov_labels)}/{total_regions_seen} regions below 50% of target count"
    t5_impact = (
        f"{len(low_cov_labels)}/{total_regions_seen} regions were under-covered based on saved sample counts "
        f"(target per hole={hole_target}, per section={section_target}). "
        f"Low-coverage regions: {low_cov_preview}."
    )
else:
    t5_status = "n/a"
    t5_observed = "n/a"
    t5_impact = "No per-region saved sample JSON files were found, so region coverage could not be estimated."

results_rows.append({
    "Test ID": "T5",
    "Test Description": "Dataset Coverage Improvement",
    "XAI Metric / Input": "Per-region saved sample coverage (proxy for coverage heatmap readiness)",
    "Threshold / Criteria": f"coverage < {100.0 * t5_thr:.0f}% of target sample count => trigger rescan / recollection",
    "Automatic Action / Pipeline Response": "Prioritize low-coverage regions in future scans or rescans to improve dataset balance and later registration robustness.",
    "Observed Value": t5_observed,
    "Observed Impact on Localisation / Navigation": t5_impact,
    "Status": t5_status,
})

with open(table4_csv, "w", newline="") as f:
    w = csv.DictWriter(
        f,
        fieldnames=[
            "Test ID",
            "Test Description",
            "XAI Metric / Input",
            "Threshold / Criteria",
            "Automatic Action / Pipeline Response",
            "Observed Value",
            "Observed Impact on Localisation / Navigation",
            "Status",
        ],
    )
    w.writeheader()
    w.writerows(results_rows)

out_json = {
    "run_label": run_label,
    "source_summary_json": summary_json_path if os.path.isfile(summary_json_path) else None,
    "num_xai_frames_used": n_frames,
    "num_region_entries_used": total_regions_seen,
    "table4_results": results_rows,
}
with open(table4_json, "w") as f:
    json.dump(out_json, f, indent=2)

lines = []
lines.append(f"Run label: {run_label}")
lines.append("Table 4 verification outputs")
lines.append("=" * 80)
lines.append("")
for row in results_rows:
    lines.append(f"{row['Test ID']} - {row['Test Description']}")
    lines.append(f"  XAI Metric / Input: {row['XAI Metric / Input']}")
    lines.append(f"  Threshold / Criteria: {row['Threshold / Criteria']}")
    lines.append(f"  Automatic Action / Pipeline Response: {row['Automatic Action / Pipeline Response']}")
    lines.append(f"  Observed Value: {row['Observed Value']}")
    lines.append(f"  Observed Impact on Localisation / Navigation: {row['Observed Impact on Localisation / Navigation']}")
    lines.append(f"  Status: {row['Status']}")
    lines.append("")
with open(table4_txt, "w") as f:
    f.write("\\n".join(lines) + "\\n")

md = []
md.append(f"# Table 4 verification outputs ({run_label})")
md.append("")
md.append("| Test ID | Test Description | XAI Metric / Input | Threshold / Criteria | Automatic Action / Pipeline Response | Observed Value | Observed Impact on Localisation / Navigation | Status |")
md.append("|---|---|---|---|---|---|---|---|")
for row in results_rows:
    vals = [
        row["Test ID"],
        row["Test Description"],
        row["XAI Metric / Input"],
        row["Threshold / Criteria"],
        row["Automatic Action / Pipeline Response"],
        row["Observed Value"],
        row["Observed Impact on Localisation / Navigation"],
        row["Status"],
    ]
    vals = [str(v).replace("|", "/") for v in vals]
    md.append("| " + " | ".join(vals) + " |")
with open(table4_md, "w") as f:
    f.write("\\n".join(md) + "\\n")

print(f"Table 4 CSV           : {table4_csv}")
print(f"Table 4 JSON          : {table4_json}")
print(f"Table 4 TXT           : {table4_txt}")
print(f"Table 4 Markdown      : {table4_md}")
print(f"Table 4 frame metrics : {table4_frame_csv}")
print(f"Table 4 coverage CSV  : {table4_coverage_csv}")
PY
}

write_corrected_results_summary() {
  local out_dir="$1"

  local summary_json="${out_dir}/mismatch_summary.json"
  local mission_log="${out_dir}/waypoint_mission_stdout.log"
  local corrected_json="${out_dir}/corrected_results_summary.json"
  local corrected_txt="${out_dir}/corrected_results_summary.txt"
  local corrected_csv="${out_dir}/corrected_results_summary.csv"

  echo "Writing corrected results summary..."
  /usr/bin/python3 - <<PY
import csv
import json
import math
import os
import re

summary_json = "${summary_json}"
mission_log = "${mission_log}"
corrected_json = "${corrected_json}"
corrected_txt = "${corrected_txt}"
corrected_csv = "${corrected_csv}"

if not os.path.isfile(summary_json):
    raise FileNotFoundError(f"Missing summary JSON: {summary_json}")

with open(summary_json, "r") as f:
    s = json.load(f)

# ------------------------------------------------------------
# Frame-level values from mismatch_summary.json
# ------------------------------------------------------------
saved_mismatch_xai_frames = int(s.get("mismatch_frame_count", 0))
avg_mismatch_conf = s.get("average_confidence", None)
median_mismatch_conf = s.get("median_confidence", None)

mismatches = s.get("mismatches", []) or []
conf_vals = []
for m in mismatches:
    c = m.get("confidence", None)
    if c is None:
        continue
    try:
        c = float(c)
        if math.isfinite(c):
            conf_vals.append(c)
    except Exception:
        pass

conf_min = min(conf_vals) if conf_vals else None
conf_max = max(conf_vals) if conf_vals else None

# ------------------------------------------------------------
# Waypoint-level values from mission log and SHAP rescan summary
# ------------------------------------------------------------
total_waypoints = None
if os.path.isfile(mission_log):
    wp_re = re.compile(r"Starting waypoint\\s+(\\d+)/(\\d+)\\s+\\|")
    totals = []
    with open(mission_log, "r", errors="ignore") as f:
        for line in f:
            m = wp_re.search(line)
            if m:
                totals.append(int(m.group(2)))
    if totals:
        total_waypoints = max(totals)

shap = s.get("shap_rescan_summary", {}) or {}
initial_mismatch_cases = int(shap.get("rescan_cases", 0) or 0)
fixed_by_shap = int(shap.get("fixed_by_shap", 0) or 0)
not_fixed_by_shap = int(shap.get("not_fixed_by_shap", 0) or 0)
fix_rate = shap.get("fix_rate", None)

initial_correct = None
initial_accuracy = None
final_correct = None
final_accuracy = None

if total_waypoints is not None:
    initial_correct = total_waypoints - initial_mismatch_cases
    initial_accuracy = 100.0 * initial_correct / total_waypoints
    final_correct = total_waypoints - not_fixed_by_shap
    final_accuracy = 100.0 * final_correct / total_waypoints

result = {
    "total_waypoints": total_waypoints,
    "initial_mismatch_cases": initial_mismatch_cases,
    "initial_correct": initial_correct,
    "initial_accuracy_percent": initial_accuracy,
    "shap_guided_rescan_cases": initial_mismatch_cases,
    "fixed_by_shap": fixed_by_shap,
    "not_fixed_by_shap": not_fixed_by_shap,
    "shap_fix_rate_percent": None if fix_rate is None else 100.0 * float(fix_rate),
    "final_correct_after_shap": final_correct,
    "final_effective_accuracy_percent": final_accuracy,
    "saved_mismatch_xai_frames": saved_mismatch_xai_frames,
    "average_mismatch_confidence": avg_mismatch_conf,
    "median_mismatch_confidence": median_mismatch_conf,
    "mismatch_confidence_min": conf_min,
    "mismatch_confidence_max": conf_max,
}

with open(corrected_json, "w") as f:
    json.dump(result, f, indent=2)

with open(corrected_csv, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["Metric", "Value"])
    for k, v in result.items():
        writer.writerow([k, v])

lines = []
lines.append("Corrected results summary")
lines.append("=" * 72)
if total_waypoints is not None:
    lines.append(f"Total evaluated waypoints      : {total_waypoints}")
else:
    lines.append("Total evaluated waypoints      : n/a")

lines.append(f"Initial mismatch cases         : {initial_mismatch_cases}")
if initial_correct is not None:
    lines.append(f"Initial correct waypoints      : {initial_correct}")
if initial_accuracy is not None:
    lines.append(f"Initial accuracy               : {initial_accuracy:.1f}%")

lines.append("")
lines.append(f"SHAP-guided rescan cases       : {initial_mismatch_cases}")
lines.append(f"Fixed by SHAP                  : {fixed_by_shap}")
lines.append(f"Not fixed by SHAP              : {not_fixed_by_shap}")
if fix_rate is not None:
    lines.append(f"SHAP fix rate                  : {100.0 * float(fix_rate):.1f}%")

if final_correct is not None:
    lines.append(f"Final correct after SHAP       : {final_correct}")
if final_accuracy is not None:
    lines.append(f"Final effective accuracy       : {final_accuracy:.1f}%")

lines.append("")
lines.append(f"Saved mismatch XAI frames      : {saved_mismatch_xai_frames}")
if avg_mismatch_conf is not None:
    lines.append(f"Average mismatch confidence    : {float(avg_mismatch_conf):.4f}")
if median_mismatch_conf is not None:
    lines.append(f"Median mismatch confidence     : {float(median_mismatch_conf):.4f}")
if conf_min is not None and conf_max is not None:
    lines.append(f"Confidence range               : {conf_min:.4f} -- {conf_max:.4f}")

with open(corrected_txt, "w") as f:
    f.write("\\n".join(lines) + "\\n")

print(f"Corrected JSON : {corrected_json}")
print(f"Corrected TXT  : {corrected_txt}")
print(f"Corrected CSV  : {corrected_csv}")
PY
}

generate_dissertation_run_outputs() {
  local out_dir="$1"
  local run_label="$2"

  local corrected_json="${out_dir}/corrected_results_summary.json"
  local summary_json="${out_dir}/mismatch_summary.json"
  local fig_dir="${out_dir}/dissertation_figures"
  local table_dir="${out_dir}/dissertation_tables"

  mkdir -p "${fig_dir}" "${table_dir}"

  echo "Generating dissertation-ready outputs for ${run_label}..."
  /usr/bin/python3 - <<PY
import os
import json
import csv
import math
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

corrected_json = "${corrected_json}"
summary_json = "${summary_json}"
fig_dir = "${fig_dir}"
table_dir = "${table_dir}"
run_label = "${run_label}"

if not os.path.isfile(corrected_json):
    raise FileNotFoundError(f"Missing corrected summary: {corrected_json}")
if not os.path.isfile(summary_json):
    raise FileNotFoundError(f"Missing mismatch summary: {summary_json}")

with open(corrected_json, "r") as f:
    corrected = json.load(f)

with open(summary_json, "r") as f:
    summary = json.load(f)

os.makedirs(fig_dir, exist_ok=True)
os.makedirs(table_dir, exist_ok=True)

# ---------------------------------------------------------
# Load values
# ---------------------------------------------------------
total_waypoints = corrected.get("total_waypoints", None)
initial_correct = corrected.get("initial_correct", 0) or 0
initial_mismatch = corrected.get("initial_mismatch_cases", 0) or 0
fixed_by_shap = corrected.get("fixed_by_shap", 0) or 0
not_fixed_by_shap = corrected.get("not_fixed_by_shap", 0) or 0
final_correct = corrected.get("final_correct_after_shap", 0) or 0

avg_conf = corrected.get("average_mismatch_confidence", None)
med_conf = corrected.get("median_mismatch_confidence", None)
conf_min = corrected.get("mismatch_confidence_min", None)
conf_max = corrected.get("mismatch_confidence_max", None)

pairs = summary.get("pairs", []) or []
mismatches = summary.get("mismatches", []) or []

# ---------------------------------------------------------
# Table 1: waypoint validation summary
# ---------------------------------------------------------
table1_rows = [
    ["Total evaluated waypoints", total_waypoints],
    ["Initial correct waypoints", initial_correct],
    ["Initial mismatch cases", initial_mismatch],
    ["Initial accuracy (%)", corrected.get("initial_accuracy_percent", None)],
    ["SHAP-guided rescan cases", corrected.get("shap_guided_rescan_cases", None)],
    ["Fixed by SHAP", fixed_by_shap],
    ["Not fixed by SHAP", not_fixed_by_shap],
    ["SHAP fix rate (%)", corrected.get("shap_fix_rate_percent", None)],
    ["Final correct after SHAP", final_correct],
    ["Final effective accuracy (%)", corrected.get("final_effective_accuracy_percent", None)],
    ["Saved mismatch XAI frames", corrected.get("saved_mismatch_xai_frames", None)],
    ["Average mismatch confidence", avg_conf],
    ["Median mismatch confidence", med_conf],
    ["Confidence min", conf_min],
    ["Confidence max", conf_max],
]

with open(os.path.join(table_dir, f"{run_label}_waypoint_summary.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Metric", "Value"])
    w.writerows(table1_rows)

# ---------------------------------------------------------
# Table 2: mismatch pairs
# ---------------------------------------------------------
with open(os.path.join(table_dir, f"{run_label}_mismatch_pairs.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Expected region", "Predicted region", "Count", "Avg confidence", "Median confidence"])
    for p in pairs:
        w.writerow([
            p.get("expected_region"),
            p.get("predicted_class"),
            p.get("count"),
            p.get("avg_confidence"),
            p.get("median_confidence"),
        ])

# ---------------------------------------------------------
# Figure 1: waypoint outcome bar chart
# ---------------------------------------------------------
labels = ["Initial correct", "Initial mismatch", "Fixed by SHAP", "Unresolved", "Final correct"]
values = [initial_correct, initial_mismatch, fixed_by_shap, not_fixed_by_shap, final_correct]

plt.figure(figsize=(8, 5))
plt.bar(labels, values)
plt.ylabel("Count")
plt.title(f"Waypoint validation outcomes ({run_label})")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(os.path.join(fig_dir, f"{run_label}_waypoint_outcomes.png"), dpi=300)
plt.close()

# ---------------------------------------------------------
# Figure 2: mismatch confidence histogram
# ---------------------------------------------------------
conf_vals = []
for m in mismatches:
    c = m.get("confidence", None)
    if c is None:
        continue
    try:
        c = float(c)
        if math.isfinite(c):
            conf_vals.append(c)
    except Exception:
        pass

if conf_vals:
    plt.figure(figsize=(8, 5))
    plt.hist(conf_vals, bins=10)
    plt.xlabel("Prediction confidence")
    plt.ylabel("Mismatch frame count")
    plt.title(f"Mismatch confidence distribution ({run_label})")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"{run_label}_mismatch_confidence_hist.png"), dpi=300)
    plt.close()

# ---------------------------------------------------------
# Figure 3: top mismatch pairs
# ---------------------------------------------------------
if pairs:
    pairs_sorted = sorted(pairs, key=lambda x: x.get("count", 0), reverse=True)[:10]
    pair_labels = [f"{p['expected_region']} → {p['predicted_class']}" for p in pairs_sorted]
    pair_counts = [p.get("count", 0) for p in pairs_sorted]

    plt.figure(figsize=(10, 5))
    plt.bar(pair_labels, pair_counts)
    plt.ylabel("Count")
    plt.title(f"Most frequent mismatch pairs ({run_label})")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"{run_label}_top_mismatch_pairs.png"), dpi=300)
    plt.close()

print(f"Saved figures to: {fig_dir}")
print(f"Saved tables to : {table_dir}")
PY
}

generate_pre_post_comparison_outputs() {
  local collect_dir="$1"
  local eval_dir="$2"
  local compare_dir="$3"

  mkdir -p "${compare_dir}"

  echo "Generating pre/post retraining comparison outputs..."
  /usr/bin/python3 - <<PY
import os
import json
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

collect_dir = "${collect_dir}"
eval_dir = "${eval_dir}"
compare_dir = "${compare_dir}"

collect_corrected = os.path.join(collect_dir, "corrected_results_summary.json")
eval_corrected = os.path.join(eval_dir, "corrected_results_summary.json")

if not os.path.isfile(collect_corrected):
    raise FileNotFoundError(f"Missing: {collect_corrected}")
if not os.path.isfile(eval_corrected):
    raise FileNotFoundError(f"Missing: {eval_corrected}")

with open(collect_corrected, "r") as f:
    pre = json.load(f)

with open(eval_corrected, "r") as f:
    post = json.load(f)

os.makedirs(compare_dir, exist_ok=True)

# ---------------------------------------------------------
# Comparison table
# ---------------------------------------------------------
rows = [
    ["Initial accuracy (%)", pre.get("initial_accuracy_percent"), post.get("initial_accuracy_percent")],
    ["Final effective accuracy (%)", pre.get("final_effective_accuracy_percent"), post.get("final_effective_accuracy_percent")],
    ["Initial mismatch cases", pre.get("initial_mismatch_cases"), post.get("initial_mismatch_cases")],
    ["Fixed by SHAP", pre.get("fixed_by_shap"), post.get("fixed_by_shap")],
    ["Not fixed by SHAP", pre.get("not_fixed_by_shap"), post.get("not_fixed_by_shap")],
    ["SHAP fix rate (%)", pre.get("shap_fix_rate_percent"), post.get("shap_fix_rate_percent")],
    ["Saved mismatch XAI frames", pre.get("saved_mismatch_xai_frames"), post.get("saved_mismatch_xai_frames")],
    ["Average mismatch confidence", pre.get("average_mismatch_confidence"), post.get("average_mismatch_confidence")],
]

with open(os.path.join(compare_dir, "pre_post_comparison.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Metric", "Pre-retraining", "Post-retraining"])
    w.writerows(rows)

# ---------------------------------------------------------
# Figure 1: accuracy comparison
# ---------------------------------------------------------
labels = ["Initial accuracy", "Final effective accuracy"]
pre_vals = [
    pre.get("initial_accuracy_percent", 0.0) or 0.0,
    pre.get("final_effective_accuracy_percent", 0.0) or 0.0,
]
post_vals = [
    post.get("initial_accuracy_percent", 0.0) or 0.0,
    post.get("final_effective_accuracy_percent", 0.0) or 0.0,
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, pre_vals, width, label="Pre-retraining")
plt.bar(x + width/2, post_vals, width, label="Post-retraining")
plt.xticks(x, labels)
plt.ylabel("Accuracy (%)")
plt.title("Pre- vs post-retraining accuracy comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(compare_dir, "pre_post_accuracy_comparison.png"), dpi=300)
plt.close()

# ---------------------------------------------------------
# Figure 2: SHAP recovery comparison
# ---------------------------------------------------------
labels = ["Mismatch cases", "Fixed by SHAP", "Unresolved"]
pre_vals = [
    pre.get("initial_mismatch_cases", 0) or 0,
    pre.get("fixed_by_shap", 0) or 0,
    pre.get("not_fixed_by_shap", 0) or 0,
]
post_vals = [
    post.get("initial_mismatch_cases", 0) or 0,
    post.get("fixed_by_shap", 0) or 0,
    post.get("not_fixed_by_shap", 0) or 0,
]

x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8, 5))
plt.bar(x - width/2, pre_vals, width, label="Pre-retraining")
plt.bar(x + width/2, post_vals, width, label="Post-retraining")
plt.xticks(x, labels)
plt.ylabel("Count")
plt.title("Pre- vs post-retraining mismatch recovery comparison")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(compare_dir, "pre_post_recovery_comparison.png"), dpi=300)
plt.close()

print(f"Saved comparison outputs to: {compare_dir}")
PY
}

write_before_after_results_report() {
  local collect_dir="$1"
  local eval_dir="$2"
  local compare_dir="$3"

  mkdir -p "${compare_dir}"

  echo "Writing explicit before/after retraining report..."
  /usr/bin/python3 - <<PY
import os
import json
import csv

collect_json = os.path.join("${collect_dir}", "corrected_results_summary.json")
eval_json = os.path.join("${eval_dir}", "corrected_results_summary.json")
compare_dir = "${compare_dir}"

if not os.path.isfile(collect_json):
    raise FileNotFoundError(f"Missing pre-retraining summary: {collect_json}")
if not os.path.isfile(eval_json):
    raise FileNotFoundError(f"Missing post-retraining summary: {eval_json}")

with open(collect_json, "r") as f:
    pre = json.load(f)

with open(eval_json, "r") as f:
    post = json.load(f)

def num(x):
    return 0.0 if x is None else float(x)

report = {
    "pre_retraining": pre,
    "post_retraining": post,
    "delta": {
        "initial_accuracy_percent": num(post.get("initial_accuracy_percent")) - num(pre.get("initial_accuracy_percent")),
        "final_effective_accuracy_percent": num(post.get("final_effective_accuracy_percent")) - num(pre.get("final_effective_accuracy_percent")),
        "initial_mismatch_cases": num(pre.get("initial_mismatch_cases")) - num(post.get("initial_mismatch_cases")),
        "not_fixed_by_shap": num(pre.get("not_fixed_by_shap")) - num(post.get("not_fixed_by_shap")),
        "fixed_by_shap": num(post.get("fixed_by_shap")) - num(pre.get("fixed_by_shap")),
        "shap_fix_rate_percent": num(post.get("shap_fix_rate_percent")) - num(pre.get("shap_fix_rate_percent")),
        "average_mismatch_confidence": num(post.get("average_mismatch_confidence")) - num(pre.get("average_mismatch_confidence")),
    }
}

json_path = os.path.join(compare_dir, "before_after_results_report.json")
txt_path = os.path.join(compare_dir, "before_after_results_report.txt")
csv_path = os.path.join(compare_dir, "before_after_results_report.csv")

with open(json_path, "w") as f:
    json.dump(report, f, indent=2)

rows = [
    ["Metric", "Before retraining", "After retraining", "Change"],
    ["Initial accuracy (%)",
     pre.get("initial_accuracy_percent"),
     post.get("initial_accuracy_percent"),
     report["delta"]["initial_accuracy_percent"]],
    ["Final effective accuracy (%)",
     pre.get("final_effective_accuracy_percent"),
     post.get("final_effective_accuracy_percent"),
     report["delta"]["final_effective_accuracy_percent"]],
    ["Initial mismatch cases",
     pre.get("initial_mismatch_cases"),
     post.get("initial_mismatch_cases"),
     report["delta"]["initial_mismatch_cases"]],
    ["Fixed by SHAP",
     pre.get("fixed_by_shap"),
     post.get("fixed_by_shap"),
     report["delta"]["fixed_by_shap"]],
    ["Unresolved after SHAP",
     pre.get("not_fixed_by_shap"),
     post.get("not_fixed_by_shap"),
     report["delta"]["not_fixed_by_shap"]],
    ["SHAP fix rate (%)",
     pre.get("shap_fix_rate_percent"),
     post.get("shap_fix_rate_percent"),
     report["delta"]["shap_fix_rate_percent"]],
    ["Average mismatch confidence",
     pre.get("average_mismatch_confidence"),
     post.get("average_mismatch_confidence"),
     report["delta"]["average_mismatch_confidence"]],
]

with open(csv_path, "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(rows)

lines = []
lines.append("Before and after retraining results")
lines.append("=" * 72)
lines.append("")
lines.append(f"Initial accuracy (%)        : {pre.get('initial_accuracy_percent')} -> {post.get('initial_accuracy_percent')}  (change: {report['delta']['initial_accuracy_percent']:.2f})")
lines.append(f"Final effective accuracy (%) : {pre.get('final_effective_accuracy_percent')} -> {post.get('final_effective_accuracy_percent')}  (change: {report['delta']['final_effective_accuracy_percent']:.2f})")
lines.append(f"Initial mismatch cases      : {pre.get('initial_mismatch_cases')} -> {post.get('initial_mismatch_cases')}  (reduction: {report['delta']['initial_mismatch_cases']:.0f})")
lines.append(f"Fixed by SHAP               : {pre.get('fixed_by_shap')} -> {post.get('fixed_by_shap')}  (change: {report['delta']['fixed_by_shap']:.0f})")
lines.append(f"Unresolved after SHAP       : {pre.get('not_fixed_by_shap')} -> {post.get('not_fixed_by_shap')}  (reduction: {report['delta']['not_fixed_by_shap']:.0f})")
lines.append(f"SHAP fix rate (%)           : {pre.get('shap_fix_rate_percent')} -> {post.get('shap_fix_rate_percent')}  (change: {report['delta']['shap_fix_rate_percent']:.2f})")
lines.append(f"Average mismatch confidence : {pre.get('average_mismatch_confidence')} -> {post.get('average_mismatch_confidence')}  (change: {report['delta']['average_mismatch_confidence']:.4f})")

with open(txt_path, "w") as f:
    f.write("\n".join(lines) + "\n")

print(f"Saved JSON report: {json_path}")
print(f"Saved TXT report : {txt_path}")
print(f"Saved CSV report : {csv_path}")
PY
}

generate_waypoint_recovery_timeline() {
  local debug_dir="$1"
  local out_dir="$2"
  local expected_region="$3"
  local waypoint_name="$4"
  local accept_conf="$5"

  mkdir -p "${out_dir}/recovery_figures"

  /usr/bin/python3 - <<PY
import os
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DEBUG_DIR = "${debug_dir}"
OUT_DIR = os.path.join("${out_dir}", "recovery_figures")
EXPECTED_REGION = "${expected_region}"
WAYPOINT_NAME = "${waypoint_name}"
ACCEPT_THRESH = float("${accept_conf}")

os.makedirs(OUT_DIR, exist_ok=True)

records = []

for fn in sorted(os.listdir(DEBUG_DIR)):
    if not fn.endswith(".json"):
        continue

    path = os.path.join(DEBUG_DIR, fn)
    try:
        with open(path, "r") as f:
            d = json.load(f)
    except Exception:
        continue

    if str(d.get("expected_region", "")).strip() != EXPECTED_REGION:
        continue
    if str(d.get("waypoint_name", "")).strip() != WAYPOINT_NAME:
        continue

    sec = d.get("cloud_stamp_sec", None)
    nsec = d.get("cloud_stamp_nanosec", None)
    if sec is None or nsec is None:
        continue

    t = float(sec) + float(nsec) * 1e-9
    pred = str(d.get("predicted_class", "")).strip()
    conf = float(d.get("confidence", 0.0))

    records.append({
        "time": t,
        "pred": pred,
        "conf": conf,
        "file": fn,
    })

if not records:
    print(f"No recovery records found for {WAYPOINT_NAME} / {EXPECTED_REGION}")
    raise SystemExit(0)

records = sorted(records, key=lambda r: r["time"])

preds = [r["pred"] for r in records]
confs = [r["conf"] for r in records]

label_order = []
for x in [EXPECTED_REGION] + preds:
    if x not in label_order:
        label_order.append(x)

yvals = [label_order.index(p) + 1 for p in preds]
expected_y = label_order.index(EXPECTED_REGION) + 1

first_wrong = None
for i, p in enumerate(preds):
    if p != EXPECTED_REGION:
        first_wrong = i + 1
        break

recovery_idx = None
if first_wrong is not None:
    for i in range(first_wrong, len(preds)):
        if preds[i] == EXPECTED_REGION:
            recovery_idx = i + 1
            break

fig = plt.figure(figsize=(11, 7))

# -------------------------------------------------
# Top panel
# -------------------------------------------------
ax1 = fig.add_subplot(2,1,1)
ax1.plot(range(1, len(records)+1), yvals, '-k', linewidth=1.5)

for i, (yy, pred, conf) in enumerate(zip(yvals, preds, confs), start=1):
    if pred == EXPECTED_REGION:
        color = 'green'
    else:
        color = 'red'
    ax1.scatter(i, yy, s=90, c=color, edgecolors='black', zorder=3)
    ax1.text(i, yy + 0.08, f"{conf:.3f}", ha='center', va='bottom', fontsize=8)

ax1.axhline(expected_y, linestyle='--', linewidth=1.2)
if first_wrong is not None:
    ax1.axvline(first_wrong, linestyle=':', linewidth=1.2)
if recovery_idx is not None:
    ax1.axvline(recovery_idx, linestyle=':', linewidth=1.2)

ax1.set_yticks(range(1, len(label_order)+1))
ax1.set_yticklabels(label_order)
ax1.set_xlabel("Inference / rescan step")
ax1.set_ylabel("Predicted region")
ax1.set_title(f"Recovery sequence for expected {EXPECTED_REGION}", fontweight='bold')
ax1.grid(True, alpha=0.3)

# -------------------------------------------------
# Bottom panel
# -------------------------------------------------
ax2 = fig.add_subplot(2,1,2)
ax2.bar(range(1, len(records)+1), confs)
ax2.plot(range(1, len(records)+1), confs, '-o', linewidth=1.3, color='black')
ax2.axhline(ACCEPT_THRESH, linestyle='--', linewidth=1.2, color='red')

for i, pred in enumerate(preds, start=1):
    ax2.text(i, confs[i-1] + 0.015, pred, rotation=45, ha='left', fontsize=8)

ax2.set_ylim(0, 1.08)
ax2.set_xlabel("Inference / rescan step")
ax2.set_ylabel("Confidence")
ax2.set_title("Confidence evolution during live recovery", fontweight='bold')
ax2.grid(True, alpha=0.3)

fig.suptitle(
    f"Live waypoint recovery: expected {EXPECTED_REGION}",
    fontsize=16,
    fontweight='bold'
)

out_png = os.path.join(
    OUT_DIR,
    f"{WAYPOINT_NAME}_{EXPECTED_REGION}_recovery_timeline.png"
)
plt.tight_layout()
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"Saved recovery timeline: {out_png}")
print("")
print("Sequence:")
for i, r in enumerate(records, start=1):
    print(f"  step {i}: pred={r['pred']} conf={r['conf']:.3f} file={r['file']}")
PY
}

run_phase() {
  local phase_tag="$1"
  local model_path="$2"
  local run_name="$3"
  local collection_mode="$4"
  local enable_xai="$5"
  local require_fresh_xai="$6"
  local advance_on_unresolved_timeout="$7"
  local hole_hover_time="$8"
  local section_hover_time="$9"
  local accept_confidence="${10}"

  # Safer settings so SHAP has time to finish before mission timeout
  local phase_max_wait_for_outputs="25.0"
  local phase_max_collection_wait="25.0"
  local phase_rescan_hover="1.5"
  local phase_required_consecutive_accepts="1"
  local phase_max_rescan_cycles="2"
  local phase_repeat_inference_period="12.0"
  local phase_max_saved_samples="6"
  local phase_require_xai_completed_for_accept="true"
  local phase_max_prediction_history="10"
  local phase_xai_nsamples="8"

  CURRENT_DEBUG_DIR="/home/saras/slam_ws/logs/live_inference_clouds_${run_name}"
  CURRENT_OUT_DIR="/home/saras/slam_ws/logs/live_debug_analysis_${run_name}"
  CURRENT_XAI_DIR="${CURRENT_OUT_DIR}/xai"
  CURRENT_PLOT_DATA_DIR="${CURRENT_OUT_DIR}/plot_data"
  CURRENT_IMAGE_OUT_DIR="${CURRENT_OUT_DIR}/mismatch_images"
  CURRENT_AI_TEXT_DIR="${CURRENT_OUT_DIR}/ai_text"
  CURRENT_MISSION_LOG="${CURRENT_OUT_DIR}/waypoint_mission_stdout.log"
  CURRENT_MISSION_STOP_FLAG="${CURRENT_OUT_DIR}/mission_stopped.flag"
  local inspection_log="${CURRENT_OUT_DIR}/inspection_stdout.log"
  local follower_log="${CURRENT_OUT_DIR}/waypoint_follower_stdout.log"

  mkdir -p \
    "${CURRENT_DEBUG_DIR}" \
    "${CURRENT_OUT_DIR}" \
    "${CURRENT_XAI_DIR}" \
    "${CURRENT_PLOT_DATA_DIR}" \
    "${CURRENT_IMAGE_OUT_DIR}" \
    "${CURRENT_AI_TEXT_DIR}"

  rm -f "${CURRENT_MISSION_STOP_FLAG}"

  if [[ "${phase_tag}" == "collection" ]]; then
    phase_max_wait_for_outputs="25.0"
    phase_max_collection_wait="25.0"
    phase_rescan_hover="1.5"
    phase_required_consecutive_accepts="1"
    phase_max_rescan_cycles="2"
    phase_repeat_inference_period="12.0"
    phase_max_saved_samples="8"
    phase_require_xai_completed_for_accept="true"
    phase_max_prediction_history="10"
    phase_xai_nsamples="8"
  fi

  echo "============================================================"
  echo "Phase           : ${phase_tag}"
  echo "Run name        : ${run_name}"
  echo "Model path      : ${model_path}"
  echo "Collection mode : ${collection_mode}"
  echo "Enable XAI      : ${enable_xai}"
  echo "Accept conf     : ${accept_confidence}"
  echo "Output          : ${CURRENT_OUT_DIR}"
  echo "============================================================"

  echo "Starting inspection_classifier_node..."
  stdbuf -oL -eL ros2 run drone_inspection inspection_classifier_node --ros-args \
    -p use_sim_time:=true \
    -p model_path:="${model_path}" \
    -p regions_json:="${REGIONS_JSON}" \
    -p pose_in:="${POSE_IN}" \
    -p pose_mode:="${POSE_MODE}" \
    -p result_topic:=/inspection/prediction \
    -p xai_image_topic:=/inspection/xai_image \
    -p hole_pose_gate_m:=0.80 \
    -p hole_settle_time_sec:=1.00 \
    -p section_pose_gate_m:=0.35 \
    -p section_settle_time_sec:=0.80 \
    -p enable_xai:="${enable_xai}" \
    -p xai_mode:="${XAI_MODE}" \
    -p xai_output_dir:="${CURRENT_XAI_DIR}" \
    -p xai_nsamples:="${phase_xai_nsamples}" \
    -p enable_hole_width_guard:=false \
    -p enable_hole_y_guard:=false \
    -p hole_family_confidence_threshold:=0.0 \
    -p debug_cloud_dir:="${CURRENT_DEBUG_DIR}" \
    -p allow_repeat_inference_same_waypoint:=true \
    -p repeat_inference_period_sec:="${phase_repeat_inference_period}" \
    -p shap_overlap_topk:=64 \
    -p min_accept_confidence:="${accept_confidence}" \
    -p collection_mode:="${collection_mode}" \
    -p max_saved_samples_per_waypoint:="${phase_max_saved_samples}" \
    > >(tee -a "${inspection_log}") 2>&1 &
  INSPECTION_PID=$!

  sleep 4
  require_alive "inspection_classifier_node" "${INSPECTION_PID}"

  echo "Starting waypoint_follower_node..."
  stdbuf -oL -eL ros2 run drone_inspection waypoint_follower_node --ros-args \
    -p use_sim_time:=true \
    -p reach_hold_time_sec:=1.2 \
    > >(tee -a "${follower_log}") 2>&1 &
  FOLLOWER_PID=$!

  sleep 1
  require_alive "waypoint_follower_node" "${FOLLOWER_PID}"

  echo "Starting waypoint_mission_node..."
  stdbuf -oL -eL ros2 run drone_inspection waypoint_mission_node --ros-args \
    -p use_sim_time:=true \
    -p mission_set:=all \
    -p randomize_mission:=false \
    -p use_fixed_bag_order:=true \
    -p bag_execution_order:="[BAG2, BAG4, BAG3, BAG1]" \
    -p teleport_to_first_waypoint:=true \
    -p teleport_entity_name:=drone \
    -p teleport_service_name:=/gazebo/set_entity_state \
    -p teleport_reference_frame:=world \
    -p teleport_settle_sec:=1.0 \
    -p hole_hover_time_sec:="${hole_hover_time}" \
    -p section_hover_time_sec:="${section_hover_time}" \
    -p require_fresh_prediction:=true \
    -p require_fresh_xai:="${require_fresh_xai}" \
    -p min_fresh_xai_age_sec:=0.25 \
    -p max_wait_for_fresh_outputs_sec:="${phase_max_wait_for_outputs}" \
    -p require_prediction_match:=true \
    -p require_xai_completed_for_accept:="${phase_require_xai_completed_for_accept}" \
    -p min_accept_confidence:="${accept_confidence}" \
    -p max_allowed_shap_overlap:=0.40 \
    -p advance_on_unresolved_timeout:="${advance_on_unresolved_timeout}" \
    -p required_consecutive_accepts:="${phase_required_consecutive_accepts}" \
    -p max_prediction_history:="${phase_max_prediction_history}" \
    -p overlay_enabled:=true \
    -p display_window_enabled:=true \
    -p display_window_name:="Mission + XAI View" \
    -p render_width:=1900 \
    -p render_height:=1050 \
    -p camera_topic:=/drone/inspection_camera/image_raw \
    -p camera_info_topic:=/drone/inspection_camera/camera_info \
    -p prediction_topic:=/inspection/prediction \
    -p xai_image_topic:=/inspection/xai_image \
    -p enable_rescan_recovery:=true \
    -p force_rescan_on_mismatch:=true \
    -p rescan_radius_m:=0.60 \
    -p rescan_hover_time_sec:="${phase_rescan_hover}" \
    -p rescan_required_votes:=1 \
    -p max_rescan_views:=4 \
    -p max_rescan_cycles_per_waypoint:="${phase_max_rescan_cycles}" \
    -p rescan_score_margin:=0.10 \
    -p rescan_diameter_tolerance_m:=0.18 \
    -p rescan_length_tolerance_m:=0.35 \
    -p collection_mode:="${collection_mode}" \
    -p min_saved_samples_hole:=5 \
    -p min_saved_samples_section:=3 \
    -p max_collection_wait_sec:="${phase_max_collection_wait}" \
    > >(tee -a "${CURRENT_MISSION_LOG}") 2>&1 &
  MISSION_PID=$!

  sleep 2
  require_alive "waypoint_mission_node" "${MISSION_PID}"

  echo "All nodes started. Waiting for the mission node to report that the mission has stopped..."
  while [[ ! -f "${CURRENT_MISSION_STOP_FLAG}" ]]; do
    require_alive "inspection_classifier_node" "${INSPECTION_PID}"
    require_alive "waypoint_follower_node" "${FOLLOWER_PID}"

    if ! kill -0 "${MISSION_PID}" 2>/dev/null; then
      echo "waypoint_mission_node exited before 'mission has stopped' was detected."
      exit 1
    fi

    if [[ -f "${CURRENT_MISSION_LOG}" ]]; then
      if grep -Eqi "mission has stopped|mission stopped|state.*stopped|mission complete|mission completed" "${CURRENT_MISSION_LOG}"; then
        echo "done" > "${CURRENT_MISSION_STOP_FLAG}"
        break
      fi
    fi
    sleep 1
  done

  echo "Mission stop message detected. Shutting down ROS nodes for phase ${phase_tag}..."
  stop_ros_nodes
  sleep 2

  if [[ "${phase_tag}" == "collection" ]]; then
    COLLECT_DEBUG_DIR="${CURRENT_DEBUG_DIR}"
    COLLECT_OUT_DIR="${CURRENT_OUT_DIR}"
  else
    EVAL_DEBUG_DIR="${CURRENT_DEBUG_DIR}"
    EVAL_OUT_DIR="${CURRENT_OUT_DIR}"
  fi
}

prepare_live_dataset() {
  echo "Preparing live retraining dataset from: ${COLLECT_GLOB}"
  /usr/bin/python3 - <<PY
import csv
import glob
import json
import math
import os
import random
from collections import defaultdict, Counter

import numpy as np
import torch
import yaml

base_model_path = "${BASE_MODEL_PATH}"
out_root = "${LIVE_PREPARED_ROOT}"
run_glob = "${COLLECT_GLOB}"
num_points = 1024
min_points_hole = 120
min_points_section = 50
random.seed(42)
np.random.seed(42)

os.makedirs(out_root, exist_ok=True)
os.makedirs(os.path.join(out_root, "samples"), exist_ok=True)

ckpt = torch.load(base_model_path, map_location="cpu")
label_to_id = ckpt["label_to_id"]

with open(os.path.join(out_root, "label_to_id.json"), "w") as f:
    json.dump(label_to_id, f, indent=2)

run_dirs = sorted([p for p in glob.glob(run_glob) if os.path.isdir(p)])
print("Matched run dirs:", run_dirs)

records = []
skipped = []

for run_dir in run_dirs:
    run_name = os.path.basename(run_dir)
    for json_path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        stem = os.path.splitext(os.path.basename(json_path))[0]
        npz_path = os.path.join(run_dir, stem + ".npz")
        if not os.path.isfile(npz_path):
            skipped.append((json_path, "missing_npz"))
            continue

        try:
            with open(json_path, "r") as f:
                meta = json.load(f)
            label = str(meta.get("expected_region", "")).strip()
            if label not in label_to_id:
                skipped.append((json_path, f"unknown_label:{label}"))
                continue

            d = np.load(npz_path, allow_pickle=True)
            pts = None
            used_key = None
            for key in ("xyz_clustered", "xyz_cropped", "xyz_aligned"):
                arr = d.get(key, None)
                if arr is not None:
                    arr = np.asarray(arr, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] == 3 and arr.shape[0] > 0:
                        pts = arr
                        used_key = key
                        break

            if pts is None:
                skipped.append((npz_path, "no_valid_points"))
                continue

            min_pts = min_points_hole if label.startswith("Hole_") else min_points_section
            if pts.shape[0] < min_pts:
                skipped.append((npz_path, f"too_few_points:{pts.shape[0]}<{min_pts}"))
                continue

            n = pts.shape[0]
            idx = np.random.choice(n, num_points, replace=(n < num_points))
            sampled = pts[idx].astype(np.float32)
            centroid = sampled.mean(axis=0).astype(np.float32)
            centered = sampled - centroid[None, :]
            scale = float(np.max(np.linalg.norm(centered, axis=1)))
            if not np.isfinite(scale) or scale <= 1e-8:
                scale = 1.0
            norm = (centered / scale).astype(np.float32)

            class_dir = os.path.join(out_root, "samples", label)
            os.makedirs(class_dir, exist_ok=True)
            out_path = os.path.join(class_dir, f"{run_name}__{stem}.npy")

            sample_dict = {
                "points": norm,
                "label": int(label_to_id[label]),
                "centroid": centroid.astype(np.float32),
                "scale": np.float32(scale),
                "expected_region": label,
                "source_run": run_name,
                "source_npz": npz_path,
                "used_points_key": used_key,
            }
            np.save(out_path, sample_dict, allow_pickle=True)

            records.append({
                "run": run_name,
                "label": label,
                "path": out_path,
                "source_npz": npz_path,
                "used_points_key": used_key,
            })
        except Exception as e:
            skipped.append((json_path, f"exception:{e}"))

manifest_path = os.path.join(out_root, "manifest.csv")
with open(manifest_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["run", "label", "path", "source_npz", "used_points_key"])
    w.writeheader()
    w.writerows(records)

with open(os.path.join(out_root, "skipped.json"), "w") as f:
    json.dump(skipped, f, indent=2)

print(f"Prepared samples: {len(records)}")
print(f"Skipped samples : {len(skipped)}")

by_label = Counter(r["label"] for r in records)
print("Counts by label:")
for k in sorted(by_label):
    print(f"  {k}: {by_label[k]}")

run_to_records = defaultdict(list)
for r in records:
    run_to_records[r["run"]].append(r)

unique_runs = sorted(run_to_records.keys())
print("Unique runs for splitting:", unique_runs)

train_files, val_files, test_files = [], [], []

if len(unique_runs) >= 3:
    train_runs = unique_runs[:-2]
    val_run = unique_runs[-2]
    test_run = unique_runs[-1]

    for r in records:
        if r["run"] in train_runs:
            train_files.append(r["path"])
        elif r["run"] == val_run:
            val_files.append(r["path"])
        elif r["run"] == test_run:
            test_files.append(r["path"])

elif len(unique_runs) == 2:
    older, newer = unique_runs[0], unique_runs[1]
    for r in records:
        if r["run"] == older:
            train_files.append(r["path"])

    newer_by_label = defaultdict(list)
    for r in records:
        if r["run"] == newer:
            newer_by_label[r["label"]].append(r["path"])

    for label, files in newer_by_label.items():
        random.shuffle(files)
        for i, p in enumerate(files):
            if i % 2 == 0:
                val_files.append(p)
            else:
                test_files.append(p)

elif len(unique_runs) == 1:
    print("WARNING: only one collection run found; using stratified random fallback split.")
    by_label_paths = defaultdict(list)
    for r in records:
        by_label_paths[r["label"]].append(r["path"])

    for label, files in by_label_paths.items():
        random.shuffle(files)
        n = len(files)
        if n == 1:
            train_files.extend(files)
        elif n == 2:
            train_files.append(files[0])
            val_files.append(files[1])
        else:
            n_train = max(1, int(round(0.8 * n)))
            n_val = max(1, int(round(0.1 * n)))
            n_test = n - n_train - n_val
            if n_test < 1:
                n_test = 1
                if n_train > 1:
                    n_train -= 1
                else:
                    n_val = max(1, n_val - 1)
            train_files.extend(files[:n_train])
            val_files.extend(files[n_train:n_train+n_val])
            test_files.extend(files[n_train+n_val:])
else:
    print("ERROR: no live samples were prepared.")
    raise SystemExit(1)

splits = {
    "train": train_files,
    "val": val_files,
    "test": test_files,
}
with open(os.path.join(out_root, "splits.yaml"), "w") as f:
    yaml.safe_dump(splits, f, sort_keys=False)

pre_cfg = {
    "num_points": num_points,
    "source_priority": ["xyz_clustered", "xyz_cropped", "xyz_aligned"],
    "min_points_hole": min_points_hole,
    "min_points_section": min_points_section,
    "normalization": "sampled centroid + max radius scale",
    "split_strategy": "by_run if >=2 runs else stratified_random_fallback",
    "base_model_for_label_map": base_model_path,
}
with open(os.path.join(out_root, "preprocess_config.json"), "w") as f:
    json.dump(pre_cfg, f, indent=2)

train_counts = Counter()
for p in train_files:
    d = np.load(p, allow_pickle=True).item()
    y = int(d["label"])
    train_counts[y] += 1

id_to_label = {int(v): k for k, v in label_to_id.items()}
weights = {}
if train_counts:
    inv = {y: 1.0 / c for y, c in train_counts.items() if c > 0}
    mean_inv = sum(inv.values()) / max(len(inv), 1)
    for y, lbl in id_to_label.items():
        if y in inv:
            weights[lbl] = float(inv[y] / mean_inv)
        else:
            weights[lbl] = 0.0
else:
    for _, lbl in sorted(id_to_label.items()):
        weights[lbl] = 0.0
with open(os.path.join(out_root, "class_weights.json"), "w") as f:
    json.dump(weights, f, indent=2)

summary = {
    "num_records": len(records),
    "num_unique_runs": len(unique_runs),
    "num_train": len(train_files),
    "num_val": len(val_files),
    "num_test": len(test_files),
    "unique_runs": unique_runs,
}
with open(os.path.join(out_root, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Live prepared dataset written to:", out_root)
print(json.dumps(summary, indent=2))
PY
}

merge_with_clean_if_available() {
  echo "Building merged training dataset root..."
  /usr/bin/python3 - <<PY
import json
import os
from collections import Counter

import numpy as np
import yaml

live_root = "${LIVE_PREPARED_ROOT}"
clean_root = "${CLEAN_PREPARED_DATA_ROOT}"
merged_root = "${MERGED_PREPARED_ROOT}"

os.makedirs(merged_root, exist_ok=True)

with open(os.path.join(live_root, "label_to_id.json"), "r") as f:
    live_label_to_id = json.load(f)
with open(os.path.join(live_root, "splits.yaml"), "r") as f:
    live_splits = yaml.safe_load(f)

merged_splits = {
    "train": list(live_splits.get("train", [])),
    "val": list(live_splits.get("val", [])),
    "test": list(live_splits.get("test", [])),
}

using_clean = False
if clean_root and os.path.isdir(clean_root) and os.path.isfile(os.path.join(clean_root, "splits.yaml")) and os.path.isfile(os.path.join(clean_root, "label_to_id.json")):
    with open(os.path.join(clean_root, "label_to_id.json"), "r") as f:
        clean_label_to_id = json.load(f)
    if clean_label_to_id != live_label_to_id:
        raise RuntimeError("clean label_to_id.json does not match live label_to_id.json")

    with open(os.path.join(clean_root, "splits.yaml"), "r") as f:
        clean_splits = yaml.safe_load(f)

    def absolutize(root, paths):
        out = []
        for p in paths:
            out.append(p if os.path.isabs(p) else os.path.join(root, p))
        return out

    for split in ("train", "val", "test"):
        merged_splits[split] = absolutize(clean_root, clean_splits.get(split, [])) + merged_splits[split]
    using_clean = True
else:
    print("WARNING: CLEAN_PREPARED_DATA_ROOT missing or invalid; training on live-only data.")

with open(os.path.join(merged_root, "label_to_id.json"), "w") as f:
    json.dump(live_label_to_id, f, indent=2)
with open(os.path.join(merged_root, "splits.yaml"), "w") as f:
    yaml.safe_dump(merged_splits, f, sort_keys=False)

pre_cfg = {
    "merged_from_clean": using_clean,
    "clean_root": clean_root,
    "live_root": live_root,
    "paths_in_splits_are_absolute": True,
}
with open(os.path.join(merged_root, "preprocess_config.json"), "w") as f:
    json.dump(pre_cfg, f, indent=2)

train_counts = Counter()
for p in merged_splits["train"]:
    d = np.load(p, allow_pickle=True).item()
    y = int(d["label"])
    train_counts[y] += 1

id_to_label = {int(v): k for k, v in live_label_to_id.items()}
weights = {}
if train_counts:
    inv = {y: 1.0 / c for y, c in train_counts.items() if c > 0}
    mean_inv = sum(inv.values()) / max(len(inv), 1)
    for y, lbl in id_to_label.items():
        if y in inv:
            weights[lbl] = float(inv[y] / mean_inv)
        else:
            weights[lbl] = 0.0
else:
    for _, lbl in sorted(id_to_label.items()):
        weights[lbl] = 0.0
with open(os.path.join(merged_root, "class_weights.json"), "w") as f:
    json.dump(weights, f, indent=2)

summary = {
    "using_clean": using_clean,
    "num_train": len(merged_splits["train"]),
    "num_val": len(merged_splits["val"]),
    "num_test": len(merged_splits["test"]),
}
with open(os.path.join(merged_root, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Merged prepared dataset written to:", merged_root)
print(json.dumps(summary, indent=2))
PY
}

train_new_model() {
  echo "Training new Point Transformer classifier..."
  /usr/bin/python3 "${TRAIN_SCRIPT}" \
    --data-root "${MERGED_PREPARED_ROOT}" \
    --out-dir "${NEW_MODEL_DIR}" \
    --epochs "${TRAIN_EPOCHS}" \
    --batch-size "${TRAIN_BATCH_SIZE}" \
    --lr "${TRAIN_LR}" \
    --weight-decay "${TRAIN_WEIGHT_DECAY}" \
    --dim "${TRAIN_DIM}" \
    --depth "${TRAIN_DEPTH}" \
    --k "${TRAIN_K}" \
    --num-workers "${TRAIN_NUM_WORKERS}" \
    --patience "${TRAIN_PATIENCE}" \
    --dropout "${TRAIN_DROPOUT}"

  if [[ ! -f "${NEW_MODEL_PATH}" ]]; then
    echo "ERROR: training finished but best.pt was not created at ${NEW_MODEL_PATH}"
    exit 1
  fi

  echo "New model ready: ${NEW_MODEL_PATH}"
}

report_retrain_rule() {
  local summary_json="$1"
  if [[ ! -f "${summary_json}" ]]; then
    echo "No mismatch summary JSON found to report retraining rule."
    return 0
  fi

  /usr/bin/python3 - <<PY
import json
summary_path = "${summary_json}"
threshold = int("${RETRAIN_ON_MISMATCH_GTE}")
with open(summary_path, "r") as f:
    d = json.load(f)
mismatch_count = int(d.get("unique_mismatch_cases", 0))
print(f"Collection unique mismatch cases: {mismatch_count}")
if mismatch_count >= threshold:
    print(f"Retraining is justified because unique_mismatch_cases >= {threshold}.")
else:
    print(f"Mismatch threshold not reached (< {threshold}), but this pipeline still proceeds with retraining using the collected data.")
PY
}

report_shap_recovery() {
  local summary_json="$1"
  if [[ ! -f "${summary_json}" ]]; then
    echo "No mismatch summary JSON found to report SHAP recovery."
    return 0
  fi
  /usr/bin/python3 - <<PY
import json

with open("${summary_json}", "r") as f:
    d = json.load(f)

s = d.get("shap_rescan_summary", {}) or {}
rescan_cases = int(s.get("rescan_cases", 0) or 0)
fixed = int(s.get("fixed_by_shap", 0) or 0)
not_fixed = int(s.get("not_fixed_by_shap", 0) or 0)
fix_rate = s.get("fix_rate", None)

print(f"SHAP-guided rescan cases : {rescan_cases}")
print(f"Fixed by SHAP            : {fixed}")
print(f"Not fixed by SHAP        : {not_fixed}")
if fix_rate is not None:
    print(f"SHAP fix rate            : {100.0 * float(fix_rate):.1f}%")
PY
}

choose_retrain_action() {
  local summary_json="$1"

  case "${RETRAIN_DECISION_MODE}" in
    yes|YES|true|TRUE)
      echo "Retrain decision: forced YES by RETRAIN_DECISION_MODE=${RETRAIN_DECISION_MODE}"
      return 0
      ;;
    no|NO|false|FALSE)
      echo "Retrain decision: forced NO by RETRAIN_DECISION_MODE=${RETRAIN_DECISION_MODE}"
      return 1
      ;;
    auto|AUTO)
      if [[ ! -f "${summary_json}" ]]; then
        echo "No summary JSON found; defaulting to retrain in auto mode."
        return 0
      fi

      /usr/bin/python3 - <<PY
import json
with open("${summary_json}", "r") as f:
    d = json.load(f)
mismatch_count = int(d.get("unique_mismatch_cases", 0))
threshold = int("${RETRAIN_ON_MISMATCH_GTE}")
print("yes" if mismatch_count >= threshold else "no")
PY
      return $([[ "$(/usr/bin/python3 - <<PY
import json
with open("${summary_json}", "r") as f:
    d = json.load(f)
mismatch_count = int(d.get("unique_mismatch_cases", 0))
threshold = int("${RETRAIN_ON_MISMATCH_GTE}")
print(0 if mismatch_count >= threshold else 1)
PY
)" == "0" ]] && echo 0 || echo 1)
      ;;
    ask|ASK|*)
      echo ""
      echo "============================================================"
      echo "Collection run finished."
      echo "Choose next action:"
      echo "  1) Retrain classifier using collected results"
      echo "  2) Keep current results and stop"
      echo "============================================================"

      while true; do
        read -r -p "Enter 1 or 2: " user_choice
        case "${user_choice}" in
          1)
            echo "Retrain decision: YES"
            return 0
            ;;
          2)
            echo "Retrain decision: NO"
            return 1
            ;;
          *)
            echo "Invalid input. Please enter 1 or 2."
            ;;
        esac
      done
      ;;
  esac
}

# -----------------------------------------------------------------------------
# MAIN PIPELINE
# -----------------------------------------------------------------------------
echo "============================================================"
echo "Combined future-run pipeline"
echo "Base model         : ${BASE_MODEL_PATH}"
echo "Collect run name   : ${COLLECT_RUN_NAME}"
echo "Eval run name      : ${EVAL_RUN_NAME}"
echo "Collect glob       : ${COLLECT_GLOB}"
echo "Clean prepared     : ${CLEAN_PREPARED_DATA_ROOT:-<none>}"
echo "New model output   : ${NEW_MODEL_DIR}"
echo "Run Gemini         : ${RUN_GEMINI}"
echo "Retrain rule       : mismatch_count >= ${RETRAIN_ON_MISMATCH_GTE}"
echo "Collection conf    : ${COLLECTION_ACCEPT_CONF}"
echo "Evaluation conf    : ${EVALUATION_ACCEPT_CONF}"
echo "============================================================"

echo "Phase 1/5: collection run in Gazebo with SHAP mismatch capture before retraining."
run_phase "collection" "${BASE_MODEL_PATH}" "${COLLECT_RUN_NAME}" true true true true 9.0 6.0 "${COLLECTION_ACCEPT_CONF}"

echo "Post-processing collection run mismatches before retraining..."
postprocess_xai \
  "${COLLECT_OUT_DIR}" \
  "${COLLECT_OUT_DIR}/xai" \
  "${COLLECT_OUT_DIR}/plot_data" \
  "${COLLECT_OUT_DIR}/mismatch_images" \
  "${COLLECT_OUT_DIR}/ai_text" \
  "${RUN_GEMINI}" \
  "pre_retraining" \
  "${COLLECTION_ACCEPT_CONF}"

COLLECT_SUMMARY_JSON="${COLLECT_OUT_DIR}/mismatch_summary.json"
COLLECT_GEMINI_SUMMARY="${COLLECT_OUT_DIR}/ai_text/pre_retraining_gemini_summary.txt"

report_retrain_rule "${COLLECT_SUMMARY_JSON}"
report_shap_recovery "${COLLECT_SUMMARY_JSON}"

write_table4_verification_outputs \
  "${COLLECT_OUT_DIR}" \
  "${COLLECT_OUT_DIR}/xai" \
  "${COLLECT_DEBUG_DIR}" \
  "pre_retraining" \
  "${COLLECTION_ACCEPT_CONF}" \
  5 \
  3
  
write_corrected_results_summary "${COLLECT_OUT_DIR}"
generate_dissertation_run_outputs "${COLLECT_OUT_DIR}" "pre_retraining"
generate_waypoint_recovery_timeline \
  "${COLLECT_DEBUG_DIR}" \
  "${COLLECT_OUT_DIR}" \
  "Hole_10" \
  "WP_HOLE_10" \
  "${COLLECTION_ACCEPT_CONF}"

generate_waypoint_recovery_timeline \
  "${COLLECT_DEBUG_DIR}" \
  "${COLLECT_OUT_DIR}" \
  "Hole_12" \
  "WP_HOLE_12" \
  "${COLLECTION_ACCEPT_CONF}"

if ! choose_retrain_action "${COLLECT_SUMMARY_JSON}"; then
  echo "============================================================"
  echo "Stopping after collection run because you chose not to retrain."
  echo "Collection debug dir     : ${COLLECT_DEBUG_DIR}"
  echo "Collection out dir       : ${COLLECT_OUT_DIR}"
  echo "Collection summary JSON  : ${COLLECT_SUMMARY_JSON}"
  echo "Collection Gemini text   : ${COLLECT_GEMINI_SUMMARY}"
  echo "Table 4 CSV (collect)    : ${COLLECT_OUT_DIR}/table4_results.csv"
  echo "Table 4 TXT (collect)    : ${COLLECT_OUT_DIR}/table4_results.txt"
  echo "Table 4 MD  (collect)    : ${COLLECT_OUT_DIR}/table4_results.md"
  echo "Table 4 frames (collect) : ${COLLECT_OUT_DIR}/table4_frame_metrics.csv"
  echo "Table 4 cover. (collect) : ${COLLECT_OUT_DIR}/table4_region_coverage.csv"
  echo "Recovery fig (Hole 10)  : ${COLLECT_OUT_DIR}/recovery_figures WP_HOLE_10_Hole_10_recovery_timeline.png"
  echo "Recovery fig (Hole 12)  : ${COLLECT_OUT_DIR}/recovery_figures/WP_HOLE_12_Hole_12_recovery_timeline.png"
  echo "============================================================"
  exit 0
fi

echo "Phase 2/5: prepare live dataset from all collection runs."
prepare_live_dataset
merge_with_clean_if_available

echo "Phase 3/5: train the new classifier."
train_new_model

echo "Phase 4/5: rerun evaluation mission in Gazebo with the retrained model."
run_phase "evaluation" "${NEW_MODEL_PATH}" "${EVAL_RUN_NAME}" false true true true 5.5 4.0 "${EVALUATION_ACCEPT_CONF}"

echo "Phase 5/5: post-process post-retraining SHAP results and compare improvements."
postprocess_xai \
  "${EVAL_OUT_DIR}" \
  "${EVAL_OUT_DIR}/xai" \
  "${EVAL_OUT_DIR}/plot_data" \
  "${EVAL_OUT_DIR}/mismatch_images" \
  "${EVAL_OUT_DIR}/ai_text" \
  "${RUN_GEMINI}" \
  "post_retraining" \
  "${EVALUATION_ACCEPT_CONF}" \
  "${COLLECT_SUMMARY_JSON}"

EVAL_SUMMARY_JSON="${EVAL_OUT_DIR}/mismatch_summary.json"
EVAL_GEMINI_SUMMARY="${EVAL_OUT_DIR}/ai_text/post_retraining_gemini_summary.txt"

report_shap_recovery "${EVAL_SUMMARY_JSON}"

write_table4_verification_outputs \
  "${EVAL_OUT_DIR}" \
  "${EVAL_OUT_DIR}/xai" \
  "${EVAL_DEBUG_DIR}" \
  "post_retraining" \
  "${EVALUATION_ACCEPT_CONF}" \
  5 \
  3
  
write_corrected_results_summary "${EVAL_OUT_DIR}"
generate_dissertation_run_outputs "${EVAL_OUT_DIR}" "post_retraining"
generate_pre_post_comparison_outputs \
  "${COLLECT_OUT_DIR}" \
  "${EVAL_OUT_DIR}" \
  "/home/saras/slam_ws/logs/retrain_compare_${STAMP}"
write_before_after_results_report \
  "${COLLECT_OUT_DIR}" \
  "${EVAL_OUT_DIR}" \
  "/home/saras/slam_ws/logs/retrain_compare_${STAMP}"

echo "============================================================"
echo "DONE"
echo "Collection debug dir     : ${COLLECT_DEBUG_DIR}"
echo "Collection out dir       : ${COLLECT_OUT_DIR}"
echo "Collection summary JSON  : ${COLLECT_SUMMARY_JSON}"
echo "Collection Gemini text   : ${COLLECT_GEMINI_SUMMARY}"
echo "Live prepared root       : ${LIVE_PREPARED_ROOT}"
echo "Merged prepared root     : ${MERGED_PREPARED_ROOT}"
echo "New model dir            : ${NEW_MODEL_DIR}"
echo "Eval debug dir           : ${EVAL_DEBUG_DIR}"
echo "Eval out dir             : ${EVAL_OUT_DIR}"
echo "Eval summary JSON        : ${EVAL_SUMMARY_JSON}"
echo "Eval Gemini text         : ${EVAL_GEMINI_SUMMARY}"
echo "MATLAB script (collect)  : ${COLLECT_OUT_DIR}/plot_mismatches_matlab.m"
echo "MATLAB script (eval)     : ${EVAL_OUT_DIR}/plot_mismatches_matlab.m"
echo "Table 4 CSV (collect)    : ${COLLECT_OUT_DIR}/table4_results.csv"
echo "Table 4 TXT (collect)    : ${COLLECT_OUT_DIR}/table4_results.txt"
echo "Table 4 MD  (collect)    : ${COLLECT_OUT_DIR}/table4_results.md"
echo "Table 4 frames (collect) : ${COLLECT_OUT_DIR}/table4_frame_metrics.csv"
echo "Table 4 cover. (collect) : ${COLLECT_OUT_DIR}/table4_region_coverage.csv"
echo "Table 4 CSV (eval)       : ${EVAL_OUT_DIR}/table4_results.csv"
echo "Table 4 TXT (eval)       : ${EVAL_OUT_DIR}/table4_results.txt"
echo "Table 4 MD  (eval)       : ${EVAL_OUT_DIR}/table4_results.md"
echo "Table 4 frames (eval)    : ${EVAL_OUT_DIR}/table4_frame_metrics.csv"
echo "Table 4 cover. (eval)    : ${EVAL_OUT_DIR}/table4_region_coverage.csv"
echo "Corrected JSON (collect)  : ${COLLECT_OUT_DIR}/corrected_results_summary.json"
echo "Corrected TXT  (collect)  : ${COLLECT_OUT_DIR}/corrected_results_summary.txt"
echo "Corrected CSV  (collect)  : ${COLLECT_OUT_DIR}/corrected_results_summary.csv"
echo "Corrected JSON (eval)     : ${EVAL_OUT_DIR}/corrected_results_summary.json"
echo "Corrected TXT  (eval)     : ${EVAL_OUT_DIR}/corrected_results_summary.txt"
echo "Corrected CSV  (eval)     : ${EVAL_OUT_DIR}/corrected_results_summary.csv"
echo "============================================================"

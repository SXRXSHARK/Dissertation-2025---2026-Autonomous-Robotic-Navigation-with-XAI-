#!/usr/bin/env python3
import csv
import json
import math
import os
from pathlib import Path
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STAMP = "20260422_015024"

LIVE_PREPARED_ROOT = Path(f"/home/saras/slam_ws/datasets/live_prepared_{STAMP}")
MERGED_PREPARED_ROOT = Path(f"/home/saras/slam_ws/datasets/merged_prepared_{STAMP}")
NEW_MODEL_DIR = Path(f"/home/saras/slam_ws/pt_runs/retrain_{STAMP}")

PRE_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_collect_retrain_{STAMP}")
POST_DIR = Path(f"/home/saras/slam_ws/logs/live_debug_analysis_eval_retrained_{STAMP}")
COMPARE_DIR = Path(f"/home/saras/slam_ws/logs/retrain_compare_{STAMP}")

PRE_JSON = PRE_DIR / "corrected_results_summary.json"
POST_JSON = POST_DIR / "corrected_results_summary.json"

OUT_TABLES = COMPARE_DIR / "chapter7_tables"
OUT_FIGS = COMPARE_DIR / "chapter7_figures"
OUT_TABLES.mkdir(parents=True, exist_ok=True)
OUT_FIGS.mkdir(parents=True, exist_ok=True)

def load_json(path):
    if path.is_file():
        with open(path, "r") as f:
            return json.load(f)
    return {}

def safe_float(x, default=0.0):
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default

def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def find_history_csv(model_dir):
    candidates = []
    for name in model_dir.rglob("*.csv"):
        candidates.append(name)
    for path in candidates:
        try:
            with open(path, "r") as f:
                reader = csv.DictReader(f)
                fields = [x.lower() for x in (reader.fieldnames or [])]
                if "epoch" in fields and any("loss" in x for x in fields):
                    return path
        except Exception:
            pass
    return None

def find_metrics_json(model_dir):
    for path in model_dir.rglob("*.json"):
        try:
            with open(path, "r") as f:
                d = json.load(f)
            keys = {k.lower() for k in d.keys()}
            if any(k in keys for k in [
                "test_loss", "test_accuracy", "test_macro_f1",
                "best_val_accuracy", "best_val_macro_f1"
            ]):
                return path
        except Exception:
            pass
    return None

def pick_field(fieldnames, options):
    lower_map = {f.lower(): f for f in fieldnames}
    for opt in options:
        if opt.lower() in lower_map:
            return lower_map[opt.lower()]
    return None

# ---------------------------------------------------------
# Load summaries
# ---------------------------------------------------------
pre = load_json(PRE_JSON)
post = load_json(POST_JSON)

live_summary = load_json(LIVE_PREPARED_ROOT / "summary.json")
merged_summary = load_json(MERGED_PREPARED_ROOT / "summary.json")

manifest_path = LIVE_PREPARED_ROOT / "manifest.csv"
class_counts = Counter()
if manifest_path.is_file():
    with open(manifest_path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label = row.get("label", "").strip()
            if label:
                class_counts[label] += 1

# ---------------------------------------------------------
# Table 7.1 Retraining dataset summary
# ---------------------------------------------------------
table71_rows = [
    ["Live prepared dataset", live_summary.get("num_records"), live_summary.get("num_unique_runs"),
     live_summary.get("num_train"), live_summary.get("num_val"), live_summary.get("num_test")],
    ["Merged retraining dataset", "", "", merged_summary.get("num_train"),
     merged_summary.get("num_val"), merged_summary.get("num_test")],
]
write_csv(
    OUT_TABLES / "table_7_1_retraining_dataset_summary.csv",
    ["Dataset", "Total samples", "Unique runs", "Train", "Validation", "Test"],
    table71_rows
)

# ---------------------------------------------------------
# Table 7.2 Live retraining class counts
# ---------------------------------------------------------
table72_rows = [[label, count] for label, count in sorted(class_counts.items())]
write_csv(
    OUT_TABLES / "table_7_2_live_class_counts.csv",
    ["Structural class", "Live sample count"],
    table72_rows
)

# ---------------------------------------------------------
# Table 7.3 Pre/post performance comparison
# ---------------------------------------------------------
pre_initial_acc = safe_float(pre.get("initial_accuracy_percent"))
post_initial_acc = safe_float(post.get("initial_accuracy_percent"))
pre_final_acc = safe_float(pre.get("final_effective_accuracy_percent"))
post_final_acc = safe_float(post.get("final_effective_accuracy_percent"))

pre_mismatch = safe_float(pre.get("initial_mismatch_cases"))
post_mismatch = safe_float(post.get("initial_mismatch_cases"))
pre_fixed = safe_float(pre.get("fixed_by_shap"))
post_fixed = safe_float(post.get("fixed_by_shap"))
pre_unresolved = safe_float(pre.get("not_fixed_by_shap"))
post_unresolved = safe_float(post.get("not_fixed_by_shap"))

table73_rows = [
    ["Total evaluated waypoints", pre.get("total_waypoints"), post.get("total_waypoints"), ""],
    ["Initial correct waypoints", pre.get("initial_correct"), post.get("initial_correct"), safe_float(post.get("initial_correct")) - safe_float(pre.get("initial_correct"))],
    ["Initial mismatch cases", pre_mismatch, post_mismatch, pre_mismatch - post_mismatch],
    ["Initial waypoint accuracy (%)", pre_initial_acc, post_initial_acc, post_initial_acc - pre_initial_acc],
    ["Fixed by SHAP", pre_fixed, post_fixed, post_fixed - pre_fixed],
    ["Unresolved after SHAP", pre_unresolved, post_unresolved, pre_unresolved - post_unresolved],
    ["Final correct after SHAP", pre.get("final_correct_after_shap"), post.get("final_correct_after_shap"), safe_float(post.get("final_correct_after_shap")) - safe_float(pre.get("final_correct_after_shap"))],
    ["Final effective accuracy (%)", pre_final_acc, post_final_acc, post_final_acc - pre_final_acc],
    ["Saved mismatch XAI frames", pre.get("saved_mismatch_xai_frames"), post.get("saved_mismatch_xai_frames"),
     safe_float(pre.get("saved_mismatch_xai_frames")) - safe_float(post.get("saved_mismatch_xai_frames"))],
]
write_csv(
    OUT_TABLES / "table_7_3_pre_post_comparison.csv",
    ["Metric", "Pre-retraining", "Post-retraining", "Change"],
    table73_rows
)

# ---------------------------------------------------------
# Figures
# ---------------------------------------------------------

# Figure 7.1 accuracy comparison
labels = ["Initial accuracy", "Final effective accuracy"]
pre_vals = [pre_initial_acc, pre_final_acc]
post_vals = [post_initial_acc, post_final_acc]
x = np.arange(len(labels))
width = 0.35

plt.figure(figsize=(8,5))
plt.bar(x - width/2, pre_vals, width, label="Pre-retraining")
plt.bar(x + width/2, post_vals, width, label="Post-retraining")
plt.xticks(x, labels)
plt.ylabel("Accuracy (%)")
plt.title("Pre- vs post-retraining accuracy comparison")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure_7_1_pre_post_accuracy.png", dpi=300)
plt.close()

# Figure 7.2 mismatch recovery comparison
labels = ["Initial mismatches", "Fixed by SHAP", "Unresolved"]
pre_vals = [pre_mismatch, pre_fixed, pre_unresolved]
post_vals = [post_mismatch, post_fixed, post_unresolved]
x = np.arange(len(labels))

plt.figure(figsize=(8,5))
plt.bar(x - width/2, pre_vals, width, label="Pre-retraining")
plt.bar(x + width/2, post_vals, width, label="Post-retraining")
plt.xticks(x, labels)
plt.ylabel("Count")
plt.title("Pre- vs post-retraining mismatch comparison")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure_7_2_pre_post_mismatch_comparison.png", dpi=300)
plt.close()

# Figure 7.3 dataset split comparison
live_train = safe_float(live_summary.get("num_train"))
live_val = safe_float(live_summary.get("num_val"))
live_test = safe_float(live_summary.get("num_test"))
merged_train = safe_float(merged_summary.get("num_train"))
merged_val = safe_float(merged_summary.get("num_val"))
merged_test = safe_float(merged_summary.get("num_test"))

labels = ["Train", "Validation", "Test"]
live_vals = [live_train, live_val, live_test]
merged_vals = [merged_train, merged_val, merged_test]
x = np.arange(len(labels))

plt.figure(figsize=(8,5))
plt.bar(x - width/2, live_vals, width, label="Live prepared")
plt.bar(x + width/2, merged_vals, width, label="Merged retraining")
plt.xticks(x, labels)
plt.ylabel("Samples")
plt.title("Retraining dataset partition sizes")
plt.legend()
plt.tight_layout()
plt.savefig(OUT_FIGS / "figure_7_3_dataset_split_comparison.png", dpi=300)
plt.close()

# Figure 7.4 class distribution
if class_counts:
    labels = list(sorted(class_counts.keys()))
    vals = [class_counts[k] for k in labels]
    plt.figure(figsize=(12,5))
    plt.bar(labels, vals)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Live sample count")
    plt.title("Live retraining dataset class distribution")
    plt.tight_layout()
    plt.savefig(OUT_FIGS / "figure_7_4_live_class_distribution.png", dpi=300)
    plt.close()

# ---------------------------------------------------------
# Training history plots (if available)
# ---------------------------------------------------------
history_csv = find_history_csv(NEW_MODEL_DIR)
metrics_json = find_metrics_json(NEW_MODEL_DIR)

if history_csv is not None:
    with open(history_csv, "r") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames or []

    epoch_col = pick_field(fields, ["epoch"])
    train_loss_col = pick_field(fields, ["train_loss", "loss_train", "training_loss"])
    val_loss_col = pick_field(fields, ["val_loss", "validation_loss"])
    val_acc_col = pick_field(fields, ["val_accuracy", "validation_accuracy", "val_acc"])
    val_f1_col = pick_field(fields, ["val_macro_f1", "validation_macro_f1", "val_f1", "macro_f1"])

    epochs = [safe_float(r.get(epoch_col)) for r in rows] if epoch_col else list(range(1, len(rows)+1))

    if train_loss_col or val_loss_col:
        plt.figure(figsize=(8,5))
        if train_loss_col:
            plt.plot(epochs, [safe_float(r.get(train_loss_col)) for r in rows], label="Training loss")
        if val_loss_col:
            plt.plot(epochs, [safe_float(r.get(val_loss_col)) for r in rows], label="Validation loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Retraining loss curves")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_FIGS / "figure_7_5_retraining_loss_curves.png", dpi=300)
        plt.close()

    if val_acc_col:
        plt.figure(figsize=(8,5))
        plt.plot(epochs, [safe_float(r.get(val_acc_col)) for r in rows])
        plt.xlabel("Epoch")
        plt.ylabel("Validation accuracy")
        plt.title("Retraining validation accuracy")
        plt.tight_layout()
        plt.savefig(OUT_FIGS / "figure_7_6_retraining_validation_accuracy.png", dpi=300)
        plt.close()

    if val_f1_col:
        plt.figure(figsize=(8,5))
        plt.plot(epochs, [safe_float(r.get(val_f1_col)) for r in rows])
        plt.xlabel("Epoch")
        plt.ylabel("Validation macro F1-score")
        plt.title("Retraining validation macro F1-score")
        plt.tight_layout()
        plt.savefig(OUT_FIGS / "figure_7_7_retraining_validation_macro_f1.png", dpi=300)
        plt.close()

if metrics_json is not None:
    metrics = load_json(metrics_json)
    candidates = [
        ("Test loss", safe_float(metrics.get("test_loss"), None)),
        ("Test accuracy", safe_float(metrics.get("test_accuracy"), None)),
        ("Test macro F1", safe_float(metrics.get("test_macro_f1"), None)),
    ]
    filtered = [(k, v) for k, v in candidates if v is not None]
    if filtered:
        labels = [x[0] for x in filtered]
        vals = [x[1] for x in filtered]
        plt.figure(figsize=(7,5))
        plt.bar(labels, vals)
        plt.title("Retrained model test metrics")
        plt.tight_layout()
        plt.savefig(OUT_FIGS / "figure_7_8_retrained_test_metrics.png", dpi=300)
        plt.close()

        write_csv(
            OUT_TABLES / "table_7_4_retrained_model_metrics.csv",
            ["Metric", "Value"],
            filtered
        )

# ---------------------------------------------------------
# Write summary text
# ---------------------------------------------------------
summary_txt = COMPARE_DIR / "chapter7_results_pack_summary.txt"
with open(summary_txt, "w") as f:
    f.write("Chapter 7 results pack generated.\n")
    f.write(f"Tables directory : {OUT_TABLES}\n")
    f.write(f"Figures directory: {OUT_FIGS}\n")
    f.write(f"Live summary     : {LIVE_PREPARED_ROOT / 'summary.json'}\n")
    f.write(f"Merged summary   : {MERGED_PREPARED_ROOT / 'summary.json'}\n")
    f.write(f"Pre summary      : {PRE_JSON}\n")
    f.write(f"Post summary     : {POST_JSON}\n")
    if history_csv:
        f.write(f"Training history : {history_csv}\n")
    else:
        f.write("Training history : not found automatically\n")
    if metrics_json:
        f.write(f"Metrics JSON     : {metrics_json}\n")
    else:
        f.write("Metrics JSON     : not found automatically\n")

print("Done.")
print("Tables saved to :", OUT_TABLES)
print("Figures saved to:", OUT_FIGS)
print("Summary file    :", summary_txt)

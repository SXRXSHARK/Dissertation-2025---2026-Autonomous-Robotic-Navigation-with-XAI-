#!/usr/bin/env python3
import os
import json
import glob

ROOT = "/home/saras/slam_ws/logs/live_inference_clouds"

rows = []
for path in sorted(glob.glob(os.path.join(ROOT, "*.json"))):
    with open(path, "r") as f:
        d = json.load(f)
    rows.append({
        "waypoint": d["waypoint_name"],
        "expected": d["expected_region"],
        "predicted": d["predicted_class"],
        "confidence": d["confidence"],
        "top3": ", ".join([f'{x["label"]} ({x["score"]:.3f})' for x in d["top3"]]),
    })

print(f"{'WAYPOINT':<18} {'EXPECTED':<12} {'PREDICTED':<12} {'CONF':<8} TOP3")
print("-" * 90)
correct = 0
for r in rows:
    ok = r["expected"] == r["predicted"]
    if ok:
        correct += 1
    print(
        f"{r['waypoint']:<18} "
        f"{r['expected']:<12} "
        f"{r['predicted']:<12} "
        f"{r['confidence']:<8.3f} "
        f"{r['top3']}"
    )

print("-" * 90)
print(f"Total: {len(rows)}")
print(f"Correct: {correct}")
print(f"Accuracy: {correct/len(rows):.3f}" if rows else "Accuracy: N/A")

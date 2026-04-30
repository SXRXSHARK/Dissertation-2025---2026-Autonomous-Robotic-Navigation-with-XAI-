#!/usr/bin/env python3
"""
make_class_weights.py
Creates class_weights.json for your Point Transformer classifier.

Uses TRAIN split only (splits.yaml) to avoid leakage.
Fix: count==0 classes are excluded from normalization (otherwise weights become tiny).
"""

import os
import json
import argparse
import numpy as np
import yaml


def load_label(path):
    d = np.load(path, allow_pickle=True).item()
    return int(d["label"])


def compute_weights(counts: np.ndarray, method: str, beta: float = 0.9999) -> np.ndarray:
    counts = counts.astype(np.float64)

    w = np.zeros_like(counts, dtype=np.float64)
    present = counts > 0

    if method == "inv":
        w[present] = 1.0 / counts[present]

    elif method == "sqrt_inv":
        w[present] = 1.0 / np.sqrt(counts[present])

    elif method == "effective":
        # Effective number of samples: (1 - beta^n) / (1 - beta)
        # Weight is inverse of effective number.
        eff = (1.0 - np.power(beta, counts[present])) / (1.0 - beta)
        w[present] = 1.0 / np.maximum(eff, 1e-12)

    else:
        raise ValueError("method must be one of: inv, sqrt_inv, effective")

    # Normalize ONLY over present classes so mean weight ~ 1
    w_mean = np.mean(w[present]) if np.any(present) else 1.0
    w[present] = w[present] / max(w_mean, 1e-12)

    # Missing classes stay at 0
    return w.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--method", default="effective", choices=["effective", "inv", "sqrt_inv"])
    ap.add_argument("--beta", type=float, default=0.9999)
    args = ap.parse_args()

    data_root = args.data_root
    splits = yaml.safe_load(open(os.path.join(data_root, "splits.yaml")))
    label_to_id = json.load(open(os.path.join(data_root, "label_to_id.json")))

    num_classes = len(label_to_id)
    id_to_label = {v: k for k, v in label_to_id.items()}

    counts = np.zeros(num_classes, dtype=np.int64)
    for rel in splits["train"]:
        path = rel if os.path.isabs(rel) else os.path.join(data_root, rel)
        y = load_label(path)
        counts[y] += 1

    missing = np.where(counts == 0)[0].tolist()
    if missing:
        print("⚠️ WARNING: missing classes in TRAIN (weight will be 0 for these):")
        print("   ", [(i, id_to_label[i]) for i in missing])

    w = compute_weights(counts, method=args.method, beta=args.beta)

    out = {id_to_label[i]: float(w[i]) for i in range(num_classes)}
    out_path = os.path.join(data_root, "class_weights.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    present = w[w > 0]
    print("✅ Wrote:", out_path)
    print("Counts (train):", counts.tolist())
    if present.size:
        print("Weights min/max (present):", float(present.min()), float(present.max()))
    else:
        print("No present classes found??")


if __name__ == "__main__":
    main()

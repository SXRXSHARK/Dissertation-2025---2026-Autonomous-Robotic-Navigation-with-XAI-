#!/usr/bin/env python3
"""
prepare_point_transformer_dataset.py
------------------------------------
Converts labelled PCDs into normalised .npy samples and creates splits.yaml.

Main behaviour:
  - samples points FIRST
  - computes centroid/scale from the sampled cloud
  - normalises using that SAME centroid/scale
  - stores centroid/scale for training and live-style matching

Recommended for your collected live dataset:
  - use --points 1024
  - use --split-mode per_label
  - keep tiny jitter OFF by default

Writes:
  - label_to_id.json
  - splits.yaml
  - stats.json
  - preprocess_config.json
"""

import os
import json
import random
import argparse
import hashlib
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import open3d as o3d
from tqdm import tqdm
import yaml


def compute_centroid_scale(pts: np.ndarray):
    """Centroid and max radius BEFORE normalisation."""
    if pts.shape[0] == 0:
        return np.zeros(3, dtype=np.float32), np.float32(1.0)

    centroid = pts.mean(axis=0).astype(np.float32)
    centered = pts - centroid[None, :]
    scale = float(np.max(np.linalg.norm(centered, axis=1))) if pts.shape[0] else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return centroid.astype(np.float32), np.float32(scale)


def normalise_points_with_centroid_scale(
    pts: np.ndarray,
    centroid: np.ndarray,
    scale: np.float32,
) -> np.ndarray:
    """Normalise using the SAME centroid and scale that are saved."""
    pts = (pts - centroid[None, :]) / scale
    return pts.astype(np.float32)


def is_label_dir(name: str, include_background: bool) -> bool:
    if name.startswith("Hole_") or name.startswith("Section_"):
        return True
    if include_background and name == "background":
        return True
    return False


def safe_rel_id(rel: Path) -> str:
    return str(rel.with_suffix("")).replace("/", "__")


def stable_uint32_seed(key: str) -> int:
    h = hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(h, byteorder="little", signed=False)


def gather_by_bag_and_label(root: str, include_background: bool):
    rootp = Path(root)
    bag_to_label_paths = {}
    all_labels = set()

    for bagdir in sorted(p for p in rootp.glob("wing_3d_scan*") if p.is_dir()):
        bag_name = bagdir.name
        label_map = defaultdict(list)

        for sub in bagdir.iterdir():
            if not sub.is_dir():
                continue
            if sub.name in {"coverage", "coverage_full"}:
                continue
            if not is_label_dir(sub.name, include_background):
                continue

            files = sorted(str(p) for p in sub.glob("*.pcd"))
            if files:
                label_map[sub.name].extend(files)
                all_labels.add(sub.name)

        if label_map:
            bag_to_label_paths[bag_name] = dict(label_map)

    return bag_to_label_paths, sorted(all_labels)


def split_bags(bag_names, train_ratio, val_ratio, test_ratio, seed):
    """
    Safer split for very small numbers of bags.
    Guarantees non-empty val/test when possible.
    """
    bag_names = list(bag_names)
    rnd = random.Random(seed)
    rnd.shuffle(bag_names)

    n = len(bag_names)
    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": bag_names[:1], "val": [], "test": []}
    if n == 2:
        return {"train": bag_names[:1], "val": bag_names[1:2], "test": []}

    # n >= 3: guarantee at least one bag in each split
    counts = {"train": 1, "val": 1, "test": 1}
    remaining = n - 3

    ratios = {"train": train_ratio, "val": val_ratio, "test": test_ratio}
    raw_extra = {k: remaining * ratios[k] for k in counts}
    extra = {k: int(raw_extra[k]) for k in counts}

    for k in counts:
        counts[k] += extra[k]

    left = remaining - sum(extra.values())

    order = sorted(
        counts.keys(),
        key=lambda k: (raw_extra[k] - extra[k], ratios[k]),
        reverse=True,
    )

    for i in range(left):
        counts[order[i % len(order)]] += 1

    n_train = counts["train"]
    n_val = counts["val"]
    n_test = counts["test"]

    train_bags = bag_names[:n_train]
    val_bags = bag_names[n_train:n_train + n_val]
    test_bags = bag_names[n_train + n_val:n_train + n_val + n_test]

    return {"train": train_bags, "val": val_bags, "test": test_bags}


def split_per_label(files, train_ratio, val_ratio, seed):
    files = list(files)
    rnd = random.Random(seed)
    rnd.shuffle(files)
    n = len(files)

    if n == 0:
        return {"train": [], "val": [], "test": []}
    if n == 1:
        return {"train": files[:1], "val": [], "test": []}
    if n == 2:
        return {"train": files[:1], "val": files[1:2], "test": []}

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    # keep non-empty splits when possible
    if n >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

    return {
        "train": files[:n_train],
        "val": files[n_train:n_train + n_val],
        "test": files[n_train + n_val:],
    }


def summarise_label_presence(splits, out_root: Path):
    """
    Saves which labels appear in which split, useful for checking live-training compatibility.
    """
    presence = {"train": Counter(), "val": Counter(), "test": Counter()}

    for split_name, files in splits.items():
        for f in files:
            fname = Path(f).name
            parts = fname.split("__")
            if len(parts) >= 2:
                label = parts[1]
                presence[split_name][label] += 1

    presence_out = {k: dict(v) for k, v in presence.items()}
    with open(out_root / "label_presence_by_split.json", "w") as f:
        json.dump(presence_out, f, indent=2)

    return presence_out


def convert_all(
    input_root: str,
    output_root: str,
    npts: int = 1024,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 0,
    split_mode: str = "per_label",
    include_background: bool = False,
    min_points: int = 20,
    skip_small_clouds: bool = False,
    tiny_dup_jitter_threshold: int = 0,
    tiny_dup_jitter_std: float = 0.0,
):
    s = train_ratio + val_ratio + test_ratio
    if abs(s - 1.0) > 1e-6:
        raise ValueError(f"train+val+test must sum to 1.0 (got {s})")

    os.makedirs(output_root, exist_ok=True)
    in_root = Path(input_root)
    out_root = Path(output_root)

    bag_to_label_paths, labels = gather_by_bag_and_label(input_root, include_background)
    if not bag_to_label_paths:
        raise RuntimeError(f"No bag folders found under {input_root} (expected wing_3d_scan* dirs).")

    label_to_id = {lbl: i for i, lbl in enumerate(sorted(labels))}
    splits = {"train": [], "val": [], "test": []}

    preprocess_cfg = {
        "points_per_sample": int(npts),
        "sample_first_then_centroid_scale": True,
        "normalization": "points = (sampled_points - centroid) / scale",
        "centroid_source": "sampled_points",
        "scale_source": "sampled_points_max_radius",
        "tiny_dup_jitter_threshold": int(tiny_dup_jitter_threshold),
        "tiny_dup_jitter_std": float(tiny_dup_jitter_std),
        "recommended_for_live_matching": True,
        "recommended_split_mode_for_this_dataset": "per_label",
    }

    stats = {
        "split_mode": split_mode,
        "seed": seed,
        "n_points": npts,
        "include_background": include_background,
        "min_points": min_points,
        "skip_small_clouds": skip_small_clouds,
        "bags": sorted(bag_to_label_paths.keys()),
        "bag_split": None,
        "bag_per_label_split": None,
        "counts": {"train": Counter(), "val": Counter(), "test": Counter()},
        "small_clouds_seen": 0,
        "small_clouds_skipped": 0,
        "read_errors": 0,
        "preprocess_cfg": preprocess_cfg,
    }

    def process_one(pcd_path: str, label: str, split_name: str):
        nonlocal stats

        try:
            pcd = o3d.io.read_point_cloud(pcd_path)
            pts_raw = np.asarray(pcd.points, dtype=np.float32)
        except Exception:
            stats["read_errors"] += 1
            return

        if pts_raw.ndim != 2 or pts_raw.shape[1] != 3 or pts_raw.shape[0] == 0:
            stats["read_errors"] += 1
            return

        raw_count = int(pts_raw.shape[0])

        if raw_count < min_points:
            stats["small_clouds_seen"] += 1
            if skip_small_clouds:
                stats["small_clouds_skipped"] += 1
                return

        per_file_seed = stable_uint32_seed(f"{pcd_path}__{seed}")
        rng = np.random.default_rng(per_file_seed)

        # IMPORTANT: sample FIRST, then compute centroid/scale from sampled cloud
        choice = rng.choice(raw_count, npts, replace=(raw_count < npts))
        pts_sampled_raw = pts_raw[choice].astype(np.float32)

        centroid, scale = compute_centroid_scale(pts_sampled_raw)
        pts_norm = normalise_points_with_centroid_scale(pts_sampled_raw, centroid, scale)

        # Optional tiny jitter for extremely tiny raw clouds; OFF by default
        if tiny_dup_jitter_std > 0.0 and raw_count < tiny_dup_jitter_threshold:
            pts_norm += tiny_dup_jitter_std * rng.normal(size=pts_norm.shape).astype(np.float32)

        arr = {
            "points": pts_norm.astype(np.float32),
            "label": np.int64(label_to_id[label]),
            "centroid": centroid.astype(np.float32),
            "scale": np.float32(scale),
            "num_raw_points": np.int32(raw_count),
            "num_sampled_points": np.int32(npts),
            "source_pcd": str(Path(pcd_path).relative_to(in_root)),
        }

        rel = Path(pcd_path).relative_to(in_root)
        out_name = safe_rel_id(rel) + ".npy"
        out_path = out_root / out_name
        np.save(out_path, arr)

        splits[split_name].append(out_name)
        stats["counts"][split_name][label] += 1

    if split_mode == "bag":
        bag_split = split_bags(bag_to_label_paths.keys(), train_ratio, val_ratio, test_ratio, seed)
        stats["bag_split"] = bag_split

        bag_to_split = {}
        for sp, bags in bag_split.items():
            for b in bags:
                bag_to_split[b] = sp

        for bag_name, label_map in bag_to_label_paths.items():
            sp = bag_to_split[bag_name]
            for label, files in label_map.items():
                for pcd_path in tqdm(files, desc=f"{bag_name} | {label} -> {sp}"):
                    process_one(pcd_path, label, sp)

    elif split_mode == "per_label":
        label_paths = defaultdict(list)
        for _, label_map in bag_to_label_paths.items():
            for label, files in label_map.items():
                label_paths[label].extend(files)

        for label, files in label_paths.items():
            label_seed = stable_uint32_seed(f"{label}__{seed}")
            subsets = split_per_label(files, train_ratio, val_ratio, seed=label_seed)
            for sp, flist in subsets.items():
                for pcd_path in tqdm(flist, desc=f"{label}:{sp}"):
                    process_one(pcd_path, label, sp)

    elif split_mode == "bag_per_label":
        label_bag_files = defaultdict(lambda: defaultdict(list))
        for bag_name, label_map in bag_to_label_paths.items():
            for label, files in label_map.items():
                label_bag_files[label][bag_name].extend(files)

        bag_per_label_split = {}

        for label, bag_map in label_bag_files.items():
            bags_for_label = sorted(bag_map.keys())

            label_seed = stable_uint32_seed(f"{label}__{seed}")
            sp_bags = split_bags(bags_for_label, train_ratio, val_ratio, test_ratio, seed=label_seed)
            bag_per_label_split[label] = sp_bags

            bag_to_sp = {}
            for sp, bags in sp_bags.items():
                for b in bags:
                    bag_to_sp[b] = sp

            for bag_name, files in bag_map.items():
                sp = bag_to_sp[bag_name]
                for pcd_path in tqdm(files, desc=f"{bag_name} | {label} -> {sp}"):
                    process_one(pcd_path, label, sp)

        stats["bag_per_label_split"] = bag_per_label_split

    else:
        raise ValueError("split_mode must be 'bag', 'per_label', or 'bag_per_label'")

    with open(out_root / "label_to_id.json", "w") as f:
        json.dump(label_to_id, f, indent=2)

    with open(out_root / "splits.yaml", "w") as f:
        yaml.safe_dump(splits, f, sort_keys=False)

    with open(out_root / "preprocess_config.json", "w") as f:
        json.dump(preprocess_cfg, f, indent=2)

    presence = summarise_label_presence(splits, out_root)

    stats_out = dict(stats)
    stats_out["counts"] = {k: dict(v) for k, v in stats["counts"].items()}
    stats_out["labels_present_per_split"] = presence
    with open(out_root / "stats.json", "w") as f:
        json.dump(stats_out, f, indent=2)

    total = sum(len(v) for v in splits.values())
    print(f"✅ Converted {total} samples")
    print(f"✅ Labels: {label_to_id}")
    print(f"✅ Splits manifest: {out_root / 'splits.yaml'}")
    print(f"✅ Stats: {out_root / 'stats.json'}")
    print(f"✅ Preprocess config: {out_root / 'preprocess_config.json'}")
    print(f"✅ Label presence by split: {out_root / 'label_presence_by_split.json'}")

    if split_mode == "bag":
        print(f"✅ Bag split: {stats['bag_split']}")
    if split_mode == "bag_per_label":
        print("✅ Bag-per-label split saved in stats.json under 'bag_per_label_split'")
        print("⚠️ For your hole/section dataset, per_label is usually the better training split.")

    if stats["small_clouds_seen"] > 0:
        msg = f"⚠️ Small clouds (<{min_points} pts): seen={stats['small_clouds_seen']}"
        if skip_small_clouds:
            msg += f", skipped={stats['small_clouds_skipped']}"
        else:
            msg += " (kept)"
        print(msg)

    if stats["read_errors"] > 0:
        print(f"⚠️ Read/format errors: {stats['read_errors']}")

    print("\nPer-split counts:")
    for split_name in ["train", "val", "test"]:
        print(f"\n{split_name}:")
        split_counts = stats["counts"][split_name]
        for k, v in sorted(split_counts.items()):
            print(f"  {k}: {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--output-root", required=True)

    # Recommended to match live node
    ap.add_argument("--points", type=int, default=1024)

    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument(
        "--split-mode",
        choices=["bag", "per_label", "bag_per_label"],
        default="per_label",
    )
    ap.add_argument("--include-background", action="store_true")
    ap.add_argument("--min-points", type=int, default=20)
    ap.add_argument("--skip-small-clouds", action="store_true")

    # Keep OFF by default for closer live/train matching
    ap.add_argument("--tiny-dup-jitter-threshold", type=int, default=0)
    ap.add_argument("--tiny-dup-jitter-std", type=float, default=0.0)

    args = ap.parse_args()

    convert_all(
        input_root=args.input_root,
        output_root=args.output_root,
        npts=args.points,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        seed=args.seed,
        split_mode=args.split_mode,
        include_background=args.include_background,
        min_points=args.min_points,
        skip_small_clouds=args.skip_small_clouds,
        tiny_dup_jitter_threshold=args.tiny_dup_jitter_threshold,
        tiny_dup_jitter_std=args.tiny_dup_jitter_std,
    )

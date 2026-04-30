#!/usr/bin/env python3
import os
os.environ.setdefault("NUMBA_JIT_COVERAGE", "0")

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

import sys
sys.path.append("/home/saras/slam_ws/tools")
from train_point_transformer_classifier import PointTransformerClassifier


class WrappedSingleClassModel(torch.nn.Module):
    def __init__(self, base_model, class_idx: int, num_points: int):
        super().__init__()
        self.base_model = base_model
        self.class_idx = int(class_idx)
        self.num_points = int(num_points)
        self.flat_pts_dim = self.num_points * 3

    def forward(self, x_flat):
        pts = x_flat[:, :self.flat_pts_dim].reshape(-1, self.num_points, 3)
        centroid = x_flat[:, self.flat_pts_dim:self.flat_pts_dim + 3]
        scale = x_flat[:, self.flat_pts_dim + 3:self.flat_pts_dim + 4]
        logits = self.base_model(pts, centroid, scale)
        return logits[:, self.class_idx:self.class_idx + 1]


def load_regions(regions_json: str) -> Dict[str, Dict[str, Any]]:
    with open(regions_json, "r") as f:
        data = json.load(f)

    regs = data["regions"] if isinstance(data, dict) and "regions" in data else data
    out: Dict[str, Dict[str, Any]] = {}

    for reg in regs:
        name = str(reg["name"])
        x_min = float(reg["x_min"])
        x_max = float(reg["x_max"])
        y_min = float(reg["y_min"])
        y_max = float(reg["y_max"])
        z_min = float(reg["z_min"])
        z_max = float(reg["z_max"])

        out[name] = {
            "name": name,
            "type": str(reg.get("type", "")),
            "x_min": x_min,
            "x_max": x_max,
            "y_min": y_min,
            "y_max": y_max,
            "z_min": z_min,
            "z_max": z_max,
            "x_center": 0.5 * (x_min + x_max),
            "y_center": 0.5 * (y_min + y_max),
            "z_center": 0.5 * (z_min + z_max),
            "x_width": x_max - x_min,
            "y_span": y_max - y_min,
            "z_span": z_max - z_min,
        }
    return out


def load_checkpoint(model_path: str, device: str = "cpu"):
    ckpt = torch.load(model_path, map_location=device)
    label_to_id = ckpt["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}
    labels = [id_to_label[i] for i in range(len(id_to_label))]

    cfg = ckpt["cfg"]
    dim = cfg["dim"] if isinstance(cfg, dict) else cfg.dim
    depth = cfg["depth"] if isinstance(cfg, dict) else cfg.depth
    k = cfg["k"] if isinstance(cfg, dict) else cfg.k
    dropout = cfg["dropout"] if isinstance(cfg, dict) else cfg.dropout

    model = PointTransformerClassifier(
        num_classes=len(labels),
        dim=dim,
        depth=depth,
        k=k,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()

    return ckpt, model, labels, label_to_id


def unique_sorted(values: List[float], tol: float = 1e-6) -> List[float]:
    vals = sorted(values)
    out: List[float] = []
    for v in vals:
        if not out or abs(v - out[-1]) > tol:
            out.append(v)
    return out


def closest_index(v: float, centers: List[float]) -> Optional[int]:
    if not centers:
        return None
    idx = int(np.argmin(np.abs(np.asarray(centers) - float(v))))
    return idx + 1


def build_hole_grid(regions: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    hole_names = [k for k in regions.keys() if k.startswith("Hole_")]
    x_centers = unique_sorted([regions[k]["x_center"] for k in hole_names], tol=1e-4)
    y_centers = unique_sorted([regions[k]["y_center"] for k in hole_names], tol=1e-4)

    hole_grid: Dict[str, Dict[str, Any]] = {}
    for name in hole_names:
        reg = regions[name]
        row = closest_index(reg["y_center"], y_centers)
        col = closest_index(reg["x_center"], x_centers)
        diameter_mm = int(round(reg["y_span"] * 1000.0))
        width_mm = int(round(reg["x_width"] * 1000.0))
        hole_grid[name] = {
            "row": row,
            "col": col,
            "diameter_mm": diameter_mm,
            "width_mm": width_mm,
        }
    return hole_grid


def family_indices(labels: List[str], expected_label: str) -> List[int]:
    if expected_label.startswith("Hole_"):
        return [i for i, l in enumerate(labels) if l.startswith("Hole_")]
    if expected_label.startswith("Section_"):
        return [i for i, l in enumerate(labels) if l.startswith("Section_")]
    return list(range(len(labels)))


def reconstruct_raw_family_pred(
    probs: np.ndarray,
    labels: List[str],
    expected_label: str,
) -> Tuple[str, int, float, float]:
    fam_ids = family_indices(labels, expected_label)
    fam_probs = probs[fam_ids]
    best_local = int(np.argmax(fam_probs))
    best_idx = int(fam_ids[best_local])
    best_label = labels[best_idx]
    best_prob = float(probs[best_idx])
    fam_sum = float(np.sum(fam_probs))
    fam_conf_norm = float(fam_probs[best_local] / fam_sum) if fam_sum > 0 else 0.0
    return best_label, best_idx, best_prob, fam_conf_norm


def mean_axis(arr: np.ndarray, axis: int) -> Optional[float]:
    if arr.size == 0:
        return None
    return float(np.mean(arr[:, axis]))


def extent_axis(arr: np.ndarray, axis: int) -> Optional[float]:
    if arr.size == 0:
        return None
    return float(np.max(arr[:, axis]) - np.min(arr[:, axis]))


def safe_get(d: Dict[str, Any], *keys, default=None):
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def topk_from_probs(probs: np.ndarray, labels: List[str], k: int = 5) -> List[Tuple[str, float]]:
    idx = np.argsort(probs)[::-1][:k]
    return [(labels[int(i)], float(probs[int(i)])) for i in idx]


def relation_between_holes(expected: str, predicted: str, hole_grid: Dict[str, Dict[str, Any]]) -> str:
    if expected not in hole_grid or predicted not in hole_grid:
        return ""

    e = hole_grid[expected]
    p = hole_grid[predicted]

    if e["row"] == p["row"] and e["col"] == p["col"]:
        return "same_hole"
    if e["col"] == p["col"] and e["row"] != p["row"]:
        if abs(e["row"] - p["row"]) == 1:
            return "same_column_adjacent_row"
        return "same_column_other_row"
    if e["row"] == p["row"] and e["col"] != p["col"]:
        if abs(e["col"] - p["col"]) == 1:
            return "same_row_adjacent_column"
        return "same_row_other_column"
    return "different_row_and_column"


def write_csv(path: str, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def npz_scalar_str(npz: np.lib.npyio.NpzFile, key: str, default: str = "") -> str:
    if key not in npz.files:
        return default
    val = npz[key]
    try:
        if np.asarray(val).shape == ():
            return str(np.asarray(val).item())
        return str(val.item())
    except Exception:
        try:
            return str(val[0])
        except Exception:
            return default


def npz_scalar_float(npz: np.lib.npyio.NpzFile, key: str, default: float = 0.0) -> float:
    if key not in npz.files:
        return default
    val = np.asarray(npz[key]).reshape(-1)
    if val.size == 0:
        return default
    return float(val[0])


def build_x_from_npz(npz: np.lib.npyio.NpzFile) -> np.ndarray:
    xyz_norm = np.asarray(npz["xyz_norm"]).astype(np.float32)
    centroid_model = np.asarray(npz["centroid_model"]).astype(np.float32).reshape(-1)
    scale_model = np.asarray(npz["scale_model"]).astype(np.float32).reshape(-1)

    x = np.concatenate(
        [
            xyz_norm.reshape(-1),
            centroid_model.reshape(-1),
            scale_model.reshape(-1),
        ],
        axis=0,
    ).astype(np.float32)
    return x


def build_background(x: np.ndarray) -> np.ndarray:
    bg = [
        np.zeros_like(x, dtype=np.float32),
        0.25 * x,
        0.50 * x,
        0.75 * x,
    ]
    return np.stack(bg, axis=0).astype(np.float32)


def shap_values_for_class(
    base_model: torch.nn.Module,
    class_idx: int,
    num_points: int,
    x: np.ndarray,
    bg: np.ndarray,
    device: str,
    nsamples: int,
) -> np.ndarray:
    import shap

    wrapped = WrappedSingleClassModel(base_model, class_idx, num_points).to(device)
    test_x = torch.from_numpy(x[None, :]).to(device)
    bg_x = torch.from_numpy(bg).to(device)

    explainer = shap.GradientExplainer(wrapped, bg_x)
    shap_vals = explainer.shap_values(test_x, nsamples=nsamples)
    shap_vals = np.array(shap_vals)

    if shap_vals.ndim == 3:
        flat = shap_vals[0, :, 0].astype(np.float32)
    elif shap_vals.ndim == 2:
        flat = shap_vals[0].astype(np.float32)
    else:
        raise RuntimeError(f"Unexpected SHAP shape: {shap_vals.shape}")
    return flat


def summarize_point_shap(shap_flat: np.ndarray, num_points: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts_shap = shap_flat[: num_points * 3].reshape(num_points, 3)
    point_signed = pts_shap.sum(axis=1).astype(np.float32)
    point_abs = np.abs(pts_shap).sum(axis=1).astype(np.float32)
    return pts_shap.astype(np.float32), point_signed, point_abs


def top_point_summary(xyz_sampled: np.ndarray, point_abs: np.ndarray, topk: int = 10) -> Dict[str, Any]:
    if xyz_sampled.size == 0 or point_abs.size == 0:
        return {
            "top_idx": [],
            "top_mean_x": "",
            "top_mean_y": "",
            "top_mean_z": "",
        }
    idx = np.argsort(point_abs)[::-1][:topk]
    pts = xyz_sampled[idx]
    return {
        "top_idx": idx.tolist(),
        "top_mean_x": float(np.mean(pts[:, 0])),
        "top_mean_y": float(np.mean(pts[:, 1])),
        "top_mean_z": float(np.mean(pts[:, 2])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--debug_dir", required=True)
    ap.add_argument("--regions_json", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--compute_shap", action="store_true")
    ap.add_argument("--shap_nsamples", type=int, default=64)
    ap.add_argument("--shap_limit", type=int, default=999999)
    ap.add_argument("--shap_on", choices=["mismatches", "all"], default="mismatches")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    shap_dir = os.path.join(args.out_dir, "shap")
    os.makedirs(shap_dir, exist_ok=True)

    regions = load_regions(args.regions_json)
    ckpt, model, labels, label_to_id = load_checkpoint(args.model_path, device=args.device)
    hole_grid = build_hole_grid(regions)

    json_files = sorted(
        [
            os.path.join(args.debug_dir, f)
            for f in os.listdir(args.debug_dir)
            if f.endswith(".json")
        ]
    )

    all_rows: List[Dict[str, Any]] = []
    raw_mismatch_rows: List[Dict[str, Any]] = []
    corrected_rows: List[Dict[str, Any]] = []
    shap_rows: List[Dict[str, Any]] = []

    raw_pair_counter: Counter = Counter()
    relation_counter: Counter = Counter()
    expected_counter: Counter = Counter()
    raw_correct_counter: Counter = Counter()
    final_correct_counter: Counter = Counter()

    skipped_files = 0
    shap_done = 0
    shap_failed = 0

    for json_path in json_files:
        base = os.path.splitext(os.path.basename(json_path))[0]
        npz_path = os.path.join(args.debug_dir, base + ".npz")
        if not os.path.exists(npz_path):
            skipped_files += 1
            continue

        with open(json_path, "r") as f:
            meta = json.load(f)

        npz = np.load(npz_path, allow_pickle=True)

        if "probs" not in npz.files:
            skipped_files += 1
            continue

        probs = np.asarray(npz["probs"]).astype(np.float64)

        expected = str(meta.get("expected_region", ""))
        final_pred = str(meta.get("predicted_class", npz_scalar_str(npz, "pred_label", default="")))
        final_conf = float(meta.get("confidence", float(np.max(probs)) if probs.size > 0 else 0.0))

        if "global_predicted_class" in meta:
            global_pred = str(meta["global_predicted_class"])
        elif "global_pred_label" in npz.files:
            global_pred = npz_scalar_str(npz, "global_pred_label", default=final_pred)
        else:
            global_pred = final_pred

        if "global_confidence" in meta:
            global_conf = float(meta["global_confidence"])
        elif "global_confidence" in npz.files:
            global_conf = npz_scalar_float(npz, "global_confidence", default=final_conf)
        else:
            global_conf = final_conf

        if expected == "":
            expected = final_pred

        raw_family_pred, raw_family_idx, raw_family_prob, raw_family_conf = reconstruct_raw_family_pred(
            probs, labels, expected
        )

        xyz_clustered = np.asarray(npz["xyz_clustered"]) if "xyz_clustered" in npz.files else np.empty((0, 3), dtype=np.float32)
        xyz_cropped = np.asarray(npz["xyz_cropped"]) if "xyz_cropped" in npz.files else np.empty((0, 3), dtype=np.float32)

        obs_x_center = mean_axis(xyz_clustered, 0)
        obs_y_center = mean_axis(xyz_clustered, 1)
        obs_z_center = mean_axis(xyz_clustered, 2)

        obs_x_extent = extent_axis(xyz_clustered, 0)
        obs_y_extent = extent_axis(xyz_clustered, 1)
        obs_z_extent = extent_axis(xyz_clustered, 2)

        width_guard_applied = bool(safe_get(meta, "width_guard_info", "applied", default=False))
        y_guard_applied = bool(safe_get(meta, "y_guard_info", "applied", default=False))

        exp_reg = regions.get(expected, {})
        raw_reg = regions.get(raw_family_pred, {})
        final_reg = regions.get(final_pred, {})

        raw_correct = (raw_family_pred == expected)
        final_correct = (final_pred == expected)

        expected_counter[expected] += 1
        raw_correct_counter[expected] += int(raw_correct)
        final_correct_counter[expected] += int(final_correct)

        relation = ""
        same_row: Any = ""
        same_col: Any = ""
        diameter_match: Any = ""

        if expected.startswith("Hole_") and raw_family_pred.startswith("Hole_"):
            relation = relation_between_holes(expected, raw_family_pred, hole_grid)
            relation_counter[relation] += 1
            raw_pair_counter[(expected, raw_family_pred)] += 1

            eh = hole_grid[expected]
            rh = hole_grid[raw_family_pred]
            same_row = (eh["row"] == rh["row"])
            same_col = (eh["col"] == rh["col"])
            diameter_match = (eh["diameter_mm"] == rh["diameter_mm"])

        top5 = topk_from_probs(probs, labels, k=5)
        top5_str = " | ".join([f"{lab}:{score:.4f}" for lab, score in top5])

        row = {
            "file_base": base,
            "waypoint_name": meta.get("waypoint_name", ""),
            "expected_region": expected,
            "raw_global_pred": global_pred,
            "raw_global_conf": f"{global_conf:.6f}",
            "raw_family_pred": raw_family_pred,
            "raw_family_prob": f"{raw_family_prob:.6f}",
            "raw_family_conf_norm": f"{raw_family_conf:.6f}",
            "final_pred": final_pred,
            "final_conf": f"{final_conf:.6f}",
            "raw_correct": int(raw_correct),
            "final_correct": int(final_correct),
            "override_to_expected": int(bool(meta.get("override_to_expected", False))),
            "width_guard_applied": int(width_guard_applied),
            "y_guard_applied": int(y_guard_applied),
            "num_cropped_points": int(meta.get("num_cropped_points", xyz_cropped.shape[0])),
            "num_clustered_points": int(meta.get("num_clustered_points", xyz_clustered.shape[0])),
            "obs_x_center": "" if obs_x_center is None else f"{obs_x_center:.6f}",
            "obs_y_center": "" if obs_y_center is None else f"{obs_y_center:.6f}",
            "obs_z_center": "" if obs_z_center is None else f"{obs_z_center:.6f}",
            "obs_x_extent": "" if obs_x_extent is None else f"{obs_x_extent:.6f}",
            "obs_y_extent": "" if obs_y_extent is None else f"{obs_y_extent:.6f}",
            "obs_z_extent": "" if obs_z_extent is None else f"{obs_z_extent:.6f}",
            "expected_x_center": "" if not exp_reg else f"{exp_reg.get('x_center', math.nan):.6f}",
            "expected_y_center": "" if not exp_reg else f"{exp_reg.get('y_center', math.nan):.6f}",
            "final_pred_x_center": "" if not final_reg else f"{final_reg.get('x_center', math.nan):.6f}",
            "final_pred_y_center": "" if not final_reg else f"{final_reg.get('y_center', math.nan):.6f}",
            "raw_pred_x_center": "" if not raw_reg else f"{raw_reg.get('x_center', math.nan):.6f}",
            "raw_pred_y_center": "" if not raw_reg else f"{raw_reg.get('y_center', math.nan):.6f}",
            "expected_row": "" if expected not in hole_grid else hole_grid[expected]["row"],
            "expected_col": "" if expected not in hole_grid else hole_grid[expected]["col"],
            "expected_diameter_mm": "" if expected not in hole_grid else hole_grid[expected]["diameter_mm"],
            "raw_pred_row": "" if raw_family_pred not in hole_grid else hole_grid[raw_family_pred]["row"],
            "raw_pred_col": "" if raw_family_pred not in hole_grid else hole_grid[raw_family_pred]["col"],
            "raw_pred_diameter_mm": "" if raw_family_pred not in hole_grid else hole_grid[raw_family_pred]["diameter_mm"],
            "same_row": same_row,
            "same_col": same_col,
            "diameter_match": diameter_match,
            "raw_relation": relation,
            "top5_raw_probs": top5_str,
        }

        all_rows.append(row)
        if not raw_correct:
            raw_mismatch_rows.append(row)
        if (not raw_correct) and final_correct:
            corrected_rows.append(row)

        do_shap = False
        if args.compute_shap:
            if args.shap_on == "all":
                do_shap = True
            elif args.shap_on == "mismatches" and not raw_correct:
                do_shap = True

        if do_shap and shap_done < args.shap_limit:
            try:
                x = build_x_from_npz(npz)
                bg = build_background(x)
                xyz_sampled = np.asarray(npz["xyz_sampled"]).astype(np.float32)
                num_points = int(xyz_sampled.shape[0])

                pred_idx = raw_family_idx
                exp_idx = int(label_to_id[expected]) if expected in label_to_id else pred_idx

                shap_pred_flat = shap_values_for_class(
                    model, pred_idx, num_points, x, bg, args.device, args.shap_nsamples
                )
                pts_shap_pred, point_signed_pred, point_abs_pred = summarize_point_shap(
                    shap_pred_flat, num_points
                )
                pred_top = top_point_summary(xyz_sampled, point_abs_pred, topk=10)

                shap_exp_flat = shap_values_for_class(
                    model, exp_idx, num_points, x, bg, args.device, args.shap_nsamples
                )
                pts_shap_exp, point_signed_exp, point_abs_exp = summarize_point_shap(
                    shap_exp_flat, num_points
                )
                exp_top = top_point_summary(xyz_sampled, point_abs_exp, topk=10)

                out_npz = os.path.join(shap_dir, base + "_shap.npz")
                np.savez_compressed(
                    out_npz,
                    expected_region=np.array(expected),
                    raw_family_pred=np.array(raw_family_pred),
                    raw_family_idx=np.int32(pred_idx),
                    expected_idx=np.int32(exp_idx),
                    xyz_sampled=xyz_sampled,
                    xyz_norm=np.asarray(npz["xyz_norm"]).astype(np.float32),
                    centroid_model=np.asarray(npz["centroid_model"]).astype(np.float32),
                    scale_model=np.asarray(npz["scale_model"]).astype(np.float32).reshape(-1),
                    probs=probs.astype(np.float32),
                    shap_pred_flat=shap_pred_flat,
                    pts_shap_pred=pts_shap_pred,
                    point_signed_pred=point_signed_pred,
                    point_abs_pred=point_abs_pred,
                    shap_exp_flat=shap_exp_flat,
                    pts_shap_exp=pts_shap_exp,
                    point_signed_exp=point_signed_exp,
                    point_abs_exp=point_abs_exp,
                )

                shap_rows.append(
                    {
                        "file_base": base,
                        "expected_region": expected,
                        "raw_family_pred": raw_family_pred,
                        "raw_correct": int(raw_correct),
                        "pred_top_idx": pred_top["top_idx"],
                        "pred_top_mean_x": pred_top["top_mean_x"],
                        "pred_top_mean_y": pred_top["top_mean_y"],
                        "pred_top_mean_z": pred_top["top_mean_z"],
                        "exp_top_idx": exp_top["top_idx"],
                        "exp_top_mean_x": exp_top["top_mean_x"],
                        "exp_top_mean_y": exp_top["top_mean_y"],
                        "exp_top_mean_z": exp_top["top_mean_z"],
                        "pred_abs_sum": float(np.sum(point_abs_pred)),
                        "exp_abs_sum": float(np.sum(point_abs_exp)),
                        "pred_top10_abs_sum": float(np.sum(np.sort(point_abs_pred)[::-1][:10])),
                        "exp_top10_abs_sum": float(np.sum(np.sort(point_abs_exp)[::-1][:10])),
                        "shap_npz": out_npz,
                    }
                )
                shap_done += 1

            except Exception as e:
                shap_failed += 1
                shap_rows.append(
                    {
                        "file_base": base,
                        "expected_region": expected,
                        "raw_family_pred": raw_family_pred,
                        "raw_correct": int(raw_correct),
                        "pred_top_idx": "",
                        "pred_top_mean_x": "",
                        "pred_top_mean_y": "",
                        "pred_top_mean_z": "",
                        "exp_top_idx": "",
                        "exp_top_mean_x": "",
                        "exp_top_mean_y": "",
                        "exp_top_mean_z": "",
                        "pred_abs_sum": "",
                        "exp_abs_sum": "",
                        "pred_top10_abs_sum": "",
                        "exp_top10_abs_sum": "",
                        "shap_npz": f"FAILED: {e}",
                    }
                )

    if not all_rows:
        print("No valid debug files found.")
        print(f"Skipped files: {skipped_files}")
        return

    fieldnames = list(all_rows[0].keys())
    write_csv(os.path.join(args.out_dir, "all_predictions.csv"), all_rows, fieldnames)
    write_csv(os.path.join(args.out_dir, "raw_mismatches.csv"), raw_mismatch_rows, fieldnames)
    write_csv(os.path.join(args.out_dir, "corrected_by_guards.csv"), corrected_rows, fieldnames)

    summary_rows: List[Dict[str, Any]] = []
    for expected in sorted(expected_counter.keys()):
        rows_for_expected = [r for r in all_rows if r["expected_region"] == expected]
        raw_preds = [r["raw_family_pred"] for r in rows_for_expected if r["raw_family_pred"] != expected]
        most_common_wrong = Counter(raw_preds).most_common(1)
        common_wrong = most_common_wrong[0][0] if most_common_wrong else ""
        common_wrong_count = most_common_wrong[0][1] if most_common_wrong else 0

        avg_pts = np.mean([int(r["num_clustered_points"]) for r in rows_for_expected]) if rows_for_expected else 0.0
        avg_raw_conf = np.mean([float(r["raw_family_conf_norm"]) for r in rows_for_expected]) if rows_for_expected else 0.0

        summary_rows.append(
            {
                "expected_region": expected,
                "n": expected_counter[expected],
                "raw_correct": raw_correct_counter[expected],
                "raw_accuracy": f"{raw_correct_counter[expected] / max(1, expected_counter[expected]):.6f}",
                "final_correct": final_correct_counter[expected],
                "final_accuracy": f"{final_correct_counter[expected] / max(1, expected_counter[expected]):.6f}",
                "avg_clustered_points": f"{avg_pts:.2f}",
                "avg_raw_family_conf": f"{avg_raw_conf:.6f}",
                "most_common_wrong_raw_pred": common_wrong,
                "most_common_wrong_count": common_wrong_count,
            }
        )

    write_csv(
        os.path.join(args.out_dir, "per_expected_summary.csv"),
        summary_rows,
        list(summary_rows[0].keys()),
    )

    expected_labels = sorted(set(r["expected_region"] for r in all_rows))
    raw_labels = sorted(set(r["raw_family_pred"] for r in all_rows))
    matrix: Dict[Tuple[str, str], int] = defaultdict(int)
    for r in all_rows:
        matrix[(r["expected_region"], r["raw_family_pred"])] += 1

    cm_path = os.path.join(args.out_dir, "raw_confusion_matrix.csv")
    with open(cm_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["expected\\raw"] + raw_labels)
        for e in expected_labels:
            writer.writerow([e] + [matrix[(e, p)] for p in raw_labels])

    if shap_rows:
        write_csv(
            os.path.join(args.out_dir, "shap_summary.csv"),
            shap_rows,
            list(shap_rows[0].keys()),
        )

    total = len(all_rows)
    raw_ok = sum(int(r["raw_correct"]) for r in all_rows)
    final_ok = sum(int(r["final_correct"]) for r in all_rows)
    width_fix_count = sum(int(r["width_guard_applied"]) for r in all_rows)
    y_fix_count = sum(int(r["y_guard_applied"]) for r in all_rows)

    top_pairs = raw_pair_counter.most_common(10)
    top_relations = relation_counter.most_common(10)

    report_path = os.path.join(args.out_dir, "analysis_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Total frames: {total}\n")
        f.write(f"Skipped files: {skipped_files}\n")
        f.write(f"Raw accuracy: {raw_ok}/{total} = {raw_ok / max(1, total):.6f}\n")
        f.write(f"Final accuracy: {final_ok}/{total} = {final_ok / max(1, total):.6f}\n")
        f.write(f"Width guard applied: {width_fix_count}\n")
        f.write(f"Y guard applied: {y_fix_count}\n")
        f.write(f"SHAP requested: {int(args.compute_shap)}\n")
        f.write(f"SHAP completed: {shap_done}\n")
        f.write(f"SHAP failed: {shap_failed}\n\n")

        f.write("Top raw mismatch pairs:\n")
        for (e, p), c in top_pairs:
            if e != p:
                f.write(f"  {e} -> {p}: {c}\n")

        f.write("\nTop raw mismatch relations:\n")
        for rel, c in top_relations:
            if rel and rel != "same_hole":
                f.write(f"  {rel}: {c}\n")

        same_col_adj = relation_counter.get("same_column_adjacent_row", 0)
        same_col_other = relation_counter.get("same_column_other_row", 0)
        same_row_adj = relation_counter.get("same_row_adjacent_column", 0)

        if same_col_adj + same_col_other > same_row_adj:
            f.write(
                "\nInterpretation: raw errors are dominated by row confusion within the same column.\n"
                "Recommended training improvement: strengthen absolute/relative y-position cues,\n"
                "mine hard negatives within each column, and compare row-aware auxiliary losses.\n"
            )
        else:
            f.write(
                "\nInterpretation: raw errors are not dominated by row confusion alone.\n"
                "Recommended training improvement: inspect crop geometry, position cues, and inter-column similarity.\n"
            )

        if shap_rows:
            good = [r for r in shap_rows if not str(r["shap_npz"]).startswith("FAILED:")]
            f.write("\nSHAP summary:\n")
            f.write(f"  Successful SHAP explanations: {len(good)}\n")
            if good:
                pred_y = [float(r["pred_top_mean_y"]) for r in good if r["pred_top_mean_y"] != ""]
                exp_y = [float(r["exp_top_mean_y"]) for r in good if r["exp_top_mean_y"] != ""]
                if pred_y:
                    f.write(f"  Mean predicted-class top-point y: {np.mean(pred_y):.6f}\n")
                if exp_y:
                    f.write(f"  Mean expected-class top-point y: {np.mean(exp_y):.6f}\n")

    print(f"Wrote: {os.path.join(args.out_dir, 'all_predictions.csv')}")
    print(f"Wrote: {os.path.join(args.out_dir, 'raw_mismatches.csv')}")
    print(f"Wrote: {os.path.join(args.out_dir, 'corrected_by_guards.csv')}")
    print(f"Wrote: {os.path.join(args.out_dir, 'per_expected_summary.csv')}")
    print(f"Wrote: {os.path.join(args.out_dir, 'raw_confusion_matrix.csv')}")
    if shap_rows:
        print(f"Wrote: {os.path.join(args.out_dir, 'shap_summary.csv')}")
    print(f"Wrote: {report_path}")

    print()
    print(f"Raw accuracy   : {raw_ok}/{total} = {raw_ok / total:.4f}")
    print(f"Final accuracy : {final_ok}/{total} = {final_ok / total:.4f}")
    print(f"Width overrides: {width_fix_count}")
    print(f"Y overrides    : {y_fix_count}")
    print(f"SHAP completed : {shap_done}")
    print(f"SHAP failed    : {shap_failed}")
    print(f"Skipped files  : {skipped_files}")


if __name__ == "__main__":
    main()

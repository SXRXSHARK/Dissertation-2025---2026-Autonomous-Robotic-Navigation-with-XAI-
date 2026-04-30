#!/usr/bin/env python3
import argparse
import os
import math
import json
import csv
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore


def quat_to_R(q):
    x, y, z, w = [float(v) for v in q]
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)],
            [2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)],
            [2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)],
        ],
        dtype=float,
    )


def R_to_quat(Rm):
    from scipy.spatial.transform import Rotation as R
    q = R.from_matrix(Rm).as_quat()
    return np.array(q, dtype=float)


def rot_err_deg(R_gt, R_est):
    R_err = R_gt.T @ R_est
    tr = float(np.trace(R_err))
    val = (tr - 1.0) / 2.0
    val = float(np.clip(val, -1.0, 1.0))
    return float(math.degrees(math.acos(val)))


def make_T(t, q):
    T = np.eye(4, dtype=float)
    T[:3, :3] = quat_to_R(q)
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def split_T(T):
    t = np.array(T[:3, 3], dtype=float)
    q = R_to_quat(np.array(T[:3, :3], dtype=float))
    return t, q


def load_transform_json(path):
    with open(path, "r") as f:
        obj = json.load(f)

    if isinstance(obj, dict) and "matrix" in obj:
        T = np.array(obj["matrix"], dtype=float)
    else:
        T = np.array(obj, dtype=float)

    if T.shape != (4, 4):
        raise RuntimeError(f"Transform at {path} must be 4x4")
    return T


def pose_from_any(msg):
    candidates = [
        ("pose.pose", lambda m: m.pose.pose),
        ("pose", lambda m: m.pose),
        ("self", lambda m: m),
    ]

    last_err = None
    for _, getter in candidates:
        try:
            P = getter(msg)
            p = P.position
            q = P.orientation
            t = np.array([p.x, p.y, p.z], dtype=float)
            quat = np.array([q.x, q.y, q.z, q.w], dtype=float)
            return t, quat
        except Exception as e:
            last_err = e

    raise AttributeError(
        f"Could not extract pose from message type {type(msg)}; last error: {last_err}"
    )


def pc2_to_xyz(msg):
    import struct

    field_map = {f.name: f.offset for f in msg.fields}
    if not all(k in field_map for k in ("x", "y", "z")):
        raise RuntimeError("PointCloud2 missing x/y/z fields")

    offx, offy, offz = field_map["x"], field_map["y"], field_map["z"]
    step = msg.point_step
    npts = msg.width * msg.height
    data = msg.data

    pts = np.empty((npts, 3), dtype=np.float32)
    for i in range(npts):
        base = i * step
        pts[i, 0] = struct.unpack_from("<f", data, base + offx)[0]
        pts[i, 1] = struct.unpack_from("<f", data, base + offy)[0]
        pts[i, 2] = struct.unpack_from("<f", data, base + offz)[0]

    mask = np.isfinite(pts).all(axis=1)
    return pts[mask]


def o3d_from_xyz(xyz):
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
    return p


def icp_rmse_and_fitness(source_pcd, target_pcd, max_corr=0.20):
    reg = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_pcd,
        max_corr,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    return float(reg.inlier_rmse), float(reg.fitness)


def pick_default_typestore():
    for name in ("ROS2_HUMBLE", "ROS2_IRON", "ROS2_GALACTIC", "ROS2_FOXY"):
        if hasattr(Stores, name):
            return get_typestore(getattr(Stores, name))
    return get_typestore(list(Stores)[0])


def nearest_time(t, times, max_dt_ns):
    i = int(np.searchsorted(times, t))
    cands = []
    if 0 <= i < len(times):
        cands.append(times[i])
    if 0 <= i - 1 < len(times):
        cands.append(times[i - 1])
    if not cands:
        return None
    best = min(cands, key=lambda x: abs(int(x) - int(t)))
    if abs(int(best) - int(t)) > max_dt_ns:
        return None
    return int(best)


def summarize_array(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"mean": None, "median": None, "p90": None, "max": None}
    return {
        "mean": float(np.mean(a)),
        "median": float(np.median(a)),
        "p90": float(np.percentile(a, 90)),
        "max": float(np.max(a)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag", required=True)
    ap.add_argument("--gt_topic", required=True)
    ap.add_argument("--est_topic", required=True)
    ap.add_argument("--cloud_topic", required=True)
    ap.add_argument("--cad_pcd", required=True)
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--icp_max_corr", type=float, default=0.20)
    ap.add_argument("--fitness_thr", type=float, default=0.60)
    ap.add_argument("--rmse_thr", type=float, default=0.30)
    ap.add_argument("--pose_trans_good_thr", type=float, default=0.10)
    ap.add_argument("--pose_rot_good_thr", type=float, default=5.0)
    ap.add_argument("--outdir", default="eval_out_table1")
    ap.add_argument("--sync_gt_ms", type=float, default=50.0)
    ap.add_argument("--sync_cloud_ms", type=float, default=100.0)
    ap.add_argument("--T_gt_to_cad_json", default="", help="Optional 4x4 transform taking GT frame into CAD frame")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    T_gt_to_cad = np.eye(4, dtype=float)
    if args.T_gt_to_cad_json:
        T_gt_to_cad = load_transform_json(args.T_gt_to_cad_json)

    bag_path = Path(args.bag)
    meta = bag_path / "metadata.yaml"
    if not meta.is_file():
        raise RuntimeError(f"--bag must contain metadata.yaml. Got: {args.bag}")

    cad = o3d.io.read_point_cloud(args.cad_pcd)
    if len(cad.points) == 0:
        raise RuntimeError(f"CAD PCD loaded but has 0 points: {args.cad_pcd}")
    cad = cad.voxel_down_sample(args.voxel)

    typestore = pick_default_typestore()

    gt, est, clouds = {}, {}, {}
    seen_topics = set()
    type_map = {}

    with AnyReader([bag_path], default_typestore=typestore) as reader:
        for c in reader.connections:
            type_map[c.topic] = c.msgtype

        for conn, t, raw in reader.messages():
            seen_topics.add(conn.topic)
            if conn.topic not in (args.gt_topic, args.est_topic, args.cloud_topic):
                continue

            msg = reader.deserialize(raw, conn.msgtype)

            if conn.topic == args.gt_topic:
                gt[t] = pose_from_any(msg)
            elif conn.topic == args.est_topic:
                est[t] = pose_from_any(msg)
            elif conn.topic == args.cloud_topic:
                try:
                    clouds[t] = pc2_to_xyz(msg)
                except Exception:
                    pass

    with open(os.path.join(args.outdir, "bag_topics.json"), "w") as f:
        json.dump({k: type_map.get(k, "unknown") for k in sorted(seen_topics)}, f, indent=2)

    if len(gt) == 0 or len(est) == 0:
        raise RuntimeError(
            "No GT or EST poses read.\n"
            f"GT topic '{args.gt_topic}' type: {type_map.get(args.gt_topic)}\n"
            f"EST topic '{args.est_topic}' type: {type_map.get(args.est_topic)}\n"
            f"See: {os.path.join(args.outdir, 'bag_topics.json')}"
        )

    gt_times = np.array(sorted(gt.keys()), dtype=np.int64)
    est_times = np.array(sorted(est.keys()), dtype=np.int64)
    cloud_times = np.array(sorted(clouds.keys()), dtype=np.int64)

    max_gt_dt_ns = int(args.sync_gt_ms * 1e6)
    max_cloud_dt_ns = int(args.sync_cloud_ms * 1e6)

    rows = []
    traj_gt, traj_est = [], []

    for t_est in est_times:
        t_gt = nearest_time(t_est, gt_times, max_gt_dt_ns)
        if t_gt is None:
            continue

        tvec_gt_raw, q_gt_raw = gt[t_gt]
        tvec_est, q_est = est[int(t_est)]

        T_gt_raw = make_T(tvec_gt_raw, q_gt_raw)
        T_gt = T_gt_to_cad @ T_gt_raw
        tvec_gt, q_gt = split_T(T_gt)

        R_gt = quat_to_R(q_gt)
        R_est = quat_to_R(q_est)

        e_t = float(np.linalg.norm(tvec_est - tvec_gt))
        e_r = float(rot_err_deg(R_gt, R_est))

        traj_gt.append(tvec_gt)
        traj_est.append(tvec_est)

        rmse = np.nan
        fitness = np.nan
        t_cloud = nearest_time(t_est, cloud_times, max_cloud_dt_ns)
        have_cloud = 0

        if t_cloud is not None:
            xyz = clouds[int(t_cloud)]
            src = o3d_from_xyz(xyz).voxel_down_sample(args.voxel)
            if len(src.points) > 0:
                have_cloud = 1
                src.transform(make_T(tvec_est, q_est))
                rmse, fitness = icp_rmse_and_fitness(src, cad, max_corr=args.icp_max_corr)

        pose_good = int((e_t <= args.pose_trans_good_thr) and (e_r <= args.pose_rot_good_thr))
        icp_good = int(
            (fitness == fitness)
            and (rmse == rmse)
            and (fitness >= args.fitness_thr)
            and (rmse <= args.rmse_thr)
        )

        # Table 1 success should reflect pose accuracy.
        success = pose_good

        rows.append([
            int(t_est),
            int(t_gt),
            int(t_cloud) if t_cloud is not None else -1,
            abs(int(t_est) - int(t_gt)) / 1e6,
            abs(int(t_est) - int(t_cloud)) / 1e6 if t_cloud is not None else np.nan,
            e_t,
            e_r,
            rmse,
            fitness,
            pose_good,
            success,
            icp_good,
            have_cloud,
        ])

    if len(rows) == 0:
        raise RuntimeError("No matched frames.")

    arr = np.array(rows, dtype=float)

    trans_stats = summarize_array(arr[:, 5])
    rot_stats = summarize_array(arr[:, 6])
    rmse_stats = summarize_array(arr[:, 7])
    fit_stats = summarize_array(arr[:, 8])

    summary = {
        "mean_translation_error_m": trans_stats["mean"],
        "mean_rotation_error_deg": rot_stats["mean"],
        "mean_icp_rmse_m": rmse_stats["mean"],
        "success_rate_percent": float(np.nanmean(arr[:, 10]) * 100.0),

        "median_translation_error_m": trans_stats["median"],
        "median_rotation_error_deg": rot_stats["median"],
        "median_icp_rmse_m": rmse_stats["median"],
        "mean_icp_fitness": fit_stats["mean"],
        "median_icp_fitness": fit_stats["median"],
        "p90_translation_error_m": trans_stats["p90"],
        "p90_rotation_error_deg": rot_stats["p90"],
        "max_translation_error_m": trans_stats["max"],
        "max_rotation_error_deg": rot_stats["max"],

        "n_frames": int(len(rows)),
        "n_with_cloud": int(np.sum(arr[:, 12] > 0.5)),
        "pose_good_rate_percent": float(np.mean(arr[:, 9]) * 100.0),
        "icp_good_rate_percent": float(np.mean(arr[:, 11]) * 100.0),

        "frames_trans_err_le_pose_thr": int(np.sum(arr[:, 5] <= args.pose_trans_good_thr)),
        "frames_rot_err_le_pose_thr": int(np.sum(arr[:, 6] <= args.pose_rot_good_thr)),
        "frames_trans_err_gt_1m": int(np.sum(arr[:, 5] > 1.0)),
        "frames_trans_err_gt_5m": int(np.sum(arr[:, 5] > 5.0)),
        "frames_trans_err_gt_10m": int(np.sum(arr[:, 5] > 10.0)),
        "frames_rot_err_gt_45deg": int(np.sum(arr[:, 6] > 45.0)),
        "frames_fitness_ge_thr": int(np.sum(arr[:, 8] >= args.fitness_thr)),
        "frames_rmse_le_thr": int(np.sum(arr[:, 7] <= args.rmse_thr)),

        "fitness_threshold": float(args.fitness_thr),
        "rmse_threshold": float(args.rmse_thr),
        "pose_translation_good_threshold_m": float(args.pose_trans_good_thr),
        "pose_rotation_good_threshold_deg": float(args.pose_rot_good_thr),
        "sync_gt_ms": float(args.sync_gt_ms),
        "sync_cloud_ms": float(args.sync_cloud_ms),
        "used_T_gt_to_cad_json": args.T_gt_to_cad_json,
    }

    with open(os.path.join(args.outdir, "table1_per_frame.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_est_ns", "t_gt_ns", "t_cloud_ns",
            "gt_sync_error_ms", "cloud_sync_error_ms",
            "trans_err_m", "rot_err_deg", "icp_rmse_m", "icp_fitness",
            "pose_good", "success", "icp_good", "have_cloud",
        ])
        w.writerows(rows)

    with open(os.path.join(args.outdir, "table1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    worst_rows = sorted(rows, key=lambda r: r[5], reverse=True)[:20]
    with open(os.path.join(args.outdir, "worst_20_frames_by_translation.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "t_est_ns", "t_gt_ns", "t_cloud_ns",
            "gt_sync_error_ms", "cloud_sync_error_ms",
            "trans_err_m", "rot_err_deg", "icp_rmse_m", "icp_fitness",
            "pose_good", "success", "icp_good", "have_cloud",
        ])
        w.writerows(worst_rows)

    t_idx = np.arange(len(rows))

    plt.figure()
    plt.plot(t_idx, arr[:, 5])
    plt.axhline(args.pose_trans_good_thr, linestyle="--")
    plt.xlabel("Frame")
    plt.ylabel("Translation error (m)")
    plt.title("APE Translation Error vs Time")
    plt.grid(True)
    plt.savefig(os.path.join(args.outdir, "plot_trans_error.png"), dpi=200)

    plt.figure()
    plt.plot(t_idx, arr[:, 6])
    plt.axhline(args.pose_rot_good_thr, linestyle="--")
    plt.xlabel("Frame")
    plt.ylabel("Rotation error (deg)")
    plt.title("APE Rotation Error vs Time")
    plt.grid(True)
    plt.savefig(os.path.join(args.outdir, "plot_rot_error.png"), dpi=200)

    plt.figure()
    plt.plot(t_idx, arr[:, 7])
    plt.axhline(args.rmse_thr, linestyle="--")
    plt.xlabel("Frame")
    plt.ylabel("ICP RMSE (m)")
    plt.title("ICP RMSE vs Time")
    plt.grid(True)
    plt.savefig(os.path.join(args.outdir, "plot_icp_rmse.png"), dpi=200)

    plt.figure()
    plt.plot(t_idx, arr[:, 8])
    plt.axhline(args.fitness_thr, linestyle="--")
    plt.xlabel("Frame")
    plt.ylabel("ICP Fitness")
    plt.title("ICP Fitness vs Time")
    plt.grid(True)
    plt.savefig(os.path.join(args.outdir, "plot_icp_fitness.png"), dpi=200)

    traj_gt = np.array(traj_gt)
    traj_est = np.array(traj_est)
    if len(traj_gt) and len(traj_est):
        plt.figure()
        plt.plot(traj_gt[:, 0], traj_gt[:, 1], label="GT_in_CAD")
        plt.plot(traj_est[:, 0], traj_est[:, 1], label="EST")
        plt.xlabel("X (m)")
        plt.ylabel("Y (m)")
        plt.title("Trajectory Overlay (XY)")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(args.outdir, "plot_traj_xy.png"), dpi=200)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

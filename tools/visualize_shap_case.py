#!/usr/bin/env python3
import os
import numpy as np
import open3d as o3d

SHAP_FILE = "/home/saras/slam_ws/logs/live_inference_clouds/BAG2_WP_HOLE_10_117_912000000_shap_compare_pred_vs_expected.npz"


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return v
    mn = float(v.min())
    mx = float(v.max())
    if mx - mn < 1e-12:
        return np.zeros_like(v)
    return (v - mn) / (mx - mn)


def make_abs_color(values):
    # low = blue, high = red
    t = normalize(values)
    colors = np.zeros((len(t), 3), dtype=np.float64)
    colors[:, 0] = t
    colors[:, 2] = 1.0 - t
    return colors


def make_signed_color(values):
    # negative = blue, zero = white, positive = red
    v = np.asarray(values, dtype=np.float64)
    m = max(abs(float(v.min())), abs(float(v.max())), 1e-12)
    t = v / m
    colors = np.ones((len(t), 3), dtype=np.float64)

    pos = t >= 0
    neg = t < 0

    # positive: white -> red
    colors[pos, 1] = 1.0 - t[pos]
    colors[pos, 2] = 1.0 - t[pos]

    # negative: white -> blue
    colors[neg, 0] = 1.0 - np.abs(t[neg])
    colors[neg, 1] = 1.0 - np.abs(t[neg])

    return colors


def make_pcd(points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    return pcd


def main():
    if not os.path.isfile(SHAP_FILE):
        raise FileNotFoundError(f"Missing SHAP file: {SHAP_FILE}")

    d = np.load(SHAP_FILE, allow_pickle=True)

    xyz = d["xyz_norm"].astype(np.float64)              # [1024, 3]
    point_abs_pred = d["point_abs_pred"].astype(np.float64)
    point_signed_pred = d["point_signed_pred"].astype(np.float64)
    point_abs_exp = d["point_abs_exp"].astype(np.float64)
    point_signed_exp = d["point_signed_exp"].astype(np.float64)

    pred_label = str(d["pred_label"])
    expected_label = str(d["expected_label"])
    pred_prob = float(d["pred_prob"])
    expected_prob = float(d["expected_prob"])

    print("Predicted label:", pred_label, "prob=", pred_prob)
    print("Expected label :", expected_label, "prob=", expected_prob)

    top_pred = np.argsort(point_abs_pred)[::-1][:10]
    top_exp = np.argsort(point_abs_exp)[::-1][:10]

    print("\nTop predicted-class points:")
    for i in top_pred:
        print(
            f"  idx={int(i):4d} xyz={xyz[int(i)]} "
            f"abs={float(point_abs_pred[int(i)]):.6f} "
            f"signed={float(point_signed_pred[int(i)]):.6f}"
        )

    print("\nTop expected-class points:")
    for i in top_exp:
        print(
            f"  idx={int(i):4d} xyz={xyz[int(i)]} "
            f"abs={float(point_abs_exp[int(i)]):.6f} "
            f"signed={float(point_signed_exp[int(i)]):.6f}"
        )

    pred_abs_pcd = make_pcd(xyz, make_abs_color(point_abs_pred))
    pred_signed_pcd = make_pcd(xyz, make_signed_color(point_signed_pred))
    exp_abs_pcd = make_pcd(xyz, make_abs_color(point_abs_exp))
    exp_signed_pcd = make_pcd(xyz, make_signed_color(point_signed_exp))

    o3d.io.write_point_cloud(
        SHAP_FILE.replace(".npz", "_pred_abs.ply"),
        pred_abs_pcd
    )
    o3d.io.write_point_cloud(
        SHAP_FILE.replace(".npz", "_pred_signed.ply"),
        pred_signed_pcd
    )
    o3d.io.write_point_cloud(
        SHAP_FILE.replace(".npz", "_exp_abs.ply"),
        exp_abs_pcd
    )
    o3d.io.write_point_cloud(
        SHAP_FILE.replace(".npz", "_exp_signed.ply"),
        exp_signed_pcd
    )

    print("\nSaved PLY files:")
    print(" ", SHAP_FILE.replace(".npz", "_pred_abs.ply"))
    print(" ", SHAP_FILE.replace(".npz", "_pred_signed.ply"))
    print(" ", SHAP_FILE.replace(".npz", "_exp_abs.ply"))
    print(" ", SHAP_FILE.replace(".npz", "_exp_signed.ply"))

    print("\nOpening predicted-class absolute SHAP cloud...")
    o3d.visualization.draw_geometries([pred_abs_pcd], window_name="Predicted class | absolute SHAP")

    print("Opening predicted-class signed SHAP cloud...")
    o3d.visualization.draw_geometries([pred_signed_pcd], window_name="Predicted class | signed SHAP")

    print("Opening expected-class absolute SHAP cloud...")
    o3d.visualization.draw_geometries([exp_abs_pcd], window_name="Expected class | absolute SHAP")

    print("Opening expected-class signed SHAP cloud...")
    o3d.visualization.draw_geometries([exp_signed_pcd], window_name="Expected class | signed SHAP")


if __name__ == "__main__":
    main()

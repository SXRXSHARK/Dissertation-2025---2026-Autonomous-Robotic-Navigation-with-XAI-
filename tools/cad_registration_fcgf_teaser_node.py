#!/usr/bin/env python3
"""
cad_registration_fcgf_teaser_node.py

ROS2 node that registers live /drone/points to a CAD point cloud using:
  - Point Transformer descriptors OR FCGF OR FPFH fallback
  - TEASER++ for robust initial alignment (optional)
  - ICP refinement (optional)
  - Publishes dense absolute pose in CAD/world frame on EVERY synced callback
  - Runs heavy registration only every N callbacks
  - Logs heavy registration results to CSV

This version adds:
  - Region-constrained first lock / relocalization using bag target regions
  - Initial pose JSON used as a hint/prediction seed (not auto-accepted)
  - Optional prediction-based ICP before first lock
  - First-lock consensus gate
  - Optional T_gt_to_cad JSON save on accepted registrations
"""

import os
import sys
import csv
import json
import ast
import re
from datetime import datetime
from collections import deque

import numpy as np
import open3d as o3d
import torch

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy

from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
from geometry_msgs.msg import PoseWithCovarianceStamped
from sensor_msgs_py import point_cloud2
from scipy.spatial.transform import Rotation as R

from message_filters import Subscriber, ApproximateTimeSynchronizer


ME_REPO_PATH = os.path.expanduser("~/MinkowskiEngine")
if os.path.isdir(ME_REPO_PATH) and ME_REPO_PATH not in sys.path:
    sys.path.insert(0, ME_REPO_PATH)

FCGF_REPO_PATH_DEFAULT = os.path.expanduser("~/slam_ws/FCGF")
if os.path.isdir(FCGF_REPO_PATH_DEFAULT) and FCGF_REPO_PATH_DEFAULT not in sys.path:
    sys.path.insert(0, FCGF_REPO_PATH_DEFAULT)


TEASER_OK = False
_TEASER_ERR = ""


def try_import_teaser(teaser_py_build: str):
    global TEASER_OK, _TEASER_ERR
    TEASER_OK = False
    _TEASER_ERR = ""
    try:
        if teaser_py_build:
            teaser_py_build = os.path.expanduser(teaser_py_build)
            if os.path.isdir(teaser_py_build) and teaser_py_build not in sys.path:
                sys.path.insert(0, teaser_py_build)
        from teaserpp_python import _teaserpp as teaserpp  # noqa: F401
        TEASER_OK = True
        _TEASER_ERR = ""
        return teaserpp
    except Exception as e:
        TEASER_OK = False
        _TEASER_ERR = repr(e)
        return None


PT_OK = False
_PT_ERR = ""


def try_import_pt():
    global PT_OK, _PT_ERR
    PT_OK = False
    _PT_ERR = ""
    try:
        import torch  # noqa: F401
        from point_transformer_pytorch import PointTransformerLayer  # noqa: F401
        PT_OK = True
        return True
    except Exception as e:
        PT_OK = False
        _PT_ERR = repr(e)
        return False


def check_fcgf_stack(fcgf_repo_path: str):
    errors = []
    TORCH_OK = False
    ME_OK = False
    FCGF_OK = False

    try:
        import torch  # noqa: F401
        TORCH_OK = True
    except Exception as e:
        errors.append(f"torch import failed: {repr(e)}")

    try:
        import MinkowskiEngine as ME  # noqa: F401
        ME_OK = True
    except Exception as e:
        errors.append(f"MinkowskiEngine import failed: {repr(e)}")

    try:
        if not os.path.isdir(fcgf_repo_path):
            raise FileNotFoundError(f"FCGF repo path not found: {fcgf_repo_path}")
        if fcgf_repo_path not in sys.path:
            sys.path.insert(0, fcgf_repo_path)
        from model.simpleunet import SimpleNet  # noqa: F401
        FCGF_OK = True
    except Exception as e:
        errors.append(f"FCGF repo import failed: {repr(e)} (path={fcgf_repo_path})")

    return TORCH_OK, ME_OK, FCGF_OK, errors


def parse_target_labels_param(value):
    if isinstance(value, (list, tuple)):
        return [str(x).strip() for x in value if str(x).strip()]
    if not isinstance(value, str):
        return []
    s = value.strip()
    if not s:
        return []
    try:
        obj = ast.literal_eval(s)
        if isinstance(obj, (list, tuple)):
            return [str(x).strip() for x in obj if str(x).strip()]
    except Exception:
        pass
    s = re.sub(r"^\[|\]$", "", s).strip()
    parts = [p.strip().strip("'\"") for p in s.split(",")]
    return [p for p in parts if p]


def load_regions_any(path: str):
    with open(path, "r") as f:
        obj = json.load(f)
    if isinstance(obj, dict) and "regions" in obj:
        return obj["regions"]
    if isinstance(obj, list):
        return obj
    raise RuntimeError(f"Unsupported regions JSON format: {path}")


def get_region_bounds(reg):
    if "corners_xyz" in reg:
        corners = np.array(reg["corners_xyz"], dtype=np.float64)
        return corners.min(axis=0), corners.max(axis=0)

    if all(k in reg for k in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]):
        mn = np.array([reg["x_min"], reg["y_min"], reg["z_min"]], dtype=np.float64)
        mx = np.array([reg["x_max"], reg["y_max"], reg["z_max"]], dtype=np.float64)
        return np.minimum(mn, mx), np.maximum(mn, mx)

    if "min" in reg and "max" in reg:
        mn = np.array(reg["min"], dtype=np.float64)
        mx = np.array(reg["max"], dtype=np.float64)
        return np.minimum(mn, mx), np.maximum(mn, mx)

    if "min_bound" in reg and "max_bound" in reg:
        mn = np.array(reg["min_bound"], dtype=np.float64)
        mx = np.array(reg["max_bound"], dtype=np.float64)
        return np.minimum(mn, mx), np.maximum(mn, mx)

    if "bounds" in reg and isinstance(reg["bounds"], dict):
        b = reg["bounds"]
        if "min" in b and "max" in b:
            mn = np.array(b["min"], dtype=np.float64)
            mx = np.array(b["max"], dtype=np.float64)
            return np.minimum(mn, mx), np.maximum(mn, mx)
        if "min_bound" in b and "max_bound" in b:
            mn = np.array(b["min_bound"], dtype=np.float64)
            mx = np.array(b["max_bound"], dtype=np.float64)
            return np.minimum(mn, mx), np.maximum(mn, mx)

    if "center" in reg and "size" in reg:
        c = np.array(reg["center"], dtype=np.float64)
        s = 0.5 * np.array(reg["size"], dtype=np.float64)
        return c - s, c + s

    if "center" in reg and "extent" in reg:
        c = np.array(reg["center"], dtype=np.float64)
        s = 0.5 * np.array(reg["extent"], dtype=np.float64)
        return c - s, c + s

    return None, None


def union_bounds_for_targets(regions, target_labels, pad_m):
    mins = []
    maxs = []
    matched = []

    target_set = set(target_labels)
    for reg in regions:
        name = str(reg.get("name", reg.get("label", ""))).strip()
        if not name or name not in target_set:
            continue
        mn, mx = get_region_bounds(reg)
        if mn is None or mx is None:
            continue
        mins.append(mn)
        maxs.append(mx)
        matched.append(name)

    if not mins:
        return None, None, []

    mn = np.min(np.stack(mins, axis=0), axis=0) - float(pad_m)
    mx = np.max(np.stack(maxs, axis=0), axis=0) + float(pad_m)
    return mn, mx, sorted(set(matched))


def crop_pcd_to_aabb(pcd: o3d.geometry.PointCloud, mn: np.ndarray, mx: np.ndarray):
    pts = np.asarray(pcd.points, dtype=np.float64)
    if pts.shape[0] == 0:
        return o3d.geometry.PointCloud()
    mask = (
        (pts[:, 0] >= mn[0]) & (pts[:, 0] <= mx[0]) &
        (pts[:, 1] >= mn[1]) & (pts[:, 1] <= mx[1]) &
        (pts[:, 2] >= mn[2]) & (pts[:, 2] <= mx[2])
    )
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


def make_T_from_odom(msg: Odometry) -> np.ndarray:
    p = msg.pose.pose.position
    q = msg.pose.pose.orientation
    rot = R.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = rot
    T[:3, 3] = [p.x, p.y, p.z]
    return T


def make_T_rot_z(deg: float) -> np.ndarray:
    th = np.deg2rad(float(deg))
    c, s = np.cos(th), np.sin(th)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [c, -s, 0.0],
            [s,  c, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T


def o3d_pcd_from_xyz(xyz: np.ndarray) -> o3d.geometry.PointCloud:
    p = o3d.geometry.PointCloud()
    p.points = o3d.utility.Vector3dVector(xyz)
    return p


def estimate_normals(pcd: o3d.geometry.PointCloud, voxel: float):
    pcd.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=max(voxel * 4.0, 0.05), max_nn=30)
    )


def make_pose_msg(T_cad_base: np.ndarray, stamp, frame_id: str = "cad") -> PoseWithCovarianceStamped:
    pose = PoseWithCovarianceStamped()
    pose.header.stamp = stamp
    pose.header.frame_id = frame_id

    t = np.array(T_cad_base[:3, 3], dtype=np.float64, copy=True)
    Rmat = np.array(T_cad_base[:3, :3], dtype=np.float64, copy=True)
    quat = R.from_matrix(Rmat).as_quat()

    pose.pose.pose.position.x = float(t[0])
    pose.pose.pose.position.y = float(t[1])
    pose.pose.pose.position.z = float(t[2])
    pose.pose.pose.orientation.x = float(quat[0])
    pose.pose.pose.orientation.y = float(quat[1])
    pose.pose.pose.orientation.z = float(quat[2])
    pose.pose.pose.orientation.w = float(quat[3])
    return pose


def crop_pcd_around_center(pcd: o3d.geometry.PointCloud, center_xyz, half_xyz):
    pts = np.asarray(pcd.points)
    if pts.shape[0] == 0:
        return o3d.geometry.PointCloud()

    cx, cy, cz = [float(v) for v in center_xyz]
    hx, hy, hz = [float(v) for v in half_xyz]

    mask = (
        (pts[:, 0] >= cx - hx) & (pts[:, 0] <= cx + hx) &
        (pts[:, 1] >= cy - hy) & (pts[:, 1] <= cy + hy) &
        (pts[:, 2] >= cz - hz) & (pts[:, 2] <= cz + hz)
    )

    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return o3d.geometry.PointCloud()
    return pcd.select_by_index(idx.tolist())


def rot_angle_deg_between(R_a: np.ndarray, R_b: np.ndarray) -> float:
    R_err = R_a.T @ R_b
    tr = float(np.trace(R_err))
    val = (tr - 1.0) / 2.0
    val = float(np.clip(val, -1.0, 1.0))
    return float(np.degrees(np.arccos(val)))


def translation_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:3, 3] - b[:3, 3]))


def score_transform_vs_prediction(
    T_candidate: np.ndarray,
    T_pred: np.ndarray,
    fitness: float,
    rmse: float,
) -> float:
    dt = translation_error(T_candidate, T_pred)
    dR = rot_angle_deg_between(T_candidate[:3, :3], T_pred[:3, :3])

    fit_term = float(fitness) if fitness is not None else 0.0
    rmse_term = float(rmse) if rmse is not None else 999.0

    return fit_term - 0.5 * rmse_term - 0.08 * dt - 0.01 * dR


def compute_fpfh(pcd: o3d.geometry.PointCloud, voxel: float):
    return o3d.pipelines.registration.compute_fpfh_feature(
        pcd,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel * 5.0, max_nn=100),
    )


def global_init_fpfh_ransac(
    src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, voxel: float
) -> np.ndarray:
    if not src.has_normals():
        estimate_normals(src, voxel)
    if not tgt.has_normals():
        estimate_normals(tgt, voxel)

    src_f = compute_fpfh(src, voxel)
    tgt_f = compute_fpfh(tgt, voxel)
    dist = voxel * 3.0

    result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src,
        tgt,
        src_f,
        tgt_f,
        mutual_filter=False,
        max_correspondence_distance=dist,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=4,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.85),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(60000, 0.999),
    )
    return np.array(result.transformation, dtype=np.float64)


def teaser_solve(teaserpp, src_xyz: np.ndarray, tgt_xyz: np.ndarray, noise_bound: float) -> np.ndarray:
    if (teaserpp is None) or (not TEASER_OK):
        raise RuntimeError(f"TEASER++ not available: {_TEASER_ERR}")

    src = src_xyz.T.astype(np.float64)
    tgt = tgt_xyz.T.astype(np.float64)

    params = teaserpp.RobustRegistrationSolver.Params()
    params.noise_bound = float(noise_bound)
    params.cbar2 = 1.0
    params.estimate_scaling = False
    params.rotation_max_iterations = 100
    params.rotation_gnc_factor = 1.4
    params.rotation_estimation_algorithm = teaserpp.RotationEstimationAlgorithm.GNC_TLS

    solver = teaserpp.RobustRegistrationSolver(params)
    solver.solve(src, tgt)
    sol = solver.getSolution()

    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = sol.rotation
    T[:3, 3] = sol.translation
    return T


def mutual_nn(desc_a: np.ndarray, desc_b: np.ndarray):
    desc_a = np.asarray(desc_a, dtype=np.float32)
    desc_b = np.asarray(desc_b, dtype=np.float32)

    from sklearn.neighbors import NearestNeighbors

    nn_b = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(desc_b)
    _, idx_ab = nn_b.kneighbors(desc_a, return_distance=True)
    idx_ab = idx_ab[:, 0]

    nn_a = NearestNeighbors(n_neighbors=1, algorithm="auto").fit(desc_a)
    _, idx_ba = nn_a.kneighbors(desc_b, return_distance=True)
    idx_ba = idx_ba[:, 0]

    pairs = []
    for i, j in enumerate(idx_ab):
        if idx_ba[j] == i:
            pairs.append((i, j))
    return pairs


class FCGFExtractor:
    def __init__(self, ckpt_path: str, voxel_size: float = 0.05, device: str = "cuda"):
        self.ckpt_path = ckpt_path
        self.voxel_size = float(voxel_size)

        import torch
        import MinkowskiEngine as ME
        from model.simpleunet import SimpleNet

        try:
            SimpleNet.NORM_TYPE = "BN"
        except Exception:
            pass

        self.torch = torch
        self.ME = ME
        self.SimpleNet = SimpleNet

        me_cuda = False
        try:
            if hasattr(ME, "is_cuda_available"):
                me_cuda = bool(ME.is_cuda_available())
            elif hasattr(ME, "CUDA_AVAILABLE"):
                me_cuda = bool(ME.CUDA_AVAILABLE)
        except Exception:
            me_cuda = False

        torch_cuda = torch.cuda.is_available()
        want_cuda = (device == "cuda")
        use_cuda = want_cuda and torch_cuda and me_cuda

        if want_cuda and torch_cuda and not me_cuda:
            print("[FCGF] WARNING: torch CUDA yes, MinkowskiEngine CUDA no -> using CPU")

        self.device = torch.device("cuda") if use_cuda else torch.device("cpu")

        self.net = self._load_network_from_ckpt(self.ckpt_path)
        self.net.to(self.device)
        self.net.eval()

    def _load_network_from_ckpt(self, ckpt_path: str):
        net = self.SimpleNet(
            in_channels=1,
            out_channels=32,
            bn_momentum=0.1,
            normalize_feature=True,
            conv1_kernel_size=3,
            D=3,
        )

        ckpt = self.torch.load(ckpt_path, map_location="cpu")
        sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        new_sd = {}
        for k, v in sd.items():
            nk = k[len("module."):] if k.startswith("module.") else k
            new_sd[nk] = v

        missing, unexpected = net.load_state_dict(new_sd, strict=False)
        print(f"[FCGF] load_state_dict strict=False missing={len(missing)} unexpected={len(unexpected)}")
        return net

    def _sparse_quantize(self, xyz: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float64)
        coords_np = np.floor(xyz / self.voxel_size).astype(np.int32)
        b = np.zeros((coords_np.shape[0], 1), dtype=np.int32)
        coords_b_np = np.hstack([b, coords_np])

        uq_coords, sel = self.ME.utils.sparse_quantize(
            coordinates=coords_b_np, return_index=True
        )

        if hasattr(uq_coords, "detach"):
            uq_coords = uq_coords.detach()
        if hasattr(uq_coords, "cpu") and hasattr(uq_coords, "numpy"):
            uq_coords = uq_coords.cpu().numpy()

        if hasattr(sel, "detach"):
            sel = sel.detach()
        if hasattr(sel, "cpu") and hasattr(sel, "numpy"):
            sel = sel.cpu().numpy()

        uq_coords = np.asarray(uq_coords, dtype=np.int32)
        sel = np.asarray(sel, dtype=np.int64)
        return uq_coords, sel

    def extract(self, xyz: np.ndarray):
        with self.torch.no_grad():
            xyz = np.asarray(xyz, dtype=np.float64)
            if xyz.shape[0] < 200:
                return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 32), dtype=np.float64)

            coords, sel = self._sparse_quantize(xyz)
            kp_xyz = xyz[sel].astype(np.float64)
            feats = np.ones((kp_xyz.shape[0], 1), dtype=np.float32)

            coords_th = self.torch.from_numpy(coords).int().to(self.device)
            feats_th = self.torch.from_numpy(feats).float().to(self.device)

            x = self.ME.SparseTensor(feats_th, coordinates=coords_th)
            out = self.net(x)
            desc = out.F.detach().cpu().numpy().astype(np.float64)

            m = min(desc.shape[0], kp_xyz.shape[0])
            return kp_xyz[:m], desc[:m]


class PTEncoderLocal(torch.nn.Module):
    def __init__(self, emb=128, dim=32, depth=1, k=8):
        super().__init__()
        from point_transformer_pytorch import PointTransformerLayer

        self.fc_in = torch.nn.Linear(3, dim)
        self.blocks = torch.nn.ModuleList([
            PointTransformerLayer(dim=dim, num_neighbors=k)
            for _ in range(depth)
        ])
        self.fc_out = torch.nn.Linear(dim, emb)

    def forward(self, x):
        h = self.fc_in(x)
        for blk in self.blocks:
            h = blk(h, x)
        y = self.fc_out(h)
        y = torch.nn.functional.normalize(y, dim=-1)
        return y


class PointTransformerExtractor:
    def __init__(self, ckpt_path: str, device: str = "cuda", num_points: int = 1024,
                 emb: int = 128, dim: int = 32, depth: int = 1, k: int = 8):
        import torch

        self.ckpt_path = ckpt_path
        self.num_points = int(num_points)

        want_cuda = (device == "cuda")
        use_cuda = want_cuda and torch.cuda.is_available()
        self.device = torch.device("cuda") if use_cuda else torch.device("cpu")

        self.model = PTEncoderLocal(emb=emb, dim=dim, depth=depth, k=k).to(self.device)
        sd = torch.load(ckpt_path, map_location="cpu")
        self.model.load_state_dict(sd, strict=True)
        self.model.eval()
        print(f"[PT] load_state_dict strict=True ok (ckpt={ckpt_path})")

        self.torch = torch

    def extract(self, xyz: np.ndarray):
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.shape[0] < 10:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 128), dtype=np.float64)

        N = xyz.shape[0]
        M = self.num_points
        if N >= M:
            idx = np.random.choice(N, M, replace=False)
        else:
            idx = np.random.choice(N, M, replace=True)

        kp = xyz[idx].astype(np.float32)

        with self.torch.no_grad():
            x = self.torch.from_numpy(kp[None, ...]).to(self.device)
            d = self.model(x)[0].detach().cpu().numpy()

        return kp.astype(np.float64), d.astype(np.float64)


def icp_refine(
    src: o3d.geometry.PointCloud,
    tgt: o3d.geometry.PointCloud,
    init: np.ndarray,
    voxel: float,
    dist_mult: float,
):
    dist = voxel * dist_mult
    return o3d.pipelines.registration.registration_icp(
        src,
        tgt,
        dist,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
    )


class RunLogger:
    def __init__(self, path: str):
        path = os.path.expanduser(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        self.f = open(path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow([
            "timestamp",
            "method",
            "matches",
            "fitness",
            "rmse",
            "tx", "ty", "tz",
            "qx", "qy", "qz", "qw",
            "accepted"
        ])
        self.f.flush()

    def log(self, method: str, matches: int, fitness, rmse, T: np.ndarray, accepted: bool):
        t = datetime.now().isoformat(timespec="milliseconds")

        if T is None:
            T = np.eye(4, dtype=np.float64)

        T = np.array(T, dtype=np.float64, copy=True)

        trans = np.array(T[:3, 3], dtype=np.float64, copy=True)
        Rmat = np.array(T[:3, :3], dtype=np.float64, copy=True)
        quat = R.from_matrix(Rmat).as_quat()

        def _f(x):
            return "" if x is None else float(x)

        self.w.writerow([
            t,
            method,
            int(matches),
            _f(fitness),
            _f(rmse),
            float(trans[0]), float(trans[1]), float(trans[2]),
            float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]),
            int(bool(accepted))
        ])
        self.f.flush()

    def close(self):
        try:
            self.f.flush()
            self.f.close()
        except Exception:
            pass


class CadRegFCGFTeaser(Node):
    def __init__(self):
        super().__init__("cad_reg_fcgf_teaser")

        self.declare_parameter("cad_pcd_path", "")
        self.declare_parameter("cloud_in", "/drone/points")
        self.declare_parameter("odom_in", "/drone/odom")
        self.declare_parameter("pose_out", "/drone/pose_abs")

        self.declare_parameter("voxel", 0.05)
        self.declare_parameter("dist_mult", 4.0)

        self.declare_parameter("use_teaser", True)
        self.declare_parameter("use_icp_refine", True)
        self.declare_parameter("noise_bound", 0.05)

        self.declare_parameter("min_fitness", 0.40)
        self.declare_parameter("max_rmse", 0.22)

        self.declare_parameter("sync_slop", 0.10)
        self.declare_parameter("sync_queue", 100)

        self.declare_parameter("log_csv", os.path.expanduser("~/slam_ws/logs/cad_reg_run.csv"))
        self.declare_parameter("teaser_py_build", os.path.expanduser("~/slam_ws/TEASER-plusplus/build/python"))

        self.declare_parameter("use_point_transformer", False)

        self.declare_parameter("pt_ckpt", "")
        self.declare_parameter("pt_device", "cuda")
        self.declare_parameter("pt_num_points", 1024)
        self.declare_parameter("pt_emb", 128)
        self.declare_parameter("pt_dim", 32)
        self.declare_parameter("pt_depth", 1)
        self.declare_parameter("pt_k", 8)

        self.declare_parameter("fcgf_ckpt", "")
        self.declare_parameter("fcgf_voxel", 0.05)
        self.declare_parameter("fcgf_device", "cuda")
        self.declare_parameter("fcgf_repo_path", FCGF_REPO_PATH_DEFAULT)

        self.declare_parameter("ransac_every_n", 0)
        self.declare_parameter("register_every_n", 10)
        self.declare_parameter("publish_until_first_accept", True)

        self.declare_parameter("local_crop_after_lock", True)
        self.declare_parameter("local_crop_x", 6.0)
        self.declare_parameter("local_crop_y", 8.0)
        self.declare_parameter("local_crop_z", 3.0)
        self.declare_parameter("full_global_every_n", 2)

        self.declare_parameter("reject_large_jumps", True)
        self.declare_parameter("max_jump_translation_m", 0.75)
        self.declare_parameter("max_jump_rotation_deg", 12.0)

        self.declare_parameter("global_init_translation_gate_m", 0.75)
        self.declare_parameter("global_init_rotation_gate_deg", 8.0)
        self.declare_parameter("prefer_prediction_when_locked", True)
        self.declare_parameter("try_full_icp_from_prediction", False)
        self.declare_parameter("try_prediction_init_before_first_lock", True)

        self.declare_parameter("post_yaw_deg", 0.0)
        self.declare_parameter("initial_pose_json", "")
        self.declare_parameter("max_stuck_attempts", 5)

        self.declare_parameter("save_t_gt_to_cad_json", "")
        self.declare_parameter("save_t_gt_to_cad_on_accept", True)

        self.declare_parameter("first_lock_min_fitness", 0.85)
        self.declare_parameter("first_lock_max_rmse", 0.18)
        self.declare_parameter("first_lock_min_consistent", 6)
        self.declare_parameter("first_lock_trans_tol_m", 0.20)
        self.declare_parameter("first_lock_rot_tol_deg", 4.0)

        # New: region-constrained global lock / relock
        self.declare_parameter("regions_json", "")
        self.declare_parameter("target_labels_str", "")
        self.declare_parameter("first_lock_use_target_crop", True)
        self.declare_parameter("relocalize_use_target_crop", True)
        self.declare_parameter("first_lock_region_pad_m", 0.12)

        cad_path = self.get_parameter("cad_pcd_path").value
        if not cad_path:
            raise RuntimeError("cad_pcd_path parameter is required")

        self.voxel = float(self.get_parameter("voxel").value)
        self.dist_mult = float(self.get_parameter("dist_mult").value)

        self.use_teaser = bool(self.get_parameter("use_teaser").value)
        self.use_icp_refine = bool(self.get_parameter("use_icp_refine").value)
        self.noise_bound = float(self.get_parameter("noise_bound").value)

        self.min_fitness = float(self.get_parameter("min_fitness").value)
        self.max_rmse = float(self.get_parameter("max_rmse").value)

        self.ransac_every_n = int(self.get_parameter("ransac_every_n").value)
        self.register_every_n = max(1, int(self.get_parameter("register_every_n").value))
        self.publish_until_first_accept = bool(self.get_parameter("publish_until_first_accept").value)

        self.local_crop_after_lock = bool(self.get_parameter("local_crop_after_lock").value)
        self.local_crop_x = float(self.get_parameter("local_crop_x").value)
        self.local_crop_y = float(self.get_parameter("local_crop_y").value)
        self.local_crop_z = float(self.get_parameter("local_crop_z").value)
        self.full_global_every_n = int(self.get_parameter("full_global_every_n").value)

        self.reject_large_jumps = bool(self.get_parameter("reject_large_jumps").value)
        self.max_jump_translation_m = float(self.get_parameter("max_jump_translation_m").value)
        self.max_jump_rotation_deg = float(self.get_parameter("max_jump_rotation_deg").value)

        self.global_init_translation_gate_m = float(self.get_parameter("global_init_translation_gate_m").value)
        self.global_init_rotation_gate_deg = float(self.get_parameter("global_init_rotation_gate_deg").value)
        self.prefer_prediction_when_locked = bool(self.get_parameter("prefer_prediction_when_locked").value)
        self.try_full_icp_from_prediction = bool(self.get_parameter("try_full_icp_from_prediction").value)
        self.try_prediction_init_before_first_lock = bool(self.get_parameter("try_prediction_init_before_first_lock").value)

        self.post_yaw_deg = float(self.get_parameter("post_yaw_deg").value)
        self.T_post_yaw = make_T_rot_z(self.post_yaw_deg)
        self.max_stuck_attempts = int(self.get_parameter("max_stuck_attempts").value)

        self.save_t_gt_to_cad_json = str(self.get_parameter("save_t_gt_to_cad_json").value or "")
        self.save_t_gt_to_cad_on_accept = bool(self.get_parameter("save_t_gt_to_cad_on_accept").value)

        self.first_lock_min_fitness = float(self.get_parameter("first_lock_min_fitness").value)
        self.first_lock_max_rmse = float(self.get_parameter("first_lock_max_rmse").value)
        self.first_lock_min_consistent = int(self.get_parameter("first_lock_min_consistent").value)
        self.first_lock_trans_tol_m = float(self.get_parameter("first_lock_trans_tol_m").value)
        self.first_lock_rot_tol_deg = float(self.get_parameter("first_lock_rot_tol_deg").value)

        self.first_lock_candidates = deque(maxlen=10)
        self._last_saved_t_gt_to_cad = None

        self._cb_count = 0
        self._reg_attempt_count = 0
        self._reg_accept_count = 0
        self._publish_count = 0
        self._consecutive_rejects = 0

        self.have_accepted_transform = False
        self.ever_accepted_transform = False
        self.last_T_cad_base = np.eye(4, dtype=np.float64)
        self.last_odom_T = None

        # Initial JSON should be treated as a hint, not an accepted lock.
        self.initial_T_gt_to_cad_hint = None

        init_json = self.get_parameter("initial_pose_json").value
        if init_json and os.path.isfile(init_json):
            try:
                with open(init_json, "r") as f:
                    obj = json.load(f)

                if isinstance(obj, dict) and "matrix" in obj:
                    T_init = np.array(obj["matrix"], dtype=np.float64)
                else:
                    T_init = np.array(obj, dtype=np.float64)

                if T_init.shape != (4, 4):
                    raise RuntimeError(f"Initial pose JSON is not 4x4: {init_json}")

                self.initial_T_gt_to_cad_hint = T_init
                self.get_logger().info(
                    f"Loaded initial T_gt_to_cad hint from {init_json} "
                    f"(used as prediction seed only)"
                )
            except Exception as e:
                self.get_logger().warn(f"Failed to load initial pose hint: {repr(e)}")

        self.get_logger().info(f"PYTHON EXEC: {sys.executable}")
        self.get_logger().info(f"PYTHON VER : {sys.version}")
        self.get_logger().info(f"CWD        : {os.getcwd()}")

        teaser_py_build = self.get_parameter("teaser_py_build").value
        self.get_logger().info(
            f"TEASER_PY_BUILD: {teaser_py_build} (exists={os.path.isdir(os.path.expanduser(teaser_py_build))})"
        )
        self.teaserpp = try_import_teaser(teaser_py_build)

        log_csv = self.get_parameter("log_csv").value
        self.get_logger().info(f"Logging to: {log_csv}")
        self.run_logger = RunLogger(log_csv)

        self.get_logger().info(f"Loading CAD map: {cad_path}")
        self.cad = o3d.io.read_point_cloud(cad_path)
        if self.cad.is_empty():
            raise RuntimeError("CAD PCD is empty")

        # New: optional target-region crop for global first lock / relock
        self.regions_json = str(self.get_parameter("regions_json").value or "").strip()
        self.target_labels = parse_target_labels_param(self.get_parameter("target_labels_str").value)
        self.first_lock_use_target_crop = bool(self.get_parameter("first_lock_use_target_crop").value)
        self.relocalize_use_target_crop = bool(self.get_parameter("relocalize_use_target_crop").value)
        self.first_lock_region_pad_m = float(self.get_parameter("first_lock_region_pad_m").value)

        self.target_region_bbox_min = None
        self.target_region_bbox_max = None
        self.target_region_names = []
        self.cad_target_crop_raw = None

        if self.regions_json and self.target_labels:
            try:
                regs = load_regions_any(self.regions_json)
                mn, mx, matched = union_bounds_for_targets(
                    regs, self.target_labels, self.first_lock_region_pad_m
                )
                if mn is not None and mx is not None:
                    self.target_region_bbox_min = mn
                    self.target_region_bbox_max = mx
                    self.target_region_names = matched

                    cropped = crop_pcd_to_aabb(self.cad, mn, mx)
                    if len(cropped.points) >= 200:
                        self.cad_target_crop_raw = cropped
                        self.get_logger().info(
                            f"Built target CAD crop for global lock: "
                            f"points={len(cropped.points)} "
                            f"bbox_min={mn.tolist()} bbox_max={mx.tolist()} "
                            f"targets={matched}"
                        )
                    else:
                        self.get_logger().warn(
                            f"Target CAD crop too small ({len(cropped.points)} pts), "
                            "falling back to full CAD for global lock"
                        )
                else:
                    self.get_logger().warn(
                        "Could not build target-region union bbox; falling back to full CAD"
                    )
            except Exception as e:
                self.get_logger().warn(
                    f"Failed to build target CAD crop from regions_json={self.regions_json}: {repr(e)}"
                )

        self.use_point_transformer = bool(self.get_parameter("use_point_transformer").value)

        self.pt = None
        self.fcgf = None

        ckpt = self.get_parameter("fcgf_ckpt").value
        fcgf_device = self.get_parameter("fcgf_device").value
        fcgf_repo_path = self.get_parameter("fcgf_repo_path").value
        self.fcgf_voxel = float(self.get_parameter("fcgf_voxel").value)

        if self.use_point_transformer:
            if not try_import_pt():
                self.get_logger().warn(f"use_point_transformer=True but PT import failed: {_PT_ERR}")
                self.use_point_transformer = False
            else:
                pt_ckpt = self.get_parameter("pt_ckpt").value
                if not pt_ckpt or (not os.path.isfile(pt_ckpt)):
                    self.get_logger().warn(f"use_point_transformer=True but pt_ckpt invalid: {pt_ckpt}")
                    self.use_point_transformer = False
                else:
                    try:
                        import torch as _torch
                        globals()["torch"] = _torch
                        self.pt = PointTransformerExtractor(
                            ckpt_path=pt_ckpt,
                            device=self.get_parameter("pt_device").value,
                            num_points=int(self.get_parameter("pt_num_points").value),
                            emb=int(self.get_parameter("pt_emb").value),
                            dim=int(self.get_parameter("pt_dim").value),
                            depth=int(self.get_parameter("pt_depth").value),
                            k=int(self.get_parameter("pt_k").value),
                        )
                        self.get_logger().info(
                            f"Point Transformer ready: device={self.pt.device} "
                            f"N={self.pt.num_points} emb={int(self.get_parameter('pt_emb').value)}"
                        )
                    except Exception as e:
                        self.get_logger().warn(f"Point Transformer init failed: {repr(e)}")
                        self.pt = None
                        self.use_point_transformer = False

        if ckpt:
            t_ok, me_ok, repo_ok, errs = check_fcgf_stack(fcgf_repo_path)
            if not (t_ok and me_ok and repo_ok):
                self.get_logger().warn("fcgf_ckpt provided, but FCGF stack not importable -> FCGF disabled")
                for e in errs:
                    self.get_logger().warn(e)
            elif not os.path.isfile(ckpt):
                self.get_logger().warn(f"fcgf_ckpt path does not exist: {ckpt}")
            else:
                self.get_logger().info(f"Loading FCGF checkpoint: {ckpt}")
                try:
                    self.fcgf = FCGFExtractor(ckpt_path=ckpt, voxel_size=self.fcgf_voxel, device=fcgf_device)
                    self.get_logger().info(f"FCGF ready: device={self.fcgf.device} voxel={self.fcgf_voxel}")
                except Exception as e:
                    self.get_logger().warn(f"FCGFExtractor init failed: {repr(e)}")
                    self.fcgf = None
        else:
            self.get_logger().warn("No fcgf_ckpt provided -> FCGF disabled (FPFH fallback still works)")

        if self.pt is not None:
            self.desc_backend = "PT"
        elif self.fcgf is not None:
            self.desc_backend = "FCGF"
        else:
            self.desc_backend = "FPFH"

        self.full_assets = self.prepare_target_assets(self.cad, "FULL")
        self.target_assets = None
        if self.cad_target_crop_raw is not None:
            self.target_assets = self.prepare_target_assets(self.cad_target_crop_raw, "TARGET")

        self.pose_pub = self.create_publisher(
            PoseWithCovarianceStamped, self.get_parameter("pose_out").value, 10
        )

        cloud_topic = self.get_parameter("cloud_in").value
        odom_topic = self.get_parameter("odom_in").value

        sync_queue = int(self.get_parameter("sync_queue").value)
        sync_slop = float(self.get_parameter("sync_slop").value)

        cloud_qos = qos_profile_sensor_data
        odom_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=200,
        )

        self.sub_cloud = Subscriber(self, PointCloud2, cloud_topic, qos_profile=cloud_qos)
        self.sub_odom = Subscriber(self, Odometry, odom_topic, qos_profile=odom_qos)

        self.sync = ApproximateTimeSynchronizer(
            [self.sub_cloud, self.sub_odom],
            queue_size=sync_queue,
            slop=sync_slop,
            allow_headerless=False,
        )
        self.sync.registerCallback(self.synced_cb)

        self.create_timer(2.0, self._hb)

        self.get_logger().info(f"TEASER available: {TEASER_OK}")
        if not TEASER_OK and _TEASER_ERR:
            self.get_logger().warn(f"TEASER import error: {_TEASER_ERR}")
        self.get_logger().info(f"Descriptor backend: {self.desc_backend}")
        self.get_logger().info(f"Sync: queue={sync_queue} slop={sync_slop}s")
        self.get_logger().info(f"register_every_n={self.register_every_n}")
        self.get_logger().info(
            f"local_crop_after_lock={self.local_crop_after_lock} "
            f"crop=({self.local_crop_x},{self.local_crop_y},{self.local_crop_z}) "
            f"full_global_every_n={self.full_global_every_n}"
        )
        self.get_logger().info(
            f"jump_reject={self.reject_large_jumps} "
            f"max_jump_translation_m={self.max_jump_translation_m} "
            f"max_jump_rotation_deg={self.max_jump_rotation_deg}"
        )
        self.get_logger().info(
            f"global_init_gate: dt<={self.global_init_translation_gate_m}m "
            f"dR<={self.global_init_rotation_gate_deg}deg "
            f"prefer_prediction_when_locked={self.prefer_prediction_when_locked} "
            f"try_full_icp_from_prediction={self.try_full_icp_from_prediction} "
            f"try_prediction_init_before_first_lock={self.try_prediction_init_before_first_lock}"
        )
        self.get_logger().info(
            f"first_lock: fitness>={self.first_lock_min_fitness:.2f} "
            f"rmse<={self.first_lock_max_rmse:.2f} "
            f"consistent={self.first_lock_min_consistent} "
            f"dt_tol={self.first_lock_trans_tol_m:.2f}m "
            f"dR_tol={self.first_lock_rot_tol_deg:.2f}deg"
        )
        self.get_logger().info(
            f"target_crop: first_lock_use_target_crop={self.first_lock_use_target_crop} "
            f"relocalize_use_target_crop={self.relocalize_use_target_crop} "
            f"have_target_crop={self.target_assets is not None}"
        )
        self.get_logger().info(f"post_yaw_deg={self.post_yaw_deg}")
        self.get_logger().info(f"save_t_gt_to_cad_json={self.save_t_gt_to_cad_json or '<disabled>'}")
        self.get_logger().info("cad_reg_fcgf_teaser ready")

    def prepare_target_assets(self, raw_pcd: o3d.geometry.PointCloud, name: str):
        if raw_pcd is None or len(raw_pcd.points) < 200:
            return None

        ds = raw_pcd.voxel_down_sample(self.voxel)
        if len(ds.points) < 200:
            return None

        if not ds.has_normals():
            estimate_normals(ds, self.voxel)

        assets = {
            "name": name,
            "raw": raw_pcd,
            "ds": ds,
            "desc_ds": None,
            "kp": None,
            "desc": None,
        }

        try:
            if self.desc_backend == "FCGF":
                desc_ds = raw_pcd.voxel_down_sample(self.fcgf_voxel)
                if len(desc_ds.points) >= 200:
                    kp, desc = self.fcgf.extract(np.asarray(desc_ds.points, dtype=np.float64))
                    assets["desc_ds"] = desc_ds
                    assets["kp"] = kp
                    assets["desc"] = desc
                    self.get_logger().info(
                        f"{name} CAD FCGF ready: desc_pts={len(desc_ds.points)} kp={len(kp)}"
                    )

            elif self.desc_backend == "PT":
                desc_ds = raw_pcd.voxel_down_sample(min(self.voxel, 0.05))
                if len(desc_ds.points) >= 200:
                    kp, desc = self.pt.extract(np.asarray(desc_ds.points, dtype=np.float64))
                    assets["desc_ds"] = desc_ds
                    assets["kp"] = kp
                    assets["desc"] = desc
                    self.get_logger().info(
                        f"{name} CAD PT ready: desc_pts={len(desc_ds.points)} kp={len(kp)}"
                    )
        except Exception as e:
            self.get_logger().warn(f"Descriptor prep failed for {name}: {repr(e)}")

        return assets

    def prediction_is_meaningful(self) -> bool:
        if self.have_accepted_transform:
            return True
        if self.initial_T_gt_to_cad_hint is not None and self.try_prediction_init_before_first_lock:
            return True
        return False

    def should_use_target_crop_for_global(self) -> bool:
        if self.target_assets is None:
            return False
        if not self.ever_accepted_transform:
            return self.first_lock_use_target_crop
        return self.relocalize_use_target_crop

    def select_global_assets(self):
        if self.should_use_target_crop_for_global():
            return self.target_assets
        return self.full_assets

    def _hb(self):
        self.get_logger().info(
            f"Heartbeat: cb_count={self._cb_count}, publish_count={self._publish_count}, "
            f"reg_attempts={self._reg_attempt_count}, reg_accepts={self._reg_accept_count}, "
            f"have_accepted_transform={self.have_accepted_transform}, "
            f"consecutive_rejects={self._consecutive_rejects}"
        )

    def build_local_target(self, predicted_center_xyz):
        local_raw = crop_pcd_around_center(
            self.cad,
            predicted_center_xyz,
            (self.local_crop_x, self.local_crop_y, self.local_crop_z),
        )
        if len(local_raw.points) < 200:
            return None

        local_ds = local_raw.voxel_down_sample(self.voxel)
        if len(local_ds.points) < 200:
            return None

        if not local_ds.has_normals():
            estimate_normals(local_ds, self.voxel)

        return local_ds

    def safe_publish(self, pub, msg, name="topic"):
        try:
            if rclpy.ok():
                pub.publish(msg)
        except Exception as e:
            try:
                self.get_logger().warn(f"[safe_publish] {name}: {e}")
            except Exception:
                pass

    def global_init_is_plausible(self, T_init: np.ndarray, T_pred: np.ndarray) -> bool:
        if not self.prediction_is_meaningful():
            return True

        dt = translation_error(T_init, T_pred)
        dR = rot_angle_deg_between(T_init[:3, :3], T_pred[:3, :3])

        if dt > self.global_init_translation_gate_m or dR > self.global_init_rotation_gate_deg:
            self.get_logger().warn(
                f"Global init implausible vs prediction (dt={dt:.3f} m, dR={dR:.2f} deg)"
            )
            return False
        return True

    def compute_T_gt_to_cad(self, T_cad_base: np.ndarray, T_gt_base: np.ndarray) -> np.ndarray:
        T_cad_base = np.array(T_cad_base, dtype=np.float64, copy=True)
        T_gt_base = np.array(T_gt_base, dtype=np.float64, copy=True)
        return T_cad_base @ np.linalg.inv(T_gt_base)

    def save_t_gt_to_cad_json_file(self, T_gt_to_cad: np.ndarray, reason: str = "update"):
        path = self.save_t_gt_to_cad_json
        if not path:
            return

        try:
            path = os.path.expanduser(path)
            os.makedirs(os.path.dirname(path), exist_ok=True)

            obj = {
                "matrix": np.asarray(T_gt_to_cad, dtype=np.float64).tolist(),
                "reason": reason,
                "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            }

            tmp_path = path + ".tmp"
            with open(tmp_path, "w") as f:
                json.dump(obj, f, indent=2)
            os.replace(tmp_path, path)

            self._last_saved_t_gt_to_cad = np.array(T_gt_to_cad, dtype=np.float64, copy=True)
            self.get_logger().info(f"Saved T_gt_to_cad JSON -> {path} ({reason})")
        except Exception as e:
            self.get_logger().warn(f"Failed to save T_gt_to_cad JSON: {repr(e)}")

    def t_gt_to_cad_close(self, A: np.ndarray, B: np.ndarray) -> bool:
        dt = float(np.linalg.norm(A[:3, 3] - B[:3, 3]))
        dR = rot_angle_deg_between(A[:3, :3], B[:3, :3])
        return (dt <= self.first_lock_trans_tol_m) and (dR <= self.first_lock_rot_tol_deg)

    def update_first_lock_consensus(self, T_gt_to_cad_candidate: np.ndarray):
        self.first_lock_candidates.append(
            np.array(T_gt_to_cad_candidate, dtype=np.float64, copy=True)
        )

        if len(self.first_lock_candidates) < self.first_lock_min_consistent:
            return False, None

        best_ref = None
        best_count = 0

        for ref in self.first_lock_candidates:
            count = sum(self.t_gt_to_cad_close(T, ref) for T in self.first_lock_candidates)
            if count > best_count:
                best_count = count
                best_ref = ref

        if best_count >= self.first_lock_min_consistent:
            return True, np.array(best_ref, dtype=np.float64, copy=True)

        return False, None

    def synced_cb(self, cloud_msg: PointCloud2, odom_msg: Odometry):
        self._cb_count += 1

        current_odom_T = make_T_from_odom(odom_msg)

        if self.last_odom_T is None:
            odom_delta = np.eye(4, dtype=np.float64)

            if self.initial_T_gt_to_cad_hint is not None:
                self.last_T_cad_base = self.initial_T_gt_to_cad_hint @ current_odom_T
        else:
            odom_delta = np.linalg.inv(self.last_odom_T) @ current_odom_T

        self.last_odom_T = current_odom_T
        self.last_T_cad_base = self.last_T_cad_base @ odom_delta

        if self.have_accepted_transform or self.publish_until_first_accept:
            pose_dense = make_pose_msg(self.last_T_cad_base, cloud_msg.header.stamp, frame_id="cad")
            self.safe_publish(self.pose_pub, pose_dense, name="pose_out")
            self._publish_count += 1

        if (self._cb_count % self.register_every_n) != 0:
            return

        self._reg_attempt_count += 1

        pts = []
        for p in point_cloud2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True):
            pts.append([p[0], p[1], p[2]])
        if len(pts) < 200:
            self.get_logger().warn("Cloud too small, skipping heavy registration")
            return

        xyz = np.asarray(pts, dtype=np.float64)
        src = o3d_pcd_from_xyz(xyz)

        src_ds = src.voxel_down_sample(self.voxel)
        if src_ds.is_empty() or len(src_ds.points) < 200:
            self.get_logger().warn("Downsampled cloud too small, skipping heavy registration")
            return

        if not src_ds.has_normals():
            estimate_normals(src_ds, self.voxel)

        T_pred = self.last_T_cad_base

        use_global = (
            (not self.have_accepted_transform) or
            (not self.local_crop_after_lock) or
            (self.full_global_every_n > 0 and (self._reg_attempt_count % self.full_global_every_n) == 0)
        )

        T_final = None
        fitness = None
        rmse = None
        matches = 0
        method = "LOCAL_ICP"

        if use_global:
            assets = self.select_global_assets()
            if assets is None:
                self.get_logger().warn("No usable CAD assets for global registration")
                return

            tgt_ds = assets["ds"]
            method = self.desc_backend
            T_init = None
            force_fallback = (self.ransac_every_n > 0 and (self._reg_attempt_count % self.ransac_every_n) == 0)

            if self.desc_backend == "FCGF":
                src_desc = src.voxel_down_sample(self.fcgf_voxel)
            elif self.desc_backend == "PT":
                src_desc = src_ds
            else:
                src_desc = src_ds

            # Descriptor-based global init
            if (not force_fallback) and (self.desc_backend in ["PT", "FCGF"]) and (assets["desc"] is not None):
                try:
                    scan_xyz = np.asarray(src_desc.points, dtype=np.float64)

                    if self.desc_backend == "PT":
                        kp_s, desc_s = self.pt.extract(scan_xyz)
                        pairs = mutual_nn(desc_s, assets["desc"])
                        matches = len(pairs)
                        if matches >= 30:
                            s_idx = np.array([i for i, _ in pairs], dtype=np.int64)
                            c_idx = np.array([j for _, j in pairs], dtype=np.int64)
                            src_corr = kp_s[s_idx]
                            tgt_corr = assets["kp"][c_idx]

                            if self.use_teaser and TEASER_OK:
                                T_init = teaser_solve(self.teaserpp, src_corr, tgt_corr, noise_bound=self.noise_bound)
                                method = f"{assets['name']}_PT+TEASER"
                                self.get_logger().info(f"Init: {method} matches={matches}")
                            else:
                                T_init = global_init_fpfh_ransac(src_ds, tgt_ds, self.voxel)
                                method = f"{assets['name']}_PT+FPFH"
                                self.get_logger().info(f"Init: {method}")
                        else:
                            self.get_logger().warn(f"Too few PT matches ({matches}), falling back to FPFH RANSAC")

                    elif self.desc_backend == "FCGF":
                        kp_s, desc_s = self.fcgf.extract(scan_xyz)
                        pairs = mutual_nn(desc_s, assets["desc"])
                        matches = len(pairs)
                        if matches >= 30:
                            s_idx = np.array([i for i, _ in pairs], dtype=np.int64)
                            c_idx = np.array([j for _, j in pairs], dtype=np.int64)
                            src_corr = kp_s[s_idx]
                            tgt_corr = assets["kp"][c_idx]

                            if self.use_teaser and TEASER_OK:
                                T_init = teaser_solve(self.teaserpp, src_corr, tgt_corr, noise_bound=self.noise_bound)
                                method = f"{assets['name']}_FCGF+TEASER"
                                self.get_logger().info(f"Init: {method} matches={matches}")
                            else:
                                T_init = global_init_fpfh_ransac(src_ds, tgt_ds, self.voxel)
                                method = f"{assets['name']}_FCGF+FPFH"
                                self.get_logger().info(f"Init: {method}")
                        else:
                            self.get_logger().warn(f"Too few FCGF matches ({matches}), falling back to FPFH RANSAC")

                except Exception as e:
                    self.get_logger().warn(f"Descriptor init failed: {repr(e)}")

            if T_init is None:
                try:
                    T_init = global_init_fpfh_ransac(src_ds, tgt_ds, self.voxel)
                    method = f"{assets['name']}_FPFH"
                    self.get_logger().info(f"Init: {method}")
                except Exception as e:
                    self.get_logger().warn(f"FPFH RANSAC failed: {repr(e)}")
                    return

            candidates = []

            if self.global_init_is_plausible(T_init, T_pred):
                try:
                    if not tgt_ds.has_normals():
                        estimate_normals(tgt_ds, self.voxel)

                    icp_a = icp_refine(src_ds, tgt_ds, T_init, self.voxel, self.dist_mult)
                    T_a = np.asarray(icp_a.transformation, dtype=np.float64)
                    fit_a = float(icp_a.fitness)
                    rmse_a = float(icp_a.inlier_rmse)
                    candidates.append((method, T_a, fit_a, rmse_a))
                    self.get_logger().info(f"[GLOBAL:init] {assets['name']} ICP: fitness={fit_a:.3f} rmse={rmse_a:.3f}")
                except Exception as e:
                    self.get_logger().warn(f"ICP from global init failed: {repr(e)}")

            # Prediction-based ICP after accepted lock
            if self.have_accepted_transform and self.try_full_icp_from_prediction:
                try:
                    if not tgt_ds.has_normals():
                        estimate_normals(tgt_ds, self.voxel)

                    icp_b = icp_refine(src_ds, tgt_ds, T_pred, self.voxel, self.dist_mult)
                    T_b = np.asarray(icp_b.transformation, dtype=np.float64)
                    fit_b = float(icp_b.fitness)
                    rmse_b = float(icp_b.inlier_rmse)
                    candidates.append((f"{assets['name']}_PREDICT+ICP", T_b, fit_b, rmse_b))
                    self.get_logger().info(f"[GLOBAL:pred] ICP: fitness={fit_b:.3f} rmse={rmse_b:.3f}")
                except Exception as e:
                    self.get_logger().warn(f"ICP from predicted pose failed: {repr(e)}")

            # New: prediction-based ICP before first lock when initial hint exists
            if (not self.have_accepted_transform) and self.try_prediction_init_before_first_lock and self.initial_T_gt_to_cad_hint is not None:
                try:
                    if not tgt_ds.has_normals():
                        estimate_normals(tgt_ds, self.voxel)

                    icp_c = icp_refine(src_ds, tgt_ds, T_pred, self.voxel, self.dist_mult)
                    T_c = np.asarray(icp_c.transformation, dtype=np.float64)
                    fit_c = float(icp_c.fitness)
                    rmse_c = float(icp_c.inlier_rmse)
                    candidates.append((f"{assets['name']}_PREDICT_HINT+ICP", T_c, fit_c, rmse_c))
                    self.get_logger().info(f"[GLOBAL:prelock-pred] ICP: fitness={fit_c:.3f} rmse={rmse_c:.3f}")
                except Exception as e:
                    self.get_logger().warn(f"Pre-lock predicted ICP failed: {repr(e)}")

            if not candidates:
                return

            if self.prediction_is_meaningful() and self.prefer_prediction_when_locked:
                best_method, best_T, best_fit, best_rmse = max(
                    candidates,
                    key=lambda c: score_transform_vs_prediction(c[1], T_pred, c[2], c[3])
                )
            else:
                best_method, best_T, best_fit, best_rmse = max(
                    candidates,
                    key=lambda c: (c[2], -c[3])
                )

            method = best_method
            T_final = best_T
            fitness = best_fit
            rmse = best_rmse

        else:
            tgt_local = self.build_local_target(T_pred[:3, 3])
            if tgt_local is None:
                self.get_logger().warn("Local CAD crop too small; skipping this local update.")
                return

            try:
                icp = icp_refine(src_ds, tgt_local, T_pred, self.voxel, self.dist_mult)
                T_final = np.asarray(icp.transformation, dtype=np.float64)
                fitness = float(icp.fitness)
                rmse = float(icp.inlier_rmse)
                method = "LOCAL_ICP"
                self.get_logger().info(f"[LOCAL] ICP: fitness={fitness:.3f} rmse={rmse:.3f}")
            except Exception as e:
                self.get_logger().warn(f"Local ICP failed: {repr(e)}")
                return

        accepted = False

        T_final_pub = self.T_post_yaw @ T_final
        proposed_T_cad_base = T_final_pub

        weak_fit_reject = (
            (fitness is not None) and
            ((fitness < self.min_fitness) or (rmse > self.max_rmse))
        )

        jump_reject = False
        if self.reject_large_jumps and self.have_accepted_transform:
            prev_t = self.last_T_cad_base[:3, 3]
            new_t = proposed_T_cad_base[:3, 3]
            jump_t = float(np.linalg.norm(new_t - prev_t))

            prev_R = self.last_T_cad_base[:3, :3]
            new_R = proposed_T_cad_base[:3, :3]
            jump_r = rot_angle_deg_between(prev_R, new_R)

            if jump_t > self.max_jump_translation_m or jump_r > self.max_jump_rotation_deg:
                jump_reject = True
                self.get_logger().warn(
                    f"Reject registration jump (dt={jump_t:.3f} m, dR={jump_r:.2f} deg)"
                )

        if weak_fit_reject:
            self.get_logger().warn(
                f"Reject registration (fitness={fitness:.3f} rmse={rmse:.3f}), keeping last transform"
            )
            self._consecutive_rejects += 1

        elif jump_reject:
            self._consecutive_rejects += 1

        elif not self.have_accepted_transform:
            if fitness < self.first_lock_min_fitness or rmse > self.first_lock_max_rmse:
                self.get_logger().warn(
                    f"Reject first lock (fitness={fitness:.3f} rmse={rmse:.3f}), "
                    f"need fitness>={self.first_lock_min_fitness:.2f} and rmse<={self.first_lock_max_rmse:.2f}"
                )
                self._consecutive_rejects += 1
            else:
                try:
                    T_gt_to_cad_candidate = self.compute_T_gt_to_cad(
                        proposed_T_cad_base, current_odom_T
                    )
                    consensus_ok, T_consensus = self.update_first_lock_consensus(
                        T_gt_to_cad_candidate
                    )

                    current_count = len(self.first_lock_candidates)

                    if not consensus_ok:
                        self.get_logger().info(
                            f"First-lock candidate stored "
                            f"({current_count}/{self.first_lock_min_consistent}); "
                            f"fitness={fitness:.3f} rmse={rmse:.3f}"
                        )
                    else:
                        accepted = True
                        self._consecutive_rejects = 0
                        self.have_accepted_transform = True
                        self.ever_accepted_transform = True
                        self._reg_accept_count += 1
                        self.first_lock_candidates.clear()

                        self.last_T_cad_base = T_consensus @ current_odom_T

                        self.get_logger().info(
                            f"ACCEPTED first-lock consensus: "
                            f"fitness={fitness:.3f} rmse={rmse:.3f}"
                        )

                        if self.save_t_gt_to_cad_on_accept:
                            self.save_t_gt_to_cad_json_file(
                                T_consensus, reason="accepted_first_lock_consensus"
                            )
                except Exception as e:
                    self.get_logger().warn(f"First-lock consensus failed: {repr(e)}")
                    self._consecutive_rejects += 1

        else:
            accepted = True
            self._consecutive_rejects = 0
            self.last_T_cad_base = proposed_T_cad_base
            self.have_accepted_transform = True
            self.ever_accepted_transform = True
            self._reg_accept_count += 1

            self.get_logger().info(
                f"ACCEPTED registration: method={method} "
                f"fitness={fitness:.3f} rmse={rmse:.3f}"
            )

            if self.save_t_gt_to_cad_on_accept:
                try:
                    T_gt_to_cad = self.compute_T_gt_to_cad(self.last_T_cad_base, current_odom_T)
                    self.save_t_gt_to_cad_json_file(T_gt_to_cad, reason="accepted_registration")
                except Exception as e:
                    self.get_logger().warn(f"Failed computing/saving T_gt_to_cad on accept: {repr(e)}")

        if self._consecutive_rejects >= self.max_stuck_attempts:
            self.get_logger().error(
                f"STUCK DETECTED! ({self._consecutive_rejects} consecutive rejects). "
                f"Dropping local lock and triggering global relocalization!"
            )
            self.have_accepted_transform = False
            self._consecutive_rejects = 0
            self.first_lock_candidates.clear()

        T_cad_base_log = self.last_T_cad_base

        try:
            self.run_logger.log(
                method=method,
                matches=matches,
                fitness=fitness,
                rmse=rmse,
                T=T_cad_base_log,
                accepted=accepted,
            )
        except Exception as e:
            self.get_logger().warn(f"CSV logging failed: {repr(e)}")

    def destroy_node(self):
        try:
            self.get_logger().info(
                f"FINAL: cb_count={self._cb_count}, publish_count={self._publish_count}, "
                f"reg_attempts={self._reg_attempt_count}, reg_accepts={self._reg_accept_count}, "
                f"have_accepted_transform={self.have_accepted_transform}"
            )
        except Exception:
            pass

        try:
            if self.have_accepted_transform and self.last_odom_T is not None and self.save_t_gt_to_cad_json:
                T_gt_to_cad = self.compute_T_gt_to_cad(self.last_T_cad_base, self.last_odom_T)
                self.save_t_gt_to_cad_json_file(T_gt_to_cad, reason="shutdown_final")
        except Exception as e:
            try:
                self.get_logger().warn(f"Final T_gt_to_cad save failed: {repr(e)}")
            except Exception:
                pass

        try:
            if hasattr(self, "run_logger") and self.run_logger is not None:
                self.run_logger.close()
        except Exception:
            pass
        super().destroy_node()


def main():
    rclpy.init()
    node = CadRegFCGFTeaser()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

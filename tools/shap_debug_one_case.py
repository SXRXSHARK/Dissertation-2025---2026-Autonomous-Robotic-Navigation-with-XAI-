#!/usr/bin/env python3
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
import shap

sys.path.append("/home/saras/slam_ws/tools")
from train_point_transformer_classifier import PointTransformerClassifier


MODEL_PATH = "/home/saras/slam_ws/pt_runs/run7/best.pt"
TARGET_NPZ = "/home/saras/slam_ws/logs/live_inference_clouds/BAG2_WP_HOLE_10_117_912000000.npz"

DEVICE = "cpu"
NUM_POINTS = 1024


def load_model(model_path, device="cpu"):
    ckpt = torch.load(model_path, map_location=device)

    cfg = ckpt["cfg"]
    label_to_id = ckpt["label_to_id"]
    id_to_label = {v: k for k, v in label_to_id.items()}
    labels = [id_to_label[i] for i in range(len(id_to_label))]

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
    return model, labels


class WrappedSingleClassModel(torch.nn.Module):
    def __init__(self, base_model, class_idx, num_points=1024):
        super().__init__()
        self.base_model = base_model
        self.class_idx = int(class_idx)
        self.num_points = int(num_points)
        self.flat_pts_dim = self.num_points * 3

    def forward(self, x_flat):
        # x_flat: [B, 3072 + 3 + 1]
        pts = x_flat[:, :self.flat_pts_dim].reshape(-1, self.num_points, 3)
        centroid = x_flat[:, self.flat_pts_dim:self.flat_pts_dim + 3]
        scale = x_flat[:, self.flat_pts_dim + 3:self.flat_pts_dim + 4]   # [B, 1]
        logits = self.base_model(pts, centroid, scale)                   # [B, C]
        return logits[:, self.class_idx:self.class_idx + 1]              # [B, 1]


def load_case(npz_path):
    d = np.load(npz_path, allow_pickle=True)

    xyz_norm = d["xyz_norm"].astype(np.float32)                  # [1024, 3]
    centroid_model = d["centroid_model"].astype(np.float32)      # [3]
    scale_model = np.array([d["scale_model"]], dtype=np.float32) # [1]

    pred_idx_saved = int(d["pred_idx"])
    pred_label_saved = str(d["pred_label"])

    x = np.concatenate(
        [
            xyz_norm.reshape(-1),
            centroid_model.reshape(-1),
            scale_model.reshape(-1),
        ],
        axis=0,
    ).astype(np.float32)

    return d, x, pred_idx_saved, pred_label_saved


def build_background(x):
    # Small perturbations around zero and the current sample
    bg = []
    bg.append(np.zeros_like(x, dtype=np.float32))
    bg.append(0.25 * x)
    bg.append(0.50 * x)
    bg.append(0.75 * x)
    return np.stack(bg, axis=0).astype(np.float32)


def summarize_point_shap(shap_flat, num_points=1024):
    pts_shap = shap_flat[: num_points * 3].reshape(num_points, 3)
    point_scores_signed = pts_shap.sum(axis=1)
    point_scores_abs = np.abs(pts_shap).sum(axis=1)
    return pts_shap, point_scores_signed, point_scores_abs


def main():
    if not os.path.isfile(TARGET_NPZ):
        raise FileNotFoundError(f"Missing target file: {TARGET_NPZ}")

    print("Target file:", TARGET_NPZ)

    base_model, labels = load_model(MODEL_PATH, DEVICE)
    d, x, pred_idx_saved, pred_label_saved = load_case(TARGET_NPZ)

    test_x = torch.from_numpy(x[None, :]).to(DEVICE)

    # First verify prediction
    class VerifyModel(torch.nn.Module):
        def __init__(self, base_model, num_points=1024):
            super().__init__()
            self.base_model = base_model
            self.num_points = num_points
            self.flat_pts_dim = self.num_points * 3

        def forward(self, x_flat):
            pts = x_flat[:, :self.flat_pts_dim].reshape(-1, self.num_points, 3)
            centroid = x_flat[:, self.flat_pts_dim:self.flat_pts_dim + 3]
            scale = x_flat[:, self.flat_pts_dim + 3:self.flat_pts_dim + 4]
            return self.base_model(pts, centroid, scale)

    verify_model = VerifyModel(base_model, NUM_POINTS).to(DEVICE)

    with torch.no_grad():
        logits = verify_model(test_x)
        probs = F.softmax(logits, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probs))
        pred_label = labels[pred_idx]

    print("Saved pred :", pred_label_saved, pred_idx_saved)
    print("Model pred :", pred_label, pred_idx)

    expected_label = "Hole_10"
    expected_idx = labels.index(expected_label)

    print("Top-5:")
    top5 = np.argsort(probs)[::-1][:5]
    for i in top5:
        print(f"  {labels[int(i)]}: {float(probs[int(i)]):.6f}")

    # Explain predicted class logit
    wrapped_pred = WrappedSingleClassModel(base_model, pred_idx, NUM_POINTS).to(DEVICE)
    bg = build_background(x)
    bg_x = torch.from_numpy(bg).to(DEVICE)

    print(f"Explaining predicted class logit: {pred_label} (idx={pred_idx})")
    explainer_pred = shap.GradientExplainer(wrapped_pred, bg_x)
    shap_pred = explainer_pred.shap_values(test_x, nsamples=64)

    shap_pred = np.array(shap_pred)
    if shap_pred.ndim == 3:
        shap_pred_flat = shap_pred[0, :, 0].astype(np.float32)
    elif shap_pred.ndim == 2:
        shap_pred_flat = shap_pred[0].astype(np.float32)
    else:
        raise RuntimeError(f"Unexpected predicted-class SHAP shape: {shap_pred.shape}")

    pts_shap_pred, point_signed_pred, point_abs_pred = summarize_point_shap(
        shap_pred_flat, NUM_POINTS
    )

    # Also explain expected class logit for comparison
    wrapped_exp = WrappedSingleClassModel(base_model, expected_idx, NUM_POINTS).to(DEVICE)
    print(f"Explaining expected class logit: {expected_label} (idx={expected_idx})")
    explainer_exp = shap.GradientExplainer(wrapped_exp, bg_x)
    shap_exp = explainer_exp.shap_values(test_x, nsamples=64)

    shap_exp = np.array(shap_exp)
    if shap_exp.ndim == 3:
        shap_exp_flat = shap_exp[0, :, 0].astype(np.float32)
    elif shap_exp.ndim == 2:
        shap_exp_flat = shap_exp[0].astype(np.float32)
    else:
        raise RuntimeError(f"Unexpected expected-class SHAP shape: {shap_exp.shape}")

    pts_shap_exp, point_signed_exp, point_abs_exp = summarize_point_shap(
        shap_exp_flat, NUM_POINTS
    )

    print("Predicted-class SHAP flat shape:", shap_pred_flat.shape)
    print("Expected-class  SHAP flat shape:", shap_exp_flat.shape)

    top_pred_pts = np.argsort(point_abs_pred)[::-1][:10]
    top_exp_pts = np.argsort(point_abs_exp)[::-1][:10]

    print("\nTop 10 influential points for predicted class:")
    for idx in top_pred_pts:
        print(
            f"  point {int(idx):4d} | abs={float(point_abs_pred[idx]):.6f} "
            f"| signed={float(point_signed_pred[idx]):.6f}"
        )

    print("\nTop 10 influential points for expected class:")
    for idx in top_exp_pts:
        print(
            f"  point {int(idx):4d} | abs={float(point_abs_exp[idx]):.6f} "
            f"| signed={float(point_signed_exp[idx]):.6f}"
        )

    out_path = TARGET_NPZ.replace(".npz", "_shap_compare_pred_vs_expected.npz")
    np.savez_compressed(
        out_path,
        x=x.astype(np.float32),
        xyz_norm=d["xyz_norm"].astype(np.float32),
        centroid_model=d["centroid_model"].astype(np.float32),
        scale_model=np.array([d["scale_model"]], dtype=np.float32),
        labels=np.array(labels),

        pred_idx=np.int32(pred_idx),
        pred_label=np.array(pred_label),
        pred_prob=np.float32(probs[pred_idx]),
        shap_pred_flat=shap_pred_flat,
        point_signed_pred=point_signed_pred.astype(np.float32),
        point_abs_pred=point_abs_pred.astype(np.float32),
        pts_shap_pred=pts_shap_pred.astype(np.float32),

        expected_idx=np.int32(expected_idx),
        expected_label=np.array(expected_label),
        expected_prob=np.float32(probs[expected_idx]),
        shap_exp_flat=shap_exp_flat,
        point_signed_exp=point_signed_exp.astype(np.float32),
        point_abs_exp=point_abs_exp.astype(np.float32),
        pts_shap_exp=pts_shap_exp.astype(np.float32),
    )
    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()

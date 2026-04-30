#!/usr/bin/env python3
import os
import json
import yaml
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import open3d as o3d
except Exception:
    o3d = None


# ---------------- Model (must match training) ----------------

def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    dist = -2 * torch.matmul(src, dst.transpose(1, 2))
    dist += torch.sum(src ** 2, dim=-1).unsqueeze(-1)
    dist += torch.sum(dst ** 2, dim=-1).unsqueeze(1)
    return dist

def knn(xyz: torch.Tensor, k: int) -> torch.Tensor:
    dist = square_distance(xyz, xyz)
    idx = dist.topk(k=k, dim=-1, largest=False).indices
    return idx

def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    B = points.shape[0]
    batch_idx = torch.arange(B, device=points.device).view(B, 1, 1)
    return points[batch_idx, idx, :]

class PTBlock(nn.Module):
    def __init__(self, dim: int, k: int = 16):
        super().__init__()
        self.k = k
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)

        self.pos_mlp = nn.Sequential(
            nn.Linear(3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )
        self.attn_mlp = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        self.proj = nn.Linear(dim, dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(inplace=True),
            nn.Linear(dim * 2, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        _, _, C = feat.shape
        idx = knn(xyz, self.k)
        neigh_xyz = index_points(xyz, idx)
        neigh_feat = index_points(feat, idx)

        q = self.to_q(feat).unsqueeze(2)   # (B,N,1,C)
        k = self.to_k(neigh_feat)          # (B,N,k,C)
        v = self.to_v(neigh_feat)

        rel = neigh_xyz - xyz.unsqueeze(2) # (B,N,k,3)
        pos = self.pos_mlp(rel)            # (B,N,k,C)

        attn = q - k + pos
        attn = self.attn_mlp(attn)
        attn = F.softmax(attn / (C ** 0.5), dim=2)

        out = torch.sum(attn * (v + pos), dim=2)  # (B,N,C)
        out = self.proj(out)

        feat = self.norm1(feat + out)
        feat2 = self.ffn(feat)
        feat = self.norm2(feat + feat2)
        return feat

class PointTransformerClassifier(nn.Module):
    def __init__(self, num_classes: int, dim: int = 128, depth: int = 6, k: int = 24):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(3, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )
        self.blocks = nn.ModuleList([PTBlock(dim, k=k) for _ in range(depth)])
        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(dim, num_classes),
        )

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        xyz = pts
        feat = self.stem(pts)
        for blk in self.blocks:
            feat = blk(xyz, feat)
        feat = feat.mean(dim=1)
        return self.head(feat)


# ---------------- Utils ----------------

def normalize_points(pts: np.ndarray) -> np.ndarray:
    # match Fix A recommendation (center + unit sphere-ish)
    pts = pts.astype(np.float32)
    pts = pts - pts.mean(axis=0, keepdims=True)
    scale = np.linalg.norm(pts, axis=1).max()
    if scale > 1e-6:
        pts = pts / scale
    return pts

def load_sample(data_root: str, split: str, index: int | None, path: str | None):
    if path:
        d = np.load(path, allow_pickle=True).item()
        pts = d["points"]
        y = int(d["label"])
        return pts, y, path

    splits = yaml.safe_load(open(os.path.join(data_root, "splits.yaml")))
    files = splits[split]
    if index is None:
        index = random.randrange(len(files))
    rel = files[index]
    fpath = rel if os.path.isabs(rel) else os.path.join(data_root, rel)
    d = np.load(fpath, allow_pickle=True).item()
    pts = d["points"]
    y = int(d["label"])
    return pts, y, fpath

def softmax_np(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    ex = np.exp(x)
    return ex / (ex.sum() + 1e-12)

def colorize(values01: np.ndarray) -> np.ndarray:
    """
    Map [0,1] -> RGB with a simple blue->red gradient (no extra deps).
    """
    v = np.clip(values01, 0.0, 1.0)
    r = v
    g = 0.25 * (1.0 - np.abs(2*v - 1.0))  # small green bump
    b = 1.0 - v
    return np.stack([r, g, b], axis=1).astype(np.float64)

def save_ply(points: np.ndarray, colors: np.ndarray, out_path: str):
    if o3d is None:
        raise RuntimeError("open3d not installed. `pip install open3d`")
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pc.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.io.write_point_cloud(out_path, pc)
    return out_path


# ---------------- Explain methods ----------------

def gradient_saliency(model, pts_t: torch.Tensor, target_class: int):
    """
    pts_t: (1,N,3) requires_grad=True
    returns importance (N,) as grad-norm
    """
    model.eval()
    logits = model(pts_t)                 # (1,C)
    score = logits[0, target_class]
    model.zero_grad(set_to_none=True)
    if pts_t.grad is not None:
        pts_t.grad.zero_()
    score.backward()

    g = pts_t.grad.detach()[0]            # (N,3)
    imp = torch.norm(g, dim=1)            # (N,)
    imp = imp / (imp.max() + 1e-12)
    return imp.cpu().numpy(), logits.detach().cpu().numpy()[0]

@torch.no_grad()
def occlusion_importance(model, pts_t: torch.Tensor, target_class: int, groups: int = 32):
    """
    Simple occlusion: randomly split points into groups and measure drop in class probability
    pts_t: (1,N,3)
    returns importance per point in [0,1]
    """
    model.eval()
    logits0 = model(pts_t)[0].cpu().numpy()
    p0 = softmax_np(logits0)[target_class]

    pts = pts_t[0].cpu().numpy()
    N = pts.shape[0]
    perm = np.random.permutation(N)
    chunks = np.array_split(perm, groups)

    imp = np.zeros((N,), dtype=np.float32)

    for ch in chunks:
        keep = np.ones((N,), dtype=bool)
        keep[ch] = False
        pts_masked = pts[keep]
        # keep shape fixed by random resample
        if pts_masked.shape[0] < 16:
            continue
        if pts_masked.shape[0] < N:
            take = np.random.choice(pts_masked.shape[0], size=N, replace=True)
            pts_fixed = pts_masked[take]
        else:
            pts_fixed = pts_masked[:N]

        x = torch.from_numpy(pts_fixed).to(pts_t.device).unsqueeze(0)
        logits1 = model(x)[0].cpu().numpy()
        p1 = softmax_np(logits1)[target_class]
        drop = max(0.0, p0 - p1)

        imp[ch] = drop

    if imp.max() > 1e-12:
        imp = imp / imp.max()
    return imp, logits0


# ---------------- Main ----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to best.pt")
    ap.add_argument("--data-root", required=True, help="prepared_pt_dataset")
    ap.add_argument("--out-dir", required=True, help="where to write .ply and json")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--index", type=int, default=None, help="index within split")
    ap.add_argument("--npy", default=None, help="optional direct path to a .npy sample")
    ap.add_argument("--method", default="saliency", choices=["saliency", "occlusion"])
    ap.add_argument("--groups", type=int, default=32, help="occlusion groups (only for occlusion)")
    ap.add_argument("--target", default="pred", help="'pred' or integer class id")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    label_to_id = json.load(open(os.path.join(args.data_root, "label_to_id.json")))
    id2label = {v: k for k, v in label_to_id.items()}
    num_classes = len(label_to_id)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device)
    cfg = ckpt.get("cfg", {})

    # Use cfg if present, else defaults matching your stronger run
    dim = int(cfg.get("dim", 128))
    depth = int(cfg.get("depth", 6))
    k = int(cfg.get("k", 24))

    model = PointTransformerClassifier(num_classes=num_classes, dim=dim, depth=depth, k=k).to(device)
    model.load_state_dict(ckpt["model"], strict=True)

    pts_np, y_true, src_path = load_sample(args.data_root, args.split, args.index, args.npy)
    pts_np = normalize_points(pts_np)

    pts_t = torch.from_numpy(pts_np).to(device).unsqueeze(0)

    # pick target class
    with torch.no_grad():
        logits0 = model(pts_t)[0].cpu().numpy()
    pred = int(np.argmax(logits0))

    if args.target == "pred":
        target = pred
    else:
        target = int(args.target)

    # compute importance
    if args.method == "saliency":
        pts_t = pts_t.clone().detach().requires_grad_(True)
        imp, logits_used = gradient_saliency(model, pts_t, target)
        logits = logits_used
    else:
        imp, logits = occlusion_importance(model, pts_t, target, groups=args.groups)

    prob = softmax_np(logits)
    true_name = id2label.get(y_true, str(y_true))
    pred_name = id2label.get(pred, str(pred))
    tgt_name = id2label.get(target, str(target))

    # save outputs
    colors = colorize(imp)  # (N,3)
    base = f"{args.method}_{args.split}_idx{args.index if args.index is not None else 'rand'}"
    ply_path = os.path.join(args.out_dir, f"{base}.ply")
    save_ply(pts_np, colors, ply_path)

    meta = {
        "source_npy": src_path,
        "split": args.split,
        "true_id": y_true,
        "true_label": true_name,
        "pred_id": pred,
        "pred_label": pred_name,
        "pred_prob": float(prob[pred]),
        "target_id": target,
        "target_label": tgt_name,
        "target_prob": float(prob[target]),
        "top5": [
            {"id": int(i), "label": id2label.get(int(i), str(int(i))), "prob": float(prob[i])}
            for i in np.argsort(-prob)[:5]
        ],
        "method": args.method,
    }
    meta_path = os.path.join(args.out_dir, f"{base}.json")
    json.dump(meta, open(meta_path, "w"), indent=2)

    print("Saved:")
    print("  PLY :", ply_path)
    print("  JSON:", meta_path)
    print(f"True={true_name}  Pred={pred_name} (p={prob[pred]:.3f})  Target={tgt_name} (p={prob[target]:.3f})")


if __name__ == "__main__":
    main()

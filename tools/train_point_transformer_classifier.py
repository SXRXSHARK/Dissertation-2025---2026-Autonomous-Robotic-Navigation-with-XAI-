#!/usr/bin/env python3
"""
train_point_transformer_classifier.py
-------------------------------------
Point Transformer classifier trainer.

Design choices for your live-collected dataset:
  - uses centroid + scale as global cues
  - uses gentler augmentation for fine-grained hole classification
  - robust to small split issues
  - saves best checkpoint safely even if validation is awkward

Expected dataset format:
  - points already normalised using sampled cloud centroid/scale
  - centroid and scale stored in each .npy sample
"""

import os
os.environ["MPLBACKEND"] = "Agg"

import json
import math
import random
import csv
from dataclasses import dataclass
from typing import List, Dict, Optional

import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

import yaml
from sklearn.metrics import f1_score, confusion_matrix


class NpyPointDataset(Dataset):
    def __init__(self, data_root: str, files: List[str], augment: bool = False):
        self.data_root = data_root
        self.files = files
        self.augment = augment

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        rel = self.files[idx]
        path = rel if os.path.isabs(rel) else os.path.join(self.data_root, rel)
        d = np.load(path, allow_pickle=True).item()

        pts = d["points"].astype(np.float32)   # (N,3), already normalized
        y = int(d["label"])

        centroid = d.get("centroid", np.zeros(3, dtype=np.float32)).astype(np.float32)
        scale = np.float32(d.get("scale", 1.0))

        if self.augment:
            theta = np.random.uniform(-0.20, 0.20)
            c, s = np.cos(theta), np.sin(theta)
            R = np.array([
                [c, -s, 0.0],
                [s,  c, 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float32)

            pts = pts @ R.T
            centroid = centroid @ R.T

            scale_aug = np.random.uniform(0.98, 1.02)
            pts = pts * scale_aug

            pts = pts + np.random.normal(scale=0.003, size=pts.shape).astype(np.float32)

            N = pts.shape[0]
            drop_ratio = np.random.uniform(0.0, 0.05)
            keep = int(max(64, N * (1.0 - drop_ratio)))
            if keep < N:
                idx_keep = np.random.choice(N, keep, replace=False)
                idx_resample = np.random.choice(idx_keep, N, replace=True)
                pts = pts[idx_resample]

            pts = pts.astype(np.float32)

        # global cues
        centroid = centroid / 20.0
        scale = np.float32(np.log1p(scale))

        return (
            torch.from_numpy(pts),
            torch.tensor(y, dtype=torch.long),
            torch.from_numpy(centroid.astype(np.float32)),
            torch.tensor([scale], dtype=torch.float32),
        )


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
        B, N, C = feat.shape
        idx = knn(xyz, self.k)
        neigh_xyz = index_points(xyz, idx)
        neigh_feat = index_points(feat, idx)

        q = self.to_q(feat).unsqueeze(2)
        k = self.to_k(neigh_feat)
        v = self.to_v(neigh_feat)

        rel = neigh_xyz - xyz.unsqueeze(2)
        pos = self.pos_mlp(rel)

        attn = q - k + pos
        attn = self.attn_mlp(attn)
        attn = F.softmax(attn / math.sqrt(C), dim=2)

        out = torch.sum(attn * (v + pos), dim=2)
        out = self.proj(out)

        feat = self.norm1(feat + out)
        feat2 = self.ffn(feat)
        feat = self.norm2(feat + feat2)
        return feat


class PointTransformerClassifier(nn.Module):
    def __init__(self, num_classes: int, dim: int = 96, depth: int = 6, k: int = 16, dropout: float = 0.3):
        super().__init__()

        # xyz + centroid xyz + scale = 7 dims
        self.stem = nn.Sequential(
            nn.Linear(7, dim),
            nn.ReLU(inplace=True),
            nn.Linear(dim, dim),
        )

        self.blocks = nn.ModuleList([PTBlock(dim, k=k) for _ in range(depth)])

        self.head = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim, num_classes),
        )

    def forward(self, pts: torch.Tensor, centroid: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        B, N, _ = pts.shape

        centroid_rep = centroid.unsqueeze(1).expand(B, N, 3)
        scale_rep = scale.unsqueeze(1).expand(B, N, 1)

        x = torch.cat([pts, centroid_rep, scale_rep], dim=-1)  # (B,N,7)

        xyz = pts
        feat = self.stem(x)

        for blk in self.blocks:
            feat = blk(xyz, feat)

        feat = feat.mean(dim=1)
        return self.head(feat)


@dataclass
class TrainConfig:
    data_root: str
    out_dir: str
    epochs: int = 35
    batch_size: int = 16
    lr: float = 5e-4
    weight_decay: float = 1e-4
    num_workers: int = 4
    seed: int = 42
    dim: int = 96
    depth: int = 6
    k: int = 16
    use_class_weights: bool = False
    use_balanced_sampler: bool = True
    early_stop_patience: int = 12
    dropout: float = 0.3


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_class_weights_if_any(data_root: str, label_to_id: Dict[str, int], device):
    cw_path = os.path.join(data_root, "class_weights.json")
    if not os.path.isfile(cw_path):
        print("Class weights requested, but class_weights.json not found -> continuing without.")
        return None

    cw = json.load(open(cw_path))
    id2label = {v: k for k, v in label_to_id.items()}

    w = np.zeros(len(label_to_id), dtype=np.float32)
    for i in range(len(label_to_id)):
        lbl = id2label[i]
        w[i] = float(cw.get(lbl, 0.0))

    wt = torch.tensor(w, dtype=torch.float32, device=device)
    nz = wt[wt > 0]
    if nz.numel() > 0:
        print("Using class weights. min/max (present):", float(nz.min().item()), "->", float(nz.max().item()))
    else:
        print("WARNING: class_weights.json produced all zeros? Continuing but weights won't help.")
    return wt


def build_balanced_sampler(train_files: List[str], data_root: str, num_classes: int):
    counts = np.zeros(num_classes, dtype=np.int64)
    labels = []

    for rel in train_files:
        path = rel if os.path.isabs(rel) else os.path.join(data_root, rel)
        d = np.load(path, allow_pickle=True).item()
        y = int(d["label"])
        labels.append(y)
        counts[y] += 1

    class_w = np.zeros(num_classes, dtype=np.float64)
    present = counts > 0
    class_w[present] = 1.0 / counts[present].astype(np.float64)

    sample_w = [float(class_w[y]) for y in labels]
    sampler = WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)

    print("Using balanced sampler. Train class counts:", counts.tolist())
    return sampler


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int, weight: Optional[torch.Tensor] = None, present_only: bool = True):
    model.eval()
    ys, ps = [], []
    loss_sum, n = 0.0, 0

    for pts, y, centroid, scale in loader:
        pts, y = pts.to(device), y.to(device)
        centroid, scale = centroid.to(device), scale.to(device)

        logits = model(pts, centroid, scale)
        loss = F.cross_entropy(logits, y, weight=weight)
        loss_sum += float(loss.item()) * y.size(0)
        n += y.size(0)

        pred = logits.argmax(dim=1)
        ys.append(y.detach().cpu().numpy())
        ps.append(pred.detach().cpu().numpy())

    y_true = np.concatenate(ys) if ys else np.array([], dtype=np.int64)
    y_pred = np.concatenate(ps) if ps else np.array([], dtype=np.int64)

    if y_true.size == 0:
        return {
            "loss": float("nan"),
            "acc": float("nan"),
            "macro_f1": float("nan"),
            "labels_present": [],
            "cm_full": np.zeros((num_classes, num_classes), dtype=np.int64),
            "cm_present": np.zeros((0, 0), dtype=np.int64),
        }

    acc = float((y_true == y_pred).mean())

    if present_only:
        labels_present = np.unique(y_true)
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=labels_present))
        cm_present = confusion_matrix(y_true, y_pred, labels=labels_present)
    else:
        labels_present = list(range(num_classes))
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=np.arange(num_classes)))
        cm_present = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))

    cm_full = confusion_matrix(y_true, y_pred, labels=np.arange(num_classes))
    return {
        "loss": loss_sum / max(n, 1),
        "acc": acc,
        "macro_f1": macro_f1,
        "labels_present": labels_present.tolist() if hasattr(labels_present, "tolist") else labels_present,
        "cm_full": cm_full,
        "cm_present": cm_present,
    }


def save_metrics_csv(out_dir: str, rows: List[Dict]):
    path = os.path.join(out_dir, "metrics.csv")
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def save_plots(out_dir: str, metrics_rows: List[Dict]):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not metrics_rows:
        return

    epochs = [r["epoch"] for r in metrics_rows]
    train_loss = [r["train_loss"] for r in metrics_rows]
    val_loss = [r["val_loss"] for r in metrics_rows]
    val_acc = [r["val_acc"] for r in metrics_rows]
    val_f1 = [r["val_macro_f1_present"] for r in metrics_rows]

    plt.figure()
    plt.plot(epochs, train_loss, label="train_loss")
    plt.plot(epochs, val_loss, label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "loss_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, val_acc, label="val_acc")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "acc_curve.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs, val_f1, label="val_macro_f1_present")
    plt.xlabel("epoch")
    plt.ylabel("macro F1 (present labels)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "macrof1_curve.png"))
    plt.close()


def save_confusions(out_dir: str,
                    cm_full: np.ndarray,
                    label_to_id: Dict[str, int],
                    labels_present: List[int],
                    cm_present: np.ndarray,
                    prefix: str):
    id2label = {v: k for k, v in label_to_id.items()}
    num_classes = len(label_to_id)

    np.save(os.path.join(out_dir, f"{prefix}_confusion_matrix_full.npy"), cm_full)
    with open(os.path.join(out_dir, f"{prefix}_confusion_matrix_full.csv"), "w", newline="") as f:
        w = csv.writer(f)
        header = [""] + [id2label[i] for i in range(num_classes)]
        w.writerow(header)
        for i in range(num_classes):
            w.writerow([id2label[i]] + cm_full[i].tolist())

    present_labels_names = [id2label[i] for i in labels_present]
    with open(os.path.join(out_dir, f"{prefix}_present_labels.json"), "w") as f:
        json.dump({
            "labels_present_ids": labels_present,
            "labels_present_names": present_labels_names
        }, f, indent=2)

    with open(os.path.join(out_dir, f"{prefix}_confusion_matrix_present.csv"), "w", newline="") as f:
        w = csv.writer(f)
        header = [""] + present_labels_names
        w.writerow(header)
        for row_i, lab_i in enumerate(labels_present):
            w.writerow([id2label[lab_i]] + cm_present[row_i].tolist())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--dim", type=int, default=96)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--use-class-weights", action="store_true")
    ap.add_argument("--no-balanced-sampler", action="store_true")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--dropout", type=float, default=0.3)
    args = ap.parse_args()

    cfg = TrainConfig(
        data_root=args.data_root,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dim=args.dim,
        depth=args.depth,
        k=args.k,
        num_workers=args.num_workers,
        seed=args.seed,
        use_class_weights=bool(args.use_class_weights),
        use_balanced_sampler=not args.no_balanced_sampler,
        early_stop_patience=args.patience,
        dropout=args.dropout,
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)

    splits = yaml.safe_load(open(os.path.join(cfg.data_root, "splits.yaml")))
    label_to_id = json.load(open(os.path.join(cfg.data_root, "label_to_id.json")))
    num_classes = len(label_to_id)

    preprocess_cfg_path = os.path.join(cfg.data_root, "preprocess_config.json")
    if os.path.isfile(preprocess_cfg_path):
        preprocess_cfg = json.load(open(preprocess_cfg_path))
        print("Loaded preprocess config:", json.dumps(preprocess_cfg, indent=2))
    else:
        print("WARNING: preprocess_config.json not found.")

    train_ds = NpyPointDataset(cfg.data_root, splits["train"], augment=True)
    val_ds   = NpyPointDataset(cfg.data_root, splits["val"], augment=False)
    test_ds  = NpyPointDataset(cfg.data_root, splits["test"], augment=False)

    print(f"Train samples: {len(train_ds)}")
    print(f"Val samples:   {len(val_ds)}")
    print(f"Test samples:  {len(test_ds)}")

    sampler = None
    if cfg.use_balanced_sampler and len(train_ds) > 0:
        sampler = build_balanced_sampler(splits["train"], cfg.data_root, num_classes)
    elif cfg.use_balanced_sampler:
        print("Balanced sampler requested, but training split is empty.")

    persistent = (cfg.num_workers > 0)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=cfg.num_workers,
        drop_last=False,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=persistent,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PointTransformerClassifier(
        num_classes,
        dim=cfg.dim,
        depth=cfg.depth,
        k=cfg.k,
        dropout=cfg.dropout,
    ).to(device)

    weight = None
    if cfg.use_class_weights and not cfg.use_balanced_sampler:
        weight = load_class_weights_if_any(cfg.data_root, label_to_id, device)
    elif cfg.use_class_weights and cfg.use_balanced_sampler:
        print("⚠️ Both sampler and class-weights requested. Using sampler only.")
        weight = None

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_val_f1 = -1.0
    best_path = os.path.join(cfg.out_dir, "best.pt")
    metrics_rows = []

    with open(os.path.join(cfg.out_dir, "run_config.json"), "w") as f:
        json.dump(cfg.__dict__, f, indent=2)

    bad_epochs = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{cfg.epochs}")
        loss_sum, n = 0.0, 0

        for pts, y, centroid, scale in pbar:
            pts, y = pts.to(device), y.to(device)
            centroid, scale = centroid.to(device), scale.to(device)

            logits = model(pts, centroid, scale)
            loss = F.cross_entropy(logits, y, weight=weight)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            loss_sum += float(loss.item()) * y.size(0)
            n += y.size(0)
            pbar.set_postfix(loss=loss_sum / max(n, 1))

        train_loss = loss_sum / max(n, 1)

        val_res = evaluate(model, val_loader, device, num_classes=num_classes, weight=weight, present_only=True)
        print(
            f"  val: loss={val_res['loss']:.4f} "
            f"acc={val_res['acc']:.4f} "
            f"macroF1(present)={val_res['macro_f1']:.4f}"
        )

        row = {
            "epoch": epoch,
            "train_loss": float(train_loss),
            "val_loss": float(val_res["loss"]),
            "val_acc": float(val_res["acc"]),
            "val_macro_f1_present": float(val_res["macro_f1"]),
            "val_present_classes": int(len(val_res["labels_present"])),
        }
        metrics_rows.append(row)
        save_metrics_csv(cfg.out_dir, metrics_rows)
        save_plots(cfg.out_dir, metrics_rows)

        val_f1 = val_res["macro_f1"]
        val_f1_is_valid = np.isfinite(val_f1)

        should_save = False
        if not os.path.isfile(best_path):
            should_save = True
        elif val_f1_is_valid and val_f1 > best_val_f1:
            should_save = True

        if should_save:
            if val_f1_is_valid:
                best_val_f1 = float(val_f1)
            bad_epochs = 0
            ckpt = {
                "model": model.state_dict(),
                "cfg": cfg.__dict__,
                "label_to_id": label_to_id,
                "best_val_f1_present": best_val_f1,
                "epoch": epoch,
            }
            torch.save(ckpt, best_path)
            print("  ✅ saved best:", best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= cfg.early_stop_patience:
                print(
                    f"🛑 Early stopping at epoch {epoch} "
                    f"(no val F1 improvement for {cfg.early_stop_patience} epochs)"
                )
                break

    if not os.path.isfile(best_path):
        ckpt = {
            "model": model.state_dict(),
            "cfg": cfg.__dict__,
            "label_to_id": label_to_id,
            "best_val_f1_present": best_val_f1,
            "epoch": epoch,
        }
        torch.save(ckpt, best_path)

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model"])

    test_res = evaluate(model, test_loader, device, num_classes=num_classes, weight=weight, present_only=True)
    print(
        f"\nTEST: loss={test_res['loss']:.4f} "
        f"acc={test_res['acc']:.4f} "
        f"macroF1(present)={test_res['macro_f1']:.4f}"
    )

    save_confusions(
        out_dir=cfg.out_dir,
        cm_full=test_res["cm_full"],
        label_to_id=label_to_id,
        labels_present=test_res["labels_present"],
        cm_present=test_res["cm_present"],
        prefix="test",
    )

    id_to_label = {int(v): k for k, v in label_to_id.items()}
    summary = {
        "best_val_f1_present": float(ckpt.get("best_val_f1_present", -1.0)),
        "test_loss": float(test_res["loss"]),
        "test_acc": float(test_res["acc"]),
        "test_macro_f1_present": float(test_res["macro_f1"]),
        "test_present_classes": int(len(test_res["labels_present"])),
        "labels_present_ids": test_res["labels_present"],
        "labels_present_names": [id_to_label[i] for i in test_res["labels_present"]],
    }
    with open(os.path.join(cfg.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved summary.json to", cfg.out_dir)


if __name__ == "__main__":
    import torch.multiprocessing as mp
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        pass
    main()

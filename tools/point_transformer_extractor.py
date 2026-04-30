#!/usr/bin/env python3
"""
Point Transformer descriptor extractor compatible with your triplet trainer.

- Uses point_transformer_pytorch.PointTransformerLayer
- Loads your checkpoint (state_dict) saved by the trainer
- Returns per-point descriptors for correspondence matching (mutual NN)

Expected checkpoint: torch.save(model.state_dict(), path)
where model is PTEncoder from your trainer (fc_in, blocks, fc_out).
"""

from __future__ import annotations
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PTEncoderLocal(nn.Module):
    """
    Same layer names as your training model, but returns per-point descriptors:
      (B, N, emb) instead of pooled (B, emb).
    """

    def __init__(self, emb=128, dim=32, depth=1, k=8):
        super().__init__()
        self.emb = int(emb)
        self.dim = int(dim)
        self.depth = int(depth)
        self.k = int(k)

        # Import here so we can fail gracefully in the node if not installed
        from point_transformer_pytorch import PointTransformerLayer

        self.fc_in = nn.Linear(3, self.dim)

        self.blocks = nn.ModuleList(
            [PointTransformerLayer(dim=self.dim, num_neighbors=self.k) for _ in range(self.depth)]
        )

        # IMPORTANT: same name as training so state_dict loads cleanly
        self.fc_out = nn.Linear(self.dim, self.emb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, N, 3)
        returns: (B, N, emb) normalized per point
        """
        h = self.fc_in(x)  # (B,N,dim)
        for blk in self.blocks:
            h = blk(h, x)   # (B,N,dim) with pos = x
        y = self.fc_out(h)         # (B,N,emb)
        y = F.normalize(y, dim=-1) # normalize per point
        return y


def _sample_points(xyz: np.ndarray, n: int, seed: int | None = None) -> np.ndarray:
    """
    Random sample with replacement if needed.
    Keeps it simple + fast (CPU-safe).
    """
    xyz = np.asarray(xyz, dtype=np.float32)
    if xyz.shape[0] == 0:
        return xyz

    rng = np.random.default_rng(seed)
    if xyz.shape[0] >= n:
        idx = rng.choice(xyz.shape[0], n, replace=False)
    else:
        idx = rng.choice(xyz.shape[0], n, replace=True)
    return xyz[idx]


class PointTransformerExtractor:
    """
    Loads PTEncoderLocal + checkpoint and provides:
      extract(xyz) -> (kp_xyz, desc)
    where:
      kp_xyz: (N,3) float64
      desc:   (N,emb) float64
    """

    def __init__(
        self,
        ckpt_path: str,
        device: str = "cuda",
        num_points: int = 1024,
        emb: int = 128,
        dim: int = 32,
        depth: int = 1,
        k: int = 8,
    ):
        if not ckpt_path or not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"PT checkpoint not found: {ckpt_path}")

        self.ckpt_path = ckpt_path
        self.num_points = int(num_points)

        want_cuda = (device == "cuda")
        use_cuda = want_cuda and torch.cuda.is_available()
        self.device = torch.device("cuda") if use_cuda else torch.device("cpu")

        self.net = PTEncoderLocal(emb=emb, dim=dim, depth=depth, k=k)
        self.net.to(self.device)
        self.net.eval()

        sd = torch.load(self.ckpt_path, map_location="cpu")
        missing, unexpected = self.net.load_state_dict(sd, strict=False)
        # strict=False because some PT libs include buffers / minor diffs sometimes
        print(f"[PT] load_state_dict strict=False missing={len(missing)} unexpected={len(unexpected)}")

    @torch.no_grad()
    def extract(self, xyz: np.ndarray, seed: int | None = None):
        """
        xyz: (M,3) float
        returns:
          kp_xyz: (N,3) float64
          desc:   (N,emb) float64
        """
        xyz = np.asarray(xyz, dtype=np.float32)
        if xyz.shape[0] < 50:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 1), dtype=np.float64)

        kp = _sample_points(xyz, self.num_points, seed=seed)  # (N,3)
        x = torch.from_numpy(kp[None, ...]).to(self.device)   # (1,N,3)
        y = self.net(x)[0]                                    # (N,emb)

        desc = y.detach().cpu().numpy().astype(np.float64)
        kp_xyz = kp.astype(np.float64)
        return kp_xyz, desc


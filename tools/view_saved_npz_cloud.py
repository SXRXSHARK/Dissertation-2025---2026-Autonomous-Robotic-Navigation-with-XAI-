#!/usr/bin/env python3
import sys
import numpy as np
import open3d as o3d

if len(sys.argv) < 2:
    print("Usage: python3 view_saved_npz_cloud.py <file.npz> [xyz_raw|xyz_sampled|xyz_norm]")
    sys.exit(1)

path = sys.argv[1]
key = sys.argv[2] if len(sys.argv) > 2 else "xyz_sampled"

data = np.load(path)

print("Available arrays:")
for k in data.files:
    print(" ", k, data[k].shape)

pts = data[key]

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts.astype(np.float64))

o3d.visualization.draw_geometries([pcd], window_name=f"{path} :: {key}")

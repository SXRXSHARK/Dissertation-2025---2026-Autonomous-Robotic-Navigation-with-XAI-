#!/usr/bin/env python3
import math
import numpy as np
import open3d as o3d

mesh_path = "/home/saras/slam_ws/src/drone_description/meshes/a380_wing_new.stl"
out_path = "/home/saras/slam_ws/tools/a380_wing_gazebo_world_ref.pcd"

# URDF mesh scale
scale = 0.001

# Gazebo spawn pose from launch file
tx, ty, tz = 0.0, 1.0, 1.5
roll, pitch, yaw = 1.57, 0.0, -1.57

mesh = o3d.io.read_triangle_mesh(mesh_path)
if mesh.is_empty():
    raise RuntimeError(f"Failed to load mesh: {mesh_path}")

mesh.compute_vertex_normals()
mesh.scale(scale, center=(0.0, 0.0, 0.0))

# rotation from RPY
Rx = np.array([
    [1, 0, 0],
    [0, math.cos(roll), -math.sin(roll)],
    [0, math.sin(roll),  math.cos(roll)],
], dtype=float)

Ry = np.array([
    [ math.cos(pitch), 0, math.sin(pitch)],
    [0, 1, 0],
    [-math.sin(pitch), 0, math.cos(pitch)],
], dtype=float)

Rz = np.array([
    [math.cos(yaw), -math.sin(yaw), 0],
    [math.sin(yaw),  math.cos(yaw), 0],
    [0, 0, 1],
], dtype=float)

R = Rz @ Ry @ Rx

T = np.eye(4)
T[:3, :3] = R
T[:3, 3] = [tx, ty, tz]

mesh.transform(T)

# sample mesh to point cloud
pcd = mesh.sample_points_poisson_disk(number_of_points=120000)
pcd = pcd.voxel_down_sample(0.03)

ok = o3d.io.write_point_cloud(out_path, pcd)
if not ok:
    raise RuntimeError(f"Failed to save {out_path}")

pts = np.asarray(pcd.points)
print("Saved:", out_path)
print("Points:", len(pts))
print("Bounds min:", pts.min(axis=0))
print("Bounds max:", pts.max(axis=0))

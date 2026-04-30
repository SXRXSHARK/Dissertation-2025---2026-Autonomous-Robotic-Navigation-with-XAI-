#!/usr/bin/env python3
import argparse
import open3d as o3d
import numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stl", required=True)
    ap.add_argument("--out", default="wing_cad.pcd")
    ap.add_argument("--scale", type=float, default=1.0, help="Scale STL -> meters (e.g. 0.001 if STL is mm)")
    ap.add_argument("--samples", type=int, default=800000)
    ap.add_argument("--voxel", type=float, default=0.02)
    args = ap.parse_args()

    mesh = o3d.io.read_triangle_mesh(args.stl)
    if mesh.is_empty():
        raise RuntimeError("STL loaded empty")

    mesh.compute_vertex_normals()

    # Apply scale about mesh center
    c = mesh.get_axis_aligned_bounding_box().get_center()
    mesh.scale(args.scale, center=c)

    # Sample and downsample
    pcd = mesh.sample_points_poisson_disk(number_of_points=args.samples)
    if args.voxel > 0:
        pcd = pcd.voxel_down_sample(args.voxel)
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=max(args.voxel*4,0.05), max_nn=30))

    o3d.io.write_point_cloud(args.out, pcd)
    print("Saved CAD point cloud:", args.out)
    bb = pcd.get_axis_aligned_bounding_box()
    print("CAD extent:", bb.get_extent(), "diag:", np.linalg.norm(bb.get_extent()))

if __name__ == "__main__":
    main()


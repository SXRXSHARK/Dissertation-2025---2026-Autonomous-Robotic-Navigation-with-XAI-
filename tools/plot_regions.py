#!/usr/bin/env python3
import json
import os
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ============================================================
# PATHS
# ============================================================
BASE_SCAN_DIR = "/home/saras/slam_ws/logs/eval_aligned"
CAD_PATH = "/home/saras/slam_ws/tools/a380_wing_gazebo_world_ref.pcd"
REGIONS_PATH = "/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json"
OUT_PATH = "/home/saras/slam_ws/tools/cad_scan_regions_3d_labelled_clean.png"

# ============================================================
# COLORS
# ============================================================
COLOR_SECTION = '#3498db'
COLOR_HOLE = '#e67e22'
COLOR_WING = '#7f8c8d'
COLOR_DIM = '#2c3e50'
COLOR_PCD = '#95a5a6'  # Grey for the CAD point cloud

PATH_COLORS = {
    -9.35: '#e74c3c',  # ROS2 Bag - 1st Hole
    -6.90: '#2ecc71',  # ROS2 Bag - 2nd Hole
    -4.15: '#9b59b6',  # ROS2 Bag - 3rd Hole
    -1.75: '#1abc9c'   # ROS2 Bag - 4th Hole
}

BAG_LABELS = {
    -9.35: 'ROS2 Bag - 1st Hole',
    -6.90: 'ROS2 Bag - 2nd Hole',
    -4.15: 'ROS2 Bag - 3rd Hole',
    -1.75: 'ROS2 Bag - 4th Hole'
}

BAG_FOLDERS = {
    -9.35: "wing_3d_scan_-_1st_Hole",
    -6.90: "wing_3d_scan_-_2nd_Hole",
    -4.15: "wing_3d_scan_-_3rd_Hole",
    -1.75: "wing_3d_scan_-_4th_Hole"
}

# ============================================================
# HELPERS
# ============================================================
def hex_to_rgb01(hex_color: str):
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def load_pcd_xyz(path: str, voxel_size: float = None, max_points: int = None):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing file: {path}")

    pcd = o3d.io.read_point_cloud(path)

    if voxel_size is not None and voxel_size > 0:
        pcd = pcd.voxel_down_sample(voxel_size)

    pts = np.asarray(pcd.points, dtype=np.float64)

    if pts.shape[0] == 0:
        raise RuntimeError(f"Point cloud is empty: {path}")

    if max_points is not None and pts.shape[0] > max_points:
        idx = np.random.choice(pts.shape[0], max_points, replace=False)
        pts = pts[idx]

    return pts

def get_region_bounds(region):
    return (
        region["x_min"], region["x_max"],
        region["y_min"], region["y_max"],
        region["z_min"], region["z_max"]
    )

def draw_bbox(ax, bounds, color, lw=1.2, alpha=0.95):
    xmin, xmax, ymin, ymax, zmin, zmax = bounds

    corners = np.array([
        [xmin, ymin, zmin],
        [xmax, ymin, zmin],
        [xmax, ymax, zmin],
        [xmin, ymax, zmin],
        [xmin, ymin, zmax],
        [xmax, ymin, zmax],
        [xmax, ymax, zmax],
        [xmin, ymax, zmax],
    ], dtype=np.float64)

    edges = [
        (0,1), (1,2), (2,3), (3,0),
        (4,5), (5,6), (6,7), (7,4),
        (0,4), (1,5), (2,6), (3,7)
    ]

    for i, j in edges:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color=color, linewidth=lw, alpha=alpha
        )

def print_bounds(name, pts):
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    print(f"{name}:")
    print(f"  min = {mn}")
    print(f"  max = {mx}")

def compute_scene_bounds(cad_pts, scan_paths, regions):
    mins = [cad_pts.min(axis=0)]
    maxs = [cad_pts.max(axis=0)]

    for pts in scan_paths.values():
        mins.append(pts.min(axis=0))
        maxs.append(pts.max(axis=0))

    region_mins = []
    region_maxs = []
    for region in regions:
        xmin, xmax, ymin, ymax, zmin, zmax = get_region_bounds(region)
        region_mins.append([xmin, ymin, zmin])
        region_maxs.append([xmax, ymax, zmax])

    if region_mins:
        mins.append(np.min(np.array(region_mins), axis=0))
        maxs.append(np.max(np.array(region_maxs), axis=0))

    scene_min = np.min(np.vstack(mins), axis=0)
    scene_max = np.max(np.vstack(maxs), axis=0)
    return scene_min, scene_max

# ============================================================
# LOAD DATA
# ============================================================
cad_pts = load_pcd_xyz(
    CAD_PATH,
    voxel_size=0.05,
    max_points=120000
)

scan_paths = {}
for y_key, folder in BAG_FOLDERS.items():
    scan_path = os.path.join(BASE_SCAN_DIR, folder, "aligned_merged_scan_table3_final.pcd")
    scan_paths[y_key] = load_pcd_xyz(
        scan_path,
        voxel_size=0.03,
        max_points=60000
    )

with open(REGIONS_PATH, "r") as f:
    region_data = json.load(f)

regions = region_data["regions"] if "regions" in region_data else region_data

# Optional debug
print_bounds("CAD reference model", cad_pts)
for y_key, pts in scan_paths.items():
    print_bounds(BAG_LABELS[y_key], pts)

scene_min, scene_max = compute_scene_bounds(cad_pts, scan_paths, regions)
x_min, y_min, z_min = scene_min
x_max, y_max, z_max = scene_max

print("Scene bounds:")
print("  min =", scene_min)
print("  max =", scene_max)

# ============================================================
# PLOT
# ============================================================
fig = plt.figure(figsize=(14, 11))
ax = fig.add_subplot(111, projection='3d')

# CAD point cloud
cad_rgb = hex_to_rgb01(COLOR_PCD)
ax.scatter(
    cad_pts[:, 0], cad_pts[:, 1], cad_pts[:, 2],
    s=0.6, c=[cad_rgb], alpha=0.16, depthshade=False
)

# 4 aligned scan paths
for y_key, pts in scan_paths.items():
    rgb = hex_to_rgb01(PATH_COLORS[y_key])
    ax.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        s=1.4, c=[rgb], alpha=0.90, depthshade=False
    )

# Region boxes
for region in regions:
    name = str(region.get("name", "")).lower()
    bounds = get_region_bounds(region)

    if "section" in name:
        color = COLOR_SECTION
        lw = 1.5
    else:
        color = COLOR_HOLE
        lw = 1.2

    draw_bbox(ax, bounds, color=hex_to_rgb01(color), lw=lw, alpha=0.95)

# ============================================================
# STYLING
# ============================================================
ax.set_title(
    "3D Overlay View: CAD Reference + Aligned Scan Paths + Region Boxes",
    fontsize=20, fontweight='bold', pad=20
)

ax.set_xlabel("X (m)", fontsize=15, fontweight='bold', labelpad=14)
ax.set_ylabel("Y (m)", fontsize=15, fontweight='bold', labelpad=14)
ax.set_zlabel("Z (m)", fontsize=15, fontweight='bold', labelpad=14)

# ------------------------------------------------------------
# IMPORTANT:
# Use explicit limits + box aspect, NOT set_axes_equal()
# This preserves the same frame/orientation impression as your
# working wireframe figure.
# ------------------------------------------------------------
pad_x = 1.0
pad_y = 1.0
pad_z = 0.6

ax.set_xlim(x_min - pad_x, x_max + pad_x)
ax.set_ylim(y_min - pad_y, y_max + pad_y)
ax.set_zlim(z_min - pad_z, z_max + pad_z)

x_range = (x_max - x_min) + 2 * pad_x
y_range = (y_max - y_min) + 2 * pad_y
z_range = (z_max - z_min) + 2 * pad_z

ax.set_box_aspect((x_range, y_range, max(z_range, 7.0)))

# Match your working compact wireframe view
ax.view_init(elev=22, azim=-50)

ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)

# Notes box
notes = (
    "Figure notes:\n"
    "• Grey point cloud: CAD reference model\n"
    "• Red/green/purple/teal: aligned merged scan paths\n"
    "• Orange boxes: labelled hole regions\n"
    "• Blue boxes: labelled section regions"
)
fig.text(
    0.05, 0.93, notes,
    fontsize=13,
    va='top',
    bbox=dict(boxstyle="round,pad=0.45", facecolor='white', edgecolor='black', alpha=0.92)
)

# Legend
legend_handles = [
    Line2D([0], [0], marker='o', color='w', label='CAD reference model',
           markerfacecolor=COLOR_PCD, markeredgecolor=COLOR_PCD, markersize=11),
    Line2D([0], [0], marker='o', color='w', label=BAG_LABELS[-9.35],
           markerfacecolor=PATH_COLORS[-9.35], markeredgecolor=PATH_COLORS[-9.35], markersize=11),
    Line2D([0], [0], marker='o', color='w', label=BAG_LABELS[-6.90],
           markerfacecolor=PATH_COLORS[-6.90], markeredgecolor=PATH_COLORS[-6.90], markersize=11),
    Line2D([0], [0], marker='o', color='w', label=BAG_LABELS[-4.15],
           markerfacecolor=PATH_COLORS[-4.15], markeredgecolor=PATH_COLORS[-4.15], markersize=11),
    Line2D([0], [0], marker='o', color='w', label=BAG_LABELS[-1.75],
           markerfacecolor=PATH_COLORS[-1.75], markeredgecolor=PATH_COLORS[-1.75], markersize=11),
    Line2D([0], [0], color=COLOR_HOLE, lw=3, label='Labelled hole regions'),
    Line2D([0], [0], color=COLOR_SECTION, lw=3, label='Labelled section regions'),
]

ax.legend(
    handles=legend_handles,
    loc='lower center',
    bbox_to_anchor=(0.5, -0.10),
    ncol=3,
    frameon=True,
    fontsize=12
)

plt.tight_layout()
plt.savefig(OUT_PATH, dpi=300, bbox_inches='tight')
plt.show()

print(f"Saved figure to: {OUT_PATH}")

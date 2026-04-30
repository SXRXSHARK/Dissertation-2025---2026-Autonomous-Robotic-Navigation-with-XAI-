import json
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Rectangle, Circle, Patch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import open3d as o3d

# ============================================================
# CONFIGURATION
# ============================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
JSON_FILE = os.path.join(SCRIPT_DIR, "Wing_380_Final2_gazebo_world_v1.json")
CAD_PATH = os.path.join(SCRIPT_DIR, "a380_wing_gazebo_world_ref.pcd")

# ============================================================
# READABILITY / EXPORT SETTINGS
# ============================================================
FIGSIZE = (28, 20)
SAVE_DPI = 500

LINE_WING = 3.0
LINE_SECTION = 2.2
LINE_HOLE = 2.2
LINE_PATH = 2.8
LINE_DIM = 1.8

TOP_SCATTER_SIZE = 90
SIDE_SCATTER_SIZE = 180
THREED_START_SCATTER = 130
THREED_SECTION_SCATTER = 70
THREED_HOLE_SCATTER = 110
PCD_SCATTER_SIZE = 1.1

# Base Colors
COLOR_SECTION = "#5dade2"
COLOR_HOLE = "#e67e22"
COLOR_WING = "#7f8c8d"
COLOR_DIM = "#34495e"
COLOR_PCD = "#b2bec3"

PATH_COLORS = {
    -9.35: "#e74c3c",
    -6.90: "#2ecc71",
    -4.15: "#9b59b6",
    -1.75: "#1abc9c",
}

BAG_LABELS = {
    -9.35: "ROS2 Bag - 1st Hole",
    -6.90: "ROS2 Bag - 2nd Hole",
    -4.15: "ROS2 Bag - 3rd Hole",
    -1.75: "ROS2 Bag - 4th Hole",
}

FLIGHT_PATHS = {
    -9.35: [17, 13, 9, 5, 1],
    -6.90: [18, 14, 10, 6, 2],
    -4.15: [19, 15, 11, 7, 3],
    -1.75: [20, 16, 12, 8, 4],
}

DRONE_Z_HEIGHT = 4.0

# ============================================================
# FONT SIZES
# ============================================================
TITLE_FS = 22
AXIS_LABEL_FS = 18
TICK_FS = 12

SECTION_LABEL_FS = 16
HOLE_LABEL_FS = 14
DIM_FS = 11
SIDE_HOLE_FS = 14
LEGEND_FS = 11
BAG_LABEL_FS = 12
NOTE_FS = 10
THREED_LABEL_FS = 15

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "font.size": 11,
    "axes.titlesize": TITLE_FS,
    "axes.labelsize": AXIS_LABEL_FS,
    "xtick.labelsize": TICK_FS,
    "ytick.labelsize": TICK_FS,
    "legend.fontsize": LEGEND_FS,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 1.2,
    "grid.linewidth": 0.8,
})

# ============================================================
# READ JSON DATA
# ============================================================
try:
    with open(JSON_FILE, "r", encoding="utf-8") as f:
        json_data = json.load(f)

    regions = json_data.get("regions", []) if isinstance(json_data, dict) else json_data

except FileNotFoundError:
    print(f"ERROR: File '{JSON_FILE}' not found. Ensure it is in the same directory.")
    sys.exit(1)

except json.JSONDecodeError as e:
    print(f"ERROR: Could not parse JSON file: {e}")
    sys.exit(1)

parsed_regions = []
for r in regions:
    label = r.get("name", r.get("label", "Unknown"))
    if all(k in r for k in ["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]):
        parsed_regions.append({
            "label": label,
            "x": (r["x_min"], r["x_max"]),
            "y": (r["y_min"], r["y_max"]),
            "z": (r["z_min"], r["z_max"])
        })

if not parsed_regions:
    print("ERROR: No valid regions found in JSON.")
    sys.exit(1)

holes = [r for r in parsed_regions if "Hole" in r["label"]]
sections = [r for r in parsed_regions if "Section" in r["label"]]

section_centers_x = [(s["x"][0] + s["x"][1]) / 2.0 for s in sections]

global_x_min = min(r["x"][0] for r in parsed_regions)
global_x_max = max(r["x"][1] for r in parsed_regions)
global_y_min = min(r["y"][0] for r in parsed_regions)
global_y_max = max(r["y"][1] for r in parsed_regions)
global_z_min = min(r["z"][0] for r in parsed_regions)
global_z_max = max(r["z"][1] for r in parsed_regions)

WING_LENGTH = global_x_max - global_x_min
WING_WIDTH = global_y_max - global_y_min

# ============================================================
# READ & DOWNSAMPLE POINT CLOUD
# ============================================================
pcd_points = None
if os.path.exists(CAD_PATH):
    print(f"Loading CAD model from {CAD_PATH}...")
    pcd = o3d.io.read_point_cloud(CAD_PATH)

    if pcd.is_empty():
        print("WARNING: CAD point cloud is empty. Plotting without point cloud.")
    else:
        downpcd = pcd.voxel_down_sample(voxel_size=0.22)
        pcd_points = np.asarray(downpcd.points)
        print(f"Downsampled PCD to {len(pcd_points)} points.")
else:
    print(f"WARNING: CAD file not found at {CAD_PATH}. Plotting without point cloud.")

# ============================================================
# HELPERS
# ============================================================
TEXT_BBOX = dict(
    facecolor="white",
    edgecolor="none",
    alpha=0.88,
    boxstyle="round,pad=0.16"
)

TOP_LABEL_BBOX = dict(
    facecolor="white",
    edgecolor="none",
    alpha=0.88,
    boxstyle="round,pad=0.12"
)

def add_readable_text(ax, x, y, text, fontsize, color,
                      ha="center", va="center",
                      bbox=None, rotation=0, zorder=10, fontweight="bold"):
    txt = ax.text(
        x, y, text,
        ha=ha, va=va,
        fontsize=fontsize,
        color=color,
        fontweight=fontweight,
        bbox=bbox,
        rotation=rotation,
        zorder=zorder
    )
    txt.set_path_effects([pe.withStroke(linewidth=3, foreground="white")])
    return txt

def dim_h(ax, x0, x1, y, text, color=COLOR_DIM, offset=0.14, fs=DIM_FS):
    ax.annotate(
        "",
        xy=(x0, y), xytext=(x1, y),
        arrowprops=dict(arrowstyle="<|-|>", color=color, lw=LINE_DIM, mutation_scale=10)
    )
    txt = ax.text(
        (x0 + x1) / 2, y + offset, text,
        ha="center", va="bottom",
        fontsize=fs, color=color, fontweight="bold",
        bbox=TOP_LABEL_BBOX, zorder=20
    )
    txt.set_path_effects([pe.withStroke(linewidth=3, foreground="white")])

def dim_v(ax, x, y0, y1, text, color=COLOR_DIM, offset=0.12, align="right", fs=DIM_FS):
    ax.annotate(
        "",
        xy=(x, y0), xytext=(x, y1),
        arrowprops=dict(arrowstyle="<|-|>", color=color, lw=LINE_DIM, mutation_scale=10)
    )
    x_pos = x - offset if align == "right" else x + offset
    txt = ax.text(
        x_pos, (y0 + y1) / 2, text,
        ha=align, va="center",
        fontsize=fs, color=color, fontweight="bold",
        rotation=90, bbox=TOP_LABEL_BBOX, zorder=20
    )
    txt.set_path_effects([pe.withStroke(linewidth=3, foreground="white")])

def plot_3d_circle(ax, x, y, z, radius, color, lw=2.0):
    t = np.linspace(0, 2 * np.pi, 120)
    yc = y + radius * np.cos(t)
    zc = z + radius * np.sin(t)
    xc = np.full_like(yc, x)
    ax.plot(xc, yc, zc, color=color, lw=lw)

def get_hole_by_id(hole_id):
    return next((h for h in holes if h["label"] == f"Hole_{hole_id}"), None)

# ============================================================
# LEGEND HANDLES
# ============================================================
path_legend_handles = [
    plt.Line2D([0], [0], color=PATH_COLORS[-9.35], marker='o', linestyle='--', lw=2.4, markersize=6, label=BAG_LABELS[-9.35]),
    plt.Line2D([0], [0], color=PATH_COLORS[-6.90], marker='o', linestyle='--', lw=2.4, markersize=6, label=BAG_LABELS[-6.90]),
    plt.Line2D([0], [0], color=PATH_COLORS[-4.15], marker='o', linestyle='--', lw=2.4, markersize=6, label=BAG_LABELS[-4.15]),
    plt.Line2D([0], [0], color=PATH_COLORS[-1.75], marker='o', linestyle='--', lw=2.4, markersize=6, label=BAG_LABELS[-1.75]),
]

base_legend_handles = [
    Patch(facecolor=COLOR_SECTION, alpha=0.25, edgecolor=COLOR_SECTION, lw=1.4, label="Inspection Section (Floor Base)"),
    Patch(facecolor='white', edgecolor=COLOR_HOLE, lw=1.4, label="Inspection Target Region")
]

# ============================================================
# FIGURE LAYOUT
# ============================================================
fig = plt.figure(figsize=FIGSIZE)

try:
    fig.canvas.manager.set_window_title("Wing Region Views")
except Exception:
    pass

# Right-bottom cell made bigger to let 3D fill space more
gs = fig.add_gridspec(
    2, 2,
    width_ratios=[1.0, 1.35],
    height_ratios=[0.85, 1.15],
    hspace=0.42,
    wspace=0.16
)

ax1 = fig.add_subplot(gs[:, 0])
ax2 = fig.add_subplot(gs[0, 1])
ax3 = fig.add_subplot(gs[1, 1], projection='3d')

# ============================================================
# PANEL 1: TOP VIEW
# ============================================================
ax1.set_title("TOP VIEW\n(ROS2 Bag Paths & Sections)", fontsize=TITLE_FS, pad=14, fontweight='bold')

ax1.add_patch(Rectangle(
    (global_y_min, global_x_min),
    WING_WIDTH, WING_LENGTH,
    fill=False, color=COLOR_WING, lw=LINE_WING, zorder=1
))

# Section fill areas + labels
for s in sections:
    w = s["y"][1] - s["y"][0]
    l = s["x"][1] - s["x"][0]

    ax1.add_patch(Rectangle(
        (s["y"][0], s["x"][0]), w, l,
        color=COLOR_SECTION, alpha=0.18, ec=COLOR_SECTION, lw=LINE_SECTION, zorder=2
    ))

    s_num = s["label"].split("_")[1]
    sec_x = (s["y"][0] + s["y"][1]) / 2
    sec_y = (s["x"][0] + s["x"][1]) / 2

    add_readable_text(
        ax1,
        sec_x,
        sec_y,
        f"SECTION {s_num}",
        fontsize=SECTION_LABEL_FS,
        color="#2e86de",
        bbox=TOP_LABEL_BBOX,
        zorder=8
    )

# Hole rectangles + labels
first_col_ids = {"17", "13", "9", "5", "1"}
bottom_row_ids = {"17", "18", "19", "20"}

for h in holes:
    hid = h["label"].split("_")[1]
    w = h["y"][1] - h["y"][0]
    l = h["x"][1] - h["x"][0]

    ax1.add_patch(Rectangle(
        (h["y"][0], h["x"][0]), w, l,
        fill=True, facecolor='white', edgecolor=COLOR_HOLE, lw=LINE_HOLE, zorder=4
    ))

    hole_x = (h["y"][0] + h["y"][1]) / 2
    hole_y = (h["x"][0] + h["x"][1]) / 2

    add_readable_text(
        ax1,
        hole_x,
        hole_y,
        f"H{hid}",
        fontsize=HOLE_LABEL_FS,
        color=COLOR_HOLE,
        bbox=TOP_LABEL_BBOX,
        zorder=9
    )

    # Only selected dimensions to avoid clutter
    if hid in first_col_ids:
        dim_v(
            ax1,
            h["y"][1] + 0.16,
            h["x"][0], h["x"][1],
            f"L = {l:.2f}m",
            color=COLOR_HOLE, align='left', offset=0.05, fs=10
        )

    if hid in bottom_row_ids:
        dim_h(
            ax1,
            h["y"][0], h["y"][1],
            h["x"][1] + 0.65,
            f"W = {w:.2f}m",
            color=COLOR_HOLE, offset=0.08, fs=10
        )

# Flight paths
drone_start_x = global_x_max + 1.0
for y_pos, path_holes in FLIGHT_PATHS.items():
    color = PATH_COLORS[y_pos]

    ax1.plot(
        [y_pos, y_pos],
        [global_x_min - 1.4, global_x_max + 1.5],
        color=color, linestyle='--', lw=LINE_PATH, alpha=0.38, zorder=3
    )

    x_dots = [drone_start_x] + section_centers_x
    for hid in path_holes:
        h_data = get_hole_by_id(hid)
        if h_data:
            x_dots.append((h_data["x"][0] + h_data["x"][1]) / 2.0)

    ax1.scatter(
        [y_pos] * len(x_dots), x_dots,
        color=color, s=TOP_SCATTER_SIZE, zorder=5,
        edgecolors='black', linewidths=0.6, alpha=0.78
    )

# Global dimensions
dim_h(
    ax1, global_y_min, global_y_max, global_x_min - 1.25,
    f"Total Wing Width = {WING_WIDTH:.2f} m",
    color=COLOR_DIM, fs=12
)

dim_v(
    ax1, global_y_min - 1.2, global_x_min, global_x_max,
    f"Total Corridor Length = {WING_LENGTH:.2f} m",
    color=COLOR_DIM, fs=12
)

# Right-side section lengths only
for s in sections:
    l = s["x"][1] - s["x"][0]
    dim_v(
        ax1, global_y_max + 0.75, s["x"][0], s["x"][1],
        f"Length = {l:.2f}m",
        color="#3498db", align='left', offset=0.10, fs=10
    )

ax1.set_xlabel("True Y Coordinate (Width) [m]", fontsize=AXIS_LABEL_FS, fontweight='bold')
ax1.set_ylabel("True X Coordinate (Length) [m]", fontsize=AXIS_LABEL_FS, fontweight='bold')
ax1.tick_params(axis='both', labelsize=TICK_FS)
ax1.grid(True, linestyle='--', alpha=0.35)
ax1.set_aspect('equal')
ax1.set_xlim(global_y_min - 2.7, global_y_max + 3.0)
ax1.set_ylim(global_x_max + 2.1, global_x_min - 2.4)

# ============================================================
# PANEL 2: SIDE VIEW
# ============================================================
ax2.set_title(
    "SIDE VIEW: ENTRY REGIONS\n(Looking down the 4 ROS2 Bag Corridors)",
    fontsize=TITLE_FS, pad=14, fontweight='bold'
)

ax2.axhline(global_z_min, color=COLOR_WING, lw=2.2, label="Structural Base")
ax2.text(
    -0.2, global_z_min - 0.18,
    f"Structural Base (Z = {global_z_min:.2f}m)",
    color=COLOR_WING, fontweight='bold', ha='right', va='top', fontsize=11
)

entry_holes = [h for h in holes if h["label"].split("_")[1] in ["17", "18", "19", "20"]]
entry_holes_sorted = sorted(entry_holes, key=lambda h: (h["y"][0] + h["y"][1]) / 2.0)

# Draw entry holes
for idx, h in enumerate(entry_holes_sorted):
    hid = h["label"].split("_")[1]
    y_center = (h["y"][0] + h["y"][1]) / 2.0
    z_center = (h["z"][0] + h["z"][1]) / 2.0
    diameter = h["y"][1] - h["y"][0]
    radius = diameter / 2.0

    ax2.add_patch(Circle(
        (y_center, z_center), radius,
        fill=False, edgecolor=COLOR_HOLE, lw=1.8
    ))

    add_readable_text(
        ax2,
        y_center,
        z_center + 0.18,
        f"Hole {hid}",
        fontsize=SIDE_HOLE_FS,
        color=COLOR_HOLE,
        bbox=TOP_LABEL_BBOX
    )

    dim_h(
        ax2,
        y_center - radius, y_center + radius, z_center - radius - 0.38,
        f"Dia = {diameter:.2f}m", color=COLOR_HOLE, offset=0.05, fs=10
    )

# Hole spacing labels
for i in range(len(entry_holes_sorted) - 1):
    y1 = (entry_holes_sorted[i]["y"][0] + entry_holes_sorted[i]["y"][1]) / 2.0
    y2 = (entry_holes_sorted[i + 1]["y"][0] + entry_holes_sorted[i + 1]["y"][1]) / 2.0
    dim_h(
        ax2, y1, y2, global_z_max + 1.1,
        f"Spacing = {abs(y2 - y1):.2f}m",
        color=COLOR_DIM, fs=10
    )

SIDE_BAG_LABELS = {
    -9.35: "ROS2 Bag 1",
    -6.90: "ROS2 Bag 2",
    -4.15: "ROS2 Bag 3",
    -1.75: "ROS2 Bag 4"
}

# Put bag labels below the hole row with plenty of spacing
bag_label_y = global_z_min - 1.30

for y_pos in FLIGHT_PATHS.keys():
    color = PATH_COLORS[y_pos]

    ax2.scatter(
        y_pos, DRONE_Z_HEIGHT,
        color=color, s=SIDE_SCATTER_SIZE, zorder=5,
        edgecolors='black', linewidths=0.7
    )

    ax2.plot(
        [y_pos, y_pos], [global_z_min, DRONE_Z_HEIGHT],
        color=color, linestyle=':', alpha=0.65, lw=1.8
    )

    add_readable_text(
        ax2,
        y_pos,
        bag_label_y,
        SIDE_BAG_LABELS[y_pos],
        fontsize=BAG_LABEL_FS,
        color=color,
        bbox=TOP_LABEL_BBOX,
        va='top'
    )

dim_v(
    ax2, min(FLIGHT_PATHS.keys()) - 1.1, global_z_min, DRONE_Z_HEIGHT,
    f"Flight Height = {DRONE_Z_HEIGHT - global_z_min:.2f} m",
    color=COLOR_DIM, fs=10
)

ax2.set_xlabel("True Y Coordinate (Width) [m]", fontsize=AXIS_LABEL_FS, fontweight='bold')
ax2.set_ylabel("True Z Coordinate (Height) [m]", fontsize=AXIS_LABEL_FS, fontweight='bold')
ax2.tick_params(axis='both', labelsize=TICK_FS)
ax2.grid(True, linestyle='--', alpha=0.35)
ax2.set_aspect('equal')
ax2.set_xlim(min(FLIGHT_PATHS.keys()) - 2.3, max(FLIGHT_PATHS.keys()) + 2.2)
ax2.set_ylim(global_z_min - 1.65, global_z_max + 1.95)

# ============================================================
# PANEL 3: 3D VIEW
# ============================================================
ax3.set_title(
    "3D PERSPECTIVE\n(Continuous ROS2 Bag Corridors with CAD Overlay)",
    fontsize=TITLE_FS, pad=12, fontweight='bold'
)

if pcd_points is not None:
    ax3.scatter(
        pcd_points[:, 0], pcd_points[:, 1], pcd_points[:, 2],
        s=PCD_SCATTER_SIZE, color=COLOR_PCD, alpha=0.16, zorder=0
    )

# Wing reference edges
ax3.plot(
    [global_x_min, global_x_max], [global_y_min, global_y_min], [global_z_min, global_z_min],
    color=COLOR_WING, lw=LINE_WING
)
ax3.plot(
    [global_x_max, global_x_max], [global_y_min, global_y_max], [global_z_min, global_z_min],
    color=COLOR_WING, lw=LINE_WING
)

# Sections
for s in sections:
    xx, yy = np.meshgrid([s["x"][0], s["x"][1]], [s["y"][0], s["y"][1]])
    zz = np.full_like(xx, global_z_min)
    ax3.plot_surface(
        xx, yy, zz,
        color=COLOR_SECTION, alpha=0.10, edgecolor=COLOR_SECTION, lw=0.4
    )

# Holes
for h in holes:
    x_center = (h["x"][0] + h["x"][1]) / 2.0
    y_center = (h["y"][0] + h["y"][1]) / 2.0
    z_center = (h["z"][0] + h["z"][1]) / 2.0
    radius = (h["y"][1] - h["y"][0]) / 2.0

    plot_3d_circle(ax3, x_center, y_center, z_center, radius, COLOR_HOLE, lw=1.6)

    ax3.plot(
        [x_center, x_center], [y_center, y_center], [global_z_min, z_center],
        color=COLOR_HOLE, alpha=0.14, linestyle='--', lw=1.0
    )

# Flight paths and markers
drone_start_x = global_x_max + 1.0
for y_pos, path_holes in FLIGHT_PATHS.items():
    color = PATH_COLORS[y_pos]

    ax3.plot(
        [drone_start_x, global_x_min - 1.0], [y_pos, y_pos], [DRONE_Z_HEIGHT, DRONE_Z_HEIGHT],
        color=color, lw=2.2, alpha=0.82, linestyle='--'
    )

    ax3.scatter(
        drone_start_x, y_pos, DRONE_Z_HEIGHT,
        color=color, s=THREED_START_SCATTER, zorder=10, edgecolors='black', linewidths=0.6
    )

    for sx in section_centers_x:
        ax3.scatter(
            sx, y_pos, DRONE_Z_HEIGHT,
            color=color, s=THREED_SECTION_SCATTER, zorder=10
        )

    for hid in path_holes:
        h_data = get_hole_by_id(hid)
        if h_data:
            x_center = (h_data["x"][0] + h_data["x"][1]) / 2.0
            ax3.scatter(
                x_center, y_pos, DRONE_Z_HEIGHT,
                color=color, s=THREED_HOLE_SCATTER, zorder=10, edgecolors='black', linewidths=0.5
            )

ax3.set_xlabel("Length X (m)", fontsize=THREED_LABEL_FS, fontweight='bold', labelpad=8)
ax3.set_ylabel("Width Y (m)", fontsize=THREED_LABEL_FS, fontweight='bold', labelpad=8)
ax3.set_zlabel("Height Z (m)", fontsize=THREED_LABEL_FS, fontweight='bold', labelpad=8)

ax3.tick_params(axis='both', labelsize=11)
ax3.tick_params(axis='z', labelsize=11)

# Bigger 3D feel: larger box aspect + zoom if supported
try:
    ax3.set_box_aspect((WING_LENGTH, WING_WIDTH, 8.2), zoom=1.45)
except TypeError:
    ax3.set_box_aspect((WING_LENGTH, WING_WIDTH, 8.2))

ax3.view_init(elev=22, azim=28)
ax3.set_zlim(0, global_z_max + 1.8)

# Tighten visible limits so model occupies more space
ax3.set_xlim(global_x_max + 0.6, global_x_min - 1.3)
ax3.set_ylim(global_y_min - 1.2, global_y_max + 0.8)

# Light panes/grid
ax3.xaxis.pane.set_alpha(0.06)
ax3.yaxis.pane.set_alpha(0.06)
ax3.zaxis.pane.set_alpha(0.06)

# Optional extra zoom for some Matplotlib versions
if hasattr(ax3, "dist"):
    ax3.dist = 7.5

# Slightly enlarge the 3D axes inside its grid cell
pos = ax3.get_position()
ax3.set_position([
    pos.x0 - 0.01,
    pos.y0 - 0.015,
    pos.width + 0.045,
    pos.height + 0.06
])

# ============================================================
# LEGEND + SAVE
# ============================================================
legend_handles = base_legend_handles + path_legend_handles
if pcd_points is not None:
    legend_handles.append(
        plt.Line2D(
            [0], [0], color=COLOR_PCD, marker='o', linestyle='',
            markersize=6, alpha=0.8, label='CAD Point Cloud Reference'
        )
    )

fig.legend(
    handles=legend_handles,
    loc='lower center',
    ncol=4,
    frameon=True,
    bbox_to_anchor=(0.5, 0.022),
    fontsize=LEGEND_FS
)

fig.subplots_adjust(left=0.055, right=0.985, top=0.95, bottom=0.11)

combined_png_path = os.path.join(SCRIPT_DIR, "regions_combined_views_fixed.png")
combined_pdf_path = os.path.join(SCRIPT_DIR, "regions_combined_views_fixed.pdf")

fig.savefig(combined_png_path, dpi=SAVE_DPI, bbox_inches="tight", pad_inches=0.25)
fig.savefig(combined_pdf_path, bbox_inches="tight", pad_inches=0.25)

print(f"Saved PNG: {combined_png_path}")
print(f"Saved PDF: {combined_pdf_path}")

plt.show()

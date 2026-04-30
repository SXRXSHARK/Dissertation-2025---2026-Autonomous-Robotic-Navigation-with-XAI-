#!/usr/bin/env python3
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

# ============================================================
# CAD-FRAME wing layout / region generator
#
# Uses CAD frame:
#   x = wing width
#   y = thin thickness direction
#   z = wing length
#
# Based on:
#   CAD bounds approximately:
#     x: -6.737 to  8.377   (~15.11 m)
#     y: -2.380 to  2.378   (thin direction)
#     z: -14.618 to 15.263  (~29.88 m)
#
# Goal:
#   Make region JSON align with a380_centered_final_meters.pcd
# ============================================================

OUT_JSON = "Wing_380_Final2_regions_final_cadframe.json"

# -----------------------------
# Dimensions (meters)
# -----------------------------
WING_WIDTH = 15.11438
SECTION_LENGTH = 5.0

ROW_LENGTHS = {
    1: 5.00000,   # holes 1-4
    2: 1.00000,   # holes 5-8
    3: 1.00000,   # holes 9-12
    4: 1.00000,   # holes 13-16
    5: 1.88089,   # holes 17-20
}

HOLE_WIDTHS = {
    1: 1.6,  2: 1.7,  3: 1.8,  4: 1.9,
    5: 1.6,  6: 1.7,  7: 1.8,  8: 1.9,
    9: 1.6, 10: 1.7, 11: 1.8, 12: 1.9,
    13: 1.6, 14: 1.7, 15: 1.8, 16: 1.9,
    17: 1.6, 18: 1.7, 19: 1.8, 20: 1.9,
}

# -----------------------------
# CAD frame placement
# -----------------------------
# From your bounds check:
#   CAD x span ~ 15.11 m  -> width axis
#   CAD z span ~ 29.88 m  -> length axis
#
# Keep x centered at 0 using known width.
x_left = -WING_WIDTH / 2.0
x_right = WING_WIDTH / 2.0

# Thin slab around CAD y center.
# Start with a debug-friendly thickness.
y_center = 0.0
y_half_thickness = 0.25

# Total wing length from your design
TOTAL_LENGTH = (
    ROW_LENGTHS[1] + SECTION_LENGTH +
    ROW_LENGTHS[2] + SECTION_LENGTH +
    ROW_LENGTHS[3] + SECTION_LENGTH +
    ROW_LENGTHS[4] + SECTION_LENGTH +
    ROW_LENGTHS[5]
)  # 29.88089

# Center the whole layout around z = 0 to match centered CAD
z0 = -TOTAL_LENGTH / 2.0

# -----------------------------
# Hole centres across width (x)
# -----------------------------
# Hole_4 centre = 2550 mm from left edge
hole4_cx = x_left + 2.55
hole3_cx = hole4_cx + 2.55
hole2_cx = hole3_cx + 2.55
hole1_cx = hole2_cx + 2.55

col_centres_x = [hole4_cx, hole3_cx, hole2_cx, hole1_cx]

print("x_left =", x_left)
print("x_right =", x_right)
print("Hole centres x =", col_centres_x)
print("Hole_1 from right =", x_right - hole1_cx, "(expected 4.91438 m)")

# -----------------------------
# Stack rows/sections along z
# -----------------------------
row1_zmin = z0
row1_zmax = row1_zmin + ROW_LENGTHS[1]

sec1_zmin = row1_zmax
sec1_zmax = sec1_zmin + SECTION_LENGTH

row2_zmin = sec1_zmax
row2_zmax = row2_zmin + ROW_LENGTHS[2]

sec2_zmin = row2_zmax
sec2_zmax = sec2_zmin + SECTION_LENGTH

row3_zmin = sec2_zmax
row3_zmax = row3_zmin + ROW_LENGTHS[3]

sec3_zmin = row3_zmax
sec3_zmax = sec3_zmin + SECTION_LENGTH

row4_zmin = sec3_zmax
row4_zmax = row4_zmin + ROW_LENGTHS[4]

sec4_zmin = row4_zmax
sec4_zmax = sec4_zmin + SECTION_LENGTH

row5_zmin = sec4_zmax
row5_zmax = row5_zmin + ROW_LENGTHS[5]

row_z_ranges = {
    1: (row1_zmin, row1_zmax),
    2: (row2_zmin, row2_zmax),
    3: (row3_zmin, row3_zmax),
    4: (row4_zmin, row4_zmax),
    5: (row5_zmin, row5_zmax),
}

section_z_ranges = {
    1: (sec1_zmin, sec1_zmax),
    2: (sec2_zmin, sec2_zmax),
    3: (sec3_zmin, sec3_zmax),
    4: (sec4_zmin, sec4_zmax),
}

rows_to_holes = {
    1: [4, 3, 2, 1],
    2: [8, 7, 6, 5],
    3: [12, 11, 10, 9],
    4: [16, 15, 14, 13],
    5: [20, 19, 18, 17],
}

# -----------------------------
# Build regions in CAD frame
# format: min/max = [x, y, z]
# -----------------------------
regions = []

# Sections span full wing width
for s in range(1, 5):
    zmin, zmax = section_z_ranges[s]
    regions.append({
        "label": f"Section_{s}",
        "min": [x_left, y_center - y_half_thickness, zmin],
        "max": [x_right, y_center + y_half_thickness, zmax],
    })

# Holes as rectangular boxes
for row_idx in range(1, 6):
    zmin, zmax = row_z_ranges[row_idx]
    holes_this_row = rows_to_holes[row_idx]

    for cx, hole_id in zip(col_centres_x, holes_this_row):
        width = HOLE_WIDTHS[hole_id]
        xmin = cx - width / 2.0
        xmax = cx + width / 2.0

        regions.append({
            "label": f"Hole_{hole_id}",
            "min": [xmin, y_center - y_half_thickness, zmin],
            "max": [xmax, y_center + y_half_thickness, zmax],
        })

with open(OUT_JSON, "w") as f:
    json.dump(regions, f, indent=2)

print(f"Saved: {OUT_JSON}")

# -----------------------------
# 2D top-view plot in x-z plane
# -----------------------------
fig, ax = plt.subplots(figsize=(10, 14))

# Wing outer boundary in x-z
ax.add_patch(Rectangle(
    (x_left, z0),
    WING_WIDTH,
    TOTAL_LENGTH,
    fill=False,
    linewidth=2.0
))

# Sections
for s in range(1, 5):
    zmin, zmax = section_z_ranges[s]
    ax.add_patch(Rectangle(
        (x_left, zmin),
        WING_WIDTH,
        zmax - zmin,
        fill=True,
        alpha=0.18,
        linewidth=1.2
    ))
    ax.text(
        x_left + WING_WIDTH / 2.0,
        (zmin + zmax) / 2.0,
        f"Section_{s}\n5000 mm",
        ha="center",
        va="center",
        fontsize=12,
        weight="bold"
    )

# Hole boxes
for row_idx in range(1, 6):
    zmin, zmax = row_z_ranges[row_idx]
    holes_this_row = rows_to_holes[row_idx]

    for cx, hole_id in zip(col_centres_x, holes_this_row):
        width = HOLE_WIDTHS[hole_id]
        xmin = cx - width / 2.0

        ax.add_patch(Rectangle(
            (xmin, zmin),
            width,
            zmax - zmin,
            fill=False,
            linewidth=1.8
        ))
        ax.text(
            cx,
            (zmin + zmax) / 2.0,
            f"Hole_{hole_id}",
            ha="center",
            va="center",
            fontsize=8
        )

# Row labels
for row_idx in range(1, 6):
    zmin, zmax = row_z_ranges[row_idx]
    ax.text(
        x_right + 0.55,
        (zmin + zmax) / 2.0,
        f"Row {row_idx}\n{ROW_LENGTHS[row_idx]*1000:.0f} mm",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10
    )

# Width annotation
dim_z = row5_zmax + 1.2
ax.annotate(
    "",
    xy=(x_left, dim_z),
    xytext=(x_right, dim_z),
    arrowprops=dict(arrowstyle="<->", lw=1.4)
)
ax.text(
    0.0,
    dim_z + 0.15,
    f"Total wing width = {WING_WIDTH*1000:.2f} mm",
    ha="center",
    va="bottom",
    fontsize=13,
    weight="bold"
)

# Centre spacing annotations
spacing_z = row5_zmax + 0.35
for i in range(3):
    x1 = col_centres_x[i]
    x2 = col_centres_x[i + 1]
    ax.annotate(
        "",
        xy=(x1, spacing_z),
        xytext=(x2, spacing_z),
        arrowprops=dict(arrowstyle="<->", lw=1.2)
    )
    ax.text(
        (x1 + x2) / 2.0,
        spacing_z + 0.10,
        "2550 mm",
        ha="center",
        va="bottom",
        fontsize=10
    )

# Hole_4 centre to left
ax.annotate(
    "",
    xy=(x_left, spacing_z + 0.7),
    xytext=(hole4_cx, spacing_z + 0.7),
    arrowprops=dict(arrowstyle="<->", lw=1.2)
)
ax.text(
    (x_left + hole4_cx) / 2.0,
    spacing_z + 0.82,
    "2550 mm",
    ha="center",
    va="bottom",
    fontsize=10
)

# Hole_1 centre to right
ax.annotate(
    "",
    xy=(hole1_cx, spacing_z + 1.3),
    xytext=(x_right, spacing_z + 1.3),
    arrowprops=dict(arrowstyle="<->", lw=1.2)
)
ax.text(
    (hole1_cx + x_right) / 2.0,
    spacing_z + 1.42,
    "4914.38 mm",
    ha="center",
    va="bottom",
    fontsize=10
)

ax.set_title("Wing regions in CAD frame (top view: x-z)", fontsize=16)
ax.set_xlabel("Width axis x (m)", fontsize=13)
ax.set_ylabel("Length axis z (m)", fontsize=13)
ax.grid(True, linestyle="--", alpha=0.35)
ax.set_aspect("equal", adjustable="box")
ax.set_xlim(x_left - 1.2, x_right + 2.0)
ax.set_ylim(z0 - 1.0, row5_zmax + 2.0)

plt.tight_layout()
plt.show()

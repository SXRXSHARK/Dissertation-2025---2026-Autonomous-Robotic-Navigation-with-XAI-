#!/usr/bin/env bash
set -Eeuo pipefail

BAG_DIR="/home/saras/slam_ws"
LOGDIR="${BAG_DIR}/logs"
DATA_ROOT="${BAG_DIR}/datasets/wing_cls"
EVAL_ROOT="${LOGDIR}/eval_aligned"

DS_NODE="/home/saras/slam_ws/tools/dataset_generator_node.py"
REG_NODE="/home/saras/slam_ws/tools/cad_registration_fcgf_teaser_node.py"
BUILD_BAG_CAD="/home/saras/slam_ws/tools/build_bag_cad_from_regions.py"

EVAL_T1="/home/saras/slam_ws/tools/eval_table1_registration.py"
EVAL_T2="/home/saras/slam_ws/tools/eval_table2_partial_visibility.py"
EVAL_T3="/home/saras/slam_ws/tools/eval_table3_dataset_usefulness.py"

REGIONS_DATASET="/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json"
REGIONS_EVAL="/home/saras/slam_ws/tools/Wing_380_Final2_gazebo_world_v1.json"

# Gazebo STL-derived CAD world reference
CAD_VERIFY_GAZEBO="/home/saras/slam_ws/tools/a380_wing_gazebo_world_ref.pcd"

# Identity GT->CAD because frame_anchor proved world==odom at anchor for these bags
IDENTITY_JSON="/home/saras/slam_ws/tools/T_gt_to_cad_identity_world.json"

CLOUD_IN="/drone/points"
ODOM_IN="/drone/odom"
POSE_OUT="/drone/pose_abs"

POSE_IN="/drone/odom"
POSE_MODE="odom"

# aligned-assets mode -> identity transform
CAD_Z_OFFSET=0.0
XY_FLIP_X=false
XY_FLIP_Y=false
XY_YAW_DEG=0.0
XY_TX=0.0
XY_TY=0.0
MIRROR_SCAN_X=false

# live Gazebo-world verification
VERIFY_IN_GAZEBO_WORLD=true
CAD_VERIFY_ENABLED=true
CAD_VERIFY_EVERY_N=5
CAD_VERIFY_DIST_THR=0.12
CAD_VERIFY_MIN_RATIO=0.10
CAD_VERIFY_REQUIRE_FOR_SAVE=false

DS_VOXEL=0.01
MAX_POSE_AGE_SEC=1.0

PER_LABEL_MIN_PTS=10
HOLE_FALLBACK_MIN_PTS=5
MIN_SAVE_PER_TARGET=500
HOLE_INFLATE=0.02
Z_MARGIN=5.0

SAVE_BG=false
BG_KEEP=0.10

SAVE_COVERAGE_FULL=true
COVERAGE_EVERY_N=5
COVERAGE_SUBSAMPLE=0.10

FILTER_BY_BAG_BAND_XY=false
BAG_BAND_MARGIN_X=1.0
BAG_BAND_MARGIN_Y=0.75

DEBUG_EVERY_N=20

# Registration for Table 1
REG_SYNC_SLOP=0.05
REG_SYNC_QUEUE=100
REG_REGISTER_EVERY_N=3
REG_VOXEL=0.05
REG_DIST_MULT=10.0

FCGF_REPO="/home/saras/slam_ws/FCGF"
FCGF_CKPT="/home/saras/slam_ws/FCGF/pretrained/RLLReg_threedmatch.pth"
FCGF_VOXEL=0.05
FCGF_DEVICE="cuda"

REG_USE_TEASER=true
REG_USE_ICP=true
REG_NOISE_BOUND=0.05

REG_MIN_FITNESS=0.40
REG_MAX_RMSE=0.24

REG_LOCAL_CROP_AFTER_LOCK=true
REG_LOCAL_CROP_X=12.0
REG_LOCAL_CROP_Y=8.0
REG_LOCAL_CROP_Z=4.0
REG_FULL_GLOBAL_EVERY_N=6

REG_REJECT_LARGE_JUMPS=true
REG_MAX_JUMP_TRANSLATION_M=0.75
REG_MAX_JUMP_ROTATION_DEG=12.0

REG_GLOBAL_INIT_TRANSLATION_GATE_M=1.5
REG_GLOBAL_INIT_ROTATION_GATE_DEG=15.0
REG_PREFER_PREDICTION_WHEN_LOCKED=true
REG_TRY_FULL_ICP_FROM_PREDICTION=false
REG_POST_YAW_DEG=0.0

FIRST_LOCK_MIN_FITNESS=0.78
FIRST_LOCK_MAX_RMSE=0.24
FIRST_LOCK_MIN_CONSISTENT=2
FIRST_LOCK_TRANS_TOL_M=0.75
FIRST_LOCK_ROT_TOL_DEG=10.0

PLAY_RATE=0.35
NODE_STARTUP_SLEEP=5
RECORDER_STARTUP_SLEEP=3
POST_PLAY_DRAIN_SLEEP=15

EVAL_TOPICS=(
  "$CLOUD_IN"
  "$ODOM_IN"
  "$POSE_OUT"
)

BAGS=(
  "wing_3d_scan - 1st Hole"
  "wing_3d_scan - 2nd Hole"
  "wing_3d_scan - 3rd Hole"
  "wing_3d_scan - 4th Hole"
)

declare -A BAG_TARGETS
BAG_TARGETS["wing_3d_scan - 1st Hole"]="Hole_1,Section_1,Hole_5,Section_2,Hole_9,Section_3,Hole_13,Section_4,Hole_17"
BAG_TARGETS["wing_3d_scan - 2nd Hole"]="Hole_2,Section_1,Hole_6,Section_2,Hole_10,Section_3,Hole_14,Section_4,Hole_18"
BAG_TARGETS["wing_3d_scan - 3rd Hole"]="Hole_3,Section_1,Hole_7,Section_2,Hole_11,Section_3,Hole_15,Section_4,Hole_19"
BAG_TARGETS["wing_3d_scan - 4th Hole"]="Hole_4,Section_1,Hole_8,Section_2,Hole_12,Section_3,Hole_16,Section_4,Hole_20"

declare -A BAG_FRAME_ANCHOR
BAG_FRAME_ANCHOR["wing_3d_scan - 1st Hole"]="/home/saras/slam_ws/wing_3d_scan - 1st Hole/frame_anchor.json"
BAG_FRAME_ANCHOR["wing_3d_scan - 2nd Hole"]="/home/saras/slam_ws/wing_3d_scan - 2nd Hole/frame_anchor.json"
BAG_FRAME_ANCHOR["wing_3d_scan - 3rd Hole"]="/home/saras/slam_ws/wing_3d_scan - 3rd Hole/frame_anchor.json"
BAG_FRAME_ANCHOR["wing_3d_scan - 4th Hole"]="/home/saras/slam_ws/wing_3d_scan - 4th Hole/frame_anchor.json"

mkdir -p "$LOGDIR" "$DATA_ROOT" "$EVAL_ROOT"

set +u
source /opt/ros/humble/setup.bash
source ~/slam_ws/.venv/bin/activate
set -u

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

cleanup() {
  pkill -f "ros2 bag play" >/dev/null 2>&1 || true
  pkill -f "ros2 bag record" >/dev/null 2>&1 || true

  [[ -n "${REC_PID:-}" ]] && kill -INT "$REC_PID" >/dev/null 2>&1 || true
  [[ -n "${REG_PID:-}" ]] && kill -INT "$REG_PID" >/dev/null 2>&1 || true
  [[ -n "${DS_PID:-}"  ]] && kill -INT "$DS_PID"  >/dev/null 2>&1 || true

  wait >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

[[ -f "$DS_NODE" ]] || { echo "❌ Missing dataset node: $DS_NODE" >&2; exit 1; }
[[ -f "$REG_NODE" ]] || { echo "❌ Missing registration node: $REG_NODE" >&2; exit 1; }
[[ -f "$BUILD_BAG_CAD" ]] || { echo "❌ Missing helper: $BUILD_BAG_CAD" >&2; exit 1; }
[[ -f "$EVAL_T1" ]] || { echo "❌ Missing Table 1 eval: $EVAL_T1" >&2; exit 1; }
[[ -f "$EVAL_T2" ]] || { echo "❌ Missing Table 2 eval: $EVAL_T2" >&2; exit 1; }
[[ -f "$EVAL_T3" ]] || { echo "❌ Missing Table 3 eval: $EVAL_T3" >&2; exit 1; }
[[ -f "$REGIONS_DATASET" ]] || { echo "❌ Missing regions: $REGIONS_DATASET" >&2; exit 1; }
[[ -f "$REGIONS_EVAL" ]] || { echo "❌ Missing eval regions: $REGIONS_EVAL" >&2; exit 1; }
[[ -f "$CAD_VERIFY_GAZEBO" ]] || { echo "❌ Missing Gazebo CAD verify PCD: $CAD_VERIFY_GAZEBO" >&2; exit 1; }

grep -q "cad_verify_enabled" "$DS_NODE" || { echo "❌ dataset_generator_node.py is missing CAD verification patch"; exit 1; }
grep -q "frame_anchor_json" "$DS_NODE" || { echo "❌ dataset_generator_node.py is missing frame anchor patch"; exit 1; }
grep -q "verify_in_gazebo_world" "$DS_NODE" || { echo "❌ dataset_generator_node.py is missing Gazebo-world verification patch"; exit 1; }
grep -q "cad_verify_live.csv" "$DS_NODE" || { echo "❌ dataset_generator_node.py is missing CAD verify CSV output"; exit 1; }

python3 - <<PY
import json
out = "${IDENTITY_JSON}"
T = {
  "matrix": [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
  ]
}
with open(out, "w") as f:
    json.dump(T, f, indent=2)
print("Wrote:", out)
PY

echo "🧹 Cleaning old datasets + eval..."
rm -rf "$DATA_ROOT"/wing_3d_scan_-_* || true
rm -rf "$EVAL_ROOT"/wing_3d_scan_-_* || true
echo "✅ Clean done."

for b in "${BAGS[@]}"; do
  safe="$(echo "$b" | tr ' ' '_' | tr -cd '[:alnum:]_-')"

  BAG_PATH="$BAG_DIR/$b"
  FRAME_ANCHOR="${BAG_FRAME_ANCHOR[$b]:-}"
  TARGET_LABELS="${BAG_TARGETS[$b]:-}"

  [[ -d "$BAG_PATH" ]] || { echo "❌ Missing bag: $BAG_PATH" >&2; exit 1; }
  [[ -n "$TARGET_LABELS" ]] || { echo "❌ No target mapping for bag: $b" >&2; exit 1; }
  [[ -n "$FRAME_ANCHOR" ]] || { echo "❌ No frame anchor mapping for bag: $b" >&2; exit 1; }
  [[ -f "$FRAME_ANCHOR" ]] || { echo "❌ Missing frame anchor: $FRAME_ANCHOR" >&2; exit 1; }

  OUT_DATA="${DATA_ROOT}/${safe}"
  EVAL_DIR="${EVAL_ROOT}/${safe}"
  BAG_CAD_LOCAL="$EVAL_DIR/cad_bag_local_for_table1.pcd"

  rm -rf "$OUT_DATA" || true
  rm -rf "$EVAL_DIR" || true
  mkdir -p "$OUT_DATA" "$EVAL_DIR"

  cp "$FRAME_ANCHOR" "$OUT_DATA/frame_anchor.json"

  python3 "$BUILD_BAG_CAD" \
    --cad_pcd "$CAD_VERIFY_GAZEBO" \
    --regions_json "$REGIONS_EVAL" \
    --target_labels_str "$TARGET_LABELS" \
    --out_pcd "$BAG_CAD_LOCAL" \
    --voxel 0.03 \
    --region_pad 0.25

  echo "================================================"
  echo "Bag:                    $b"
  echo "Bag path:               $BAG_PATH"
  echo "Out:                    $OUT_DATA"
  echo "Eval dir:               $EVAL_DIR"
  echo "Regions:                $REGIONS_DATASET"
  echo "Gazebo CAD verify PCD:  $CAD_VERIFY_GAZEBO"
  echo "Bag-local CAD (T1):     $BAG_CAD_LOCAL"
  echo "Frame anchor:           $FRAME_ANCHOR"
  echo "Pose source:            $POSE_IN ($POSE_MODE)"
  echo "Target labels:          $TARGET_LABELS"
  echo "Verify in Gazebo world: $VERIFY_IN_GAZEBO_WORLD"
  echo "CAD verify enabled:     $CAD_VERIFY_ENABLED"
  echo "CAD verify every_n:     $CAD_VERIFY_EVERY_N"
  echo "CAD verify dist_thr:    $CAD_VERIFY_DIST_THR"
  echo "CAD verify min_ratio:   $CAD_VERIFY_MIN_RATIO"
  echo "CAD require for save:   $CAD_VERIFY_REQUIRE_FOR_SAVE"
  echo "Identity frame fix:     z=$CAD_Z_OFFSET flipx=$XY_FLIP_X flipy=$XY_FLIP_Y yaw=$XY_YAW_DEG tx=$XY_TX ty=$XY_TY"
  echo "Play rate:              $PLAY_RATE"
  echo "================================================"

  DS_ARGS=(
    "--ros-args"
    "-p" "use_sim_time:=True"
    "-p" "regions_json:=${REGIONS_DATASET}"
    "-p" "cad_pcd:=${CAD_VERIFY_GAZEBO}"
    "-p" "frame_anchor_json:=${FRAME_ANCHOR}"
    "-p" "verify_in_gazebo_world:=${VERIFY_IN_GAZEBO_WORLD}"
    "-p" "cad_verify_enabled:=${CAD_VERIFY_ENABLED}"
    "-p" "cad_verify_every_n:=${CAD_VERIFY_EVERY_N}"
    "-p" "cad_verify_dist_thr:=${CAD_VERIFY_DIST_THR}"
    "-p" "cad_verify_min_ratio:=${CAD_VERIFY_MIN_RATIO}"
    "-p" "cad_verify_require_for_save:=${CAD_VERIFY_REQUIRE_FOR_SAVE}"

    "-p" "dataset_root:=${OUT_DATA}"
    "-p" "cloud_in:=${CLOUD_IN}"
    "-p" "pose_in:=${POSE_IN}"
    "-p" "pose_mode:=${POSE_MODE}"
    "-p" "voxel:=${DS_VOXEL}"
    "-p" "max_pose_age_sec:=${MAX_POSE_AGE_SEC}"
    "-p" "per_label_min_pts:=${PER_LABEL_MIN_PTS}"
    "-p" "min_save_per_target:=${MIN_SAVE_PER_TARGET}"
    "-p" "hole_fallback_min_pts:=${HOLE_FALLBACK_MIN_PTS}"
    "-p" "hole_inflate:=${HOLE_INFLATE}"
    "-p" "z_margin:=${Z_MARGIN}"
    "-p" "bag_name:=${b}"
    "-p" "target_labels_str:=${TARGET_LABELS}"
    "-p" "save_background:=${SAVE_BG}"
    "-p" "background_keep_prob:=${BG_KEEP}"
    "-p" "save_coverage_full:=${SAVE_COVERAGE_FULL}"
    "-p" "coverage_full_every_n:=${COVERAGE_EVERY_N}"
    "-p" "coverage_subsample:=${COVERAGE_SUBSAMPLE}"

    "-p" "cad_z_offset:=${CAD_Z_OFFSET}"
    "-p" "xy_flip_x:=${XY_FLIP_X}"
    "-p" "xy_flip_y:=${XY_FLIP_Y}"
    "-p" "xy_yaw_deg:=${XY_YAW_DEG}"
    "-p" "xy_tx:=${XY_TX}"
    "-p" "xy_ty:=${XY_TY}"
    "-p" "mirror_scan_x:=${MIRROR_SCAN_X}"

    "-p" "filter_by_bag_band_xy:=${FILTER_BY_BAG_BAND_XY}"
    "-p" "bag_band_margin_x:=${BAG_BAND_MARGIN_X}"
    "-p" "bag_band_margin_y:=${BAG_BAND_MARGIN_Y}"
    "-p" "debug_every_n_callbacks:=${DEBUG_EVERY_N}"
  )

  python3 "$DS_NODE" "${DS_ARGS[@]}" > "${LOGDIR}/ds_${safe}.log" 2>&1 &
  DS_PID=$!

  REG_ARGS=(
    "--ros-args"
    "-p" "use_sim_time:=True"
    "-p" "cad_pcd_path:=${CAD_VERIFY_GAZEBO}"
    "-p" "cloud_in:=${CLOUD_IN}"
    "-p" "odom_in:=${ODOM_IN}"
    "-p" "pose_out:=${POSE_OUT}"
    "-p" "sync_slop:=${REG_SYNC_SLOP}"
    "-p" "sync_queue:=${REG_SYNC_QUEUE}"
    "-p" "register_every_n:=${REG_REGISTER_EVERY_N}"
    "-p" "voxel:=${REG_VOXEL}"
    "-p" "dist_mult:=${REG_DIST_MULT}"
    "-p" "use_point_transformer:=False"
    "-p" "fcgf_repo_path:=${FCGF_REPO}"
    "-p" "fcgf_ckpt:=${FCGF_CKPT}"
    "-p" "fcgf_voxel:=${FCGF_VOXEL}"
    "-p" "fcgf_device:=${FCGF_DEVICE}"
    "-p" "use_teaser:=${REG_USE_TEASER}"
    "-p" "use_icp_refine:=${REG_USE_ICP}"
    "-p" "noise_bound:=${REG_NOISE_BOUND}"
    "-p" "min_fitness:=${REG_MIN_FITNESS}"
    "-p" "max_rmse:=${REG_MAX_RMSE}"
    "-p" "local_crop_after_lock:=${REG_LOCAL_CROP_AFTER_LOCK}"
    "-p" "local_crop_x:=${REG_LOCAL_CROP_X}"
    "-p" "local_crop_y:=${REG_LOCAL_CROP_Y}"
    "-p" "local_crop_z:=${REG_LOCAL_CROP_Z}"
    "-p" "full_global_every_n:=${REG_FULL_GLOBAL_EVERY_N}"
    "-p" "reject_large_jumps:=${REG_REJECT_LARGE_JUMPS}"
    "-p" "max_jump_translation_m:=${REG_MAX_JUMP_TRANSLATION_M}"
    "-p" "max_jump_rotation_deg:=${REG_MAX_JUMP_ROTATION_DEG}"
    "-p" "global_init_translation_gate_m:=${REG_GLOBAL_INIT_TRANSLATION_GATE_M}"
    "-p" "global_init_rotation_gate_deg:=${REG_GLOBAL_INIT_ROTATION_GATE_DEG}"
    "-p" "prefer_prediction_when_locked:=${REG_PREFER_PREDICTION_WHEN_LOCKED}"
    "-p" "try_full_icp_from_prediction:=${REG_TRY_FULL_ICP_FROM_PREDICTION}"
    "-p" "post_yaw_deg:=${REG_POST_YAW_DEG}"
    "-p" "publish_until_first_accept:=False"
    "-p" "first_lock_min_fitness:=${FIRST_LOCK_MIN_FITNESS}"
    "-p" "first_lock_max_rmse:=${FIRST_LOCK_MAX_RMSE}"
    "-p" "first_lock_min_consistent:=${FIRST_LOCK_MIN_CONSISTENT}"
    "-p" "first_lock_trans_tol_m:=${FIRST_LOCK_TRANS_TOL_M}"
    "-p" "first_lock_rot_tol_deg:=${FIRST_LOCK_ROT_TOL_DEG}"
    "-p" "regions_json:=${REGIONS_DATASET}"
    "-p" "target_labels_str:=${TARGET_LABELS}"
    "-p" "first_lock_use_target_crop:=True"
    "-p" "relocalize_use_target_crop:=True"
    "-p" "first_lock_region_pad_m:=0.12"
    "-p" "initial_pose_json:=${IDENTITY_JSON}"
    "-p" "try_prediction_init_before_first_lock:=True"
  )

  python3 "$REG_NODE" "${REG_ARGS[@]}" > "${LOGDIR}/reg_${safe}.log" 2>&1 &
  REG_PID=$!

  sleep "$NODE_STARTUP_SLEEP"

  echo "🎥 Recording eval topics into: $EVAL_DIR/ros_eval"
  rm -rf "$EVAL_DIR/ros_eval" || true
  ros2 bag record --use-sim-time -o "$EVAL_DIR/ros_eval" "${EVAL_TOPICS[@]}" \
    > "${LOGDIR}/record_${safe}.log" 2>&1 &
  REC_PID=$!

  sleep "$RECORDER_STARTUP_SLEEP"

  echo "▶️ Playing bag..."
  ros2 bag play "$BAG_PATH" --clock -r "$PLAY_RATE" > "${LOGDIR}/play_${safe}.log" 2>&1

  echo "⏳ Draining callbacks..."
  sleep "$POST_PLAY_DRAIN_SLEEP"

  kill -INT "$REC_PID" >/dev/null 2>&1 || true
  wait "$REC_PID" >/dev/null 2>&1 || true
  pkill -f "ros2 bag record" >/dev/null 2>&1 || true

  kill -INT "$DS_PID" >/dev/null 2>&1 || true
  kill -INT "$REG_PID" >/dev/null 2>&1 || true
  wait "$DS_PID" >/dev/null 2>&1 || true
  wait "$REG_PID" >/dev/null 2>&1 || true
  pkill -f "ros2 bag play" >/dev/null 2>&1 || true

  unset REC_PID
  unset DS_PID
  unset REG_PID

  if [[ ! -f "$OUT_DATA/cad_verify_live.csv" ]]; then
    echo "❌ CAD verification CSV was not created for $b"
    echo "----- DATASET LOG TAIL -----"
    tail -n 80 "${LOGDIR}/ds_${safe}.log" || true
    echo "----------------------------"
    exit 1
  fi

  echo "📁 PCD frame counts for $b"
  for d in "$OUT_DATA"/Hole_* "$OUT_DATA"/Section_*; do
    [[ -d "$d" ]] || continue
    count=$(find "$d" -type f -name '*.pcd' | wc -l)
    echo "  $(basename "$d"): $count"
  done

  if [[ -d "$OUT_DATA/coverage_full" ]]; then
    cov_count=$(find "$OUT_DATA/coverage_full" -type f -name '*.pcd' | wc -l)
    echo "  coverage_full: $cov_count"
  fi

  echo "📄 CAD verify sample:"
  head -n 10 "$OUT_DATA/cad_verify_live.csv" || true

  echo "📊 TABLE 1..."
  python3 "$EVAL_T1" \
    --bag "$EVAL_DIR/ros_eval" \
    --cad_pcd "$BAG_CAD_LOCAL" \
    --gt_topic "$ODOM_IN" \
    --est_topic "$POSE_OUT" \
    --cloud_topic "$CLOUD_IN" \
    --T_gt_to_cad_json "$IDENTITY_JSON" \
    --fitness_thr 0.60 \
    --rmse_thr 0.30 \
    --pose_trans_good_thr 0.10 \
    --pose_rot_good_thr 5.0 \
    --outdir "$EVAL_DIR/table1" \
    > "$EVAL_DIR/table1_run.log" 2>&1 || echo "⚠️ Table 1 failed (see $EVAL_DIR/table1_run.log)"

  echo "🧩 Building merged scan from coverage_full..."
  python3 - <<PY
import glob
import os
import open3d as o3d

cov_dir="${OUT_DATA}/coverage_full"
out_scan="${EVAL_DIR}/aligned_merged_scan_table3_final.pcd"

paths = sorted(glob.glob(os.path.join(cov_dir, "*.pcd")))
if not paths:
    raise RuntimeError(f"No coverage_full frames found: {cov_dir}")

pcd_all = o3d.geometry.PointCloud()
for p in paths:
    q = o3d.io.read_point_cloud(p)
    if len(q.points) > 0:
        pcd_all += q

if len(pcd_all.points) == 0:
    raise RuntimeError("coverage_full exists but all frames were empty")

pcd_all = pcd_all.voxel_down_sample(0.03)
ok = o3d.io.write_point_cloud(out_scan, pcd_all)
if not ok:
    raise RuntimeError(f"Failed to save {out_scan}")

print("Saved:", out_scan, "frames:", len(paths), "points:", len(pcd_all.points))
PY

  TABLE3_SCAN_PATH="${EVAL_DIR}/aligned_merged_scan_table3_final.pcd"
  BAG_CAD_EVAL_PCD="$CAD_VERIFY_GAZEBO"

  echo "📊 TABLE 3..."
  python3 "$EVAL_T3" \
    --cad_pcd "$BAG_CAD_EVAL_PCD" \
    --aligned_lidar_pcd "$TABLE3_SCAN_PATH" \
    --regions_json "$REGIONS_EVAL" \
    --dataset_root "$OUT_DATA" \
    --coverage_thr 0.08 \
    --region_pad 0.12 \
    --outdir "$EVAL_DIR/table3" \
    > "$EVAL_DIR/table3_run.log" 2>&1 || echo "⚠️ Table 3 failed (see $EVAL_DIR/table3_run.log)"

  echo "📊 TABLE 2..."
  python3 "$EVAL_T2" \
    --full_scan_pcd "$TABLE3_SCAN_PATH" \
    --cad_pcd "$BAG_CAD_EVAL_PCD" \
    --axis x \
    --percents 30,50,70,100 \
    --fitness_thr 0.12 \
    --rmse_thr 0.20 \
    --voxel 0.03 \
    --icp_max_corr_m 0.35 \
    --bbox_margin_x 0.20 \
    --bbox_margin_y 0.20 \
    --bbox_margin_z 0.20 \
    --min_points_scan 200 \
    --min_points_cad 120 \
    --outdir "$EVAL_DIR/table2" \
    > "$EVAL_DIR/table2_run.log" 2>&1 || echo "⚠️ Table 2 failed (see $EVAL_DIR/table2_run.log)"

  if [[ -f "$EVAL_DIR/table1/table1_summary.json" ]]; then
    echo "📄 TABLE 1 SUMMARY:"
    python3 -m json.tool "$EVAL_DIR/table1/table1_summary.json"
  fi

  if [[ -f "$EVAL_DIR/table2/table2_summary.json" ]]; then
    echo "📄 TABLE 2 SUMMARY:"
    python3 -m json.tool "$EVAL_DIR/table2/table2_summary.json"
  fi

  if [[ -f "$EVAL_DIR/table3/table3_summary.json" ]]; then
    echo "📄 TABLE 3 SUMMARY:"
    python3 -m json.tool "$EVAL_DIR/table3/table3_summary.json"
  fi

  echo "✅ Completed $b"
done

echo "🎉 DONE"
echo "Datasets: $DATA_ROOT"
echo "Logs:     $LOGDIR"
echo "Eval:     $EVAL_ROOT"

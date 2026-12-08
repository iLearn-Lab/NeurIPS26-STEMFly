#!/bin/bash
# Multi-GPU evaluation with automatic simulator management.
# For each task: starts AirVLNSimulatorServerTool on the correct port,
# waits until it is ready, then launches eval. All tasks run in parallel.
# Servers are killed automatically when all evals finish or if the script exits.

# Legacy bitsandbytes scans path-like environment variables for CUDA libraries.
# The system CRASHDIR points to an unrelated, unreadable directory.
unset CRASHDIR

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir" || exit 1
model_dir="$root_dir/Model/LLaMA-UAV"
PYTHON="${PYTHON:-python}"

# ── Tasks: "GPU_ID  EVAL_SPLIT  EVAL_MAP" ────────────────────────────
# GPU n → simulator_port = 10000 + 1000*n
#
# Split:  test_seen | test_unseen_map | test_unseen_object
# Maps — test_seen:
#   all | Carla_Town01 | Carla_Town04 | Carla_Town05 | Carla_Town06
#   Carla_Town07 | Carla_Town10HD | Carla_Town15 | ModernCityMap
#   ModularPark | NewYorkCity | NYCEnvironmentMegapa | TropicalIsland
# Maps — test_unseen_map:
#   all | ModularPark
# Maps — test_unseen_object:
#   all | Carla_Town04 | Carla_Town05 | Carla_Town06 | Carla_Town07
#   Carla_Town15 | NewYorkCity | NYCEnvironmentMegapa | TropicalIsland

#TASKS=("GPU_ID EVAL_SPLIT EVAL_MAP Other_SETTING[Optional]")
TASKS=(
    "0  test_unseen_object  Carla_Town04+Carla_Town05+Carla_Town06+Carla_Town07+Carla_Town15+NewYorkCity"
    # "1  test_unseen_object  NYCEnvironmentMegapa"
    # "2  test_unseen_object  TropicalIsland"
)

MODEL_PATH="$model_dir/llama-vid-7b-pretrain-224-uav-full-data-lora32"
# Set these to your data and simulator locations, or export them before running.
DATASET_PATH="${DATASET_PATH:-$root_dir/dataset}"
SIM_ENV_ROOT="${SIM_ENV_ROOT:-$root_dir/env}"
EVAL_SAVE_PATH="${EVAL_SAVE_PATH:-$root_dir/eval_results}"

# ── Resume mode ───────────────────────────────────────────────────────
# Set RESUME=true and point RESUME_BASE to the timestamped run folder to
# continue an interrupted run, e.g.:
#   RESUME=true
#   RESUME_BASE=/path/to/eval_results/<timestamp>
# Each task will reuse its existing sub-folder and skip already-done trajectories.
RESUME="${RESUME:-false}"
RESUME_BASE="${RESUME_BASE:-}"

# Paths
DATAJSON_ROOT="$root_dir/datajson/data/uav_dataset"
MODEL_BASE="$root_dir/model_zoo/vicuna-7b-v1.5"
VISION_TOWER="$root_dir/model_zoo/LAVIS/eva_vit_g.pth"
IMAGE_PROCESSOR="$root_dir/llamavid/processor/clip-patch14-224"
TRAJ_MODEL_PATH="$model_dir/traj_predictor_bs_128_drop_0.1_lr_5e-4"
MEMORY_BANK_ROOT="$root_dir/memory_bank_eval"

for _path in "$DATASET_PATH" "$SIM_ENV_ROOT"; do
    if [[ ! -d "$_path" ]]; then
        echo "ERROR: Directory not found: $_path. Set DATASET_PATH and SIM_ENV_ROOT in scripts/eval.sh or in your environment." >&2
        exit 1
    fi
done

# Module toggle switches (shared across all tasks)
MEMORY_ENABLE=True
IS_MULTIMODAL=True
HISTORY_IMAGE_STEPS=4
HISTORY_BLOCK_GRID=4
HISTORY_SIMILARITY_THRESHOLD=0.80

# ── Cleanup on exit ───────────────────────────────────────────────────
_PID_FILE=$(mktemp /tmp/traveluav_server_pids_XXXXXX)
_SUBSHELL_PIDS=()

# Disable terminal echo so stray keystrokes / scroll don't corrupt the
# progress bars; restore the original tty state on exit. Skip if stdin is
# not a terminal (e.g. run under nohup or piped).
_TTY_RESTORE=""
if [[ -t 0 ]]; then
    _TTY_RESTORE=$(stty -g 2>/dev/null) || _TTY_RESTORE=""
    stty -echo 2>/dev/null || true
fi

# Recursively kill a process and all its descendants.
_kill_tree() {
    local pid=$1
    local children
    children=$(pgrep -P "$pid" 2>/dev/null) || true
    for child in $children; do
        _kill_tree "$child"
    done
    kill "$pid" 2>/dev/null || true
}

_cleanup() {
    trap '' INT TERM  # prevent re-entry on cascading signals
    # Push the cursor below the progress-bar block (one row per task + separator)
    # so finishing output does not overwrite the bars.
    for ((_i=0; _i<=${#TASKS[@]}; _i++)); do echo; done
    echo "Stopping all tasks..."
    for pid in "${_SUBSHELL_PIDS[@]}"; do
        _kill_tree "$pid"
    done
    while IFS= read -r pid; do
        _kill_tree "$pid"
    done < "$_PID_FILE"
    rm -f "$_PID_FILE"
    # Remove leftover cross-task coordination files (barrier / separator flags).
    if [[ "${RESUME:-false}" == "true" ]]; then
        _RUN_DIR="$RESUME_BASE"
    else
        _RUN_DIR="$EVAL_SAVE_PATH/$RUN_TIMESTAMP"
    fi
    rm -f "$_RUN_DIR/.traveluav_released" "$_RUN_DIR/.traveluav_loaded" "$_RUN_DIR/.traveluav_connected" 2>/dev/null || true
    # Restore the original terminal state (re-enable echo).
    [[ -n "$_TTY_RESTORE" ]] && stty "$_TTY_RESTORE" 2>/dev/null || true
}
trap _cleanup EXIT INT TERM

# ── Wait for a TCP port to accept connections ─────────────────────────
_wait_port() {
    local port=$1
    while ! nc -z 127.0.0.1 "$port" 2>/dev/null; do
        sleep 3
    done
}

# ── Shared timestamp for this run (all tasks go under the same folder) ───────
export RUN_TIMESTAMP=$(date +%Y%m%d_%H%M%S)

# ── Print an overview of all tasks (split / maps / trajectory count) ─────────
# Trajectory count = number of unique UUIDs across the maps' json files.
_split_dir() {
    case "$1" in
        test_seen)          echo "$DATAJSON_ROOT/Test Seen" ;;
        test_unseen_map)    echo "$DATAJSON_ROOT/Test Unseen Map" ;;
        test_unseen_object) echo "$DATAJSON_ROOT/Test Unseen Object" ;;
        *)                  echo "" ;;
    esac
}

# First pass: find the widest split / map field so columns line up.
_w_split=0
_w_map=0
for TASK in "${TASKS[@]}"; do
    _f=($TASK)
    (( ${#_f[1]} > _w_split )) && _w_split=${#_f[1]}
    (( ${#_f[2]} > _w_map )) && _w_map=${#_f[2]}
done

for TASK in "${TASKS[@]}"; do
    _f=($TASK)
    _g=${_f[0]}; _s=${_f[1]}; _m=${_f[2]}
    _sd=$(_split_dir "$_s")
    _cnt=$("$PYTHON" - "$_sd" "$_m" << 'PYEOF'
import json, sys, os
split_dir, eval_map = sys.argv[1], sys.argv[2]
maps = [m for m in eval_map.split('+')]
if eval_map == 'all':
    maps = [os.path.splitext(f)[0] for f in os.listdir(split_dir) if f.endswith('.json')]
uuids = set()
for m in maps:
    p = os.path.join(split_dir, m + '.json')
    if not os.path.exists(p):
        continue
    for r in json.load(open(p)):
        uuids.add(r['json'].split('/')[1])
print(len(uuids))
PYEOF
)
    printf "[GPU %s] %-*s  MAP: %-*s  Trajectories: %s\n" \
        "$_g" "$_w_split" "$_s" "$_w_map" "$_m" "${_cnt:-?}"
done

# ── Launch all tasks in parallel ─────────────────────────────────────
_TASK_IDX=0
for TASK in "${TASKS[@]}"; do
    _fields=($TASK)
    GPU_ID=${_fields[0]}
    EVAL_SPLIT=${_fields[1]}
    EVAL_MAP=${_fields[2]}
    SIMULATOR_PORT=$((10000 + GPU_ID * 1000))
    (
        # Apply per-task overrides (field 3 onward, e.g. HISTORY_IMAGE_STEPS=8)
        for _ov in "${_fields[@]:3}"; do eval "$_ov"; done
        # Start simulator server for this task
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" \
            "$root_dir/airsim_plugin/AirVLNSimulatorServerTool.py" \
            --gpus $GPU_ID \
            --port $SIMULATOR_PORT \
            --root_path "$SIM_ENV_ROOT" &
        SERVER_PID=$!
        echo "$SERVER_PID" >> "$_PID_FILE"

        _wait_port $SIMULATOR_PORT

        # Validate split/map, merge jsons → sets MERGED_JSON, ACTUAL_SAVE_DIR
        source "$root_dir/scripts/_eval_helper.sh" || { _kill_tree "$SERVER_PID"; exit 1; }


        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU_ID "$PYTHON" -u "$root_dir/src/vlnce_src/eval.py" \
            --run_type eval \
            --name TravelLLM \
            --gpu_id $GPU_ID \
            --task_index $_TASK_IDX \
            --total_tasks ${#TASKS[@]} \
            --simulator_tool_port $SIMULATOR_PORT \
            --DDP_MASTER_PORT "$((20001 + GPU_ID))" \
            --batchSize 1 \
            --always_help True \
            --use_gt True \
            --maxWaypoints 200 \
            --dataset_path "$DATASET_PATH" \
            --eval_save_path "$ACTUAL_SAVE_DIR" \
            --model_path "$MODEL_PATH" \
            --model_base "$MODEL_BASE" \
            --vision_tower "$VISION_TOWER" \
            --image_processor "$IMAGE_PROCESSOR" \
            --traj_model_path "$TRAJ_MODEL_PATH" \
            --eval_json_path "$MERGED_JSON" \
            --map_spawn_area_json_path "$root_dir/datajson/data/meta/map_spawnarea_info.json" \
            --object_name_json_path "$root_dir/datajson/data/meta/object_description.json" \
            --groundingdino_config "$root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py" \
            --groundingdino_model_path "$root_dir/src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth" \
            --memory_enable $MEMORY_ENABLE \
            --is_multimodal $IS_MULTIMODAL \
            --memory_gate_done True \
            --memory_bank_root "$MEMORY_BANK_ROOT" \
            --memory_match_threshold 0.4 \
            --memory_match_log_file "$ACTUAL_SAVE_DIR/memory.txt" \
            --failure_record_file "$ACTUAL_SAVE_DIR/failure.txt" \
            --history_image_steps $HISTORY_IMAGE_STEPS \
            --history_block_grid $HISTORY_BLOCK_GRID \
            --history_similarity_threshold $HISTORY_SIMILARITY_THRESHOLD

        rm -f "$MERGED_JSON"
        _kill_tree "$SERVER_PID"
    ) &
    _SUBSHELL_PIDS+=($!)
    _TASK_IDX=$((_TASK_IDX + 1))
done

wait
# Push the cursor below the progress-bar block before the final message.
for ((_i=0; _i<=${#TASKS[@]}; _i++)); do echo; done
echo "All task processes exited."

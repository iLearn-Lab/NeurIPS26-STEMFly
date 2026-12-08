#!/bin/bash
# Internal helper sourced by eval.sh.
# Reads:  EVAL_SPLIT, EVAL_MAP, EVAL_SAVE_PATH, MODEL_PATH,
#         MEMORY_ENABLE, IS_MULTIMODAL, DATAJSON_ROOT
# Writes: MERGED_JSON, ACTUAL_SAVE_DIR

case "$EVAL_SPLIT" in
    test_seen)           _SPLIT_DIR="$DATAJSON_ROOT/Test Seen" ;;
    test_unseen_map)     _SPLIT_DIR="$DATAJSON_ROOT/Test Unseen Map" ;;
    test_unseen_object)  _SPLIT_DIR="$DATAJSON_ROOT/Test Unseen Object" ;;
    *)
        echo "ERROR: EVAL_SPLIT=\"$EVAL_SPLIT\" is not valid." >&2
        echo "       Options: test_seen | test_unseen_map | test_unseen_object" >&2
        return 1 ;;
esac

_JSONS=()
if [[ "$EVAL_MAP" == "all" ]]; then
    for f in "$_SPLIT_DIR"/*.json; do _JSONS+=("$f"); done
else
    # Support '+'-separated map list, e.g. "NYCEnvironmentMegapa+Carla_Town05"
    IFS='+' read -ra _MAP_LIST <<< "$EVAL_MAP"
    for _map in "${_MAP_LIST[@]}"; do
        _TARGET="$_SPLIT_DIR/$_map.json"
        if [[ ! -f "$_TARGET" ]]; then
            echo "ERROR: EVAL_MAP \"$_map\" not found in split \"$EVAL_SPLIT\"." >&2
            echo "       Available maps:" >&2
            for f in "$_SPLIT_DIR"/*.json; do echo "         $(basename "$f" .json)" >&2; done
            echo "         all" >&2
            return 1
        fi
        _JSONS+=("$_TARGET")
    done
fi

MERGED_JSON=$(mktemp /tmp/traveluav_eval_XXXXXX.json)
"${PYTHON:-python}" - \
    "${_JSONS[@]}" "$MERGED_JSON" << 'PYEOF'
import json, sys
files, out = sys.argv[1:-1], sys.argv[-1]
merged = []
for f in files:
    with open(f) as fp: merged.extend(json.load(fp))
with open(out, 'w') as fp: json.dump(merged, fp)
PYEOF
if [[ $? -ne 0 ]]; then
    rm -f "$MERGED_JSON"
    echo "ERROR: Failed to merge json files." >&2
    return 1
fi

# Directory layout: eval_results/{RUN_TIMESTAMP}/{split}_{map}
# In resume mode, reuse the existing folder so already-done trajectories are skipped.
if [[ "${RESUME:-false}" == "true" ]]; then
    if [[ -z "$RESUME_BASE" ]]; then
        echo "ERROR: RESUME=true but RESUME_BASE is not set." >&2
        return 1
    fi
    ACTUAL_SAVE_DIR="${RESUME_BASE}/${EVAL_SPLIT}_${EVAL_MAP}"
    if [[ ! -d "$ACTUAL_SAVE_DIR" ]]; then
        echo "ERROR: Resume dir not found: $ACTUAL_SAVE_DIR" >&2
        return 1
    fi
else
    _ts="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
    ACTUAL_SAVE_DIR="${EVAL_SAVE_PATH}/${_ts}/${EVAL_SPLIT}_${EVAL_MAP}"
    mkdir -p "$ACTUAL_SAVE_DIR"
fi

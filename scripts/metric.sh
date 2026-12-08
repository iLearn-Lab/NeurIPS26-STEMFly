#!/usr/bin/env bash
# Pass utils/metric.py arguments, e.g. --root_dir /path/to/run
# --analysis_list test_unseen_object_TropicalIsland --path_type_list full easy hard
root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root_dir" || exit 1
exec "${PYTHON:-python}" "$root_dir/utils/metric.py" "$@"

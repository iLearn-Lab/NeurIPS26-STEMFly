#!/usr/bin/env python
"""Calibrate UE4 -GraphicsAdapter index -> physical GPU (nvidia-smi index).

Why this exists: UE4's -GraphicsAdapter selects a Vulkan device, and the
Vulkan enumeration order seen *inside the UE4 process* does NOT match
nvidia-smi/PCI order and cannot be reliably reproduced from a separate probe
process (CUDA_VISIBLE_DEVICES / NVIDIA_VISIBLE_DEVICES / loader filters are all
ignored by the NVIDIA ICD on multi-GPU servers). The only ground truth is to
launch UE4 itself with each adapter index and observe, via nvidia-smi, which
physical GPU it actually lands on.

The resulting map (physical GPU index -> GraphicsAdapter index) is cached to a
per-host JSON file so this only runs once per machine. AirVLNSimulatorServerTool
reads that cache at startup.
"""
import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

CACHE_DIR = Path(__file__).parent.resolve() / 'vulkan_adapter_cache'


def cache_path_for_host() -> Path:
    return CACHE_DIR / f'{socket.gethostname()}.json'


def _smi_gpu_count() -> int:
    out = subprocess.run(
        ['nvidia-smi', '--query-gpu=index', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15,
    ).stdout.strip().splitlines()
    return len([l for l in out if l.strip()])


def _gpu_of_pids(pids) -> dict:
    """Return {pid: physical_gpu_index} for any of `pids` currently shown in
    nvidia-smi's compute/graphics process list."""
    pids = set(int(p) for p in pids)
    found = {}
    out = subprocess.run(
        ['nvidia-smi',
         '--query-compute-apps=pid,gpu_uuid', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15,
    ).stdout.strip()
    # compute-apps only lists Type C/C+G; the pure-G graphics context (the 6MiB
    # entries) is not reported here, so we also parse the human-readable table.
    uuid_to_idx = {}
    for line in subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'],
        capture_output=True, text=True, timeout=15,
    ).stdout.strip().splitlines():
        idx_s, uuid = [x.strip() for x in line.split(',')]
        uuid_to_idx[uuid] = int(idx_s)
    for line in out.splitlines():
        if not line.strip():
            continue
        pid_s, uuid = [x.strip() for x in line.split(',')]
        try:
            pid = int(pid_s)
        except ValueError:
            continue
        if pid in pids and uuid in uuid_to_idx:
            found[pid] = uuid_to_idx[uuid]
    return found


def _descendants(root_pid: int) -> list:
    """All live descendant PIDs of root_pid (the bash wrapper forks CarlaUE4)."""
    out = []
    stack = [root_pid]
    while stack:
        p = stack.pop()
        try:
            kids = subprocess.run(['pgrep', '-P', str(p)],
                                  capture_output=True, text=True, timeout=5).stdout.split()
        except Exception:
            kids = []
        for k in kids:
            ki = int(k)
            out.append(ki)
            stack.append(ki)
    return out


def _kill_tree(root_pid: int):
    for pid in [root_pid] + _descendants(root_pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _probe_one_adapter(scene_sh: str, settings_json: str, adapter: int,
                       settle_s: int, timeout_s: int) -> int:
    """Launch UE4 with -GraphicsAdapter=<adapter>, wait until it shows up in
    nvidia-smi, and return the physical GPU index it landed on (or -1)."""
    cmd = ("bash {} -RenderOffscreen -NoSound -NoVSync "
           "-GraphicsAdapter={} -settings={} ").format(scene_sh, adapter, settings_json)
    proc = subprocess.Popen(cmd, shell=True, stdin=None,
                            stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + timeout_s
        landed = -1
        while time.time() < deadline:
            time.sleep(settle_s)
            tree = [proc.pid] + _descendants(proc.pid)
            hit = _gpu_of_pids(tree)
            if hit:
                # the heaviest entry (the actual render process) wins
                landed = list(hit.values())[0]
                break
        return landed
    finally:
        _kill_tree(proc.pid)
        # give the driver a moment to release the context before the next probe
        time.sleep(3)


_MIN_SETTINGS = {
    "SettingsVersion": 1.2,
    "SimMode": "Multirotor",
    "ViewMode": "NoDisplay",
    "Vehicles": {"Drone_1": {"VehicleType": "SimpleFlight", "AutoCreate": True}},
}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--scene_sh', required=True,
                    help='path to a UE4 scene launcher .sh used for probing')
    ap.add_argument('--settle', type=int, default=12,
                    help='seconds between nvidia-smi polls while UE4 boots')
    ap.add_argument('--timeout', type=int, default=90,
                    help='max seconds to wait for one adapter to appear')
    ap.add_argument('--force', action='store_true',
                    help='re-run calibration even if a cache exists')
    args = ap.parse_args()

    if not os.path.exists(args.scene_sh):
        print(f'scene launcher not found: {args.scene_sh}', file=sys.stderr)
        return 2

    cache = cache_path_for_host()
    if cache.exists() and not args.force:
        print(f'calibration cache already exists: {cache}')
        print(json.loads(cache.read_text()))
        return 0

    n = _smi_gpu_count()
    print(f'host={socket.gethostname()}  physical GPUs={n}')

    tmp_settings = CACHE_DIR / '_calib_settings.json'
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_settings.write_text(json.dumps(_MIN_SETTINGS))

    adapter_to_phys = {}
    for adapter in range(n):
        phys = _probe_one_adapter(args.scene_sh, str(tmp_settings), adapter,
                                  args.settle, args.timeout)
        if phys < 0:
            print(f'  adapter {adapter}: FAILED to detect placement', file=sys.stderr)
        else:
            print(f'  adapter {adapter} -> physical GPU {phys}')
            adapter_to_phys[adapter] = phys

    # invert to physical GPU index -> GraphicsAdapter index (what the server needs)
    phys_to_adapter = {phys: adapter for adapter, phys in adapter_to_phys.items()}
    if len(phys_to_adapter) != n:
        print(f'WARNING: only mapped {len(phys_to_adapter)}/{n} GPUs; '
              f'unmapped GPUs will fall back to identity', file=sys.stderr)

    cache.write_text(json.dumps(phys_to_adapter, indent=2, sort_keys=True))
    print(f'wrote {cache}')
    print(json.dumps(phys_to_adapter, indent=2, sort_keys=True))
    try:
        tmp_settings.unlink()
    except OSError:
        pass
    return 0


if __name__ == '__main__':
    sys.exit(main())

import os
from pathlib import Path
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="None of the inputs have requires_grad=True")
import time
import json
import shutil
import random
import contextlib
import tempfile
import argparse
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from utils.logger import logger

# Set up the task log before model imports so startup failures are recorded.
# Full argument parsing still happens in common.param.
_log_parser = argparse.ArgumentParser(add_help=False)
_log_parser.add_argument('--eval_save_path')
_log_args, _ = _log_parser.parse_known_args()
if _log_args.eval_save_path:
    logger.add_filehandler(Path(_log_args.eval_save_path) / 'distance.log')
logger.info('Evaluation process started | PID: %s', os.getpid(), extra={'file_only': True})

# ── Capture all loading-phase output (fd 1/2) ────────────────────────────
# Heavy imports below (deepspeed / transformers / torch) write banners and
# warnings directly to fd 1/2, before __main__ ever runs. Redirect both fds
# to a temp buffer now so the terminal stays clean; _stop_load_capture()
# restores them and saves the buffer to the task log. On any uncaught error the
# excepthook dumps the buffer first so the traceback context is not lost.
_LOAD_SAVED_OUT = os.dup(1)
_LOAD_SAVED_ERR = os.dup(2)
_LOAD_BUF = tempfile.TemporaryFile(mode='w+b')
os.dup2(_LOAD_BUF.fileno(), 1)
os.dup2(_LOAD_BUF.fileno(), 2)


def _restore_load_fds():
    sys.stdout.flush()
    sys.stderr.flush()
    os.dup2(_LOAD_SAVED_OUT, 1)
    os.dup2(_LOAD_SAVED_ERR, 2)


def _dump_load_buffer():
    _LOAD_BUF.seek(0)
    data = _LOAD_BUF.read()
    if data:
        os.write(_LOAD_SAVED_ERR, data)


def _save_load_buffer():
    _LOAD_BUF.seek(0)
    output = _LOAD_BUF.read().decode('utf-8', errors='replace')
    output = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', output).replace('\r', '\n')
    # Logger records are already saved; retain the remaining package output.
    own_record = re.compile(r'^(?:-?\d+ - )?\d{4}-\d{2}-\d{2} .* - (?:DEBUG|INFO|WARNING|ERROR|CRITICAL) - \S+:\d+ - ')
    output = '\n'.join(line for line in output.splitlines() if line.strip() and not own_record.match(line))
    if output:
        logger.info('Initialization output:\n%s', output, extra={'file_only': True})


def _runtime_excepthook(exc_type, exc_value, exc_tb):
    if issubclass(exc_type, KeyboardInterrupt):
        logger.warning('Evaluation interrupted by user.', extra={'file_only': True})
    else:
        logger.critical('Unhandled evaluation exception.', exc_info=(exc_type, exc_value, exc_tb), extra={'file_only': True})
    sys.__excepthook__(exc_type, exc_value, exc_tb)


def _load_excepthook(exc_type, exc_value, exc_tb):
    _restore_load_fds()
    _dump_load_buffer()
    _save_load_buffer()
    _runtime_excepthook(exc_type, exc_value, exc_tb)


sys.excepthook = _load_excepthook


def _stop_load_capture():
    """Restore terminal output and save captured initialization messages."""
    _restore_load_fds()
    _save_load_buffer()
    sys.excepthook = _runtime_excepthook
    _LOAD_BUF.close()


def _step(msg: str):
    """Print a loading-progress line to the real terminal even while fd 1/2 are
    captured. Only rank-0 (task_index 0) prints, so the four parallel tasks
    don't emit four copies."""
    logger.info('STEP: %s', msg, extra={'file_only': True})
    if getattr(args, 'task_index', 0) != 0:
        return
    os.write(_LOAD_SAVED_OUT, f"STEP: {msg}\n".encode())


import cv2
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import tqdm

from utils.utils import *
from src.model_wrapper.travel_llm import TravelModelWrapper
from src.model_wrapper.base_model import BaseModelWrapper
from src.common.param import args, model_args, data_args
from env_uav import AirVLNENV
from assist import Assist
from src.vlnce_src.closeloop_util import EvalBatchState, BatchIterator, setup, CheckPort, initialize_env_eval, is_dist_avail_and_initialized

def _draw_separator_when_all_connected(eval_save_path: str, total_tasks: int, sep_position: int):
    """Register this task as connected; the last task to register draws the separator."""
    import fcntl
    run_dir = os.path.dirname(eval_save_path.rstrip('/'))
    flag = os.path.join(run_dir, '.traveluav_connected')
    with open(flag, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        seen = set(l.strip() for l in f if l.strip())
        seen.add(str(args.task_index))
        f.seek(0); f.truncate()
        f.write('\n'.join(seen) + '\n')
        count = len(seen)
        fcntl.flock(f, fcntl.LOCK_UN)
    if count >= total_tasks:
        try:
            os.unlink(flag)
        except OSError:
            pass
        # All tasks have connected to their simulator at this point.
        # Trailing \x1b[K clears leftover chars from a bar previously on this row.
        tqdm.tqdm.write("STEP: connected to simulator done\x1b[K")
        # Trailing \x1b[K clears any leftover chars from a bar previously
        # rendered on this row (e.g. "| 0/14 [00:00<?]").
        _sep = tqdm.tqdm(bar_format="{desc}", desc="─" * 80 + "\x1b[K", position=sep_position, leave=True)
        _sep.close()


def _announce_load_done_when_all_ready(eval_save_path: str, total_tasks: int):
    """Barrier: block until every task has loaded, so all progress bars appear
    together. The last task to arrive prints the summary and releases the rest."""
    import fcntl
    run_dir = os.path.dirname(eval_save_path.rstrip('/'))
    flag = os.path.join(run_dir, '.traveluav_loaded')
    released = os.path.join(run_dir, '.traveluav_released')
    with open(flag, 'a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        seen = set(l.strip() for l in f if l.strip())
        seen.add(str(args.task_index))
        f.seek(0); f.truncate()
        f.write('\n'.join(seen) + '\n')
        count = len(seen)
        fcntl.flock(f, fcntl.LOCK_UN)
    if count >= total_tasks:
        try:
            os.unlink(flag)
        except OSError:
            pass
        print(f"Models loaded for all {total_tasks} tasks.", flush=True)
        with open(released, 'w') as rf:
            rf.write('1')
    else:
        # Wait until the last task releases the barrier.
        while not os.path.exists(released):
            time.sleep(0.3)


def eval(model_wrapper: BaseModelWrapper, assist: Assist, eval_env: AirVLNENV, eval_save_dir, gpu_id: int = 0):
    model_wrapper.eval()

    with torch.no_grad():
        dataset = BatchIterator(eval_env)
        end_iter = len(dataset)
        logger.info('Evaluation started | GPU: %s | Trajectories: %s', gpu_id, end_iter, extra={'file_only': True})
        pbar = tqdm.tqdm(total=end_iter, desc=f"GPU {gpu_id}", position=args.task_index, leave=True, dynamic_ncols=True)

        _sep_drawn = False
        while True:
            env_batchs = eval_env.next_minibatch()  # Connected! messages fire here
            if env_batchs is None:
                break
            if not _sep_drawn:
                _draw_separator_when_all_connected(eval_save_dir, args.total_tasks, args.total_tasks)
                _sep_drawn = True
            # Resetting the environment logs the initial position, so mark each trajectory first.
            for number, item in enumerate(env_batchs, start=int(pbar.n) + 1):
                logger.info(
                    '========== Trajectory start %d/%d | Map: %s | trajectory_ID: %s ==========',
                    number, end_iter, item['map_name'], item['seq_name'],
                    extra={'file_only': True},
                )
            batch_state = EvalBatchState(batch_size=eval_env.batch_size, env_batchs=env_batchs, env=eval_env, assist=assist)

            pbar.update(n=eval_env.batch_size)

            inputs, rot_to_targets = model_wrapper.prepare_inputs(batch_state.episodes, batch_state.target_positions)

            for t in range(int(args.maxWaypoints) + 1):
                pbar.set_postfix_str(f"Step: {t}  Completed: {pbar.n - 1} / {end_iter}", refresh=True)
                logger.info('Step: %s    Completed: %s / %s',
                            t, int(pbar.n) - eval_env.batch_size, end_iter, extra={'file_only': True})

                is_terminate = batch_state.check_batch_termination(t)
                if is_terminate:
                    break

                refined_waypoints = model_wrapper.run(inputs=inputs, episodes=batch_state.episodes, rot_to_targets=rot_to_targets)
                eval_env.makeActions(refined_waypoints)
                outputs = eval_env.get_obs()
                batch_state.update_from_env_output(outputs)

                batch_state.predict_dones = model_wrapper.predict_done(
                    batch_state.episodes,
                    batch_state.object_infos,
                    batch_state.map_names,
                    batch_state.object_names,
                    [os.path.basename(p) for p in batch_state.ori_data_dirs],
                    t,
                )

                batch_state.update_metric()

                assist_notices = batch_state.get_assist_notices()
                inputs, _ = model_wrapper.prepare_inputs(batch_state.episodes, batch_state.target_positions, assist_notices)

        pbar.set_postfix_str(f"Completed: {pbar.n} / {end_iter}  ✓ ALL DONE", refresh=True)
        logger.info('Evaluation completed | Completed: %s / %s', pbar.n, end_iter, extra={'file_only': True})
        pbar.disable = True  # suppress tqdm's atexit cursor moves so other bars don't redraw


if __name__ == "__main__":

    eval_save_path = args.eval_save_path
    eval_json_path = args.eval_json_path
    dataset_path = args.dataset_path

    if not os.path.exists(eval_save_path):
        os.makedirs(eval_save_path)

    logger.info('Evaluation configuration | GPU: %s | Max steps: %s | MASV enabled: %s | MASV threshold: %s | TDFS steps: %s | TDFS grid: %s | TDFS threshold: %s',
                args.gpu_id, args.maxWaypoints, args.memory_enable, args.memory_match_threshold,
                model_args.history_image_steps, model_args.history_block_grid,
                model_args.history_similarity_threshold, extra={'file_only': True})

    # fd 1/2 are already redirected to the load buffer (see module top).
    setup()

    assert CheckPort(), 'error port'
    _step("simulator server ready done")

    eval_env = initialize_env_eval(dataset_path=dataset_path, save_path=eval_save_path, eval_json_path=eval_json_path, activate_maps=args.activate_maps)
    _step("trajectory set loaded done")

    if is_dist_avail_and_initialized():
        torch.distributed.destroy_process_group()

    args.DistributedDataParallel = False

    model_wrapper = TravelModelWrapper(model_args=model_args, data_args=data_args, step_cb=_step)

    assist = Assist(always_help=args.always_help, use_gt=args.use_gt)

    _stop_load_capture()  # loading done — restore terminal, discard buffer

    _announce_load_done_when_all_ready(eval_save_path, args.total_tasks)

    eval(model_wrapper=model_wrapper,
         assist=assist,
         eval_env=eval_env,
         eval_save_dir=eval_save_path,
         gpu_id=args.gpu_id)

    eval_env.delete_VectorEnvUtil()

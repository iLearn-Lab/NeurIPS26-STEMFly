"""Wall-clock timer for the closed-loop eval step (see src/vlnce_src/eval.py).

Disabled until configure() gets a non-empty path; every call is then a no-op.
When enabled, one JSON line is appended per record. Times are in ms.

  kind=config       run settings, written once at start.
  kind=reset        episode setup of episode ep.
                    total = sum(RESET_PARTS) + reset_other: reset_next_batch,
                    reset_state (EvalBatchState: scene switch + initial obs),
                    reset_prep (inputs of step 0, with its prep_* keys).
                    Inside reset_state: reset_change_env / reset_set_traj /
                    reset_set_obj, plus reset_relaunch only when the scene was
                    relaunched, and the obs_* keys of the initial obs.
  kind=step         decision step t of episode ep.
                    total = sum(STEP_PARTS) + other, where other is the
                    residual (termination check other_term, depth collision
                    check, metric update, assist notice, logging).
                    policy_prep builds the inputs of step t+1.
  kind=episode_end  the iteration that ends the episode; t = steps executed,
                    other_term holds the termination check and trajectory saving.

Values recorded per env (act_*, obs_*_rpc, obs_*_decode, llm_n_img) are a
scalar when batchSize is 1, otherwise a list. With batchSize > 1 the lists of
one thread-recorded group (act_*, obs_img_*, obs_rec_*) share one order, the
order in which the threads finished, not the env index.
A record still open at interpreter exit (e.g. a crash) is written with
incomplete=true.
"""
import atexit
import json
import threading
import time
from contextlib import contextmanager

STEP_PARTS = ('policy_prep', 'policy_llm', 'policy_traj', 'stop_total', 'act_total', 'obs_total')
RESET_PARTS = ('reset_next_batch', 'reset_state', 'reset_prep')


def _clean(value):
    if isinstance(value, (list, tuple)):
        value = [_clean(v) for v in value]
        return value[0] if len(value) == 1 else value
    if isinstance(value, float):
        return round(value, 3)
    return value


def _to_builtin(obj):
    return obj.item() if hasattr(obj, 'item') else str(obj)


class StepTimer:
    def __init__(self):
        self._fh = None
        self._rec = None
        self._t0 = 0.0
        self._lock = threading.Lock()

    @property
    def enabled(self):
        return self._fh is not None

    def configure(self, path):
        if not path or self._fh is not None:
            return
        self._fh = open(path, 'a', buffering=1, encoding='utf-8')
        atexit.register(self._flush_incomplete)

    def write_meta(self, kind, **meta):
        if self._fh is None:
            return
        self._write({'kind': kind, **meta})

    def begin(self, kind, **meta):
        if self._fh is None:
            return
        self._rec = {'kind': kind, **meta}
        self._t0 = time.perf_counter()

    def discard(self):
        self._rec = None

    def add(self, key, value):
        """Accumulate a number into the open record."""
        rec = self._rec
        if rec is None:
            return
        with self._lock:
            rec[key] = rec.get(key, 0) + value

    def put(self, **values):
        """Append one per-env value per key, atomically (safe from worker threads)."""
        rec = self._rec
        if rec is None:
            return
        with self._lock:
            for key, value in values.items():
                rec.setdefault(key, []).append(value)

    @contextmanager
    def section(self, key):
        """Accumulate the elapsed ms of the with-block into key."""
        if self._rec is None:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.add(key, (time.perf_counter() - t0) * 1e3)

    def end(self, residual_key=None, parts=(), **meta):
        rec = self._rec
        if rec is None:
            return
        self._rec = None
        rec.update(meta)
        rec['total'] = (time.perf_counter() - self._t0) * 1e3
        if residual_key is not None:
            rec[residual_key] = rec['total'] - sum(rec.get(k, 0) for k in parts)
        self._write(rec)

    def _write(self, rec):
        out = {k: _clean(v) for k, v in rec.items()}
        self._fh.write(json.dumps(out, ensure_ascii=False, default=_to_builtin) + '\n')

    def _flush_incomplete(self):
        rec = self._rec
        if rec is None or self._fh is None:
            return
        self._rec = None
        rec['incomplete'] = True
        rec['total'] = (time.perf_counter() - self._t0) * 1e3
        self._write(rec)


step_timer = StepTimer()

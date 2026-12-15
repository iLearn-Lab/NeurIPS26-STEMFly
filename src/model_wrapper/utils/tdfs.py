"""Visual history selection for append-only episodes with sparse RGB observations."""
from collections import deque
from typing import Dict, List

import numpy as np


def _extract_block_vectors_from_image(image: np.ndarray, block_grid: int) -> List[np.ndarray]:
    image_arr = np.asarray(image, dtype=np.float32)
    if image_arr.ndim == 3:
        image_arr = image_arr.mean(axis=2)
    h, w = image_arr.shape[:2]
    grid = max(1, int(block_grid))
    row_edges = np.linspace(0, h, num=grid + 1, dtype=int)
    col_edges = np.linspace(0, w, num=grid + 1, dtype=int)

    block_vectors = []
    for row in range(grid):
        r0, r1 = row_edges[row], row_edges[row + 1]
        for col in range(grid):
            c0, c1 = col_edges[col], col_edges[col + 1]
            block = image_arr[r0:r1, c0:c1]
            if block.size == 0:
                block = np.zeros((1, 1), dtype=np.float32)
            block_vectors.append(block.reshape(-1).astype(np.float32))
    return block_vectors


def _step_min_block_cosine_similarity(step_a: Dict, step_b: Dict, block_grid: int) -> float:
    rgb_a = step_a.get('rgb', None)
    rgb_b = step_b.get('rgb', None)
    if rgb_a is None or rgb_b is None:
        return 1.0

    min_cosine = 1.0
    cam_count = min(len(rgb_a), len(rgb_b))
    if cam_count == 0:
        return 1.0

    for cam_idx in range(cam_count):
        blocks_a = _extract_block_vectors_from_image(rgb_a[cam_idx], block_grid)
        blocks_b = _extract_block_vectors_from_image(rgb_b[cam_idx], block_grid)
        block_count = min(len(blocks_a), len(blocks_b))
        for block_idx in range(block_count):
            vec_a = blocks_a[block_idx]
            vec_b = blocks_b[block_idx]
            norm_a = float(np.linalg.norm(vec_a)) + 1e-8
            norm_b = float(np.linalg.norm(vec_b)) + 1e-8
            cosine = float(np.dot(vec_a, vec_b) / (norm_a * norm_b))
            cosine = max(-1.0, min(1.0, cosine))
            if cosine < min_cosine:
                min_cosine = cosine
    return min_cosine


class FifoHistory:
    """One queue per batch slot. The current frame stays outside the queue."""

    def __init__(self, image_steps, block_grid, threshold):
        self.history = deque(maxlen=max(0, image_steps - 1))
        self.block_grid = block_grid
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.history.clear()
        self.count = 0
        self.first = self.tail = self.current = None

    def select(self, episodes):
        # Rebuild on a new episode, rollback or replacement of the prior tail.
        if self.count and (len(episodes) < self.count or episodes[0] is not self.first
                           or episodes[self.count - 1] is not self.tail):
            self.reset()

        for index in range(self.count, len(episodes)):
            step = episodes[index]
            if step.get("rgb") is None:
                continue
            candidate = self.current
            if candidate is not None and self.history.maxlen:
                if len(self.history) < self.history.maxlen or all(
                    _step_min_block_cosine_similarity(
                        episodes[candidate], episodes[old], self.block_grid
                    ) <= self.threshold for old in self.history
                ):
                    # A full deque drops only its oldest accepted frame.
                    self.history.append(candidate)
            self.current = index

        self.count = len(episodes)
        if self.count:
            self.first, self.tail = episodes[0], episodes[-1]
        return [] if self.current is None else [*self.history, self.current]


class IncrementalHistory:
    """Cache admitted frames in legacy replacement order, one instance per slot.

    Existing observations must stay unchanged while an episode grows. Call
    reset() after editing past frames in place. Repeated input is a no-op.
    """

    def __init__(self, image_steps, block_grid, threshold):
        self.capacity = max(0, int(image_steps) - 1)
        self.block_grid = block_grid
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.history = []
        self.count = 0
        self.first = self.tail = self.current = None

    def _features(self, step):
        return [[(v, float(np.linalg.norm(v)) + 1e-8)
                 for v in _extract_block_vectors_from_image(image, self.block_grid)]
                for image in step['rgb']]

    @staticmethod
    def _similarity(a, b):
        minimum = 1.0
        for camera_a, camera_b in zip(a, b):
            for (x, nx), (y, ny) in zip(camera_a, camera_b):
                cosine = float(np.dot(x, y) / (nx * ny))
                minimum = min(minimum, max(-1.0, min(1.0, cosine)))
        return minimum

    def _accept(self, index, step):
        features = self._features(step)
        if len(self.history) < self.capacity:
            self.history.append((index, features))
            return
        scores = []
        for _, previous in self.history:
            score = self._similarity(features, previous)
            if score > self.threshold:
                return
            scores.append(score)
        # Preserve the original slot order for ties. Sort only at output.
        self.history[int(np.argmax(scores))] = (index, features)

    def select(self, episodes):
        if self.count and (
            len(episodes) < self.count
            or episodes[0] is not self.first
            or episodes[self.count - 1] is not self.tail
        ):
            self.reset()
        for index in range(self.count, len(episodes)):
            if episodes[index].get('rgb') is None:
                continue
            # The preceding RGB frame becomes eligible only once a new
            # current frame exists. Sensor-only steps do not advance TDFS.
            if self.current is not None and self.capacity:
                self._accept(self.current, episodes[self.current])
            self.current = index
        self.count = len(episodes)
        if self.count:
            self.first, self.tail = episodes[0], episodes[-1]
        if self.current is None:
            return []
        return sorted(i for i, _ in self.history) + [self.current]

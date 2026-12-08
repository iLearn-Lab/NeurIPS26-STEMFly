import json
import os
import re
import time
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image


@dataclass
class MemoryEntry:
    file: str
    raw_file: str
    score: float
    timestamp: float


class ObjectMemoryBank:
    def __init__(self, root_dir: str, max_per_object: int = 5, match_threshold: float = 0.4):
        self.root_dir = root_dir
        self.max_per_object = max_per_object
        self.match_threshold = match_threshold

    @staticmethod
    def sanitize_name(name: str) -> str:
        if name is None:
            return "unknown"
        name = str(name).strip()
        if not name:
            return "unknown"
        return re.sub(r"[^0-9a-zA-Z_\-\u4e00-\u9fff]", "_", name)

    @staticmethod
    def extract_object_name_from_instruction(instruction: str) -> str:
        if not instruction:
            return "unknown"
        text = instruction.strip().replace("\n", " ")

        patterns = [
            r"find\s+(?:the\s+)?([a-zA-Z0-9_\- ]+?)(?:\.|,|$)",
            r"locate\s+(?:the\s+)?([a-zA-Z0-9_\- ]+?)(?:\.|,|$)",
            r"go to\s+(?:the\s+)?([a-zA-Z0-9_\- ]+?)(?:\.|,|$)",
            r"navigate to\s+(?:the\s+)?([a-zA-Z0-9_\- ]+?)(?:\.|,|$)",
            r"前往([\u4e00-\u9fffA-Za-z0-9_\- ]+?)(?:。|，|$)",
            r"找到([\u4e00-\u9fffA-Za-z0-9_\- ]+?)(?:。|，|$)",
        ]

        for pattern in patterns:
            match = re.search(pattern, text, flags=re.IGNORECASE)
            if match:
                candidate = match.group(1).strip(" .,")
                if candidate:
                    return candidate

        return "unknown"

    def _object_dir(self, map_name: str, object_name: str) -> str:
        map_name = self.sanitize_name(map_name)
        object_name = self.sanitize_name(object_name)
        return os.path.join(self.root_dir, map_name, object_name)

    @staticmethod
    def _meta_file(obj_dir: str) -> str:
        return os.path.join(obj_dir, "meta.json")

    def _load_entries(self, obj_dir: str) -> List[MemoryEntry]:
        meta_path = self._meta_file(obj_dir)
        if not os.path.exists(meta_path):
            return []
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            entries = []
            for item in raw:
                entries.append(
                    MemoryEntry(
                        file=item["file"],
                        raw_file=item.get("raw_file", ""),
                        score=float(item["score"]),
                        timestamp=float(item["timestamp"]),
                    )
                )
            return entries
        except Exception:
            return []

    def _save_entries(self, obj_dir: str, entries: List[MemoryEntry]):
        meta_path = self._meta_file(obj_dir)
        payload = [
            {
                "file": e.file,
                "raw_file": e.raw_file,
                "score": e.score,
                "timestamp": e.timestamp,
            }
            for e in entries
        ]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _clip_box(box: np.ndarray, width: int, height: int) -> Tuple[int, int, int, int]:
        x1, y1, x2, y2 = [int(v) for v in box]
        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))
        if x2 <= x1:
            x2 = min(width - 1, x1 + 1)
        if y2 <= y1:
            y2 = min(height - 1, y1 + 1)
        return x1, y1, x2, y2

    @staticmethod
    def _crop_by_box(rgb: np.ndarray, box: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        x1, y1, x2, y2 = ObjectMemoryBank._clip_box(box, w, h)
        return rgb[y1:y2, x1:x2]

    @staticmethod
    def _image_similarity(crop_a: np.ndarray, crop_b: np.ndarray) -> float:
        if crop_a.size == 0 or crop_b.size == 0:
            return 0.0
        a = cv2.resize(crop_a, (96, 96), interpolation=cv2.INTER_AREA)
        b = cv2.resize(crop_b, (96, 96), interpolation=cv2.INTER_AREA)

        a = cv2.cvtColor(a, cv2.COLOR_RGB2HSV)
        b = cv2.cvtColor(b, cv2.COLOR_RGB2HSV)

        hist_a = cv2.calcHist([a], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist_b = cv2.calcHist([b], [0, 1], None, [32, 32], [0, 180, 0, 256])
        hist_a = cv2.normalize(hist_a, hist_a).flatten()
        hist_b = cv2.normalize(hist_b, hist_b).flatten()

        sim = float(np.dot(hist_a, hist_b) / (np.linalg.norm(hist_a) * np.linalg.norm(hist_b) + 1e-8))
        return max(0.0, min(1.0, sim))

    @staticmethod
    def _channel_order_candidates(image: np.ndarray) -> List[np.ndarray]:
        if image is None or image.size == 0:
            return []
        if image.ndim == 3 and image.shape[2] == 3:
            return [image, image[..., ::-1]]
        return [image]

    @staticmethod
    def _normalize_target_hw(target_hw):
        if target_hw is None:
            return None
        if isinstance(target_hw, (tuple, list)) and len(target_hw) >= 2:
            h = int(target_hw[0])
            w = int(target_hw[1])
        elif isinstance(target_hw, (int, float)):
            h = int(target_hw)
            w = int(target_hw)
        else:
            return None
        if h <= 0 or w <= 0:
            return None
        return h, w

    @staticmethod
    def _resize_image_if_needed(image: np.ndarray, target_hw):
        if image is None:
            return None
        normalized_hw = ObjectMemoryBank._normalize_target_hw(target_hw)
        if normalized_hw is None:
            return image
        target_h, target_w = normalized_hw
        cur_h, cur_w = image.shape[:2]
        if cur_h == target_h and cur_w == target_w:
            return image
        interpolation = cv2.INTER_AREA if (target_h < cur_h or target_w < cur_w) else cv2.INTER_LINEAR
        return cv2.resize(image, (target_w, target_h), interpolation=interpolation)

    def ingest_success_traj_last3_downcam(
        self,
        success_traj_dir: str,
        map_name: str,
        object_name: str,
        detect_prompt: str,
        dino_monitor,
        target_hw=None,
    ):
        ingest_stats = {
            "selected_frames": 0,
            "added_count": 0,
            "both_cam_no_box": 0,
        }
        if detect_prompt is None or str(detect_prompt).strip() == "":
            detect_prompt = object_name
        down_dir = os.path.join(success_traj_dir, "downcamera")
        front_dir = os.path.join(success_traj_dir, "frontcamera")
        if (not os.path.isdir(down_dir)) and (not os.path.isdir(front_dir)):
            return ingest_stats

        obj_dir = self._object_dir(map_name, object_name)
        os.makedirs(obj_dir, exist_ok=True)

        entries = self._load_entries(obj_dir)

        down_image_files = sorted([x for x in os.listdir(down_dir) if x.lower().endswith(".png")]) if os.path.isdir(down_dir) else []
        front_image_files = sorted([x for x in os.listdir(front_dir) if x.lower().endswith(".png")]) if os.path.isdir(front_dir) else []
        if len(down_image_files) == 0 and len(front_image_files) == 0:
            return ingest_stats

        selected_files = down_image_files[-3:] if len(down_image_files) > 0 else front_image_files[-3:]
        ingest_stats["selected_frames"] = len(selected_files)

        prompt_candidates = []
        for prompt in [detect_prompt, object_name]:
            text = str(prompt).strip() if prompt is not None else ""
            if text and text.lower() not in [p.lower() for p in prompt_candidates]:
                prompt_candidates.append(text)
                tokens = text.split()
                if len(tokens) >= 2:
                    noun = tokens[-1].strip()
                    if noun and noun.lower() not in [p.lower() for p in prompt_candidates]:
                        prompt_candidates.append(noun)
        if len(prompt_candidates) == 0:
            prompt_candidates = ["object"]

        def _frame_index(name: str):
            stem, _ = os.path.splitext(name)
            try:
                return int(stem)
            except Exception:
                return None

        front_index_name = {}
        for front_name in front_image_files:
            idx = _frame_index(front_name)
            if idx is not None:
                front_index_name[idx] = front_name

        def _choose_front_name(target_name: str):
            if target_name in front_image_files:
                return target_name
            if len(front_image_files) == 0:
                return None
            target_idx = _frame_index(target_name)
            if target_idx is None or len(front_index_name) == 0:
                return front_image_files[-1]
            nearest_idx = min(front_index_name.keys(), key=lambda k: abs(k - target_idx))
            return front_index_name[nearest_idx]

        def _detect_best(rgb_image: np.ndarray):
            if rgb_image is None:
                return None, None
            best_box = None
            best_score = -1.0
            for prompt in prompt_candidates:
                boxes, logits = dino_monitor.detect(
                    Image.fromarray(rgb_image),
                    prompt,
                )
                if len(boxes) == 0 or len(logits) == 0:
                    continue
                max_idx = int(np.argmax(logits[:len(boxes)]))
                score = float(logits[max_idx])
                if score > best_score:
                    best_score = score
                    best_box = boxes[max_idx]
            if best_box is None:
                return None, None
            return best_box, best_score

        def _save_entry(rgb_image: np.ndarray, crop_image: np.ndarray, base_name: str, score: float):
            ts = time.time()
            unique_key = f"{int(ts * 1000)}_{base_name}"
            crop_name = f"mem_crop_{unique_key}.png"
            raw_name = f"mem_raw_{unique_key}.png"
            crop_path = os.path.join(obj_dir, crop_name)
            raw_path = os.path.join(obj_dir, raw_name)
            normalized_raw = self._resize_image_if_needed(rgb_image, (256, 256))
            cv2.imwrite(crop_path, cv2.cvtColor(crop_image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(raw_path, cv2.cvtColor(normalized_raw, cv2.COLOR_RGB2BGR))
            entries.append(MemoryEntry(file=crop_name, raw_file=raw_name, score=float(score), timestamp=ts))

        for image_name in selected_files:
            down_rgb = None
            front_rgb = None
            if os.path.isdir(down_dir):
                down_path = os.path.join(down_dir, image_name)
                down_bgr = cv2.imread(down_path)
                if down_bgr is not None:
                    down_rgb = cv2.cvtColor(down_bgr, cv2.COLOR_BGR2RGB)

            if os.path.isdir(front_dir):
                front_name = _choose_front_name(image_name)
                if front_name is not None:
                    front_path = os.path.join(front_dir, front_name)
                    front_bgr = cv2.imread(front_path)
                    if front_bgr is not None:
                        front_rgb = cv2.cvtColor(front_bgr, cv2.COLOR_BGR2RGB)

            chosen_rgb = None
            chosen_crop = None
            chosen_score = 0.0

            if down_rgb is not None:
                best_box, best_score = _detect_best(down_rgb)
                if best_box is not None:
                    chosen_crop = self._crop_by_box(down_rgb, best_box)
                    chosen_rgb = down_rgb
                    chosen_score = float(best_score)

            if (chosen_crop is None or chosen_crop.size == 0) and front_rgb is not None:
                best_box, best_score = _detect_best(front_rgb)
                if best_box is not None:
                    chosen_crop = self._crop_by_box(front_rgb, best_box)
                    chosen_rgb = front_rgb
                    chosen_score = float(best_score)

            if chosen_crop is not None and chosen_crop.size > 0 and chosen_rgb is not None:
                _save_entry(chosen_rgb, chosen_crop, image_name, chosen_score)
                ingest_stats["added_count"] += 1
                continue

            ingest_stats["both_cam_no_box"] += 1

        entries = sorted(entries, key=lambda e: e.score, reverse=True)
        if len(entries) > self.max_per_object:
            to_remove = entries[self.max_per_object:]
            entries = entries[: self.max_per_object]
            for item in to_remove:
                remove_path = os.path.join(obj_dir, item.file)
                if os.path.exists(remove_path):
                    os.remove(remove_path)
                if item.raw_file:
                    remove_raw_path = os.path.join(obj_dir, item.raw_file)
                    if os.path.exists(remove_raw_path):
                        os.remove(remove_raw_path)

        self._save_entries(obj_dir, entries)
        return ingest_stats

    def match_current_step(
        self,
        rgb_images: List[np.ndarray],
        map_name: str,
        object_name: str,
        detect_prompt: str,
        dino_monitor,
    ) -> Tuple[bool, float, bool]:
        if detect_prompt is None or str(detect_prompt).strip() == "":
            detect_prompt = object_name
        obj_dir = self._object_dir(map_name, object_name)
        entries = self._load_entries(obj_dir)
        if len(entries) == 0:
            return False, 0.0, False

        memory_crops = []
        for entry in entries:
            file_path = os.path.join(obj_dir, entry.file)
            if not os.path.exists(file_path):
                continue
            bgr = cv2.imread(file_path)
            if bgr is None:
                continue
            memory_crops.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if len(memory_crops) == 0:
            return False, 0.0, False

        best_score = 0.0
        for rgb in rgb_images:
            boxes, logits = dino_monitor.detect(Image.fromarray(rgb), detect_prompt)
            if len(boxes) == 0:
                continue

            for box_idx, box in enumerate(boxes):
                crop = self._crop_by_box(rgb, box)
                if crop.size == 0:
                    continue

                dino_conf = float(logits[box_idx])
                for memory_crop in memory_crops:
                    sim = self._image_similarity(crop, memory_crop)
                    fused_score = 0.5 * sim + 0.5 * dino_conf
                    if fused_score > best_score:
                        best_score = fused_score

        return best_score >= self.match_threshold, best_score, True

    def match_detected_crops(
        self,
        detected_crops: List[np.ndarray],
        map_name: str,
        object_name: str,
        threshold_override: float = None,
    ) -> Tuple[bool, float, bool]:
        obj_dir = self._object_dir(map_name, object_name)
        entries = self._load_entries(obj_dir)
        if len(entries) == 0:
            return False, 0.0, False

        threshold_to_use = self.match_threshold if threshold_override is None else float(threshold_override)

        memory_crops = []
        for entry in entries:
            file_path = os.path.join(obj_dir, entry.file)
            if not os.path.exists(file_path):
                continue
            bgr = cv2.imread(file_path)
            if bgr is None:
                continue
            memory_crops.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

        if len(memory_crops) == 0:
            return False, 0.0, False

        if len(detected_crops) == 0:
            return False, 0.0, True

        best_score = 0.0
        for detected_crop in detected_crops:
            if detected_crop is None or detected_crop.size == 0:
                continue
            detected_candidates = self._channel_order_candidates(detected_crop)
            for memory_crop in memory_crops:
                memory_candidates = self._channel_order_candidates(memory_crop)
                local_best = 0.0
                for det_img in detected_candidates:
                    for mem_img in memory_candidates:
                        sim = self._image_similarity(det_img, mem_img)
                        if sim > local_best:
                            local_best = sim
                if local_best > best_score:
                    best_score = local_best
                if local_best >= threshold_to_use:
                    return True, best_score, True

        return False, best_score, True

    def ingest_success_evidence_crop(
        self,
        map_name: str,
        object_name: str,
        crop_rgb: np.ndarray,
        raw_rgb: np.ndarray,
        score: float = 1.0,
        source_tag: str = "success_evidence",
        target_hw=None,
    ) -> bool:
        if crop_rgb is None or raw_rgb is None:
            return False
        if crop_rgb.size == 0 or raw_rgb.size == 0:
            return False

        obj_dir = self._object_dir(map_name, object_name)
        os.makedirs(obj_dir, exist_ok=True)
        entries = self._load_entries(obj_dir)

        ts = time.time()
        unique_key = f"{int(ts * 1000)}_{source_tag}"
        crop_name = f"mem_crop_{unique_key}.png"
        raw_name = f"mem_raw_{unique_key}.png"
        crop_path = os.path.join(obj_dir, crop_name)
        raw_path = os.path.join(obj_dir, raw_name)

        normalized_raw = self._resize_image_if_needed(raw_rgb, (256, 256))
        cv2.imwrite(crop_path, cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(raw_path, cv2.cvtColor(normalized_raw, cv2.COLOR_RGB2BGR))

        entries.append(MemoryEntry(file=crop_name, raw_file=raw_name, score=float(score), timestamp=ts))
        entries = sorted(entries, key=lambda e: e.score, reverse=True)
        if len(entries) > self.max_per_object:
            to_remove = entries[self.max_per_object:]
            entries = entries[: self.max_per_object]
            for item in to_remove:
                remove_path = os.path.join(obj_dir, item.file)
                if os.path.exists(remove_path):
                    os.remove(remove_path)
                if item.raw_file:
                    remove_raw_path = os.path.join(obj_dir, item.raw_file)
                    if os.path.exists(remove_raw_path):
                        os.remove(remove_raw_path)

        self._save_entries(obj_dir, entries)
        return True


_MEMORY_BANK = None


def get_memory_bank(root_dir: str, max_per_object: int, match_threshold: float) -> ObjectMemoryBank:
    global _MEMORY_BANK
    if _MEMORY_BANK is None:
        _MEMORY_BANK = ObjectMemoryBank(
            root_dir=root_dir,
            max_per_object=max_per_object,
            match_threshold=match_threshold,
        )
    return _MEMORY_BANK

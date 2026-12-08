import copy
import numpy as np
import math
import torch
import os
from PIL import Image
import json
from src.common.param import model_args, args
from src.vlnce_src.memory_bank import get_memory_bank
from src.vlnce_src.memory_match_thresholds import get_memory_match_threshold

# RGB_FOLDER = ['frontcamerarecord', 'downcamerarecord']

class DinoMonitor:
    _instance = None
    
    def __new__(cls):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def get_instance(cls):
        if not cls._instance:
            cls._instance = DinoMonitor()
            return cls._instance
        return cls._instance
        
    def __init__(self, device=0):
        self.dino_model = None
        self.init_dino_model(device)
        self.object_desc_dict = dict()
        self.init_object_dict()
        self.success_detection_cache = {}
        self.memory_bank = get_memory_bank(
            root_dir=args.memory_bank_root,
            max_per_object=args.memory_max_per_object,
            match_threshold=args.memory_match_threshold,
        )

    def _cache_success_evidence(self, trajectory_id, map_name, object_name, crop, raw, score):
        if trajectory_id is None:
            return
        if crop is None or raw is None:
            return
        if crop.size == 0 or raw.size == 0:
            return
        self.success_detection_cache[str(trajectory_id)] = {
            "map_name": map_name,
            "object_name": object_name,
            "crop": np.array(crop, copy=True),
            "raw": np.array(raw, copy=True),
            "score": float(score),
        }

    def pop_success_evidence(self, trajectory_id):
        if trajectory_id is None:
            return None
        return self.success_detection_cache.pop(str(trajectory_id), None)

    def get_success_evidence(self, trajectory_id):
        if trajectory_id is None:
            return None
        return self.success_detection_cache.get(str(trajectory_id), None)
        
    def init_object_dict(self):
        with open(args.object_name_json_path, 'r') as f:
            file = json.load(f)
            for item in file:
                self.object_desc_dict[item['object_name']] = item['object_desc']
    
    def init_dino_model(self, device):
        import src.model_wrapper.utils.GroundingDINO as GroundingDINO
        import sys
        from functools import partial
        sys.path.append(GroundingDINO.__path__[0])
        from src.model_wrapper.utils.GroundingDINO.groundingdino.util.inference import load_model, predict
        device = torch.device(device)
        model = load_model(model_args.groundingdino_config, model_args.groundingdino_model_path)
        model.to(device=device)
        self.dino_model = partial(predict, model=model)
    
    def get_dino_results(self, episode, obj_info, map_name=None, object_name=None, trajectory_id=None, eval_step=None):
        images = episode[-1]['rgb_record']
        depths = episode[-1]['depth_record']
        done = False
        detected_target_crops = []
        best_success_crop = None
        best_success_raw = None
        best_success_score = -1.0
        detect_prompt = obj_info if obj_info is not None else (object_name if object_name is not None else "object")
        
        for cam_idx in range(len(images)):
            img = images[cam_idx]
            depth = depths[cam_idx]
            target_detections = []
            boxes, logits = self.detect(img, detect_prompt)

            if len(boxes) > 0:
                for box_idx, point in enumerate(boxes):
                    point = list(map(int, point))
                    center_point = (int((point[0] + point[2]) / 2), int((point[1] + point[3]) / 2))
                    depth_data = int(depth[center_point[1], center_point[0]] / 2.55)
                    if depth_data < 18:
                        current_score = float(logits[box_idx])
                        target_detections.append((current_score, depth_data))
                        h, w = img.shape[:2]
                        x1 = max(0, min(w - 1, point[0]))
                        y1 = max(0, min(h - 1, point[1]))
                        x2 = max(0, min(w - 1, point[2]))
                        y2 = max(0, min(h - 1, point[3]))
                        if x2 <= x1:
                            x2 = min(w - 1, x1 + 1)
                        if y2 <= y1:
                            y2 = min(h - 1, y1 + 1)
                        crop = img[y1:y2, x1:x2]
                        if crop.size > 0:
                            detected_target_crops.append(crop)
                            if current_score > best_success_score:
                                best_success_score = current_score
                                best_success_crop = np.array(crop, copy=True)
                                best_success_raw = np.array(img, copy=True)

            if len(target_detections) > 0:
                done = True

        if args.memory_enable and args.memory_gate_done and done and best_success_crop is not None and best_success_raw is not None:
            self._cache_success_evidence(
                trajectory_id=trajectory_id,
                map_name=map_name,
                object_name=object_name,
                crop=best_success_crop,
                raw=best_success_raw,
                score=best_success_score,
            )

        if not args.memory_gate_done:
            return done

        if not args.memory_enable:
            return done

        if not done:
            return False

        if map_name is None or object_name is None:
            return done

        threshold_to_use, threshold_rule = get_memory_match_threshold(
            object_name=object_name,
            fallback_threshold=args.memory_match_threshold,
        )

        memory_match, best_score, has_memory = self.memory_bank.match_detected_crops(
            detected_crops=detected_target_crops,
            map_name=map_name,
            object_name=object_name,
            threshold_override=threshold_to_use,
        )
        try:
            log_file_path = args.memory_match_log_file
            log_dir = os.path.dirname(log_file_path)
            if log_dir:
                os.makedirs(log_dir, exist_ok=True)
            with open(log_file_path, "a") as f:
                f.write(
                    "MEMORY_MATCH "
                    f"traj={trajectory_id if trajectory_id is not None else 'unknown'} "
                    f"step={eval_step if eval_step is not None else -1} "
                    f"map={map_name} object={object_name} "
                    f"detected_crops={len(detected_target_crops)} "
                    f"has_memory={has_memory} "
                    f"best_score={best_score:.4f} "
                    f"threshold={float(threshold_to_use):.4f} "
                    f"threshold_rule={threshold_rule} "
                    f"passed={memory_match}\n"
                )
        except Exception:
            pass
        if not has_memory:
            return done

        return done and memory_match
    
    def detect(self, img, prompt, box_threshold=0.6, text_threshold=0.40):
        import groundingdino.datasets.transforms as T
        from groundingdino.util import box_ops
        
        img_src = copy.deepcopy(np.array(img))
        img = Image.fromarray(img_src)
        transform = T.Compose(
        [   T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
        image_transformed, _ = transform(img, None)
        boxes, logits, phrases = self.dino_model(
            image=image_transformed,
            caption=prompt,
            box_threshold=box_threshold,
            text_threshold=text_threshold
        )
        logits = logits.detach().cpu().numpy()
        H, W, _ = img_src.shape
        boxes_xyxy = (box_ops.box_cxcywh_to_xyxy(boxes) * torch.Tensor([W, H, W, H])).cpu().numpy()
        filtered_boxes = []
        filtered_logits = []
        for idx, box in enumerate(boxes_xyxy):
            if (box[2] - box[0]) / W > 0.6 or (box[3] - box[1]) / H > 0.5:
                continue
            filtered_boxes.append(box)
            if idx < len(logits):
                filtered_logits.append(logits[idx])
        return filtered_boxes, np.asarray(filtered_logits)
    
dino_monitor = DinoMonitor.get_instance()

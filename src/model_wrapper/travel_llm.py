import os

import numpy as np
import torch

from src.model_wrapper.base_model import BaseModelWrapper
from src.model_wrapper.utils.tdfs import FifoHistory, IncrementalHistory
from src.model_wrapper.utils.travel_util import *
from src.vlnce_src.dino_monitor_online import DinoMonitor

class TravelModelWrapper(BaseModelWrapper):
    def __init__(self, model_args, data_args, step_cb=None):
        _cb = step_cb if step_cb is not None else (lambda *_: None)
        mode = os.getenv("STEMFLY_TDFS", "incremental")
        selectors = {"incremental": IncrementalHistory, "fifo": FifoHistory, "legacy": None}
        if mode not in selectors:
            raise ValueError(f"Unknown STEMFLY_TDFS mode: {mode}. Expected incremental, legacy or fifo.")
        self._selector_type = selectors[mode]
        self._history_slots = []
        self.tokenizer, self.model, self.image_processor = load_model(model_args)
        _cb("model (LLM + LoRA) loaded done")
        self.history_image_steps = max(1, int(getattr(model_args, 'history_image_steps', 1)))
        self.history_block_grid = max(1, int(getattr(model_args, 'history_block_grid', 4)))
        self.history_similarity_threshold = float(getattr(model_args, 'history_similarity_threshold', 0.80))
        _cb(f"[TDFS] mode={mode} steps={self.history_image_steps} threshold={self.history_similarity_threshold}")
        if hasattr(self.model, 'config'):
            self.model.config.input_image_num = self.history_image_steps * 5
            self.model.config.current_step_image_num = 5
            self.model.config.sim_threshold = self.history_similarity_threshold
        self.traj_model = load_traj_model(model_args)
        _cb("vision tower loaded done")
        self.model.to(torch.bfloat16)
        self.traj_model.to(dtype=torch.bfloat16, device=self.model.device)
        self.dino_moinitor = None
        self.model_args = model_args
        self.data_args = data_args

    def prepare_inputs(self, episodes, target_positions, assist_notices=None):
        inputs = []
        rot_to_targets = []
        
        if self._selector_type is not None:
            del self._history_slots[len(episodes):]
            while len(self._history_slots) < len(episodes):
                self._history_slots.append(self._selector_type(
                    self.history_image_steps, self.history_block_grid, self.history_similarity_threshold
                ))
        for i in range(len(episodes)):
            input_item, rot_to_target = prepare_data_to_inputs(
                episodes=episodes[i],
                tokenizer=self.tokenizer,
                image_processor=self.image_processor,
                data_args=self.data_args,
                target_point=target_positions[i],
                assist_notice=assist_notices[i] if assist_notices is not None else None,
                history_image_steps=self.history_image_steps,
                history_block_grid=self.history_block_grid,
                history_similarity_threshold=self.history_similarity_threshold,
                history_selector=self._history_slots[i] if self._history_slots else None,
            )
            inputs.append(input_item)
            rot_to_targets.append(rot_to_target)
        batch = inputs_to_batch(tokenizer=self.tokenizer, instances=inputs)

        inputs_device = {k: v.to(self.model.device) for k, v in batch.items() 
            if 'prompts' not in k and 'images' not in k and 'historys' not in k}
        inputs_device['prompts'] = [item for item in batch['prompts']]
        inputs_device['images'] = [item.to(self.model.device) for item in batch['images']]
        inputs_device['historys'] = [item.to(device=self.model.device, dtype=self.model.dtype) for item in batch['historys']]
        inputs_device['orientations'] = inputs_device['orientations'].to(dtype=self.model.dtype)
        inputs_device['return_waypoints'] = True
        inputs_device['use_cache'] = False
        
        return inputs_device, rot_to_targets

    def run_llm_model(self, inputs):
        waypoints_llm = self.model(**inputs).cpu().to(dtype=torch.float32).numpy()
        waypoints_llm_new = []
        for waypoint in waypoints_llm:
            waypoint_new = waypoint[:3] / (1e-6 + np.linalg.norm(waypoint[:3])) * waypoint[3]
            waypoints_llm_new.append(waypoint_new)
        return np.array(waypoints_llm_new)

    def run_traj_model(self, episodes, waypoints_llm_new, rot_to_targets):
        inputs = prepare_data_to_traj_model(episodes, waypoints_llm_new, self.image_processor, rot_to_targets)
        waypoints_traj = self.traj_model(inputs, None)
        refined_waypoints = waypoints_traj.cpu().to(dtype=torch.float32).numpy()
        refined_waypoints = transform_to_world(refined_waypoints, episodes)
        return refined_waypoints
    
    def eval(self):
        self.model.eval()
        self.traj_model.eval()
        
    def run(self, inputs, episodes, rot_to_targets):
        waypoints_llm_new = self.run_llm_model(inputs)
        refined_waypoints = self.run_traj_model(episodes, waypoints_llm_new, rot_to_targets)
        return refined_waypoints
    
    def predict_done(self, episodes, object_infos, map_names=None, object_names=None, trajectory_ids=None, eval_step=None):
        prediction_dones = []
        if self.dino_moinitor is None:
            self.dino_moinitor = DinoMonitor.get_instance()
        for i in range(len(episodes)):
            map_name = map_names[i] if map_names is not None else None
            object_name = object_names[i] if object_names is not None else None
            trajectory_id = trajectory_ids[i] if trajectory_ids is not None else None
            prediction_done = self.dino_moinitor.get_dino_results(
                episodes[i],
                object_infos[i],
                map_name=map_name,
                object_name=object_name,
                trajectory_id=trajectory_id,
                eval_step=eval_step,
            )
            prediction_dones.append(prediction_done)
        return prediction_dones

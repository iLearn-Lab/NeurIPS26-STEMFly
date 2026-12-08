
import json
import random
import shutil
import re
from utils.logger import logger

import cv2
import numpy as np
from utils.utils import *
from src.common.param import args
import torch.backends.cudnn as cudnn
from src.vlnce_src.env_uav import AirVLNENV, RGB_FOLDER, DEPTH_FOLDER
from src.vlnce_src.memory_bank import get_memory_bank, ObjectMemoryBank


def setup(dagger_it=0, manual_init_distributed_mode=False):
    if not manual_init_distributed_mode:
        init_distributed_mode()

    seed = 100 + get_rank() + dagger_it
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = False
    cudnn.deterministic = False

def CheckPort():
    pid = FromPortGetPid(int(args.DDP_MASTER_PORT))
    if pid is not None:
        print('DDP_MASTER_PORT ({}) is being used'.format(args.DDP_MASTER_PORT))
        return False

    return True

def initialize_env(dataset_path, save_path, train_json_path, activate_maps=[]):
    train_env = AirVLNENV(batch_size=args.batchSize, dataset_path=dataset_path, save_path=save_path, eval_json_path=train_json_path, activate_maps=activate_maps)
    return train_env

def initialize_env_eval(dataset_path, save_path, eval_json_path, activate_maps=[]):
    eval_env = AirVLNENV(batch_size=args.batchSize, dataset_path=dataset_path, save_path=save_path, eval_json_path=eval_json_path, activate_maps=activate_maps)
    return eval_env

def save_to_dataset_dagger(episodes, path, dagger_it, teacher_after_collision_steps):
    ori_path = path
    path_parts = ori_path.strip('/').split('/')
    map_name, seq_name = path_parts[-2], path_parts[-1]
    root_path = os.path.join(args.dagger_save_path, seq_name)
    if not os.path.exists(root_path):
        os.makedirs(root_path)
    folder_names = ['log'] + RGB_FOLDER + DEPTH_FOLDER
    for folder_name in folder_names:
        os.makedirs(os.path.join(root_path, folder_name), exist_ok=True)
    save_logs(episodes, root_path)
    save_images(episodes, root_path)

    ori_obj = os.path.join(ori_path, 'object_description.json')
    target_obj = os.path.join(root_path, 'object_description.json')
    shutil.copy2(ori_obj, target_obj)
    with open(os.path.join(root_path, 'dagger_info.json'), 'w') as f:
        json.dump({'teacher_after_collision_steps': teacher_after_collision_steps,
                   'map_name': map_name,
                   'seq_name': seq_name}, f)
        
def save_to_dataset_eval(episodes, path, ori_traj_dir):
    root_path = os.path.join(path)
    if not os.path.exists(root_path):
        os.makedirs(root_path)
    folder_names = ['log'] + RGB_FOLDER + DEPTH_FOLDER
    for folder_name in folder_names:
        os.makedirs(os.path.join(root_path, folder_name), exist_ok=True)
    save_logs(episodes, root_path)
    save_images(episodes, root_path)

    ori_obj = os.path.join(ori_traj_dir, 'object_description.json')
    target_obj = os.path.join(root_path, 'object_description.json')
    shutil.copy2(ori_obj, target_obj)
    with open(os.path.join(path, 'ori_info.json'), 'w') as f:
        json.dump({'ori_traj_dir': ori_traj_dir}, f)

def save_logs(episodes, trajectory_dir):
    save_dir = os.path.join(trajectory_dir, 'log')
    for idx, episode in enumerate(episodes):
        info = {'frame': idx, 'sensors': episode['sensors']}
        with open(os.path.join(save_dir, str(idx).zfill(6) + '.json'), 'w') as f:
            json.dump(info, f)

def save_images(episodes, trajectory_dir):
    for idx, episode in enumerate(episodes):
        if 'rgb' in episode:
            for cid, camera_name in enumerate(RGB_FOLDER):
                image = episode['rgb'][cid]
                cv2.imwrite(os.path.join(trajectory_dir, camera_name, str(idx).zfill(6) + '.png'), image)
        if 'depth' in episode:
            for cid, camera_name in enumerate(DEPTH_FOLDER):
                image = episode['depth'][cid]
                cv2.imwrite(os.path.join(trajectory_dir, camera_name, str(idx).zfill(6) + '.png'), image)

def load_object_description():
    object_desc_dict = dict()
    with open(args.object_name_json_path, 'r') as f:
        file = json.load(f)
        for item in file:
            object_desc_dict[item['object_name']] = item['object_desc']
    return object_desc_dict

def target_distance_increasing_for_10frames(lst):
    if len(lst) < 10:
        return False
    sublist = lst[-10:]
    for i in range(1, len(sublist)):
        if sublist[i] < sublist[i - 1]:
            return False
    return True

class BatchIterator:
    def __init__(self, env: AirVLNENV):
        self.env = env
    
    def __len__(self):
        return len(self.env.data)
    
    def __next__(self):
        batch = self.env.next_minibatch()
        if batch is None:
            raise StopIteration
        return batch
    
    def __iter__(self):
        batch = self.env.next_minibatch()
        if batch is None:
            raise StopIteration
        return batch

class DaggerBatchState:
    def __init__(self, bs, env_batchs, train_env):
        self.bs = bs
        self.episodes = [[] for _ in range(bs)]
        self.train_env = train_env
        self.skips = [False] * bs
        self.dones = [False] * bs
        self.oracle_success = [False] * bs
        self.collisions = [False] * bs
        self.need_teacher = [False] * bs
        self.back_count = [dict() for _ in range(bs)]
        self.teacher_after_collision_steps = [[] for _ in range(bs)]
        self.envs_to_pause = []
        self.paths = [b['trajectory_dir'] for b in env_batchs]
        self.target_positions = [b['object_position'] for b in env_batchs]
        object_desc_dict = load_object_description()
        self.object_infos = [object_desc_dict.get(b['object']['asset_name'].replace("AA", "")) for b in env_batchs]
        self.trajs = [b['trajectory'] for b in env_batchs]
        
    def update_from_env_output(self, outputs, check_collision_function=None):
        observations, dones, collisions, oracle_success = [list(x) for x in zip(*outputs)]
        if check_collision_function is not None:
            collision_results = check_collision_function(self.episodes, observations, collisions, dones)
            if len(collision_results) == 2:
                collisions, dones = collision_results
            else:
                collisions, dones, _ = collision_results
        for i in range(self.bs):
            if i in self.envs_to_pause:
                continue
            self.episodes[i].append(observations[i][-1])
            if oracle_success[i]:
                dones[i] = True
        self.oracle_success = oracle_success
        self.dones = dones
        self.collisions = collisions
        return
    
    
    def check_dagger_batch_termination(self, dagger_it):
        for i in range(self.bs):
            ep = self.episodes[i]
            if not self.skips[i] and ((self.dones[i] and not self.collisions[i]) or (len(self.episodes[i]) >= args.maxWaypoints * 5 // 10 and self.collisions[i])):
                ori_path = self.paths[i]
                self.skips[i] = True
                if self.collisions[i]:
                    ep = ep[:-25]
                save_to_dataset_dagger(ep, ori_path, dagger_it, self.teacher_after_collision_steps[i])
            elif len(ep) < args.maxWaypoints * 5 // 10 and self.collisions[i] and not self.skips[i]: # the dagger is not long enough, so we don't save this data
                self.skips[i] = True
        if all(self.dones):
            return True # terminate
        return False 
    
    def dagger_step_back(self):
        # if collisions without teacher action, return to last 2 frame and move with teacher action
        for i in range(self.bs):
            if self.dones[i] or i in self.envs_to_pause:
                continue
            # If no collision occurs or no teacher intervention is required, apply ModelWrapper control.
            # If a collision occurs and teacher intervention is required, the DAgger trajectory fails, and the training ends.
            # If current step is using teacher action, disable the teacher flag and apply ModelWrapper control.
            if not self.collisions[i] and self.need_teacher[i]:
                self.need_teacher[i] = False
            elif self.collisions[i] and not self.need_teacher[i]:
                if (len(self.episodes[i]) in self.back_count[i] and self.back_count[i][len(self.episodes[i])] > 3) or sum(self.back_count[i].values()) > 30:
                    continue
                else:
                    self.back_count[i][len(self.episodes[i])] = self.back_count[i].get(len(self.episodes[i]), 0) + 1
                    self.train_env.revert2frame(i)
                    self.need_teacher[i] = True
                    self.collisions[i] = False
                    # reset the done flag caused by collision
                    self.dones[i] = False
                    if len(self.episodes[i]) > 10:
                        self.episodes[i] = self.episodes[i][0:-10]
                    else:
                        self.episodes[i] = self.episodes[i][0:1]
                    assert len(self.episodes[i]) == len(self.train_env.sim_states[i].trajectory)
                    remove_index = 0
                    for teacher_after_collision_step in self.teacher_after_collision_steps[i][::-1]:
                        if teacher_after_collision_step >= len(self.episodes[i]):
                            remove_index -= 1
                    self.teacher_after_collision_steps[i] = self.teacher_after_collision_steps[i][0: (None if remove_index==0 else remove_index)]
                    self.teacher_after_collision_steps[i].append(len(self.episodes[i]))
                    
                    
class EvalBatchState:
    def __init__(self, batch_size, env_batchs, env, assist):
        self.batch_size = batch_size
        self.eval_env = env
        self.assist = assist
        self.episodes = [[] for _ in range(batch_size)]
        self.object_desc_dict = self._load_object_description()
        self.object_desc_set = sorted(set(self.object_desc_dict.values()), key=lambda x: len(str(x)), reverse=True)
        self.target_positions = [b['object_position'] for b in env_batchs]
        self.object_infos = [self._get_object_info(b) for b in env_batchs]
        self.object_names = [self._get_object_name(b, info) for b, info in zip(env_batchs, self.object_infos)]
        self.trajs = [b['trajectory'] for b in env_batchs]
        self.ori_data_dirs = [b['trajectory_dir'] for b in env_batchs]
        self.dones = [False] * batch_size
        self.predict_dones = [False] * batch_size
        self.collisions = [False] * batch_size
        self.success = [False] * batch_size
        self.oracle_success = [False] * batch_size
        self.early_end = [False] * batch_size
        self.skips = [False] * batch_size
        self.distance_to_ends = [[] for _ in range(batch_size)]
        self.envs_to_pause = []
        self.map_names = [b['map_name'] for b in env_batchs]

        self.failure_reasons = ["running"] * batch_size
        self.batch_distance_increasing = [False] * batch_size
        self.depth_collision_details = [""] * batch_size
        self.wrong_stop_steps = [-1] * batch_size

        self._initialize_batch_data()

    def _get_object_info(self, batch):
        return self.object_desc_dict.get(batch['object']['asset_name'].replace("AA", ""))

    def _normalize_text(self, text):
        if text is None:
            return ""
        text = str(text).lower().strip()
        text = re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff ]+", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _match_desc_from_instruction(self, instruction):
        norm_instruction = self._normalize_text(instruction)
        if not norm_instruction:
            return None

        for desc in self.object_desc_set:
            norm_desc = self._normalize_text(desc)
            if norm_desc and norm_desc in norm_instruction:
                return desc

        phrase_patterns = [
            r"the\s+(.+?)\s+is\s+positioned",
            r"the\s+(.+?)\s+is\s+located",
            r"find\s+the\s+(.+?)(?:\.|,|$)",
            r"locate\s+the\s+(.+?)(?:\.|,|$)",
        ]

        phrase = None
        lower_instruction = str(instruction).lower()
        for pattern in phrase_patterns:
            match = re.search(pattern, lower_instruction)
            if match:
                phrase = match.group(1).strip()
                break

        if not phrase:
            return None

        phrase_tokens = set(self._normalize_text(phrase).split())
        if len(phrase_tokens) == 0:
            return None

        best_desc = None
        best_score = 0.0
        for desc in self.object_desc_set:
            desc_tokens = set(self._normalize_text(desc).split())
            if len(desc_tokens) == 0:
                continue
            overlap = len(phrase_tokens & desc_tokens)
            score = overlap / max(len(desc_tokens), 1)
            if score > best_score:
                best_score = score
                best_desc = desc

        if best_score >= 0.5:
            return best_desc
        return None

    def _get_object_name(self, batch, object_info=None):
        instruction = batch.get('instruction', '')
        desc_name = self._match_desc_from_instruction(instruction)
        if desc_name is not None:
            return desc_name
        if object_info is not None and str(object_info).strip() != "":
            return object_info
        parsed_name = ObjectMemoryBank.extract_object_name_from_instruction(instruction)
        if parsed_name != "unknown":
            return parsed_name
        return batch['object']['asset_name'].replace("AA", "")

    def _load_object_description(self):
        with open(args.object_name_json_path, 'r') as f:
            return {item['object_name']: item['object_desc'] for item in json.load(f)}

    def _initialize_batch_data(self):
        outputs = self.eval_env.reset()
        observations, self.dones, self.collisions, self.oracle_success = [list(x) for x in zip(*outputs)]

        for i in range(self.batch_size):
            if i in self.envs_to_pause:
                continue
            self.episodes[i].append(observations[i][-1])
            self.distance_to_ends[i].append(self._calculate_distance(observations[i][-1], self.target_positions[i]))

    def _calculate_distance(self, observation, target_position):
        return np.linalg.norm(np.array(observation['sensors']['state']['position']) - np.array(target_position))

    def update_from_env_output(self, outputs):
        observations, self.dones, self.collisions, self.oracle_success = [list(x) for x in zip(*outputs)]

        # Check previous collision state
        prev_collisions = list(self.collisions)

        collision_results = self.assist.check_collision_by_depth(self.episodes, observations, self.collisions, self.dones)
        if len(collision_results) == 2:
            self.collisions, self.dones = collision_results
            depth_infos = [""] * self.batch_size
        else:
            self.collisions, self.dones, depth_infos = collision_results

        for i in range(self.batch_size):
            if i in self.envs_to_pause:
                continue

            # Update failure reason for new collisions
            if not prev_collisions[i] and self.collisions[i]:
                 if depth_infos[i]:
                    self.depth_collision_details[i] = depth_infos[i]

            for j in range(len(observations[i])):
                self.episodes[i].append(observations[i][j])
            self.distance_to_ends[i].append(self._calculate_distance(observations[i][-1], self.target_positions[i]))

            if target_distance_increasing_for_10frames(self.distance_to_ends[i]):
                self.collisions[i] = True
                self.dones[i] = True
                self.batch_distance_increasing[i] = True

    def get_assist_notices(self):
        return self.assist.get_assist_notice(self.episodes, self.trajs, self.object_infos, self.target_positions)

    def update_metric(self):
        for i in range(self.batch_size):
            if self.dones[i]:
                continue
            if self.predict_dones[i] and not self.skips[i]:
                if self.distance_to_ends[i][-1] <= 20 and not self.early_end[i]:
                    self.success[i] = True
                    self.failure_reasons[i] = "success"
                elif self.distance_to_ends[i][-1] > 20:
                    self.early_end[i] = True
                    self.wrong_stop_steps[i] = len(self.episodes[i]) - 1

                if self.oracle_success[i] and self.early_end[i]:
                    self.dones[i] = True
                elif self.success[i]:
                    self.dones[i] = True

    def check_batch_termination(self, t):
        for i in range(self.batch_size):
            if t == args.maxWaypoints:
                self.dones[i] = True
            if self.dones[i] and not self.skips[i]:
                # ----- 统一处理失败原因 -----
                if not self.success[i]:
                    if self.oracle_success[i]:
                        detail = ""
                        if self.collisions[i]:
                             detail = f"(collision:{self.depth_collision_details[i]})"

                        if self.early_end[i]:
                            wrong_step = self.wrong_stop_steps[i]
                            self.failure_reasons[i] = f"cannot find object(oracle_success_but_wrong_stop[step:{wrong_step}]){detail}"
                        else:
                            self.failure_reasons[i] = f"cannot find object(oracle_success_pass_by){detail}"
                    elif self.batch_distance_increasing[i]:
                        self.failure_reasons[i] = "distance_increasing_fatal"
                    elif self.early_end[i]:
                        detail = ""
                        if self.collisions[i]:
                             detail = f"(collision:{self.depth_collision_details[i]})"
                        wrong_step = self.wrong_stop_steps[i]
                        self.failure_reasons[i] = f"wrong_predict_early_stop[step:{wrong_step}]{detail}"
                    elif self.collisions[i]:
                        detail = self.depth_collision_details[i]
                        self.failure_reasons[i] = f"collision(depth_check{detail})"
                    elif t == args.maxWaypoints:
                        self.failure_reasons[i] = "max_waypoints_reached"

                #------结束统一处理失败原因---

                self.envs_to_pause.append(i)
                prex = ''
                if self.success[i]:
                    prex = 'success_'
                elif self.oracle_success[i]:
                    prex = "oracle_"
                new_traj_name = prex +  self.ori_data_dirs[i].split('/')[-1]
                new_traj_dir = os.path.join(args.eval_save_path, new_traj_name)
                save_to_dataset_eval(self.episodes[i], new_traj_dir, self.ori_data_dirs[i])

                if self.success[i] and args.memory_enable and args.memory_gate_done:
                    try:
                        from src.vlnce_src.dino_monitor_online import DinoMonitor
                        dino_monitor = DinoMonitor.get_instance()
                        memory_bank = get_memory_bank(
                            root_dir=args.memory_bank_root,
                            max_per_object=args.memory_max_per_object,
                            match_threshold=args.memory_match_threshold,
                        )
                        traj_id = self.ori_data_dirs[i].split('/')[-1]
                        cached_success_evidence = dino_monitor.get_success_evidence(traj_id)
                        target_hw = None
                        if cached_success_evidence is not None:
                            raw_img = cached_success_evidence.get("raw")
                            if raw_img is not None and hasattr(raw_img, "shape") and len(raw_img.shape) >= 2:
                                target_hw = (int(raw_img.shape[0]), int(raw_img.shape[1]))

                        ingest_stats = memory_bank.ingest_success_traj_last3_downcam(
                            success_traj_dir=new_traj_dir,
                            map_name=self.map_names[i],
                            object_name=self.object_names[i],
                            detect_prompt=self.object_infos[i],
                            dino_monitor=dino_monitor,
                            target_hw=target_hw,
                        )
                        fallback_added = False
                        if ingest_stats.get("added_count", 0) == 0:
                            success_evidence = dino_monitor.pop_success_evidence(traj_id)
                            if success_evidence is not None:
                                fallback_added = memory_bank.ingest_success_evidence_crop(
                                    map_name=self.map_names[i],
                                    object_name=self.object_names[i],
                                    crop_rgb=success_evidence.get("crop"),
                                    raw_rgb=success_evidence.get("raw"),
                                    score=success_evidence.get("score", 1.0),
                                    source_tag=f"traj_{traj_id}",
                                    target_hw=target_hw,
                                )
                                if fallback_added:
                                    ingest_stats["added_count"] = ingest_stats.get("added_count", 0) + 1
                    except Exception as e:
                        logger.exception('Memory-bank ingestion failed: %s', e)

                self.skips[i] = True

                #-----记录每条轨迹的结果和原因
                traj_id = self.ori_data_dirs[i].split('/')[-1]

                gt_traj = self.trajs[i]
                path_length = 0
                for k in range(len(gt_traj) - 1):
                    p1 = np.array(gt_traj[k]['position'])
                    p2 = np.array(gt_traj[k+1]['position'])
                    path_length += np.linalg.norm(p2 - p1)

                if path_length <= 250:
                    difficulty = "easy"
                else:
                    difficulty = "hard"
                map_name = self.map_names[i]

                status_str = "success" if self.success[i] else "failure"
                reason_msg = f"Trajectory {traj_id}, Map {map_name}, Difficulty {difficulty} ({path_length:.1f} m), Batch {i}, Status: {status_str}, Reason: {self.failure_reasons[i]}"

                if args.failure_record_file:
                    log_file_path = args.failure_record_file
                else:
                    log_file_path = os.path.join(os.path.dirname(args.eval_save_path.rstrip('/')), "failure_records.txt")

                # Ensure the file exists or create it
                if not os.path.exists(log_file_path):
                     # Optional: write header if new file, but simpler is just append
                     pass
                with open(log_file_path, "a") as frecord:
                    frecord.write(reason_msg + "\n")
                logger.info(reason_msg, extra={'file_only': True})

                #-----
        return np.array(self.skips).all()

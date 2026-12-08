import argparse
import os
import datetime
from pathlib import Path
from utils.CN import CN
import transformers
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class CommonArguments:
    project_prefix: str = field(
        default_factory=lambda: str(Path(__file__).resolve().parents[2]),
        metadata={"help": "project path"}
    )
    run_type: str = field(default="train", metadata={"help": "run_type in [collect, train, eval]"})
    collect_type: str = field(default="dagger", metadata={"help": "collect_type in [dagger]"})
    name: str = field(default='default', metadata={"help": 'experiment name'})

    maxInput: int = field(default=500, metadata={"help": "max input instruction"})
    maxWaypoints: int = field(default=500, metadata={"help": 'max action sequence'})

    dagger_it: int = field(default=1)
    epochs: int = field(default=10)
    lr: float = field(default=0.00025, metadata={"help": "learning rate"})
    batchSize: int = field(default=8)
    trainer_gpu_device: int = field(default=0, metadata={"help": 'GPU'})

    inflection_weight_coef: float = field(default=1.9)

    dagger_mode_load_scene: List[str] = field(default_factory=list)
    dagger_update_size: int = field(default=8000)
    dagger_mode: str = field(default="end", metadata={"help": 'dagger mode in [end middle nearest]'})
    dagger_p: float = field(default=1.0, metadata={"help": 'dagger p'})

    tokenizer_use_bert: bool = field(default=True)

    simulator_tool_port: int = field(default=30000, metadata={"help": "simulator_tool port"})
    DDP_MASTER_PORT: int = field(default=20001, metadata={"help": "DDP MASTER_PORT"})

    continue_start_from_dagger_it: Optional[int] = field(default=None)
    continue_start_from_checkpoint_path: Optional[str] = field(default=None)

    vlnbert: bool = field(default=False)
    featdropout: float = field(default=0.4)
    action_feature: int = field(default=32)
    
    eval_save_path: Optional[str] = field(default=None)
    dagger_save_path: Optional[str] = field(default=None)
    failure_record_file: Optional[str] = field(default=None, metadata={"help": "path to failure record file"})
    activate_maps: Optional[List[str]] = field(default_factory=list)

    gpu_id: int = field(default=3, metadata={"help": "simulator gpus"})
    task_index: int = field(default=0, metadata={"help": "sequential task index for tqdm bar position"})
    total_tasks: int = field(default=1, metadata={"help": "total number of parallel tasks, used to place separator bar"})
    always_help: bool = field(default=False)
    use_gt: bool = field(default=False)

    dataset_path: Optional[str] = field(default=None)
    eval_json_path: Optional[str] = field(default=None)
    train_json_path: Optional[str] = field(default=None)
    object_name_json_path: Optional[str] = field(default=None)
    map_spawn_area_json_path: Optional[str] = field(default=None)
    memory_enable: bool = field(default=False, metadata={"help": "enable memory bank module"})
    memory_gate_done: bool = field(default=True, metadata={"help": "whether to gate done by memory match when memory is enabled"})
    memory_bank_root: str = field(default_factory=lambda: str(Path(__file__).resolve().parents[2] / "memory_bank_eval"), metadata={"help": "memory bank root path"})
    memory_max_per_object: int = field(default=5, metadata={"help": "max memory images per map/object"})
    memory_match_threshold: float = field(default=0.4, metadata={"help": "threshold for memory matching"})
    memory_match_log_file: Optional[str] = field(default=None, metadata={"help": "memory matching debug log"})
    step_timing_file: Optional[str] = field(default=None, metadata={"help": "per-step timing JSONL (utils/step_timer.py); empty disables timing"})

@dataclass
class DataArguments:
    data_path: str = field(default=None,
                           metadata={"help": "Path to the training data."})
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_grid_pinpoints: Optional[str] = field(default=None)
    input_prompt: Optional[str] = field(default=None)
    refine_prompt: Optional[bool] = field(default=True)
    mm_use_im_start_end: bool = field(default=False)

    
@dataclass
class ModelArguments:
    model_path: Optional[str] = field(default="facebook/opt-350m")
    model_base: Optional[str] = field(default=None)
    traj_model_path: Optional[str] = field(default=None)
    vision_tower: Optional[str] = field(default=None)
    image_processor: Optional[str] = field(default=None)
    groundingdino_config: Optional[str] = field(default=None)
    groundingdino_model_path: Optional[str] = field(default=None)
    history_image_steps: int = field(default=1, metadata={"help": "number of history steps to input (each step contributes 5 camera images)"})
    history_block_grid: int = field(default=4, metadata={"help": "grid size for block cosine similarity used in history selection"})
    history_similarity_threshold: float = field(default=0.80, metadata={"help": "cosine-similarity threshold for history step filtering"})
    
    
parser = transformers.HfArgumentParser((CommonArguments, ModelArguments, DataArguments))
args, model_args, data_args = parser.parse_args_into_dataclasses()

args.make_dir_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
args.logger_file_name = '{}/workdir/{}/logs/{}_{}.log'.format(args.project_prefix, args.run_type, args.collect_type, args.make_dir_time)

debug_log_base_dir = str(Path(__file__).resolve().parents[2])
if args.memory_match_log_file is None:
    args.memory_match_log_file = os.path.join(debug_log_base_dir, "memory_match_debug.txt")


# args.run_type = 'collect'
assert args.run_type in ['collect', 'train', 'eval'], 'run_type error'
# args.collect_type = 'TF'
assert args.collect_type in ['TF', 'dagger'], 'collect_type error'


args.machines_info = [
    {
        'MACHINE_IP': '127.0.0.1',
        'SOCKET_PORT': int(args.simulator_tool_port),
        'MAX_SCENE_NUM': 16,
        'open_scenes': [],
    },
]
# 根据copilot代码注释
# parser.add_argument("--activate_maps", nargs="+", default=[], help='processed map name')
args.TRAIN_VOCAB = Path(args.project_prefix) / 'DATA/data/aerialvln/train_vocab.txt'
args.TRAINVAL_VOCAB = Path(args.project_prefix) / 'DATA/data/aerialvln/train_vocab.txt'
args.vocab_size = 10038


default_config = CN.clone()
default_config.make_dir_time = args.make_dir_time
default_config.freeze()


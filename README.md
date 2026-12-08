<div align="center">
<h1>STEMFly: Enhancing UAV Vision-Language Navigation via Sensor Grounding, Temporal Diversity and Episodic Memory</h1>

</div>

[![Paper Arxiv](assets/arxiv.svg)](https://arxiv.org/abs/2612.11683)

## Contents

- [News](#news)
- [Introduction](#introduction)
- [Dependencies](#dependencies)
- [Preparation](#preparation)
- [Usage](#usage)
- [Citation](#citation)
- [Acknowledgements](#acknowledgements)

## News

- **2026-12-09:** Our paper and code are now available.
- **2026-09-24:** Our work was accepted to NeurIPS 2026.

## Introduction

We present **_STEMFly: Enhancing UAV Vision-Language Navigation via Sensor Grounding, Temporal Diversity and Episodic Memory_**. Building on TravelUAV, STEMFly integrates three complementary, plug-and-play modules: **SAPI** (Sensor-Augmented Prompt Injection), **TDFS** (Temporal-Diversity Frame Selection), and **MASV** (Memory-Augmented Success Verification).

We also correct a flaw in TravelUAV's original evaluation protocol and release the revised protocol to support future UAV-VLA research.

## Dependencies

STEMFly uses the same software environment as TravelUAV. If you have already set up TravelUAV's `llamauav` environment, you can reuse it directly to evaluate STEMFly. To clarify the setup process, we provide detailed installation instructions below.

Run the commands below from the repository root.

### Create `stemfly` environment

```bash
conda create -n stemfly python=3.10 -y
conda activate stemfly
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
```

### Install model dependencies

The Transformers version and LLaVA revision below match [TravelUAV's LLaMA-UAV dependencies](https://github.com/prince687028/TravelUAV/blob/main/Model/LLaMA-UAV/pyproject.toml). The `llamavid/` source is included in this repository.

```bash
# Build tools and prerequisites needed to prepare AirSim's package metadata
python -m pip install setuptools==78.1.1 wheel packaging ninja numpy==1.26.3 msgpack-rpc-python==0.4
python -m pip install flash-attn==2.5.9.post1 --no-build-isolation
python -m pip install --no-build-isolation -r requirements.txt transformers==4.31.0
python -m pip install --no-deps \
    "llava @ git+https://github.com/haotian-liu/LLaVA.git@1619889c712e347be1cb4f78ec66e7cf414ac1a6"
```

### AirSim MessagePack compatibility

Apply the workaround documented in [AirSim issue #3333](https://github.com/microsoft/AirSim/issues/3333#issuecomment-827894198). Our tested environment uses [msgpack 1.1.0 (download files)](https://pypi.org/project/msgpack/1.1.0/#files) and the [`fix-msgpack-dep` RPC fork](https://github.com/tbelhalfaoui/msgpack-rpc-python/tree/fix-msgpack-dep).

After installing the requirements, replace the legacy MessagePack packages:

```bash
python -m pip uninstall -y msgpack-python msgpack msgpack-rpc-python
python -m pip install --force-reinstall msgpack==1.1.0 tornado==4.5.3
python -m pip install --no-deps \
    "https://github.com/tbelhalfaoui/msgpack-rpc-python/archive/refs/heads/fix-msgpack-dep.zip"
```

Locate the installed AirSim client:

```bash
python -c "import airsim.client; print(airsim.client.__file__)"
```

In that file, remove `pack_encoding` and `unpack_encoding` from the `msgpackrpc.Client` call in `VehicleClient.__init__`, leaving:

```python
self.client = msgpackrpc.Client(
    msgpackrpc.Address(ip, port), timeout=timeout_value
)
```

Check that the compiled MessagePack implementation is active:

```bash
python -c "import msgpack; print(msgpack.__version__, msgpack.Packer.__module__)"
```

The expected output is `1.1.0 msgpack._cmsgpack`.

## Preparation

The paths below are relative to the repository root. Large model weights are downloaded separately; the split files, metadata, and image processor configurations are included in this release.

### Data

Use the supplied per-map splits under `datajson/data/uav_dataset/` and the scene/object metadata under `datajson/data/meta/`. Their upstream source is [TravelUAV_data_json](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_data_json).

Download the required map archives from the [TravelUAV dataset](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV/tree/main). For split archives, download all `.z01`, `.z02`, ... parts and the matching `.zip` file into the same directory. For example, extract Carla Town04 with:

```bash
zip -s 0 Carla_Town04.zip --out Carla_Town04_merged.zip
unzip Carla_Town04_merged.zip -d /path/to/dataset
```

Arrange the extracted data as follows:

```text
<dataset_root>/
├── Carla_Town04/
│   └── <trajectory_uuid>/
│       ├── merged_data.json
│       ├── mark.json
│       ├── object_description.json
│       ├── log/
│       ├── frontcamera/          # Also leftcamera, rightcamera, rearcamera, downcamera
│       └── frontcamera_depth/    # Corresponding depth folders for all five cameras
├── NewYorkCity/
├── NYCEnvironmentMegapa/
└── TropicalIsland/
```

If `merged_data.json` is missing, download TravelUAV's [trajectory preprocessing script](https://raw.githubusercontent.com/prince687028/TravelUAV/main/Model/LLaMA-UAV/tools/generate_merged_json.py) and run it on the dataset root:

```bash
curl -fL https://raw.githubusercontent.com/prince687028/TravelUAV/main/Model/LLaMA-UAV/tools/generate_merged_json.py \
    -o /tmp/generate_merged_json.py
python /tmp/generate_merged_json.py --root_dir /path/to/dataset
```

Existing `merged_data.json` files are preserved by this script. Online evaluation does not require precomputed `rgb_imgs.tensor` files. Set `DATASET_PATH` in `scripts/eval.sh` to `<dataset_root>`.

### Model

Download the checkpoints to the following locations:

| Model / download source | Location in this repository |
| --- | --- |
| [Vicuna-7B-v1.5](https://huggingface.co/lmsys/vicuna-7b-v1.5/tree/main), including both weight shards, tokenizer, index, and configuration files | `model_zoo/vicuna-7b-v1.5/` |
| [EVA-ViT-G](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/BLIP2/eva_vit_g.pth) | `model_zoo/LAVIS/eva_vit_g.pth` |
| [InstructBLIP Q-Former pretraining checkpoint](https://storage.googleapis.com/sfr-vision-language-research/LAVIS/models/InstructBLIP/instruct_blip_vicuna7b_trimmed.pth), if referenced by `pretrain_qformer` in the model configuration | `model_zoo/LAVIS/instruct_blip_vicuna7b_trimmed.pth` |
| [LLaMA-UAV navigation checkpoint](https://huggingface.co/wangxiangyu0814/llama-uav-7b/tree/main) | `Model/LLaMA-UAV/llama-vid-7b-pretrain-224-uav-full-data-lora32/` |
| [Trajectory completion checkpoint](https://huggingface.co/wangxiangyu0814/traveluav-traj-model/resolve/main/model_5.pth) | `Model/LLaMA-UAV/traj_predictor_bs_128_drop_0.1_lr_5e-4/model_5.pth` |
| [GroundingDINO Swin-T](https://huggingface.co/ShilongLiu/GroundingDINO/resolve/main/groundingdino_swint_ogc.pth) | `src/model_wrapper/utils/GroundingDINO/groundingdino_swint_ogc.pth` |

The two navigation checkpoint directories should contain:

```text
Model/LLaMA-UAV/
├── llama-vid-7b-pretrain-224-uav-full-data-lora32/
│   ├── adapter_config.json
│   ├── adapter_model.bin
│   ├── config.json
│   ├── mm_projector.bin
│   └── non_lora_trainables.bin
└── traj_predictor_bs_128_drop_0.1_lr_5e-4/
    └── model_5.pth
```

The image processor is provided at `llamavid/processor/clip-patch14-224/`. Model initialization also loads `bert-base-uncased` through Transformers; make it available in the Hugging Face cache when evaluating offline. The checkpoint paths in `scripts/eval.sh` follow the layout above.

### Simulator environments

Download the simulator archives from [TravelUAV_env](https://huggingface.co/datasets/wangxiangyu0814/TravelUAV_env/tree/main). The map groups in the evaluation example use `carla_town_envs` and `closeloop_envs`. Download every part of each split archive before extracting it, and preserve the scene folders and their bundled engine files:

```text
<env_root>/
├── carla_town_envs/
│   ├── Town04/LinuxNoEditor/CarlaUE4.sh
│   ├── Town05/LinuxNoEditor/CarlaUE4.sh
│   └── ...
└── closeloop_envs/
    ├── Engine/
    ├── NewYorkCity.sh
    ├── NewYorkCity/
    ├── NYCEnvironmentMegapa.sh
    ├── NYCEnvironmentMegapa/
    ├── TropicalIsland.sh
    ├── TropicalIsland/
    └── ...
```

Set `SIM_ENV_ROOT` in `scripts/eval.sh` to `<env_root>`. Scene launcher paths are defined relative to this root in `airsim_plugin/AirVLNSimulatorServerTool.py`. The launcher detects the repository root automatically and uses Python from the active environment. By default, data and simulators are read from `dataset/` and `env/` under the repository root; `DATASET_PATH`, `SIM_ENV_ROOT`, and `EVAL_SAVE_PATH` can also be set as environment variables.

## Usage

### Evaluation

Edit `TASKS` in `scripts/eval.sh`. Each entry specifies `GPU_ID EVAL_SPLIT EVAL_MAP`. For example:

```bash
TASKS=(
    "0  test_unseen_object  Carla_Town04+Carla_Town05+Carla_Town06+Carla_Town07+Carla_Town15+NewYorkCity"
    "1  test_unseen_object  NYCEnvironmentMegapa"
    "2  test_unseen_object  TropicalIsland"
)
```

Supported splits are `test_seen`, `test_unseen_map`, and `test_unseen_object`. Specify one map, join maps with `+`, or use `all`. Concurrent tasks need distinct GPU IDs; simulator server ports are `10000 + 1000 * GPU_ID` and must be available along with the following scene ports.

Activate your prepared environment and run:

```bash
conda activate stemfly  # or llamauav
bash scripts/eval.sh
```

The launcher starts the simulator servers, runs the tasks in parallel, and cleans up on exit. It requires `nc` (netcat). Results are saved under:

```text
<EVAL_SAVE_PATH>/<timestamp>/<EVAL_SPLIT>_<EVAL_MAP>/
```

### Evaluation protocol

The revised evaluation protocol makes the following changes to [src/vlnce_src/assist.py](src/vlnce_src/assist.py):

```diff
@@ -98 +98 @@
-            if np.all(diff < 3):
+            if np.all(diffs < 3):
@@ -109 +109 @@
-            collisions[i] = np.all(diff < 3) or close_collision or distance < 0.1
+            collisions[i] = np.all(diffs < 3) or close_collision or distance < 0.1
```

Both changes are already included in this release.

### Reading evaluation results

Each task writes timestamped runtime records to `distance.log`, including initialization, step/progress updates, trajectory/map identifiers, distances, outcomes, and exception tracebacks. `failure.txt` contains one English result per completed trajectory, including successes; `memory.txt` records MASV checks for detected stop candidates. Saved trajectory folders contain `log/`, camera images, and `ori_info.json`.

Folder names use `success_<uuid>` for final success, `oracle_<uuid>` when only the oracle criterion is met, and `<uuid>` for other failures. The oracle flag is set when a predicted waypoint falls within 20 m of the target.

| Result in `failure.txt` | Meaning |
| --- | --- |
| `success` | A stop was accepted within 20 m of the target, with no previously recorded out-of-range stop. |
| `cannot find object(oracle_success_but_wrong_stop[step:N])` | The oracle criterion was met, but an out-of-range stop was also recorded. |
| `cannot find object(oracle_success_pass_by)` | The oracle criterion was met, but no successful stop or out-of-range stop was recorded. |
| `wrong_predict_early_stop[step:N]` | An out-of-range stop was recorded, and the oracle criterion was not met. |
| `distance_increasing_fatal` | The last 10 recorded target distances were non-decreasing, triggering termination. |
| `max_waypoints_reached` | The configured `maxWaypoints` evaluation-step budget was reached. |
| `collision(depth_check(tiny_diff))` | The mean encoded depth difference was below 3 in every camera view. |
| `collision(depth_check(depth_close:...))` | Over 10% of depth pixels in a listed camera view had encoded values ≤ 1, indicating very close geometry. |
| `collision(depth_check(stuck_dist<0.1))` | Displacement between consecutive action updates was below 0.1 m. |
| `collision(depth_check)` | The action execution layer had already returned a collision/blocked-motion flag; no depth-specific detail was attached. |

When several conditions apply, the logged reason prioritizes oracle-related failures, then the distance rule, recorded wrong stops, collisions, and the step limit. Oracle/stop labels may carry a `(collision:...)` suffix. An out-of-range stop can be recorded before the rollout ends; `[step:N]` refers to its index in the saved observation sequence.

Evaluation also depends on the AirSim/Unreal runtime. We have occasionally observed connection interruptions or limited motion following action commands, with behavior varying across runs and host conditions. For unusually early termination, inspect the saved states and images alongside the simulator output; the `depth_check` label alone does not establish the underlying cause.

### Hyperparameters

The release uses a uniform similarity threshold of `0.4` for all object categories. Change `--memory_match_threshold` in `scripts/eval.sh` to adjust it globally. For category-specific tuning, add entries to `OBJECT_THRESHOLD_OVERRIDES` in [src/vlnce_src/memory_match_thresholds.py](src/vlnce_src/memory_match_thresholds.py), mapping a stripped, lowercase object description to a threshold. This dictionary is empty by default; its entries override the global value.

The TDFS similarity threshold defaults to `0.80` and can be tuned separately for different maps. This release extends TDFS to all five camera views. The results reported in the paper were obtained with tuned hyperparameters.

### Resume

In `scripts/eval.sh`, set:

```bash
RESUME=true
RESUME_BASE="/path/to/eval_results/<timestamp>"
```

Keep the same split and map-list strings in `TASKS` and retain the original `MEMORY_BANK_ROOT`, then run `bash scripts/eval.sh` again. Existing trajectory folders are skipped; move any incomplete folders out before resuming. Set `RESUME=false` for a new run. This creates a new result directory but retains any existing memory-bank contents.

## Citation

If you find STEMFly useful in your research, please cite our paper:

```bibtex
@misc{zhu2026stemfly,
  title={{STEMFly}: Enhancing {UAV} Vision-Language Navigation via Sensor Grounding, Temporal Diversity and Episodic Memory},
  author={Guangdao Zhu and Xu Chen and Shuhong Hou and Weili Guan and Bin Chen and Yaowei Wang and Xiang Deng},
  year={2026},
  eprint={2612.11683},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.11683}
}
```

## Acknowledgements

This repository is built on [TravelUAV](https://github.com/prince687028/TravelUAV). We thank the authors for making their code and resources publicly available.

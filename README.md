<p align="center">
  <img alt="SmolVLA + Digital-Twin Object-Centric 3D Pipeline" src="./media/readme/lerobot-logo-thumbnail.png" width="100%">
</p>

<div align="center">

[![Backbone](https://img.shields.io/badge/Backbone-LeRobot%20%7C%20SmolVLA-blue.svg)](#smolvla-backbone)
[![Dataset](https://img.shields.io/badge/Dataset-LIBERO-green.svg)](#dataset--preprocessing)
[![Views](https://img.shields.io/badge/Views-Dual--View-orange.svg)](#problem-setting)
[![3D](https://img.shields.io/badge/Representation-Object--Centric%203D-purple.svg)](#stage-i-digital-twin-guided-object-centric-3d-observation-construction)
[![Policy](https://img.shields.io/badge/Policy-Geometry--Aware%20SmolVLA-red.svg)](#stage-ii-fusing-object-centric-3d-into-smolvla)

</div>

# Digital-Twin-Guided Object-Centric 3D Pipeline for VLA

This repository extends the **LeRobot + SmolVLA** workflow with a new observation-construction pipeline for manipulation.  
Instead of assuming native RGBD or point-cloud inputs, we start from **off-the-shelf dual-view 2D offline robot videos** and reconstruct a **dynamic object-centric 3D representation** that can later be fused into **SmolVLA**.

The pipeline is organized in two stages:

- **Stage I: Digital-twin-guided object-centric 3D observation construction**
  - task-conditioned simulator rendering
  - task decomposition into manipulated object and placement region
  - first-frame grounding from simulator priors
  - SAM2 temporal tracking in the main view
  - DepthAnything3 depth prediction and metric calibration
  - dynamic eye-in-hand pose recovery from cached robot states
  - cross-view reprojection and periodic re-prompting
  - dual-view world-frame point cloud fusion

- **Stage II: SmolVLA integration**
  - convert the reconstructed 3D observation into geometry-aware inputs
  - fuse object-centric 3D features with the original SmolVLA visual backbone
  - evaluate whether structured 3D improves manipulation generalization

---

## Problem Setting

We focus on a **dual-view offline robot manipulation** setting:

- `observation.images.image`: fixed **agent view**
- `observation.images.image2`: moving **eye-in-hand view**
- `observation.state`: robot state used to recover end-effector / camera motion
- `task`: natural-language manipulation instruction

The key challenge is that the main view is easy to initialize and track, while the eye-in-hand view changes over time with robot motion.  
Our solution is to use the simulator as a **task-conditioned digital twin**, recover metric geometry and dynamic camera pose, and then build a **time-varying object-centric 3D observation** for downstream VLA learning.

---

## SmolVLA Backbone

The policy backbone in this project is based on **LeRobot + SmolVLA**.

The front half of the project is therefore **not** a standalone policy by itself.  
It is a new **data processing / observation construction module** designed to feed a stronger geometric input into SmolVLA.

Conceptually:

```text
Dual-view RGB offline data
        +
task-aligned digital twin
        ↓
object-centric 3D observation / token
        ↓
SmolVLA backbone
        ↓
policy learning / evaluation
```

---

## Quick Start

### Environment

```bash
conda activate vla
cd /home/wcheng31/lerobot

export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_hub
export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

---

## Inference & Evaluation

### A. Evaluate SmolVLA on LIBERO

This is the standard LeRobot evaluation entry for the four LIBERO suites.

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_libero_rel
mkdir -p "$OUT"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="HuggingFaceVLA/smolvla_libero" \
  --env.type=libero \
  --env.task=libero_10,libero_goal,libero_object,libero_spatial \
  --env.control_mode=relative \
  --eval.n_episodes=10 \
  --eval.batch_size=1 \
  --env.max_parallel_tasks=1 \
  --policy.n_action_steps=1 \
  --output_dir="$OUT"
```

### Notes on the four LIBERO suites

- **libero_spatial**: most geometry- and relation-heavy
- **libero_object**: more object-category complexity
- **libero_goal**: more goal-conditioned and language-dependent
- **libero_10**: mixed benchmark, useful for broad sanity checks

---

### B. Evaluate SmolVLA on Meta-World

```bash
CKPT=jadechoghari/smolvla_metaworld
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

#### easy

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_easy
mkdir -p "$OUT"

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=easy \
  --eval.batch_size=1 \
  --eval.n_episodes=280 \
  --output_dir="$OUT"
```

#### medium

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_medium
mkdir -p "$OUT"

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=medium \
  --eval.batch_size=1 \
  --eval.n_episodes=110 \
  --output_dir="$OUT"
```

#### hard

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_hard
mkdir -p "$OUT"

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=hard \
  --eval.batch_size=1 \
  --eval.n_episodes=60 \
  --output_dir="$OUT"
```

#### very_hard

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_very_hard
mkdir -p "$OUT"

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=very_hard \
  --eval.batch_size=1 \
  --eval.n_episodes=50 \
  --output_dir="$OUT"
```

### Minimal eval smoke test

```bash
conda activate vla
cd ~/lerobot

CKPT=jadechoghari/smolvla_metaworld
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_easy_evalfix_test
mkdir -p "$OUT"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=easy \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --output_dir="$OUT"
```

---

## Training

### A. LIBERO spatial baseline from pretrained SmolVLA

```bash
conda activate vla
cd /home/wcheng31/lerobot

export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_hub
export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

wandb login
```

Checkpoint choices:

```bash
--policy.path=HuggingFaceVLA/smolvla_libero
--policy.path=HuggingFaceVLA/smolvla_base
```

Train:

```bash
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/train_smolvla_libero_spatial_baseline_v1
mkdir -p "$OUT"

lerobot-train \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir="$OUT" \
  --job_name=smolvla_libero_spatial_baseline_v1 \
  --steps=10000 \
  --batch_size=16 \
  --policy.device=cuda \
  --eval.batch_size=8 \
  --eval.n_episodes=10 \
  --eval_freq=3000 \
  --save_freq=3000 \
  --wandb.enable=true \
  --wandb.project=smolvla_libero_spatial \
  --policy.use_amp=true \
  --num_workers=8 \
  --policy.push_to_hub=false \
  2>&1 | tee "$OUT/train.log"
```

### Evaluate the trained checkpoint on libero_spatial

```bash
CKPT=/projects/surgical-video-digital-twin/pretrain_params/cwz/train_smolvla_libero_spatial_baseline_v1/checkpoints/last
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/eval_smolvla_libero_spatial_baseline_v1_spatial
mkdir -p "$OUT"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.control_mode=relative \
  --eval.n_episodes=10 \
  --eval.batch_size=1 \
  --env.max_parallel_tasks=1 \
  --policy.n_action_steps=1 \
  --output_dir="$OUT"
```

### Evaluate the same checkpoint on libero_10

```bash
CKPT=/projects/surgical-video-digital-twin/pretrain_params/cwz/train_smolvla_libero_spatial_baseline_v1/checkpoints/last
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/eval_smolvla_libero_spatial_baseline_v1_long
mkdir -p "$OUT"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=libero \
  --env.task=libero_10 \
  --env.control_mode=relative \
  --eval.n_episodes=10 \
  --eval.batch_size=1 \
  --env.max_parallel_tasks=1 \
  --policy.n_action_steps=1 \
  --output_dir="$OUT"
```

---

### B. Current training run 1: SmolVLA base + LoRA

```bash
conda activate vla
cd /home/wcheng31/lerobot

export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_hub
export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

wandb login

OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/train_smolvla_base_libero_all_10k_b32_lora
mkdir -p "$OUT"

lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir="$OUT" \
  --job_name=smolvla_base_libero_all_10k_b32_lora \
  --steps=30000 \
  --batch_size=32 \
  --policy.device=cuda \
  --policy.use_amp=true \
  --num_workers=8 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval_freq=3000 \
  --save_freq=3000 \
  --wandb.enable=true \
  --wandb.project=smolvla_libero_spatial \
  --policy.push_to_hub=false \
  --policy.input_features=null \
  --policy.output_features=null \
  --policy.optimizer_lr=1e-3 \
  --policy.scheduler_decay_lr=1e-4 \
  --peft.method_type=LORA \
  --peft.r=64 \
  2>&1 | tee "$OUT/train.log"
```

### C. Current training run 2: SmolVLA libero + LoRA

```bash
conda activate vla
cd /home/wcheng31/lerobot

export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_hub
export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/train_smolvla_libero_all_30k_b32_lora_lr1e4
mkdir -p "$OUT"

lerobot-train \
  --policy.path=HuggingFaceVLA/smolvla_libero \
  --dataset.repo_id=HuggingFaceVLA/libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --output_dir="$OUT" \
  --job_name=smolvla_libero_all_30k_b32_lora_lr1e4 \
  --steps=30000 \
  --batch_size=32 \
  --policy.device=cuda \
  --policy.use_amp=true \
  --num_workers=8 \
  --eval.batch_size=1 \
  --eval.n_episodes=1 \
  --eval_freq=3000 \
  --save_freq=3000 \
  --wandb.enable=true \
  --wandb.project=smolvla_libero_spatial \
  --policy.push_to_hub=false \
  --policy.input_features=null \
  --policy.output_features=null \
  --policy.optimizer_lr=1e-4 \
  --policy.scheduler_decay_lr=2.5e-6 \
  --peft.method_type=LORA \
  --peft.r=64 \
  2>&1 | tee "$OUT/train.log"
```

---

## Dataset & Preprocessing

### 1. Parse LeRobot LIBERO data into episode-level image/video format

```text
/home/wcheng31/lerobot/cwz/prepare_lerobot_libero_for_sam3.py
/home/wcheng31/lerobot/cwz/prepare_libero_video.py
/home/wcheng31/IPCAI2026/sam3/task.py
```

What they do:

- parse image data from LeRobot LIBERO
- export dual-view episode videos
- enumerate all 40 LIBERO tasks

---

## Stage I: Digital-Twin-Guided Object-Centric 3D Observation Construction

### 2. Masks: from task semantics to video-level object masks

#### 2.1 Early version: LLM + SAM3 parsing and mask generation

```text
/home/wcheng31/IPCAI2026/sam3/run_llm_sam3_pipeline.py
```

This stage was used to:
- decompose task instructions
- generate JSON task structure
- produce early frame-level masks

Mask quality was not stable enough, so the pipeline moved to MuJoCo-render-guided initialization.

---

#### 2.2 Render simulator geometry priors

```text
/home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py
```

Outputs are stored under:

```text
/home/wcheng31/lerobot/cwz/render_all_40
```

This stage produces:
- RGB renderings
- metric depth
- camera intrinsics / extrinsics
- multi-view fused scene point clouds

---

#### 2.3 Build subtask-level object / target masks from MuJoCo

```text
/home/wcheng31/lerobot/cwz/generate_mujoco_submask.py
```

Main output:

```text
/projects/render_all_40/libero_object/xxx/subtask_init
```

This stage:
- decomposes each task into subtasks
- finds manipulation object (Mo) and placement region (Mp)
- generates subtask-level initialization masks / boxes

After this step, there is no need to run the older `generate` stage.

---

#### 2.4 Add auxiliary semantic labels

```text
/home/wcheng31/lerobot/cwz/generate_mujoco_demo.py
```

This stage supplements semantic labels for downstream tracking and visualization.

---

#### 2.5 Run SAM2 tracking from render-derived prompts

```text
/home/wcheng31/IPCAI2026/sam2/run_sam2_from_render_prompts.py
```

This stage:
- takes render-time subtask prompts
- initializes SAM2 on video frame 0
- propagates object / target masks through the episode
- generates submask overlay videos

---

### 3. Depth: DA3 prediction + metric calibration

#### 3.1 Re-render with more camera views when needed

```text
/home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py
```

#### 3.2 Generate DA3 depth from rendered RGB

```text
/home/wcheng31/IPCAI2026/DepthAnythingV2/run_DA3_from_render.py
```

#### 3.3 Calibrate DA3 depth with simulator depth

```text
/home/wcheng31/IPCAI2026/DepthAnythingV2/calibrate_da3_depth_multiview.py
```

This stage aligns monocular DA3 depth to simulator metric depth.

---

### 4. Sync render data to project workspace

```bash
SRC=/home/wcheng31/lerobot/cwz/render_all_40/
DST=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40/

mkdir -p "$DST"
rsync -avh --ignore-existing "$SRC" "$DST"
```

---

### 5. 3D object-centric representation

#### 5.1 Static / task-level multiview object-centric demo

```text
/home/wcheng31/lerobot/cwz/demo_objectcentric_multiview_token_v3.py
```

This demo verifies:
- object lifting from main-view masks
- reprojection into eye-in-hand view
- multiview point cloud fusion
- simple geometry token generation

---

#### 5.2 Generate video-level DA3 depth for episodes

```text
/home/wcheng31/IPCAI2026/DepthAnythingV2/generate_da3_depth_for_episodes.py
```

---

#### 5.3 Recover the dynamic eye-in-hand pose

```text
/home/wcheng31/lerobot/cwz/recover_eye_in_hand_pose_validate.py
```

This stage:
- interprets the robot state as end-effector pose
- calibrates a fixed hand-eye transform
- recovers per-frame image2 camera pose
- validates the chosen convention by reprojection consistency

---

#### 5.4 Cache episode states

```text
/home/wcheng31/lerobot/cwz/cache_episode_states_first5.py
```

This stores:
- frame-wise `observation.state`
- frame-wise actions
- timestamps

for faster downstream dynamic reprojection.

---

#### 5.5 Final episode-level multiview object-centric demo

```text
/home/wcheng31/lerobot/cwz/episode_multiview_objectcentric_demo.py
```

This is the final Stage-I pipeline:

- SAM2 tracking in the main view
- dynamic image2 pose recovery from cached states
- cross-view geometric projection from image to image2
- periodic dynamic re-prompting in image2
- dual-view world-frame point cloud fusion
- video-level multiview object-centric reconstruction

---

## Stage II: Fusing Object-Centric 3D into SmolVLA

This stage is the next major step beyond Stage I.

The idea is to use the reconstructed object-centric 3D observation as an additional structured modality for SmolVLA, instead of relying only on raw RGB tokens.

Planned fusion directions include:

- **geometry token fusion**  
  inject compact object-centric 3D summaries (centroid, extent, distance, point count)

- **point-cloud branch fusion**  
  encode fused world-frame point clouds and align them with SmolVLA visual tokens

- **patch-wise 2D–3D fusion**  
  reproject object-centric 3D observations back to patch-aligned image regions and fuse them into the visual transformer

This stage is where the front-half observation-construction module becomes a real **geometry-aware SmolVLA extension**.

---

## Why This Project Matters

Compared with many existing 3D-aware manipulation policies, this project focuses on a harder but highly practical setting:

- no native point clouds
- no native RGBD observations
- only off-the-shelf dual-view 2D offline robot videos
- one view fixed, one view dynamically moving
- object-centric 3D must be reconstructed before it can be fused into the policy

The main research question is therefore:

> Can we reconstruct dynamic object-centric 3D observations from dual-view 2D offline robot videos, and use them to improve a lightweight VLA backbone such as SmolVLA?

---

## Current Research Directions Requested for Survey

This project should also be positioned against three related directions:

1. **3D point-cloud / object-grounding representations in manipulation**
2. **VLA / robot learning from human or video demonstrations**
3. **Prior VLA-for-manipulation work to verify whether anyone has already proposed the same “dual-view 2D offline data to dynamic object-centric 3D reconstruction” formulation**

A good benchmark reference style for writing and positioning is **ANY3D-VLA**, especially for:
- observation-space motivation
- 2D vs 3D representation taxonomy
- fusion-to-backbone narrative

---

## Recommended Output Files for Visualization

When preparing presentations or papers, the following outputs are the most useful:

### From static multiview demo
```text
demo_objectcentric_multiview_token_v3.py
```
Use:
- prompt overlays
- eye-view reprojection visualizations
- fused point cloud scatter plots
- geometry token JSON summaries

### From episode-level final pipeline
```text
episode_multiview_objectcentric_demo.py
```
Use:
- `overlay_frames/*.png`
- `overlay_all_objects.mp4`
- `pointcloud_frames/*.png`
- `pointcloud_fused.mp4`
- `episode_demo_summary.json`

These are the best materials for PPT / paper figures.

---

## Suggested Next Experiments

- SmolVLA baseline vs SmolVLA + object-centric 3D token
- main-view only vs dual-view fused 3D
- no re-prompt vs periodic image2 re-prompt
- raw DA3 vs calibrated DA3
- static image2 camera assumption vs recovered dynamic pose
- geometry token fusion vs point-cloud branch fusion

---

## Citation

If you use LeRobot in your research, please cite the original LeRobot paper as well as your own project documentation.

```bibtex
@misc{cadene2024lerobot,
    author = {Cadene, Remi and Alibert, Simon and Soare, Alexander and Gallouedec, Quentin and Zouitine, Adil and Palma, Steven and Kooijmans, Pepijn and Aractingi, Michel and Shukor, Mustafa and Aubakirova, Dana and Russi, Martino and Capuano, Francesco and Pascal, Caroline and Choghari, Jade and Moss, Jess and Wolf, Thomas},
    title = {LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch},
    howpublished = "\url{https://github.com/huggingface/lerobot}",
    year = {2024}
}
```

---

## Acknowledgement

This project is built on top of:

- **LeRobot**
- **SmolVLA**
- **LIBERO**
- **SAM2 / SAM3**
- **DepthAnything3**
- **MuJoCo / robosuite / LIBERO simulator**

and extends them toward **digital-twin-guided object-centric 3D observation construction for lightweight VLA learning**.

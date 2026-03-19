# （A）如何eval：

## Lerobot上四个任务
Long-horizon 需要更长时序/多阶段，Goal 更依赖语言目标约束，Object 比 Spatial 更复杂一点，Spatial 最偏几何/位置关系

``````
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


  ``````


## Meta-World上四个任务

``````
你可以先这样跑四个分组。

先设一个 checkpoint 变量；如果你现在只是想先跑通，可以先用社区那个：

CKPT=jadechoghari/smolvla_metaworld

然后分别跑：

OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_easy
mkdir -p "$OUT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=easy \
  --eval.batch_size=1 \
  --eval.n_episodes=280 \
  --output_dir="$OUT"


OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_medium
mkdir -p "$OUT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=medium \
  --eval.batch_size=1 \
  --eval.n_episodes=110 \
  --output_dir="$OUT"
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_hard


mkdir -p "$OUT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=hard \
  --eval.batch_size=1 \
  --eval.n_episodes=60 \
  --output_dir="$OUT"
OUT=/projects/surgical-video-digital-twin/pretrain_params/cwz/smolvla_metaworld_very_hard


mkdir -p "$OUT"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

lerobot-eval \
  --policy.path="$CKPT" \
  --env.type=metaworld \
  --env.task=very_hard \
  --eval.batch_size=1 \
  --eval.n_episodes=50 \
  --output_dir="$OUT"

  ``````

随时更新，目前正在跑的代码1：
``````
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
  
``````


# （B）如何train：
## Lerobot的spatial上baseline

``````
先改环境变量

export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_hub
export LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl


注意两种checkpoint


  --policy.path=HuggingFaceVLA/smolvla_libero \
  --policy.path=HuggingFaceVLA/smolvla_base \

wandb login
``````

执行脚本
``````

conda activate vla
cd /home/wcheng31/lerobot

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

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


训练完之后怎么评估
1）先评估 spatial

用你训练出的 checkpoint 跑同 suite 结果：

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


2）再评估 libero_10

但开发期不要一开始就 100 episodes，先 10：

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


  ``````
正在跑的代码1：

  ``````
这个从base开始的，loss稳定下降，但是人家训练了100k我才10k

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

  ``````

正在跑的代码2：

  ``````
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

  ``````


### data部分
首先用/home/wcheng31/lerobot/cwz/prepare_lerobot_libero_for_sam3.py来解析图片数据,   后续用/home/wcheng31/lerobot/cwz/prepare_libero_video.py解读两个摄像头的video数据
/home/wcheng31/IPCAI2026/sam3/task.py 找到所有的40个task


### masks部分
然后用/home/wcheng31/IPCAI2026/sam3/run_llm_sam3_pipeline.py来分解task获取json文件，同时用于frame level的多个mask生成,位置在/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero
上面mask不太好，决定用Mujoco渲染的,check开头的代码都别管了

先用/home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py 生成结果在/home/wcheng31/lerobot/cwz/render_all_40； 后续升级版：projects的video处理，同时融入llm和submask机制在generate_mujoco_submask.py(这个执行完不用执行generate了，结果在/projects/render_all_40/libero_object/xxx/subtask_init)

然后用/home/wcheng31/lerobot/cwz/generate_mujoco_demo.py 得到补充的语义标签

用/home/wcheng31/IPCAI2026/sam2/run_sam2_from_render_prompts.py完成mask的推理和submask video生成


### depth部分
增量增加第二/第三视角，且不改原 render_info 输出
先再跑一遍升级后的python /home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py \
然后用/home/wcheng31/IPCAI2026/DepthAnythingV2/run_DA3_from_render.py 生成depthanything的depth
用/home/wcheng31/IPCAI2026/DepthAnythingV2/calibrate_da3_depth_multiview.py去校正env中的depth


同步两个文件夹，把cwz移动到projects
 ```
 SRC=/home/wcheng31/lerobot/cwz/render_all_40/
DST=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40/

mkdir -p "$DST"

rsync -avh --ignore-existing "$SRC" "$DST"

```

### 3D object-centric 部分
先跑demo，发现很不错哦/home/wcheng31/lerobot/cwz/demo_objectcentric_multiview_token_v3.py

然后跑video level的depth /home/wcheng31/IPCAI2026/DepthAnythingV2/generate_da3_depth_for_episodes.py

估计eye in hand view的T
/home/wcheng31/lerobot/cwz/recover_eye_in_hand_pose_validate.py
然后存state cache_episode_states_first5.py

最后是/home/wcheng31/lerobot/cwz/episode_multiview_objectcentric_demo.py

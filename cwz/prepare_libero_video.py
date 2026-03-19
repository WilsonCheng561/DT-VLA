#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_lerobot_libero_for_sam3.py

Convert the official LeRobot-format LIBERO dataset into a SAM3-friendly layout:
- group samples by episode
- export FULL episodes as MP4 videos for each camera view
- save the first frame PNG for each camera view
- save:
    * episodes/episode_xxxxxx/videos/<camera_key>.mp4
    * episodes/episode_xxxxxx/first_frames/<camera_key>.png
    * episodes/episode_xxxxxx/meta.json
    * index.jsonl
    * summary.json

This version:
- does NOT use keyframes
- processes the full episode
- keeps available camera views except excluded ones

Tested against the official LeRobotDataset interface:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None


def to_builtin(x: Any) -> Any:
    """Recursively convert tensors / numpy scalars / numpy arrays to JSON-safe Python types."""
    try:
        import torch
    except Exception:
        torch = None

    if x is None:
        return None
    if isinstance(x, (str, int, float, bool)):
        return x
    if torch is not None and isinstance(x, torch.Tensor):
        if x.ndim == 0:
            return x.item()
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return x.item()
        return x.tolist()
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): to_builtin(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_builtin(v) for v in x]
    return str(x)


def json_dump(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2, ensure_ascii=False)


def slugify_camera_key(key: str) -> str:
    # keep dots because LeRobot camera keys often use observation.images.xxx
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", key.strip())
    return safe.strip("_")


def tensor_or_array_to_uint8_hwc(img: Any) -> np.ndarray:
    """
    Convert a LeRobot image item into uint8 HWC RGB numpy array.
    Supports:
      - torch.Tensor in CHW or HWC
      - numpy array in CHW or HWC
      - PIL Image
    """
    try:
        import torch
    except Exception:
        torch = None

    if isinstance(img, Image.Image):
        arr = np.array(img.convert("RGB"))
        return arr.astype(np.uint8)

    if torch is not None and isinstance(img, torch.Tensor):
        arr = img.detach().cpu().numpy()
    elif isinstance(img, np.ndarray):
        arr = img
    else:
        raise TypeError(f"Unsupported image type: {type(img)}")

    if arr.ndim != 3:
        raise ValueError(f"Expected image with 3 dims, got shape={arr.shape}")

    # CHW -> HWC if needed
    if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
        arr = np.transpose(arr, (1, 2, 0))

    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    if arr.shape[-1] != 3:
        raise ValueError(f"Expected 3-channel image, got shape={arr.shape}")

    if arr.dtype == np.uint8:
        return arr

    # Float images: normalize heuristically
    if np.issubdtype(arr.dtype, np.floating):
        maxv = float(arr.max()) if arr.size else 1.0
        minv = float(arr.min()) if arr.size else 0.0
        if maxv <= 1.0 and minv >= 0.0:
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
        return arr

    # integer but not uint8
    return arr.clip(0, 255).astype(np.uint8)


def save_png(img: Any, path: Path) -> None:
    arr = tensor_or_array_to_uint8_hwc(img)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def instruction_from_task(task: str) -> str:
    """LeRobot official dataset already provides natural-language task via item['task'].""" 
    task = task.strip()
    task = task.replace("_", " ")
    task = re.sub(r"\s+", " ", task).strip()
    return task


def build_dataset(dataset_root: Path, episodes: list[int] | None):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    repo_id = "HuggingFaceVLA/libero"
    ds = LeRobotDataset(
        repo_id=repo_id,
        root=dataset_root,
        episodes=episodes,
    )
    return ds


def collect_episodes(
    ds,
    start_idx: int = 0,
    max_episodes: int | None = None,
) -> tuple[dict[int, list[dict[str, Any]]], int]:
    """
    Iterate over dataset sample-by-sample and group by episode_index.

    - start from `start_idx`
    - collect at most `max_episodes` unique episodes
    - return:
        grouped_records, next_start_idx

    This allows chunked processing (e.g. 10 episodes each time) to avoid OOM.
    """
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)

    total = len(ds)
    discovered_eps: list[int] = []
    discovered_set: set[int] = set()

    idx = start_idx
    pbar = tqdm(total=total - start_idx, desc=f"Scanning from idx={start_idx}", unit="sample")

    while idx < total:
        item = ds[idx]

        ep_idx = int(to_builtin(item["episode_index"]))
        frame_idx = int(to_builtin(item["frame_index"])) if "frame_index" in item else idx
        task = str(item["task"]) if "task" in item else ""

        if ep_idx not in discovered_set:
            if max_episodes is not None and len(discovered_eps) >= max_episodes:
                # current sample belongs to a new episode beyond this chunk
                # do not consume it; leave it for the next round
                del item
                break
            discovered_eps.append(ep_idx)
            discovered_set.add(ep_idx)

        record = {
            "global_index": idx,
            "episode_index": ep_idx,
            "frame_index": frame_idx,
            "task": task,
            "timestamp": to_builtin(item.get("timestamp", None)),
            "item": item,  # keep original behavior, but only for this small chunk
        }
        grouped[ep_idx].append(record)

        idx += 1
        pbar.update(1)

    pbar.close()

    for ep_idx in grouped:
        grouped[ep_idx].sort(key=lambda x: x["frame_index"])

    return grouped, idx


def write_mp4(video_path: Path, frames: list[np.ndarray], fps: int = 10) -> None:
    if imageio is None:
        raise ImportError("imageio is required to write mp4 videos. Please install imageio and ffmpeg plugin if needed.")
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(video_path), fps=fps) as writer:
        for frame in frames:
            writer.append_data(frame)


def export_episode(
    ep_idx: int,
    records: list[dict[str, Any]],
    camera_keys: list[str],
    out_root: Path,
    overwrite: bool = False,
    fps: int = 10,
) -> dict[str, Any]:
    ep_dir = out_root / "episodes" / f"episode_{ep_idx:06d}"
    videos_dir = ep_dir / "videos"
    first_frames_dir = ep_dir / "first_frames"

    if ep_dir.exists() and overwrite:
        shutil.rmtree(ep_dir)

    ep_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)
    first_frames_dir.mkdir(parents=True, exist_ok=True)

    frame_ids = [r["frame_index"] for r in records]

    # use the first task string in the episode
    task = records[0]["task"] if records else ""

    exported_videos: dict[str, str | None] = {cam: None for cam in camera_keys}
    exported_first_frames: dict[str, str | None] = {cam: None for cam in camera_keys}

    # collect all frames in memory per camera for one episode
    # this is fine for demo / moderate episode length
    frames_by_camera: dict[str, list[np.ndarray]] = {cam: [] for cam in camera_keys}

    pbar = tqdm(records, desc=f"Exporting episode {ep_idx}", unit="frame")
    for rec in pbar:
        item = rec["item"]

        for cam in camera_keys:
            if cam not in item:
                continue

            arr = tensor_or_array_to_uint8_hwc(item[cam])
            frames_by_camera[cam].append(arr)

            # save the first frame for each camera
            if len(frames_by_camera[cam]) == 1:
                cam_name = slugify_camera_key(cam)
                first_frame_path = first_frames_dir / f"{cam_name}.png"
                Image.fromarray(arr).save(first_frame_path)
                exported_first_frames[cam] = str(first_frame_path)

    # write one mp4 per camera
    for cam in camera_keys:
        if len(frames_by_camera[cam]) == 0:
            continue
        cam_name = slugify_camera_key(cam)
        video_path = videos_dir / f"{cam_name}.mp4"
        write_mp4(video_path, frames_by_camera[cam], fps=fps)
        exported_videos[cam] = str(video_path)

    meta = {
        "episode_index": ep_idx,
        "num_frames_in_episode": len(records),
        "frame_indices_all": frame_ids,
        "camera_keys": camera_keys,
        "task": task,
        "instruction": instruction_from_task(task),
        "global_index_start": records[0]["global_index"] if records else None,
        "global_index_end": records[-1]["global_index"] if records else None,
        "timestamps_preview": [r["timestamp"] for r in records[:5]],
        "exported_videos": exported_videos,
        "exported_first_frames": exported_first_frames,
        "video_fps": fps,
    }

    json_dump(meta, ep_dir / "meta.json")

    return {
        "episode_index": ep_idx,
        "episode_dir": str(ep_dir),
        "task": task,
        "instruction": instruction_from_task(task),
        "camera_keys": camera_keys,
        "num_frames": len(records),
        "videos": exported_videos,
        "first_frames": exported_first_frames,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=str,
        required=True,
        help="Official cached LeRobot dataset root, e.g. .../lerobot_cache/HuggingFaceVLA/libero",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        required=True,
        help="Output folder for SAM3-ready data",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="Optional specific episode indices to load",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Optional limit on number of episodes exported; default=None means export all episodes",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing episode folders in out-root",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="FPS for exported episode videos",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {dataset_root}")

    # Important: use the real official LeRobotDataset interface
    ds = build_dataset(dataset_root=dataset_root, episodes=args.episodes)

    camera_keys = list(ds.meta.camera_keys)
    if not camera_keys:
        raise RuntimeError("No camera keys found in dataset metadata.")

    # Keep both available views:
    #   observation.images.image   -> agentview
    #   observation.images.image2  -> robot0_eye_in_hand
    wanted_camera_keys = [
        "observation.images.image",
        "observation.images.image2",
    ]
    camera_keys = [cam for cam in wanted_camera_keys if cam in camera_keys]

    print("[INFO] Selected camera keys:", camera_keys)

    if not camera_keys:
        raise RuntimeError("No wanted camera keys found in dataset metadata.")

    index_jsonl = out_root / "index.jsonl"
    if index_jsonl.exists() and args.overwrite:
        index_jsonl.unlink()

    exported = []
    total_limit = args.max_episodes
    processed_episodes = 0
    start_idx = 0
    chunk_size = 10

    with index_jsonl.open("w", encoding="utf-8") as f:
        chunk_id = 0

        while start_idx < len(ds):
            if total_limit is not None:
                remaining = total_limit - processed_episodes
                if remaining <= 0:
                    break
                this_chunk_size = min(chunk_size, remaining)
            else:
                this_chunk_size = chunk_size

            print("=" * 80)
            print(f"[Chunk {chunk_id}] start_idx={start_idx}, target_episodes={this_chunk_size}")
            print("=" * 80)

            grouped, next_start_idx = collect_episodes(
                ds,
                start_idx=start_idx,
                max_episodes=this_chunk_size,
            )

            if not grouped:
                break

            ep_list = sorted(grouped.keys())
            pbar_export = tqdm(ep_list, desc=f"Exporting chunk {chunk_id}", unit="episode")

            for ep_idx in pbar_export:
                rec = export_episode(
                    ep_idx=ep_idx,
                    records=grouped[ep_idx],
                    camera_keys=camera_keys,
                    out_root=out_root,
                    overwrite=args.overwrite,
                    fps=args.fps,
                )
                exported.append(rec)
                f.write(json.dumps(to_builtin(rec), ensure_ascii=False) + "\n")
                processed_episodes += 1

            pbar_export.close()

            # release memory from this chunk
            del grouped
            gc.collect()

            start_idx = next_start_idx
            chunk_id += 1

    summary = {
        "dataset_root": str(dataset_root),
        "out_root": str(out_root),
        "num_exported_episodes": len(exported),
        "camera_keys": camera_keys,
        "episodes": [x["episode_index"] for x in exported],
        "video_fps": args.fps,
        "format": {
            "videos": "episodes/episode_xxxxxx/videos/<camera_key>.mp4",
            "first_frames": "episodes/episode_xxxxxx/first_frames/<camera_key>.png",
            "meta": "episodes/episode_xxxxxx/meta.json",
        },
    }
    json_dump(summary, out_root / "summary.json")

    print("=" * 80)
    print("Done.")
    print("dataset_root:", dataset_root)
    print("out_root:", out_root)
    print("num_exported_episodes:", len(exported))
    print("camera_keys:", camera_keys)
    print("video_fps:", args.fps)
    print("=" * 80)


if __name__ == "__main__":
    main()


# export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
# export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
# export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

# Export all episodes:
# python /home/wcheng31/lerobot/cwz/prepare_libero_video.py \
#   --dataset-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3 \
#   --overwrite
#
# Export only selected episodes:
# python /home/wcheng31/lerobot/cwz/prepare_libero_video.py \
#   --dataset-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3 \
#   --episodes 0 1 2 3 4 \
#   --overwrite
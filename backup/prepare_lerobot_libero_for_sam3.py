#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
prepare_lerobot_libero_for_sam3.py

Convert the official LeRobot-format LIBERO dataset into a SAM3-friendly layout:
- group samples by episode
- export key frames as PNGs for each camera view
- extract task instruction from `item["task"]`
- parse instruction into object / placement prompts
- save:
    * episodes/episode_xxxxxx/frames/<camera_key>/<frame_id>.png
    * episodes/episode_xxxxxx/meta.json
    * episodes/episode_xxxxxx/sam3_prompts.json
    * episodes/episode_xxxxxx/keyframes.txt
    * index.jsonl
    * summary.json

Tested against the official LeRobotDataset interface:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm
import gc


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


def generate_candidate_instructions(task: str) -> list[str]:
    """
    Generate a few prompt variants for SAM3.
    Keep them simple and close to the original task wording.
    """
    base = instruction_from_task(task)
    candidates = [base]

    # light paraphrases
    x = base
    x2 = x.replace("pick up", "pick").replace("place it on", "put it on").replace("place it in", "put it in")
    if x2 != x:
        candidates.append(x2)

    x3 = x.replace("pick up", "grasp").replace("place it on", "place it onto").replace("place it in", "place it inside")
    if x3 != x and x3 != x2:
        candidates.append(x3)

    # de-duplicate preserving order
    uniq = []
    seen = set()
    for c in candidates:
        c = c.strip()
        if c and c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def parse_instruction_for_mo_mp(task: str) -> dict[str, Any]:
    """
    Parse the task into object_text and placement_text.

    This is intentionally simple and robust for LIBERO-style tasks.
    We focus on the final manipulation clause, similar to your current project plan.
    """
    text = instruction_from_task(task).lower()

    # split composite tasks and use the final clause as the main manipulation clause
    clauses = [c.strip(" ,.") for c in re.split(r"\band\b", text) if c.strip(" ,.")]
    main_clause = clauses[-1] if clauses else text
    previous_text = " ".join(clauses[:-1])

    def resolve_pronoun_place(place: str) -> str:
        p = place.strip()
        if p != "it":
            return p
        # simple heuristic for "put ... on it" style tasks
        if "stove" in previous_text:
            return "stove top"
        if "plate" in previous_text:
            return "plate"
        if "cabinet" in previous_text:
            return "cabinet"
        if "drawer" in previous_text:
            return "drawer"
        if "microwave" in previous_text:
            return "microwave"
        return p

    # pick up X and place it on Y
    m = re.search(r"place (?:it|the .*?) on (?:the )?(.*)", main_clause)
    if m:
        placement = resolve_pronoun_place(m.group(1).strip())
        # object from earlier pick clause if possible
        m_obj = re.search(r"pick up (?:the )?(.*?)(?: and|$)", text)
        if not m_obj:
            m_obj = re.search(r"pick (?:the )?(.*?)(?: and|$)", text)
        object_text = m_obj.group(1).strip() if m_obj else None
        return {
            "instruction": instruction_from_task(task),
            "task_type": "pick_place_on",
            "main_clause": main_clause,
            "object_text": object_text,
            "placement_text": placement,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    # pick up X and place it in Y
    m = re.search(r"place (?:it|the .*?) in (?:the )?(.*)", main_clause)
    if m:
        placement = resolve_pronoun_place(m.group(1).strip())
        m_obj = re.search(r"pick up (?:the )?(.*?)(?: and|$)", text)
        if not m_obj:
            m_obj = re.search(r"pick (?:the )?(.*?)(?: and|$)", text)
        object_text = m_obj.group(1).strip() if m_obj else None
        return {
            "instruction": instruction_from_task(task),
            "task_type": "pick_place_in",
            "main_clause": main_clause,
            "object_text": object_text,
            "placement_text": placement,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    # direct "put X on Y"
    m = re.search(r"put (?:the )?(.*?) on (?:the )?(.*)", main_clause)
    if m:
        return {
            "instruction": instruction_from_task(task),
            "task_type": "put_on",
            "main_clause": main_clause,
            "object_text": m.group(1).strip(),
            "placement_text": resolve_pronoun_place(m.group(2).strip()),
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    # direct "put X in Y"
    m = re.search(r"put (?:the )?(.*?) in (?:the )?(.*)", main_clause)
    if m:
        return {
            "instruction": instruction_from_task(task),
            "task_type": "put_in",
            "main_clause": main_clause,
            "object_text": m.group(1).strip(),
            "placement_text": resolve_pronoun_place(m.group(2).strip()),
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    # pick up X
    m = re.search(r"pick up (?:the )?(.*)", main_clause)
    if m:
        return {
            "instruction": instruction_from_task(task),
            "task_type": "pick",
            "main_clause": main_clause,
            "object_text": m.group(1).strip(),
            "placement_text": None,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    # open / close / turn on / turn off
    m = re.search(r"turn on (?:the )?(.*)", main_clause)
    if m:
        obj = m.group(1).strip()
        if "stove" in obj:
            obj = "stove knob"
        return {
            "instruction": instruction_from_task(task),
            "task_type": "turn_on",
            "main_clause": main_clause,
            "object_text": obj,
            "placement_text": None,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    m = re.search(r"turn off (?:the )?(.*)", main_clause)
    if m:
        obj = m.group(1).strip()
        if "stove" in obj:
            obj = "stove knob"
        return {
            "instruction": instruction_from_task(task),
            "task_type": "turn_off",
            "main_clause": main_clause,
            "object_text": obj,
            "placement_text": None,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    m = re.search(r"open (?:the )?(.*)", main_clause)
    if m:
        return {
            "instruction": instruction_from_task(task),
            "task_type": "open",
            "main_clause": main_clause,
            "object_text": m.group(1).strip(),
            "placement_text": None,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    m = re.search(r"close (?:the )?(.*)", main_clause)
    if m:
        return {
            "instruction": instruction_from_task(task),
            "task_type": "close",
            "main_clause": main_clause,
            "object_text": m.group(1).strip(),
            "placement_text": None,
            "all_candidate_instructions": generate_candidate_instructions(task),
        }

    return {
        "instruction": instruction_from_task(task),
        "task_type": "unknown",
        "main_clause": main_clause,
        "object_text": None,
        "placement_text": None,
        "all_candidate_instructions": generate_candidate_instructions(task),
    }


def choose_keyframes(frame_ids: list[int]) -> list[int]:
    """
    Choose a small set of keyframes for SAM3 grounding.
    Similar to a RoboGround-like task-level grounding setup:
      start / near-start / quarter / middle / end
    """
    if not frame_ids:
        return []

    n = len(frame_ids)
    candidate_positions = {0, 1, n // 4, n // 2, n - 1}
    keyframes = sorted({frame_ids[pos] for pos in candidate_positions if 0 <= pos < n})
    return keyframes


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

    Different from the old version:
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


def export_episode(
    ep_idx: int,
    records: list[dict[str, Any]],
    camera_keys: list[str],
    out_root: Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    ep_dir = out_root / "episodes" / f"episode_{ep_idx:06d}"
    frames_dir = ep_dir / "frames"

    if ep_dir.exists() and overwrite:
        # remove previous contents only inside that episode dir
        import shutil

        shutil.rmtree(ep_dir)

    ep_dir.mkdir(parents=True, exist_ok=True)

    frame_ids = [r["frame_index"] for r in records]
    keyframes = choose_keyframes(frame_ids)

    # use the first task string in the episode
    task = records[0]["task"] if records else ""
    prompt_info = parse_instruction_for_mo_mp(task)

    exported_frames: dict[str, list[str]] = {cam: [] for cam in camera_keys}

    # save only keyframes for each camera
    record_by_frame = {r["frame_index"]: r for r in records}
    for frame_idx in keyframes:
        rec = record_by_frame[frame_idx]
        item = rec["item"]
        for cam in camera_keys:
            if cam not in item:
                continue
            cam_name = slugify_camera_key(cam)
            out_path = frames_dir / cam_name / f"{frame_idx:06d}.png"
            save_png(item[cam], out_path)
            exported_frames[cam].append(str(out_path))

    meta = {
        "episode_index": ep_idx,
        "num_frames_in_episode": len(records),
        "frame_indices_all": frame_ids,
        "keyframes": keyframes,
        "camera_keys": camera_keys,
        "task": task,
        "instruction": prompt_info["instruction"],
        "global_index_start": records[0]["global_index"] if records else None,
        "global_index_end": records[-1]["global_index"] if records else None,
        "timestamps_preview": [r["timestamp"] for r in records[:5]],
        "exported_frames": exported_frames,
    }

    keyframe_txt = ep_dir / "keyframes.txt"
    keyframe_txt.write_text("\n".join(str(x) for x in keyframes), encoding="utf-8")

    json_dump(meta, ep_dir / "meta.json")
    json_dump(prompt_info, ep_dir / "sam3_prompts.json")

    return {
        "episode_index": ep_idx,
        "episode_dir": str(ep_dir),
        "task": task,
        "instruction": prompt_info["instruction"],
        "object_text": prompt_info["object_text"],
        "placement_text": prompt_info["placement_text"],
        "task_type": prompt_info["task_type"],
        "keyframes": keyframes,
        "camera_keys": camera_keys,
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
        help="Optional limit on number of episodes exported",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing episode folders in out-root",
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
    }
    json_dump(summary, out_root / "summary.json")

    print("=" * 80)
    print("Done.")
    print("dataset_root:", dataset_root)
    print("out_root:", out_root)
    print("num_exported_episodes:", len(exported))
    print("camera_keys:", camera_keys)
    print("=" * 80)


if __name__ == "__main__":
    main()


# export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
# export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
# export HF_LEROBOT_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache

# python /home/wcheng31/lerobot/cwz/prepare_lerobot_libero_for_sam3.py \
#   --dataset-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3 \
#   --overwrite
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

try:
    import torch
except Exception:
    torch = None

from lerobot.datasets.lerobot_dataset import LeRobotDataset


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def to_builtin(x: Any) -> Any:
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


def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_builtin(obj), f, indent=2, ensure_ascii=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero",
    )
    parser.add_argument(
        "--episodes-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes",
    )
    parser.add_argument(
        "--num-episodes",
        type=int,
        default=5,
        help="Cache first N episodes",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    episodes_root = Path(args.episodes_root)

    for ep_idx in range(args.num_episodes):
        print("=" * 80)
        print(f"[RUN] caching episode {ep_idx}")
        print("=" * 80)

        ds = LeRobotDataset(
            repo_id="HuggingFaceVLA/libero",
            root=dataset_root,
            episodes=[ep_idx],
        )

        rows: List[Dict[str, Any]] = []
        task_text = None

        for i in range(len(ds)):
            item = ds[i]

            frame_index = int(to_builtin(item["frame_index"]))
            state = to_builtin(item["observation.state"])
            action = to_builtin(item["action"])
            timestamp = to_builtin(item.get("timestamp", None))

            if task_text is None:
                task_text = str(item.get("task", ""))

            rows.append({
                "frame_index": frame_index,
                "observation_state": state,
                "action": action,
                "timestamp": timestamp,
            })

        out_dir = episodes_root / f"episode_{ep_idx:06d}"
        ensure_dir(out_dir)

        save_json(
            out_dir / "state_cache.json",
            {
                "episode_index": ep_idx,
                "task_text": task_text if task_text is not None else "",
                "num_frames": len(rows),
                "rows": rows,
            },
        )

        print(f"[DONE] saved -> {out_dir / 'state_cache.json'}")

    print("All done.")


if __name__ == "__main__":
    main()


# python /home/wcheng31/lerobot/cwz/cache_episode_states_first5.py \
#   --dataset-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero \
#   --episodes-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes \
#   --num-episodes 5

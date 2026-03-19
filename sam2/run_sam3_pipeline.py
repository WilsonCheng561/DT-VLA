#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import av
import numpy as np
from PIL import Image, ImageDraw
import torch

PROJECT_ROOT = Path("/projects/surgical-video-digital-twin/pretrain_params/cwz")
HF_CACHE_ROOT = PROJECT_ROOT / "hf_cache"
HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_ROOT / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_ROOT / "transformers")
os.environ["HF_DATASETS_CACHE"] = str(PROJECT_ROOT / "hf_datasets")
os.environ["LOG_LEVEL"] = os.environ.get("LOG_LEVEL", "INFO")

from sam3.model_builder import build_sam3_video_predictor


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def ensure_bool_mask(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.squeeze(arr)
    if arr.dtype == np.bool_:
        return arr
    return arr > 0


def draw_overlay(
    image: Image.Image,
    masks_info: List[Dict[str, Any]],
) -> Image.Image:
    img_np = np.array(image).astype(np.uint8)
    out = img_np.copy()

    color_map = {
        "obj": np.array([255, 0, 0], dtype=np.uint8),
        "target": np.array([0, 0, 255], dtype=np.uint8),
    }

    for item in masks_info:
        mask = item["mask"]
        role = item["role"]
        name = item["name"]
        color = color_map["obj"] if role == "obj" else color_map["target"]

        out[mask] = (0.55 * out[mask] + 0.45 * color).astype(np.uint8)

    vis = Image.fromarray(out)
    draw = ImageDraw.Draw(vis)

    for item in masks_info:
        mask = item["mask"]
        role = item["role"]
        name = item["name"]

        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        x = int(xs.mean())
        y = int(ys.mean())
        label = f"{role}: {name}"
        draw.text((x, y), label, fill=(255, 255, 255))

    return vis


class Sam3VideoAdapter:
    def __init__(self, device: str):
        self.predictor = build_sam3_video_predictor().to(device)
        self.device = device

    def _copy_frames_to_seq_dir(self, frame_paths: List[Path], temp_dir: Path) -> Path:
        temp_dir.mkdir(parents=True, exist_ok=True)
        for i, fp in enumerate(frame_paths):
            shutil.copy2(fp, temp_dir / f"{i:06d}.png")
        return temp_dir

    def init_state(self, frame_paths: List[Path], temp_dir: Path):
        video_dir = self._copy_frames_to_seq_dir(frame_paths, temp_dir)
        try:
            return self.predictor.init_state(video_path=str(video_dir))
        except TypeError:
            return self.predictor.init_state(str(video_dir))

    def reset_state(self, state):
        if hasattr(self.predictor, "reset_state"):
            self.predictor.reset_state(state)

    def add_mask(self, state, frame_idx: int, obj_id: int, mask: np.ndarray):
        mask = mask.astype(np.uint8)
        try:
            return self.predictor.add_new_mask(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                mask=mask,
            )
        except TypeError:
            return self.predictor.add_new_mask(state, frame_idx, obj_id, mask)

    def add_box(self, state, frame_idx: int, obj_id: int, box_xyxy: List[int]):
        box = np.array(box_xyxy, dtype=np.float32)
        if hasattr(self.predictor, "add_new_box"):
            try:
                return self.predictor.add_new_box(
                    inference_state=state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    box=box,
                )
            except TypeError:
                return self.predictor.add_new_box(state, frame_idx, obj_id, box)

    def add_points(self, state, frame_idx: int, obj_id: int, point_xy: List[int]):
        if hasattr(self.predictor, "add_new_points"):
            pts = np.array([[point_xy[0], point_xy[1]]], dtype=np.float32)
            labels = np.array([1], dtype=np.int32)
            try:
                return self.predictor.add_new_points(
                    inference_state=state,
                    frame_idx=frame_idx,
                    obj_id=obj_id,
                    points=pts,
                    labels=labels,
                )
            except TypeError:
                return self.predictor.add_new_points(state, frame_idx, obj_id, pts, labels)

    def propagate(self, state):
        return self.predictor.propagate_in_video(state)


def normalize_step_output(step_out: Any):
    if isinstance(step_out, tuple) and len(step_out) == 3:
        frame_idx, obj_ids, mask_logits = step_out
        if isinstance(obj_ids, torch.Tensor):
            obj_ids = obj_ids.detach().cpu().tolist()
        out = {}
        for i, oid in enumerate(obj_ids):
            out[int(oid)] = ensure_bool_mask(mask_logits[i])
        return int(frame_idx), out

    raise RuntimeError(f"Unsupported propagation output: {type(step_out)}")


def write_video(video_path: Path, frame_images: List[Image.Image], fps: int = 10):
    video_path.parent.mkdir(parents=True, exist_ok=True)

    first = np.array(frame_images[0].convert("RGB"))
    h, w = first.shape[:2]

    container = av.open(str(video_path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"

    for img in frame_images:
        arr = np.array(img.convert("RGB"))
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for packet in stream.encode(frame):
            container.mux(packet)

    for packet in stream.encode():
        container.mux(packet)
    container.close()


def process_episode(
    ep_dir: Path,
    out_root: Path,
    camera_key: str,
    predictor: Sam3VideoAdapter,
):
    meta_json = ep_dir / "meta.json"
    prompt_json = ep_dir / "sam3_init_prompts.json"
    if not meta_json.exists() or not prompt_json.exists():
        print(f"[WARN] Missing meta/init prompt in {ep_dir}")
        return

    meta = load_json(meta_json)
    init_info = load_json(prompt_json)

    frames_root = ep_dir / "frames" / camera_key
    if not frames_root.exists():
        candidates = sorted([p for p in (ep_dir / "frames").iterdir() if p.is_dir()])
        if not candidates:
            print(f"[WARN] No frame dirs in {ep_dir}")
            return
        frames_root = candidates[0]
        camera_key = candidates[0].name

    frame_paths = sorted(frames_root.glob("*.png"))
    if not frame_paths:
        print(f"[WARN] No frames in {frames_root}")
        return

    objects = init_info.get("objects", [])
    if len(objects) == 0:
        print(f"[WARN] No init objects in {ep_dir}")
        return

    ep_out = out_root / ep_dir.name
    masks_root = ep_out / "masks"
    video_root = ep_out / "videos"
    meta_root = ep_out / "meta"
    for p in [masks_root, video_root, meta_root]:
        p.mkdir(parents=True, exist_ok=True)

    temp_video_dir = ep_out / "_temp_video_frames"
    if temp_video_dir.exists():
        shutil.rmtree(temp_video_dir)

    state = predictor.init_state(frame_paths, temp_video_dir)
    predictor.reset_state(state)

    obj_registry = {}
    next_obj_id = 1

    # initialize from first-frame semantic prompts
    for item in objects:
        name = item["name"]
        bbox = item.get("bbox_xyxy", None)
        point = item.get("point_xy", None)
        mask_path = item.get("mask_path", None)

        role = "target"
        if "mug" in name or "bowl" in name or "soup" in name or "sauce" in name or "pot" in name:
            role = "obj"

        obj_id = next_obj_id
        next_obj_id += 1

        initialized = False

        if mask_path is not None and Path(mask_path).exists():
            mask = np.array(Image.open(mask_path).convert("L")) > 0
            predictor.add_mask(state, frame_idx=0, obj_id=obj_id, mask=mask.astype(np.uint8))
            initialized = True

        if (not initialized) and bbox is not None:
            predictor.add_box(state, frame_idx=0, obj_id=obj_id, box_xyxy=bbox)
            initialized = True

        if (not initialized) and point is not None:
            predictor.add_points(state, frame_idx=0, obj_id=obj_id, point_xy=point)
            initialized = True

        if initialized:
            obj_registry[obj_id] = {
                "name": name,
                "role": role,
                "bbox_xyxy": bbox,
                "point_xy": point,
                "mask_path": mask_path,
            }

    if len(obj_registry) == 0:
        print(f"[WARN] No valid initialized objects in {ep_dir}")
        if temp_video_dir.exists():
            shutil.rmtree(temp_video_dir)
        return

    per_frame = defaultdict(dict)
    for step_out in predictor.propagate(state):
        frame_idx, obj_masks = normalize_step_output(step_out)
        for obj_id, mask in obj_masks.items():
            if obj_id not in obj_registry:
                continue
            per_frame[frame_idx][obj_id] = mask

    overlay_frames = []

    for frame_idx, frame_path in enumerate(frame_paths):
        image = Image.open(frame_path).convert("RGB")
        frame_mask_meta = []
        draw_items = []

        for obj_id, info in obj_registry.items():
            mask = per_frame.get(frame_idx, {}).get(obj_id, None)
            if mask is None:
                continue

            role = info["role"]
            name = info["name"]

            mask_path = masks_root / f"{frame_idx:06d}_obj{obj_id:02d}.png"
            save_mask(mask, mask_path)

            frame_mask_meta.append(
                {
                    "obj_id": obj_id,
                    "name": name,
                    "role": role,
                    "mask_path": str(mask_path),
                }
            )
            draw_items.append(
                {
                    "obj_id": obj_id,
                    "name": name,
                    "role": role,
                    "mask": mask,
                }
            )

        vis = draw_overlay(image, draw_items)
        overlay_frames.append(vis)

        vis_path = video_root / f"{frame_idx:06d}.png"
        vis.save(vis_path)

        save_json(
            {
                "frame_idx": frame_idx,
                "frame_path": str(frame_path),
                "camera_key": camera_key,
                "objects": frame_mask_meta,
            },
            meta_root / f"{frame_idx:06d}.json",
        )

    video_path = ep_out / "overlay.mp4"
    write_video(video_path, overlay_frames, fps=10)

    save_json(
        {
            "episode_dir": str(ep_dir),
            "camera_key": camera_key,
            "num_frames": len(frame_paths),
            "num_objects": len(obj_registry),
            "video_path": str(video_path),
            "obj_registry": obj_registry,
        },
        ep_out / "summary.json",
    )

    if temp_video_dir.exists():
        shutil.rmtree(temp_video_dir)

    print(f"[DONE] {ep_dir.name} -> {video_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--camera-key", type=str, default="observation.images.image")
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    episode_root = data_root / "episodes"
    if not episode_root.exists():
        raise FileNotFoundError(f"episodes folder not found: {episode_root}")

    episodes = sorted([p for p in episode_root.iterdir() if p.is_dir()])
    if args.max_episodes is not None:
        episodes = episodes[: args.max_episodes]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device = {device}")
    print(f"[INFO] episodes = {len(episodes)}")

    predictor = Sam3VideoAdapter(device=device)

    for ep_dir in episodes:
        process_episode(
            ep_dir=ep_dir,
            out_root=out_root,
            camera_key=args.camera_key,
            predictor=predictor,
        )

    print("Done.")


if __name__ == "__main__":
    main()
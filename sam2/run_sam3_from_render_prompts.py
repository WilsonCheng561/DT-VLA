#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
import traceback
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    import av
except Exception:
    av = None

# ------------------------------------------------------------
# HF cache / logger
# ------------------------------------------------------------
PROJECT_ROOT = Path("/projects/surgical-video-digital-twin/pretrain_params/cwz")
HF_CACHE_ROOT = PROJECT_ROOT / "hf_cache"
HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_ROOT / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_ROOT / "transformers")
os.environ["HF_DATASETS_CACHE"] = str(PROJECT_ROOT / "hf_datasets")
os.environ["LOG_LEVEL"] = os.environ.get("LOG_LEVEL", "INFO").upper()
if os.environ["LOG_LEVEL"] not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
    os.environ["LOG_LEVEL"] = "INFO"

# ------------------------------------------------------------
# SAM3
# ------------------------------------------------------------
from sam3.model_builder import build_sam3_video_predictor


# ============================================================
# basic io
# ============================================================

def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (mask.astype(np.uint8) * 255)
    Image.fromarray(arr).save(path)


def normalize_text(x: str) -> str:
    x = x.strip().lower()
    x = x.replace("_", " ")
    x = re.sub(r"\s+", " ", x)
    return x


def load_mask(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"))
    return arr > 0


def ensure_bool_mask(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.squeeze(arr)
    if arr.dtype == np.bool_:
        return arr
    return arr > 0


def slugify_camera_key(key: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", key.strip())
    return safe.strip("_")


# ============================================================
# render prompt index
# ============================================================

def find_subtask_reports(render_root: Path) -> List[Path]:
    return sorted(render_root.rglob("subtask_init/all_subtasks_report.json"))


def build_render_prompt_index(render_root: Path) -> Dict[str, Path]:
    index: Dict[str, Path] = {}
    reports = find_subtask_reports(render_root)
    print(f"[INFO] found {len(reports)} prompt reports under {render_root}")

    for rp in reports:
        try:
            data = load_json(rp)
            task_text = normalize_text(str(data.get("task_text", "")).strip())
            if not task_text:
                continue
            if task_text not in index:
                index[task_text] = rp
        except Exception as e:
            print(f"[WARN] failed to read {rp}: {e}")

    print(f"[INFO] indexed {len(index)} unique task_text entries")
    return index


# ============================================================
# bbox utils
# ============================================================

def xyxy_to_xywh_normalized(
    box_xyxy: Optional[List[float]],
    image_size_hw: Tuple[int, int],
) -> Optional[np.ndarray]:
    """
    Convert pixel box [x0, y0, x1, y1]
    to normalized xywh in [0,1], shape [1,4], dtype float32.
    image_size_hw = (H, W)
    """
    if box_xyxy is None or len(box_xyxy) != 4:
        return None

    H, W = image_size_hw
    if H <= 0 or W <= 0:
        return None

    x0, y0, x1, y1 = map(float, box_xyxy)

    w = x1 - x0 + 1.0
    h = y1 - y0 + 1.0
    if w <= 0 or h <= 0:
        return None

    x = x0 / float(W)
    y = y0 / float(H)
    w = w / float(W)
    h = h / float(H)

    arr = np.array([[x, y, w, h]], dtype=np.float32)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


# ============================================================
# episode loading
# ============================================================

def find_episode_dirs(episodes_root: Path) -> List[Path]:
    if not episodes_root.exists():
        raise FileNotFoundError(f"episodes root not found: {episodes_root}")
    return sorted([p for p in episodes_root.iterdir() if p.is_dir()])


def choose_camera_keys(ep_dir: Path, requested: Optional[List[str]] = None) -> List[str]:
    meta_path = ep_dir / "meta.json"
    if not meta_path.exists():
        return requested or []

    meta = load_json(meta_path)
    available = list(meta.get("camera_keys", []))

    if requested is None or len(requested) == 0:
        return available

    out = []
    for k in requested:
        if k in available:
            out.append(k)
    return out


def extract_frames_from_mp4(video_path: Path, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: List[Path] = []

    if imageio is not None:
        try:
            reader = imageio.get_reader(str(video_path))
            for idx, frame in enumerate(reader):
                img = Image.fromarray(np.asarray(frame).astype(np.uint8)).convert("RGB")
                fp = out_dir / f"{idx:06d}.png"
                img.save(fp)
                frame_paths.append(fp)
            reader.close()
            if len(frame_paths) > 0:
                return frame_paths
        except Exception as e:
            print(f"[WARN] imageio decode failed for {video_path}: {e}")

    if av is not None:
        try:
            container = av.open(str(video_path))
            stream = container.streams.video[0]

            idx = 0
            for frame in container.decode(stream):
                img = frame.to_image().convert("RGB")
                fp = out_dir / f"{idx:06d}.png"
                img.save(fp)
                frame_paths.append(fp)
                idx += 1

            container.close()

            if len(frame_paths) > 0:
                return frame_paths
        except Exception as e:
            print(f"[WARN] av decode failed for {video_path}: {e}")

    raise RuntimeError(f"Failed to decode mp4: {video_path}")


def get_episode_frame_paths(
    ep_dir: Path,
    camera_key: str,
    temp_root: Path,
) -> Tuple[List[Path], str]:
    """
    Supports both:
    1) episodes/.../frames/<camera_key>/*.png
    2) episodes/.../videos/<camera_key>.mp4
    """
    frames_dir = ep_dir / "frames" / camera_key
    if frames_dir.exists():
        fps = sorted(frames_dir.glob("*.png"))
        if len(fps) > 0:
            return fps, "frames"

    video_path = ep_dir / "videos" / f"{camera_key}.mp4"
    if video_path.exists():
        out_dir = temp_root / ep_dir.name / camera_key
        if out_dir.exists():
            shutil.rmtree(out_dir)
        fps = extract_frames_from_mp4(video_path, out_dir)
        return fps, "video"

    raise FileNotFoundError(
        f"Neither frames nor video found for episode={ep_dir.name}, camera={camera_key}"
    )


# ============================================================
# prompt matching
# ============================================================

def get_episode_task_text(ep_dir: Path) -> str:
    meta_path = ep_dir / "meta.json"
    if not meta_path.exists():
        return ""
    meta = load_json(meta_path)
    return normalize_text(str(meta.get("task", "")).strip())


def collect_subtask_prompt_assets(report_path: Path) -> dict[str, Any]:
    report = load_json(report_path)
    subtask_init_dir = report_path.parent

    enriched_subtasks = []
    for st in report.get("subtasks", []):
        sid = int(st["subtask_id"])
        st_dir = subtask_init_dir / f"subtask_{sid:02d}"

        mo = st.get("mo", {})
        mp = st.get("mp", {})

        mo_mask_path = st_dir / mo["mask_file"] if mo.get("mask_file", None) else None
        mp_mask_path = st_dir / mp["mask_file"] if mp.get("mask_file", None) else None

        enriched_subtasks.append(
            {
                "subtask_id": sid,
                "object": st.get("object", None),
                "target": st.get("target", None),
                "relation": st.get("relation", "unknown"),
                "mo": {
                    **mo,
                    "mask_path": str(mo_mask_path) if mo_mask_path is not None else None,
                    "bbox_xyxy": mo.get("bbox_xyxy", None),
                    "point_xy": mo.get("point_xy", None),
                },
                "mp": {
                    **mp,
                    "mask_path": str(mp_mask_path) if mp_mask_path is not None else None,
                    "bbox_xyxy": mp.get("bbox_xyxy", None),
                    "point_xy": mp.get("point_xy", None),
                },
            }
        )

    return {
        "task_text": report.get("task_text", ""),
        "suite": report.get("suite", ""),
        "task_id": report.get("task_id", -1),
        "subtasks": enriched_subtasks,
        "report_path": str(report_path),
    }


# ============================================================
# SAM3 backend adapter
# ============================================================

class Sam3VideoAdapter:
    """
    Use backend-level API directly:
      - backend.init_state(...)
      - backend.reset_state(...)
      - backend.add_prompt(...)
      - backend.propagate_in_video(...)

    This path is more stable for box prompts in your local SAM3 build.
    """

    def __init__(self, device: str):
        self.predictor = build_sam3_video_predictor()
        self.device = device

        if hasattr(self.predictor, "model") and self.predictor.model is not None:
            self.backend = self.predictor.model
        else:
            self.backend = self.predictor

        print(f"[INFO] predictor type   = {type(self.predictor).__name__}")
        print(f"[INFO] backend type     = {type(self.backend).__name__}")

        if hasattr(self.backend, "init_state"):
            try:
                print(f"[INFO] backend.init_state signature = {inspect.signature(self.backend.init_state)}")
            except Exception:
                pass

        if hasattr(self.backend, "add_prompt"):
            try:
                print(f"[INFO] backend.add_prompt signature = {inspect.signature(self.backend.add_prompt)}")
            except Exception:
                pass

        if hasattr(self.backend, "propagate_in_video"):
            try:
                print(f"[INFO] backend.propagate_in_video signature = {inspect.signature(self.backend.propagate_in_video)}")
            except Exception:
                pass

    def init_state_from_frames(self, frame_paths: List[Path], temp_video_dir: Path):
        temp_video_dir.mkdir(parents=True, exist_ok=True)

        for i, fp in enumerate(frame_paths):
            dst = temp_video_dir / f"{i:06d}.png"
            if not dst.exists():
                shutil.copy2(fp, dst)

        return self.backend.init_state(str(temp_video_dir))

    def reset_state(self, state):
        return self.backend.reset_state(state)

    def add_box(
        self,
        state,
        frame_idx: int,
        obj_id: int,
        box_xyxy: Optional[List[float]],
        image_w: int,
        image_h: int,
    ) -> bool:
        boxes_xywh = xyxy_to_xywh_normalized(
            box_xyxy=box_xyxy,
            image_size_hw=(image_h, image_w),
        )
        if boxes_xywh is None:
            print(f"[WARN] skip obj_id={obj_id}, invalid bbox_xyxy={box_xyxy}, image_size_hw=({image_h}, {image_w})")
            return False

        box_labels = np.array([1], dtype=np.int32)

        print(
            f"[DEBUG] backend.add_box obj_id={obj_id}, frame_idx={frame_idx}, "
            f"box_xyxy={box_xyxy}, boxes_xywh={boxes_xywh.tolist()}"
        )

        try:
            self.backend.add_prompt(
                inference_state=state,
                frame_idx=int(frame_idx),
                boxes_xywh=boxes_xywh,
                box_labels=box_labels,
                obj_id=int(obj_id),
                rel_coordinates=True,
            )
            return True
        except Exception:
            print(f"[DEBUG] add_box numpy failed for obj_id={obj_id}, box_xyxy={box_xyxy}")
            print(f"[DEBUG] image_w={image_w}, image_h={image_h}")
            print(f"[DEBUG] normalized boxes_xywh={boxes_xywh}")
            print(f"[DEBUG] boxes_xywh dtype={boxes_xywh.dtype}, shape={boxes_xywh.shape}")
            print(f"[DEBUG] box_labels dtype={box_labels.dtype}, shape={box_labels.shape}")
            print(traceback.format_exc())

        try:
            boxes_xywh_t = torch.from_numpy(boxes_xywh).float()
            box_labels_t = torch.from_numpy(box_labels).int()

            self.backend.add_prompt(
                inference_state=state,
                frame_idx=int(frame_idx),
                boxes_xywh=boxes_xywh_t,
                box_labels=box_labels_t,
                obj_id=int(obj_id),
                rel_coordinates=True,
            )
            return True
        except Exception:
            print(f"[DEBUG] add_box torch failed for obj_id={obj_id}, box_xyxy={box_xyxy}")
            print(f"[DEBUG] image_w={image_w}, image_h={image_h}")
            print(f"[DEBUG] normalized boxes_xywh={boxes_xywh}")
            print(traceback.format_exc())
            raise

    def propagate(self, state):
        return self.backend.propagate_in_video(state)


# ============================================================
# normalize propagation outputs
# ============================================================

def normalize_step_output(step_out: Any) -> Tuple[int, Dict[int, np.ndarray]]:
    """
    Normalize propagation output from different SAM3 variants.

    Supported patterns:
      1) (frame_idx, obj_ids, mask_logits)
      2) (frame_idx, masks_dict)
      3) (frame_idx, obj_ids, mask_logits, ...)
      4) {
            "frame_idx": ...,
            "out_obj_ids": ...,
            "out_mask_logits": ...
         }
      5) {
            "frame_idx": ...,
            "obj_ids": ...,
            "mask_logits": ...
         }
      6) {
            "frame_idx": ...,
            "masks": {obj_id: mask, ...}
         }
    """

    def _to_obj_mask_dict(obj_ids: Any, mask_logits: Any) -> Dict[int, np.ndarray]:
        if isinstance(obj_ids, torch.Tensor):
            obj_ids = obj_ids.detach().cpu().tolist()

        out: Dict[int, np.ndarray] = {}

        if isinstance(mask_logits, torch.Tensor):
            for i, oid in enumerate(obj_ids):
                out[int(oid)] = ensure_bool_mask(mask_logits[i])
            return out

        if isinstance(mask_logits, np.ndarray):
            for i, oid in enumerate(obj_ids):
                out[int(oid)] = ensure_bool_mask(mask_logits[i])
            return out

        if isinstance(mask_logits, (list, tuple)):
            for i, oid in enumerate(obj_ids):
                out[int(oid)] = ensure_bool_mask(mask_logits[i])
            return out

        raise RuntimeError(
            f"Unsupported mask_logits type for obj_ids pairing: {type(mask_logits)}"
        )

    # dict style
    if isinstance(step_out, dict):
        frame_idx = int(step_out.get("frame_idx", step_out.get("frame_id", 0)))

        if "out_obj_ids" in step_out and "out_mask_logits" in step_out:
            return frame_idx, _to_obj_mask_dict(
                step_out["out_obj_ids"],
                step_out["out_mask_logits"],
            )

        if "obj_ids" in step_out and "mask_logits" in step_out:
            return frame_idx, _to_obj_mask_dict(
                step_out["obj_ids"],
                step_out["mask_logits"],
            )

        if "masks" in step_out:
            maybe_masks = step_out["masks"]
            if isinstance(maybe_masks, dict):
                out = {int(k): ensure_bool_mask(v) for k, v in maybe_masks.items()}
                return frame_idx, out

        raise RuntimeError(
            f"Unsupported dict propagation format. keys={list(step_out.keys())}"
        )

    # tuple/list style
    if isinstance(step_out, (tuple, list)):
        if len(step_out) >= 3:
            frame_idx = int(step_out[0])
            obj_ids = step_out[1]
            mask_logits = step_out[2]
            return frame_idx, _to_obj_mask_dict(obj_ids, mask_logits)

        if len(step_out) == 2:
            frame_idx = int(step_out[0])
            maybe_masks = step_out[1]
            if isinstance(maybe_masks, dict):
                out = {int(k): ensure_bool_mask(v) for k, v in maybe_masks.items()}
                return frame_idx, out

        try:
            preview = []
            for x in step_out:
                if isinstance(x, torch.Tensor):
                    preview.append(f"Tensor(shape={tuple(x.shape)}, dtype={x.dtype})")
                else:
                    preview.append(f"{type(x)}")
            raise RuntimeError(
                f"Unsupported propagation tuple/list format: len={len(step_out)}, parts={preview}"
            )
        except Exception:
            raise RuntimeError(
                f"Unsupported propagation tuple/list format: len={len(step_out)}"
            )

    raise RuntimeError(f"Unsupported propagation output type: {type(step_out)}")


# ============================================================
# overlay drawing
# ============================================================

def get_small_font(size: int = 10):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def mask_centroid(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.mean()), int(ys.mean())


def draw_overlay_frame(
    image: Image.Image,
    draw_items: List[Dict[str, Any]],
    alpha: float = 0.45,
    font_size: int = 10,
) -> Image.Image:
    base = np.array(image.convert("RGB")).astype(np.uint8)
    out = base.copy()

    color_map = {
        "mo": np.array([220, 40, 40], dtype=np.uint8),
        "mp": np.array([40, 80, 220], dtype=np.uint8),
    }

    for item in draw_items:
        mask = item["mask"]
        role = item["role"]
        color = color_map["mo"] if role == "mo" else color_map["mp"]
        out[mask] = ((1.0 - alpha) * out[mask].astype(np.float32) + alpha * color.astype(np.float32)).astype(np.uint8)

    vis = Image.fromarray(out)
    draw = ImageDraw.Draw(vis)
    font = get_small_font(font_size)

    for item in draw_items:
        mask = item["mask"]
        role = item["role"]
        sid = item["subtask_id"]
        name = item["name"]

        c = mask_centroid(mask)
        if c is None:
            continue
        x, y = c

        label = f"{role.upper()}: {name}" if name else f"{role.upper()}{sid+1}"
        draw.text((x, y), label, fill=(255, 255, 255), font=font)

    return vis


def write_video(video_path: Path, frame_images: List[Image.Image], fps: int = 10):
    video_path.parent.mkdir(parents=True, exist_ok=True)

    if imageio is not None:
        try:
            with imageio.get_writer(str(video_path), fps=fps) as writer:
                for img in frame_images:
                    writer.append_data(np.array(img.convert("RGB")))
            return
        except Exception as e:
            print(f"[WARN] imageio write failed for {video_path}: {e}")

    if av is not None:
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
        return

    raise RuntimeError("Failed to write mp4 video: neither imageio nor av is available.")


# ============================================================
# core episode processing
# ============================================================

def process_one_episode_camera(
    ep_dir: Path,
    camera_key: str,
    prompt_assets: dict[str, Any],
    predictor: Sam3VideoAdapter,
    temp_extract_root: Path,
    temp_predict_root: Path,
    fps: int,
    save_masks: bool,
) -> None:
    frame_paths, frame_source = get_episode_frame_paths(
        ep_dir=ep_dir,
        camera_key=camera_key,
        temp_root=temp_extract_root,
    )

    print(f"[INFO] episode={ep_dir.name} camera={camera_key} frame_source={frame_source} num_frames={len(frame_paths)}")

    if len(frame_paths) == 0:
        print(f"[WARN] no frames found for {ep_dir.name} {camera_key}")
        return

    episode_videos_dir = ep_dir / "videos"
    episode_videos_dir.mkdir(parents=True, exist_ok=True)

    subtask_root = ep_dir / "sam3_subtasks"
    subtask_root.mkdir(parents=True, exist_ok=True)

    state_dir = temp_predict_root / ep_dir.name / slugify_camera_key(camera_key)
    if state_dir.exists():
        shutil.rmtree(state_dir)

    state = predictor.init_state_from_frames(frame_paths, state_dir)
    predictor.reset_state(state)

    first_img = Image.open(frame_paths[0]).convert("RGB")
    first_w, first_h = first_img.size

    obj_registry: Dict[int, Dict[str, Any]] = {}
    next_obj_id = 1

    subtask_map = {int(x["subtask_id"]): x for x in prompt_assets["subtasks"]}

    # initialize from first-frame Mo/Mp boxes
    for sid in sorted(subtask_map.keys()):
        st = subtask_map[sid]

        mo = st.get("mo", {})
        mp = st.get("mp", {})

        mo_bbox_xyxy = mo.get("bbox_xyxy", None)
        mp_bbox_xyxy = mp.get("bbox_xyxy", None)

        # Mo
        if mo_bbox_xyxy is not None:
            oid = next_obj_id
            next_obj_id += 1

            ok = predictor.add_box(
                state=state,
                frame_idx=0,
                obj_id=oid,
                box_xyxy=mo_bbox_xyxy,
                image_w=first_w,
                image_h=first_h,
            )

            if ok:
                obj_registry[oid] = {
                    "subtask_id": sid,
                    "role": "mo",
                    "name": st.get("object", None),
                    "semantic_name": mo.get("semantic_name", None),
                    "init_bbox_xyxy": mo_bbox_xyxy,
                }

        # Mp
        if mp_bbox_xyxy is not None:
            oid = next_obj_id
            next_obj_id += 1

            ok = predictor.add_box(
                state=state,
                frame_idx=0,
                obj_id=oid,
                box_xyxy=mp_bbox_xyxy,
                image_w=first_w,
                image_h=first_h,
            )

            if ok:
                obj_registry[oid] = {
                    "subtask_id": sid,
                    "role": "mp",
                    "name": st.get("target", None),
                    "semantic_name": mp.get("semantic_name", None),
                    "init_bbox_xyxy": mp_bbox_xyxy,
                }

    if len(obj_registry) == 0:
        print(f"[WARN] no valid init boxes for {ep_dir.name} camera={camera_key}")
        return

    per_frame: Dict[int, Dict[int, np.ndarray]] = defaultdict(dict)

    prop_iter = predictor.propagate(state)
    debug_printed = False

    for step_out in prop_iter:
        if not debug_printed:
            print("[DEBUG] first propagate step_out type:", type(step_out))
            if isinstance(step_out, dict):
                print("[DEBUG] first propagate dict keys:", list(step_out.keys()))
                for k, v in step_out.items():
                    if isinstance(v, torch.Tensor):
                        print(f"[DEBUG]   {k}: Tensor shape={tuple(v.shape)} dtype={v.dtype}")
                    else:
                        print(f"[DEBUG]   {k}: type={type(v)}")
            elif isinstance(step_out, (tuple, list)):
                print("[DEBUG] first propagate tuple/list len:", len(step_out))
                for i, v in enumerate(step_out):
                    if isinstance(v, torch.Tensor):
                        print(f"[DEBUG]   idx={i}: Tensor shape={tuple(v.shape)} dtype={v.dtype}")
                    else:
                        print(f"[DEBUG]   idx={i}: type={type(v)}")
            debug_printed = True

        frame_idx, obj_masks = normalize_step_output(step_out)
        for obj_id, mask in obj_masks.items():
            if obj_id not in obj_registry:
                continue
            per_frame[frame_idx][obj_id] = mask

    # guarantee frame 0 from original render masks if available
    for oid, info in obj_registry.items():
        sid = int(info["subtask_id"])
        role = info["role"]
        st = subtask_map[sid]

        if role == "mo":
            mpath = st["mo"].get("mask_path", None)
        else:
            mpath = st["mp"].get("mask_path", None)

        if mpath is not None and Path(mpath).exists():
            per_frame[0][oid] = load_mask(Path(mpath))

    subtask_to_objids: Dict[int, List[int]] = defaultdict(list)
    for obj_id, info in obj_registry.items():
        subtask_to_objids[int(info["subtask_id"])].append(obj_id)

    for sid, obj_ids in sorted(subtask_to_objids.items()):
        st = subtask_map[sid]
        overlay_frames: List[Image.Image] = []

        st_dir = subtask_root / f"subtask_{sid+1}"
        st_dir.mkdir(parents=True, exist_ok=True)

        masks_dir = st_dir / "masks"
        meta_dir = st_dir / "meta"
        if save_masks:
            masks_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        for frame_idx, frame_path in enumerate(frame_paths):
            img = Image.open(frame_path).convert("RGB")
            draw_items = []
            frame_meta = {
                "episode": ep_dir.name,
                "camera_key": camera_key,
                "frame_idx": frame_idx,
                "frame_path": str(frame_path),
                "subtask_id": sid,
                "object": st.get("object", None),
                "target": st.get("target", None),
                "relation": st.get("relation", "unknown"),
                "objects": [],
            }

            for obj_id in obj_ids:
                info = obj_registry[obj_id]
                mask = per_frame.get(frame_idx, {}).get(obj_id, None)
                if mask is None:
                    continue

                role = info["role"]
                name = info["name"]

                if save_masks:
                    mask_path = masks_dir / f"{frame_idx:06d}_{role}.png"
                    save_mask(mask, mask_path)
                    mask_path_str = str(mask_path)
                else:
                    mask_path_str = None

                draw_items.append(
                    {
                        "obj_id": obj_id,
                        "subtask_id": sid,
                        "role": role,
                        "name": name,
                        "mask": mask,
                    }
                )

                frame_meta["objects"].append(
                    {
                        "obj_id": obj_id,
                        "role": role,
                        "name": name,
                        "mask_path": mask_path_str,
                        "init_bbox_xyxy": info.get("init_bbox_xyxy", None),
                    }
                )

            vis = draw_overlay_frame(
                image=img,
                draw_items=draw_items,
                alpha=0.45,
                font_size=10,
            )
            overlay_frames.append(vis)
            save_json(frame_meta, meta_dir / f"{frame_idx:06d}.json")

        video_path = episode_videos_dir / f"task{sid+1}.mp4"
        write_video(video_path, overlay_frames, fps=fps)

        summary = {
            "episode_dir": str(ep_dir),
            "camera_key": camera_key,
            "frame_source": frame_source,
            "num_frames": len(frame_paths),
            "fps": fps,
            "prompt_report_path": prompt_assets["report_path"],
            "subtask_id": sid,
            "object": st.get("object", None),
            "target": st.get("target", None),
            "relation": st.get("relation", "unknown"),
            "video_path": str(video_path),
        }
        save_json(summary, st_dir / "summary.json")

        print(f"[DONE] {ep_dir.name} | {camera_key} | subtask={sid+1} -> {video_path}")


# ============================================================
# main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--render-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40",
    )
    parser.add_argument(
        "--episodes-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/sam3_overlay_from_render_prompts_tmp",
        help="Only used as temporary workspace for decoded / predictor frames.",
    )
    parser.add_argument(
        "--camera-keys",
        type=str,
        default="observation.images.image",
        help="Comma-separated camera keys. Default only uses observation.images.image.",
    )
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help="Demo mode: process only first N matched episodes. None = all.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--save-masks",
        action="store_true",
        help="Also save propagated masks per frame under episode/sam3_subtasks/",
    )
    args = parser.parse_args()

    render_root = Path(args.render_root)
    episodes_root = Path(args.episodes_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    requested_camera_keys = []
    if args.camera_keys.strip():
        requested_camera_keys = [x.strip() for x in args.camera_keys.split(",") if x.strip()]

    render_index = build_render_prompt_index(render_root)
    episode_dirs = find_episode_dirs(episodes_root)

    matched: List[Tuple[Path, Path]] = []
    for ep_dir in episode_dirs:
        task_text = get_episode_task_text(ep_dir)
        if not task_text:
            print(f"[WARN] no task text in {ep_dir}")
            continue
        if task_text not in render_index:
            print(f"[WARN] no render prompt match for {ep_dir.name}: {task_text}")
            continue
        matched.append((ep_dir, render_index[task_text]))

    print(f"[INFO] matched episodes = {len(matched)}")

    if args.max_episodes is not None:
        matched = matched[: args.max_episodes]
        print(f"[INFO] truncated to max_episodes = {args.max_episodes}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] device = {device}")

    predictor = Sam3VideoAdapter(device=device)

    temp_extract_root = out_root / "_temp_decoded_frames"
    temp_predict_root = out_root / "_temp_predict_frames"

    for ep_dir, report_path in matched:
        prompt_assets = collect_subtask_prompt_assets(report_path)
        camera_keys = choose_camera_keys(ep_dir, requested=requested_camera_keys)

        if len(camera_keys) == 0:
            print(f"[WARN] no valid camera keys for {ep_dir.name}")
            continue

        print("=" * 80)
        print(f"[RUN] episode={ep_dir.name}")
        print(f"[RUN] task={prompt_assets['task_text']}")
        print(f"[RUN] report={report_path}")
        print(f"[RUN] camera_keys={camera_keys}")
        print("=" * 80)

        for cam in camera_keys:
            try:
                process_one_episode_camera(
                    ep_dir=ep_dir,
                    camera_key=cam,
                    prompt_assets=prompt_assets,
                    predictor=predictor,
                    temp_extract_root=temp_extract_root,
                    temp_predict_root=temp_predict_root,
                    fps=args.fps,
                    save_masks=args.save_masks,
                )
            except Exception as e:
                print(f"[FAIL] episode={ep_dir.name} camera={cam}: {repr(e)}")
                print(traceback.format_exc())

    try:
        if temp_extract_root.exists():
            shutil.rmtree(temp_extract_root)
        if temp_predict_root.exists():
            shutil.rmtree(temp_predict_root)
    except Exception:
        pass

    print("Done.")


if __name__ == "__main__":
    main()
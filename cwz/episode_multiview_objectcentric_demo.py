#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import re
import sys
import json
import shutil
import traceback
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    import av
except Exception:
    av = None

try:
    import torch
except Exception:
    torch = None

try:
    import open3d as o3d
except Exception:
    o3d = None

from scipy.spatial.transform import Rotation as R

sys.path.insert(0, "/home/wcheng31/IPCAI2026/sam2")
from sam2.build_sam import build_sam2_video_predictor


# ============================================================
# basic io
# ============================================================

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def save_mask(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    cv2.imwrite(str(path), (mask.astype(np.uint8) * 255))


def normalize_text(x: str) -> str:
    x = x.strip().lower().replace("_", " ")
    x = re.sub(r"\s+", " ", x)
    return x


def ensure_bool_mask(x: Any) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.squeeze(arr)
    if arr.dtype == np.bool_:
        return arr.astype(np.uint8)
    return (arr > 0).astype(np.uint8)


def deterministic_color(idx: int) -> Tuple[int, int, int]:
    palette = [
        (60, 60, 235),
        (235, 180, 60),
        (60, 200, 60),
        (220, 60, 220),
        (60, 220, 220),
        (220, 140, 60),
        (160, 80, 220),
        (180, 220, 80),
    ]
    return palette[idx % len(palette)]


def parse_episode_index_from_name(ep_name: str) -> int:
    m = re.search(r"episode_(\d+)", ep_name)
    if m is None:
        raise ValueError(f"Cannot parse episode index from {ep_name}")
    return int(m.group(1))


# ============================================================
# cached state
# ============================================================

def load_episode_state_cache(ep_dir: Path) -> Tuple[Dict[int, np.ndarray], str]:
    cache_path = ep_dir / "state_cache.json"
    if not cache_path.exists():
        raise FileNotFoundError(f"Missing state cache: {cache_path}")

    j = load_json(cache_path)
    task_text = str(j.get("task_text", ""))

    state_map: Dict[int, np.ndarray] = {}
    for row in j.get("rows", []):
        frame_idx = int(row["frame_index"])
        state = np.asarray(row["observation_state"], dtype=np.float64)
        state_map[frame_idx] = state

    if len(state_map) == 0:
        raise RuntimeError(f"state_cache.json is empty: {cache_path}")

    return state_map, task_text


# ============================================================
# pose recovery for image2
# ============================================================

def make_T(Rm: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = t.reshape(3)
    return T


def get_default_T_right_hand_cam() -> np.ndarray:
    return np.array(
        [
            [0.0, -1.0, 0.0, 0.05],
            [1.0,  0.0, 0.0, 0.00],
            [0.0,  0.0, 1.0, 0.00],
            [0.0,  0.0, 0.0, 1.00],
        ],
        dtype=np.float64,
    )


def load_T_right_hand_cam(
    extrinsics_report_json: Optional[str],
    T_right_hand_cam_json: Optional[str],
) -> Tuple[np.ndarray, str]:
    if T_right_hand_cam_json is not None:
        arr = np.asarray(json.loads(T_right_hand_cam_json), dtype=np.float64)
        if arr.shape != (4, 4):
            raise ValueError("--T-right-hand-cam-json must decode to 4x4 matrix")
        return arr, "cli_json"

    if extrinsics_report_json is not None:
        j = load_json(extrinsics_report_json)
        if "mujoco_camera_parent_extrinsics" in j and "T_parent_body_cam" in j["mujoco_camera_parent_extrinsics"]:
            arr = np.asarray(j["mujoco_camera_parent_extrinsics"]["T_parent_body_cam"], dtype=np.float64)
            if arr.shape != (4, 4):
                raise ValueError("T_parent_body_cam in extrinsics report is not 4x4")
            return arr, f"extrinsics_report:{extrinsics_report_json}"

    return get_default_T_right_hand_cam(), "default_recovered_constant"


def state_to_T_world_right_hand(state8: np.ndarray, pose_mode: str = "xyz-euler") -> np.ndarray:
    s = np.asarray(state8, dtype=np.float64).reshape(-1)
    xyz = s[:3]
    rot = s[3:6]

    if pose_mode == "xyz-euler":
        Rm = R.from_euler("xyz", rot).as_matrix()
    elif pose_mode == "zyx-euler":
        Rm = R.from_euler("zyx", rot).as_matrix()
    elif pose_mode == "rotvec":
        Rm = R.from_rotvec(rot).as_matrix()
    else:
        raise ValueError(f"Unsupported pose_mode: {pose_mode}")

    return make_T(Rm, xyz)


def recover_T_world_cam_side_from_state(
    state8: np.ndarray,
    T_right_hand_cam: np.ndarray,
    pose_mode: str = "xyz-euler",
) -> np.ndarray:
    T_world_right_hand = state_to_T_world_right_hand(state8, pose_mode=pose_mode)
    return T_world_right_hand @ T_right_hand_cam


# ============================================================
# prompt + render index
# ============================================================

def bbox_to_mask(box_xyxy: Optional[List[float]], H: int, W: int) -> Optional[np.ndarray]:
    if box_xyxy is None or len(box_xyxy) != 4:
        return None
    x0, y0, x1, y1 = [int(round(float(v))) for v in box_xyxy]
    x0 = max(0, min(W - 1, x0))
    x1 = max(0, min(W - 1, x1))
    y0 = max(0, min(H - 1, y0))
    y1 = max(0, min(H - 1, y1))
    if x1 <= x0 or y1 <= y0:
        return None
    mask = np.zeros((H, W), dtype=np.uint8)
    mask[y0:y1 + 1, x0:x1 + 1] = 1
    return mask


def mask_to_bbox(mask: np.ndarray, min_pixels: int = 20) -> Optional[List[int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) < min_pixels:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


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
            if task_text and task_text not in index:
                index[task_text] = rp
        except Exception as e:
            print(f"[WARN] failed to read {rp}: {e}")
    print(f"[INFO] indexed {len(index)} unique task_text entries")
    return index


def collect_subtask_prompt_assets(report_path: Path) -> Dict[str, Any]:
    report = load_json(report_path)
    subtask_init_dir = report_path.parent
    enriched_subtasks = []
    for st in report.get("subtasks", []):
        sid = int(st["subtask_id"])
        st_dir = subtask_init_dir / f"subtask_{sid:02d}"
        st_report_path = st_dir / "subtask_report.json"
        st_report = load_json(st_report_path) if st_report_path.exists() else st
        enriched_subtasks.append({
            "subtask_id": sid,
            "object": st_report.get("object"),
            "target": st_report.get("target"),
            "relation": st_report.get("relation", "unknown"),
            "mo": st_report.get("mo", {}),
            "mp": st_report.get("mp", {}),
            "subtask_dir": str(st_dir),
        })
    return {
        "task_text": report.get("task_text", ""),
        "suite": report.get("suite", ""),
        "task_id": report.get("task_id", -1),
        "report_path": str(report_path),
        "subtasks": enriched_subtasks,
    }


# ============================================================
# episode files
# ============================================================

def find_episode_dirs(episodes_root: Path) -> List[Path]:
    if not episodes_root.exists():
        raise FileNotFoundError(f"episodes root not found: {episodes_root}")
    return sorted([p for p in episodes_root.iterdir() if p.is_dir()])


def get_episode_meta(ep_dir: Path) -> Dict[str, Any]:
    return load_json(ep_dir / "meta.json")


def get_episode_task_text(ep_dir: Path) -> str:
    return normalize_text(str(get_episode_meta(ep_dir).get("task", "")).strip())


def choose_camera_keys(ep_dir: Path, requested: List[str]) -> List[str]:
    available = list(get_episode_meta(ep_dir).get("camera_keys", []))
    return [k for k in requested if k in available]


def extract_frames_from_mp4(video_path: Path, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frame_paths: List[Path] = []

    if imageio is not None:
        reader = imageio.get_reader(str(video_path))
        try:
            for idx, frame in enumerate(reader):
                fp = out_dir / f"{idx:06d}.png"
                cv2.imwrite(str(fp), cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
                frame_paths.append(fp)
        finally:
            reader.close()
        if frame_paths:
            return frame_paths

    if av is not None:
        container = av.open(str(video_path))
        try:
            stream = container.streams.video[0]
            idx = 0
            for frame in container.decode(stream):
                arr = frame.to_ndarray(format="rgb24")
                fp = out_dir / f"{idx:06d}.png"
                cv2.imwrite(str(fp), cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
                frame_paths.append(fp)
                idx += 1
        finally:
            container.close()
        if frame_paths:
            return frame_paths

    raise RuntimeError(f"Failed to decode mp4: {video_path}")


def get_episode_frame_paths(ep_dir: Path, camera_key: str, temp_root: Path) -> Tuple[List[Path], str]:
    frames_dir = ep_dir / "frames" / camera_key
    if frames_dir.exists():
        fps = sorted(frames_dir.glob("*.png"))
        if fps:
            return fps, "frames"

    video_path = ep_dir / "videos" / f"{camera_key}.mp4"
    if video_path.exists():
        out_dir = temp_root / ep_dir.name / re.sub(r"[^a-zA-Z0-9._-]+", "_", camera_key)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        return extract_frames_from_mp4(video_path, out_dir), "video"

    raise FileNotFoundError(f"No frames/video found for episode={ep_dir.name}, camera={camera_key}")


# ============================================================
# camera bundle
# ============================================================

def get_render_camera_info(task_root_dir: Path, render_name: str) -> Dict[str, Any]:
    j = load_json(task_root_dir / render_name / "camera_info.json")
    return {
        "K": np.asarray(j["K"], dtype=np.float64),
        "T_world_cam": np.asarray(j["T_world_cam_cv"], dtype=np.float64),
    }


def resolve_camera_bundle_for_frame_main(
    ep_dir: Path,
    camera_key: str,
    frame_idx: int,
    frame_path: Path,
    render_task_root: Path,
    render_name_fallback: str,
) -> Dict[str, Any]:
    rgb = load_bgr(frame_path)
    depth_candidates = [
        ep_dir / "da3_depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "depths" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "da3_depth_aligned" / camera_key / f"{frame_idx:06d}.npy",
    ]
    depth = None
    depth_source = None
    for p in depth_candidates:
        if p.exists():
            depth = np.load(str(p)).astype(np.float32)
            depth_source = str(p)
            break
    if depth is None:
        raise FileNotFoundError(f"No depth npy found for episode={ep_dir.name}, camera={camera_key}, frame={frame_idx}")

    meta = get_episode_meta(ep_dir)
    K = None
    T_world_cam = None
    pose_source = "unknown"

    if "camera_intrinsics" in meta and camera_key in meta["camera_intrinsics"]:
        K = np.asarray(meta["camera_intrinsics"][camera_key], dtype=np.float64)

    if "camera_poses_per_frame" in meta and camera_key in meta["camera_poses_per_frame"]:
        seq = meta["camera_poses_per_frame"][camera_key]
        if frame_idx < len(seq):
            T_world_cam = np.asarray(seq[frame_idx], dtype=np.float64)
            pose_source = "episode_meta_per_frame"

    if T_world_cam is None and "camera_poses" in meta and camera_key in meta["camera_poses"]:
        T_world_cam = np.asarray(meta["camera_poses"][camera_key], dtype=np.float64)
        pose_source = "episode_meta_static"

    if K is None or T_world_cam is None:
        fallback = get_render_camera_info(render_task_root, render_name_fallback)
        if K is None:
            K = fallback["K"]
        if T_world_cam is None:
            T_world_cam = fallback["T_world_cam"]
            pose_source = f"render_fallback:{render_name_fallback}"

    return {
        "rgb": rgb,
        "depth": depth,
        "K": K,
        "T_world_cam": T_world_cam,
        "depth_source": depth_source,
        "pose_source": pose_source,
    }


def resolve_camera_bundle_for_frame_side_dynamic(
    ep_dir: Path,
    camera_key: str,
    frame_idx: int,
    frame_path: Path,
    render_task_root: Path,
    render_name_fallback: str,
    episode_state_map: Dict[int, np.ndarray],
    T_right_hand_cam: np.ndarray,
    pose_mode: str,
) -> Dict[str, Any]:
    rgb = load_bgr(frame_path)
    depth_candidates = [
        ep_dir / "da3_depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "depths" / camera_key / f"{frame_idx:06d}.npy",
        ep_dir / "da3_depth_aligned" / camera_key / f"{frame_idx:06d}.npy",
    ]
    depth = None
    depth_source = None
    for p in depth_candidates:
        if p.exists():
            depth = np.load(str(p)).astype(np.float32)
            depth_source = str(p)
            break
    if depth is None:
        raise FileNotFoundError(f"No depth npy found for episode={ep_dir.name}, camera={camera_key}, frame={frame_idx}")

    meta = get_episode_meta(ep_dir)
    K = None
    if "camera_intrinsics" in meta and camera_key in meta["camera_intrinsics"]:
        K = np.asarray(meta["camera_intrinsics"][camera_key], dtype=np.float64)

    if K is None:
        fallback = get_render_camera_info(render_task_root, render_name_fallback)
        K = fallback["K"]

    if frame_idx not in episode_state_map:
        raise KeyError(f"frame_idx={frame_idx} not found in state cache for {ep_dir.name}")

    state8 = episode_state_map[frame_idx]
    T_world_cam = recover_T_world_cam_side_from_state(
        state8=state8,
        T_right_hand_cam=T_right_hand_cam,
        pose_mode=pose_mode,
    )

    return {
        "rgb": rgb,
        "depth": depth,
        "K": K,
        "T_world_cam": T_world_cam,
        "depth_source": depth_source,
        "pose_source": f"recovered_from_state:{pose_mode}",
    }


# ============================================================
# geometry
# ============================================================

def depth_to_world_points(depth, K, T_world_cam, valid_mask, depth_min, depth_max):
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)
    keep = np.isfinite(z) & (z > depth_min) & (z < depth_max) & valid_mask.astype(bool)
    if keep.sum() == 0:
        return np.zeros((0, 3), dtype=np.float32)
    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)[keep]
    Rm = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    return ((Rm @ pts_cam.T).T + t[None, :]).astype(np.float32)


def world_to_image_points(pts_world, K, T_world_cam, H, W):
    if pts_world is None or len(pts_world) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)
    Rm = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    pts_cam = (Rm.T @ (pts_world - t[None, :]).T).T
    z = pts_cam[:, 2]
    valid = z > 1e-6
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * pts_cam[:, 0] / np.maximum(z, 1e-6) + cx
    v = fy * pts_cam[:, 1] / np.maximum(z, 1e-6) + cy
    valid &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u, v], axis=1).astype(np.float32), valid


def rasterize_projected_points(uv, valid, H, W, point_radius=2, close_ksize=11):
    mask = np.zeros((H, W), dtype=np.uint8)
    if uv is None or len(uv) == 0 or valid.sum() == 0:
        return mask
    for p in uv[valid]:
        x = int(np.floor(float(p[0])))
        y = int(np.floor(float(p[1])))
        if 0 <= x < W and 0 <= y < H:
            cv2.circle(mask, (x, y), point_radius, 1, -1)
    if close_ksize > 1:
        k = np.ones((close_ksize, close_ksize), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        mask = cv2.dilate(mask, k, iterations=1)
    return (mask > 0).astype(np.uint8)


# ============================================================
# SAM2 wrapper
# ============================================================

def xyxy_to_sam2_box(box_xyxy: Optional[List[float]]) -> Optional[np.ndarray]:
    if box_xyxy is None or len(box_xyxy) != 4:
        return None
    x0, y0, x1, y1 = map(float, box_xyxy)
    if x1 <= x0 or y1 <= y0:
        return None
    return np.array([[x0, y0], [x1, y1]], dtype=np.float32)


class Sam2VideoAdapter:
    def __init__(self, checkpoint: str, config: str, device: str):
        self.predictor = build_sam2_video_predictor(config_file=config, ckpt_path=checkpoint, device=device)
        self.device = device
        print(f"[INFO] SAM2 predictor ready on {device}")

    def init_state_from_frames(self, frame_paths: List[Path], temp_video_dir: Path):
        temp_video_dir.mkdir(parents=True, exist_ok=True)
        for i, fp in enumerate(frame_paths):
            dst = temp_video_dir / f"{i:06d}.jpg"
            if not dst.exists():
                img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError(f"Failed to read frame for SAM2: {fp}")
                cv2.imwrite(str(dst), img)
        return self.predictor.init_state(str(temp_video_dir))

    def reset_state(self, state):
        return self.predictor.reset_state(state)

    def add_box(self, state, frame_idx: int, obj_id: int, box_xyxy: Optional[List[float]]) -> bool:
        box = xyxy_to_sam2_box(box_xyxy)
        if box is None:
            return False
        try:
            _ = self.predictor.add_new_points_or_box(
                inference_state=state,
                frame_idx=int(frame_idx),
                obj_id=int(obj_id),
                points=None,
                labels=None,
                clear_old_points=True,
                normalize_coords=True,
                box=box,
            )
            return True
        except Exception:
            print(traceback.format_exc())
            return False

    def propagate(self, state):
        return self.predictor.propagate_in_video(state)


# ============================================================
# re-prompt helpers
# ============================================================

def reprompt_sam2_with_dynamic_boxes(
    predictor: Sam2VideoAdapter,
    sam_state,
    frame_idx: int,
    projected_bboxes: Dict[int, List[int]],
    obj_registry: Dict[int, Dict[str, Any]],
) -> int:
    n_ok = 0
    for obj_id, bbox in projected_bboxes.items():
        if obj_id not in obj_registry:
            continue
        ok = predictor.add_box(
            state=sam_state,
            frame_idx=int(frame_idx),
            obj_id=int(obj_id),
            box_xyxy=bbox,
        )
        if ok:
            n_ok += 1
    return n_ok


def run_sam2_with_periodic_dynamic_reprompt(
    predictor,
    frame_paths: List[Path],
    obj_init: Dict[int, Dict[str, Any]],
    temp_video_dir: Path,
    dynamic_bboxes_per_frame: Dict[int, Dict[int, List[int]]],
    obj_registry: Dict[int, Dict[str, Any]],
    reprompt_interval: int = 10,
):
    sam_state = predictor.init_state_from_frames(frame_paths, temp_video_dir)
    predictor.reset_state(sam_state)

    # frame0 init
    for obj_id, info in obj_init.items():
        predictor.add_box(
            state=sam_state,
            frame_idx=0,
            obj_id=int(obj_id),
            box_xyxy=info["init_bbox_xyxy"],
        )

    # future periodic re-prompts
    for frame_idx, bbox_map in dynamic_bboxes_per_frame.items():
        if frame_idx <= 0:
            continue
        if reprompt_interval > 0 and (frame_idx % reprompt_interval != 0):
            continue
        reprompt_sam2_with_dynamic_boxes(
            predictor=predictor,
            sam_state=sam_state,
            frame_idx=frame_idx,
            projected_bboxes=bbox_map,
            obj_registry=obj_registry,
        )

    per_frame = defaultdict(dict)

    for step_out in predictor.propagate(sam_state):
        frame_idx, obj_ids, video_res_masks = step_out
        if torch is not None and isinstance(obj_ids, torch.Tensor):
            obj_ids = obj_ids.detach().cpu().tolist()

        masks_np = ensure_bool_mask(video_res_masks)
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]

        for i, obj_id in enumerate(obj_ids):
            if i >= masks_np.shape[0]:
                continue
            obj_id = int(obj_id)
            if obj_id not in obj_registry:
                continue
            per_frame[int(frame_idx)][obj_id] = masks_np[i].astype(np.uint8)

    for obj_id, info in obj_init.items():
        per_frame[0][obj_id] = info["init_mask"].astype(np.uint8)

    return per_frame


# ============================================================
# vis
# ============================================================

def overlay_mask(img, mask, color_bgr, alpha=0.35):
    out = img.copy()
    if mask is None:
        return out
    m = np.asarray(mask).astype(bool)
    if m.shape[:2] != out.shape[:2] or not np.any(m):
        return out
    color_img = np.zeros_like(out)
    color_img[:] = np.array(color_bgr, dtype=np.uint8)
    out[m] = cv2.addWeighted(out[m], 1.0 - alpha, color_img[m], alpha, 0.0)
    return out


def draw_bbox(img, bbox_xyxy, color, text=None):
    out = img.copy()
    if bbox_xyxy is None:
        return out
    x0, y0, x1, y1 = [int(v) for v in bbox_xyxy]
    cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
    if text:
        cv2.putText(out, text, (x0, max(18, y0 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    return out


def hstack_images(images, pad=8):
    h = max(im.shape[0] for im in images)
    out = []
    for i, im in enumerate(images):
        if im.shape[0] != h:
            new_w = int(round(im.shape[1] * h / im.shape[0]))
            im = cv2.resize(im, (new_w, h), interpolation=cv2.INTER_LINEAR)
        out.append(im)
        if i < len(images) - 1:
            out.append(np.full((h, pad, 3), 20, dtype=np.uint8))
    return np.concatenate(out, axis=1)


def save_scatter_frame(path: Path, xyz: np.ndarray, rgb_bgr: np.ndarray, title: str):
    ensure_dir(path.parent)
    bg_color = "#111827"
    fig = plt.figure(figsize=(7.2, 6.0), facecolor=bg_color)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_facecolor(bg_color)
    if xyz is not None and len(xyz) > 0:
        colors = rgb_bgr[:, ::-1] / 255.0
        ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], s=1.2, c=colors, depthshade=False, alpha=0.95)
    ax.set_title(title, color="white", pad=12)
    ax.tick_params(colors="white")
    ax.xaxis.label.set_color("white")
    ax.yaxis.label.set_color("white")
    ax.zaxis.label.set_color("white")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    ax.view_init(elev=24.0, azim=-58.0)
    try:
        ax.xaxis.set_pane_color((0.10, 0.12, 0.16, 1.0))
        ax.yaxis.set_pane_color((0.10, 0.12, 0.16, 1.0))
        ax.zaxis.set_pane_color((0.10, 0.12, 0.16, 1.0))
    except Exception:
        pass
    ax.grid(color=(1, 1, 1, 0.08))
    plt.tight_layout()
    plt.savefig(str(path), dpi=160, facecolor=bg_color)
    plt.close(fig)


def save_pointcloud_ply_file(path: str | Path, xyz: np.ndarray, rgb: Optional[np.ndarray] = None) -> None:
    p = Path(path)
    ensure_dir(p.parent)

    if xyz is None:
        return
    xyz = np.asarray(xyz)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or xyz.shape[0] == 0:
        return

    finite_mask = np.isfinite(xyz).all(axis=1)
    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.shape[0] != xyz.shape[0]:
            rgb = None
        else:
            finite_mask &= np.isfinite(rgb).all(axis=1)

    xyz = xyz[finite_mask].astype(np.float32, copy=False)
    if xyz.shape[0] == 0:
        return

    if rgb is not None:
        rgb = rgb[finite_mask]
        rgb = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)

    if o3d is not None:
        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
            if rgb is not None and rgb.shape[0] == xyz.shape[0]:
                rgb_rgb = rgb[:, ::-1].astype(np.float64) / 255.0
                pcd.colors = o3d.utility.Vector3dVector(rgb_rgb)
            o3d.io.write_point_cloud(str(p), pcd, write_ascii=False)
            return
        except Exception as e:
            print(f"[WARN] open3d write_point_cloud failed for {p}: {e}")

    with open(p, "w", encoding="utf-8") as f:
        has_color = rgb is not None and rgb.shape[0] == xyz.shape[0]
        n = xyz.shape[0]
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {n}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if has_color:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")
        if has_color:
            rgb_rgb = rgb[:, ::-1]
            for pt, c in zip(xyz, rgb_rgb):
                f.write(
                    f"{float(pt[0]):.6f} {float(pt[1]):.6f} {float(pt[2]):.6f} "
                    f"{int(c[0])} {int(c[1])} {int(c[2])}\n"
                )
        else:
            for pt in xyz:
                f.write(f"{float(pt[0]):.6f} {float(pt[1]):.6f} {float(pt[2]):.6f}\n")


def write_video(video_path: Path, frame_paths: List[Path], fps: int = 10):
    video_path.parent.mkdir(parents=True, exist_ok=True)
    if len(frame_paths) == 0:
        return
    if imageio is not None:
        with imageio.get_writer(str(video_path), fps=fps) as writer:
            for fp in frame_paths:
                arr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                if arr is None:
                    continue
                writer.append_data(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        return
    if av is not None:
        first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            return
        first = cv2.cvtColor(first, cv2.COLOR_BGR2RGB)
        h, w = first.shape[:2]
        container = av.open(str(video_path), mode="w")
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"
        for fp in frame_paths:
            arr = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if arr is None:
                continue
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()
        return
    raise RuntimeError("Need imageio or av to write mp4")


# ============================================================
# pipeline
# ============================================================

def build_main_view_init_masks(first_frame_shape, prompt_assets):
    H, W = first_frame_shape
    out = {}
    next_obj_id = 1
    for st in prompt_assets["subtasks"]:
        sid = int(st["subtask_id"])
        for role in ["mo", "mp"]:
            field = st.get(role, {})
            bbox = field.get("bbox_xyxy", None)
            if bbox is None:
                continue
            mask = bbox_to_mask(bbox, H, W)
            if mask is None:
                continue
            out[next_obj_id] = {
                "subtask_id": sid,
                "role": role,
                "name": st.get("object") if role == "mo" else st.get("target"),
                "semantic_name": field.get("semantic_name"),
                "init_bbox_xyxy": bbox,
                "init_mask": mask,
                "color_bgr": deterministic_color(next_obj_id - 1),
            }
            next_obj_id += 1
    return out


def run_sam2_from_boxes(predictor, frame_paths, obj_init, temp_video_dir):
    state = predictor.init_state_from_frames(frame_paths, temp_video_dir)
    predictor.reset_state(state)
    for obj_id, info in obj_init.items():
        predictor.add_box(state=state, frame_idx=0, obj_id=int(obj_id), box_xyxy=info["init_bbox_xyxy"])

    per_frame = defaultdict(dict)
    for step_out in predictor.propagate(state):
        frame_idx, obj_ids, video_res_masks = step_out
        if torch is not None and isinstance(obj_ids, torch.Tensor):
            obj_ids = obj_ids.detach().cpu().tolist()
        masks_np = ensure_bool_mask(video_res_masks)
        if masks_np.ndim == 2:
            masks_np = masks_np[None, ...]
        for i, obj_id in enumerate(obj_ids):
            if i >= masks_np.shape[0]:
                continue
            obj_id = int(obj_id)
            if obj_id not in obj_init:
                continue
            per_frame[int(frame_idx)][obj_id] = masks_np[i].astype(np.uint8)
    for obj_id, info in obj_init.items():
        per_frame[0][obj_id] = info["init_mask"].astype(np.uint8)
    return per_frame


def build_image2_projected_prompts_for_frame0(
    ep_dir,
    task_root_dir,
    main_frame_path,
    side_frame_path,
    main_masks_frame0,
    main_obj_init,
    main_render_name,
    side_render_name,
    depth_min,
    depth_max,
    episode_state_map,
    T_right_hand_cam,
    pose_mode,
):
    main_bundle = resolve_camera_bundle_for_frame_main(
        ep_dir, "observation.images.image", 0, main_frame_path, task_root_dir, main_render_name
    )
    side_bundle = resolve_camera_bundle_for_frame_side_dynamic(
        ep_dir, "observation.images.image2", 0, side_frame_path, task_root_dir, side_render_name,
        episode_state_map=episode_state_map,
        T_right_hand_cam=T_right_hand_cam,
        pose_mode=pose_mode,
    )
    side_rgb = side_bundle["rgb"]
    H2, W2 = side_rgb.shape[:2]

    projected_obj_init = {}
    debug_panels = []

    for obj_id, info in main_obj_init.items():
        main_mask = main_masks_frame0.get(obj_id, None)
        if main_mask is None:
            continue

        pts_world = depth_to_world_points(
            main_bundle["depth"], main_bundle["K"], main_bundle["T_world_cam"],
            main_mask, depth_min, depth_max
        )
        uv, valid = world_to_image_points(
            pts_world, side_bundle["K"], side_bundle["T_world_cam"], H2, W2
        )
        proj_mask = rasterize_projected_points(
            uv, valid, H2, W2, point_radius=2, close_ksize=11
        )
        proj_bbox = mask_to_bbox(proj_mask, min_pixels=20)
        if proj_bbox is None:
            continue

        projected_obj_init[obj_id] = {
            "subtask_id": info["subtask_id"],
            "role": info["role"],
            "name": info["name"],
            "semantic_name": info["semantic_name"],
            "init_bbox_xyxy": proj_bbox,
            "init_mask": proj_mask,
            "color_bgr": info["color_bgr"],
        }

        vis = overlay_mask(side_rgb.copy(), proj_mask, info["color_bgr"], alpha=0.35)
        vis = draw_bbox(vis, proj_bbox, info["color_bgr"], text=info["role"])
        debug_panels.append(vis)

    debug_img = side_rgb.copy() if len(debug_panels) == 0 else hstack_images(debug_panels, pad=8)
    return projected_obj_init, debug_img


def build_dynamic_image2_projection_for_frame(
    main_bundle: Dict[str, Any],
    side_bundle: Dict[str, Any],
    main_obj_init: Dict[int, Dict[str, Any]],
    main_masks_frame: Dict[int, np.ndarray],
    depth_min: float,
    depth_max: float,
) -> Tuple[Dict[int, np.ndarray], Dict[int, List[int]]]:
    H2, W2 = side_bundle["rgb"].shape[:2]
    projected_masks = {}
    projected_bboxes = {}

    for obj_id, info in main_obj_init.items():
        main_mask = main_masks_frame.get(obj_id)
        if main_mask is None:
            continue

        pts_world = depth_to_world_points(
            depth=main_bundle["depth"],
            K=main_bundle["K"],
            T_world_cam=main_bundle["T_world_cam"],
            valid_mask=main_mask,
            depth_min=depth_min,
            depth_max=depth_max,
        )
        if len(pts_world) == 0:
            continue

        uv, valid = world_to_image_points(
            pts_world=pts_world,
            K=side_bundle["K"],
            T_world_cam=side_bundle["T_world_cam"],
            H=H2,
            W=W2,
        )
        proj_mask = rasterize_projected_points(
            uv=uv,
            valid=valid,
            H=H2,
            W=W2,
            point_radius=2,
            close_ksize=11,
        )
        bbox = mask_to_bbox(proj_mask, min_pixels=20)
        if bbox is None:
            continue

        projected_masks[obj_id] = proj_mask
        projected_bboxes[obj_id] = bbox

    return projected_masks, projected_bboxes


def precompute_dynamic_bboxes_for_side_view(
    ep_dir: Path,
    task_root_dir: Path,
    main_frame_paths: List[Path],
    side_frame_paths: List[Path],
    main_per_frame: Dict[int, Dict[int, np.ndarray]],
    main_obj_init: Dict[int, Dict[str, Any]],
    render_name_map: Dict[str, str],
    episode_state_map: Dict[int, np.ndarray],
    T_right_hand_cam: np.ndarray,
    pose_mode: str,
    depth_min: float,
    depth_max: float,
) -> Tuple[Dict[int, Dict[int, np.ndarray]], Dict[int, Dict[int, List[int]]]]:
    dynamic_masks_per_frame: Dict[int, Dict[int, np.ndarray]] = {}
    dynamic_bboxes_per_frame: Dict[int, Dict[int, List[int]]] = {}

    n = min(len(main_frame_paths), len(side_frame_paths))

    for frame_idx in range(n):
        main_bundle = resolve_camera_bundle_for_frame_main(
            ep_dir,
            "observation.images.image",
            frame_idx,
            main_frame_paths[frame_idx],
            task_root_dir,
            render_name_map["observation.images.image"],
        )
        side_bundle = resolve_camera_bundle_for_frame_side_dynamic(
            ep_dir,
            "observation.images.image2",
            frame_idx,
            side_frame_paths[frame_idx],
            task_root_dir,
            render_name_map["observation.images.image2"],
            episode_state_map=episode_state_map,
            T_right_hand_cam=T_right_hand_cam,
            pose_mode=pose_mode,
        )

        proj_masks, proj_bboxes = build_dynamic_image2_projection_for_frame(
            main_bundle=main_bundle,
            side_bundle=side_bundle,
            main_obj_init=main_obj_init,
            main_masks_frame=main_per_frame.get(frame_idx, {}),
            depth_min=depth_min,
            depth_max=depth_max,
        )

        dynamic_masks_per_frame[frame_idx] = proj_masks
        dynamic_bboxes_per_frame[frame_idx] = proj_bboxes

    return dynamic_masks_per_frame, dynamic_bboxes_per_frame


def build_multiview_overlay_frame(
    frame_idx: int,
    main_img: np.ndarray,
    side_img: np.ndarray,
    main_masks: Dict[int, np.ndarray],
    side_projected_masks: Dict[int, np.ndarray],
    side_projected_bboxes: Dict[int, List[int]],
    side_refined_masks: Dict[int, np.ndarray],
    obj_registry: Dict[int, Dict[str, Any]],
) -> np.ndarray:
    main_vis = main_img.copy()
    for obj_id, mask in main_masks.items():
        if obj_id not in obj_registry:
            continue
        main_vis = overlay_mask(main_vis, mask, obj_registry[obj_id]["color_bgr"], alpha=0.35)
    cv2.putText(main_vis, f"image | frame {frame_idx:06d}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,255), 2, cv2.LINE_AA)

    proj_vis = side_img.copy()
    for obj_id, mask in side_projected_masks.items():
        if obj_id not in obj_registry:
            continue
        proj_vis = overlay_mask(proj_vis, mask, obj_registry[obj_id]["color_bgr"], alpha=0.35)
        proj_vis = draw_bbox(
            proj_vis,
            side_projected_bboxes.get(obj_id),
            obj_registry[obj_id]["color_bgr"],
            text="dynamic-proj",
        )
    cv2.putText(
        proj_vis,
        "image2 dynamic projection from cached state",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    refine_vis = side_img.copy()
    for obj_id, mask in side_refined_masks.items():
        if obj_id not in obj_registry:
            continue
        refine_vis = overlay_mask(refine_vis, mask, obj_registry[obj_id]["color_bgr"], alpha=0.35)
        refine_vis = draw_bbox(refine_vis, side_projected_bboxes.get(obj_id), obj_registry[obj_id]["color_bgr"], text="sam2")
    cv2.putText(refine_vis, "image2 SAM2 tracking", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,255), 2, cv2.LINE_AA)

    return hstack_images([main_vis, proj_vis, refine_vis], pad=10)


def process_one_episode(
    ep_dir,
    report_path,
    predictor,
    temp_extract_root,
    temp_predict_root,
    out_root,
    render_name_map,
    depth_min,
    depth_max,
    fps,
    T_right_hand_cam,
    T_right_hand_cam_source,
    pose_mode,
    side_reprompt_interval,
):
    prompt_assets = collect_subtask_prompt_assets(report_path)
    task_root_dir = Path(report_path).parents[1]
    ep_out_dir = out_root / ep_dir.name
    ensure_dir(ep_out_dir)

    main_key = "observation.images.image"
    side_key = "observation.images.image2"

    avail_keys = choose_camera_keys(ep_dir, [main_key, side_key])
    if main_key not in avail_keys or side_key not in avail_keys:
        raise RuntimeError(f"Episode {ep_dir.name} does not have both image and image2")

    episode_idx = parse_episode_index_from_name(ep_dir.name)
    episode_state_map, cached_task_text = load_episode_state_cache(ep_dir)

    main_frame_paths, _ = get_episode_frame_paths(ep_dir, main_key, temp_extract_root)
    side_frame_paths, _ = get_episode_frame_paths(ep_dir, side_key, temp_extract_root)
    min_frames = min(len(main_frame_paths), len(side_frame_paths))
    print(f"[INFO] episode={ep_dir.name} min_frames={min_frames}")

    main_first = load_bgr(main_frame_paths[0])
    H1, W1 = main_first.shape[:2]
    main_obj_init = build_main_view_init_masks((H1, W1), prompt_assets)
    if len(main_obj_init) == 0:
        raise RuntimeError(f"No main-view init boxes found for {ep_dir.name}")

    # main view tracking
    main_temp_dir = temp_predict_root / ep_dir.name / "main_view"
    if main_temp_dir.exists():
        shutil.rmtree(main_temp_dir)
    main_per_frame = run_sam2_from_boxes(predictor, main_frame_paths, main_obj_init, main_temp_dir)

    main_export_root = ep_dir / "sam2_masks_from_statecache" / main_key
    for frame_idx, frame_map in main_per_frame.items():
        for obj_id, mask in frame_map.items():
            info = main_obj_init[obj_id]
            save_mask(main_export_root / f"subtask_{info['subtask_id']:02d}" / info["role"] / f"{frame_idx:06d}.png", mask)

    # frame0 init for side
    side_proj_init, frame0_proj_debug = build_image2_projected_prompts_for_frame0(
        ep_dir=ep_dir,
        task_root_dir=task_root_dir,
        main_frame_path=main_frame_paths[0],
        side_frame_path=side_frame_paths[0],
        main_masks_frame0=main_per_frame[0],
        main_obj_init=main_obj_init,
        main_render_name=render_name_map[main_key],
        side_render_name=render_name_map[side_key],
        depth_min=depth_min,
        depth_max=depth_max,
        episode_state_map=episode_state_map,
        T_right_hand_cam=T_right_hand_cam,
        pose_mode=pose_mode,
    )

    if len(side_proj_init) == 0:
        raise RuntimeError(f"Failed to build projected image2 prompts for {ep_dir.name}")

    cv2.imwrite(str(ep_out_dir / "frame0_image2_projected_prompt.png"), frame0_proj_debug)

    # precompute dynamic projection for all frames
    dynamic_masks_per_frame, dynamic_bboxes_per_frame = precompute_dynamic_bboxes_for_side_view(
        ep_dir=ep_dir,
        task_root_dir=task_root_dir,
        main_frame_paths=main_frame_paths,
        side_frame_paths=side_frame_paths,
        main_per_frame=main_per_frame,
        main_obj_init=main_obj_init,
        render_name_map=render_name_map,
        episode_state_map=episode_state_map,
        T_right_hand_cam=T_right_hand_cam,
        pose_mode=pose_mode,
        depth_min=depth_min,
        depth_max=depth_max,
    )

    # side tracking with periodic re-prompt
    side_temp_dir = temp_predict_root / ep_dir.name / "side_view"
    if side_temp_dir.exists():
        shutil.rmtree(side_temp_dir)

    side_per_frame = run_sam2_with_periodic_dynamic_reprompt(
        predictor=predictor,
        frame_paths=side_frame_paths,
        obj_init=side_proj_init,
        temp_video_dir=side_temp_dir,
        dynamic_bboxes_per_frame=dynamic_bboxes_per_frame,
        obj_registry=side_proj_init,
        reprompt_interval=side_reprompt_interval,
    )

    side_export_root = ep_dir / "sam2_masks_from_statecache" / side_key
    for frame_idx, frame_map in side_per_frame.items():
        for obj_id, mask in frame_map.items():
            info = side_proj_init[obj_id]
            save_mask(side_export_root / f"subtask_{info['subtask_id']:02d}" / info["role"] / f"{frame_idx:06d}.png", mask)

    overlay_frames = []
    pc_frames = []
    frame_meta_rows = []

    for frame_idx in range(min_frames):
        main_bundle = resolve_camera_bundle_for_frame_main(
            ep_dir, main_key, frame_idx, main_frame_paths[frame_idx], task_root_dir, render_name_map[main_key]
        )
        side_bundle = resolve_camera_bundle_for_frame_side_dynamic(
            ep_dir, side_key, frame_idx, side_frame_paths[frame_idx], task_root_dir, render_name_map[side_key],
            episode_state_map=episode_state_map,
            T_right_hand_cam=T_right_hand_cam,
            pose_mode=pose_mode,
        )

        projected_masks = dynamic_masks_per_frame.get(frame_idx, {})
        projected_bboxes = dynamic_bboxes_per_frame.get(frame_idx, {})

        overlay_img = build_multiview_overlay_frame(
            frame_idx,
            main_bundle["rgb"],
            side_bundle["rgb"],
            main_per_frame.get(frame_idx, {}),
            projected_masks,
            projected_bboxes,
            side_per_frame.get(frame_idx, {}),
            main_obj_init,
        )
        overlay_fp = ep_out_dir / "overlay_frames" / f"{frame_idx:06d}.png"
        ensure_dir(overlay_fp.parent)
        cv2.imwrite(str(overlay_fp), overlay_img)
        overlay_frames.append(overlay_fp)

        all_xyz = []
        all_rgb = []
        pose_sources = []

        pose_sources.append({
            "camera": main_key,
            "pose_source": main_bundle["pose_source"],
            "depth_source": main_bundle["depth_source"],
        })
        for obj_id, info in main_obj_init.items():
            mask = main_per_frame.get(frame_idx, {}).get(obj_id)
            if mask is None:
                continue
            xyz = depth_to_world_points(
                main_bundle["depth"], main_bundle["K"], main_bundle["T_world_cam"],
                mask, depth_min, depth_max
            )
            if len(xyz) == 0:
                continue
            color = np.array(info["color_bgr"], dtype=np.uint8)[None, :].repeat(len(xyz), axis=0)
            all_xyz.append(xyz)
            all_rgb.append(color)

        pose_sources.append({
            "camera": side_key,
            "pose_source": side_bundle["pose_source"],
            "depth_source": side_bundle["depth_source"],
        })
        for obj_id, info in side_proj_init.items():
            mask = side_per_frame.get(frame_idx, {}).get(obj_id)
            if mask is None:
                continue
            xyz = depth_to_world_points(
                side_bundle["depth"], side_bundle["K"], side_bundle["T_world_cam"],
                mask, depth_min, depth_max
            )
            if len(xyz) == 0:
                continue
            color = np.array(info["color_bgr"], dtype=np.uint8)[None, :].repeat(len(xyz), axis=0)
            all_xyz.append(xyz)
            all_rgb.append(color)

        if len(all_xyz) > 0:
            fused_xyz = np.concatenate(all_xyz, axis=0).astype(np.float32)
            fused_rgb = np.concatenate(all_rgb, axis=0).astype(np.uint8)
        else:
            fused_xyz = np.zeros((0, 3), dtype=np.float32)
            fused_rgb = np.zeros((0, 3), dtype=np.uint8)

        save_pointcloud_ply_file(ep_out_dir / "pointcloud_frames_ply" / f"{frame_idx:06d}.ply", fused_xyz, fused_rgb)
        pc_img_fp = ep_out_dir / "pointcloud_frames" / f"{frame_idx:06d}.png"
        save_scatter_frame(pc_img_fp, fused_xyz, fused_rgb, f"{ep_dir.name} | fused world frame {frame_idx:06d}")
        pc_frames.append(pc_img_fp)

        frame_meta_rows.append({
            "frame_idx": frame_idx,
            "num_points": int(len(fused_xyz)),
            "pose_sources": pose_sources,
            "num_dynamic_proj_objects": int(len(projected_bboxes)),
            "dynamic_proj_bboxes": {str(k): v for k, v in projected_bboxes.items()},
        })

    write_video(ep_out_dir / "overlay_all_objects.mp4", overlay_frames, fps=fps)
    write_video(ep_out_dir / "pointcloud_fused.mp4", pc_frames, fps=fps)

    save_json(ep_out_dir / "episode_demo_summary.json", {
        "episode_dir": str(ep_dir),
        "episode_idx": episode_idx,
        "task_text": prompt_assets["task_text"],
        "cached_task_text": cached_task_text,
        "report_path": str(report_path),
        "num_frames_used": min_frames,
        "side_pose_mode": pose_mode,
        "side_reprompt_interval": side_reprompt_interval,
        "T_right_hand_cam_source": T_right_hand_cam_source,
        "T_right_hand_cam": T_right_hand_cam.tolist(),
        "overlay_video": str(ep_out_dir / "overlay_all_objects.mp4"),
        "pointcloud_video": str(ep_out_dir / "pointcloud_fused.mp4"),
        "frame_rows": frame_meta_rows,
    })
    print(f"[DONE] episode={ep_dir.name} -> {ep_out_dir}")


# ============================================================
# cli
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--render-root", type=str, default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40")
    parser.add_argument("--episodes-root", type=str, default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes")
    parser.add_argument("--out-root", type=str, default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/demo_episode_multiview_statecache_reprompt")
    parser.add_argument("--camera-render-names", type=str, default="render_info,render_info_robot0_eye_in_hand")
    parser.add_argument("--max-episodes", type=int, default=3)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--depth-min", type=float, default=1e-6)
    parser.add_argument("--depth-max", type=float, default=10.0)
    parser.add_argument("--sam2-checkpoint", type=str, required=True)
    parser.add_argument("--sam2-config", type=str, required=True)

    parser.add_argument("--side-pose-mode", type=str, default="xyz-euler", choices=["xyz-euler", "zyx-euler", "rotvec"])
    parser.add_argument("--side-reprompt-interval", type=int, default=10,
                        help="Re-prompt image2 SAM2 with dynamic projection bbox every N frames")
    parser.add_argument("--extrinsics-report-json", type=str, default=None)
    parser.add_argument("--T-right-hand-cam-json", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()
    render_root = Path(args.render_root)
    episodes_root = Path(args.episodes_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    render_names = [x.strip() for x in args.camera_render_names.split(",") if x.strip()]
    if len(render_names) != 2:
        raise ValueError("--camera-render-names must be 'render_info,render_info_robot0_eye_in_hand'")
    render_name_map = {
        "observation.images.image": render_names[0],
        "observation.images.image2": render_names[1],
    }

    T_right_hand_cam, T_right_hand_cam_source = load_T_right_hand_cam(
        extrinsics_report_json=args.extrinsics_report_json,
        T_right_hand_cam_json=args.T_right_hand_cam_json,
    )
    print(f"[INFO] side extrinsics source = {T_right_hand_cam_source}")
    print(f"[INFO] side pose mode         = {args.side_pose_mode}")
    print(f"[INFO] side reprompt interval = {args.side_reprompt_interval}")
    print(f"[INFO] T_right_hand_cam =\n{T_right_hand_cam}")

    render_index = build_render_prompt_index(render_root)
    episode_dirs = find_episode_dirs(episodes_root)

    matched = []
    for ep_dir in episode_dirs:
        task_text = get_episode_task_text(ep_dir)
        if not task_text:
            continue
        if task_text in render_index:
            matched.append((ep_dir, render_index[task_text]))

    print(f"[INFO] matched episodes = {len(matched)}")
    matched = matched[:args.max_episodes]
    print(f"[INFO] using first {len(matched)} episodes")

    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    predictor = Sam2VideoAdapter(args.sam2_checkpoint, args.sam2_config, device)

    temp_extract_root = out_root / "_temp_decoded_frames"
    temp_predict_root = out_root / "_temp_predict_frames"

    rows, failures = [], []
    for ep_dir, report_path in matched:
        print("=" * 90)
        print(f"[RUN] episode={ep_dir.name}")
        print(f"[RUN] task={get_episode_task_text(ep_dir)}")
        print(f"[RUN] report={report_path}")
        print("=" * 90)
        try:
            process_one_episode(
                ep_dir=ep_dir,
                report_path=report_path,
                predictor=predictor,
                temp_extract_root=temp_extract_root,
                temp_predict_root=temp_predict_root,
                out_root=out_root,
                render_name_map=render_name_map,
                depth_min=args.depth_min,
                depth_max=args.depth_max,
                fps=args.fps,
                T_right_hand_cam=T_right_hand_cam,
                T_right_hand_cam_source=T_right_hand_cam_source,
                pose_mode=args.side_pose_mode,
                side_reprompt_interval=args.side_reprompt_interval,
            )
            rows.append({"episode": ep_dir.name, "status": "ok", "report_path": str(report_path)})
        except Exception as e:
            failures.append({"episode": ep_dir.name, "status": "fail", "error": repr(e), "report_path": str(report_path)})
            print(f"[FAIL] episode={ep_dir.name}: {repr(e)}")
            print(traceback.format_exc())

    save_json(out_root / "batch_summary.json", {"rows": rows, "failures": failures})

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


# python /home/wcheng31/lerobot/cwz/episode_multiview_objectcentric_demo.py \
#   --render-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --episodes-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/demo_episode_multiview_statecache_reprompt \
#   --camera-render-names render_info,render_info_robot0_eye_in_hand \
#   --max-episodes 3 \
#   --fps 10 \
#   --side-pose-mode xyz-euler \
#   --side-reprompt-interval 10 \
#   --sam2-checkpoint /projects/surgical-video-digital-twin/pretrain_params/sam2_hiera_large.pt \
#   --sam2-config sam2_hiera_l.yaml

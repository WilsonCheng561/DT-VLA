#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
recover_eye_in_hand_pose_validate.py

Goal:
1) infer whether observation.state[:6] can be interpreted as T_world_ee
   under one of:
      - xyz-euler
      - zyx-euler
      - rotvec
2) find robot0_eye_in_hand fixed extrinsics source from MuJoCo:
      - camera parent body
      - T_body_cam
3) calibrate T_ee_cam from frame0:
      T_ee_cam = inv(T_world_ee(frame0)) @ T_world_cam_render_frame0
4) validate by projecting a static render-world cloud into the first N image2 frames
   and scoring depth consistency

Assumption:
- episode task matches a rendered task under render_root
- episode frame0 is close enough to task reset pose for a rough T_ee_cam calibration
- image2 intrinsics are fixed and can be taken from render camera_info.json

Outputs:
- <out_root>/<episode_name>/scores.json
- <out_root>/<episode_name>/extrinsics_report.json
- <out_root>/<episode_name>/<mode>/overlay_frames/*.png
- <out_root>/<episode_name>/<mode>/overlay.mp4   (if imageio/av available)
"""

from __future__ import annotations

import os
import re
import json
import math
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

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

from scipy.spatial.transform import Rotation as R

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.factory import make_env, make_env_config
from libero.libero import benchmark as libero_benchmark


# ============================================================
# basic helpers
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


def normalize_text(x: str) -> str:
    x = x.strip().lower().replace("_", " ")
    x = re.sub(r"\s+", " ", x)
    return x


def to_numpy(x: Any) -> np.ndarray:
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def maybe_write_video(video_path: Path, frame_paths: List[Path], fps: int = 10) -> None:
    if len(frame_paths) == 0:
        return

    ensure_dir(video_path.parent)

    if imageio is not None:
        with imageio.get_writer(str(video_path), fps=fps) as writer:
            for fp in frame_paths:
                img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
                if img is None:
                    continue
                writer.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        return

    if av is not None:
        first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
        if first is None:
            return
        h, w = first.shape[:2]
        container = av.open(str(video_path), mode="w")
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = w
        stream.height = h
        stream.pix_fmt = "yuv420p"

        for fp in frame_paths:
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)

        for packet in stream.encode():
            container.mux(packet)
        container.close()


def inv_T(T: np.ndarray) -> np.ndarray:
    Rm = T[:3, :3]
    t = T[:3, 3]
    Tout = np.eye(4, dtype=np.float64)
    Tout[:3, :3] = Rm.T
    Tout[:3, 3] = -Rm.T @ t
    return Tout


def make_T(Rm: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = Rm
    T[:3, 3] = t.reshape(3)
    return T


# ============================================================
# render task index
# ============================================================

def build_render_index(render_root: Path) -> Dict[str, Path]:
    """
    Map normalized task_text -> task_root_dir
    Expects render tree like:
      render_root/suite/task_xx_xxx/render_info/task_info.json
    """
    out = {}
    for p in render_root.rglob("task_info.json"):
        try:
            j = load_json(p)
            task_text = normalize_text(str(j.get("task_text", "")))
            if task_text:
                out[task_text] = p.parent.parent
        except Exception:
            pass
    return out


# ============================================================
# LIBERO benchmark mapping / env construction
# ============================================================

_REAL_SUITE_TASK_CACHE: Dict[str, List[str]] = {}


def instantiate_maybe_class(obj: Any) -> Any:
    if isinstance(obj, type):
        return obj()
    return obj


def get_real_suite_task_names(suite_name: str) -> List[str]:
    if suite_name in _REAL_SUITE_TASK_CACHE:
        return _REAL_SUITE_TASK_CACHE[suite_name]

    bench_obj = libero_benchmark.get_benchmark(suite_name)
    bench = instantiate_maybe_class(bench_obj)

    if not hasattr(bench, "get_task_names"):
        raise RuntimeError(f"Benchmark for {suite_name} does not have get_task_names()")

    task_names = list(bench.get_task_names())
    _REAL_SUITE_TASK_CACHE[suite_name] = task_names
    return task_names


def benchmark_task_name_to_text(task_name_raw: str) -> str:
    s = task_name_raw.strip()
    s = re.sub(r"^[A-Z]+(?:_[A-Z0-9]+)*_", "", s)
    s = s.replace("_", " ").strip()
    return s


def find_suite_taskid_from_task_text(task_text: str) -> Tuple[str, int, str]:
    suite_order = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    norm_target = normalize_text(task_text)

    for suite_name in suite_order:
        task_names = get_real_suite_task_names(suite_name)
        for tid, raw in enumerate(task_names):
            txt = normalize_text(benchmark_task_name_to_text(raw))
            if txt == norm_target:
                return suite_name, tid, raw

    raise RuntimeError(f"Cannot map task_text to LIBERO suite/task_id: {task_text}")


def build_single_libero_subenv(
    suite_name: str,
    task_id: int,
    width: int,
    height: int,
    camera_names: str = "agentview_image,robot0_eye_in_hand_image",
    control_mode: str = "relative",
):
    cfg = make_env_config(
        "libero",
        task=suite_name,
        camera_name=camera_names,
        control_mode=control_mode,
    )

    if getattr(cfg, "gym_kwargs", None) is None:
        cfg.gym_kwargs = {}

    cfg.gym_kwargs.update(
        {
            "task_ids": [task_id],
            "obs_type": "pixels_agent_pos",
            "observation_width": width,
            "observation_height": height,
        }
    )

    env_dict = make_env(cfg, n_envs=1, use_async_envs=False)
    vec_env = env_dict[suite_name][task_id]
    subenv = vec_env.envs[0]
    return env_dict, vec_env, subenv


# ============================================================
# mujoco camera / body pose helpers
# ============================================================

def robust_name_lookup(model: Any, obj_type: str, idx: int) -> Optional[str]:
    candidates = []
    if obj_type == "camera":
        candidates = ["camera_id2name", "cam_id2name"]
    elif obj_type == "geom":
        candidates = ["geom_id2name"]
    elif obj_type == "body":
        candidates = ["body_id2name"]

    for fn_name in candidates:
        if hasattr(model, fn_name):
            fn = getattr(model, fn_name)
            try:
                return fn(idx)
            except Exception:
                pass

    native_model = getattr(model, "_model", None)
    if native_model is not None:
        try:
            import mujoco
            if obj_type == "camera":
                return mujoco.mj_id2name(native_model, mujoco.mjtObj.mjOBJ_CAMERA, idx)
            elif obj_type == "geom":
                return mujoco.mj_id2name(native_model, mujoco.mjtObj.mjOBJ_GEOM, idx)
            elif obj_type == "body":
                return mujoco.mj_id2name(native_model, mujoco.mjtObj.mjOBJ_BODY, idx)
        except Exception:
            pass

    return None


def get_camera_id(model: Any, camera_name: str) -> int:
    if hasattr(model, "camera_name2id"):
        return int(model.camera_name2id(camera_name))
    if hasattr(model, "cam_name2id"):
        return int(model.cam_name2id(camera_name))

    native_model = getattr(model, "_model", None)
    if native_model is not None:
        import mujoco
        cid = mujoco.mj_name2id(native_model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        return int(cid)

    raise RuntimeError(f"Cannot find camera id for {camera_name}")


def get_camera_pose_world(data: Any, camera_id: int) -> Tuple[np.ndarray, np.ndarray]:
    cam_xpos = np.asarray(data.cam_xpos)
    cam_xmat = np.asarray(data.cam_xmat)
    pos_w = cam_xpos[camera_id].astype(np.float64)
    R_world_cam_mj = cam_xmat[camera_id].reshape(3, 3).astype(np.float64)
    return pos_w, R_world_cam_mj


def build_T_world_cam_cv(pos_w: np.ndarray, R_world_cam_mj: np.ndarray) -> np.ndarray:
    # MuJoCo camera -> CV convention
    C_cv_to_mj = np.array(
        [
            [1.0,  0.0,  0.0],
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0],
        ],
        dtype=np.float64,
    )
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_world_cam_mj @ C_cv_to_mj
    T[:3, 3] = pos_w
    return T


def get_body_pose_world(data: Any, body_id: int) -> np.ndarray:
    body_xpos = np.asarray(data.xpos)
    body_xmat = np.asarray(data.xmat)
    pos_w = body_xpos[body_id].astype(np.float64)
    R_world_body = body_xmat[body_id].reshape(3, 3).astype(np.float64)
    return make_T(R_world_body, pos_w)


# ============================================================
# state -> T_world_ee
# ============================================================

def state_to_T_world_ee(state6: np.ndarray, mode: str) -> np.ndarray:
    state6 = np.asarray(state6, dtype=np.float64).reshape(-1)
    assert state6.shape[0] == 6
    xyz = state6[:3]
    rot = state6[3:6]

    if mode == "xyz-euler":
        Rm = R.from_euler("xyz", rot).as_matrix()
    elif mode == "zyx-euler":
        Rm = R.from_euler("zyx", rot).as_matrix()
    elif mode == "rotvec":
        Rm = R.from_rotvec(rot).as_matrix()
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return make_T(Rm, xyz)


# ============================================================
# point cloud / projection
# ============================================================

def load_render_camera_bundle(render_dir: Path) -> Dict[str, Any]:
    rgb = cv2.imread(str(render_dir / "rgb.png"), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"Failed to read rgb from {render_dir}")
    depth = np.load(str(render_dir / "depth.npy")).astype(np.float32)
    cam_info = load_json(render_dir / "camera_info.json")
    K = np.asarray(cam_info["K"], dtype=np.float64)
    T_world_cam = np.asarray(cam_info["T_world_cam_cv"], dtype=np.float64)
    return {
        "rgb": rgb,
        "depth": depth,
        "K": K,
        "T_world_cam": T_world_cam,
        "H": depth.shape[0],
        "W": depth.shape[1],
        "render_dir": str(render_dir),
    }


def depth_to_world_pointcloud(
    depth: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)

    keep = np.isfinite(z) & (z > depth_min) & (z < depth_max)
    if valid_mask is not None:
        keep &= valid_mask.astype(bool)

    if keep.sum() == 0:
        if rgb is None:
            return np.zeros((0, 3), dtype=np.float32), None
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)[keep]

    Rw = T_world_cam[:3, :3]
    tw = T_world_cam[:3, 3]
    pts_world = (Rw @ pts_cam.T).T + tw[None, :]

    colors = None
    if rgb is not None:
        colors = rgb[keep].astype(np.uint8)

    return pts_world.astype(np.float32), colors


def build_static_world_cloud(task_root_dir: Path, max_points: int = 40000) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a static world cloud from all available render_info* directories.
    This is only for early-frame projection validation.
    """
    render_dirs = []
    for name in ["render_info", "render_info_robot0_eye_in_hand", "render_info_frontview"]:
        d = task_root_dir / name
        if d.exists() and (d / "depth.npy").exists() and (d / "camera_info.json").exists():
            render_dirs.append(d)

    if len(render_dirs) == 0:
        raise RuntimeError(f"No render_info* dirs found under {task_root_dir}")

    all_xyz = []
    all_rgb = []

    for d in render_dirs:
        bundle = load_render_camera_bundle(d)
        xyz, rgb = depth_to_world_pointcloud(
            depth=bundle["depth"],
            K=bundle["K"],
            T_world_cam=bundle["T_world_cam"],
            rgb=bundle["rgb"],
            depth_min=1e-4,
            depth_max=10.0,
        )
        if len(xyz) == 0:
            continue
        all_xyz.append(xyz)
        if rgb is not None:
            all_rgb.append(rgb)

    if len(all_xyz) == 0:
        raise RuntimeError("Failed to reconstruct any static world points from render dirs")

    xyz = np.concatenate(all_xyz, axis=0).astype(np.float32)
    if len(all_rgb) == len(all_xyz):
        rgb = np.concatenate(all_rgb, axis=0).astype(np.uint8)
    else:
        rgb = np.zeros((len(xyz), 3), dtype=np.uint8)

    if len(xyz) > max_points:
        idx = np.random.RandomState(0).choice(len(xyz), size=max_points, replace=False)
        xyz = xyz[idx]
        rgb = rgb[idx]

    return xyz, rgb


def project_world_to_image(
    pts_world: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pts_world is None or len(pts_world) == 0:
        return (
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=bool),
        )

    T_cam_world = inv_T(T_world_cam)
    Rcw = T_cam_world[:3, :3]
    tcw = T_cam_world[:3, 3]

    pts_cam = (Rcw @ pts_world.T).T + tcw[None, :]
    x = pts_cam[:, 0]
    y = pts_cam[:, 1]
    z = pts_cam[:, 2]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = z > 1e-6
    u = np.full_like(z, -1.0, dtype=np.float64)
    v = np.full_like(z, -1.0, dtype=np.float64)

    u[valid] = fx * x[valid] / z[valid] + cx
    v[valid] = fy * y[valid] / z[valid] + cy
    valid &= (u >= 0) & (u < W) & (v >= 0) & (v < H)

    uv = np.stack([u, v], axis=1).astype(np.float32)
    return uv, z.astype(np.float32), valid


def score_projection_depth_consistency(
    uv: np.ndarray,
    z_pred: np.ndarray,
    valid: np.ndarray,
    depth_obs: np.ndarray,
    depth_tol_abs: float = 0.05,
    depth_tol_rel: float = 0.10,
) -> Dict[str, Any]:
    if valid.sum() == 0:
        return {
            "valid_count": 0,
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "mean_abs_depth_error": None,
        }

    us = np.round(uv[valid, 0]).astype(np.int32)
    vs = np.round(uv[valid, 1]).astype(np.int32)
    zp = z_pred[valid]

    H, W = depth_obs.shape[:2]
    inside = (us >= 0) & (us < W) & (vs >= 0) & (vs < H)

    if inside.sum() == 0:
        return {
            "valid_count": int(valid.sum()),
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "mean_abs_depth_error": None,
        }

    us = us[inside]
    vs = vs[inside]
    zp = zp[inside]

    d = depth_obs[vs, us]

    ok_depth = np.isfinite(d) & (d > 1e-6)

    if ok_depth.sum() == 0:
        return {
            "valid_count": int(valid.sum()),
            "inlier_count": 0,
            "inlier_ratio": 0.0,
            "mean_abs_depth_error": None,
        }

    d = d[ok_depth]
    zp = zp[ok_depth]
    abs_err = np.abs(d - zp)
    inlier = abs_err < np.maximum(depth_tol_abs, depth_tol_rel * np.abs(zp))

    return {
        "valid_count": int(valid.sum()),
        "inlier_count": int(inlier.sum()),
        "inlier_ratio": float(inlier.mean()) if len(inlier) > 0 else 0.0,
        "mean_abs_depth_error": float(abs_err.mean()) if len(abs_err) > 0 else None,
    }


def draw_projected_points(
    img_bgr: np.ndarray,
    uv: np.ndarray,
    valid: np.ndarray,
    color=(0, 255, 255),
    max_draw: int = 6000,
) -> np.ndarray:
    out = img_bgr.copy()
    if valid.sum() == 0:
        return out

    pts = uv[valid]
    if len(pts) > max_draw:
        idx = np.random.RandomState(0).choice(len(pts), size=max_draw, replace=False)
        pts = pts[idx]

    for p in pts:
        x = int(round(float(p[0])))
        y = int(round(float(p[1])))
        if 0 <= x < out.shape[1] and 0 <= y < out.shape[0]:
            cv2.circle(out, (x, y), 1, color, -1, lineType=cv2.LINE_AA)
    return out


# ============================================================
# episode loading
# ============================================================

def find_episode_dir(episodes_root: Path, episode_idx: int) -> Path:
    ep_dir = episodes_root / "episodes" / f"episode_{episode_idx:06d}"
    if not ep_dir.exists():
        raise FileNotFoundError(f"Episode dir not found: {ep_dir}")
    return ep_dir


def save_episode_image_frames_from_dataset(
    dataset_root: Path,
    episode_idx: int,
    camera_key: str,
    out_dir: Path,
    max_frames: Optional[int] = None,
) -> Tuple[List[Path], List[int], str]:
    """
    Read frames directly from LeRobotDataset for one episode and save them as PNGs.

    Returns:
      frame_paths: saved png paths in chronological order
      frame_indices: original frame_index list
      task_text: task string
    """
    from PIL import Image
    ds = LeRobotDataset(
        repo_id="HuggingFaceVLA/libero",
        root=dataset_root,
        episodes=[episode_idx],
    )

    ensure_dir(out_dir)

    frame_paths = []
    frame_indices = []
    task_text = None

    for i in range(len(ds)):
        if max_frames is not None and len(frame_paths) >= max_frames:
            break

        item = ds[i]
        if task_text is None:
            task_text = str(item["task"])

        frame_idx = int(to_numpy(item["frame_index"]))
        img = item[camera_key]

        arr = to_numpy(img)
        if arr.ndim != 3:
            raise ValueError(f"Unexpected image shape for frame {frame_idx}: {arr.shape}")

        # CHW -> HWC if needed
        if arr.shape[0] in (1, 3) and arr.shape[-1] not in (1, 3):
            arr = np.transpose(arr, (1, 2, 0))

        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=-1)

        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating):
                if arr.min() >= 0.0 and arr.max() <= 1.0:
                    arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
                else:
                    arr = arr.clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)

        fp = out_dir / f"{frame_idx:06d}.png"
        Image.fromarray(arr).save(fp)

        frame_paths.append(fp)
        frame_indices.append(frame_idx)

    return frame_paths, frame_indices, task_text



def load_episode_depth(episodes_root: Path, episode_idx: int, frame_idx: int, camera_key: str) -> np.ndarray:
    ep_base = episodes_root / "episodes" / f"episode_{episode_idx:06d}"
    cands = [
        ep_base / "da3_depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_base / "depth" / camera_key / f"{frame_idx:06d}.npy",
        ep_base / "depths" / camera_key / f"{frame_idx:06d}.npy",
        ep_base / "da3_depth_aligned" / camera_key / f"{frame_idx:06d}.npy",
    ]
    for p in cands:
        if p.exists():
            return np.load(str(p)).astype(np.float32)
    raise FileNotFoundError(f"No depth npy found for frame={frame_idx}, camera={camera_key}")


def load_episode_state_sequence(
    dataset_root: Path,
    episode_idx: int,
) -> Tuple[np.ndarray, np.ndarray, List[int], str]:
    ds = LeRobotDataset(
        repo_id="HuggingFaceVLA/libero",
        root=dataset_root,
        episodes=[episode_idx],
    )

    states = []
    actions = []
    frame_indices = []
    task_text = None

    for i in range(len(ds)):
        item = ds[i]
        states.append(to_numpy(item["observation.state"]).astype(np.float64))
        actions.append(to_numpy(item["action"]).astype(np.float64))
        frame_indices.append(int(to_numpy(item["frame_index"])))
        if task_text is None:
            task_text = str(item["task"])

    states = np.stack(states, axis=0)
    actions = np.stack(actions, axis=0)
    return states, actions, frame_indices, task_text


# ============================================================
# extrinsics source from mujoco env
# ============================================================

def get_eye_camera_parent_extrinsics(
    suite_name: str,
    task_id: int,
    width: int,
    height: int,
) -> Dict[str, Any]:
    env_dict, vec_env, subenv = build_single_libero_subenv(
        suite_name=suite_name,
        task_id=task_id,
        width=width,
        height=height,
        camera_names="agentview_image,robot0_eye_in_hand_image",
        control_mode="relative",
    )

    try:
        _obs, _info = subenv.reset()

        rs_env = subenv._env
        sim = rs_env.sim
        model = sim.model
        data = sim.data

        cam_name = "robot0_eye_in_hand"
        cam_id = get_camera_id(model, cam_name)

        pos_w, R_world_cam_mj = get_camera_pose_world(data, cam_id)
        T_world_cam = build_T_world_cam_cv(pos_w, R_world_cam_mj)

        cam_bodyid = np.asarray(model.cam_bodyid)
        parent_body_id = int(cam_bodyid[cam_id])
        parent_body_name = robust_name_lookup(model, "body", parent_body_id)

        T_world_body = get_body_pose_world(data, parent_body_id)
        T_body_cam = inv_T(T_world_body) @ T_world_cam

        return {
            "camera_name": cam_name,
            "camera_id": int(cam_id),
            "parent_body_id": parent_body_id,
            "parent_body_name": parent_body_name,
            "T_world_cam_cv": T_world_cam.tolist(),
            "T_world_parent_body": T_world_body.tolist(),
            "T_parent_body_cam": T_body_cam.tolist(),
        }
    finally:
        try:
            vec_env.close()
        except Exception:
            pass
        try:
            subenv.close()
        except Exception:
            pass


# ============================================================
# main validation
# ============================================================

def validate_one_mode(
    mode: str,
    states: np.ndarray,
    frame_indices: List[int],
    image2_frame_paths: List[Path],
    episodes_root: Path,
    episode_idx: int,
    K_image2: np.ndarray,
    T_world_cam_frame0_render: np.ndarray,
    static_world_xyz: np.ndarray,
    out_dir: Path,
    num_frames: int,
    fps: int,
) -> Dict[str, Any]:
    ensure_dir(out_dir)
    overlay_dir = out_dir / "overlay_frames"
    ensure_dir(overlay_dir)

    # frame0 calibration:
    # assume state frame0 corresponds approximately to render reset camera pose
    T_world_ee_0 = state_to_T_world_ee(states[0][:6], mode)
    T_ee_cam = inv_T(T_world_ee_0) @ T_world_cam_frame0_render

    rows = []
    overlay_paths = []

    n = min(num_frames, len(frame_indices), len(image2_frame_paths))

    for local_i in range(n):
        frame_idx = frame_indices[local_i]
        img = cv2.imread(str(image2_frame_paths[local_i]), cv2.IMREAD_COLOR)
        if img is None:
            continue
        H, W = img.shape[:2]

        depth_obs = load_episode_depth(
            episodes_root=episodes_root,
            episode_idx=episode_idx,
            frame_idx=frame_idx,
            camera_key="observation.images.image2",
        )

        T_world_ee = state_to_T_world_ee(states[local_i][:6], mode)
        T_world_cam_pred = T_world_ee @ T_ee_cam

        uv, z_pred, valid = project_world_to_image(
            pts_world=static_world_xyz,
            K=K_image2,
            T_world_cam=T_world_cam_pred,
            H=H,
            W=W,
        )

        score = score_projection_depth_consistency(
            uv=uv,
            z_pred=z_pred,
            valid=valid,
            depth_obs=depth_obs,
            depth_tol_abs=0.05,
            depth_tol_rel=0.10,
        )

        vis = draw_projected_points(img, uv, valid, color=(0, 255, 255), max_draw=5000)
        title = (
            f"{mode} | frame={frame_idx:06d} | "
            f"valid={score['valid_count']} | "
            f"inlier_ratio={score['inlier_ratio']:.3f}"
        )
        cv2.putText(vis, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2, cv2.LINE_AA)

        fp = overlay_dir / f"{frame_idx:06d}.png"
        cv2.imwrite(str(fp), vis)
        overlay_paths.append(fp)

        rows.append({
            "local_index": local_i,
            "frame_idx": int(frame_idx),
            **score,
        })

    maybe_write_video(out_dir / "overlay.mp4", overlay_paths, fps=fps)

    inlier_ratios = [r["inlier_ratio"] for r in rows if r["valid_count"] > 0]
    mean_inlier = float(np.mean(inlier_ratios)) if len(inlier_ratios) > 0 else 0.0

    valid_counts = [r["valid_count"] for r in rows]
    mean_valid = float(np.mean(valid_counts)) if len(valid_counts) > 0 else 0.0

    out = {
        "mode": mode,
        "num_frames_scored": len(rows),
        "mean_inlier_ratio": mean_inlier,
        "mean_valid_count": mean_valid,
        "T_ee_cam": T_ee_cam.tolist(),
        "rows": rows,
        "overlay_video": str(out_dir / "overlay.mp4"),
    }
    save_json(out_dir / "mode_report.json", out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--episodes-root", type=str, required=True)
    parser.add_argument("--render-root", type=str, required=True)
    parser.add_argument("--episode-idx", type=int, required=True)
    parser.add_argument("--out-root", type=str, required=True)
    parser.add_argument("--num-frames", type=int, default=30)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    episodes_root = Path(args.episodes_root)
    render_root = Path(args.render_root)
    out_root = Path(args.out_root)
    ensure_dir(out_root)

    # ------------------------------------------------------------
    # load episode states / task
    # ------------------------------------------------------------
    states, actions, frame_indices, task_text = load_episode_state_sequence(
        dataset_root=dataset_root,
        episode_idx=args.episode_idx,
    )

    temp_frame_dir = out_root / f"_temp_episode_{args.episode_idx:06d}" / "image2"
    image2_frame_paths, frame_indices_from_images, task_text_from_images = save_episode_image_frames_from_dataset(
        dataset_root=dataset_root,
        episode_idx=args.episode_idx,
        camera_key="observation.images.image2",
        out_dir=temp_frame_dir,
        max_frames=args.num_frames,
    )
    if len(frame_indices_from_images) != min(args.num_frames, len(frame_indices)):
        print(f"[WARN] image frames count = {len(frame_indices_from_images)}, state frames count = {len(frame_indices)}")

    if task_text_from_images is not None and normalize_text(task_text_from_images) != normalize_text(task_text):
        print("[WARN] task text mismatch between state loader and image loader")



    # ------------------------------------------------------------
    # match render task
    # ------------------------------------------------------------
    render_index = build_render_index(render_root)
    task_root_dir = render_index.get(normalize_text(task_text), None)
    if task_root_dir is None:
        raise RuntimeError(f"Failed to match episode task_text to render task: {task_text}")

    render_image2_dir = task_root_dir / "render_info_robot0_eye_in_hand"
    if not render_image2_dir.exists():
        raise RuntimeError(f"Missing render_info_robot0_eye_in_hand under {task_root_dir}")

    render_image2_bundle = load_render_camera_bundle(render_image2_dir)
    K_image2 = render_image2_bundle["K"]
    T_world_cam_frame0_render = render_image2_bundle["T_world_cam"]

    static_world_xyz, static_world_rgb = build_static_world_cloud(task_root_dir, max_points=40000)

    # ------------------------------------------------------------
    # env-based extrinsics source
    # ------------------------------------------------------------
    suite_name, task_id, task_name_raw = find_suite_taskid_from_task_text(task_text)
    extr_src = get_eye_camera_parent_extrinsics(
        suite_name=suite_name,
        task_id=task_id,
        width=args.width,
        height=args.height,
    )

    episode_out = out_root / f"episode_{args.episode_idx:06d}"
    ensure_dir(episode_out)

    save_json(
        episode_out / "extrinsics_report.json",
        {
            "episode_idx": args.episode_idx,
            "task_text": task_text,
            "suite_name": suite_name,
            "task_id": task_id,
            "task_name_raw": task_name_raw,
            "task_root_dir": str(task_root_dir),
            "render_image2_dir": str(render_image2_dir),
            "render_T_world_cam_frame0": T_world_cam_frame0_render.tolist(),
            "render_K_image2": K_image2.tolist(),
            "mujoco_camera_parent_extrinsics": extr_src,
            "state_example_frame0": states[0].tolist(),
            "action_example_frame0": actions[0].tolist(),
        },
    )

    # ------------------------------------------------------------
    # validate conventions
    # ------------------------------------------------------------
    reports = []
    for mode in ["xyz-euler", "zyx-euler", "rotvec"]:
        rep = validate_one_mode(
            mode=mode,
            states=states,
            frame_indices=frame_indices,
            image2_frame_paths=image2_frame_paths,
            episodes_root=episodes_root,
            episode_idx=args.episode_idx,
            K_image2=K_image2,
            T_world_cam_frame0_render=T_world_cam_frame0_render,
            static_world_xyz=static_world_xyz,
            out_dir=episode_out / mode,
            num_frames=args.num_frames,
            fps=args.fps,
        )
        reports.append(rep)

    # rank by mean_inlier_ratio
    reports_sorted = sorted(reports, key=lambda x: x["mean_inlier_ratio"], reverse=True)

    summary = {
        "episode_idx": args.episode_idx,
        "task_text": task_text,
        "num_total_states": int(states.shape[0]),
        "state_shape": list(states.shape),
        "action_shape": list(actions.shape),
        "modes_ranked": [
            {
                "mode": r["mode"],
                "mean_inlier_ratio": r["mean_inlier_ratio"],
                "mean_valid_count": r["mean_valid_count"],
            }
            for r in reports_sorted
        ],
        "best_mode": reports_sorted[0]["mode"] if len(reports_sorted) > 0 else None,
    }
    save_json(episode_out / "scores.json", summary)

    print("=" * 80)
    print("[DONE]")
    print(f"episode_idx = {args.episode_idx}")
    print(f"task_text   = {task_text}")
    print(f"task_root   = {task_root_dir}")
    print(f"best_mode   = {summary['best_mode']}")
    print("ranking:")
    for r in summary["modes_ranked"]:
        print(" ", r)
    print("=" * 80)


if __name__ == "__main__":
    main()


# python /home/wcheng31/lerobot/cwz/recover_eye_in_hand_pose_validate.py \
#   --dataset-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero \
#   --episodes-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3 \
#   --render-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --episode-idx 0 \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/eye_pose_recover_debug \
#   --num-frames 30 \
#   --fps 10

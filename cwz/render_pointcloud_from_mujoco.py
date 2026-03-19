#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
render_pointcloud_from_mujoco.py

For your LeRobot + LIBERO + robosuite MuJoCo stack.

Functions:
1) Build one LIBERO env from lerobot.envs.factory
2) Access OffScreenRenderEnv / MjSim / MjModel / MjData
3) Render RGB / depth / segmentation from a specified camera
4) Recover scene point cloud from depth
5) Extract object-level point cloud using segmentation mask
6) Provide a mesh/full-object-cloud scaffold from mesh files

Updated:
- use real LIBERO benchmark mapping instead of hand-written suite/task text
- write render outputs into <task_dir>/render_info/
- keep task root directory as parent, so semantic_overlay can sit alongside render_info
- incremental extra camera rendering:
    main camera keeps original outputs in render_info/
    extra cameras are saved to sibling dirs like render_info_robot0_eye_in_hand/

Author: Wenzheng Cheng
"""

from __future__ import annotations

import os
import re
import json
import math
import argparse
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from lerobot.envs.factory import make_env, make_env_config
from libero.libero import benchmark as libero_benchmark

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    import open3d as o3d
except Exception:
    o3d = None

try:
    import trimesh
except Exception:
    trimesh = None


# ============================================================
# LIBERO benchmark task mapping (real / runtime)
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

    # Remove scene prefix such as:
    #   LIVING_ROOM_SCENE2_
    #   KITCHEN_SCENE3_
    #   STUDY_SCENE1_
    s = re.sub(r"^[A-Z]+(?:_[A-Z0-9]+)*_", "", s)

    s = s.replace("_", " ").strip()
    return s


def get_task_info(suite_name: str, task_id: int) -> Dict[str, Any]:
    task_names = get_real_suite_task_names(suite_name)
    if task_id < 0 or task_id >= len(task_names):
        raise IndexError(f"Invalid task_id={task_id} for suite={suite_name}, num_tasks={len(task_names)}")

    task_name_raw = task_names[task_id]
    task_text = benchmark_task_name_to_text(task_name_raw)

    return {
        "suite": suite_name,
        "task_id": task_id,
        "task_name_raw": task_name_raw,
        "task_text": task_text,
        "num_tasks_in_suite": len(task_names),
    }


# ============================================================
# Basic helpers
# ============================================================

def parse_camera_list(camera_str: str) -> List[str]:
    if camera_str is None:
        return []
    items = []
    for x in camera_str.split(","):
        x = x.strip()
        if not x:
            continue
        items.append(render_key_to_mujoco_camera(x))
    out = []
    seen = set()
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def sanitize_filename(text: str, max_len: int = 120) -> str:
    text = text.lower().strip()
    text = text.replace("/", "_")
    keep = []
    for ch in text:
        if ch.isalnum() or ch in ["_", "-"]:
            keep.append(ch)
        elif ch in [" ", "."]:
            keep.append("_")
    out = "".join(keep)
    while "__" in out:
        out = out.replace("__", "_")
    return out[:max_len].strip("_")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_json(path: str, obj: Dict[str, Any]) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_npy(path: str, arr: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path))
    np.save(path, arr)


def save_image(path: str, arr: np.ndarray) -> None:
    if imageio is None:
        print(f"[WARN] imageio is not available, skip saving image: {path}")
        return
    ensure_dir(os.path.dirname(path))
    imageio.imwrite(path, arr)


def save_pointcloud_ply(path: str, xyz: np.ndarray, rgb: Optional[np.ndarray] = None) -> None:
    """
    Save point cloud as .ply.
    Uses open3d if available, otherwise ASCII fallback.
    """
    ensure_dir(os.path.dirname(path))

    if xyz is None or len(xyz) == 0:
        print(f"[WARN] empty point cloud, skip saving: {path}")
        return

    if o3d is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        if rgb is not None and len(rgb) == len(xyz):
            pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
        o3d.io.write_point_cloud(path, pcd)
        return

    with open(path, "w") as f:
        has_color = rgb is not None and len(rgb) == len(xyz)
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
            for p, c in zip(xyz, rgb):
                f.write(f"{p[0]} {p[1]} {p[2]} {int(c[0])} {int(c[1])} {int(c[2])}\n")
        else:
            for p in xyz:
                f.write(f"{p[0]} {p[1]} {p[2]}\n")


def robust_name_lookup(model: Any, obj_type: str, idx: int) -> Optional[str]:
    """
    Robust name lookup for robosuite binding_utils.MjModel or native mujoco model.
    """
    candidates = []

    if obj_type == "camera":
        candidates = [
            "camera_id2name",
            "cam_id2name",
        ]
    elif obj_type == "geom":
        candidates = [
            "geom_id2name",
        ]
    elif obj_type == "body":
        candidates = [
            "body_id2name",
        ]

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


def render_key_to_mujoco_camera(camera_key: str) -> str:
    if camera_key in ["image", "agentview_image", "agentview"]:
        return "agentview"
    if camera_key in ["image2", "robot0_eye_in_hand_image", "robot0_eye_in_hand"]:
        return "robot0_eye_in_hand"
    if camera_key.endswith("_image"):
        return camera_key[:-6]
    return camera_key


# ============================================================
# Build env
# ============================================================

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
# Camera intrinsics / extrinsics
# ============================================================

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


def get_camera_intrinsics(model: Any, camera_id: int, width: int, height: int) -> np.ndarray:
    cam_fovy = np.asarray(model.cam_fovy)
    fovy_deg = float(cam_fovy[camera_id])
    fovy = math.radians(fovy_deg)

    fy = (height / 2.0) / math.tan(fovy / 2.0)
    fx = fy
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0

    K = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return K


def get_camera_pose_world(data: Any, camera_id: int) -> Tuple[np.ndarray, np.ndarray]:
    cam_xpos = np.asarray(data.cam_xpos)
    cam_xmat = np.asarray(data.cam_xmat)

    pos_w = cam_xpos[camera_id].astype(np.float64)
    R_world_cam_mj = cam_xmat[camera_id].reshape(3, 3).astype(np.float64)
    return pos_w, R_world_cam_mj


def build_T_world_cam_cv(pos_w: np.ndarray, R_world_cam_mj: np.ndarray) -> np.ndarray:
    C_cv_to_mj = np.array(
        [
            [1.0,  0.0,  0.0],
            [0.0, -1.0,  0.0],
            [0.0,  0.0, -1.0],
        ],
        dtype=np.float64,
    )

    T_world_cam_cv = np.eye(4, dtype=np.float64)
    T_world_cam_cv[:3, :3] = R_world_cam_mj @ C_cv_to_mj
    T_world_cam_cv[:3, 3] = pos_w
    return T_world_cam_cv


# ============================================================
# Rendering
# ============================================================

def render_rgb_depth(sim: Any, camera_name: str, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    out = sim.render(width=width, height=height, camera_name=camera_name, depth=True)

    if isinstance(out, tuple) and len(out) == 2:
        rgb, depth = out
    else:
        raise RuntimeError(
            "Unexpected return from sim.render(..., depth=True). "
            f"Got type={type(out)}"
        )

    rgb = np.asarray(rgb)
    depth = np.asarray(depth).astype(np.float32)
    return rgb, depth


def render_segmentation(sim: Any, camera_name: str, width: int, height: int) -> np.ndarray:
    tried = []

    candidates = [
        dict(width=width, height=height, camera_name=camera_name, segmentation=True),
        dict(width=width, height=height, camera_name=camera_name, segmentation="element"),
        dict(width=width, height=height, camera_name=camera_name, segmentation="instance"),
    ]

    for kwargs in candidates:
        try:
            out = sim.render(**kwargs)
            seg = np.asarray(out)
            return seg
        except Exception as e:
            tried.append((kwargs, repr(e)))

    msg = ["Failed to render segmentation with all tried signatures:"]
    for item in tried:
        msg.append(f"  kwargs={item[0]} -> {item[1]}")
    raise RuntimeError("\n".join(msg))


def decode_segmentation(seg_raw: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
    meta: Dict[str, Any] = {
        "raw_shape": tuple(seg_raw.shape),
        "raw_dtype": str(seg_raw.dtype),
        "mode": None,
    }

    if seg_raw.ndim == 2:
        meta["mode"] = "hw_int"
        return seg_raw.astype(np.int32), meta

    if seg_raw.ndim == 3 and seg_raw.shape[2] == 1:
        meta["mode"] = "hw1"
        return seg_raw[..., 0].astype(np.int32), meta

    if seg_raw.ndim == 3 and seg_raw.shape[2] == 2:
        a = seg_raw[..., 0].astype(np.int32)
        b = seg_raw[..., 1].astype(np.int32)
        code = a + (b << 16)
        meta["mode"] = "hw2_packed16"
        return code, meta

    if seg_raw.ndim == 3 and seg_raw.shape[2] >= 3:
        r = seg_raw[..., 0].astype(np.int32)
        g = seg_raw[..., 1].astype(np.int32)
        b = seg_raw[..., 2].astype(np.int32)
        code = r + (g << 8) + (b << 16)
        meta["mode"] = "hw3_packed8"
        return code, meta

    raise ValueError(f"Unsupported segmentation format: {seg_raw.shape}, {seg_raw.dtype}")


def colorize_segmentation(seg_codes: np.ndarray) -> np.ndarray:
    uniq = np.unique(seg_codes)
    out = np.zeros(seg_codes.shape + (3,), dtype=np.uint8)

    for c in uniq:
        if c < 0:
            continue
        color = np.array(
            [
                (37 * int(c) + 17) % 255,
                (67 * int(c) + 71) % 255,
                (97 * int(c) + 131) % 255,
            ],
            dtype=np.uint8,
        )
        out[seg_codes == c] = color
    return out


# ============================================================
# Depth to point cloud
# ============================================================

def maybe_flip_render_outputs(arr: np.ndarray) -> np.ndarray:
    return arr[::-1, ::-1]


def depth_to_world_pointcloud(
    depth: np.ndarray,
    K: np.ndarray,
    T_world_cam_cv: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    valid_mask: Optional[np.ndarray] = None,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)

    keep = np.isfinite(z) & (z > depth_min) & (z < depth_max)
    if valid_mask is not None:
        keep &= valid_mask.astype(bool)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy

    pts_cam = np.stack([x, y, z], axis=-1)[keep]

    R = T_world_cam_cv[:3, :3]
    t = T_world_cam_cv[:3, 3]

    pts_world = (R @ pts_cam.T).T + t[None, :]

    colors = None
    if rgb is not None:
        colors = rgb[keep].astype(np.uint8)

    return pts_world.astype(np.float32), colors, keep


def fuse_multiview_scene_pointcloud(
    sim: Any,
    model: Any,
    data: Any,
    camera_names: List[str],
    width: int,
    height: int,
    depth_min: float,
    depth_max: float,
) -> Tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """
    Fuse scene point clouds from multiple cameras into one world-frame point cloud.
    """
    from robosuite.utils.camera_utils import get_real_depth_map

    all_xyz = []
    all_rgb = []
    per_camera_stats = []

    for cam_name in camera_names:
        camera_id = get_camera_id(model, cam_name)
        K = get_camera_intrinsics(model, camera_id, width, height)

        pos_w, R_world_cam_mj = get_camera_pose_world(data, camera_id)
        T_world_cam_cv = build_T_world_cam_cv(pos_w, R_world_cam_mj)

        rgb, depth = render_rgb_depth(sim, cam_name, width, height)
        depth = get_real_depth_map(sim, depth)

        rgb = maybe_flip_render_outputs(rgb)
        depth = maybe_flip_render_outputs(depth)

        xyz, colors, keep = depth_to_world_pointcloud(
            depth=depth,
            K=K,
            T_world_cam_cv=T_world_cam_cv,
            rgb=rgb,
            depth_min=depth_min,
            depth_max=depth_max,
        )

        all_xyz.append(xyz)
        if colors is not None:
            all_rgb.append(colors)

        per_camera_stats.append(
            {
                "camera_name": cam_name,
                "camera_id": int(camera_id),
                "num_points": int(xyz.shape[0]),
            }
        )

    if len(all_xyz) == 0:
        fused_xyz = np.zeros((0, 3), dtype=np.float32)
        fused_rgb = None
    else:
        fused_xyz = np.concatenate(all_xyz, axis=0).astype(np.float32)
        fused_rgb = None
        if len(all_rgb) == len(all_xyz):
            fused_rgb = np.concatenate(all_rgb, axis=0).astype(np.uint8)

    meta = {
        "camera_names": camera_names,
        "num_cameras": len(camera_names),
        "per_camera_stats": per_camera_stats,
        "num_points_total": int(fused_xyz.shape[0]),
    }
    return fused_xyz, fused_rgb, meta


def extract_object_cloud_by_seg_codes(
    depth: np.ndarray,
    rgb: np.ndarray,
    seg_codes: np.ndarray,
    target_codes: List[int],
    K: np.ndarray,
    T_world_cam_cv: np.ndarray,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    mask = np.zeros_like(seg_codes, dtype=bool)
    for c in target_codes:
        mask |= (seg_codes == int(c))

    xyz, colors, used_mask = depth_to_world_pointcloud(
        depth=depth,
        K=K,
        T_world_cam_cv=T_world_cam_cv,
        rgb=rgb,
        valid_mask=mask,
        depth_min=depth_min,
        depth_max=depth_max,
    )
    return xyz, colors, used_mask


# ============================================================
# Name listing
# ============================================================

def list_camera_names(model: Any) -> List[str]:
    out = []
    for i in range(int(model.ncam)):
        name = robust_name_lookup(model, "camera", i)
        out.append(name if name is not None else f"camera_{i}")
    return out


def list_geom_names(model: Any, max_items: Optional[int] = None) -> List[str]:
    n = int(model.ngeom)
    if max_items is not None:
        n = min(n, max_items)
    out = []
    for i in range(n):
        name = robust_name_lookup(model, "geom", i)
        out.append(name if name is not None else f"geom_{i}")
    return out


def list_body_names(model: Any, max_items: Optional[int] = None) -> List[str]:
    n = int(model.nbody)
    if max_items is not None:
        n = min(n, max_items)
    out = []
    for i in range(n):
        name = robust_name_lookup(model, "body", i)
        out.append(name if name is not None else f"body_{i}")
    return out


# ============================================================
# Mesh-based full object cloud scaffold
# ============================================================

def sample_full_object_cloud_from_mesh_file(mesh_path: str, n_points: int = 20000) -> np.ndarray:
    if trimesh is None:
        raise ImportError("Please install trimesh: pip install trimesh")

    mesh = trimesh.load(mesh_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(tuple(mesh.geometry.values()))
    pts, _ = trimesh.sample.sample_surface(mesh, n_points)
    return np.asarray(pts, dtype=np.float32)


def primitive_geom_to_local_points(geom_type: int, geom_size: np.ndarray, n_points: int = 5000) -> np.ndarray:
    if trimesh is None:
        raise ImportError("Please install trimesh: pip install trimesh")

    size = np.asarray(geom_size).astype(np.float64).ravel()

    if geom_type == 2:  # sphere
        r = float(size[0])
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=r)
    elif geom_type == 6:  # box
        mesh = trimesh.creation.box(extents=2.0 * size[:3])
    elif geom_type == 5:  # cylinder
        r = float(size[0])
        half_len = float(size[1])
        mesh = trimesh.creation.cylinder(radius=r, height=2.0 * half_len, sections=32)
    elif geom_type == 3:  # capsule
        r = float(size[0])
        half_len = float(size[1])
        mesh = trimesh.creation.capsule(radius=r, height=2.0 * half_len, count=[16, 16])
    else:
        raise NotImplementedError(
            f"geom_type={geom_type} not supported in primitive scaffold. "
            "Use external mesh_path instead."
        )

    pts, _ = trimesh.sample.sample_surface(mesh, n_points)
    return np.asarray(pts, dtype=np.float32)


def transform_points(pts: np.ndarray, T: np.ndarray) -> np.ndarray:
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=pts.dtype)], axis=1)
    out = (T @ pts_h.T).T[:, :3]
    return out.astype(np.float32)


def build_geom_body_mapping(sim_model: Any) -> Dict[int, Dict[str, Any]]:
    mapping = {}
    geom_bodyid = np.asarray(sim_model.geom_bodyid)

    for gid in range(int(sim_model.ngeom)):
        geom_name = robust_name_lookup(sim_model, "geom", gid)
        body_id = int(geom_bodyid[gid])
        body_name = robust_name_lookup(sim_model, "body", body_id)

        mapping[gid] = {
            "geom_name": geom_name if geom_name is not None else f"geom_{gid}",
            "body_id": body_id,
            "body_name": body_name if body_name is not None else f"body_{body_id}",
        }

    return mapping


def build_seg_object_masks_from_raw(seg_raw: np.ndarray, sim_model: Any) -> Dict[str, np.ndarray]:
    seg = np.asarray(seg_raw)
    if seg.ndim != 3 or seg.shape[2] < 2:
        raise ValueError(f"Expected seg_raw shape (H,W,2+), got {seg.shape}")

    obj_type = seg[..., 0]
    obj_id = seg[..., 1]
    geom_mask = (obj_type == 5)

    geom_to_info = build_geom_body_mapping(sim_model)
    body_masks: Dict[str, np.ndarray] = {}

    unique_geom_ids = np.unique(obj_id[geom_mask])
    for gid in unique_geom_ids:
        gid = int(gid)
        if gid not in geom_to_info:
            continue

        body_name = geom_to_info[gid]["body_name"]
        this_mask = geom_mask & (obj_id == gid)

        if body_name not in body_masks:
            body_masks[body_name] = np.zeros(obj_id.shape, dtype=bool)

        body_masks[body_name] |= this_mask

    return body_masks


def build_complete_object_cloud_framework(
    sim_model: Any,
    sim_data: Any,
    geom_id: int,
    external_mesh_path: Optional[str] = None,
    n_points: int = 20000,
) -> np.ndarray:
    geom_type = int(np.asarray(sim_model.geom_type)[geom_id])
    geom_size = np.asarray(sim_model.geom_size)[geom_id]
    geom_xpos = np.asarray(sim_data.geom_xpos)[geom_id]
    geom_xmat = np.asarray(sim_data.geom_xmat)[geom_id].reshape(3, 3)

    T_world_geom = np.eye(4, dtype=np.float64)
    T_world_geom[:3, :3] = geom_xmat
    T_world_geom[:3, 3] = geom_xpos

    if external_mesh_path is not None:
        pts_local = sample_full_object_cloud_from_mesh_file(
            mesh_path=external_mesh_path,
            n_points=n_points,
        )
        return transform_points(pts_local, T_world_geom)

    pts_local = primitive_geom_to_local_points(
        geom_type=geom_type,
        geom_size=geom_size,
        n_points=n_points,
    )
    return transform_points(pts_local, T_world_geom)


def extract_object_cloud_by_body_name(
    depth: np.ndarray,
    rgb: np.ndarray,
    seg_raw: np.ndarray,
    sim_model: Any,
    target_body_name: str,
    K: np.ndarray,
    T_world_cam_cv: np.ndarray,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    body_masks = build_seg_object_masks_from_raw(seg_raw, sim_model)

    if target_body_name not in body_masks:
        raise KeyError(
            f"target_body_name `{target_body_name}` not found. "
            f"Available keys include: {list(body_masks.keys())[:30]}"
        )

    mask = body_masks[target_body_name]

    xyz, colors, used_mask = depth_to_world_pointcloud(
        depth=depth,
        K=K,
        T_world_cam_cv=T_world_cam_cv,
        rgb=rgb,
        valid_mask=mask,
        depth_min=depth_min,
        depth_max=depth_max,
    )
    return xyz, colors, used_mask


# ============================================================
# Incremental extra camera save helper
# ============================================================

def render_and_save_one_camera(
    sim: Any,
    model: Any,
    data: Any,
    render_camera: str,
    save_dir: str,
    width: int,
    height: int,
    depth_min: float,
    depth_max: float,
):
    """
    Incremental helper for extra camera rendering only.
    Main camera outputs should still be handled by the original logic in run_one_task().
    """
    from robosuite.utils.camera_utils import get_real_depth_map

    ensure_dir(save_dir)

    camera_id = get_camera_id(model, render_camera)
    K = get_camera_intrinsics(model, camera_id, width, height)

    pos_w, R_world_cam_mj = get_camera_pose_world(data, camera_id)
    T_world_cam_cv = build_T_world_cam_cv(pos_w, R_world_cam_mj)

    rgb, depth = render_rgb_depth(sim, render_camera, width, height)
    seg_raw = render_segmentation(sim, render_camera, width, height)

    depth = get_real_depth_map(sim, depth)

    rgb = maybe_flip_render_outputs(rgb)
    depth = maybe_flip_render_outputs(depth)
    seg_raw = maybe_flip_render_outputs(seg_raw)

    seg_codes, seg_meta = decode_segmentation(seg_raw)
    seg_vis = colorize_segmentation(seg_codes)

    scene_xyz, scene_rgb, _ = depth_to_world_pointcloud(
        depth=depth,
        K=K,
        T_world_cam_cv=T_world_cam_cv,
        rgb=rgb,
        depth_min=depth_min,
        depth_max=depth_max,
    )

    save_image(os.path.join(save_dir, "rgb.png"), rgb)
    save_npy(os.path.join(save_dir, "depth.npy"), depth)
    save_npy(os.path.join(save_dir, "seg_raw.npy"), seg_raw)
    save_npy(os.path.join(save_dir, "seg_codes.npy"), seg_codes)
    save_image(os.path.join(save_dir, "seg_vis.png"), seg_vis)

    save_pointcloud_ply(
        os.path.join(save_dir, "scene_cloud.ply"),
        scene_xyz,
        scene_rgb,
    )

    save_json(
        os.path.join(save_dir, "camera_info.json"),
        {
            "render_camera": render_camera,
            "camera_id": int(camera_id),
            "width": width,
            "height": height,
            "K": K.tolist(),
            "T_world_cam_cv": T_world_cam_cv.tolist(),
            "seg_meta": seg_meta,
            "scene_num_points": int(scene_xyz.shape[0]),
            "depth_min_observed": float(np.nanmin(depth)),
            "depth_max_observed": float(np.nanmax(depth)),
            "unique_seg_codes_first_200": [int(x) for x in np.unique(seg_codes)[:200]],
        },
    )

    save_json(
        os.path.join(save_dir, "scene_stats.json"),
        {
            "render_camera": render_camera,
            "scene_num_points": int(scene_xyz.shape[0]),
            "depth_min_observed": float(np.nanmin(depth)),
            "depth_max_observed": float(np.nanmax(depth)),
            "unique_seg_codes_first_200": [int(x) for x in np.unique(seg_codes)[:200]],
        },
    )

    print(f"[INFO] saved extra camera={render_camera} to {save_dir}")


# ============================================================
# Core runner
# ============================================================

def run_one_task(args, suite_name: str, task_id: int, base_out_dir: str) -> None:
    task_info = get_task_info(suite_name, task_id)
    task_name_raw = task_info["task_name_raw"]
    task_text = task_info["task_text"]

    task_slug = sanitize_filename(task_text)

    task_root_dir = os.path.join(
        base_out_dir,
        suite_name,
        f"task_{task_id:02d}_{task_slug}",
    )
    render_dir = os.path.join(task_root_dir, "render_info")

    ensure_dir(task_root_dir)
    ensure_dir(render_dir)

    env_dict, vec_env, subenv = build_single_libero_subenv(
        suite_name=suite_name,
        task_id=task_id,
        width=args.width,
        height=args.height,
        camera_names="agentview_image,robot0_eye_in_hand_image",
        control_mode="relative",
    )

    obs, info = subenv.reset()

    rs_env = subenv._env
    sim = rs_env.sim
    model = sim.model
    data = sim.data
    raw_obs = rs_env.env._get_observations()

    render_camera = render_key_to_mujoco_camera(args.camera)

    camera_names = list_camera_names(model)
    geom_names = list_geom_names(model)
    body_names = list_body_names(model)

    if args.print_camera_names:
        print(f"\n[Camera names] suite={suite_name} task_id={task_id}")
        for i, name in enumerate(camera_names):
            print(i, name)

    if args.print_geom_names:
        print(f"\n[Geom names] suite={suite_name} task_id={task_id}")
        for i, name in enumerate(geom_names):
            print(i, name)

    if args.print_body_names:
        print(f"\n[Body names] suite={suite_name} task_id={task_id}")
        for i, name in enumerate(body_names):
            print(i, name)

    camera_id = get_camera_id(model, render_camera)
    K = get_camera_intrinsics(model, camera_id, args.width, args.height)

    pos_w, R_world_cam_mj = get_camera_pose_world(data, camera_id)
    T_world_cam_cv = build_T_world_cam_cv(pos_w, R_world_cam_mj)

    from robosuite.utils.camera_utils import get_real_depth_map

    rgb, depth = render_rgb_depth(sim, render_camera, args.width, args.height)
    seg_raw = render_segmentation(sim, render_camera, args.width, args.height)

    depth = get_real_depth_map(sim, depth)

    rgb = maybe_flip_render_outputs(rgb)
    depth = maybe_flip_render_outputs(depth)
    seg_raw = maybe_flip_render_outputs(seg_raw)

    seg_codes, seg_meta = decode_segmentation(seg_raw)
    seg_vis = colorize_segmentation(seg_codes)

    scene_xyz, scene_rgb, scene_keep = depth_to_world_pointcloud(
        depth=depth,
        K=K,
        T_world_cam_cv=T_world_cam_cv,
        rgb=rgb,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
    )

    # ---------- original main-camera outputs: unchanged ----------
    save_image(os.path.join(render_dir, "rgb.png"), rgb)
    save_npy(os.path.join(render_dir, "depth.npy"), depth)
    save_npy(os.path.join(render_dir, "seg_raw.npy"), seg_raw)
    save_npy(os.path.join(render_dir, "seg_codes.npy"), seg_codes)
    save_image(os.path.join(render_dir, "seg_vis.png"), seg_vis)

    save_pointcloud_ply(
        os.path.join(render_dir, "scene_cloud.ply"),
        scene_xyz,
        scene_rgb,
    )

    # ---------------- optional fused multi-view scene cloud ----------------
    fuse_camera_names = parse_camera_list(args.fuse_cameras)
    fused_meta = None

    if len(fuse_camera_names) > 0:
        fused_xyz, fused_rgb, fused_meta = fuse_multiview_scene_pointcloud(
            sim=sim,
            model=model,
            data=data,
            camera_names=fuse_camera_names,
            width=args.width,
            height=args.height,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )

        save_pointcloud_ply(
            os.path.join(render_dir, "scene_cloud_fused.ply"),
            fused_xyz,
            fused_rgb,
        )

        save_json(
            os.path.join(render_dir, "scene_cloud_fused_meta.json"),
            fused_meta,
        )

        print(f"[INFO] fused cameras = {fuse_camera_names}")
        print(f"[INFO] fused cloud   = {fused_xyz.shape[0]} points")

    geom_table = []
    geom_bodyid = np.asarray(model.geom_bodyid)

    for gid in range(int(model.ngeom)):
        geom_name = robust_name_lookup(model, "geom", gid)
        body_id = int(geom_bodyid[gid])
        body_name = robust_name_lookup(model, "body", body_id)

        geom_table.append({
            "geom_id": gid,
            "geom_name": geom_name if geom_name is not None else f"geom_{gid}",
            "body_id": body_id,
            "body_name": body_name if body_name is not None else f"body_{body_id}",
        })

    save_json(
        os.path.join(render_dir, "camera_info.json"),
        {
            "suite": suite_name,
            "task_id": task_id,
            "task_name_raw": task_name_raw,
            "task_text": task_text,
            "task_slug": task_slug,
            "task_root_dir": task_root_dir,
            "render_dir": render_dir,
            "render_camera": render_camera,
            "camera_id": int(camera_id),
            "width": args.width,
            "height": args.height,
            "K": K.tolist(),
            "T_world_cam_cv": T_world_cam_cv.tolist(),
            "camera_names": camera_names,
            "seg_meta": seg_meta,
            "raw_obs_keys": list(raw_obs.keys()),
            "geom_table": geom_table,
        },
    )

    scene_stats = {
        "suite": suite_name,
        "task_id": task_id,
        "task_name_raw": task_name_raw,
        "task_text": task_text,
        "scene_num_points": int(scene_xyz.shape[0]),
        "depth_min_observed": float(np.nanmin(depth)),
        "depth_max_observed": float(np.nanmax(depth)),
        "unique_seg_codes_first_200": [int(x) for x in np.unique(seg_codes)[:200]],
    }

    if fused_meta is not None:
        scene_stats["fused_multiview"] = fused_meta

    save_json(
        os.path.join(render_dir, "scene_stats.json"),
        scene_stats,
    )

    save_json(
        os.path.join(render_dir, "task_info.json"),
        {
            "suite": suite_name,
            "task_id": task_id,
            "task_name_raw": task_name_raw,
            "task_text": task_text,
            "task_slug": task_slug,
            "task_root_dir": task_root_dir,
            "render_dir": render_dir,
        },
    )

    print(f"[INFO] suite         = {suite_name}")
    print(f"[INFO] task_id       = {task_id}")
    print(f"[INFO] task_name_raw = {task_name_raw}")
    print(f"[INFO] task_text     = {task_text}")
    print(f"[INFO] render_camera = {render_camera}")
    print(f"[INFO] camera_id     = {camera_id}")
    print(f"[INFO] render_dir    = {render_dir}")
    print(f"[INFO] K =\n{K}")
    print(f"[INFO] rgb shape      = {rgb.shape}, dtype={rgb.dtype}")
    print(f"[INFO] depth shape    = {depth.shape}, dtype={depth.dtype}, min={depth.min():.6f}, max={depth.max():.6f}")
    print(f"[INFO] seg_raw shape  = {seg_raw.shape}, dtype={seg_raw.dtype}")
    print(f"[INFO] seg mode       = {seg_meta['mode']}")
    print(f"[INFO] scene cloud    = {scene_xyz.shape[0]} points")

    # ---------------- incremental extra camera renders ----------------
    extra_camera_names = parse_camera_list(args.extra_cameras)
    extra_camera_names = [c for c in extra_camera_names if c != render_camera]

    for extra_cam in extra_camera_names:
        extra_render_dir = os.path.join(task_root_dir, f"render_info_{extra_cam}")
        render_and_save_one_camera(
            sim=sim,
            model=model,
            data=data,
            render_camera=extra_cam,
            save_dir=extra_render_dir,
            width=args.width,
            height=args.height,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )

    if args.print_unique_seg_codes:
        uniq = np.unique(seg_codes)
        print("[INFO] unique seg codes (first 200):")
        print(uniq[:200])

    if args.target_seg_codes is not None and len(args.target_seg_codes) > 0:
        obj_xyz, obj_rgb, obj_mask = extract_object_cloud_by_seg_codes(
            depth=depth,
            rgb=rgb,
            seg_codes=seg_codes,
            target_codes=args.target_seg_codes,
            K=K,
            T_world_cam_cv=T_world_cam_cv,
            depth_min=args.depth_min,
            depth_max=args.depth_max,
        )

        obj_mask_img = (obj_mask.astype(np.uint8) * 255)

        save_pointcloud_ply(
            os.path.join(render_dir, "object_cloud_from_seg.ply"),
            obj_xyz,
            obj_rgb,
        )
        save_image(
            os.path.join(render_dir, "object_mask_from_seg.png"),
            obj_mask_img,
        )
        save_json(
            os.path.join(render_dir, "object_seg_query.json"),
            {
                "suite": suite_name,
                "task_id": task_id,
                "task_name_raw": task_name_raw,
                "task_text": task_text,
                "target_seg_codes": [int(x) for x in args.target_seg_codes],
                "num_points": int(obj_xyz.shape[0]),
            },
        )
        print(f"[INFO] object cloud from seg codes {args.target_seg_codes}: {obj_xyz.shape[0]} points")

    try:
        vec_env.close()
    except Exception:
        pass

    try:
        subenv.close()
    except Exception:
        pass

    print(f"[DONE] outputs saved to: {render_dir}")


# ============================================================
# Main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--fuse-cameras",
        type=str,
        default="",
        help="Comma-separated camera list for fused multi-view point cloud, e.g. 'agentview,robot0_eye_in_hand'. Empty means disabled.",
    )

    parser.add_argument(
        "--extra-cameras",
        type=str,
        default="",
        help="Comma-separated extra cameras to render in addition to the main --camera. "
             "They will be saved to sibling folders like render_info_robot0_eye_in_hand.",
    )

    parser.add_argument(
        "--run-all-suites",
        action="store_true",
        help="If set, ignore --suite/--task-id and run all 4 suites using real LIBERO task mapping.",
    )

    parser.add_argument(
        "--tasks-per-suite",
        type=int,
        default=10,
        help="How many tasks to run per suite when --run-all-suites is enabled. Default=10.",
    )

    parser.add_argument("--suite", type=str, default="libero_spatial")
    parser.add_argument("--task-id", type=int, default=0)

    parser.add_argument(
        "--camera",
        type=str,
        default="agentview",
        help="Use one of: agentview, robot0_eye_in_hand, image, image2, agentview_image, robot0_eye_in_hand_image",
    )

    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--height", type=int, default=256)

    parser.add_argument("--out-dir", type=str, default="/home/wcheng31/lerobot/cwz/debug_render")

    parser.add_argument("--depth-min", type=float, default=1e-4)
    parser.add_argument("--depth-max", type=float, default=5.0)

    parser.add_argument(
        "--target-seg-codes",
        type=int,
        nargs="*",
        default=None,
        help="Optional segmentation codes for extracting object cloud",
    )

    parser.add_argument("--print-camera-names", action="store_true")
    parser.add_argument("--print-geom-names", action="store_true")
    parser.add_argument("--print-body-names", action="store_true")
    parser.add_argument("--print-unique-seg-codes", action="store_true")

    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dir(args.out_dir)

    suite_order = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

    if args.run_all_suites:
        print("[INFO] Running all suites with real LIBERO mapping...")
        for suite_name in suite_order:
            real_tasks = get_real_suite_task_names(suite_name)
            n_tasks = min(args.tasks_per_suite, len(real_tasks))
            print(f"[INFO] suite={suite_name} num_real_tasks={len(real_tasks)} run_n={n_tasks}")

            for task_id in range(n_tasks):
                task_info = get_task_info(suite_name, task_id)
                print("\n" + "=" * 80)
                print(f"[RUN] suite={suite_name} task_id={task_id}")
                print(f"[RUN] task_name_raw={task_info['task_name_raw']}")
                print(f"[RUN] task_text={task_info['task_text']}")
                print("=" * 80)
                run_one_task(args, suite_name, task_id, args.out_dir)
    else:
        run_one_task(args, args.suite, args.task_id, args.out_dir)


if __name__ == "__main__":
    main()


# 跑全部 40 个任务, 4个suite
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py \
#   --run-all-suites \
#   --camera agentview \
#   --width 256 \
#   --height 256 \
#   --out-dir /home/wcheng31/lerobot/cwz/render_all_40

# 多相机视角融合
# python /home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py \
#   --suite libero_10 \
#   --task-id 9 \
#   --camera agentview \
#   --fuse-cameras agentview,robot0_eye_in_hand,frontview \
#   --width 256 \
#   --height 256 \
#   --out-dir /home/wcheng31/lerobot/cwz/render_all_40

# 增量增加第二/第三视角，且不改原 render_info 输出
# python /home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py \
#   --run-all-suites \
#   --camera agentview \
#   --extra-cameras robot0_eye_in_hand,frontview \
#   --width 256 \
#   --height 256 \
#   --out-dir /home/wcheng31/lerobot/cwz/render_all_40

# 跑单个suite/task
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/render_pointcloud_from_mujoco.py \
#   --suite libero_spatial \
#   --task-id 0 \
#   --camera agentview \
#   --width 256 \
#   --height 256 \
#   --out-dir /home/wcheng31/lerobot/cwz/render_debug_agentview
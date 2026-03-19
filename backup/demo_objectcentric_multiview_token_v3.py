#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
demo_objectcentric_multiview_token_v3.py

Batch demo for all LIBERO tasks under render_all_40, using your real project layout.

Main updates vs v2:
1) Traverse all 40 tasks (actually: all task_* folders found under specified suites)
2) Process every subtask inside subtask_init/all_subtasks_report.json
3) Allow:
   - Mo only
   - Mp only
   - both Mo and Mp
   This is important for goal/open/close tasks like "open the middle drawer of the cabinet"
4) Keep outputs simplified:
   per subtask output dir contains only the key visualizations / point clouds / token json

Input layout:
  task_dir/
    render_info/
      rgb.png
      depth.npy
      camera_info.json
    render_info_robot0_eye_in_hand/
      rgb.png
      depth.npy
      camera_info.json
    subtask_init/
      all_subtasks_report.json
      subtask_00/subtask_report.json
      subtask_01/subtask_report.json
      ...

Prompt source behavior:
- If a true mask png exists, use it.
- Else fallback to bbox_xyxy rasterization.
- If bbox/mask missing, allow that branch to be absent instead of crashing.

Author: ChatGPT customized for Wenzheng Cheng
"""

from __future__ import annotations

import json
import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import open3d as o3d
except Exception:
    o3d = None


# ============================================================
# basic io
# ============================================================

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: str | Path, obj: Dict[str, Any]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def load_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def save_pointcloud_ply(path: str | Path, xyz: np.ndarray, rgb: Optional[np.ndarray] = None) -> None:
    path = Path(path)
    ensure_dir(path.parent)

    if xyz is None or len(xyz) == 0:
        return

    if o3d is not None:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(xyz.astype(np.float64))
        if rgb is not None and len(rgb) == len(xyz):
            pcd.colors = o3d.utility.Vector3dVector(rgb.astype(np.float64) / 255.0)
        o3d.io.write_point_cloud(str(path), pcd)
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


# ============================================================
# camera bundle
# ============================================================

def load_camera_bundle(render_dir: Path) -> Dict[str, Any]:
    rgb = load_bgr(render_dir / "rgb.png")
    depth = np.load(str(render_dir / "depth.npy")).astype(np.float32)
    cam_info = load_json(render_dir / "camera_info.json")

    K = np.asarray(cam_info["K"], dtype=np.float64)
    T_world_cam = np.asarray(cam_info["T_world_cam_cv"], dtype=np.float64)

    return {
        "render_dir": str(render_dir),
        "rgb": rgb,
        "depth": depth,
        "K": K,
        "T_world_cam": T_world_cam,
        "H": depth.shape[0],
        "W": depth.shape[1],
    }


def world_to_cam(T_world_cam: np.ndarray) -> np.ndarray:
    return np.linalg.inv(T_world_cam)


# ============================================================
# task / subtask discovery
# ============================================================

def find_task_dirs(base_root: Path, suites: List[str]) -> List[Path]:
    out: List[Path] = []
    for suite in suites:
        suite_dir = base_root / suite
        if not suite_dir.exists():
            continue
        for p in sorted(suite_dir.iterdir()):
            if p.is_dir() and p.name.startswith("task_"):
                out.append(p)
    return out


# ============================================================
# prompt / mask loading
# ============================================================

def bbox_to_mask(box_xyxy: Optional[list], H: int, W: int) -> Optional[np.ndarray]:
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


def try_load_mask_from_report(st_dir: Path, field: Dict[str, Any], H: int, W: int) -> Optional[np.ndarray]:
    mask_file = field.get("mask_file", None)
    if mask_file:
        p = st_dir / mask_file
        if p.exists():
            arr = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if arr is not None:
                return (arr > 0).astype(np.uint8)

    box = field.get("bbox_xyxy", None)
    return bbox_to_mask(box, H, W)


def load_subtask_prompt_assets(task_dir: Path, subtask_id: int, H: int, W: int) -> Dict[str, Any]:
    subtask_init_dir = task_dir / "subtask_init"
    all_report = load_json(subtask_init_dir / "all_subtasks_report.json")

    st_dir = subtask_init_dir / f"subtask_{subtask_id:02d}"
    st_report = load_json(st_dir / "subtask_report.json")

    mo_field = st_report.get("mo", {})
    mp_field = st_report.get("mp", {})

    mo_mask = try_load_mask_from_report(st_dir, mo_field, H, W)
    mp_mask = try_load_mask_from_report(st_dir, mp_field, H, W)

    return {
        "task_text": all_report.get("task_text", ""),
        "suite": all_report.get("suite", ""),
        "task_name_raw": all_report.get("task_name_raw", ""),
        "subtask_id": subtask_id,
        "object": st_report.get("object", None),
        "target": st_report.get("target", None),
        "relation": st_report.get("relation", None),
        "mo": mo_field,
        "mp": mp_field,
        "mo_mask": mo_mask,
        "mp_mask": mp_mask,
    }


# ============================================================
# geometry
# ============================================================

def backproject_mask_to_world(
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
    rgb: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    H, W = depth.shape
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z = depth.astype(np.float64)

    keep = np.isfinite(z)
    keep &= (z > depth_min) & (z < depth_max)
    keep &= (mask > 0)

    x = (u - cx) * z / fx
    y = (v - cy) * z / fy
    pts_cam = np.stack([x, y, z], axis=-1)[keep]

    R = T_world_cam[:3, :3]
    t = T_world_cam[:3, 3]
    pts_world = (R @ pts_cam.T).T + t[None, :]

    colors = None
    if rgb is not None:
        colors = rgb[keep].astype(np.uint8)

    return pts_world.astype(np.float32), colors, keep


def project_world_to_image(
    pts_world: np.ndarray,
    K: np.ndarray,
    T_world_cam: np.ndarray,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if pts_world is None or len(pts_world) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=bool)

    T_cam_world = world_to_cam(T_world_cam)
    R = T_cam_world[:3, :3]
    t = T_cam_world[:3, 3]

    pts_cam = (R @ pts_world.T).T + t[None, :]
    x = pts_cam[:, 0]
    y = pts_cam[:, 1]
    z = pts_cam[:, 2]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    valid = z > 1e-6
    u = np.full_like(z, -1, dtype=np.float64)
    v = np.full_like(z, -1, dtype=np.float64)

    u[valid] = fx * x[valid] / z[valid] + cx
    v[valid] = fy * y[valid] / z[valid] + cy
    valid &= (u >= 0) & (u < W) & (v >= 0) & (v < H)

    uv = np.stack([u, v], axis=1).astype(np.float32)
    return uv, z.astype(np.float32), valid


# ============================================================
# visualization helpers
# ============================================================

def overlay_mask(rgb: np.ndarray, mask: Optional[np.ndarray], color=(0, 255, 0), alpha=0.40) -> np.ndarray:
    if mask is None:
        return rgb.copy()
    out = rgb.copy()
    color_img = np.zeros_like(rgb)
    color_img[:, :] = np.array(color, dtype=np.uint8)
    idx = mask.astype(bool)
    out[idx] = cv2.addWeighted(rgb[idx], 1.0 - alpha, color_img[idx], alpha, 0.0)
    return out


def overlay_points(rgb: np.ndarray, uv: np.ndarray, color=(0, 255, 255), radius=1) -> np.ndarray:
    out = rgb.copy()
    for p in uv:
        u = int(round(float(p[0])))
        v = int(round(float(p[1])))
        if 0 <= u < out.shape[1] and 0 <= v < out.shape[0]:
            cv2.circle(out, (u, v), radius, color, -1, lineType=cv2.LINE_AA)
    return out


def rasterize_points_to_mask(uv: np.ndarray, H: int, W: int, dilation: int = 5) -> np.ndarray:
    mask = np.zeros((H, W), dtype=np.uint8)
    for p in uv:
        u = int(round(float(p[0])))
        v = int(round(float(p[1])))
        if 0 <= u < W and 0 <= v < H:
            mask[v, u] = 1
    if dilation > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation + 1, 2 * dilation + 1))
        mask = cv2.dilate(mask, k, iterations=1)
        mask = (mask > 0).astype(np.uint8)
    return mask


def save_scatter(path: Path,
                 pts_a: Optional[np.ndarray],
                 pts_b: Optional[np.ndarray],
                 title: str,
                 label_a: str,
                 label_b: str) -> None:
    ensure_dir(path.parent)
    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    if pts_a is not None and len(pts_a) > 0:
        ax.scatter(pts_a[:, 0], pts_a[:, 1], pts_a[:, 2], s=1, label=label_a)
    if pts_b is not None and len(pts_b) > 0:
        ax.scatter(pts_b[:, 0], pts_b[:, 1], pts_b[:, 2], s=1, label=label_b)
    ax.set_title(title)
    if (pts_a is not None and len(pts_a) > 0) or (pts_b is not None and len(pts_b) > 0):
        ax.legend(loc="best")
    plt.tight_layout()
    plt.savefig(str(path), dpi=170)
    plt.close(fig)


# ============================================================
# refinement in eye view
# ============================================================

def refine_eye_points_from_projection(
    eye_depth: np.ndarray,
    eye_rgb: np.ndarray,
    eye_K: np.ndarray,
    eye_T_world_cam: np.ndarray,
    proj_uv: np.ndarray,
    proj_z_cam: np.ndarray,
    proj_valid: np.ndarray,
    dilation: int = 6,
    depth_tol_abs: float = 0.06,
    depth_tol_rel: float = 0.10,
    depth_min: float = 1e-6,
    depth_max: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, np.ndarray]:
    H, W = eye_depth.shape
    uv = proj_uv[proj_valid]
    zz = proj_z_cam[proj_valid]

    proj_mask = rasterize_points_to_mask(uv, H, W, dilation=dilation)

    pred_depth_map = np.full((H, W), np.inf, dtype=np.float32)
    for p, z in zip(uv, zz):
        u = int(round(float(p[0])))
        v = int(round(float(p[1])))
        if 0 <= u < W and 0 <= v < H:
            if z < pred_depth_map[v, u]:
                pred_depth_map[v, u] = z

    dense = pred_depth_map.copy()
    finite = np.isfinite(dense).astype(np.uint8)
    if finite.sum() > 0:
        val = np.where(np.isfinite(dense), dense, 0.0)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation + 1, 2 * dilation + 1))
        val = cv2.dilate(val, k, iterations=1)
        finite = cv2.dilate(finite, k, iterations=1)
        dense = np.where(finite > 0, val, np.inf)

    valid_eye = np.isfinite(eye_depth) & (eye_depth > depth_min) & (eye_depth < depth_max)
    cand = (proj_mask > 0) & valid_eye & np.isfinite(dense)

    eye_z = eye_depth[cand]
    pred_z = dense[cand]
    ok = np.abs(eye_z - pred_z) < np.maximum(depth_tol_abs, depth_tol_rel * np.abs(pred_z))

    refined_mask = np.zeros((H, W), dtype=np.uint8)
    coords = np.argwhere(cand)
    coords_ok = coords[ok]
    if len(coords_ok) > 0:
        refined_mask[coords_ok[:, 0], coords_ok[:, 1]] = 1

    pts_world, colors, _ = backproject_mask_to_world(
        depth=eye_depth,
        mask=refined_mask,
        K=eye_K,
        T_world_cam=eye_T_world_cam,
        depth_min=depth_min,
        depth_max=depth_max,
        rgb=eye_rgb,
    )
    return pts_world, colors, proj_mask, refined_mask


# ============================================================
# token
# ============================================================

def compute_token(primary_pts: Optional[np.ndarray], secondary_pts: Optional[np.ndarray]) -> Dict[str, Any]:
    def pack(pts: Optional[np.ndarray]) -> Dict[str, Any]:
        if pts is None or len(pts) == 0:
            return {"num_points": 0, "centroid": [0.0, 0.0, 0.0], "extent": [0.0, 0.0, 0.0]}
        mn = pts.min(axis=0)
        mx = pts.max(axis=0)
        c = pts.mean(axis=0)
        e = mx - mn
        return {
            "num_points": int(len(pts)),
            "centroid": c.astype(np.float32).tolist(),
            "extent": e.astype(np.float32).tolist(),
        }

    out = {"primary": pack(primary_pts)}
    if secondary_pts is not None:
        out["secondary"] = pack(secondary_pts)
        c0 = np.asarray(out["primary"]["centroid"], dtype=np.float32)
        c1 = np.asarray(out["secondary"]["centroid"], dtype=np.float32)
        delta = c1 - c0
        out["relative"] = {
            "delta_centroid": delta.tolist(),
            "distance": float(np.linalg.norm(delta)),
        }
    return out


# ============================================================
# one branch (Mo or Mp)
# ============================================================

def process_branch(
    branch_name: str,
    branch_mask: Optional[np.ndarray],
    branch_label: Optional[str],
    agent: Dict[str, Any],
    eye: Dict[str, Any],
    out_dir: Path,
    depth_min: float,
    depth_max: float,
    proj_dilation: int,
    depth_tol_abs: float,
    depth_tol_rel: float,
) -> Dict[str, Any]:
    """
    branch_name: "mo" or "mp"
    Returns dict with:
      seed_world, eye_world, fused_world, counts
    """
    if branch_mask is None:
        return {
            "label": branch_label,
            "exists": False,
            "seed_world": None,
            "eye_world": None,
            "fused_world": None,
            "seed_points": 0,
            "eye_points": 0,
            "fused_points": 0,
        }

    seed_world, seed_rgb, _ = backproject_mask_to_world(
        depth=agent["depth"],
        mask=branch_mask,
        K=agent["K"],
        T_world_cam=agent["T_world_cam"],
        depth_min=depth_min,
        depth_max=depth_max,
        rgb=agent["rgb"],
    )

    uv_eye, z_eye, valid_eye = project_world_to_image(
        seed_world, eye["K"], eye["T_world_cam"], eye["H"], eye["W"]
    )

    eye_world, eye_rgb, _, eye_refined_mask = refine_eye_points_from_projection(
        eye_depth=eye["depth"],
        eye_rgb=eye["rgb"],
        eye_K=eye["K"],
        eye_T_world_cam=eye["T_world_cam"],
        proj_uv=uv_eye,
        proj_z_cam=z_eye,
        proj_valid=valid_eye,
        dilation=proj_dilation,
        depth_tol_abs=depth_tol_abs,
        depth_tol_rel=depth_tol_rel,
        depth_min=depth_min,
        depth_max=depth_max,
    )

    fused_world = seed_world
    fused_rgb = seed_rgb
    if eye_world is not None and len(eye_world) > 0:
        fused_world = np.concatenate([seed_world, eye_world], axis=0).astype(np.float32)
        if seed_rgb is not None and eye_rgb is not None:
            fused_rgb = np.concatenate([seed_rgb, eye_rgb], axis=0).astype(np.uint8)

    save_pointcloud_ply(out_dir / f"{branch_name}_seed_world.ply", seed_world, seed_rgb)
    save_pointcloud_ply(out_dir / f"{branch_name}_eye_refined_world.ply", eye_world, eye_rgb)
    save_pointcloud_ply(out_dir / f"{branch_name}_fused_world.ply", fused_world, fused_rgb)

    return {
        "label": branch_label,
        "exists": True,
        "seed_world": seed_world,
        "eye_world": eye_world,
        "fused_world": fused_world,
        "seed_points": int(len(seed_world)),
        "eye_points": int(len(eye_world)),
        "fused_points": int(len(fused_world)),
    }


# ============================================================
# one subtask demo
# ============================================================

def run_one_subtask_demo(
    task_dir: Path,
    subtask_id: int,
    main_render_name: str,
    eye_render_name: str,
    out_dir: Path,
    depth_min: float,
    depth_max: float,
    proj_dilation: int,
    depth_tol_abs: float,
    depth_tol_rel: float,
) -> Dict[str, Any]:
    ensure_dir(out_dir)

    agent_dir = task_dir / main_render_name
    eye_dir = task_dir / eye_render_name

    if not agent_dir.exists():
        raise FileNotFoundError(f"Missing main render dir: {agent_dir}")
    if not eye_dir.exists():
        raise FileNotFoundError(f"Missing eye render dir: {eye_dir}")

    agent = load_camera_bundle(agent_dir)
    eye = load_camera_bundle(eye_dir)

    prompt = load_subtask_prompt_assets(task_dir, subtask_id, agent["H"], agent["W"])
    mo = prompt["mo_mask"]
    mp = prompt["mp_mask"]

    if mo is None and mp is None:
        raise RuntimeError(f"Subtask {subtask_id}: both Mo and Mp are missing; nothing to demo.")

    # 00 input prompt visualization
    vis0 = agent["rgb"].copy()
    if mo is not None:
        vis0 = overlay_mask(vis0, mo, color=(0, 255, 0), alpha=0.38)
    if mp is not None:
        vis0 = overlay_mask(vis0, mp, color=(255, 0, 0), alpha=0.28)
    text = f"subtask {subtask_id}: Mo={prompt['object']} | Mp={prompt['target']} | rel={prompt['relation']}"
    cv2.putText(vis0, text[:120], (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(str(out_dir / "00_input_agent_prompt.png"), vis0)

    # Mo branch
    mo_res = process_branch(
        branch_name="mo",
        branch_mask=mo,
        branch_label=prompt["object"],
        agent=agent,
        eye=eye,
        out_dir=out_dir,
        depth_min=depth_min,
        depth_max=depth_max,
        proj_dilation=proj_dilation,
        depth_tol_abs=depth_tol_abs,
        depth_tol_rel=depth_tol_rel,
    )

    # Mp branch
    mp_res = process_branch(
        branch_name="mp",
        branch_mask=mp,
        branch_label=prompt["target"],
        agent=agent,
        eye=eye,
        out_dir=out_dir,
        depth_min=depth_min,
        depth_max=depth_max,
        proj_dilation=proj_dilation,
        depth_tol_abs=depth_tol_abs,
        depth_tol_rel=depth_tol_rel,
    )

    # 01 seed scatter
    save_scatter(
        out_dir / "01_seed_world_scatter.png",
        mo_res["seed_world"],
        mp_res["seed_world"],
        "Step1: world seeds",
        "Mo_seed", "Mp_seed"
    )

    # 02 eye projection
    vis2 = eye["rgb"].copy()
    if mo_res["seed_world"] is not None:
        uv, _, valid = project_world_to_image(mo_res["seed_world"], eye["K"], eye["T_world_cam"], eye["H"], eye["W"])
        vis2 = overlay_points(vis2, uv[valid], color=(0, 255, 255), radius=1)
        vis2 = overlay_mask(vis2, rasterize_points_to_mask(uv[valid], eye["H"], eye["W"], dilation=proj_dilation), color=(0, 255, 255), alpha=0.18)
    if mp_res["seed_world"] is not None:
        uv, _, valid = project_world_to_image(mp_res["seed_world"], eye["K"], eye["T_world_cam"], eye["H"], eye["W"])
        vis2 = overlay_points(vis2, uv[valid], color=(255, 0, 255), radius=1)
        vis2 = overlay_mask(vis2, rasterize_points_to_mask(uv[valid], eye["H"], eye["W"], dilation=proj_dilation), color=(255, 0, 255), alpha=0.18)
    cv2.imwrite(str(out_dir / "02_eye_projection.png"), vis2)

    # 03 eye refine
    vis3 = eye["rgb"].copy()
    if mo_res["eye_world"] is not None and len(mo_res["eye_world"]) > 0:
        uv, _, valid = project_world_to_image(mo_res["eye_world"], eye["K"], eye["T_world_cam"], eye["H"], eye["W"])
        vis3 = overlay_mask(vis3, rasterize_points_to_mask(uv[valid], eye["H"], eye["W"], dilation=2), color=(0, 255, 0), alpha=0.42)
    if mp_res["eye_world"] is not None and len(mp_res["eye_world"]) > 0:
        uv, _, valid = project_world_to_image(mp_res["eye_world"], eye["K"], eye["T_world_cam"], eye["H"], eye["W"])
        vis3 = overlay_mask(vis3, rasterize_points_to_mask(uv[valid], eye["H"], eye["W"], dilation=2), color=(255, 0, 0), alpha=0.32)
    cv2.imwrite(str(out_dir / "03_eye_refine.png"), vis3)

    # 04 fused scatter
    primary_for_token = mo_res["fused_world"] if mo_res["fused_world"] is not None else mp_res["fused_world"]
    secondary_for_token = mp_res["fused_world"] if mo_res["fused_world"] is not None else None

    # Save one combined fused cloud if both exist
    if mo_res["fused_world"] is not None and mp_res["fused_world"] is not None:
        combined = np.concatenate([mo_res["fused_world"], mp_res["fused_world"]], axis=0).astype(np.float32)
        save_pointcloud_ply(out_dir / "04_fused_world.ply", combined, None)
    elif primary_for_token is not None:
        save_pointcloud_ply(out_dir / "04_fused_world.ply", primary_for_token, None)

    save_scatter(
        out_dir / "04_fused_world_scatter.png",
        mo_res["fused_world"],
        mp_res["fused_world"],
        "Step4: fused world points",
        "Mo_fused", "Mp_fused"
    )

    token = compute_token(primary_for_token, secondary_for_token)
    save_json(out_dir / "04_geom_token.json", token)

    summary = {
        "task_dir": str(task_dir),
        "subtask_id": subtask_id,
        "task_text": prompt["task_text"],
        "task_name_raw": prompt["task_name_raw"],
        "suite": prompt["suite"],
        "object": prompt["object"],
        "target": prompt["target"],
        "relation": prompt["relation"],
        "mo_exists": mo_res["exists"],
        "mp_exists": mp_res["exists"],
        "mo_seed_points": mo_res["seed_points"],
        "mo_eye_points": mo_res["eye_points"],
        "mo_fused_points": mo_res["fused_points"],
        "mp_seed_points": mp_res["seed_points"],
        "mp_eye_points": mp_res["eye_points"],
        "mp_fused_points": mp_res["fused_points"],
        "main_render_name": main_render_name,
        "eye_render_name": eye_render_name,
    }
    save_json(out_dir / "demo_summary.json", summary)

    return {
        "ok": True,
        **summary,
    }


# ============================================================
# batch
# ============================================================

def run_batch(
    base_root: Path,
    suites: List[str],
    main_render_name: str,
    eye_render_name: str,
    out_root: Path,
    depth_min: float,
    depth_max: float,
    proj_dilation: int,
    depth_tol_abs: float,
    depth_tol_rel: float,
) -> None:
    ensure_dir(out_root)
    task_dirs = find_task_dirs(base_root, suites)
    print(f"[INFO] found {len(task_dirs)} task dirs")

    summary_rows: List[Dict[str, Any]] = []
    failures: List[Dict[str, Any]] = []

    for tidx, task_dir in enumerate(task_dirs, 1):
        print(f"[{tidx}/{len(task_dirs)}] task_dir={task_dir}")
        report_path = task_dir / "subtask_init" / "all_subtasks_report.json"
        if not report_path.exists():
            failures.append({
                "task_dir": str(task_dir),
                "subtask_id": None,
                "error": "missing all_subtasks_report.json",
            })
            continue

        try:
            all_report = load_json(report_path)
            subtasks = all_report.get("subtasks", [])
        except Exception as e:
            failures.append({
                "task_dir": str(task_dir),
                "subtask_id": None,
                "error": f"failed to read all_subtasks_report.json: {repr(e)}",
            })
            continue

        for sid in range(len(subtasks)):
            out_dir = out_root / task_dir.parent.name / task_dir.name / f"subtask_{sid:02d}"
            try:
                row = run_one_subtask_demo(
                    task_dir=task_dir,
                    subtask_id=sid,
                    main_render_name=main_render_name,
                    eye_render_name=eye_render_name,
                    out_dir=out_dir,
                    depth_min=depth_min,
                    depth_max=depth_max,
                    proj_dilation=proj_dilation,
                    depth_tol_abs=depth_tol_abs,
                    depth_tol_rel=depth_tol_rel,
                )
                summary_rows.append(row)
                print(f"    [OK] subtask_{sid:02d}")
            except Exception as e:
                failures.append({
                    "task_dir": str(task_dir),
                    "subtask_id": sid,
                    "error": repr(e),
                })
                print(f"    [FAIL] subtask_{sid:02d}: {repr(e)}")

    save_json(out_root / "batch_summary.json", {
        "num_tasks": len(task_dirs),
        "num_subtasks_ok": len(summary_rows),
        "num_failures": len(failures),
        "rows": summary_rows,
        "failures": failures,
    })

    print(f"[DONE] batch finished. ok={len(summary_rows)} fail={len(failures)}")
    print(f"[DONE] outputs at: {out_root}")


# ============================================================
# cli
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser("Batch simplified object-centric 3D demo for all 40 tasks")
    ap.add_argument(
        "--base-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40",
        help="render_all_40 root in projects workspace",
    )
    ap.add_argument(
        "--suites",
        type=str,
        default="libero_goal,libero_object,libero_spatial,libero_10",
    )
    ap.add_argument("--main-render-name", type=str, default="render_info")
    ap.add_argument("--eye-render-name", type=str, default="render_info_robot0_eye_in_hand")
    ap.add_argument(
        "--out-root",
        type=str,
        required=True,
        help="all task/subtask demo outputs go here",
    )
    ap.add_argument("--depth-min", type=float, default=1e-6)
    ap.add_argument("--depth-max", type=float, default=10.0)
    ap.add_argument("--proj-dilation", type=int, default=6)
    ap.add_argument("--depth-tol-abs", type=float, default=0.06)
    ap.add_argument("--depth-tol-rel", type=float, default=0.10)
    return ap.parse_args()


def main():
    args = parse_args()
    suites = [x.strip() for x in args.suites.split(",") if x.strip()]

    run_batch(
        base_root=Path(args.base_root),
        suites=suites,
        main_render_name=args.main_render_name,
        eye_render_name=args.eye_render_name,
        out_root=Path(args.out_root),
        depth_min=args.depth_min,
        depth_max=args.depth_max,
        proj_dilation=args.proj_dilation,
        depth_tol_abs=args.depth_tol_abs,
        depth_tol_rel=args.depth_tol_rel,
    )


if __name__ == "__main__":
    main()


# python /home/wcheng31/lerobot/cwz/demo_objectcentric_multiview_token_v3.py \
#   --base-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/demo_objectcentric_all40
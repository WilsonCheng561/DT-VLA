#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
calibrate_da3_depth_multiview.py

Multi-view DA3 depth calibration for LIBERO MuJoCo render outputs.

Supported render folders:
  - agentview            -> render_info/
  - robot0_eye_in_hand   -> render_info_robot0_eye_in_hand/
  - frontview            -> render_info_frontview/

Each render folder is expected to contain:
  - rgb.png
  - depth.npy
  - <da3_subdir>/da3_depth_raw.npy

Calibration hierarchy:
  1) global
  2) per_camera
  3) per_suite_camera
  4) per_task_camera

Calibration methods:
  - scale
  - affine
  - robust_affine      (Huber IRLS)
  - poly2              (quadratic)
  - piecewise_quantile (quantile-based piecewise linear)

Outputs:
  - calibrated depth npy
  - comparison png
  - calibration_summary.csv
  - calibration_coeffs.json

Author: ChatGPT customized for Wenzheng Cheng
"""

from __future__ import annotations

import os
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np


# ============================================================
# basic utils
# ============================================================

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path: str | Path, obj: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_csv(path: str | Path, rows: List[Dict]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    if len(rows) == 0:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - gt) ** 2)))


def mae(pred: np.ndarray, gt: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - gt)))


def abs_rel(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.mean(np.abs(pred - gt) / np.maximum(np.abs(gt), eps)))


def delta1(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    pred = np.maximum(pred, eps)
    gt = np.maximum(gt, eps)
    ratio = np.maximum(pred / gt, gt / pred)
    return float(np.mean(ratio < 1.25))


def normalize_for_viz(depth: np.ndarray,
                      valid_mask: Optional[np.ndarray] = None,
                      p_lo: float = 2.0,
                      p_hi: float = 98.0) -> np.ndarray:
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d)
    if valid_mask is not None:
        valid &= valid_mask.astype(bool)

    out = np.zeros_like(d, dtype=np.float32)
    if valid.sum() == 0:
        return out

    vals = d[valid]
    lo = np.percentile(vals, p_lo)
    hi = np.percentile(vals, p_hi)
    if hi - lo < 1e-6:
        out[valid] = 0.5
        return out

    out = (d - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~valid] = 0.0
    return out


def depth_to_color(depth: np.ndarray,
                   valid_mask: Optional[np.ndarray] = None,
                   p_lo: float = 2.0,
                   p_hi: float = 98.0) -> np.ndarray:
    norm = normalize_for_viz(depth, valid_mask=valid_mask, p_lo=p_lo, p_hi=p_hi)
    img8 = (norm * 255.0).astype(np.uint8)
    color = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    if valid_mask is not None:
        bad = ~valid_mask.astype(bool)
        color[bad] = 0
    return color


def put_text(img: np.ndarray, text: str, xy=(10, 28)) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, text, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def hstack_with_pad(imgs: List[np.ndarray], pad: int = 8) -> np.ndarray:
    h = max(im.shape[0] for im in imgs)
    resized = []
    for im in imgs:
        if im.shape[0] != h:
            new_w = int(round(im.shape[1] * h / im.shape[0]))
            im = cv2.resize(im, (new_w, h), interpolation=cv2.INTER_LINEAR)
        resized.append(im)

    pieces = []
    for i, im in enumerate(resized):
        pieces.append(im)
        if i < len(resized) - 1:
            pieces.append(np.full((h, pad, 3), 20, dtype=np.uint8))
    return np.concatenate(pieces, axis=1)


# ============================================================
# folder mapping
# ============================================================

def camera_to_render_folder(camera_name: str) -> str:
    if camera_name == "agentview":
        return "render_info"
    return f"render_info_{camera_name}"


# ============================================================
# masks / discovery
# ============================================================

def build_valid_mask(depth_gt: np.ndarray, depth_min: float, depth_max: float) -> np.ndarray:
    valid = np.isfinite(depth_gt)
    valid &= (depth_gt > depth_min)
    if depth_max is not None and depth_max > 0:
        valid &= (depth_gt < depth_max)
    return valid


def find_tasks(
    roots: List[Path],
    cameras: List[str],
    da3_subdir: str,
) -> List[Dict]:
    tasks = []

    for root in roots:
        suite = root.name
        task_dirs = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith("task_")])

        for task_dir in task_dirs:
            for camera_name in cameras:
                render_folder_name = camera_to_render_folder(camera_name)
                render_info_dir = task_dir / render_folder_name

                depth_gt_path = render_info_dir / "depth.npy"
                rgb_path = render_info_dir / "rgb.png"
                da3_raw_path = render_info_dir / da3_subdir / "da3_depth_raw.npy"

                if not render_info_dir.exists():
                    continue
                if not depth_gt_path.exists():
                    continue
                if not rgb_path.exists():
                    continue
                if not da3_raw_path.exists():
                    continue

                tasks.append({
                    "suite": suite,
                    "task_dir": task_dir.name,
                    "camera": camera_name,
                    "render_info_dir": render_info_dir,
                    "rgb_path": rgb_path,
                    "depth_gt_path": depth_gt_path,
                    "da3_raw_path": da3_raw_path,
                })

    return tasks


# ============================================================
# fit methods
# ============================================================

def fit_scale(x: np.ndarray, y: np.ndarray) -> Dict:
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)
    denom = float(np.dot(x, x))
    if denom < 1e-12:
        s = 1.0
    else:
        s = float(np.dot(x, y) / denom)
    return {"type": "scale", "s": s}


def apply_scale(params: Dict, x: np.ndarray) -> np.ndarray:
    return (params["s"] * x).astype(np.float32)


def fit_affine(x: np.ndarray, y: np.ndarray) -> Dict:
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)
    A = np.stack([x, np.ones_like(x)], axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    a = float(sol[0])
    b = float(sol[1])
    return {"type": "affine", "a": a, "b": b}


def apply_affine(params: Dict, x: np.ndarray) -> np.ndarray:
    return (params["a"] * x + params["b"]).astype(np.float32)


def fit_robust_affine(x: np.ndarray, y: np.ndarray,
                      delta: float = 0.1,
                      max_iter: int = 20,
                      eps: float = 1e-6) -> Dict:
    """
    Huber IRLS for robust affine fitting.
    """
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)

    # init with least-squares affine
    base = fit_affine(x, y)
    a = base["a"]
    b = base["b"]

    X = np.stack([x, np.ones_like(x)], axis=1)

    for _ in range(max_iter):
        r = a * x + b - y
        abs_r = np.abs(r)

        w = np.ones_like(r)
        big = abs_r > delta
        w[big] = delta / np.maximum(abs_r[big], eps)

        W = w[:, None]
        Xw = X * W
        yw = y * w

        sol, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
        new_a = float(sol[0])
        new_b = float(sol[1])

        if abs(new_a - a) < 1e-8 and abs(new_b - b) < 1e-8:
            a, b = new_a, new_b
            break

        a, b = new_a, new_b

    return {"type": "robust_affine", "a": a, "b": b, "delta": delta}


def apply_robust_affine(params: Dict, x: np.ndarray) -> np.ndarray:
    return (params["a"] * x + params["b"]).astype(np.float32)


def fit_poly2(x: np.ndarray, y: np.ndarray, ridge: float = 1e-6) -> Dict:
    """
    y ~= c0 + c1*x + c2*x^2
    """
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)

    Phi = np.stack([np.ones_like(x), x, x**2], axis=1)
    A = Phi.T @ Phi + ridge * np.eye(3)
    b = Phi.T @ y
    c = np.linalg.solve(A, b)

    return {
        "type": "poly2",
        "c0": float(c[0]),
        "c1": float(c[1]),
        "c2": float(c[2]),
        "ridge": ridge,
    }


def apply_poly2(params: Dict, x: np.ndarray) -> np.ndarray:
    return (params["c0"] + params["c1"] * x + params["c2"] * (x ** 2)).astype(np.float32)


def fit_piecewise_quantile(x: np.ndarray, y: np.ndarray, n_bins: int = 16) -> Dict:
    """
    More flexible calibration:
    build monotonic piecewise-linear mapping from DA3 depth quantiles to GT depth quantiles.
    """
    x = x.reshape(-1).astype(np.float64)
    y = y.reshape(-1).astype(np.float64)

    qs = np.linspace(0.0, 1.0, n_bins)
    xq = np.quantile(x, qs)
    yq = np.quantile(y, qs)

    # enforce monotonicity softly
    yq_sorted = np.maximum.accumulate(yq)

    return {
        "type": "piecewise_quantile",
        "xq": xq.tolist(),
        "yq": yq_sorted.tolist(),
        "n_bins": int(n_bins),
    }


def apply_piecewise_quantile(params: Dict, x: np.ndarray) -> np.ndarray:
    xq = np.asarray(params["xq"], dtype=np.float64)
    yq = np.asarray(params["yq"], dtype=np.float64)
    out = np.interp(x.astype(np.float64), xq, yq, left=yq[0], right=yq[-1])
    return out.astype(np.float32)


def fit_model(x: np.ndarray, y: np.ndarray, method: str) -> Dict:
    if method == "scale":
        return fit_scale(x, y)
    elif method == "affine":
        return fit_affine(x, y)
    elif method == "robust_affine":
        return fit_robust_affine(x, y)
    elif method == "poly2":
        return fit_poly2(x, y)
    elif method == "piecewise_quantile":
        return fit_piecewise_quantile(x, y)
    else:
        raise ValueError(f"Unknown method: {method}")


def apply_model(params: Dict, x: np.ndarray) -> np.ndarray:
    t = params["type"]
    if t == "scale":
        return apply_scale(params, x)
    elif t == "affine":
        return apply_affine(params, x)
    elif t == "robust_affine":
        return apply_robust_affine(params, x)
    elif t == "poly2":
        return apply_poly2(params, x)
    elif t == "piecewise_quantile":
        return apply_piecewise_quantile(params, x)
    else:
        raise ValueError(f"Unknown params type: {t}")


# ============================================================
# group fitting
# ============================================================

def collect_pixels_for_fit(tasks: List[Dict],
                           depth_min: float,
                           depth_max: float) -> Tuple[np.ndarray, np.ndarray]:
    xs = []
    ys = []

    for t in tasks:
        gt = np.load(str(t["depth_gt_path"])).astype(np.float32)
        raw = np.load(str(t["da3_raw_path"])).astype(np.float32)
        valid = build_valid_mask(gt, depth_min, depth_max) & np.isfinite(raw)
        if valid.sum() == 0:
            continue
        xs.append(raw[valid].reshape(-1))
        ys.append(gt[valid].reshape(-1))

    if len(xs) == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def fit_group(tasks: List[Dict], method: str, depth_min: float, depth_max: float) -> Dict:
    x, y = collect_pixels_for_fit(tasks, depth_min, depth_max)
    if x.size == 0:
        if method == "scale":
            return {"type": "scale", "s": 1.0, "num_pixels": 0}
        return {"type": method, "fallback_identity": True, "num_pixels": 0}

    params = fit_model(x, y, method)
    params["num_pixels"] = int(x.size)
    return params


def fit_all_levels(tasks: List[Dict], method: str, depth_min: float, depth_max: float) -> Dict:
    levels = {}

    levels["global"] = fit_group(tasks, method, depth_min, depth_max)

    cams = sorted(set(t["camera"] for t in tasks))
    levels["per_camera"] = {}
    for cam in cams:
        subset = [t for t in tasks if t["camera"] == cam]
        levels["per_camera"][cam] = fit_group(subset, method, depth_min, depth_max)

    suite_cam_keys = sorted(set((t["suite"], t["camera"]) for t in tasks))
    levels["per_suite_camera"] = {}
    for suite, cam in suite_cam_keys:
        subset = [t for t in tasks if t["suite"] == suite and t["camera"] == cam]
        levels["per_suite_camera"][f"{suite}::{cam}"] = fit_group(subset, method, depth_min, depth_max)

    levels["per_task_camera"] = {}
    for t in tasks:
        key = f"{t['suite']}::{t['task_dir']}::{t['camera']}"
        subset = [tt for tt in tasks if tt["suite"] == t["suite"] and tt["task_dir"] == t["task_dir"] and tt["camera"] == t["camera"]]
        levels["per_task_camera"][key] = fit_group(subset, method, depth_min, depth_max)

    return levels


# ============================================================
# metrics / viz
# ============================================================

def compute_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> Dict[str, float]:
    x = pred[valid]
    y = gt[valid]
    return {
        "rmse": rmse(x, y),
        "mae": mae(x, y),
        "abs_rel": abs_rel(x, y),
        "delta1": delta1(x, y),
        "valid_pixels": int(valid.sum()),
    }


def save_compare(rgb_path: Path,
                 raw: np.ndarray,
                 corrected: np.ndarray,
                 gt: np.ndarray,
                 valid: np.ndarray,
                 out_png: Path,
                 title_mid: str) -> None:
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if rgb is None:
        raise RuntimeError(f"Failed to read RGB: {rgb_path}")

    raw_vis = depth_to_color(raw, valid_mask=valid)
    cor_vis = depth_to_color(corrected, valid_mask=valid)
    gt_vis = depth_to_color(gt, valid_mask=valid)

    row = hstack_with_pad([
        put_text(rgb, "RGB"),
        put_text(raw_vis, "DA3 raw"),
        put_text(cor_vis, title_mid),
        put_text(gt_vis, "ENV depth"),
    ])
    ensure_dir(out_png.parent)
    cv2.imwrite(str(out_png), row)


# ============================================================
# apply calibration + save
# ============================================================

def get_level_key(task: Dict, level_name: str) -> str:
    if level_name == "global":
        return "global"
    elif level_name == "per_camera":
        return task["camera"]
    elif level_name == "per_suite_camera":
        return f"{task['suite']}::{task['camera']}"
    elif level_name == "per_task_camera":
        return f"{task['suite']}::{task['task_dir']}::{task['camera']}"
    else:
        raise ValueError(f"Unknown level_name: {level_name}")


def get_params_for_task(coeffs: Dict, task: Dict, level_name: str) -> Dict:
    if level_name == "global":
        return coeffs["global"]
    return coeffs[level_name][get_level_key(task, level_name)]


def apply_and_save(tasks: List[Dict],
                   coeffs: Dict,
                   method: str,
                   levels_to_apply: List[str],
                   out_subdir: str,
                   depth_min: float,
                   depth_max: float) -> List[Dict]:
    rows = []

    for t in tasks:
        gt = np.load(str(t["depth_gt_path"])).astype(np.float32)
        raw = np.load(str(t["da3_raw_path"])).astype(np.float32)
        valid = build_valid_mask(gt, depth_min, depth_max) & np.isfinite(raw)

        m_raw = compute_metrics(raw, gt, valid)

        out_dir = t["render_info_dir"] / out_subdir
        ensure_dir(out_dir)

        row = {
            "suite": t["suite"],
            "task_dir": t["task_dir"],
            "camera": t["camera"],
            "render_info_dir": str(t["render_info_dir"]),
            "rgb_path": str(t["rgb_path"]),
            "depth_gt_path": str(t["depth_gt_path"]),
            "da3_raw_path": str(t["da3_raw_path"]),
            "method": method,
            "raw_rmse": m_raw["rmse"],
            "raw_mae": m_raw["mae"],
            "raw_abs_rel": m_raw["abs_rel"],
            "raw_delta1": m_raw["delta1"],
            "valid_pixels": m_raw["valid_pixels"],
        }

        for level_name in levels_to_apply:
            params = get_params_for_task(coeffs, t, level_name)
            pred = apply_model(params, raw).astype(np.float32)
            m = compute_metrics(pred, gt, valid)

            np.save(str(out_dir / f"da3_depth_calibrated_{level_name}_{method}.npy"), pred)

            title = f"{level_name} | {method}"
            save_compare(
                rgb_path=t["rgb_path"],
                raw=raw,
                corrected=pred,
                gt=gt,
                valid=valid,
                out_png=out_dir / f"compare_{level_name}_{method}.png",
                title_mid=title,
            )

            row[f"{level_name}_rmse"] = m["rmse"]
            row[f"{level_name}_mae"] = m["mae"]
            row[f"{level_name}_abs_rel"] = m["abs_rel"]
            row[f"{level_name}_delta1"] = m["delta1"]

        rows.append(row)

    return rows


# ============================================================
# main
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-root",
        type=str,
        default="/home/wcheng31/lerobot/cwz/render_all_40",
        help="base folder containing libero_goal / libero_object / libero_spatial / libero_10",
    )
    parser.add_argument(
        "--suites",
        type=str,
        default="libero_goal,libero_object,libero_spatial,libero_10",
        help="comma separated suite names",
    )
    parser.add_argument(
        "--cameras",
        type=str,
        default="agentview,robot0_eye_in_hand,frontview",
        help="comma separated camera names to calibrate, e.g. agentview,robot0_eye_in_hand",
    )
    parser.add_argument(
        "--da3-subdir",
        type=str,
        default="da3_compare",
        help="subdir under each render folder where da3_depth_raw.npy lives",
    )
    parser.add_argument(
        "--out-subdir",
        type=str,
        default="da3_calibrated_mv",
        help="subdir under each render folder to save calibrated outputs",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="robust_affine",
        choices=["scale", "affine", "robust_affine", "poly2", "piecewise_quantile"],
        help="calibration method",
    )
    parser.add_argument(
        "--levels",
        type=str,
        default="global,per_camera,per_suite_camera,per_task_camera",
        help="which hierarchy levels to apply",
    )
    parser.add_argument("--depth-min", type=float, default=1e-6)
    parser.add_argument("--depth-max", type=float, default=10.0)
    parser.add_argument(
        "--summary-csv",
        type=str,
        default="/home/wcheng31/lerobot/cwz/render_all_40/calibration_summary_multiview.csv",
    )
    parser.add_argument(
        "--coeff-json",
        type=str,
        default="/home/wcheng31/lerobot/cwz/render_all_40/calibration_coeffs_multiview.json",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    suite_names = [x.strip() for x in args.suites.split(",") if x.strip()]
    camera_names = [x.strip() for x in args.cameras.split(",") if x.strip()]
    levels_to_apply = [x.strip() for x in args.levels.split(",") if x.strip()]

    roots = [Path(args.base_root) / s for s in suite_names]
    for r in roots:
        if not r.exists():
            raise FileNotFoundError(f"Suite root not found: {r}")

    tasks = find_tasks(
        roots=roots,
        cameras=camera_names,
        da3_subdir=args.da3_subdir,
    )
    print(f"[INFO] found {len(tasks)} tasks with depth.npy + da3_depth_raw.npy")
    if len(tasks) == 0:
        raise RuntimeError("No valid tasks found.")

    print(f"[INFO] fitting method={args.method}")
    coeffs = fit_all_levels(
        tasks=tasks,
        method=args.method,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
    )

    coeff_obj = {
        "method": args.method,
        "cameras": camera_names,
        "levels": coeffs,
    }
    save_json(args.coeff_json, coeff_obj)
    print(f"[INFO] coeff json saved to: {args.coeff_json}")

    print("[INFO] applying calibration and saving outputs ...")
    rows = apply_and_save(
        tasks=tasks,
        coeffs=coeffs["levels"] if "levels" in coeffs else coeffs,
        method=args.method,
        levels_to_apply=levels_to_apply,
        out_subdir=args.out_subdir,
        depth_min=args.depth_min,
        depth_max=args.depth_max,
    )

    save_csv(args.summary_csv, rows)
    print(f"[INFO] summary csv saved to: {args.summary_csv}")

    print("\n[GLOBAL]")
    print(coeffs["global"])

    print("\n[PER_CAMERA]")
    for k, v in coeffs["per_camera"].items():
        print(k, v)

    print(f"\n[DONE] processed {len(rows)} task-view pairs.")


if __name__ == "__main__":
    main()


# 先校正两个视角
# python /home/wcheng31/IPCAI2026/DepthAnythingV2/calibrate_da3_depth_multiview.py \
#   --base-root /home/wcheng31/lerobot/cwz/render_all_40 \
#   --suites libero_goal,libero_object,libero_spatial,libero_10 \
#   --cameras agentview,robot0_eye_in_hand \
#   --method robust_affine \
#   --levels global,per_camera,per_suite_camera,per_task_camera \
#   --da3-subdir da3_compare \
#   --out-subdir da3_calibrated_mv_robust \
#   --summary-csv /home/wcheng31/lerobot/cwz/render_all_40/calibration_summary_multiview_robust.csv \
#   --coeff-json /home/wcheng31/lerobot/cwz/render_all_40/calibration_coeffs_multiview_robust.json

# 更复杂一点的方法-分位点分段线性：
# python /home/wcheng31/IPCAI2026/DepthAnythingV2/calibrate_da3_depth_multiview.py \
#   --base-root /home/wcheng31/lerobot/cwz/render_all_40 \
#   --suites libero_goal,libero_object,libero_spatial,libero_10 \+
#   --cameras agentview,robot0_eye_in_hand \
#   --method piecewise_quantile \
#   --levels global,per_camera,per_suite_camera,per_task_camera \
#   --da3-subdir da3_compare \
#   --out-subdir da3_calibrated_mv_piecewise \
#   --summary-csv /home/wcheng31/lerobot/cwz/render_all_40/calibration_summary_multiview_piecewise.csv \
#   --coeff-json /home/wcheng31/lerobot/cwz/render_all_40/calibration_coeffs_multiview_piecewise.json

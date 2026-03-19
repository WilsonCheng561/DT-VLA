#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
run_DA3_from_render.py

Batch-compare Depth Anything 3 (DA3) predictions against MuJoCo / LIBERO render depth.

Designed for folders like:
  /home/wcheng31/lerobot/cwz/render_all_40/libero_10/
    task_xx_xxx/render_info/
      rgb.png
      depth.npy

Main functions:
1) Recursively find render_info folders under --root
2) Load rgb.png + depth.npy
3) Run DA3 on rgb using embedded local DA3 wrapper API
4) Compare DA3 raw depth against env depth
5) Fit:
   - scale-only: gt ≈ s * pred
   - affine:     gt ≈ a * pred + b
6) Save side-by-side visualizations + npy outputs + per-task json
7) Save one summary CSV for the whole run
"""

from __future__ import annotations

import os
import sys
import csv
import json
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
import torch


# ============================================================
# Shim for MoviePy 2.x (for DA3 optional imports)
# ============================================================
try:
    import moviepy
    if "moviepy.editor" not in sys.modules:
        sys.modules["moviepy.editor"] = moviepy
        if not hasattr(moviepy, "editor"):
            moviepy.editor = moviepy
except Exception:
    pass


# ============================================================
# DA3 wrapper (embedded)
# ============================================================

def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _resize_keep_aspect_to_min_side(image_bgr: np.ndarray, input_size: int, multiple: int = 14):
    """
    Resize so that min(H,W) -> input_size, keep aspect ratio,
    and make both sides divisible by `multiple`.
    Returns resized image and (orig_h, orig_w).
    """
    h, w = image_bgr.shape[:2]
    if input_size is None or int(input_size) <= 0:
        return image_bgr, (h, w)

    input_size = int(input_size)
    scale = input_size / min(h, w)
    new_w = int(w * scale)
    new_h = int(h * scale)

    new_w = max(multiple, (new_w // multiple) * multiple)
    new_h = max(multiple, (new_h // multiple) * multiple)

    if new_w == w and new_h == h:
        return image_bgr, (h, w)

    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return resized, (h, w)


def load_depth_anything_model(encoder='vitl', device='cuda'):
    """
    Load Depth Anything 3 model.

    Mapping:
      - vits -> depth-anything/DA3-SMALL
      - vitb -> depth-anything/DA3-BASE
      - vitl -> depth-anything/DA3MONO-LARGE
      - vitg -> depth-anything/DA3-GIANT-1.1
    You may also pass a HF repo id or a local path via `encoder`.
    """
    try:
        from depth_anything_3.api import DepthAnything3
    except Exception as e:
        print("❌ Cannot import depth_anything_3. Did you install Depth-Anything-3 correctly?")
        print("   Suggested install: pip install -e .  (from DA3 repo root)")
        raise e

    if isinstance(encoder, str) and os.path.exists(encoder):
        model_id = encoder
    else:
        encoder = str(encoder).lower()
        mapping = {
            "vits": "depth-anything/DA3-SMALL",
            "vitb": "depth-anything/DA3-BASE",
            "vitl": "depth-anything/DA3MONO-LARGE",
            "vitg": "depth-anything/DA3-GIANT-1.1",
        }
        model_id = mapping.get(encoder, encoder)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[Model] Loading DepthAnything3 from: {model_id}")
    print(f"[Device] Using {dev}")

    model = DepthAnything3.from_pretrained(model_id)
    model = model.to(device=dev)
    model.eval()
    return model


def infer_depth(model, image, input_size=518, device='cuda'):
    """
    Infer one depth map from one BGR image.

    Returns
    -------
    depth_raw : np.ndarray, shape (H, W), float32
        Depth map resized back to original image size.
    """
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"[infer_depth] Expect BGR image HxWx3, got {None if image is None else image.shape}")

    img_rs, (orig_h, orig_w) = _resize_keep_aspect_to_min_side(image, input_size=input_size, multiple=14)
    img_rgb = cv2.cvtColor(img_rs, cv2.COLOR_BGR2RGB)

    with torch.no_grad():
        pred = model.inference([img_rgb])

    depth = getattr(pred, "depth", None)
    if depth is None:
        try:
            depth = pred["depth"]
        except Exception:
            raise RuntimeError("[infer_depth] Cannot find `depth` in DA3 prediction output.")

    depth0 = _to_numpy(depth)[0].astype(np.float32)
    depth0 = cv2.resize(depth0, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC)
    return depth0.astype(np.float32)


@torch.inference_mode()
def depth_anything_infer_one(
    model,
    image_bgr: np.ndarray,
    input_size: int = 518,
    device: str = "cuda",
    normalize: bool = True,
):
    depth = infer_depth(model, image_bgr, input_size=input_size, device=device)

    if not normalize:
        return depth

    dmin = float(depth.min())
    dmax = float(depth.max())
    if dmax - dmin < 1e-6:
        depth_norm = np.zeros_like(depth, dtype=np.float32)
    else:
        depth_norm = (depth - dmin) / (dmax - dmin)

    return depth_norm.astype(np.float32), depth.astype(np.float32)


@torch.inference_mode()
def depth_anything_global_token_one(
    model,
    image_bgr: np.ndarray,
    input_size: int = 518,
    device: str = "cuda",
    pool: str = "hist",
    num_bins: int = 256,
) -> np.ndarray:
    depth_norm, _ = depth_anything_infer_one(
        model=model,
        image_bgr=image_bgr,
        input_size=input_size,
        device=device,
        normalize=True,
    )

    depth_norm = depth_norm.astype(np.float32)

    if pool == "mean":
        token = np.array([float(depth_norm.mean())], dtype=np.float32)
    elif pool == "meanstd":
        token = np.array([float(depth_norm.mean()), float(depth_norm.std())], dtype=np.float32)
    elif pool == "hist":
        hist, _ = np.histogram(depth_norm, bins=num_bins, range=(0.0, 1.0))
        hist = hist.astype(np.float32)
        s = hist.sum()
        if s > 0:
            hist /= s
        token = hist
    else:
        raise ValueError(f"[depth_anything_global_token_one] Unknown pool='{pool}'")

    return token.astype(np.float32)


# ============================================================
# Basic helpers
# ============================================================

def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(path: str | Path, obj: Dict) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def save_npy(path: str | Path, arr: np.ndarray) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    np.save(str(path), arr)


def normalize_for_viz(depth: np.ndarray, mask: Optional[np.ndarray] = None,
                      clip_percentiles: Tuple[float, float] = (2.0, 98.0)) -> np.ndarray:
    """
    Normalize depth to [0,1] for visualization only.
    """
    d = np.asarray(depth, dtype=np.float32)
    valid = np.isfinite(d)
    if mask is not None:
        valid &= mask.astype(bool)

    if valid.sum() == 0:
        return np.zeros_like(d, dtype=np.float32)

    vals = d[valid]
    lo = np.percentile(vals, clip_percentiles[0])
    hi = np.percentile(vals, clip_percentiles[1])

    if hi - lo < 1e-6:
        out = np.zeros_like(d, dtype=np.float32)
        out[valid] = 0.5
        return out

    out = (d - lo) / (hi - lo)
    out = np.clip(out, 0.0, 1.0)
    out[~valid] = 0.0
    return out.astype(np.float32)


def depth_to_colormap(depth: np.ndarray, mask: Optional[np.ndarray] = None,
                      clip_percentiles: Tuple[float, float] = (2.0, 98.0),
                      invert: bool = False) -> np.ndarray:
    norm = normalize_for_viz(depth, mask=mask, clip_percentiles=clip_percentiles)
    if invert:
        norm = 1.0 - norm
    img8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(img8, cv2.COLORMAP_TURBO)
    if mask is not None:
        bad = ~mask.astype(bool)
        color[bad] = 0
    return color


def put_text(img: np.ndarray, text: str, y: int = 28) -> np.ndarray:
    out = img.copy()
    cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def hstack_images(imgs: List[np.ndarray], pad: int = 8, pad_color: Tuple[int, int, int] = (20, 20, 20)) -> np.ndarray:
    h = max(im.shape[0] for im in imgs)
    padded = []
    for im in imgs:
        if im.shape[0] != h:
            scale = h / im.shape[0]
            w_new = int(round(im.shape[1] * scale))
            im = cv2.resize(im, (w_new, h), interpolation=cv2.INTER_LINEAR)
        padded.append(im)

    pieces = []
    for i, im in enumerate(padded):
        pieces.append(im)
        if i != len(padded) - 1:
            pieces.append(np.full((h, pad, 3), pad_color, dtype=np.uint8))
    return np.concatenate(pieces, axis=1)


def load_bgr(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return img


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


def mae(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean(np.abs(a - b)))


def abs_rel(pred: np.ndarray, gt: np.ndarray, eps: float = 1e-6) -> float:
    denom = np.maximum(np.abs(gt), eps)
    return float(np.mean(np.abs(pred - gt) / denom))


def delta_accuracy(pred: np.ndarray, gt: np.ndarray, thresh: float = 1.25, eps: float = 1e-6) -> float:
    pred = np.maximum(pred, eps)
    gt = np.maximum(gt, eps)
    ratio = np.maximum(pred / gt, gt / pred)
    return float(np.mean(ratio < thresh))


# ============================================================
# Fitting
# ============================================================

def fit_scale_only(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Solve min_s ||s * pred - gt||^2
    """
    x = pred.reshape(-1).astype(np.float64)
    y = gt.reshape(-1).astype(np.float64)

    denom = float(np.dot(x, x))
    if denom < 1e-12:
        return 1.0
    s = float(np.dot(x, y) / denom)
    return s


def fit_affine(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """
    Solve min_{a,b} ||a * pred + b - gt||^2
    """
    x = pred.reshape(-1).astype(np.float64)
    y = gt.reshape(-1).astype(np.float64)

    A = np.stack([x, np.ones_like(x)], axis=1)
    sol, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    return a, b


# ============================================================
# Dataset scanning
# ============================================================

def find_render_info_dirs(root: Path, folder_names: List[str]) -> List[Path]:
    out = []
    for folder_name in folder_names:
        for p in root.rglob(folder_name):
            if not p.is_dir():
                continue
            rgb = p / "rgb.png"
            depth = p / "depth.npy"
            if rgb.exists() and depth.exists():
                out.append(p)
    out = sorted(set(out))
    return out

def build_valid_mask(depth_gt: np.ndarray, depth_min: float, depth_max: float) -> np.ndarray:
    mask = np.isfinite(depth_gt)
    mask &= (depth_gt > depth_min)
    if depth_max is not None and depth_max > 0:
        mask &= (depth_gt < depth_max)
    return mask


# ============================================================
# One render_info
# ============================================================

def process_one_render_info(
    render_info_dir: Path,
    da3_model,
    input_size: int,
    device: str,
    out_subdir: str,
    depth_min: float,
    depth_max: float,
    clip_percentiles: Tuple[float, float],
) -> Dict[str, object]:
    rgb_path = render_info_dir / "rgb.png"
    gt_path = render_info_dir / "depth.npy"

    rgb_bgr = load_bgr(rgb_path)
    depth_gt = np.load(str(gt_path)).astype(np.float32)

    if depth_gt.shape[:2] != rgb_bgr.shape[:2]:
        raise RuntimeError(
            f"Shape mismatch in {render_info_dir}: rgb={rgb_bgr.shape[:2]} depth={depth_gt.shape[:2]}"
        )

    valid = build_valid_mask(depth_gt, depth_min=depth_min, depth_max=depth_max)

    depth_da3_raw = infer_depth(da3_model, rgb_bgr, input_size=input_size, device=device)
    depth_da3_raw = np.asarray(depth_da3_raw, dtype=np.float32)

    if depth_da3_raw.shape != depth_gt.shape:
        raise RuntimeError(
            f"DA3 output shape mismatch in {render_info_dir}: da3={depth_da3_raw.shape}, gt={depth_gt.shape}"
        )

    valid_pred = np.isfinite(depth_da3_raw)
    fit_mask = valid & valid_pred

    if fit_mask.sum() < 50:
        raise RuntimeError(f"Too few valid pixels for fitting in {render_info_dir}: {int(fit_mask.sum())}")

    gt_fit = depth_gt[fit_mask]
    pred_fit = depth_da3_raw[fit_mask]

    s = fit_scale_only(pred_fit, gt_fit)
    a, b = fit_affine(pred_fit, gt_fit)

    depth_da3_scale = (s * depth_da3_raw).astype(np.float32)
    depth_da3_affine = (a * depth_da3_raw + b).astype(np.float32)

    metrics = {
        "rmse_raw": rmse(depth_da3_raw[fit_mask], depth_gt[fit_mask]),
        "mae_raw": mae(depth_da3_raw[fit_mask], depth_gt[fit_mask]),
        "abs_rel_raw": abs_rel(depth_da3_raw[fit_mask], depth_gt[fit_mask]),
        "delta1_raw": delta_accuracy(depth_da3_raw[fit_mask], depth_gt[fit_mask], 1.25),

        "rmse_scale_only": rmse(depth_da3_scale[fit_mask], depth_gt[fit_mask]),
        "mae_scale_only": mae(depth_da3_scale[fit_mask], depth_gt[fit_mask]),
        "abs_rel_scale_only": abs_rel(depth_da3_scale[fit_mask], depth_gt[fit_mask]),
        "delta1_scale_only": delta_accuracy(depth_da3_scale[fit_mask], depth_gt[fit_mask], 1.25),

        "rmse_affine": rmse(depth_da3_affine[fit_mask], depth_gt[fit_mask]),
        "mae_affine": mae(depth_da3_affine[fit_mask], depth_gt[fit_mask]),
        "abs_rel_affine": abs_rel(depth_da3_affine[fit_mask], depth_gt[fit_mask]),
        "delta1_affine": delta_accuracy(depth_da3_affine[fit_mask], depth_gt[fit_mask], 1.25),

        "scale_only_s": float(s),
        "affine_a": float(a),
        "affine_b": float(b),
        "valid_pixels": int(fit_mask.sum()),
    }

    out_dir = render_info_dir / out_subdir
    ensure_dir(out_dir)

    save_npy(out_dir / "da3_depth_raw.npy", depth_da3_raw)
    save_npy(out_dir / "da3_depth_scale_only.npy", depth_da3_scale)
    save_npy(out_dir / "da3_depth_affine.npy", depth_da3_affine)

    rgb_vis = rgb_bgr.copy()

    da3_raw_vis = depth_to_colormap(depth_da3_raw, mask=fit_mask, clip_percentiles=clip_percentiles)
    da3_scale_vis = depth_to_colormap(depth_da3_scale, mask=fit_mask, clip_percentiles=clip_percentiles)
    da3_affine_vis = depth_to_colormap(depth_da3_affine, mask=fit_mask, clip_percentiles=clip_percentiles)
    gt_vis = depth_to_colormap(depth_gt, mask=fit_mask, clip_percentiles=clip_percentiles)

    row1 = hstack_images([
        put_text(rgb_vis, "RGB"),
        put_text(da3_raw_vis, "DA3 raw"),
        put_text(gt_vis, "ENV depth (GT-like)"),
    ])
    row2 = hstack_images([
        put_text(rgb_vis, "RGB"),
        put_text(da3_scale_vis, f"DA3 scale-only  s={metrics['scale_only_s']:.4f}"),
        put_text(gt_vis, "ENV depth (GT-like)"),
    ])
    row3 = hstack_images([
        put_text(rgb_vis, "RGB"),
        put_text(da3_affine_vis, f"DA3 affine  a={metrics['affine_a']:.4f}, b={metrics['affine_b']:.4f}"),
        put_text(gt_vis, "ENV depth (GT-like)"),
    ])

    cv2.imwrite(str(out_dir / "compare_raw_norm.png"), row1)
    cv2.imwrite(str(out_dir / "compare_scale_only.png"), row2)
    cv2.imwrite(str(out_dir / "compare_affine.png"), row3)

    save_json(out_dir / "fit_summary.json", metrics)

    suite = render_info_dir.parents[1].name if len(render_info_dir.parents) >= 2 else ""
    task_name = render_info_dir.parent.name

    row = {
        "suite": suite,
        "task_dir": task_name,
        "render_info_dir": str(render_info_dir),
        "rgb_path": str(rgb_path),
        "depth_gt_path": str(gt_path),
        **metrics,
    }
    return row


# ============================================================
# CLI
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser("Run DA3 on render_info/rgb.png and compare with env depth.npy")
    ap.add_argument(
        "--root",
        type=str,
        required=True,
        help="Root directory containing LIBERO render outputs, e.g. /home/wcheng31/lerobot/cwz/render_all_40/libero_10"
    )
    ap.add_argument(
    "--render-folder-names",
    type=str,
    default="render_info,render_info_robot0_eye_in_hand,render_info_frontview",
    help="Comma-separated render folder names to search",
    )
    ap.add_argument("--encoder", type=str, default="vitl")
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--out-subdir", type=str, default="da3_compare")
    ap.add_argument("--summary-name", type=str, default="da3_env_depth_summary.csv")
    ap.add_argument("--depth-min", type=float, default=1e-6)
    ap.add_argument("--depth-max", type=float, default=10.0)
    ap.add_argument("--clip-lo", type=float, default=2.0)
    ap.add_argument("--clip-hi", type=float, default=98.0)
    ap.add_argument("--max-items", type=int, default=-1, help="For debug. -1 means all.")
    return ap.parse_args()


def main():
    args = parse_args()

    root = Path(args.root)
    if not root.exists():
        raise FileNotFoundError(f"--root does not exist: {root}")

    print(f"[INFO] root         = {root}")
    print(f"[INFO] encoder      = {args.encoder}")
    print(f"[INFO] input_size   = {args.input_size}")
    print(f"[INFO] device       = {args.device}")
    print("[INFO] loading DA3 model ...")
    da3_model = load_depth_anything_model(encoder=args.encoder, device=args.device)

    folder_names = [x.strip() for x in args.render_folder_names.split(",") if x.strip()]
    render_info_dirs = find_render_info_dirs(root, folder_names)
    if args.max_items is not None and args.max_items > 0:
        render_info_dirs = render_info_dirs[:args.max_items]

    print(f"[INFO] found {len(render_info_dirs)} render_info folders")

    rows: List[Dict[str, object]] = []
    errors: List[Dict[str, str]] = []

    for i, rid in enumerate(render_info_dirs, 1):
        print("=" * 100)
        print(f"[{i}/{len(render_info_dirs)}] {rid}")
        try:
            row = process_one_render_info(
                render_info_dir=rid,
                da3_model=da3_model,
                input_size=args.input_size,
                device=args.device,
                out_subdir=args.out_subdir,
                depth_min=args.depth_min,
                depth_max=args.depth_max,
                clip_percentiles=(args.clip_lo, args.clip_hi),
            )
            rows.append(row)
            print(
                "[OK] "
                f"raw_rmse={row['rmse_raw']:.6f} | "
                f"scale_rmse={row['rmse_scale_only']:.6f} | "
                f"affine_rmse={row['rmse_affine']:.6f}"
            )
        except Exception as e:
            msg = str(e)
            errors.append({"render_info_dir": str(rid), "error": msg})
            print(f"[ERROR] {msg}")

    summary_csv = root / args.summary_name
    if len(rows) > 0:
        fieldnames = list(rows[0].keys())
        with open(summary_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[INFO] summary csv saved: {summary_csv}")

    if len(errors) > 0:
        err_json = root / "da3_env_depth_errors.json"
        save_json(err_json, {"errors": errors})
        print(f"[WARN] error log saved: {err_json}")

    print("\n[SUMMARY]")
    print(f"processed_ok = {len(rows)}")
    print(f"errors       = {len(errors)}")
    print("done.")


if __name__ == "__main__":
    main()


# python /home/wcheng31/IPCAI2026/DepthAnythingV2/run_DA3_from_render.py \
#   --root /home/wcheng31/lerobot/cwz/render_all_40 \
#   --render-folder-names render_info,render_info_robot0_eye_in_hand,render_info_frontview \
#   --encoder vitl \
#   --input-size 518 \
#   --device cuda \
#   --out-subdir da3_compare \
#   --summary-name da3_env_depth_summary_all_views.csv
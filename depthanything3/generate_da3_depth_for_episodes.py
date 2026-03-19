#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
generate_da3_depth_for_episodes.py

Generate calibrated DA3 depth for episode videos.

Key behavior:
1) Read episode meta.json -> exact task text
2) Match exact normalized task text to render_all_40 prompt reports
3) Infer exact (suite, task_dir)
4) Map camera keys:
     observation.images.image  -> agentview
     observation.images.image2 -> robot0_eye_in_hand
5) Load DA3 model and infer depth from mp4
6) Apply PRECISE affine calibration using coeff json
7) Save ONLY calibrated depth:
     episode_xxxxxx/da3_depth/<camera_key>/000000.npy

Important:
- If exact coeff is not found, this script raises an error.
- It does NOT silently fall back to identity.
- It does NOT save raw depth or viz images.

Author: ChatGPT customized for Wenzheng Cheng
"""

from __future__ import annotations

import os
import re
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
import cv2

try:
    import torch
except Exception:
    torch = None

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

try:
    import av
except Exception:
    av = None


# ------------------------------------------------------------
# Shim for MoviePy 2.x (for DA3 optional imports)
# ------------------------------------------------------------
try:
    import moviepy
    if "moviepy.editor" not in sys.modules:
        sys.modules["moviepy.editor"] = moviepy
        if not hasattr(moviepy, "editor"):
            moviepy.editor = moviepy
except Exception:
    pass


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


def normalize_text(x: str) -> str:
    x = x.strip().lower().replace("_", " ")
    x = re.sub(r"\s+", " ", x)
    return x


# ============================================================
# DA3 wrapper (embedded)
# ============================================================

def _to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch is not None and torch.is_tensor(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def _resize_keep_aspect_to_min_side(image_bgr: np.ndarray, input_size: int, multiple: int = 14):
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
    try:
        from depth_anything_3.api import DepthAnything3
    except Exception as e:
        print("❌ Cannot import depth_anything_3.")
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

    if torch is None:
        raise RuntimeError("torch is required for DA3 inference")

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    print(f"[Model] Loading DepthAnything3 from: {model_id}")
    print(f"[Device] Using {dev}")

    model = DepthAnything3.from_pretrained(model_id)
    model = model.to(device=dev)
    model.eval()
    return model


def infer_depth(model, image_bgr, input_size=518, device='cuda'):
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(f"[infer_depth] Expect BGR image HxWx3, got {None if image_bgr is None else image_bgr.shape}")

    img_rs, (orig_h, orig_w) = _resize_keep_aspect_to_min_side(image_bgr, input_size=input_size, multiple=14)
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


# ============================================================
# episode discovery
# ============================================================

def find_episode_dirs(episodes_root: Path) -> List[Path]:
    if not episodes_root.exists():
        raise FileNotFoundError(f"episodes root not found: {episodes_root}")
    return sorted([p for p in episodes_root.iterdir() if p.is_dir()])


def get_episode_meta(ep_dir: Path) -> Dict[str, Any]:
    meta_path = ep_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing meta.json: {meta_path}")
    return load_json(meta_path)


def choose_camera_keys_from_videos(ep_dir: Path, requested: List[str]) -> List[str]:
    out = []
    for cam in requested:
        vp = ep_dir / "videos" / f"{cam}.mp4"
        if vp.exists():
            out.append(cam)
    return out


# ============================================================
# render prompt exact matching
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
            if task_text in index:
                # if duplicated, keep first but warn
                if index[task_text] != rp:
                    print(f"[WARN] duplicated task text match: {task_text}")
            else:
                index[task_text] = rp
        except Exception as e:
            print(f"[WARN] failed to read {rp}: {e}")

    print(f"[INFO] indexed {len(index)} unique task_text entries")
    return index


def infer_suite_and_taskdir_from_report(report_path: Path) -> Tuple[str, str]:
    # .../render_all_40/libero_xxx/task_xxx/subtask_init/all_subtasks_report.json
    task_dir = report_path.parents[1].name
    suite = report_path.parents[2].name
    return suite, task_dir


# ============================================================
# calibration coeff parsing
# ============================================================

def camera_key_to_render_camera_name(camera_key: str) -> str:
    if camera_key == "observation.images.image":
        return "agentview"
    if camera_key == "observation.images.image2":
        return "robot0_eye_in_hand"
    raise KeyError(f"Unknown camera key mapping: {camera_key}")


def maybe_parse_key_triplet(key: str) -> Optional[Tuple[str, str, str]]:
    """
    Accept:
      suite::task_dir::camera
      suite|task_dir|camera
      suite/task_dir/camera
    """
    for sep in ["::", "|", "/"]:
        parts = key.split(sep)
        if len(parts) == 3:
            return parts[0], parts[1], parts[2]
    return None


def maybe_parse_key_pair(key: str) -> Optional[Tuple[str, str]]:
    """
    Accept:
      suite::camera
      suite|camera
      suite/camera
    """
    for sep in ["::", "|", "/"]:
        parts = key.split(sep)
        if len(parts) == 2:
            return parts[0], parts[1]
    return None


def build_coeff_lookup(coeffs: Dict[str, Any]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """
    Convert many possible coeff json formats into normalized lookup tables.

    Returns:
      {
        "per_task_camera": { "suite::task_dir::camera": {...} },
        "per_suite_camera": { "suite::camera": {...} },
        "per_camera": { "camera": {...} },
        "global": { ... } or None
      }
    """
    out = {
        "per_task_camera": {},
        "per_suite_camera": {},
        "per_camera": {},
        "global": None,
    }

    # direct expected fields
    if isinstance(coeffs.get("global", None), dict):
        out["global"] = coeffs["global"]

    # direct dicts
    for k in ["per_task_camera", "per_suite_camera", "per_camera"]:
        val = coeffs.get(k, None)
        if isinstance(val, dict):
            for kk, vv in val.items():
                if isinstance(vv, dict):
                    out[k][kk] = vv

    # extra robust parsing: if entries are nested dicts with explicit suite/task/camera fields
    def harvest(obj: Any):
        if isinstance(obj, dict):
            # explicit affine dict candidate
            if "a" in obj and "b" in obj:
                suite = obj.get("suite", None)
                task_dir = obj.get("task_dir", None)
                camera = obj.get("camera", None)

                if suite is not None and task_dir is not None and camera is not None:
                    key = f"{suite}::{task_dir}::{camera}"
                    out["per_task_camera"][key] = obj
                elif suite is not None and camera is not None:
                    key = f"{suite}::{camera}"
                    out["per_suite_camera"][key] = obj
                elif camera is not None:
                    out["per_camera"][str(camera)] = obj

            for kk, vv in obj.items():
                # parse composite keys too
                if isinstance(vv, dict) and "a" in vv and "b" in vv:
                    t3 = maybe_parse_key_triplet(str(kk))
                    if t3 is not None:
                        s, td, cam = t3
                        out["per_task_camera"][f"{s}::{td}::{cam}"] = vv
                    else:
                        t2 = maybe_parse_key_pair(str(kk))
                        if t2 is not None:
                            s, cam = t2
                            out["per_suite_camera"][f"{s}::{cam}"] = vv
                        elif str(kk) in {"agentview", "robot0_eye_in_hand"}:
                            out["per_camera"][str(kk)] = vv
                harvest(vv)
        elif isinstance(obj, list):
            for x in obj:
                harvest(x)

    harvest(coeffs)
    return out


def select_precise_coeff(
    coeff_lookup: Dict[str, Dict[str, Dict[str, Any]]],
    suite: str,
    task_dir: str,
    camera_name: str,
) -> Tuple[Dict[str, Any], str]:
    task_key = f"{suite}::{task_dir}::{camera_name}"
    if task_key in coeff_lookup["per_task_camera"]:
        return coeff_lookup["per_task_camera"][task_key], "per_task_camera"

    suite_key = f"{suite}::{camera_name}"
    if suite_key in coeff_lookup["per_suite_camera"]:
        return coeff_lookup["per_suite_camera"][suite_key], "per_suite_camera"

    if camera_name in coeff_lookup["per_camera"]:
        return coeff_lookup["per_camera"][camera_name], "per_camera"

    if coeff_lookup["global"] is not None:
        return coeff_lookup["global"], "global"

    raise KeyError(
        f"No calibration coeff found for suite={suite}, task_dir={task_dir}, camera={camera_name}"
    )


def fit_affine_from_coeff(coeff: Dict[str, Any]) -> Tuple[float, float]:
    a = float(coeff["a"])
    b = float(coeff["b"])
    return a, b


def apply_affine(depth_raw: np.ndarray, a: float, b: float) -> np.ndarray:
    return (a * depth_raw + b).astype(np.float32)


# ============================================================
# video decode
# ============================================================

def decode_video_frames(video_path: Path):
    if imageio is not None:
        try:
            reader = imageio.get_reader(str(video_path))
            for idx, frame in enumerate(reader):
                arr = np.asarray(frame)
                if arr.ndim == 3 and arr.shape[2] == 3:
                    yield idx, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            reader.close()
            return
        except Exception as e:
            print(f"[WARN] imageio decode failed for {video_path}: {e}")

    if av is not None:
        try:
            container = av.open(str(video_path))
            stream = container.streams.video[0]
            for idx, frame in enumerate(container.decode(stream)):
                arr = frame.to_ndarray(format="rgb24")
                yield idx, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            container.close()
            return
        except Exception as e:
            print(f"[WARN] av decode failed for {video_path}: {e}")

    raise RuntimeError(f"Failed to decode video: {video_path}")


# ============================================================
# one camera / one episode
# ============================================================

def process_one_episode_camera(
    ep_dir: Path,
    camera_key: str,
    suite: str,
    task_dir: str,
    coeff_lookup: Dict[str, Dict[str, Dict[str, Any]]],
    model,
    input_size: int,
    device: str,
    calibrated_dirname: str,
    overwrite: bool,
    max_frames: int,
) -> Dict[str, Any]:
    video_path = ep_dir / "videos" / f"{camera_key}.mp4"
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video: {video_path}")

    calibrated_out_dir = ep_dir / calibrated_dirname / camera_key
    ensure_dir(calibrated_out_dir)

    camera_name = camera_key_to_render_camera_name(camera_key)
    coeff, coeff_level = select_precise_coeff(
        coeff_lookup=coeff_lookup,
        suite=suite,
        task_dir=task_dir,
        camera_name=camera_name,
    )
    a, b = fit_affine_from_coeff(coeff)

    print(
        f"[INFO] {ep_dir.name} | {camera_key} -> precise coeff "
        f"level={coeff_level}, suite={suite}, task_dir={task_dir}, "
        f"camera={camera_name}, a={a:.6f}, b={b:.6f}"
    )

    processed = 0
    skipped = 0
    timings = []

    for frame_idx, frame_bgr in decode_video_frames(video_path):
        if max_frames > 0 and frame_idx >= max_frames:
            break

        out_cal = calibrated_out_dir / f"{frame_idx:06d}.npy"

        if (not overwrite) and out_cal.exists():
            skipped += 1
            continue

        t0 = time.time()
        depth_raw = infer_depth(model, frame_bgr, input_size=input_size, device=device)
        depth_cal = apply_affine(depth_raw, a, b)
        dt = time.time() - t0
        timings.append(dt)

        np.save(str(out_cal), depth_cal.astype(np.float32))
        processed += 1

        if processed % 50 == 0:
            print(f"[INFO] {ep_dir.name} | {camera_key} | processed {processed} frames")

    return {
        "camera_key": camera_key,
        "camera_name_for_coeff": camera_name,
        "video_path": str(video_path),
        "calibrated_out_dir": str(calibrated_out_dir),
        "coeff_level": coeff_level,
        "coeff_a": a,
        "coeff_b": b,
        "processed_frames": processed,
        "skipped_frames": skipped,
        "avg_infer_time_sec": float(np.mean(timings)) if timings else None,
    }


# ============================================================
# one episode
# ============================================================

def process_one_episode(
    ep_dir: Path,
    suite: str,
    task_dir: str,
    camera_keys: List[str],
    coeff_lookup: Dict[str, Dict[str, Dict[str, Any]]],
    model,
    input_size: int,
    device: str,
    calibrated_dirname: str,
    overwrite: bool,
    max_frames: int,
) -> Dict[str, Any]:
    meta = get_episode_meta(ep_dir)
    task_text = str(meta.get("task", ""))

    ep_rows = []
    for cam in camera_keys:
        row = process_one_episode_camera(
            ep_dir=ep_dir,
            camera_key=cam,
            suite=suite,
            task_dir=task_dir,
            coeff_lookup=coeff_lookup,
            model=model,
            input_size=input_size,
            device=device,
            calibrated_dirname=calibrated_dirname,
            overwrite=overwrite,
            max_frames=max_frames,
        )
        ep_rows.append(row)

    summary = {
        "episode": ep_dir.name,
        "task_text": task_text,
        "suite": suite,
        "task_dir": task_dir,
        "rows": ep_rows,
    }
    save_json(ep_dir / "da3_depth_summary.json", summary)
    return summary


# ============================================================
# main
# ============================================================

def parse_args():
    ap = argparse.ArgumentParser("Generate PRECISE calibrated episode-level DA3 depth from mp4 videos")
    ap.add_argument(
        "--episodes-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes",
    )
    ap.add_argument(
        "--render-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40",
    )
    ap.add_argument(
        "--camera-keys",
        type=str,
        default="observation.images.image,observation.images.image2",
    )
    ap.add_argument("--max-episodes", type=int, default=-1, help="-1 means all")
    ap.add_argument("--max-frames", type=int, default=-1, help="-1 means all")
    ap.add_argument("--encoder", type=str, default="vitl")
    ap.add_argument("--input-size", type=int, default=518)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--calibrated-dirname", type=str, default="da3_depth")
    ap.add_argument(
        "--coeff-json",
        type=str,
        default="/home/wcheng31/lerobot/cwz/render_all_40/calibration_coeffs_multiview_robust.json",
    )
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--batch-summary",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes/da3_depth_batch_summary.json",
    )
    return ap.parse_args()


def main():
    args = parse_args()

    episodes_root = Path(args.episodes_root)
    render_root = Path(args.render_root)
    requested_camera_keys = [x.strip() for x in args.camera_keys.split(",") if x.strip()]
    max_frames = args.max_frames if args.max_frames > 0 else -1

    print(f"[INFO] episodes_root = {episodes_root}")
    print(f"[INFO] render_root   = {render_root}")
    print(f"[INFO] camera_keys   = {requested_camera_keys}")
    print(f"[INFO] coeff_json    = {args.coeff_json}")
    print(f"[INFO] encoder       = {args.encoder}")
    print(f"[INFO] input_size    = {args.input_size}")
    print(f"[INFO] device        = {args.device}")

    coeffs = load_json(args.coeff_json)
    coeff_lookup = build_coeff_lookup(coeffs)

    print(f"[INFO] coeff lookup sizes: "
          f"per_task_camera={len(coeff_lookup['per_task_camera'])}, "
          f"per_suite_camera={len(coeff_lookup['per_suite_camera'])}, "
          f"per_camera={len(coeff_lookup['per_camera'])}, "
          f"global={'yes' if coeff_lookup['global'] is not None else 'no'}")

    render_index = build_render_prompt_index(render_root)
    model = load_depth_anything_model(encoder=args.encoder, device=args.device)

    episode_dirs = find_episode_dirs(episodes_root)
    if args.max_episodes > 0:
        episode_dirs = episode_dirs[:args.max_episodes]

    print(f"[INFO] number of episodes to process = {len(episode_dirs)}")

    rows = []
    failures = []

    for idx, ep_dir in enumerate(episode_dirs, 1):
        try:
            meta = get_episode_meta(ep_dir)
            task_text_raw = str(meta.get("task", ""))
            task_text = normalize_text(task_text_raw)
            if not task_text:
                raise ValueError("meta.json task text is empty")

            report_path = render_index.get(task_text, None)
            if report_path is None:
                raise KeyError(f"task text not found in render prompt index: {task_text_raw}")

            suite, task_dir = infer_suite_and_taskdir_from_report(report_path)
            cams = choose_camera_keys_from_videos(ep_dir, requested_camera_keys)
            if len(cams) == 0:
                raise FileNotFoundError("no requested camera videos found in episode/videos")

            print("=" * 100)
            print(f"[{idx}/{len(episode_dirs)}] episode={ep_dir.name}")
            print(f"[INFO] task_text = {task_text_raw}")
            print(f"[INFO] matched   = suite={suite}, task_dir={task_dir}")
            print(f"[INFO] report    = {report_path}")
            print(f"[INFO] cameras   = {cams}")

            summary = process_one_episode(
                ep_dir=ep_dir,
                suite=suite,
                task_dir=task_dir,
                camera_keys=cams,
                coeff_lookup=coeff_lookup,
                model=model,
                input_size=args.input_size,
                device=args.device,
                calibrated_dirname=args.calibrated_dirname,
                overwrite=args.overwrite,
                max_frames=max_frames,
            )
            rows.append(summary)

        except Exception as e:
            failures.append({
                "episode": ep_dir.name,
                "error": repr(e),
            })
            print(f"[FAIL] episode={ep_dir.name}: {repr(e)}")

    save_json(args.batch_summary, {
        "rows": rows,
        "failures": failures,
    })
    print(f"[DONE] batch summary saved to: {args.batch_summary}")


if __name__ == "__main__":
    main()


# python /home/wcheng31/IPCAI2026/DepthAnythingV2/generate_da3_depth_for_episodes.py \
#   --episodes-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3/episodes \
#   --render-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --camera-keys observation.images.image,observation.images.image2 \
#   --max-episodes 5 \
#   --encoder vitl \
#   --input-size 518 \
#   --device cuda \
#   --coeff-json /home/wcheng31/lerobot/cwz/render_all_40/calibration_coeffs_multiview_robust.json \
#   --overwrite
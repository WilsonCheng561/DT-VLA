#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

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

from sam3.model_builder import build_sam3_video_predictor


# ============================================================
# basic io
# ============================================================

def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_mask(path: Path) -> np.ndarray:
    arr = np.array(Image.open(path).convert("L"))
    return arr > 0


def save_overlay(frame_rgb: np.ndarray, mask: np.ndarray, out_path: Path, color=(220, 40, 40), alpha=0.45):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = frame_rgb.copy().astype(np.float32)
    color_arr = np.array(color, dtype=np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * color_arr
    out = np.clip(out, 0, 255).astype(np.uint8)
    Image.fromarray(out).save(out_path)


def slugify_camera_key(key: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", key.strip())
    return safe.strip("_")


def ensure_bool_mask(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    arr = np.squeeze(arr)
    if arr.dtype == np.bool_:
        return arr
    return arr > 0


# ============================================================
# video decode
# ============================================================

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


def get_episode_frame_paths(ep_dir: Path, camera_key: str, temp_root: Path) -> List[Path]:
    frames_dir = ep_dir / "frames" / camera_key
    if frames_dir.exists():
        fps = sorted(frames_dir.glob("*.png"))
        if len(fps) > 0:
            return fps

    video_path = ep_dir / "videos" / f"{camera_key}.mp4"
    if video_path.exists():
        out_dir = temp_root / ep_dir.name / camera_key
        if out_dir.exists():
            shutil.rmtree(out_dir)
        return extract_frames_from_mp4(video_path, out_dir)

    raise FileNotFoundError(f"Neither frames nor video found for episode={ep_dir.name}, camera={camera_key}")


# ============================================================
# prompt asset
# ============================================================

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
                },
                "mp": {
                    **mp,
                    "mask_path": str(mp_mask_path) if mp_mask_path is not None else None,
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
# sam3 inspect
# ============================================================

def print_signature(obj: Any, name: str):
    if hasattr(obj, name):
        fn = getattr(obj, name)
        try:
            print(f"[INFO] {type(obj).__name__}.{name} signature = {inspect.signature(fn)}")
        except Exception as e:
            print(f"[WARN] cannot inspect {type(obj).__name__}.{name}: {e}")


def try_call(fn, label: str, *args, **kwargs):
    try:
        out = fn(*args, **kwargs)
        print(f"[OK] {label}")
        return True, out, None
    except Exception as e:
        print(f"[FAIL] {label}: {type(e).__name__}: {e}")
        return False, None, e


# ============================================================
# main debug logic
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode-dir", type=str, required=True)
    parser.add_argument("--report-path", type=str, required=True)
    parser.add_argument("--camera-key", type=str, default="observation.images.image")
    parser.add_argument("--subtask-id", type=int, default=0)
    parser.add_argument("--role", type=str, default="mo", choices=["mo", "mp"])
    parser.add_argument(
        "--temp-root",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/sam3_debug_tmp",
    )
    parser.add_argument("--resize-mask-to-frame", action="store_true")
    args = parser.parse_args()

    ep_dir = Path(args.episode_dir)
    report_path = Path(args.report_path)
    temp_root = Path(args.temp_root)
    temp_root.mkdir(parents=True, exist_ok=True)

    prompt_assets = collect_subtask_prompt_assets(report_path)
    subtasks = {int(x["subtask_id"]): x for x in prompt_assets["subtasks"]}
    if args.subtask_id not in subtasks:
        raise ValueError(f"subtask_id={args.subtask_id} not found")

    st = subtasks[args.subtask_id]
    role_info = st[args.role]
    mask_path = role_info.get("mask_path", None)
    if mask_path is None:
        raise ValueError(f"No mask_path for subtask={args.subtask_id}, role={args.role}")

    mask_path = Path(mask_path)
    if not mask_path.exists():
        raise FileNotFoundError(mask_path)

    frame_paths = get_episode_frame_paths(ep_dir, args.camera_key, temp_root / "_decoded")
    if len(frame_paths) == 0:
        raise RuntimeError("No frame paths found")

    first_frame = np.array(Image.open(frame_paths[0]).convert("RGB"))
    mask = load_mask(mask_path)

    print("=" * 80)
    print("[INFO] basic info")
    print(f"[INFO] episode_dir = {ep_dir}")
    print(f"[INFO] report_path = {report_path}")
    print(f"[INFO] camera_key = {args.camera_key}")
    print(f"[INFO] subtask_id = {args.subtask_id}")
    print(f"[INFO] role = {args.role}")
    print(f"[INFO] task = {prompt_assets['task_text']}")
    print(f"[INFO] object = {st.get('object', None)}")
    print(f"[INFO] target = {st.get('target', None)}")
    print(f"[INFO] relation = {st.get('relation', None)}")
    print(f"[INFO] first_frame shape = {first_frame.shape}, dtype = {first_frame.dtype}")
    print(f"[INFO] mask shape = {mask.shape}, dtype = {mask.dtype}, sum = {int(mask.sum())}")
    print("=" * 80)

    debug_dir = temp_root / "debug_outputs" / ep_dir.name / slugify_camera_key(args.camera_key) / f"subtask_{args.subtask_id:02d}_{args.role}"
    debug_dir.mkdir(parents=True, exist_ok=True)

    if mask.shape[:2] == first_frame.shape[:2]:
        save_overlay(first_frame, mask, debug_dir / "overlay_original.png")
        print(f"[INFO] saved overlay: {debug_dir / 'overlay_original.png'}")
    else:
        print("[WARN] mask and first frame shape mismatch")
        print(f"[WARN] frame H,W = {first_frame.shape[:2]}")
        print(f"[WARN] mask  H,W = {mask.shape[:2]}")

    if args.resize_mask_to_frame and mask.shape[:2] != first_frame.shape[:2]:
        mask_img = Image.fromarray((mask.astype(np.uint8) * 255))
        mask_img = mask_img.resize((first_frame.shape[1], first_frame.shape[0]), resample=Image.NEAREST)
        mask = np.array(mask_img) > 0
        print(f"[INFO] resized mask -> shape = {mask.shape}, sum = {int(mask.sum())}")
        save_overlay(first_frame, mask, debug_dir / "overlay_resized.png")
        print(f"[INFO] saved resized overlay: {debug_dir / 'overlay_resized.png'}")

    predictor = build_sam3_video_predictor()
    backend = predictor.model if hasattr(predictor, "model") and predictor.model is not None else predictor

    print("=" * 80)
    print(f"[INFO] predictor type = {type(predictor).__name__}")
    print(f"[INFO] backend   type = {type(backend).__name__}")
    print("=" * 80)

    for obj, name in [(predictor, "predictor"), (backend, "backend")]:
        print(f"[INFO] methods in {name}:")
        cand = [x for x in dir(obj) if ("prompt" in x or "mask" in x or "state" in x or "video" in x or "session" in x)]
        print(sorted(cand))
        print_signature(obj, "init_state")
        print_signature(obj, "add_prompt")
        print_signature(obj, "add_new_mask")
        print_signature(obj, "add_new_points_or_box")
        print_signature(obj, "propagate_in_video")
        print_signature(obj, "reset_state")
        print_signature(obj, "reset_session")
        print()

    # prepare predictor frame dir
    predict_frame_dir = temp_root / "_predict_frames" / ep_dir.name / slugify_camera_key(args.camera_key)
    if predict_frame_dir.exists():
        shutil.rmtree(predict_frame_dir)
    predict_frame_dir.mkdir(parents=True, exist_ok=True)

    for i, fp in enumerate(frame_paths):
        shutil.copy2(fp, predict_frame_dir / f"{i:06d}.png")

    print("=" * 80)
    print("[INFO] init state")
    print("=" * 80)

    state = None
    init_trials = []

    for label, kwargs in [
        ("backend.init_state(str(path))", {"_positional": [str(predict_frame_dir)]}),
        ("backend.init_state(video_path=str(path))", {"video_path": str(predict_frame_dir)}),
        ("backend.init_state(frames_dir=str(path))", {"frames_dir": str(predict_frame_dir)}),
        ("predictor.start_session(str(path))", {"_predictor_start_session": [str(predict_frame_dir)]}),
    ]:
        if label.startswith("backend.init_state") and hasattr(backend, "init_state"):
            fn = backend.init_state
        elif label.startswith("predictor.start_session") and hasattr(predictor, "start_session"):
            fn = predictor.start_session
        else:
            continue

        if "_positional" in kwargs:
            ok, out, err = try_call(fn, label, *kwargs["_positional"])
        else:
            ok, out, err = try_call(fn, label, **kwargs)
        init_trials.append((label, ok, err))
        if ok:
            state = out
            break

    if state is None:
        raise RuntimeError("Could not initialize SAM3 state/session")

    print(f"[INFO] state type = {type(state)}")

    # reset once
    if hasattr(backend, "reset_state"):
        try_call(backend.reset_state, "backend.reset_state(state)", state)
    if hasattr(predictor, "reset_session"):
        try_call(predictor.reset_session, "predictor.reset_session(state)", state)

    print("=" * 80)
    print("[INFO] try prompt injection")
    print("=" * 80)

    mask_u8 = mask.astype(np.uint8)
    mask_bool = mask.astype(bool)
    mask_f32 = mask.astype(np.float32)
    mask_t_u8 = torch.from_numpy(mask_u8)
    mask_t_bool = torch.from_numpy(mask_bool)
    mask_t_f32 = torch.from_numpy(mask_f32)

    if torch.cuda.is_available():
        try:
            mask_t_u8 = mask_t_u8.cuda()
            mask_t_bool = mask_t_bool.cuda()
            mask_t_f32 = mask_t_f32.cuda()
        except Exception as e:
            print(f"[WARN] moving mask tensor to cuda failed: {e}")

    prompt_trials = []

    def collect_trials(obj, obj_name: str):
        if hasattr(obj, "add_new_mask"):
            fn = obj.add_new_mask
            prompt_trials.extend([
                (f"{obj_name}.add_new_mask(state, 0, 1, mask_u8)", fn, [state, 0, 1, mask_u8], {}),
                (f"{obj_name}.add_new_mask(state, 0, 1, mask_bool)", fn, [state, 0, 1, mask_bool], {}),
                (f"{obj_name}.add_new_mask(state, 0, 1, mask_t_u8)", fn, [state, 0, 1, mask_t_u8], {}),
                (f"{obj_name}.add_new_mask(state, 0, 1, mask_t_bool)", fn, [state, 0, 1, mask_t_bool], {}),
            ])

        if hasattr(obj, "add_prompt"):
            fn = obj.add_prompt
            # kwargs styles
            for payload in [
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_u8},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_bool},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_t_u8},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_t_bool},
                {"state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_u8},
                {"state": state, "frame_idx": 0, "obj_id": 1, "mask": mask_t_u8},

                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask_input": mask_u8},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "mask_input": mask_t_u8},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "masks": mask_u8},
                {"inference_state": state, "frame_idx": 0, "obj_id": 1, "masks": mask_t_u8},
            ]:
                prompt_trials.append((f"{obj_name}.add_prompt kwargs={list(payload.keys())}", fn, [], payload))

            # positional styles
            for args_ in [
                [state, 0, 1, mask_u8],
                [state, 0, 1, mask_bool],
                [state, 0, 1, mask_t_u8],
                [state, 0, 1, mask_t_bool],
                [0, 1, mask_u8],
                [0, 1, mask_t_u8],
                [1, mask_u8],
                [1, mask_t_u8],
            ]:
                prompt_trials.append((f"{obj_name}.add_prompt positional_n={len(args_)}", fn, args_, {}))

        if hasattr(obj, "add_new_points_or_box"):
            fn = obj.add_new_points_or_box
            ys, xs = np.where(mask)
            if len(xs) > 0:
                cx, cy = int(xs.mean()), int(ys.mean())
                point_np = np.array([[cx, cy]], dtype=np.float32)
                label_np = np.array([1], dtype=np.int32)

                point_t = torch.from_numpy(point_np)
                label_t = torch.from_numpy(label_np)
                if torch.cuda.is_available():
                    try:
                        point_t = point_t.cuda()
                        label_t = label_t.cuda()
                    except Exception:
                        pass

                for payload in [
                    {"inference_state": state, "frame_idx": 0, "obj_id": 1, "points": point_np, "labels": label_np},
                    {"inference_state": state, "frame_idx": 0, "obj_id": 1, "points": point_t, "labels": label_t},
                    {"state": state, "frame_idx": 0, "obj_id": 1, "points": point_np, "labels": label_np},
                ]:
                    prompt_trials.append((f"{obj_name}.add_new_points_or_box kwargs={list(payload.keys())}", fn, [], payload))

    collect_trials(backend, "backend")
    if predictor is not backend:
        collect_trials(predictor, "predictor")

    success = False
    for label, fn, args_, kwargs in prompt_trials:
        ok, out, err = try_call(fn, label, *args_, **kwargs)
        if ok:
            print("=" * 80)
            print(f"[SUCCESS] prompt injection worked with: {label}")
            print(f"[SUCCESS] return type = {type(out)}")
            print("=" * 80)
            success = True
            break

    if not success:
        print("=" * 80)
        print("[RESULT] No prompt injection variant succeeded.")
        print("[RESULT] Most likely causes:")
        print("  1) mask/frame shape mismatch")
        print("  2) wrong API object (backend vs predictor)")
        print("  3) add_prompt does not accept raw mask input")
        print("  4) prompt format should be points/box instead of mask")
        print("=" * 80)
    else:
        # try one propagation step
        print("=" * 80)
        print("[INFO] try propagation")
        print("=" * 80)
        if hasattr(backend, "propagate_in_video"):
            ok, out, err = try_call(backend.propagate_in_video, "backend.propagate_in_video(state)", state)
            if ok:
                try:
                    it = iter(out)
                    first = next(it)
                    print(f"[INFO] first propagation output type = {type(first)}")
                    print(f"[INFO] first propagation output repr = {repr(first)[:1000]}")
                except Exception as e:
                    print(f"[WARN] propagation iterator inspection failed: {e}")
        elif hasattr(predictor, "propagate_in_video"):
            ok, out, err = try_call(predictor.propagate_in_video, "predictor.propagate_in_video(state)", state)
            if ok:
                try:
                    it = iter(out)
                    first = next(it)
                    print(f"[INFO] first propagation output type = {type(first)}")
                    print(f"[INFO] first propagation output repr = {repr(first)[:1000]}")
                except Exception as e:
                    print(f"[WARN] propagation iterator inspection failed: {e}")

    print("[DONE]")


if __name__ == "__main__":
    main()
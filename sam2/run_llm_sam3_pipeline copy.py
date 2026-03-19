#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# -----------------------------
# Force HF cache under /projects
# -----------------------------
PROJECT_ROOT = Path("/projects/surgical-video-digital-twin/pretrain_params/cwz")
HF_CACHE_ROOT = PROJECT_ROOT / "hf_cache"
HF_CACHE_ROOT.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_CACHE_ROOT)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE_ROOT / "hub")
os.environ["TRANSFORMERS_CACHE"] = str(HF_CACHE_ROOT / "transformers")
os.environ["HF_DATASETS_CACHE"] = str(PROJECT_ROOT / "hf_datasets")
os.environ["LOG_LEVEL"] = os.environ.get("LOG_LEVEL", "INFO")

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

# -----------------------------
# Prompts / config
# -----------------------------
SYSTEM_PROMPT = """You are an information extraction engine for robot manipulation tasks.

Your job is to decompose one robot task instruction into a list of atomic subtasks.

Return JSON only, with this exact schema:
{
  "task": "<original instruction>",
  "subtasks": [
    {
      "object": "...",
      "target": "...",
      "relation": "..."
    }
  ]
}

Rules:
1. Output JSON only. No markdown.
2. Preserve the original task string exactly in the "task" field.
3. Each atomic subtask must contain:
   - object: the manipulated object
   - target: the placement target / region / relevant interaction target
   - relation: one of:
     ["on", "in", "left_of", "right_of", "next_to", "between", "turn_on", "turn_off", "open", "close", "unknown"]
4. Split multi-object commands into multiple subtasks.
5. Split sequential multi-step commands into multiple subtasks.
6. Resolve pronouns like "it" using context.
7. Keep object and target phrases short and literal.
8. Examples:

Input:
put both the alphabet soup and the cream cheese box in the basket

Output:
{
  "task": "put both the alphabet soup and the cream cheese box in the basket",
  "subtasks": [
    {"object": "alphabet soup", "target": "basket", "relation": "in"},
    {"object": "cream cheese box", "target": "basket", "relation": "in"}
  ]
}

Input:
put the white mug on the left plate and put the yellow and white mug on the right plate

Output:
{
  "task": "put the white mug on the left plate and put the yellow and white mug on the right plate",
  "subtasks": [
    {"object": "white mug", "target": "left plate", "relation": "on"},
    {"object": "yellow and white mug", "target": "right plate", "relation": "on"}
  ]
}

Input:
turn on the stove and put the moka pot on it

Output:
{
  "task": "turn on the stove and put the moka pot on it",
  "subtasks": [
    {"object": "stove knob", "target": "stove", "relation": "turn_on"},
    {"object": "moka pot", "target": "stove top", "relation": "on"}
  ]
}
"""

SCORE_THRES = 0.20
ALPHA = 0.45


# -----------------------------
# Generic utils
# -----------------------------
def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    text = re.sub(r"^```(?:json)?", "", text.strip(), flags=re.IGNORECASE).strip()
    text = re.sub(r"```$", "", text.strip()).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and r > l:
        return json.loads(text[l : r + 1])

    raise ValueError(f"Could not parse JSON from model output:\n{text}")


def get_font(size: int = 16):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size=size)
    except Exception:
        return ImageFont.load_default()


def ensure_mask_hw(mask: torch.Tensor) -> np.ndarray:
    x = mask.detach().cpu().squeeze().numpy()
    return x.astype(bool)


def choose_best_detection(
    masks: Optional[torch.Tensor],
    boxes: Optional[torch.Tensor],
    scores: Optional[torch.Tensor],
    score_thres: float = 0.2,
):
    if masks is None or boxes is None or scores is None:
        return None, None, None
    if len(scores) == 0:
        return None, None, None

    scores = scores.detach().cpu()
    boxes = boxes.detach().cpu()
    masks = masks.detach().cpu()

    keep = scores > score_thres
    if keep.sum().item() == 0:
        return None, None, None

    masks = masks[keep]
    boxes = boxes[keep]
    scores = scores[keep]

    best_idx = int(scores.argmax().item())
    return masks[best_idx], boxes[best_idx], float(scores[best_idx].item())


def draw_label(draw: ImageDraw.ImageDraw, x1, y1, text: str, color, font):
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
    except Exception:
        tw = 8 * len(text)
        th = 16

    tx1 = int(x1)
    ty1 = max(0, int(y1) - th - 4)
    tx2 = tx1 + tw + 6
    ty2 = ty1 + th + 4

    draw.rectangle([(tx1, ty1), (tx2, ty2)], fill=(0, 0, 0))
    draw.text((tx1 + 3, ty1 + 2), text, fill=color, font=font)


def make_overlay(
    image: Image.Image,
    mo_mask: Optional[torch.Tensor],
    mp_mask: Optional[torch.Tensor],
    mo_box: Optional[torch.Tensor],
    mp_box: Optional[torch.Tensor],
    mo_score: Optional[float],
    mp_score: Optional[float],
    mo_prompt: Optional[str],
    mp_prompt: Optional[str],
    out_path: Path,
):
    img_np = np.array(image).astype(np.uint8)
    overlay = img_np.copy()

    red = np.array([255, 0, 0], dtype=np.uint8)
    blue = np.array([0, 0, 255], dtype=np.uint8)

    mo_bool = ensure_mask_hw(mo_mask) if mo_mask is not None else None
    mp_bool = ensure_mask_hw(mp_mask) if mp_mask is not None else None

    if mo_bool is not None:
        overlay[mo_bool] = (ALPHA * red + (1 - ALPHA) * overlay[mo_bool]).astype(np.uint8)

    if mp_bool is not None:
        overlay[mp_bool] = (ALPHA * blue + (1 - ALPHA) * overlay[mp_bool]).astype(np.uint8)

    vis = Image.fromarray(overlay)
    draw = ImageDraw.Draw(vis)
    font = get_font(16)

    if mo_box is not None:
        x1, y1, x2, y2 = [float(v) for v in mo_box.tolist()]
        draw.rectangle([(x1, y1), (x2, y2)], outline=(255, 0, 0), width=2)
        label = f"Mo {mo_score:.2f}" if mo_score is not None else "Mo"
        if mo_prompt:
            label += f": {mo_prompt}"
        draw_label(draw, x1, y1, label, (255, 0, 0), font)

    if mp_box is not None:
        x1, y1, x2, y2 = [float(v) for v in mp_box.tolist()]
        draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 0, 255), width=2)
        label = f"Mp {mp_score:.2f}" if mp_score is not None else "Mp"
        if mp_prompt:
            label += f": {mp_prompt}"
        draw_label(draw, x1, y1, label, (0, 0, 255), font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)


def save_binary_mask(mask_tensor: Optional[torch.Tensor], out_path: Path):
    if mask_tensor is None:
        return
    mask_bool = ensure_mask_hw(mask_tensor)
    mask_u8 = (mask_bool.astype(np.uint8) * 255)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask_u8).save(out_path)


# -----------------------------
# Local Qwen parsing
# -----------------------------
def build_prompt(task: str) -> str:
    return f"""Task instruction:
{task}

Return JSON only.
"""


def load_local_llm(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        cache_dir=str(HF_CACHE_ROOT / "transformers"),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
        cache_dir=str(HF_CACHE_ROOT / "transformers"),
    )
    return tokenizer, model


def parse_instruction_with_llm(tokenizer, model, instruction: str, max_new_tokens: int = 256) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(instruction)},
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[1] :]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)

    data = extract_json(gen_text)

    if "task" not in data:
        data["task"] = instruction
    if "subtasks" not in data or not isinstance(data["subtasks"], list):
        raise ValueError(f"Bad JSON schema: {data}")

    cleaned = []
    for st in data["subtasks"]:
        if not isinstance(st, dict):
            continue
        cleaned.append(
            {
                "object": str(st.get("object", "")).strip() or None,
                "target": str(st.get("target", "")).strip() or None,
                "relation": str(st.get("relation", "unknown")).strip() or "unknown",
            }
        )

    return {
        "task": instruction,
        "subtasks": cleaned,
        "raw_model_output": gen_text,
    }


# -----------------------------
# SAM3 inference
# -----------------------------
def infer_one_prompt(processor: Sam3Processor, state, prompt: Optional[str], score_thres: float):
    if prompt is None or str(prompt).strip() == "":
        return None, None, None
    try:
        out = processor.set_text_prompt(state=state, prompt=prompt)
        masks = out.get("masks", None)
        boxes = out.get("boxes", None)
        scores = out.get("scores", None)
        return choose_best_detection(masks, boxes, scores, score_thres=score_thres)
    except Exception as e:
        print(f"[WARN] prompt failed: {prompt!r} | {e}")
        return None, None, None


# -----------------------------
# Main pipeline
# -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, required=True, help="Path to data4sam3 root")
    parser.add_argument("--out-root", type=str, required=True, help="Output root for parsed json + masks")
    parser.add_argument("--camera-key", type=str, default="observation.images.image")
    parser.add_argument("--frame-mode", type=str, default="first", choices=["first", "middle", "last", "all"])
    parser.add_argument("--llm-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--score-thres", type=float, default=SCORE_THRES)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--skip-llm-if-exists", action="store_true")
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

    print(f"Using HF cache root: {HF_CACHE_ROOT}")
    print(f"Using local LLM model: {args.llm_model}")
    print(f"Found {len(episodes)} episodes.")

    print("Loading local LLM...")
    tokenizer, llm_model = load_local_llm(args.llm_model)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using SAM3 device: {device}")
    print("Loading SAM3 model...")
    sam3_model = build_sam3_image_model().to(device)
    processor = Sam3Processor(sam3_model)

    for ep_dir in episodes:
        print(f"\n=== Processing {ep_dir.name} ===")

        prompt_json = ep_dir / "sam3_prompts.json"
        meta_json = ep_dir / "meta.json"
        if not prompt_json.exists() or not meta_json.exists():
            print(f"[WARN] Missing prompt/meta json in {ep_dir}")
            continue

        prompt_info = load_json(prompt_json)
        instruction = str(prompt_info.get("instruction", "")).strip()
        if not instruction:
            print(f"[WARN] Empty instruction in {prompt_json}")
            continue

        ep_out = out_root / ep_dir.name
        ep_out.mkdir(parents=True, exist_ok=True)

        parsed_json = ep_out / "parsed_subtasks.json"
        if parsed_json.exists() and args.skip_llm_if_exists:
            parsed = load_json(parsed_json)
            print("[INFO] Reusing existing parsed_subtasks.json")
        else:
            try:
                parsed = parse_instruction_with_llm(tokenizer, llm_model, instruction)
                save_json(parsed, parsed_json)
            except Exception as e:
                print(f"[FAIL] LLM parse failed for {ep_dir.name}: {e}")
                continue

        subtasks = parsed.get("subtasks", [])
        if not subtasks:
            print(f"[WARN] No subtasks parsed for {ep_dir.name}")
            continue

        cam_name = args.camera_key
        cam_folder = ep_dir / "frames" / cam_name
        if not cam_folder.exists():
            frame_root = ep_dir / "frames"
            candidates = sorted([p for p in frame_root.iterdir() if p.is_dir()]) if frame_root.exists() else []
            print(f"[WARN] Camera folder not found: {cam_folder}")
            if candidates:
                cam_folder = candidates[0]
                cam_name = candidates[0].name
                print(f"[WARN] Falling back to first available camera: {cam_name}")
            else:
                print(f"[WARN] No frame folders in {frame_root}")
                continue

        frame_paths = sorted(cam_folder.glob("*.png"))
        if not frame_paths:
            print(f"[WARN] No PNG frames in {cam_folder}")
            continue

        if args.frame_mode == "first":
            selected_frames = [frame_paths[0]]
        elif args.frame_mode == "middle":
            selected_frames = [frame_paths[len(frame_paths) // 2]]
        elif args.frame_mode == "last":
            selected_frames = [frame_paths[-1]]
        else:
            selected_frames = frame_paths

        save_json(
            {
                "task": parsed.get("task", instruction),
                "camera_key": cam_name,
                "selected_frames": [str(p) for p in selected_frames],
                "subtasks": subtasks,
            },
            ep_out / "episode_summary.json",
        )

        print(f"Task: {parsed.get('task', instruction)}")
        print(f"Camera: {cam_name}")
        print(f"Frames: {[p.name for p in selected_frames]}")
        print(f"Num subtasks: {len(subtasks)}")

        for frame_path in selected_frames:
            try:
                image = Image.open(frame_path).convert("RGB")
            except Exception as e:
                print(f"[WARN] Failed to open {frame_path}: {e}")
                continue

            state = processor.set_image(image)
            stem = frame_path.stem

            for sid, st in enumerate(subtasks):
                mo_prompt = st.get("object", None)
                mp_prompt = st.get("target", None)
                relation = st.get("relation", "unknown")

                print(f"  Subtask {sid}: Mo={mo_prompt} | Mp={mp_prompt} | rel={relation}")

                mo_mask, mo_box, mo_score = infer_one_prompt(
                    processor=processor,
                    state=state,
                    prompt=mo_prompt,
                    score_thres=args.score_thres,
                )
                mp_mask, mp_box, mp_score = infer_one_prompt(
                    processor=processor,
                    state=state,
                    prompt=mp_prompt,
                    score_thres=args.score_thres,
                )

                save_binary_mask(mo_mask, ep_out / f"{stem}_subtask{sid:02d}_mo.png")
                save_binary_mask(mp_mask, ep_out / f"{stem}_subtask{sid:02d}_mp.png")

                make_overlay(
                    image=image,
                    mo_mask=mo_mask,
                    mp_mask=mp_mask,
                    mo_box=mo_box,
                    mp_box=mp_box,
                    mo_score=mo_score,
                    mp_score=mp_score,
                    mo_prompt=mo_prompt,
                    mp_prompt=mp_prompt,
                    out_path=ep_out / f"{stem}_subtask{sid:02d}_overlay.png",
                )

                save_json(
                    {
                        "task": parsed.get("task", instruction),
                        "frame_path": str(frame_path),
                        "camera_key": cam_name,
                        "subtask_id": sid,
                        "object_prompt": mo_prompt,
                        "target_prompt": mp_prompt,
                        "relation": relation,
                        "mo_score": mo_score,
                        "mp_score": mp_score,
                        "mo_box": mo_box.tolist() if mo_box is not None else None,
                        "mp_box": mp_box.tolist() if mp_box is not None else None,
                        "mo_mask_path": str(ep_out / f"{stem}_subtask{sid:02d}_mo.png") if mo_mask is not None else None,
                        "mp_mask_path": str(ep_out / f"{stem}_subtask{sid:02d}_mp.png") if mp_mask is not None else None,
                        "overlay_path": str(ep_out / f"{stem}_subtask{sid:02d}_overlay.png"),
                    },
                    ep_out / f"{stem}_subtask{sid:02d}_meta.json",
                )

    print("\nDone.")


if __name__ == "__main__":
    main()


# export HF_HOME=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache
# export HUGGINGFACE_HUB_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache/hub
# export TRANSFORMERS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_cache/transformers
# export HF_DATASETS_CACHE=/projects/surgical-video-digital-twin/pretrain_params/cwz/hf_datasets
# export LOG_LEVEL=INFO

# hf auth login
# hf auth whoami

# python /home/wcheng31/IPCAI2026/sam3/run_llm_sam3_pipeline.py \
#   --data-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/data4sam3 \
#   --out-root /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/sam3_results \
#   --camera-key observation.images.image \
#   --frame-mode first \
#   --llm-model Qwen/Qwen2.5-1.5B-Instruct \
#   --skip-llm-if-exists 


#   --max-episodes 50
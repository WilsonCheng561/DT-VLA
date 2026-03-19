#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import json
import argparse
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

# -----------------------------
# Optional LLM
# -----------------------------
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
except Exception:
    torch = None
    AutoTokenizer = None
    AutoModelForCausalLM = None


KNOWN_OBJECTS = [
    "middle drawer",
    "top drawer",
    "bottom drawer",
    "left plate",
    "right plate",
    "back compartment",
    "wooden cabinet",
    "yellow and white mug",
    "white mug",
    "yellow mug",
    "black bowl",
    "cream cheese box",
    "alphabet soup",
    "bbq sauce",
    "cookie box",
    "chocolate pudding",
    "orange juice",
    "salad dressing",
    "tomato sauce",
    "wine bottle",
    "moka pot",
    "microwave",
    "cabinet",
    "bowl",
    "plate",
    "ramekin",
    "book",
    "caddy",
    "butter",
    "cream cheese",
    "ketchup",
    "milk",
    "stove",
    "rack",
    "basket",
]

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
"""


# ============================================================
# basic io
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_image(path: str) -> np.ndarray:
    return np.array(Image.open(path))


def save_image(path: str, arr: np.ndarray) -> None:
    ensure_dir(os.path.dirname(path))
    Image.fromarray(arr).save(path)


def slugify(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:120]


def deterministic_color(idx: int) -> Tuple[int, int, int]:
    return (
        int((37 * idx + 17) % 255),
        int((67 * idx + 71) % 255),
        int((97 * idx + 131) % 255),
    )


# ============================================================
# semantic helpers
# ============================================================

def canonicalize_body_name(body_name: str) -> str:
    s = body_name.lower().strip()

    # remove common suffixes first
    s = re.sub(r"_main$", "", s)
    s = re.sub(r"_[0-9]+$", "", s)

    # precise object names first (more specific before generic)
    precise_replacements = [
        ("yellow_and_white_mug", "yellow and white mug"),
        ("yellow_white_mug", "yellow and white mug"),
        ("white_yellow_mug", "yellow and white mug"),

        ("yellow_mug", "yellow mug"),
        ("white_mug", "white mug"),

        ("cream_cheese_box", "cream cheese box"),
        ("cream_cheese", "cream cheese"),

        ("akita_black_bowl", "black bowl"),
        ("black_bowl", "black bowl"),

        ("glazed_rim_porcelain_ramekin", "ramekin"),
        ("flat_stove", "stove"),
        ("wooden_cabinet", "wooden cabinet"),

        ("alphabet_soup", "alphabet soup"),
        ("bbq_sauce", "bbq sauce"),
        ("tomato_sauce", "tomato sauce"),
        ("orange_juice", "orange juice"),
        ("salad_dressing", "salad dressing"),
        ("chocolate_pudding", "chocolate pudding"),
        ("wine_bottle", "wine bottle"),
        ("moka_pot", "moka pot"),

        ("cookie_box", "cookie box"),
        ("cookies", "cookie box"),
    ]

    for a, b in precise_replacements:
        if a in s:
            return b

    # then generic categories
    generic_replacements = [
        ("microwave", "microwave"),
        ("basket", "basket"),
        ("rack", "rack"),
        ("caddy", "caddy"),
        ("cabinet", "cabinet"),
        ("drawer", "drawer"),
        ("plate", "plate"),
        ("ramekin", "ramekin"),
        ("book", "book"),
        ("butter", "butter"),
        ("milk", "milk"),
        ("ketchup", "ketchup"),
        ("stove", "stove"),
        ("bowl", "bowl"),
        ("mug", "mug"),
    ]

    for a, b in generic_replacements:
        if a in s:
            return b

    s = s.replace("_", " ").strip()
    return s


def is_precise_object_name(name: str) -> bool:
    """
    Objects that should NOT be matched by broad substring/category rules.
    """
    if name is None:
        return False
    s = name.lower().strip()
    precise_names = {
        "yellow and white mug",
        "white mug",
        "yellow mug",
        "black bowl",
        "cream cheese box",
        "cookie box",
        "alphabet soup",
        "bbq sauce",
        "chocolate pudding",
        "orange juice",
        "salad dressing",
        "tomato sauce",
        "wine bottle",
        "moka pot",
    }
    return s in precise_names


def object_category_name(name: str) -> str:
    """
    Map a specific object to its generic category when needed.
    """
    if name is None:
        return ""
    s = name.lower().strip()

    if "mug" in s:
        return "mug"
    if "plate" in s:
        return "plate"
    if "drawer" in s:
        return "drawer"
    if "cabinet" in s:
        return "cabinet"
    if "bowl" in s:
        return "bowl"

    return s


def build_geom_body_mapping(camera_info: dict) -> Dict[int, Dict[str, object]]:
    mapping = {}
    geom_table = camera_info.get("geom_table", [])
    for row in geom_table:
        gid = int(row["geom_id"])
        mapping[gid] = {
            "geom_name": row.get("geom_name", f"geom_{gid}"),
            "body_id": int(row.get("body_id", -1)),
            "body_name": row.get("body_name", f"body_{row.get('body_id', -1)}"),
        }
    return mapping


def build_body_masks(seg_raw: np.ndarray, geom_body_map: Dict[int, Dict[str, object]]) -> Dict[str, np.ndarray]:
    body_masks: Dict[str, np.ndarray] = {}

    if seg_raw.ndim != 3 or seg_raw.shape[2] < 2:
        raise ValueError(f"Expected seg_raw shape (H,W,2+) for MuJoCo segmentation, got {seg_raw.shape}")

    obj_type = seg_raw[..., 0]
    obj_id = seg_raw[..., 1]
    geom_mask = (obj_type == 5)

    for gid in np.unique(obj_id[geom_mask]):
        gid = int(gid)
        if gid not in geom_body_map:
            continue
        body_name = str(geom_body_map[gid]["body_name"])
        mask = geom_mask & (obj_id == gid)
        if body_name not in body_masks:
            body_masks[body_name] = np.zeros(mask.shape, dtype=bool)
        body_masks[body_name] |= mask

    return body_masks


def mask_centroid(mask: np.ndarray) -> Optional[Tuple[int, int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.mean()), int(ys.mean())


def mask_bbox(mask: np.ndarray) -> Optional[List[int]]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def colorize_seg_instances(seg_raw: np.ndarray) -> np.ndarray:
    H, W = seg_raw.shape[:2]
    out = np.zeros((H, W, 3), dtype=np.uint8)

    obj_type = seg_raw[..., 0]
    obj_id = seg_raw[..., 1]

    geom_mask = (obj_type == 5)
    for gid in np.unique(obj_id[geom_mask]):
        gid = int(gid)
        out[geom_mask & (obj_id == gid)] = np.array(deterministic_color(gid), dtype=np.uint8)

    site_mask = (obj_type == 6)
    out[site_mask] = np.array([180, 180, 180], dtype=np.uint8)
    return out

def overlay(base: np.ndarray, top: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = (1.0 - alpha) * base.astype(np.float32) + alpha * top.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def object_matches_semantic(task_obj: str, semantic_name: str) -> bool:
    if task_obj is None or semantic_name is None:
        return False

    a = task_obj.lower().strip()
    b = semantic_name.lower().strip()

    # exact always wins
    if a == b:
        return True

    # precise objects must stay precise
    # e.g. white mug != mug, yellow and white mug != mug, white mug != yellow mug
    if is_precise_object_name(a):
        return False

    # special alias handling for category-like objects / regions
    alias_pairs = [
        ("wooden cabinet", "cabinet"),
        ("black bowl", "bowl"),
        ("cream cheese box", "cream cheese"),
        ("middle drawer", "drawer"),
        ("top drawer", "drawer"),
        ("bottom drawer", "drawer"),
        ("left plate", "plate"),
        ("right plate", "plate"),
        ("cookie box", "cookies"),
    ]
    for x, y in alias_pairs:
        if (a == x and b == y) or (a == y and b == x):
            return True

    # for category-like objects, allow category match
    a_cat = object_category_name(a)
    b_cat = object_category_name(b)

    if a_cat == b_cat and a_cat in {"plate", "drawer", "cabinet", "bowl"}:
        return True

    # conservative substring fallback only for non-precise, non-mug generic cases
    if a_cat in {"plate", "drawer", "cabinet", "bowl"}:
        if a in b or b in a:
            return True

    return False


def merge_masks(masks: List[np.ndarray]) -> Optional[np.ndarray]:
    if not masks:
        return None
    out = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        out |= m
    return out


def find_matching_body_masks(
    body_masks: Dict[str, np.ndarray],
    query_obj: str,
    min_pixels: int = 40,
) -> Dict[str, object]:
    """
    Return one query object match:
      {
        "matched_body_names": [...],
        "matched_masks": [...],
        "mask": merged mask or None,
        "pixel_count": int,
      }
    """
    matched_body_names = []
    matched_masks = []

    if query_obj is None:
        return {
            "matched_body_names": [],
            "matched_masks": [],
            "mask": None,
            "pixel_count": 0,
        }

    query_obj = query_obj.lower().strip()

    # --------------------------------------------------------
    # special case 1: left/right plate
    # --------------------------------------------------------
    if query_obj in {"left plate", "right plate"}:
        plate_candidates = []
        for body_name, mask in body_masks.items():
            if int(mask.sum()) < min_pixels:
                continue
            sem = canonicalize_body_name(body_name)
            if object_matches_semantic("plate", sem):
                c = mask_centroid(mask)
                if c is None:
                    continue
                cx, cy = c
                plate_candidates.append((cx, body_name, mask))

        if plate_candidates:
            plate_candidates = sorted(plate_candidates, key=lambda x: x[0])
            if query_obj == "left plate":
                _, chosen_body_name, chosen_mask = plate_candidates[0]
            else:
                _, chosen_body_name, chosen_mask = plate_candidates[-1]
            matched_body_names = [chosen_body_name]
            matched_masks = [chosen_mask]

    # --------------------------------------------------------
    # special case 2: top/middle/bottom drawer
    # --------------------------------------------------------
    elif query_obj in {"top drawer", "middle drawer", "bottom drawer"}:
        drawer_candidates = []
        for body_name, mask in body_masks.items():
            if int(mask.sum()) < min_pixels:
                continue
            sem = canonicalize_body_name(body_name)
            if object_matches_semantic("drawer", sem):
                c = mask_centroid(mask)
                if c is None:
                    continue
                cx, cy = c
                drawer_candidates.append((cy, body_name, mask))

        if drawer_candidates:
            drawer_candidates = sorted(drawer_candidates, key=lambda x: x[0])  # top -> bottom by y
            if query_obj == "top drawer":
                _, chosen_body_name, chosen_mask = drawer_candidates[0]
            elif query_obj == "bottom drawer":
                _, chosen_body_name, chosen_mask = drawer_candidates[-1]
            else:
                mid_idx = len(drawer_candidates) // 2
                _, chosen_body_name, chosen_mask = drawer_candidates[mid_idx]

            matched_body_names = [chosen_body_name]
            matched_masks = [chosen_mask]

    # --------------------------------------------------------
    # special case 3: precise objects (especially mugs)
    # must only match exact canonical semantic name
    # --------------------------------------------------------
    elif is_precise_object_name(query_obj):
        for body_name, mask in body_masks.items():
            if int(mask.sum()) < min_pixels:
                continue

            sem = canonicalize_body_name(body_name)

            # precise strict matching only
            if sem == query_obj:
                matched_body_names.append(body_name)
                matched_masks.append(mask)

    # --------------------------------------------------------
    # generic fallback
    # --------------------------------------------------------
    else:
        for body_name, mask in body_masks.items():
            if int(mask.sum()) < min_pixels:
                continue

            sem = canonicalize_body_name(body_name)
            if object_matches_semantic(query_obj, sem):
                matched_body_names.append(body_name)
                matched_masks.append(mask)

    merged = merge_masks(matched_masks)

    return {
        "matched_body_names": matched_body_names,
        "matched_masks": matched_masks,
        "mask": merged,
        "pixel_count": int(merged.sum()) if merged is not None else 0,
    }


# ============================================================
# task parsing
# ============================================================

def instruction_from_task(task: str) -> str:
    task = task.strip()
    task = task.replace("_", " ")
    task = re.sub(r"\s+", " ", task).strip()
    return task


def parse_instruction_rule_based(task: str) -> dict[str, Any]:
    """
    Fallback parser.
    """
    text = instruction_from_task(task).lower()

    # common special case:
    # put the white mug on the left plate and put the yellow and white mug on the right plate
    parts = [p.strip(" ,. ") for p in re.split(r"\band\b", text) if p.strip(" ,. ")]
    subtasks = []

    def resolve_target(t: str, prev: str) -> str:
        t = t.strip()
        if t != "it":
            return t
        if "stove" in prev:
            return "stove top"
        if "microwave" in prev:
            return "microwave"
        if "drawer" in prev:
            return "drawer"
        if "cabinet" in prev:
            return "cabinet"
        return t

    def parse_clause(clause: str, prev_text: str) -> Optional[dict]:
        # put X on Y
        m = re.search(r"put (?:the )?(.*?) on (?:the )?(.*)", clause)
        if m:
            return {"object": m.group(1).strip(), "target": resolve_target(m.group(2).strip(), prev_text), "relation": "on"}

        # put X in Y
        m = re.search(r"put (?:the )?(.*?) in (?:the )?(.*)", clause)
        if m:
            return {"object": m.group(1).strip(), "target": resolve_target(m.group(2).strip(), prev_text), "relation": "in"}

        # place it on Y
        m = re.search(r"place (?:it|the .*?) on (?:the )?(.*)", clause)
        if m:
            obj = None
            mo = re.search(r"pick up (?:the )?(.*?)(?: and|$)", prev_text + " " + clause)
            if not mo:
                mo = re.search(r"pick (?:the )?(.*?)(?: and|$)", prev_text + " " + clause)
            if mo:
                obj = mo.group(1).strip()
            return {"object": obj, "target": resolve_target(m.group(1).strip(), prev_text), "relation": "on"}

        # place it in Y
        m = re.search(r"place (?:it|the .*?) in (?:the )?(.*)", clause)
        if m:
            obj = None
            mo = re.search(r"pick up (?:the )?(.*?)(?: and|$)", prev_text + " " + clause)
            if not mo:
                mo = re.search(r"pick (?:the )?(.*?)(?: and|$)", prev_text + " " + clause)
            if mo:
                obj = mo.group(1).strip()
            return {"object": obj, "target": resolve_target(m.group(1).strip(), prev_text), "relation": "in"}

        # turn on stove + put moka pot on it
        m = re.search(r"turn on (?:the )?(.*)", clause)
        if m:
            obj = m.group(1).strip()
            if "stove" in obj:
                return {"object": "stove knob", "target": "stove", "relation": "turn_on"}
            return {"object": obj, "target": obj, "relation": "turn_on"}

        m = re.search(r"turn off (?:the )?(.*)", clause)
        if m:
            obj = m.group(1).strip()
            if "stove" in obj:
                return {"object": "stove knob", "target": "stove", "relation": "turn_off"}
            return {"object": obj, "target": obj, "relation": "turn_off"}

        m = re.search(r"open (?:the )?(.*)", clause)
        if m:
            obj = m.group(1).strip()
            return {"object": obj, "target": obj, "relation": "open"}

        m = re.search(r"close (?:the )?(.*)", clause)
        if m:
            obj = m.group(1).strip()
            return {"object": obj, "target": obj, "relation": "close"}

        return None

    prev = ""
    for p in parts:
        st = parse_clause(p, prev)
        if st is not None:
            subtasks.append(st)
        prev = (prev + " " + p).strip()

    # fallback for things like "put both A and B in basket"
    if len(subtasks) == 0:
        m = re.search(r"put both (.*?) and (.*?) in (?:the )?(.*)", text)
        if m:
            subtasks.append({"object": m.group(1).strip(), "target": m.group(3).strip(), "relation": "in"})
            subtasks.append({"object": m.group(2).strip(), "target": m.group(3).strip(), "relation": "in"})

    # last fallback
    if len(subtasks) == 0:
        subtasks.append({"object": None, "target": None, "relation": "unknown"})

    return {
        "task": instruction_from_task(task),
        "subtasks": subtasks,
        "parser": "rule_based",
    }


def load_local_llm(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch and torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    return tokenizer, model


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
        return json.loads(text[l:r+1])

    raise ValueError(f"Could not parse JSON from model output:\n{text}")


def parse_instruction_with_llm(task: str, tokenizer, model) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Task instruction:\n{instruction_from_task(task)}\n\nReturn JSON only.\n"},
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
            max_new_tokens=256,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.eos_token_id,
        )

    gen_ids = outputs[0][inputs["input_ids"].shape[1]:]
    gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    data = extract_json(gen_text)

    subtasks = []
    for st in data.get("subtasks", []):
        if not isinstance(st, dict):
            continue
        subtasks.append(
            {
                "object": str(st.get("object", "")).strip() or None,
                "target": str(st.get("target", "")).strip() or None,
                "relation": str(st.get("relation", "unknown")).strip() or "unknown",
            }
        )

    if len(subtasks) == 0:
        raise ValueError("LLM returned empty subtasks.")

    return {
        "task": instruction_from_task(task),
        "subtasks": subtasks,
        "raw_model_output": gen_text,
        "parser": "llm",
    }


def parse_task_into_subtasks(task: str, use_llm: bool, llm_model_name: str) -> dict[str, Any]:
    if use_llm:
        if AutoTokenizer is None or AutoModelForCausalLM is None or torch is None:
            print("[WARN] transformers/torch not available, fallback to rule-based parser.")
            return parse_instruction_rule_based(task)
        try:
            tokenizer, model = load_local_llm(llm_model_name)
            return parse_instruction_with_llm(task, tokenizer, model)
        except Exception as e:
            print(f"[WARN] LLM parse failed: {e}")
            return parse_instruction_rule_based(task)
    return parse_instruction_rule_based(task)


# ============================================================
# drawing / video
# ============================================================

def draw_single_mask_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int],
    alpha: float = 0.45,
) -> np.ndarray:
    color_img = np.zeros_like(rgb, dtype=np.uint8)
    color_img[mask] = np.array(color, dtype=np.uint8)
    out = rgb.copy().astype(np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * color_img[mask].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_joint_overlay(
    rgb: np.ndarray,
    mo_mask: Optional[np.ndarray],
    mp_mask: Optional[np.ndarray],
    mo_label: Optional[str],
    mp_label: Optional[str],
) -> np.ndarray:
    out = rgb.copy()

    if mo_mask is not None:
        out = draw_single_mask_overlay(out, mo_mask, color=(220, 40, 40), alpha=0.45)
    if mp_mask is not None:
        out = draw_single_mask_overlay(out, mp_mask, color=(40, 80, 220), alpha=0.45)

    img = Image.fromarray(out)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    if mo_mask is not None:
        c = mask_centroid(mo_mask)
        if c is not None:
            x, y = c
            draw.text((x, y), f"Mo: {mo_label}", fill=(255, 255, 255), font=font)

    if mp_mask is not None:
        c = mask_centroid(mp_mask)
        if c is not None:
            x, y = c
            draw.text((x, y + 22), f"Mp: {mp_label}", fill=(255, 255, 255), font=font)

    return np.array(img)


def write_short_video(video_path: str, frames: List[np.ndarray], fps: int = 4) -> None:
    if imageio is None:
        print(f"[WARN] imageio not available, skip video: {video_path}")
        return
    ensure_dir(os.path.dirname(video_path))
    with imageio.get_writer(video_path, fps=fps) as writer:
        for fr in frames:
            writer.append_data(fr)


# ============================================================
# directory search
# ============================================================

def is_render_info_dir(path: str) -> bool:
    return (
        os.path.basename(path) == "render_info" and
        os.path.isfile(os.path.join(path, "rgb.png")) and
        os.path.isfile(os.path.join(path, "seg_raw.npy")) and
        os.path.isfile(os.path.join(path, "camera_info.json"))
    )


def find_render_info_dirs(root: str) -> List[str]:
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        if is_render_info_dir(dirpath):
            found.append(dirpath)
    return sorted(found)


# ============================================================
# core
# ============================================================

def process_one_render_info_dir(
    render_dir: str,
    output_subdir: str = "subtask_init",
    min_pixels: int = 40,
    use_llm: bool = False,
    llm_model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
    repeat_frames: int = 12,
) -> None:
    rgb_path = os.path.join(render_dir, "rgb.png")
    seg_raw_path = os.path.join(render_dir, "seg_raw.npy")
    camera_info_path = os.path.join(render_dir, "camera_info.json")

    rgb = load_image(rgb_path)
    seg_raw = np.load(seg_raw_path)
    camera_info = load_json(camera_info_path)

    suite = camera_info.get("suite", "unknown_suite")
    task_id = camera_info.get("task_id", -1)
    task_name_raw = camera_info.get("task_name_raw", "")
    task_text = camera_info.get("task_text", "")
    task_root_dir = camera_info.get("task_root_dir", os.path.dirname(render_dir))

    out_dir = os.path.join(task_root_dir, output_subdir)
    ensure_dir(out_dir)

    geom_body_map = build_geom_body_mapping(camera_info)
    body_masks = build_body_masks(seg_raw, geom_body_map) if geom_body_map else {}

    # parse into subtasks
    parsed = parse_task_into_subtasks(
        task=task_text,
        use_llm=use_llm,
        llm_model_name=llm_model_name,
    )
    subtasks = parsed.get("subtasks", [])

    global_report = {
        "render_dir": render_dir,
        "task_dir": task_root_dir,
        "suite": suite,
        "task_id": task_id,
        "task_name_raw": task_name_raw,
        "task_text": task_text,
        "parser": parsed.get("parser", "unknown"),
        "subtasks": [],
    }

    save_image(os.path.join(out_dir, "rgb.png"), rgb)
    save_image(os.path.join(out_dir, "seg_vis.png"), colorize_seg_instances(seg_raw))

    for sid, st in enumerate(subtasks):
        st_dir = os.path.join(out_dir, f"subtask_{sid:02d}")
        ensure_dir(st_dir)

        mo_name = st.get("object", None)
        mp_name = st.get("target", None)
        relation = st.get("relation", "unknown")

        mo_info = find_matching_body_masks(body_masks, mo_name, min_pixels=min_pixels) if mo_name else {
            "matched_body_names": [], "matched_masks": [], "mask": None, "pixel_count": 0
        }
        mp_info = find_matching_body_masks(body_masks, mp_name, min_pixels=min_pixels) if mp_name else {
            "matched_body_names": [], "matched_masks": [], "mask": None, "pixel_count": 0
        }

        mo_mask = mo_info["mask"]
        mp_mask = mp_info["mask"]

        mo_bbox = mask_bbox(mo_mask) if mo_mask is not None else None
        mp_bbox = mask_bbox(mp_mask) if mp_mask is not None else None
        mo_point = list(mask_centroid(mo_mask)) if mo_mask is not None and mask_centroid(mo_mask) is not None else None
        mp_point = list(mask_centroid(mp_mask)) if mp_mask is not None and mask_centroid(mp_mask) is not None else None

        if mo_mask is not None:
            save_image(os.path.join(st_dir, "mo_mask.png"), (mo_mask.astype(np.uint8) * 255))
            save_image(os.path.join(st_dir, "mo_overlay.png"),
                       draw_single_mask_overlay(rgb, mo_mask, color=(220, 40, 40), alpha=0.45))

        if mp_mask is not None:
            save_image(os.path.join(st_dir, "mp_mask.png"), (mp_mask.astype(np.uint8) * 255))
            save_image(os.path.join(st_dir, "mp_overlay.png"),
                       draw_single_mask_overlay(rgb, mp_mask, color=(40, 80, 220), alpha=0.45))

        joint = draw_joint_overlay(
            rgb=rgb,
            mo_mask=mo_mask,
            mp_mask=mp_mask,
            mo_label=mo_name,
            mp_label=mp_name,
        )
        save_image(os.path.join(st_dir, "joint_overlay.png"), joint)

        # generate a short init video by repeating the first frame overlay
        write_short_video(
            os.path.join(st_dir, "subtask_init.mp4"),
            [joint for _ in range(repeat_frames)],
            fps=4,
        )

        subtask_report = {
            "subtask_id": sid,
            "object": mo_name,
            "target": mp_name,
            "relation": relation,
            "mo": {
                "semantic_name": mo_name,
                "matched_body_names": mo_info["matched_body_names"],
                "pixel_count": mo_info["pixel_count"],
                "bbox_xyxy": mo_bbox,
                "point_xy": mo_point,
                "mask_file": "mo_mask.png" if mo_mask is not None else None,
                "overlay_file": "mo_overlay.png" if mo_mask is not None else None,
            },
            "mp": {
                "semantic_name": mp_name,
                "matched_body_names": mp_info["matched_body_names"],
                "pixel_count": mp_info["pixel_count"],
                "bbox_xyxy": mp_bbox,
                "point_xy": mp_point,
                "mask_file": "mp_mask.png" if mp_mask is not None else None,
                "overlay_file": "mp_overlay.png" if mp_mask is not None else None,
            },
            "joint_overlay_file": "joint_overlay.png",
            "init_video_file": "subtask_init.mp4",
        }

        save_json(os.path.join(st_dir, "subtask_report.json"), subtask_report)
        global_report["subtasks"].append(subtask_report)

    save_json(os.path.join(out_dir, "all_subtasks_report.json"), global_report)

    print(f"[DONE] subtask init written to: {out_dir}")
    print(f"       suite={suite} task_id={task_id}")
    print(f"       task={task_text}")
    print(f"       num_subtasks={len(subtasks)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=str,
        default="/projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40",
        help="Either one render_info directory, or a root directory containing many task folders with render_info subdirs.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="subtask_init",
        help="Write outputs into <task_dir>/<output_subdir>/",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="If set, recursively process all render_info directories under --input-dir.",
    )
    parser.add_argument(
        "--min-pixels",
        type=int,
        default=40,
        help="Minimum pixels for a body mask to be considered.",
    )
    parser.add_argument(
        "--use-llm",
        action="store_true",
        help="Use local LLM to split task into subtasks. Fallback to rule-based if failed.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
    )
    parser.add_argument(
        "--repeat-frames",
        type=int,
        default=12,
        help="How many repeated frames to use when writing subtask init mp4.",
    )
    args = parser.parse_args()

    if args.recursive:
        render_dirs = find_render_info_dirs(args.input_dir)
        print(f"[INFO] found {len(render_dirs)} render_info dirs under: {args.input_dir}")
        for render_dir in render_dirs:
            process_one_render_info_dir(
                render_dir=render_dir,
                output_subdir=args.output_subdir,
                min_pixels=args.min_pixels,
                use_llm=args.use_llm,
                llm_model_name=args.llm_model,
                repeat_frames=args.repeat_frames,
            )
    else:
        if not is_render_info_dir(args.input_dir):
            raise FileNotFoundError(
                f"--input-dir does not look like a render_info directory: {args.input_dir}"
            )
        process_one_render_info_dir(
            render_dir=args.input_dir,
            output_subdir=args.output_subdir,
            min_pixels=args.min_pixels,
            use_llm=args.use_llm,
            llm_model_name=args.llm_model,
            repeat_frames=args.repeat_frames,
        )


if __name__ == "__main__":
    main()


# 单个 task
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_submask.py \
#   --input-dir /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40/libero_10/task_00_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket/render_info \
#   --use-llm
#
# 全部递归
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_submask.py \
#   --input-dir /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --recursive \
#   --use-llm
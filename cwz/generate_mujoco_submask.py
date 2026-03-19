#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import json
import shutil
import argparse
from typing import Dict, List, Tuple, Optional, Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


# ============================================================
# Fixed task library
# ============================================================

TASK_LIBRARY = [
    "open the middle drawer of the cabinet",
    "open the top drawer and put the bowl inside",
    "pick up the alphabet soup and place it in the basket",
    "pick up the bbq sauce and place it in the basket",
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
    "pick up the black bowl from table center and place it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "pick up the black bowl next to the cookie box and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate",
    "pick up the book and place it in the back compartment of the caddy",
    "pick up the butter and place it in the basket",
    "pick up the chocolate pudding and place it in the basket",
    "pick up the cream cheese and place it in the basket",
    "pick up the ketchup and place it in the basket",
    "pick up the milk and place it in the basket",
    "pick up the orange juice and place it in the basket",
    "pick up the salad dressing and place it in the basket",
    "pick up the tomato sauce and place it in the basket",
    "push the plate to the front of the stove",
    "put both moka pots on the stove",
    "put both the alphabet soup and the cream cheese box in the basket",
    "put both the alphabet soup and the tomato sauce in the basket",
    "put both the cream cheese box and the butter in the basket",
    "put the black bowl in the bottom drawer of the cabinet and close it",
    "put the bowl on the plate",
    "put the bowl on the stove",
    "put the bowl on top of the cabinet",
    "put the cream cheese in the bowl",
    "put the white mug on the left plate and put the yellow and white mug on the right plate",
    "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    "put the wine bottle on the rack",
    "put the wine bottle on top of the cabinet",
    "put the yellow and white mug in the microwave and close it",
    "turn on the stove",
    "turn on the stove and put the moka pot on it",
]

OBJECT_VOCAB = sorted({
    "alphabet soup",
    "bbq sauce",
    "black bowl",
    "book",
    "bowl",
    "butter",
    "chocolate pudding",
    "cream cheese",
    "cream cheese box",
    "cookie box",
    "ketchup",
    "milk",
    "moka pot",
    "orange juice",
    "plate",
    "salad dressing",
    "tomato sauce",
    "white mug",
    "yellow and white mug",
    "wine bottle",
    "stove knob",
    "top drawer",
    "middle drawer",
    "bottom drawer",
    "microwave",
    "cabinet",
})

TARGET_VOCAB = sorted({
    "basket",
    "plate",
    "left plate",
    "right plate",
    "stove",
    "front of the stove",
    "back compartment of the caddy",
    "top of the cabinet",
    "bottom drawer",
    "middle drawer",
    "top drawer",
    "bowl",
    "microwave",
    "rack",
    "cabinet",
    "right of the plate",
    "left of the plate",
})

RELATION_VOCAB = [
    "on",
    "in",
    "left_of",
    "right_of",
    "front_of",
    "back_of",
    "next_to",
    "between",
    "turn_on",
    "turn_off",
    "open",
    "close",
    "unknown",
]


SYSTEM_PROMPT = f"""You are an information extraction engine for robot manipulation tasks.

You must decompose ONE task into atomic subtasks.

Return JSON only with this exact schema:
{{
  "task": "<original instruction>",
  "subtasks": [
    {{
      "object": "...",
      "target": "...",
      "relation": "..."
    }}
  ]
}}

Hard constraints:
1. Output JSON only. No markdown.
2. Preserve the original task string exactly in the "task" field.
3. Every object must be chosen ONLY from this object vocabulary:
{json.dumps(OBJECT_VOCAB, ensure_ascii=False)}

4. Every target must be chosen ONLY from this target vocabulary:
{json.dumps(TARGET_VOCAB, ensure_ascii=False)}

5. Every relation must be chosen ONLY from:
{json.dumps(RELATION_VOCAB, ensure_ascii=False)}

6. Split multi-step commands into multiple subtasks.
7. Resolve pronouns like "it" using context.
8. For 'turn on the stove and put the moka pot on it', the second target is 'stove'.
9. For 'put the white mug on the plate and put the chocolate pudding to the right of the plate',
   create TWO subtasks, the second one must use object 'chocolate pudding' and target 'right of the plate'.
10. For 'pick up X and place it in/on Y', the object is X, the target is Y.
"""


PRECISE_INSTANCE_OBJECTS = {
    "yellow and white mug",
    "white mug",
    "black bowl",
    "cream cheese box",
    "cream cheese",
    "cookie box",
    "alphabet soup",
    "bbq sauce",
    "chocolate pudding",
    "orange juice",
    "salad dressing",
    "tomato sauce",
    "wine bottle",
    "moka pot",
    "butter",
    "book",
    "ketchup",
    "milk",
}

COMPOUND_OBJECT_ALIASES = {
    "yellow and white mug": "yellow___and___white mug",
    "alphabet soup": "alphabet___soup",
    "bbq sauce": "bbq___sauce",
    "chocolate pudding": "chocolate___pudding",
    "cream cheese box": "cream___cheese___box",
    "cream cheese": "cream___cheese",
    "orange juice": "orange___juice",
    "salad dressing": "salad___dressing",
    "tomato sauce": "tomato___sauce",
    "wine bottle": "wine___bottle",
    "moka pot": "moka___pot",
    "black bowl": "black___bowl",
    "white mug": "white___mug",
    "cookie box": "cookie___box",
}

BODY_ALIASES = {
    "alphabet soup": ["alphabet soup"],
    "bbq sauce": ["bbq sauce"],
    "black bowl": ["black bowl", "bowl"],
    "book": ["book"],
    "bowl": ["bowl"],
    "butter": ["butter"],
    "chocolate pudding": ["chocolate pudding"],
    "cream cheese": ["cream cheese", "cream cheese box"],
    "cream cheese box": ["cream cheese box", "cream cheese"],
    "cookie box": ["cookie box"],
    "ketchup": ["ketchup"],
    "milk": ["milk"],
    "moka pot": ["moka pot"],
    "orange juice": ["orange juice"],
    "plate": ["plate"],
    "salad dressing": ["salad dressing"],
    "tomato sauce": ["tomato sauce"],
    "white mug": ["white mug"],
    "yellow and white mug": ["yellow and white mug"],
    "wine bottle": ["wine bottle"],
    "microwave": ["microwave"],
    "cabinet": ["cabinet", "wooden cabinet"],
    "stove": ["stove"],
    "rack": ["rack"],
    "basket": ["basket"],
    "caddy": ["caddy"],
    "ramekin": ["ramekin"],
    "top drawer": ["drawer"],
    "middle drawer": ["drawer"],
    "bottom drawer": ["drawer"],
}


# ============================================================
# basic io
# ============================================================

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def reset_dir(path: str) -> None:
    if os.path.isdir(path):
        shutil.rmtree(path)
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


def deterministic_color(idx: int) -> Tuple[int, int, int]:
    return (
        int((37 * idx + 17) % 255),
        int((67 * idx + 71) % 255),
        int((97 * idx + 131) % 255),
    )


# ============================================================
# text helpers
# ============================================================

def normalize_name_for_match(name: Optional[str]) -> str:
    if name is None:
        return ""
    s = name.lower().strip()
    s = s.replace("_", " ")
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = s.replace("inside", "in")
    s = s.replace("onto", "on")
    s = s.replace("to the right of", "right of")
    s = s.replace("to the left of", "left of")
    s = s.replace("on top of", "top of")
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def protect_compound_names(text: str) -> str:
    out = text
    for k, v in COMPOUND_OBJECT_ALIASES.items():
        out = out.replace(k, v)
    return out


def restore_compound_names(text: str) -> str:
    out = text
    for k, v in COMPOUND_OBJECT_ALIASES.items():
        out = out.replace(v, k)
    return out


def instruction_from_task(task: str) -> str:
    task = task.strip()
    task = task.replace("_", " ")
    task = re.sub(r"\s+", " ", task).strip()
    return task


def normalize_task_key(task: str) -> str:
    return normalize_name_for_match(instruction_from_task(task))


def singularize_object_name(name: Optional[str]) -> Optional[str]:
    if name is None:
        return None
    s = normalize_name_for_match(name)
    manual = {
        "moka pots": "moka pot",
        "plates": "plate",
        "drawers": "drawer",
        "mugs": "mug",
        "bowls": "bowl",
    }
    if s in manual:
        return manual[s]
    if s.endswith("ies") and len(s) > 3:
        return s[:-3] + "y"
    if s.endswith("s") and not s.endswith("ss"):
        return s[:-1]
    return s


def cleanup_object_phrase(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = restore_compound_names(s)
    s = normalize_name_for_match(s)
    s = s.replace("from table center", "").strip()
    s = s.replace("table center", "").strip()
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def cleanup_target_phrase(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = restore_compound_names(s)
    s = normalize_name_for_match(s)

    phrase_map = {
        "top of cabinet": "top of the cabinet",
        "top of the cabinet": "top of the cabinet",
        "right of plate": "right of the plate",
        "left of plate": "left of the plate",
        "front of stove": "front of the stove",
        "back compartment of caddy": "back compartment of the caddy",
    }
    s = phrase_map.get(s, s)
    return s or None


# ============================================================
# deterministic parse for fixed library
# ============================================================

def parse_known_task(task_text: str) -> Optional[List[dict]]:
    t = normalize_task_key(task_text)

    # exact fixed-library logic
    if t == "open the middle drawer of the cabinet":
        return [{"object": "middle drawer", "target": "cabinet", "relation": "open"}]

    if t == "open the top drawer and put the bowl inside":
        return [
            {"object": "top drawer", "target": "top drawer", "relation": "open"},
            {"object": "bowl", "target": "top drawer", "relation": "in"},
        ]

    m = re.match(r"pick up (.*?) and place it in the basket$", t)
    if m:
        obj = cleanup_object_phrase(m.group(1))
        return [{"object": obj, "target": "basket", "relation": "in"}]

    # --------------------------------------------------------
    # minimal fix:
    # only spatial black bowl tasks carry source_spatial_ref
    # --------------------------------------------------------
    spatial_black_bowl_ref_map = {
        "pick up the black bowl between the plate and the ramekin and place it on the plate":
            "between the plate and the ramekin",
        "pick up the black bowl from table center and place it on the plate":
            "from table center",
        "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate":
            "in the top drawer of the wooden cabinet",
        "pick up the black bowl next to the cookie box and place it on the plate":
            "next to the cookie box",
        "pick up the black bowl next to the plate and place it on the plate":
            "next to the plate",
        "pick up the black bowl next to the ramekin and place it on the plate":
            "next to the ramekin",
        "pick up the black bowl on the cookie box and place it on the plate":
            "on the cookie box",
        "pick up the black bowl on the ramekin and place it on the plate":
            "on the ramekin",
        "pick up the black bowl on the stove and place it on the plate":
            "on the stove",
        "pick up the black bowl on the wooden cabinet and place it on the plate":
            "on the wooden cabinet",
    }
    if t in spatial_black_bowl_ref_map:
        return [{
            "object": "black bowl",
            "target": "plate",
            "relation": "on",
            "source_spatial_ref": spatial_black_bowl_ref_map[t],
        }]

    m = re.match(r"pick up (.*?) and place it on the plate$", t)
    if m:
        obj = cleanup_object_phrase(m.group(1))
        return [{"object": obj, "target": "plate", "relation": "on"}]

    if t == "pick up the book and place it in the back compartment of the caddy":
        return [{"object": "book", "target": "back compartment of the caddy", "relation": "in"}]

    if t == "push the plate to the front of the stove":
        return [{"object": "plate", "target": "front of the stove", "relation": "front_of"}]

    if t == "put both moka pots on the stove":
        return [
            {"object": "moka pot", "target": "stove", "relation": "on"},
            {"object": "moka pot", "target": "stove", "relation": "on"},
        ]

    if t == "put both the alphabet soup and the cream cheese box in the basket":
        return [
            {"object": "alphabet soup", "target": "basket", "relation": "in"},
            {"object": "cream cheese box", "target": "basket", "relation": "in"},
        ]

    if t == "put both the alphabet soup and the tomato sauce in the basket":
        return [
            {"object": "alphabet soup", "target": "basket", "relation": "in"},
            {"object": "tomato sauce", "target": "basket", "relation": "in"},
        ]

    if t == "put both the cream cheese box and the butter in the basket":
        return [
            {"object": "cream cheese box", "target": "basket", "relation": "in"},
            {"object": "butter", "target": "basket", "relation": "in"},
        ]

    if t == "put the black bowl in the bottom drawer of the cabinet and close it":
        return [
            {"object": "black bowl", "target": "cabinet", "relation": "in"},
            {"object": "cabinet", "target": "cabinet", "relation": "close"},
        ]

    if t == "put the bowl on the plate":
        return [{"object": "bowl", "target": "plate", "relation": "on"}]

    if t == "put the bowl on the stove":
        return [{"object": "bowl", "target": "stove", "relation": "on"}]

    if t == "put the bowl on top of the cabinet":
        return [{"object": "bowl", "target": "top of the cabinet", "relation": "on"}]

    if t == "put the cream cheese in the bowl":
        return [{"object": "cream cheese", "target": "bowl", "relation": "in"}]

    if t == "put the white mug on the left plate and put the yellow and white mug on the right plate":
        return [
            {"object": "white mug", "target": "left plate", "relation": "on"},
            {"object": "yellow and white mug", "target": "right plate", "relation": "on"},
        ]

    if t == "put the white mug on the plate and put the chocolate pudding to the right of the plate":
        return [
            {"object": "white mug", "target": "plate", "relation": "on"},
            {"object": "chocolate pudding", "target": "right of the plate", "relation": "right_of"},
        ]

    if t == "put the wine bottle on the rack":
        return [{"object": "wine bottle", "target": "rack", "relation": "on"}]

    if t == "put the wine bottle on top of the cabinet":
        return [{"object": "wine bottle", "target": "top of the cabinet", "relation": "on"}]

    if t == "put the yellow and white mug in the microwave and close it":
        return [
            {"object": "yellow and white mug", "target": "microwave", "relation": "in"},
            {"object": "microwave", "target": "microwave", "relation": "close"},
        ]

    if t == "turn on the stove":
        return [{"object": "stove knob", "target": "stove", "relation": "turn_on"}]

    if t == "turn on the stove and put the moka pot on it":
        return [
            {"object": "stove knob", "target": "stove", "relation": "turn_on"},
            {"object": "moka pot", "target": "stove", "relation": "on"},
        ]

    return None


# ============================================================
# LLM fallback
# ============================================================

def load_local_llm(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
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
        return json.loads(text[l:r + 1])

    raise ValueError(f"Could not parse JSON from model output:\n{text}")


def normalize_llm_choice(x: Optional[str], vocab: List[str]) -> Optional[str]:
    if x is None:
        return None
    x0 = cleanup_target_phrase(x) or cleanup_object_phrase(x)
    if x0 in vocab:
        return x0

    nx = normalize_name_for_match(x)
    for v in vocab:
        if nx == normalize_name_for_match(v):
            return v
    for v in vocab:
        if nx in normalize_name_for_match(v) or normalize_name_for_match(v) in nx:
            return v
    return None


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

        obj = normalize_llm_choice(st.get("object"), OBJECT_VOCAB)
        tgt = normalize_llm_choice(st.get("target"), TARGET_VOCAB)
        rel = normalize_llm_choice(st.get("relation"), RELATION_VOCAB)

        subtasks.append({
            "object": obj,
            "target": tgt,
            "relation": rel or "unknown",
        })

    if len(subtasks) == 0:
        raise ValueError("LLM returned empty subtasks.")

    return {
        "task": instruction_from_task(task),
        "subtasks": subtasks,
        "raw_model_output": gen_text,
        "parser": "llm",
    }


def parse_task_into_subtasks(task: str, use_llm: bool, llm_model_name: str) -> dict[str, Any]:
    task_text = instruction_from_task(task)

    known = parse_known_task(task_text)
    if known is not None:
        return {
            "task": task_text,
            "subtasks": known,
            "parser": "known_task",
        }

    if use_llm:
        if AutoTokenizer is None or AutoModelForCausalLM is None or torch is None:
            raise RuntimeError("transformers/torch not available but --use-llm was requested")
        tokenizer, model = load_local_llm(llm_model_name)
        return parse_instruction_with_llm(task_text, tokenizer, model)

    raise ValueError(f"Task not covered by known library and --use-llm not enabled: {task_text}")


# ============================================================
# geometry / masks
# ============================================================

def build_geom_body_mapping(camera_info: dict) -> Dict[int, Dict[str, object]]:
    mapping = {}
    geom_table = camera_info.get("geom_table", [])
    for row in geom_table:
        gid = int(row["geom_id"])
        mapping[gid] = {
            "geom_name": str(row.get("geom_name", f"geom_{gid}")),
            "body_id": int(row.get("body_id", -1)),
            "body_name": str(row.get("body_name", f"body_{row.get('body_id', -1)}")),
        }
    return mapping


def canonicalize_body_name(body_name: str) -> str:
    s = body_name.lower().strip()
    s = re.sub(r"_main$", "", s)
    s = re.sub(r"_[0-9]+$", "", s)

    replacements = [
        ("yellow_and_white_mug", "yellow and white mug"),
        ("yellow_white_mug", "yellow and white mug"),
        ("white_yellow_mug", "yellow and white mug"),
        ("white_mug", "white mug"),
        ("moka_pot", "moka pot"),
        ("cream_cheese_box", "cream cheese box"),
        ("cream_cheese", "cream cheese"),
        ("black_bowl", "black bowl"),
        ("akita_black_bowl", "black bowl"),
        ("alphabet_soup", "alphabet soup"),
        ("bbq_sauce", "bbq sauce"),
        ("chocolate_pudding", "chocolate pudding"),
        ("orange_juice", "orange juice"),
        ("salad_dressing", "salad dressing"),
        ("tomato_sauce", "tomato sauce"),
        ("wine_bottle", "wine bottle"),
        ("cookie_box", "cookie box"),
        ("wooden_cabinet", "cabinet"),
        ("flat_stove", "stove"),
        ("glazed_rim_porcelain_ramekin", "ramekin"),
    ]
    for a, b in replacements:
        if a in s:
            return b

    generic = [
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
    for a, b in generic:
        if a in s:
            return b

    return s.replace("_", " ").strip()


def canonicalize_candidate_names(body_name: str, geom_names: List[str]) -> List[str]:
    xs = [canonicalize_body_name(body_name)]
    xs.extend(canonicalize_body_name(g) for g in geom_names)
    out = []
    seen = set()
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def build_body_masks(seg_raw: np.ndarray, geom_body_map: Dict[int, Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    body_masks: Dict[str, Dict[str, object]] = {}

    if seg_raw.ndim != 3 or seg_raw.shape[2] < 2:
        raise ValueError(f"Expected seg_raw shape (H,W,2+), got {seg_raw.shape}")

    obj_type = seg_raw[..., 0]
    obj_id = seg_raw[..., 1]
    geom_mask = (obj_type == 5)

    for gid in np.unique(obj_id[geom_mask]):
        gid = int(gid)
        if gid not in geom_body_map:
            continue

        info = geom_body_map[gid]
        body_name = str(info["body_name"])
        geom_name = str(info["geom_name"])
        mask = geom_mask & (obj_id == gid)

        if body_name not in body_masks:
            body_masks[body_name] = {
                "mask": np.zeros(mask.shape, dtype=bool),
                "geom_names": [],
                "body_name": body_name,
            }

        body_masks[body_name]["mask"] |= mask
        if geom_name not in body_masks[body_name]["geom_names"]:
            body_masks[body_name]["geom_names"].append(geom_name)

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


def merge_masks(masks: List[np.ndarray]) -> Optional[np.ndarray]:
    if not masks:
        return None
    out = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        out |= m
    return out


def colorize_seg_instances(seg_raw: np.ndarray) -> np.ndarray:
    h, w = seg_raw.shape[:2]
    out = np.zeros((h, w, 3), dtype=np.uint8)

    obj_type = seg_raw[..., 0]
    obj_id = seg_raw[..., 1]

    geom_mask = (obj_type == 5)
    for gid in np.unique(obj_id[geom_mask]):
        gid = int(gid)
        out[geom_mask & (obj_id == gid)] = np.array(deterministic_color(gid), dtype=np.uint8)

    site_mask = (obj_type == 6)
    out[site_mask] = np.array([180, 180, 180], dtype=np.uint8)
    return out


# ============================================================
# object / target matching
# ============================================================

def score_candidate(query: str, cand: str) -> int:
    q = normalize_name_for_match(query)
    c = normalize_name_for_match(cand)

    if q == c:
        return 1000

    # strict disambiguation for mugs
    if q == "white mug":
        if c == "yellow and white mug":
            return -1000
    if q == "yellow and white mug":
        if c == "white mug":
            return -1000

    if q in BODY_ALIASES and c in BODY_ALIASES[q]:
        return 950

    if q in c or c in q:
        return 700

    q_tokens = set(q.split())
    c_tokens = set(c.split())
    if q_tokens and q_tokens.issubset(c_tokens):
        return 650

    return -1000


def candidate_object_matches(
    body_masks: Dict[str, Dict[str, object]],
    query_obj: Optional[str],
    min_pixels: int = 40,
) -> List[Dict[str, Any]]:
    if query_obj is None:
        return []

    q = normalize_name_for_match(query_obj)
    cands = []

    for body_name, rec in body_masks.items():
        mask = rec["mask"]
        if int(mask.sum()) < min_pixels:
            continue

        semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])

        # --------------------------------------------------------
        # minimal fix:
        # for black bowl spatial tasks, accept ALL bowl-like instances
        # so later assign_unique_object_instances() can merge them all
        # --------------------------------------------------------
        if q == "black bowl":
            is_bowl_like = any(
                normalize_name_for_match(sem) in {"black bowl", "bowl"}
                or "bowl" in normalize_name_for_match(sem)
                for sem in semantic_candidates
            )
            if not is_bowl_like:
                continue
            best_score = 1000 if any(
                normalize_name_for_match(sem) == "black bowl"
                for sem in semantic_candidates
            ) else 900
        else:
            best_score = max(score_candidate(q, sem) for sem in semantic_candidates)
            if best_score <= 0:
                continue

        c = mask_centroid(mask)
        cx = c[0] if c is not None else 10**9
        cy = c[1] if c is not None else 10**9

        cands.append({
            "body_name": body_name,
            "mask": mask,
            "score": int(best_score),
            "cx": int(cx),
            "cy": int(cy),
            "semantic_candidates": semantic_candidates,
        })

    cands.sort(key=lambda x: (-x["score"], x["cx"], x["cy"], x["body_name"]))
    return cands

def assign_unique_object_instances(
    subtasks: List[dict],
    body_masks: Dict[str, Dict[str, object]],
    min_pixels: int = 40,
) -> List[Dict[str, object]]:
    all_candidates = []
    for st in subtasks:
        obj = st.get("object")
        cands = candidate_object_matches(body_masks, obj, min_pixels=min_pixels)
        all_candidates.append(cands)

    assigned = set()
    temp = {}

    order = list(range(len(subtasks)))
    order.sort(key=lambda i: (len(all_candidates[i]), i))

    for sid in order:
        st = subtasks[sid]
        obj = normalize_name_for_match(st.get("object"))
        tgt = normalize_name_for_match(st.get("target"))
        rel = normalize_name_for_match(st.get("relation", "unknown"))
        source_spatial_ref = st.get("source_spatial_ref", None)

        # --------------------------------------------------------
        # minimal fix:
        # ONLY spatial black bowl tasks merge all black bowl instances
        # --------------------------------------------------------
        if source_spatial_ref is not None and obj == "black bowl" and tgt == "plate" and rel == "on":
            black_bowl_body_names = []
            black_bowl_masks = []
            best_score = None

            for cand in all_candidates[sid]:
                black_bowl_body_names.append(cand["body_name"])
                black_bowl_masks.append(cand["mask"])
                if best_score is None or cand["score"] > best_score:
                    best_score = cand["score"]

            merged_mask = merge_masks(black_bowl_masks)

            temp[sid] = {
                "matched_body_names": black_bowl_body_names,
                "mask": merged_mask,
                "pixel_count": int(merged_mask.sum()) if merged_mask is not None else 0,
                "score": best_score,
            }
            continue

        chosen = None
        for cand in all_candidates[sid]:
            if cand["body_name"] not in assigned:
                chosen = cand
                break

        if chosen is None:
            temp[sid] = {
                "matched_body_names": [],
                "mask": None,
                "pixel_count": 0,
                "score": None,
            }
        else:
            assigned.add(chosen["body_name"])
            temp[sid] = {
                "matched_body_names": [chosen["body_name"]],
                "mask": chosen["mask"],
                "pixel_count": int(chosen["mask"].sum()),
                "score": chosen["score"],
            }

    return [temp[i] for i in range(len(subtasks))]


def find_matching_target_mask(
    body_masks: Dict[str, Dict[str, object]],
    query_obj: Optional[str],
    min_pixels: int = 40,
    extra_refs: Optional[str] = None,
) -> Dict[str, object]:
    if query_obj is None:
        return {"matched_body_names": [], "mask": None, "pixel_count": 0}

    matched_body_names = []
    matched_masks = []
    seen_body_names = set()

    def add_match_from_label(label: Optional[str]) -> None:
        if label is None:
            return

        q = normalize_name_for_match(label)

        local_body_names = []
        local_masks = []

        # left/right plate
        if q in {"left plate", "right plate", "right of the plate", "left of the plate"}:
            plate_candidates = []
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue

                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if not any(score_candidate("plate", s) > 0 for s in semantic_candidates):
                    continue

                c = mask_centroid(mask)
                if c is None:
                    continue
                cx, cy = c
                plate_candidates.append((cx, body_name, mask))

            if plate_candidates:
                plate_candidates.sort(key=lambda x: x[0])
                if q in {"left plate", "left of the plate"}:
                    _, bn, mk = plate_candidates[0]
                else:
                    _, bn, mk = plate_candidates[-1]
                local_body_names = [bn]
                local_masks = [mk]

        # drawers
        elif q in {"top drawer", "middle drawer", "bottom drawer"}:
            drawer_candidates = []
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue

                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if not any(score_candidate("drawer", s) > 0 for s in semantic_candidates):
                    continue

                c = mask_centroid(mask)
                if c is None:
                    continue
                cx, cy = c
                drawer_candidates.append((cy, body_name, mask))

            if drawer_candidates:
                drawer_candidates.sort(key=lambda x: x[0])
                if q == "top drawer":
                    _, bn, mk = drawer_candidates[0]
                elif q == "bottom drawer":
                    _, bn, mk = drawer_candidates[-1]
                else:
                    _, bn, mk = drawer_candidates[len(drawer_candidates) // 2]
                local_body_names = [bn]
                local_masks = [mk]

        elif q == "top of the cabinet":
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue
                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if any(score_candidate("cabinet", s) > 0 for s in semantic_candidates):
                    local_body_names.append(body_name)
                    local_masks.append(mask)

        elif q == "front of the stove":
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue
                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if any(score_candidate("stove", s) > 0 for s in semantic_candidates):
                    local_body_names.append(body_name)
                    local_masks.append(mask)

        elif q == "back compartment of the caddy":
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue
                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if any(score_candidate("caddy", s) > 0 for s in semantic_candidates):
                    local_body_names.append(body_name)
                    local_masks.append(mask)

        else:
            for body_name, rec in body_masks.items():
                mask = rec["mask"]
                if int(mask.sum()) < min_pixels:
                    continue
                semantic_candidates = canonicalize_candidate_names(body_name, rec["geom_names"])
                if max(score_candidate(q, s) for s in semantic_candidates) > 0:
                    local_body_names.append(body_name)
                    local_masks.append(mask)

        for bn, mk in zip(local_body_names, local_masks):
            if bn not in seen_body_names:
                seen_body_names.add(bn)
                matched_body_names.append(bn)
                matched_masks.append(mk)

    # first add the normal target
    add_match_from_label(query_obj)

    # --------------------------------------------------------
    # minimal fix:
    # only for spatial black bowl tasks, merge source refs into Mp
    # --------------------------------------------------------
    if extra_refs is not None:
        ref = normalize_name_for_match(extra_refs)

        if ref == "between the plate and the ramekin":
            add_match_from_label("plate")
            add_match_from_label("ramekin")
        elif ref == "next to the cookie box":
            add_match_from_label("cookie box")
        elif ref == "next to the plate":
            add_match_from_label("plate")
        elif ref == "next to the ramekin":
            add_match_from_label("ramekin")
        elif ref == "on the cookie box":
            add_match_from_label("cookie box")
        elif ref == "on the ramekin":
            add_match_from_label("ramekin")
        elif ref == "on the stove":
            add_match_from_label("stove")
        elif ref == "on the wooden cabinet":
            add_match_from_label("cabinet")
        elif ref == "in the top drawer of the wooden cabinet":
            add_match_from_label("top drawer")
            add_match_from_label("cabinet")
        elif ref == "from table center":
            pass

    merged = merge_masks(matched_masks)
    return {
        "matched_body_names": matched_body_names,
        "mask": merged,
        "pixel_count": int(merged.sum()) if merged is not None else 0,
    }


# ============================================================
# drawing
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


# ============================================================
# directory search
# ============================================================

def is_render_info_dir(path: str) -> bool:
    return (
        os.path.basename(path) == "render_info"
        and os.path.isfile(os.path.join(path, "rgb.png"))
        and os.path.isfile(os.path.join(path, "seg_raw.npy"))
        and os.path.isfile(os.path.join(path, "camera_info.json"))
    )


def find_render_info_dirs(root: str) -> List[str]:
    found = []
    for dirpath, _, _ in os.walk(root):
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
    reset_dir(out_dir)

    geom_body_map = build_geom_body_mapping(camera_info)
    body_masks = build_body_masks(seg_raw, geom_body_map) if geom_body_map else {}

    parsed = parse_task_into_subtasks(
        task=task_text,
        use_llm=use_llm,
        llm_model_name=llm_model_name,
    )
    subtasks = parsed.get("subtasks", [])

    object_assignments = assign_unique_object_instances(
        subtasks=subtasks,
        body_masks=body_masks,
        min_pixels=min_pixels,
    )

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

        mo_name = st.get("object")
        mp_name = st.get("target")
        relation = st.get("relation", "unknown")

        mo_info = object_assignments[sid]
        mp_info = find_matching_target_mask(
        body_masks=body_masks,
        query_obj=mp_name,
        min_pixels=min_pixels,
        extra_refs=st.get("source_spatial_ref", None),
        ) if mp_name else {
            "matched_body_names": [],
            "mask": None,
            "pixel_count": 0,
        }

        mo_mask = mo_info["mask"]
        mp_mask = mp_info["mask"]

        mo_bbox = mask_bbox(mo_mask) if mo_mask is not None else None
        mp_bbox = mask_bbox(mp_mask) if mp_mask is not None else None
        mo_centroid = mask_centroid(mo_mask) if mo_mask is not None else None
        mp_centroid = mask_centroid(mp_mask) if mp_mask is not None else None
        mo_point = list(mo_centroid) if mo_centroid is not None else None
        mp_point = list(mp_centroid) if mp_centroid is not None else None

        overlay = draw_joint_overlay(
            rgb=rgb,
            mo_mask=mo_mask,
            mp_mask=mp_mask,
            mo_label=mo_name,
            mp_label=mp_name,
        )
        save_image(os.path.join(st_dir, "overlay.png"), overlay)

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
                "assignment_score": mo_info.get("score"),
            },
            "mp": {
                "semantic_name": mp_name,
                "matched_body_names": mp_info["matched_body_names"],
                "pixel_count": mp_info["pixel_count"],
                "bbox_xyxy": mp_bbox,
                "point_xy": mp_point,
            },
            "overlay_file": "overlay.png",
        }

        save_json(os.path.join(st_dir, "subtask_report.json"), subtask_report)
        global_report["subtasks"].append(subtask_report)

    save_json(os.path.join(out_dir, "all_subtasks_report.json"), global_report)

    print(f"[DONE] subtask init written to: {out_dir}")
    print(f"       suite={suite} task_id={task_id}")
    print(f"       task={task_text}")
    print(f"       parser={parsed.get('parser', 'unknown')}")
    print(f"       subtasks={json.dumps(subtasks, ensure_ascii=False)}")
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
        help="Use Qwen as fallback if a task is not covered by the known task library.",
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="Qwen/Qwen2.5-1.5B-Instruct",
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
        )


if __name__ == "__main__":
    main()


# 单个 task
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_submask.py \
#   --input-dir /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40/libero_10/task_06_put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate/render_info \
#   --use-llm

# 全部递归
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_submask.py \
#   --input-dir /projects/surgical-video-digital-twin/pretrain_params/cwz/lerobot_cache/HuggingFaceVLA/libero/render_all_40 \
#   --recursive \
#   --use-llm
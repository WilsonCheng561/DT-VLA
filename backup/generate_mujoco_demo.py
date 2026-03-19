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


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> dict:
    with open(path, "r") as f:
        return json.load(f)


def save_json(path: str, obj: dict) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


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


def canonicalize_body_name(body_name: str) -> str:
    s = body_name.lower()

    replacements = [
        ("yellow_and_white_mug", "yellow and white mug"),
        ("yellow_white_mug", "yellow and white mug"),
        ("white_yellow_mug", "yellow and white mug"),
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
        ("mug", "mug"),
        ("bowl", "bowl"),
    ]

    for a, b in replacements:
        if a in s:
            return b

    s = re.sub(r"_main$", "", s)
    s = re.sub(r"_[0-9]+$", "", s)
    s = s.replace("_", " ").strip()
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


def extract_objects_from_task(task: str) -> List[str]:
    """
    Longest-match-first with span suppression.

    Special handling:
    - if 'left plate' / 'right plate' appears, keep them as separate task objects
    - if 'back compartment of the caddy' appears, only keep 'caddy'
    """
    tl = task.lower()
    matched_spans: List[Tuple[int, int]] = []
    found: List[str] = []
    ignore_objects = set()

    # Special case 1: left / right plate as explicit task objects
    for special_obj in ["left plate", "right plate"]:
        for m in re.finditer(re.escape(special_obj), tl):
            s, e = m.span()
            matched_spans.append((s, e))
            found.append(special_obj)
            ignore_objects.add("plate")
            break

    # Special case 2: do not treat back compartment as a separate object
    # when the phrase is "back compartment of the caddy"
    if "back compartment of the caddy" in tl:
        ignore_objects.add("back compartment")

    for obj in sorted(KNOWN_OBJECTS, key=len, reverse=True):
        if obj in ignore_objects:
            continue

        for m in re.finditer(re.escape(obj), tl):
            s, e = m.span()

            overlap = False
            for ss, ee in matched_spans:
                if not (e <= ss or s >= ee):
                    overlap = True
                    break

            if overlap:
                continue

            matched_spans.append((s, e))
            found.append(obj)
            break

    found = sorted(found, key=lambda x: tl.find(x))
    return found


def object_matches_semantic(task_obj: str, semantic_name: str) -> bool:
    a = task_obj.lower().strip()
    b = semantic_name.lower().strip()

    if a == b:
        return True
    if a in b or b in a:
        return True

    alias_pairs = [
        ("wooden cabinet", "cabinet"),
        ("black bowl", "bowl"),
        ("cream cheese box", "cream cheese"),
        ("middle drawer", "drawer"),
        ("top drawer", "drawer"),
        ("bottom drawer", "drawer"),
        ("left plate", "plate"),
        ("right plate", "plate"),
        ("white mug", "mug"),
        ("yellow and white mug", "mug"),
        ("cookie box", "cookies"),
    ]
    for x, y in alias_pairs:
        if (a == x and b == y) or (a == y and b == x):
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
    task_objects: List[str],
    min_pixels: int = 40,
) -> Dict[str, Dict[str, object]]:
    """
    Return:
      task_object -> {
        "matched_body_names": [...],
        "matched_masks": [np.ndarray(bool), ...],
        "mask": merged np.ndarray(bool) or None,
        "pixel_count": int,
      }
    """
    result: Dict[str, Dict[str, object]] = {}

    for obj in task_objects:
        matched_body_names = []
        matched_masks = []

        # Special handling for left plate / right plate
        if obj in {"left plate", "right plate"}:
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
                if obj == "left plate":
                    _, chosen_body_name, chosen_mask = plate_candidates[0]
                else:
                    _, chosen_body_name, chosen_mask = plate_candidates[-1]

                matched_body_names = [chosen_body_name]
                matched_masks = [chosen_mask]

        else:
            for body_name, mask in body_masks.items():
                if int(mask.sum()) < min_pixels:
                    continue

                sem = canonicalize_body_name(body_name)
                if object_matches_semantic(obj, sem):
                    matched_body_names.append(body_name)
                    matched_masks.append(mask)

        merged = merge_masks(matched_masks)

        result[obj] = {
            "matched_body_names": matched_body_names,
            "matched_masks": matched_masks,
            "mask": merged,
            "pixel_count": int(merged.sum()) if merged is not None else 0,
        }

    return result


def draw_labeled_scene(
    rgb: np.ndarray,
    body_masks: Dict[str, np.ndarray],
    highlight_objects: Optional[List[str]] = None,
    min_pixels: int = 80,
) -> np.ndarray:
    img = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    highlight_objects = highlight_objects or []

    for body_name, mask in sorted(body_masks.items(), key=lambda kv: kv[1].sum(), reverse=True):
        area = int(mask.sum())
        if area < min_pixels:
            continue

        centroid = mask_centroid(mask)
        if centroid is None:
            continue
        x, y = centroid

        semantic = canonicalize_body_name(body_name)
        is_highlight = any(object_matches_semantic(obj, semantic) for obj in highlight_objects)

        color = (220, 40, 40) if is_highlight else (40, 80, 220)
        text = semantic

        bbox = draw.textbbox((x, y), text, font=font)
        rect = [bbox[0] - 2, bbox[1] - 2, bbox[2] + 2, bbox[3] + 2]
        draw.rectangle(rect, fill=(255, 255, 255))
        draw.text((x, y), text, fill=color, font=font)

        draw.line((x - 5, y, x + 5, y), fill=color, width=2)
        draw.line((x, y - 5, x, y + 5), fill=color, width=2)

    return np.array(img)


def draw_task_object_labels(
    rgb: np.ndarray,
    task_matches: Dict[str, Dict[str, object]],
) -> np.ndarray:
    """
    Draw task labels on each matched body mask separately,
    instead of using one centroid of the merged mask.
    """
    img = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    for task_obj, info in task_matches.items():
        matched_masks = info.get("matched_masks", [])

        for mask in matched_masks:
            if mask is None:
                continue

            centroid = mask_centroid(mask)
            if centroid is None:
                continue
            x, y = centroid

            color = (220, 40, 40)
            text = task_obj

            bbox = draw.textbbox((x, y), text, font=font)
            rect = [bbox[0] - 3, bbox[1] - 3, bbox[2] + 3, bbox[3] + 3]
            draw.rectangle(rect, fill=(255, 255, 255))
            draw.text((x, y), text, fill=color, font=font)

            draw.line((x - 6, y, x + 6, y), fill=color, width=2)
            draw.line((x, y - 6, x, y + 6), fill=color, width=2)

    return np.array(img)


def draw_single_mask_overlay(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: Tuple[int, int, int] = (220, 40, 40),
    alpha: float = 0.45,
) -> np.ndarray:
    color_img = np.zeros_like(rgb, dtype=np.uint8)
    color_img[mask] = np.array(color, dtype=np.uint8)
    out = rgb.copy().astype(np.float32)
    out[mask] = (1.0 - alpha) * out[mask] + alpha * color_img[mask].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_text_card(lines: List[str], width: int = 1400, line_h: int = 30, margin: int = 20) -> np.ndarray:
    height = margin * 2 + line_h * max(len(lines), 1)
    img = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 20)
    except Exception:
        font = ImageFont.load_default()

    y = margin
    for line in lines:
        draw.text((margin, y), line, fill=(0, 0, 0), font=font)
        y += line_h
    return np.array(img)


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


def process_one_render_info_dir(render_dir: str, output_subdir: str = "semantic_overlay", min_pixels: int = 40) -> None:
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
    masks_dir = os.path.join(out_dir, "masks")

    ensure_dir(out_dir)
    ensure_dir(masks_dir)

    geom_body_map = build_geom_body_mapping(camera_info)
    body_masks = build_body_masks(seg_raw, geom_body_map) if geom_body_map else {}

    seg_vis = colorize_seg_instances(seg_raw)
    rgb_overlay = overlay(rgb, seg_vis, alpha=0.45)

    present_semantics = []
    for body_name, mask in sorted(body_masks.items(), key=lambda kv: kv[1].sum(), reverse=True):
        if int(mask.sum()) < min_pixels:
            continue
        sem = canonicalize_body_name(body_name)
        if sem not in present_semantics:
            present_semantics.append(sem)

    task_objects = extract_objects_from_task(task_text)
    task_matches = find_matching_body_masks(body_masks, task_objects, min_pixels=min_pixels)

    
    
    matched_objects = []
    missing_objects = []
    exported_masks = []

    drawer_present = any(sem == "drawer" for sem in present_semantics)

    for task_obj, info in task_matches.items():
        # Do not treat back compartment as a standalone missing object
        if task_obj == "back compartment":
            continue

        mask = info["mask"]
        matched = mask is not None and info["pixel_count"] > 0

        # If drawer is segmented, do not report top/middle/bottom drawer as missing
        if not matched and task_obj in {"top drawer", "middle drawer", "bottom drawer"} and drawer_present:
            matched = True

        if not matched:
            missing_objects.append(task_obj)
            continue

        matched_objects.append(task_obj)

        if mask is not None and info["pixel_count"] > 0:
            mask_u8 = (mask.astype(np.uint8) * 255)
            mask_name = f"{slugify(task_obj)}_mask.png"
            save_image(os.path.join(masks_dir, mask_name), mask_u8)
            exported_masks.append(mask_name)

            overlay_img = draw_single_mask_overlay(rgb, mask, color=(220, 40, 40), alpha=0.45)
            save_image(os.path.join(masks_dir, f"{slugify(task_obj)}_overlay.png"), overlay_img)






    save_image(os.path.join(out_dir, "01_rgb.png"), rgb)
    save_image(os.path.join(out_dir, "02_seg_instance_vis.png"), seg_vis)
    save_image(os.path.join(out_dir, "03_rgb_seg_overlay.png"), rgb_overlay)

    if body_masks:
        labeled_all = draw_labeled_scene(rgb, body_masks, highlight_objects=[], min_pixels=min_pixels)
        save_image(os.path.join(out_dir, "04_rgb_with_all_present_semantics.png"), labeled_all)

        labeled_task = draw_labeled_scene(rgb, body_masks, highlight_objects=task_objects, min_pixels=min_pixels)
        save_image(os.path.join(out_dir, "05_rgb_with_task_object_labels.png"), labeled_task)

        labeled_task_only = draw_task_object_labels(rgb, task_matches)
        save_image(os.path.join(out_dir, "06_rgb_with_merged_task_labels.png"), labeled_task_only)

    lines = [
        f"suite: {suite}",
        f"task_id: {task_id}",
        f"task_name_raw: {task_name_raw}",
        f"task_text: {task_text}",
        "",
        "task_objects:",
    ]
    if task_objects:
        lines.extend([f"  - {x}" for x in task_objects])
    else:
        lines.append("  - none parsed")

    lines.append("")
    lines.append("matched_objects:")
    if matched_objects:
        lines.extend([f"  - {x}" for x in matched_objects])
    else:
        lines.append("  - none")

    lines.append("")
    lines.append("missing_objects:")
    if missing_objects:
        lines.extend([f"  - {x}" for x in missing_objects])
    else:
        lines.append("  - none")

    card = make_text_card(lines, width=1800)
    save_image(os.path.join(out_dir, "07_task_text.png"), card)

    report = {
        "render_dir": render_dir,
        "task_dir": task_root_dir,
        "suite": suite,
        "task_id": task_id,
        "task_name_raw": task_name_raw,
        "task_text": task_text,
        "task_objects": task_objects,
        "matched_objects": matched_objects,
        "missing_objects": missing_objects,
        "present_semantics": present_semantics,
        "task_matches": {
            obj: {
                "matched_body_names": info["matched_body_names"],
                "pixel_count": info["pixel_count"],
                "mask_file": f"masks/{slugify(obj)}_mask.png" if info["mask"] is not None and info["pixel_count"] > 0 else None,
                "overlay_file": f"masks/{slugify(obj)}_overlay.png" if info["mask"] is not None and info["pixel_count"] > 0 else None,
            }
            for obj, info in task_matches.items()
        },
        "num_geom_body_map_entries": len(geom_body_map),
        "num_body_masks": len(body_masks),
        "exported_masks": exported_masks,
    }
    save_json(os.path.join(out_dir, "00_semantic_report.json"), report)

    print(f"[DONE] semantic overlay written to: {out_dir}")
    print(f"       suite={suite} task_id={task_id}")
    print(f"       task={task_text}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=str,
        required=True,
        help="Either one render_info directory, or a root directory containing many task folders with render_info subdirs.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default="semantic_overlay",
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
    args = parser.parse_args()

    if args.recursive:
        render_dirs = find_render_info_dirs(args.input_dir)
        print(f"[INFO] found {len(render_dirs)} render_info dirs under: {args.input_dir}")
        for render_dir in render_dirs:
            process_one_render_info_dir(
                render_dir=render_dir,
                output_subdir=args.output_subdir,
                min_pixels=args.min_pixels,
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
        )


if __name__ == "__main__":
    main()


# 单个 task
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_demo.py \
#   --input-dir /home/wcheng31/lerobot/cwz/render_all_40/libero_10/task_00_put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket/render_info


# 全部递归
# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH \
# python /home/wcheng31/lerobot/cwz/generate_mujoco_demo.py \
#   --input-dir /home/wcheng31/lerobot/cwz/render_all_40 \
#   --recursive
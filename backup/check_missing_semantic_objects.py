#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import json
import csv
import argparse
from collections import Counter, defaultdict
from typing import Dict, List, Any


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def find_semantic_reports(root: str) -> List[str]:
    reports = []
    for dirpath, dirnames, filenames in os.walk(root):
        if "00_semantic_report.json" in filenames and os.path.basename(dirpath) == "semantic_overlay":
            reports.append(os.path.join(dirpath, "00_semantic_report.json"))
    return sorted(reports)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root-dir",
        type=str,
        required=True,
        help="Root directory that contains rendered task folders, e.g. render_all_40",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Directory to save summary outputs. Default: <root-dir>/missing_object_audit",
    )
    parser.add_argument(
        "--focus-suite",
        type=str,
        default="libero_10",
        help="Suite to separately highlight. Default: libero_10",
    )
    args = parser.parse_args()

    out_dir = args.out_dir or os.path.join(args.root_dir, "missing_object_audit")
    ensure_dir(out_dir)

    report_paths = find_semantic_reports(args.root_dir)
    if not report_paths:
        raise FileNotFoundError(
            f"No semantic reports found under: {args.root_dir}\n"
            f"Expected files like: <task_dir>/semantic_overlay/00_semantic_report.json"
        )

    all_tasks = []
    missing_tasks = []

    missing_counter_all = Counter()
    missing_counter_by_suite = defaultdict(Counter)
    suite_total_counter = Counter()
    suite_missing_task_counter = Counter()

    for report_path in report_paths:
        rep = load_json(report_path)

        suite = rep.get("suite", "unknown_suite")
        task_id = rep.get("task_id", -1)
        task_text = rep.get("task_text", "")
        task_dir = rep.get("task_dir", "")
        task_objects = rep.get("task_objects", [])
        matched_objects = rep.get("matched_objects", [])
        missing_objects = rep.get("missing_objects", [])

        row = {
            "suite": suite,
            "task_id": task_id,
            "task_text": task_text,
            "task_dir": task_dir,
            "task_objects": task_objects,
            "matched_objects": matched_objects,
            "missing_objects": missing_objects,
            "report_path": report_path,
        }
        all_tasks.append(row)
        suite_total_counter[suite] += 1

        if missing_objects:
            missing_tasks.append(row)
            suite_missing_task_counter[suite] += 1
            for obj in missing_objects:
                missing_counter_all[obj] += 1
                missing_counter_by_suite[suite][obj] += 1

    # console summary
    print("=" * 100)
    print("[SUMMARY] Semantic missing-object audit")
    print("=" * 100)
    print(f"Root dir                : {args.root_dir}")
    print(f"Semantic reports found  : {len(report_paths)}")
    print(f"Total tasks scanned     : {len(all_tasks)}")
    print(f"Tasks with missing objs : {len(missing_tasks)}")
    print("")

    print("[Per-suite summary]")
    for suite in sorted(suite_total_counter.keys()):
        total_n = suite_total_counter[suite]
        miss_n = suite_missing_task_counter[suite]
        print(f"  {suite:16s} total={total_n:3d}   with_missing={miss_n:3d}")
    print("")

    if missing_counter_all:
        print("[Most frequent missing objects across all suites]")
        for obj, cnt in missing_counter_all.most_common():
            print(f"  {obj:24s} {cnt}")
        print("")
    else:
        print("[INFO] No missing objects found in any task.")
        print("")

    focus_suite = args.focus_suite
    focus_rows = [x for x in missing_tasks if x["suite"] == focus_suite]

    print(f"[Focused suite: {focus_suite}]")
    print(f"  tasks with missing objects: {len(focus_rows)}")
    if focus_rows:
        print("  missing object frequency:")
        for obj, cnt in missing_counter_by_suite[focus_suite].most_common():
            print(f"    {obj:24s} {cnt}")
    print("")

    print("[Detailed tasks with missing objects]")
    for row in missing_tasks:
        print("-" * 100)
        print(f"suite        : {row['suite']}")
        print(f"task_id      : {row['task_id']}")
        print(f"task_text    : {row['task_text']}")
        print(f"missing_objs : {row['missing_objects']}")
        print(f"matched_objs : {row['matched_objects']}")
        print(f"task_dir     : {row['task_dir']}")
    print("-" * 100)

    # save JSON summary
    summary = {
        "root_dir": args.root_dir,
        "num_reports": len(report_paths),
        "num_tasks": len(all_tasks),
        "num_tasks_with_missing_objects": len(missing_tasks),
        "suite_total_counter": dict(suite_total_counter),
        "suite_missing_task_counter": dict(suite_missing_task_counter),
        "missing_object_frequency_all": dict(missing_counter_all),
        "missing_object_frequency_by_suite": {
            suite: dict(counter) for suite, counter in missing_counter_by_suite.items()
        },
        "focus_suite": focus_suite,
        "focus_suite_missing_tasks": focus_rows,
        "all_missing_tasks": missing_tasks,
    }

    with open(os.path.join(out_dir, "missing_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # save CSV
    csv_path = os.path.join(out_dir, "missing_tasks.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "suite",
            "task_id",
            "task_text",
            "missing_objects",
            "matched_objects",
            "task_dir",
            "report_path",
        ])
        for row in missing_tasks:
            writer.writerow([
                row["suite"],
                row["task_id"],
                row["task_text"],
                "; ".join(row["missing_objects"]),
                "; ".join(row["matched_objects"]),
                row["task_dir"],
                row["report_path"],
            ])

    print("")
    print(f"[DONE] wrote JSON summary to: {os.path.join(out_dir, 'missing_summary.json')}")
    print(f"[DONE] wrote CSV summary  to: {csv_path}")


if __name__ == "__main__":
    main()


# cd /home/wcheng31/lerobot
# python /home/wcheng31/lerobot/cwz/check_missing_semantic_objects.py \
#   --root-dir /home/wcheng31/lerobot/cwz/render_all_40 \
#   --out-dir /home/wcheng31/lerobot/cwz/render_all_40_missing_audit
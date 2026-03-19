#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import json
import argparse
from typing import Any, Dict, List


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_get_task_name(task_obj: Any) -> str:
    for key in ["language", "lang", "instruction", "task_name", "name"]:
        if hasattr(task_obj, key):
            try:
                val = getattr(task_obj, key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
            except Exception:
                pass

    for fn_name in ["get_language", "get_instruction", "get_name"]:
        if hasattr(task_obj, fn_name):
            try:
                val = getattr(task_obj, fn_name)()
                if isinstance(val, str) and val.strip():
                    return val.strip()
            except Exception:
                pass

    return repr(task_obj)


def instantiate_maybe_class(obj: Any) -> Any:
    """
    If obj is a class, instantiate it.
    Otherwise return as-is.
    """
    if isinstance(obj, type):
        return obj()
    return obj


def get_benchmark_instance(libero_benchmark_module: Any, suite: str) -> Any:
    errors = []

    if hasattr(libero_benchmark_module, "get_benchmark"):
        try:
            obj = libero_benchmark_module.get_benchmark(suite)
            return instantiate_maybe_class(obj)
        except Exception as e:
            errors.append(f"get_benchmark({suite}) failed: {repr(e)}")

    for reg_name in ["BENCHMARK_MAPPING", "benchmark_dict", "BENCHMARK_DICT", "BENCHMARKS"]:
        if hasattr(libero_benchmark_module, reg_name):
            try:
                reg = getattr(libero_benchmark_module, reg_name)
                if suite in reg:
                    obj = reg[suite]
                    return instantiate_maybe_class(obj)
            except Exception as e:
                errors.append(f"{reg_name}[{suite}] failed: {repr(e)}")

    raise RuntimeError(" | ".join(errors))


def extract_task_names(bench: Any) -> Dict[str, Any]:
    debug: Dict[str, Any] = {}

    if hasattr(bench, "get_task_names"):
        try:
            names = bench.get_task_names()
            if isinstance(names, (list, tuple)) and len(names) > 0:
                return {
                    "method": "get_task_names()",
                    "task_names": [str(x) for x in names],
                    "debug": debug,
                }
        except Exception as e:
            debug["get_task_names_error"] = repr(e)

    num_tasks = None
    if hasattr(bench, "get_num_tasks"):
        try:
            num_tasks = int(bench.get_num_tasks())
            debug["num_tasks_source"] = "get_num_tasks()"
        except Exception as e:
            debug["get_num_tasks_error"] = repr(e)

    if num_tasks is None:
        for attr in ["n_tasks", "num_tasks"]:
            if hasattr(bench, attr):
                try:
                    num_tasks = int(getattr(bench, attr))
                    debug["num_tasks_source"] = attr
                    break
                except Exception as e:
                    debug[f"{attr}_error"] = repr(e)

    if num_tasks is not None and hasattr(bench, "get_task"):
        try:
            task_names = []
            for i in range(num_tasks):
                task_obj = bench.get_task(i)
                task_names.append(safe_get_task_name(task_obj))
            return {
                "method": f"{debug.get('num_tasks_source', 'num_tasks')} + get_task(i)",
                "task_names": task_names,
                "debug": debug,
            }
        except Exception as e:
            debug["get_task_loop_error"] = repr(e)

    raise RuntimeError(f"Could not extract task names. Debug: {debug}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/wcheng31/lerobot/cwz/libero_mapping_check_fixed",
    )
    args = parser.parse_args()

    ensure_dir(args.out_dir)

    from libero.libero import benchmark as libero_benchmark  # type: ignore

    suite_names = [
        "libero_spatial",
        "libero_object",
        "libero_goal",
        "libero_10",
    ]

    result = {
        "suites": {},
    }

    print("=" * 100)
    print("[INFO] Reading real LIBERO task mapping")
    print("=" * 100)

    for suite in suite_names:
        print(f"\n[{suite}]")
        bench = get_benchmark_instance(libero_benchmark, suite)

        print("instance type:", type(bench))

        extracted = extract_task_names(bench)
        task_names = extracted["task_names"]

        print("extract method:", extracted["method"])
        print("num_tasks:", len(task_names))
        for i, t in enumerate(task_names):
            print(f"  {i:02d}  {t}")

        result["suites"][suite] = {
            "instance_type": str(type(bench)),
            "extract_method": extracted["method"],
            "task_names": task_names,
            "debug": extracted["debug"],
        }

    json_path = os.path.join(args.out_dir, "libero_task_mapping.json")
    with open(json_path, "w") as f:
        json.dump(result, f, indent=2)

    print("\n[DONE] wrote:", json_path)


if __name__ == "__main__":
    main()

# cd /home/wcheng31/lerobot
# python /home/wcheng31/lerobot/cwz/check_libero_task_mapping_fixed.py \
#   --out-dir /home/wcheng31/lerobot/cwz/libero_mapping_check_fixed
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import traceback
import numpy as np

from lerobot.envs.factory import make_env, make_env_config


def main():
    cfg = make_env_config(
        "libero",
        task="libero_spatial",
        camera_name="agentview_image,robot0_eye_in_hand_image",
    )

    print("=" * 80)
    print("1) build env_dict")
    print("=" * 80)
    env_dict = make_env(cfg, n_envs=1, use_async_envs=False)

    print("type(env_dict):", type(env_dict))
    print("top keys:", list(env_dict.keys()))

    suite_name = list(env_dict.keys())[0]
    task_id = list(env_dict[suite_name].keys())[0]
    vec_env = env_dict[suite_name][task_id]

    print("\nsuite_name:", suite_name)
    print("task_id:", task_id)
    print("type(vec_env):", type(vec_env))
    print("has envs:", hasattr(vec_env, "envs"))
    if hasattr(vec_env, "envs"):
        print("len(vec_env.envs):", len(vec_env.envs))

    subenv = vec_env.envs[0]
    print("type(subenv):", type(subenv))

    print("\n" + "=" * 80)
    print("2) subenv attrs")
    print("=" * 80)
    for k in ["_env", "env", "sim", "model", "data", "render", "camera_name"]:
        has = hasattr(subenv, k)
        print(f"{k:12s} -> {has}", type(getattr(subenv, k)) if has else "")

    print("\n" + "=" * 80)
    print("3) reset + formatted observation")
    print("=" * 80)
    obs, info = subenv.reset()
    print("obs type:", type(obs))
    print("obs keys:", list(obs.keys()))
    if "pixels" in obs:
        print("pixels keys:", list(obs["pixels"].keys()))
        for k, v in obs["pixels"].items():
            if hasattr(v, "shape"):
                print(f"  {k}: shape={v.shape}, dtype={v.dtype}")

    print("info:", info)

    print("\n" + "=" * 80)
    print("4) inspect OffScreenRenderEnv and inner env")
    print("=" * 80)
    rs_env = subenv._env
    print("type(subenv._env):", type(rs_env))

    for obj_name, obj in [
        ("subenv._env", rs_env),
        ("subenv._env.env", getattr(rs_env, "env", None)),
        ("subenv._env.sim", getattr(rs_env, "sim", None)),
    ]:
        if obj is None:
            continue
        print(f"\n----- {obj_name} -----")
        for k in ["sim", "model", "data", "env", "robots", "_get_observations", "render", "viewer"]:
            has = hasattr(obj, k)
            print(f"{k:18s} -> {has}", type(getattr(obj, k)) if has else "")

    print("\n" + "=" * 80)
    print("5) inspect sim.model / sim.data")
    print("=" * 80)
    sim = rs_env.sim
    model = sim.model
    data = sim.data

    print("sim type:", type(sim))
    print("model type:", type(model))
    print("data type:", type(data))

    for attr in ["ncam", "ngeom", "nbody"]:
        try:
            print(attr, "=", getattr(model, attr))
        except Exception:
            traceback.print_exc()

    print("\n" + "=" * 80)
    print("6) raw observations from inner LIBERO env")
    print("=" * 80)
    try:
        raw = rs_env.env._get_observations()
        print("raw type:", type(raw))
        print("raw keys (first 50):", list(raw.keys())[:50])
        for k, v in raw.items():
            if hasattr(v, "shape"):
                print(f"{k:30s} shape={v.shape} dtype={getattr(v, 'dtype', None)}")
    except Exception:
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("7) camera names")
    print("=" * 80)
    try:
        import mujoco
        for i in range(model.ncam):
            print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i))
    except Exception:
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("8) first 80 geom names")
    print("=" * 80)
    try:
        import mujoco
        for i in range(min(model.ngeom, 80)):
            print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i))
    except Exception:
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("9) first 80 body names")
    print("=" * 80)
    try:
        import mujoco
        for i in range(min(model.nbody, 80)):
            print(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i))
    except Exception:
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("10) try subenv.render()")
    print("=" * 80)
    try:
        img = subenv.render()
        print("render type:", type(img))
        if hasattr(img, "shape"):
            print("render shape:", img.shape, "dtype:", img.dtype)
    except Exception:
        traceback.print_exc()

    print("\n" + "=" * 80)
    print("11) take one dummy step")
    print("=" * 80)
    try:
        act = subenv.action_space.sample()
        out = subenv.step(act)
        print("step returned len:", len(out))
        obs2, reward, terminated, truncated, info2 = out
        print("reward:", reward)
        print("terminated:", terminated, "truncated:", truncated)
        if isinstance(obs2, dict) and "pixels" in obs2:
            for k, v in obs2["pixels"].items():
                if hasattr(v, "shape"):
                    print(f"  step obs {k}: shape={v.shape}, dtype={v.dtype}")
        print("info2 keys:", list(info2.keys()))
    except Exception:
        traceback.print_exc()

    print("\n[DONE]")


if __name__ == "__main__":
    main()

# cd /home/wcheng31/lerobot
# PYTHONPATH=/home/wcheng31/lerobot/src:$PYTHONPATH python /home/wcheng31/lerobot/src/lerobot/debug/check_libero_all.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import traceback
from pathlib import Path

import torch

# ---- monkeypatch 1: inspect normalizer ----
from lerobot.processor.normalize_processor import NormalizerProcessorStep

_orig_apply_transform = NormalizerProcessorStep._apply_transform
_orig_normalize_observation = NormalizerProcessorStep._normalize_observation


def _shape(x):
    try:
        return tuple(x.shape)
    except Exception:
        return None


def _patched_normalize_observation(self, observation, inverse: bool):
    print("\n[DEBUG] ---- entering _normalize_observation ----")
    print("[DEBUG] observation keys:", list(observation.keys()))
    for k, v in observation.items():
        try:
            t = torch.as_tensor(v)
            print(f"[DEBUG] obs[{k}] shape={tuple(t.shape)} dtype={t.dtype}")
        except Exception as e:
            print(f"[DEBUG] obs[{k}] <cannot tensorize>: {e}")
    return _orig_normalize_observation(self, observation, inverse)


def _patched_apply_transform(self, tensor, key, feature_type, *, inverse=False):
    stats = None
    if hasattr(self, "_tensor_stats") and key in self._tensor_stats:
        stats = self._tensor_stats[key]

    print(f"\n[DEBUG] _apply_transform key={key} feature_type={feature_type} inverse={inverse}")
    print(f"[DEBUG] input tensor shape={tuple(tensor.shape)} dtype={tensor.dtype}")

    if stats is None:
        print("[DEBUG] no stats found for this key, returning original path")
        return _orig_apply_transform(self, tensor, key, feature_type, inverse=inverse)

    for stat_name, stat_val in stats.items():
        try:
            print(f"[DEBUG] stats[{key}][{stat_name}] shape={tuple(stat_val.shape)} dtype={stat_val.dtype}")
        except Exception:
            print(f"[DEBUG] stats[{key}][{stat_name}] = {type(stat_val)}")

    # ---- optional workaround for the exact state-dim mismatch you hit ----
    # If observation.state is 8-d but checkpoint stats are 4-d, slice to first 4 dims.
    if key == "observation.state" and "mean" in stats:
        mean = stats["mean"]
        if tensor.ndim >= 1 and mean.ndim >= 1:
            obs_dim = tensor.shape[-1]
            stat_dim = mean.shape[-1]
            if obs_dim != stat_dim:
                print(
                    f"[DEBUG][WORKAROUND] observation.state dim mismatch: obs_dim={obs_dim}, stat_dim={stat_dim}"
                )
                if obs_dim > stat_dim:
                    print(f"[DEBUG][WORKAROUND] slicing observation.state from {obs_dim} -> {stat_dim}")
                    tensor = tensor[..., :stat_dim]
                else:
                    print("[DEBUG][WORKAROUND] obs_dim < stat_dim, not fixing automatically")

    try:
        return _orig_apply_transform(self, tensor, key, feature_type, inverse=inverse)
    except Exception as e:
        print("\n[DEBUG][ERROR] _apply_transform failed")
        print(f"[DEBUG][ERROR] key={key}")
        print(f"[DEBUG][ERROR] tensor shape={tuple(tensor.shape)}")
        if stats is not None:
            for stat_name, stat_val in stats.items():
                try:
                    print(f"[DEBUG][ERROR] stats[{stat_name}] shape={tuple(stat_val.shape)}")
                except Exception:
                    pass
        raise


NormalizerProcessorStep._normalize_observation = _patched_normalize_observation
NormalizerProcessorStep._apply_transform = _patched_apply_transform


# ---- run official lerobot-eval entrypoint with same CLI args ----
from lerobot.scripts.lerobot_eval import main as lerobot_eval_main

if __name__ == "__main__":
    try:
        print("[DEBUG] argv:", sys.argv)
        lerobot_eval_main()
    except Exception:
        print("\n[DEBUG] ===== FINAL EXCEPTION =====")
        traceback.print_exc()
        sys.exit(1)
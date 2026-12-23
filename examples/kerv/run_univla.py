# Copyright 2026 FlagOS Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Run the UniVLA image policy and a trained FAST draft on LIBERO in this worker."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import fields
from pathlib import Path

from flagscale.models.kerv.univla import NativePolicy, NativePolicyConfig, load_generator
from flagscale.models.kerv.univla.policy import MODEL_REVISION


def _boolean(value):
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("Expected True or False")
    return value.lower() == "true"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True, choices=["ascend", "metax", "moore"])
    parser.add_argument("--device_index", type=int, default=0)
    for key in ("source_root", "checkpoint", "vision_tokenizer", "draft_checkpoint", "output_dir"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("fast_tokenizer", "normalizer", "libero_source", "libero_config_path"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--base_revision", default=MODEL_REVISION)
    parser.add_argument(
        "--task_suite",
        default="libero_goal",
        choices=["libero_goal", "libero_object", "libero_spatial", "libero_10", "libero_90"],
    )
    parser.add_argument("--mode", choices=["strict", "kerv", "kerv++"], default="kerv++")
    parser.add_argument("--render_backend", choices=["egl", "osmesa"], default="osmesa")
    parser.add_argument("--attn_implementation", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument(
        "--metax_w8a16_execution", choices=["reconstruct", "grouped", "fused"], default="grouped"
    )
    for key in (
        "metax_fused_swiglu",
        "metax_folded_gqa",
        "metax_w8a16",
        "preallocate_verifier_cache",
    ):
        parser.add_argument(f"--{key}", type=_boolean, default=False)
    parser.add_argument("--offload_full_head", type=_boolean)
    parser.add_argument("--offload_cold_embeddings", type=_boolean)
    parser.add_argument("--record_device_memory", type=_boolean, default=True)
    for key, default in {
        "task_id": 0,
        "episode_index": 0,
        "episodes": 1,
        "max_steps": 300,
        "settle_steps": 10,
        "seed": 0,
        "max_new_tokens": 80,
        "lookahead": 12,
        "completion_round": 1,
        "min_coefficients": 49,
    }.items():
        parser.add_argument(f"--{key}", type=int, default=default)
    parser.add_argument("--base_tolerance", type=float, default=0.025)
    parser.add_argument("--max_tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)
    if (
        min(
            args.device_index,
            args.task_id,
            args.episode_index,
            args.settle_steps,
            args.completion_round,
        )
        < 0
    ):
        parser.error("Indices, settle_steps and completion_round must be nonnegative")
    if min(args.episodes, args.max_steps, args.lookahead) < 1 or args.max_new_tokens < 2:
        parser.error("Expected positive episode, step and lookahead counts and at least two tokens")
    if not (
        1 <= args.min_coefficients <= 70 and 0 <= args.base_tolerance <= args.max_tolerance < 1
    ):
        parser.error("Invalid FAST coefficient count or motion tolerance")
    if args.mode != "kerv++" and (
        args.offload_full_head or args.offload_cold_embeddings or args.preallocate_verifier_cache
    ):
        parser.error("Head and embedding offload and preallocation require KERV++")
    return args


@contextmanager
def _simulation_context(args):
    config = args.libero_config_path or Path(os.getenv("LIBERO_CONFIG_PATH", "~/.libero"))
    config = config.expanduser().resolve()
    if not (config / "config.yaml").is_file():
        raise FileNotFoundError(f"Prepare LIBERO config.yaml in {config} before running")
    env = {
        "LIBERO_CONFIG_PATH": str(config),
        "MUJOCO_GL": args.render_backend,
        "PYOPENGL_PLATFORM": args.render_backend,
    }
    old_paths = sys.path[:]
    old_env = {key: os.getenv(key) for key in env}
    try:
        os.environ.update(env)
        if args.libero_source:
            sys.path.insert(0, str(args.libero_source.resolve(strict=True)))
        yield
    finally:
        sys.path[:] = old_paths
        for key, value in old_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _episode(args, env, policy, generator, state, instruction, index, log):
    import numpy as np

    generator.reset_episode()
    env.reset()
    obs = env.set_init_state(state)
    for _ in range(args.settle_steps):
        obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
    start = time.perf_counter()
    steps, chunks, done = 0, 0, False
    while steps < args.max_steps and not done:
        views = {
            "full_image": obs["agentview_image"][::-1, ::-1].copy(),
            "wrist_image": obs["robot0_eye_in_hand_image"][::-1, ::-1].copy(),
        }
        actions, trace = policy.act(views, instruction, generator)
        chunks += 1
        log({"event": "policy_chunk", "episode_index": index, "control_step": steps, **trace})
        for action in actions[: args.max_steps - steps]:
            obs, reward, done, _ = env.step(action.tolist())
            generator.record_executed_action(action)
            steps += 1
            log(
                {
                    "event": "env_step",
                    "episode_index": index,
                    "control_step": steps,
                    "action": action.tolist(),
                    "reward": float(reward),
                    "done": bool(done),
                }
            )
            if done:
                break
    return {
        "episode_index": index,
        "success": bool(done),
        "control_steps": steps,
        "inference_chunks": chunks,
        "control_seconds": time.perf_counter() - start,
        "termination": "success" if done else "step_limit",
        "initial_state_sha256": hashlib.sha256(np.asarray(state).tobytes()).hexdigest(),
    }


def _run(args):
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    if args.task_id >= suite.n_tasks:
        raise IndexError("Task ID outside the selected suite")
    task = suite.get_task(args.task_id)
    # Official initial-state files contain NumPy arrays saved with torch.save.
    numpy_types = [
        np.ndarray,
        np.dtype,
        np.core.multiarray._reconstruct,
        type(np.dtype(np.float64)),
    ]
    with getattr(torch.serialization, "safe_globals", nullcontext)(numpy_types):
        states = suite.get_task_init_states(args.task_id)
    if args.episode_index + args.episodes > len(states):
        raise IndexError("Episode indices exceed the supplied initial states")
    if not args.draft_checkpoint.is_file():
        raise FileNotFoundError(args.draft_checkpoint)

    config = NativePolicyConfig(
        **{field.name: getattr(args, field.name) for field in fields(NativePolicyConfig)}
    )
    policy = NativePolicy(config)
    generator = load_generator(
        policy,
        args.draft_checkpoint,
        mode=args.mode,
        lookahead=args.lookahead,
        min_coefficients=args.min_coefficients,
        completion_round=args.completion_round,
        base_tolerance=args.base_tolerance,
        max_tolerance=args.max_tolerance,
        offload_full_head=args.offload_full_head,
        offload_cold_embeddings=args.offload_cold_embeddings,
        preallocate_verifier_cache=args.preallocate_verifier_cache,
    )
    device = policy.device
    accelerator = getattr(torch, device.type) if args.record_device_memory else None
    if accelerator is not None:
        policy.synchronize()
        accelerator.reset_peak_memory_stats(device)
    task_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(task_file), camera_heights=256, camera_widths=256)
    results = []
    try:
        env.seed(args.seed)
        with (args.output_dir / "events.jsonl").open("x") as events:

            def log(row):
                print(json.dumps(row, allow_nan=False), file=events, flush=True)

            for index in range(args.episode_index, args.episode_index + args.episodes):
                result = _episode(
                    args, env, policy, generator, states[index], task.language, index, log
                )
                results.append(result)
                log({"event": "episode_end", **result})
                print(json.dumps(result), flush=True)
    finally:
        env.close()
    successes = sum(r["success"] for r in results)
    summary = {
        "task_suite": args.task_suite,
        "task_id": args.task_id,
        "instruction": task.language,
        "episodes": len(results),
        "successes": successes,
        "success_rate": successes / len(results),
        "episode_results": results,
        "mode": args.mode,
        "platform": args.platform,
        "device": str(device),
        "weight_quantization": policy.weight_quantization,
        "metax_swiglu": policy.swiglu_fusion,
        "metax_folded_gqa": policy.folded_gqa,
        "seed": args.seed,
        "lookahead": args.lookahead,
        "min_coefficients": args.min_coefficients,
        "completion_round": args.completion_round,
        "base_tolerance": args.base_tolerance,
        "max_tolerance": args.max_tolerance,
        "offload_full_head": generator.offload_full_head,
        "offload_cold_embeddings": generator.offload_cold_embeddings,
        "preallocate_verifier_cache": generator.preallocate_verifier_cache,
        "attn_implementation": args.attn_implementation,
        "base_revision": args.base_revision,
    }
    if accelerator is not None:
        policy.synchronize()
        summary["device_memory"] = {
            "inference_peak_allocated_bytes": accelerator.max_memory_allocated(device),
            "inference_peak_reserved_bytes": accelerator.max_memory_reserved(device),
        }
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def main(argv=None):
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory for each rollout")
    with _simulation_context(args):
        _run(args)


if __name__ == "__main__":
    main()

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

"""Run one KERV++ OpenVLA LIBERO episode from a FlagScale worker."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

from flagscale.models.kerv.openvla.adapter import load_policy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", choices=("ascend", "metax", "moore"), required=True)
    parser.add_argument("--device_index", type=int, default=0)
    parser.add_argument("--pretrained_checkpoint", required=True)
    parser.add_argument("--spec_checkpoint", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--task_suite_name", default="libero_goal")
    parser.add_argument("--task_id", type=int, default=0)
    parser.add_argument("--episode_index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    # LIBERO randomizes object poses even after loading an initial state.
    parser.add_argument("--env_seed", type=int, default=0)
    parser.add_argument(
        "--musa_resident_kv", type=str.lower, choices=("true", "false"), default="false"
    )
    parser.add_argument("--max_episode_steps", type=int, default=220)
    parser.add_argument("--num_steps_wait", type=int, default=10)
    parser.add_argument("--kalman_verified_suffix_steps", type=int, default=3)
    parser.add_argument("--quantize", type=str.lower, choices=("true", "false"), default="false")
    parser.add_argument(
        "--musa_vision_graph", type=str.lower, choices=("true", "false"), default="false"
    )
    args = parser.parse_args(argv)
    if (
        args.max_episode_steps < 1
        or min(
            args.task_id, args.episode_index, args.num_steps_wait, args.kalman_verified_suffix_steps
        )
        < 0
    ):
        parser.error("Expected a positive horizon, non-negative indices and schedule lengths")
    args.quantize = args.quantize == "true"
    args.musa_resident_kv = args.musa_resident_kv == "true"
    args.musa_vision_graph = args.musa_vision_graph == "true"
    return args


def prepare_image(obs):
    """Match the KERV evaluator's JPEG resize followed by a 90% area crop."""
    import tensorflow as tf
    from PIL import Image

    # Match OpenVLA's LIBERO image pipeline directly. Its rollout helpers
    # import training datasets and a CUDA-specific global device at import time.
    frame = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    encoded = tf.image.encode_jpeg(frame)
    image = tf.io.decode_jpeg(encoded, channels=3)
    image = tf.image.resize(image, (224, 224), method="lanczos3", antialias=True)
    image = tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8)
    image = tf.image.convert_image_dtype(image, tf.float32)
    offset = (1 - np.sqrt(0.9)) / 2
    box = tf.constant([[offset, offset, 1 - offset, 1 - offset]], dtype=tf.float32)
    crop = tf.image.crop_and_resize(image[None], box, [0], (224, 224))[0]
    return Image.fromarray(tf.image.convert_image_dtype(crop, tf.uint8, saturate=True).numpy())


def run_episode(args, policy, processor, device, env, initial_state, instruction):
    from experiments.robot.tool_utils import compute_dynamic_threshold

    env.reset()
    obs = env.set_init_state(initial_state)
    policy.reset()
    for _ in range(args.num_steps_wait):
        obs, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            raise RuntimeError("Episode terminated before the first model action")

    prompt = f"In: What action should the robot take to {instruction.lower()}?\nOut:"
    with (args.output_dir / "actions.jsonl").open("x") as log:
        for step in range(args.max_episode_steps):
            inputs = processor(prompt, prepare_image(obs)).to(device, dtype=torch.bfloat16)
            threshold = compute_dynamic_threshold(step, args.max_episode_steps, 15, 3)
            result = policy.decode(inputs, threshold=threshold)
            action = policy.to_action(result)
            # The training convention for the gripper is the inverse of LIBERO's.
            action[-1] = -np.sign(2 * action[-1] - 1)
            obs, _, done, _ = env.step(action.tolist())
            policy.record_executed(result)
            log.write(
                json.dumps(
                    {
                        "step": step,
                        "action": action.tolist(),
                        "accept_threshold": threshold,
                        "draft_accepts": result.draft_accepts,
                        "kalman_dimensions": result.predicted,
                    }
                )
                + "\n"
            )
            if done:
                return step + 1, True
    return args.max_episode_steps, False


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        raise FileExistsError("Use an empty output directory for each rollout")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    policy, processor, device, info = load_policy(
        args.pretrained_checkpoint,
        args.spec_checkpoint,
        args.task_suite_name,
        platform=args.platform,
        device_index=args.device_index,
        suffix_steps=args.kalman_verified_suffix_steps,
        quantize=args.quantize,
        musa_vision_graph=args.musa_vision_graph,
        musa_resident_kv=args.musa_resident_kv,
    )
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    task = suite.get_task(args.task_id)
    # LIBERO publishes NumPy initial states. Keep the allowlist local to this load.
    state_types = [
        np.ndarray,
        np.dtype,
        np.core.multiarray._reconstruct,
        type(np.dtype(np.float64)),
    ]
    with getattr(torch.serialization, "safe_globals", nullcontext)(state_types):
        initial_state = suite.get_task_init_states(args.task_id)[args.episode_index]
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
    try:
        env.seed(args.env_seed)
        steps, success = run_episode(
            args, policy, processor, device, env, initial_state, task.language
        )
    finally:
        env.close()
    if policy.cache is not None:
        info["kv_commits"] = policy.cache.commit_count
        info["mask_reuses"] = policy.cache.mask_buffer_reuses
    summary = {
        "platform": args.platform,
        "device": str(device),
        "optimizations": info,
        "task_suite_name": args.task_suite_name,
        "task_id": args.task_id,
        "episode_index": args.episode_index,
        "seed": args.seed,
        "env_seed": args.env_seed,
        "musa_resident_kv": args.musa_resident_kv,
        "kalman_verified_suffix_steps": args.kalman_verified_suffix_steps,
        "quantize": args.quantize,
        "musa_vision_graph": args.musa_vision_graph,
        "steps": steps,
        "success": success,
    }
    report = json.dumps(summary, indent=2)
    (args.output_dir / "summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()

# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""Opt-in, CPU/Gloo native MCore loads of tiny converter-produced DCPs.

Run with CUDA_VISIBLE_DEVICES='' FLAGSCALE_TEST_MCORE_PATH=/path/to/Megatron-LM-FL
python -m pytest -q -s tests/unit_tests/checkpoint/test_hf_mcore_native_load.py.
The explicit checkout is required: an installed megatron package is never a
fallback. Each test isolates MCore imports and its process group in subprocesses.
No model or Transformer Engine module is constructed; extra-state tests exercise
MCore's real ShardedObject loader with the converter's dense TE placeholders.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DENSE_KEY = "decoder.layers.0.mlp.linear_fc1.weight"
COLUMN_KEY = "decoder.layers.0.mlp.linear_fc2.weight"
EXPERT_KEY = "decoder.layers.0.mlp.experts.linear_fc1.weight"
DENSE_EXTRA = DENSE_KEY.removesuffix("weight") + "_extra_state"
EXPERT_EXTRA = EXPERT_KEY.removesuffix("weight") + "_extra_state"


def _mcore_checkout():
    value = os.environ.get("FLAGSCALE_TEST_MCORE_PATH")
    if not value:
        pytest.skip("Set FLAGSCALE_TEST_MCORE_PATH to a Megatron-LM-FL source checkout")
    root = Path(value).expanduser().resolve()
    assert (root / "megatron/core/dist_checkpointing/serialization.py").is_file(), root
    assert "site-packages" not in root.parts, "A source checkout, not site-packages, is required"
    return root


def _worker_environment():
    env = os.environ.copy()
    # A pytest caller may itself be under a launcher. Conversion is serial, and
    # each worker uses an explicit file rendezvous rather than inherited ranks.
    for key in (
        "WORLD_SIZE",
        "LOCAL_WORLD_SIZE",
        "RANK",
        "LOCAL_RANK",
        "MASTER_ADDR",
        "MASTER_PORT",
        "OMPI_COMM_WORLD_SIZE",
        "OMPI_COMM_WORLD_RANK",
        "PMI_SIZE",
        "PMI_RANK",
        "PMIX_SIZE",
        "PMIX_RANK",
        "SLURM_NTASKS",
        "SLURM_PROCID",
    ):
        env.pop(key, None)
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def _run_workers(tmp_path, mode, world_size):
    checkout = _mcore_checkout()
    # Remove checkpoints and logs even on failure, not just at pytest retention.
    with tempfile.TemporaryDirectory(prefix="native-load-", dir=tmp_path) as directory:
        root = Path(directory)
        processes, logs = [], []
        try:
            for rank in range(world_size):
                log = root / f"rank-{rank}.log"
                logs.append(log)
                with log.open("w", encoding="utf-8") as stream:
                    processes.append(
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-I",
                                str(Path(__file__).resolve()),
                                "--worker",
                                str(checkout),
                                str(root),
                                mode,
                                str(rank),
                                str(world_size),
                            ],
                            cwd=REPO_ROOT,
                            env=_worker_environment(),
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                        )
                    )
            deadline = time.monotonic() + 180
            for process in processes:
                process.wait(timeout=max(1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            pytest.fail(
                "CPU/Gloo native load workers timed out\n"
                + "\n".join(log.read_text(encoding="utf-8") for log in logs)
            )
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
        output = "\n".join(log.read_text(encoding="utf-8") for log in logs)
        assert all(process.returncode == 0 for process in processes), output
        for rank in range(world_size):
            result = json.loads((root / f"result-{rank}.json").read_text())
            assert result["backend"] == "gloo"
            assert result["world_size"] == world_size
            assert result["cuda_initialized"] is False
            assert result["mode"] == mode
            for module, filename in result["sources"].items():
                expected = checkout / (module.replace(".", "/") + ".py")
                assert Path(filename) == expected, result
            print(f"native load OK: mode={mode}, rank={rank}, sources={result['sources']}")


def test_native_single_rank_load_and_simulated_tp_ep_offsets(tmp_path):
    """Full native load, then multiple TP/EP fragments in one real Gloo rank."""
    _run_workers(tmp_path, "single", 1)


def test_native_two_rank_tp_offsets(tmp_path):
    """Disjoint gate/up rows and FC2 columns, plus replicated expert weights."""
    _run_workers(tmp_path, "tp", 2)


def test_native_two_rank_ep_offsets_and_extra_state(tmp_path):
    """Disjoint expert-axis slices and per-expert ShardedObject placeholders."""
    _run_workers(tmp_path, "ep", 2)


def _synthetic_values(torch):
    def values(shape, offset):
        count = 1
        for size in shape:
            count *= size
        return torch.arange(count, dtype=torch.float32).reshape(shape) / 8 + offset

    tensors = {
        "gate.weight": values((4, 4), 1),
        "up.weight": values((4, 4), -7),
        "down.weight": values((4, 6), 19),
    }
    for expert in range(2):
        tensors[f"experts.{expert}.gate.weight"] = values((3, 4), 100 * (expert + 1))
        tensors[f"experts.{expert}.up.weight"] = values((3, 4), -100 * (expert + 1))
    expected = {
        DENSE_KEY: torch.cat([tensors["gate.weight"], tensors["up.weight"]], dim=0),
        COLUMN_KEY: tensors["down.weight"],
        EXPERT_KEY: torch.stack(
            [
                torch.cat(
                    [
                        tensors[f"experts.{expert}.gate.weight"],
                        tensors[f"experts.{expert}.up.weight"],
                    ],
                    dim=0,
                )
                for expert in range(2)
            ]
        ),
    }
    return tensors, expected


def _convert_tiny(root, tensors):
    from safetensors.torch import save_file

    from tools.checkpoint.hf_mcore_dcp import convert

    source = root / "hf"
    source.mkdir()
    (source / "config.json").write_text('{"hidden_size":4,"num_hidden_layers":1}')
    save_file(tensors, str(source / "model.safetensors"))
    mapping = {
        "schema_version": 2,
        "profile": "native_load_synthetic",
        "rules": [
            {
                "id": "gate_up",
                "hf": ["gate.weight", "up.weight"],
                "mcore": [DENSE_KEY],
                "op": "swiglu",
                "extra_state": [DENSE_EXTRA + "/shard_0_1"],
            },
            {"id": "down", "hf": ["down.weight"], "mcore": [COLUMN_KEY]},
            {
                "id": "experts",
                "hf": [
                    f"experts.{expert}.{projection}.weight"
                    for expert in range(2)
                    for projection in ("gate", "up")
                ],
                "mcore": [EXPERT_KEY],
                "op": "expert_swiglu",
                "extra_state": [EXPERT_EXTRA + f"/shard_{expert}_2" for expert in range(2)],
            },
        ],
    }
    mapping_path = root / "mapping.json"
    mapping_path.write_text(json.dumps(mapping))
    assert (
        convert.main(
            [
                "hf-to-mcore",
                "--source",
                str(source),
                "--output",
                str(root / "mcore"),
                "--mapping",
                str(mapping_path),
                "--device",
                "cpu",
                "--dtype",
                "fp32",
                "--max-shard-size",
                "64B",
            ]
        )
        == 0
    ), "Tiny converter failed; do not modify converter in this test task"


def _full_request(torch, ShardedTensor, ShardedObject, expected, replica_id=0):
    model = {
        key: ShardedTensor.from_rank_offsets(
            key, torch.full_like(tensor, float("nan")), replica_id=replica_id
        )
        for key, tensor in expected.items()
    }
    model[DENSE_EXTRA] = ShardedObject(DENSE_EXTRA, "not-loaded", (1,), (0,), replica_id)
    for expert in range(2):
        model[f"expert_extra_{expert}"] = ShardedObject(
            EXPERT_EXTRA, "not-loaded", (2,), (expert,), replica_id
        )
    return {"model": model}


def _fragment_request(torch, ShardedTensor, ShardedObject, expected, rank, mode):
    model, targets = {}, {}
    selected = range(2) if mode == "single" else (rank,)

    def add(name, key, target, rank_offsets, replica_id=0):
        shard = ShardedTensor.from_rank_offsets(
            key, torch.full_like(target, float("nan")), *rank_offsets, replica_id=replica_id
        )
        assert shard.global_shape == tuple(expected[key].shape)
        # Independent byte/tensor offsets, not copied from converter metadata.
        offset = [0] * target.ndim
        for axis, index, fragments in rank_offsets:
            assert expected[key].shape[axis] == target.shape[axis] * fragments
            offset[axis] = target.shape[axis] * index
        assert shard.global_offset == tuple(offset)
        model[name], targets[name] = shard, target

    if mode in ("single", "tp"):
        # MCore SwiGLU TP is two non-adjacent regions of the global gate/up
        # tensor, not one contiguous half. Both fragments share a storage key.
        for tp_rank in selected:
            for part, index in (("gate", tp_rank), ("up", tp_rank + 2)):
                add(
                    f"tp_{tp_rank}_{part}",
                    DENSE_KEY,
                    expected[DENSE_KEY][index * 2 : (index + 1) * 2],
                    [(0, index, 4)],
                )
            add(
                f"tp_{tp_rank}_down",
                COLUMN_KEY,
                expected[COLUMN_KEY][:, tp_rank * 3 : (tp_rank + 1) * 3].contiguous(),
                [(1, tp_rank, 2)],
            )
    else:
        for key in (DENSE_KEY, COLUMN_KEY):
            add(key, key, expected[key], [], replica_id=rank)

    if mode in ("single", "ep"):
        for expert in selected:
            add(
                f"ep_{expert}",
                EXPERT_KEY,
                expected[EXPERT_KEY][expert : expert + 1],
                [(0, expert, 2)],
            )
            model[f"expert_extra_{expert}"] = ShardedObject(
                EXPERT_EXTRA, "not-loaded", (2,), (expert,)
            )
    else:
        add(EXPERT_KEY, EXPERT_KEY, expected[EXPERT_KEY], [], replica_id=rank)
        for expert in range(2):
            model[f"expert_extra_{expert}"] = ShardedObject(
                EXPERT_EXTRA, "not-loaded", (2,), (expert,), replica_id=rank
            )
    model[DENSE_EXTRA] = ShardedObject(
        DENSE_EXTRA, "not-loaded", (1,), (0,), replica_id=0 if mode == "single" else rank
    )
    return {"model": model}, targets


def _assert_loaded(torch, loaded, targets, extra_names):
    model = loaded["model"]
    assert model.keys() == targets.keys() | {DENSE_EXTRA} | extra_names
    for name, expected in targets.items():
        assert model[name].device.type == "cpu", name
        torch.testing.assert_close(model[name], expected, rtol=0, atol=0, msg=name)
    assert model[DENSE_EXTRA] is None
    for name in model:
        if name.startswith("expert_extra_"):
            assert model[name] is None, name
    assert loaded["checkpoint_version"] == 3.0
    assert loaded["iteration"] == 0
    assert loaded["args"].ckpt_format == "torch_dist"
    assert loaded["content_metadata"]["checkpoint_content"] == "model_only"


def _worker(checkout, root, mode, rank, world_size):
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    sys.path.insert(0, str(checkout))
    # Both repos contain tools: use FlagScale's converter but checkout megatron.
    sys.path.insert(0, str(REPO_ROOT))
    import torch
    import torch.distributed as dist

    torch.set_num_threads(1)

    def forbid_cuda(*args, **kwargs):
        raise AssertionError("CPU native-load tests must never initialize CUDA")

    # A fail-fast guard, not a substitute for any native checkpoint operation.
    torch.cuda._lazy_init = forbid_cuda
    import megatron.core.dist_checkpointing as dist_checkpointing
    import megatron.core.dist_checkpointing.mapping as native_mapping
    import megatron.core.dist_checkpointing.serialization as serialization
    import megatron.core.dist_checkpointing.strategies.torch as native_strategy
    from megatron.plugin.platform import get_platform

    sources = {
        module.__name__: str(Path(module.__file__).resolve())
        for module in (native_mapping, serialization, native_strategy)
    }
    for module, filename in sources.items():
        assert Path(filename) == checkout / (module.replace(".", "/") + ".py"), sources
    assert get_platform().platform_name() == "cpu"
    assert not torch.cuda.is_initialized()
    tensors, expected = _synthetic_values(torch)
    if rank == 0:
        _convert_tiny(root, tensors)
    dist.init_process_group(
        backend="gloo",
        init_method=(root / "gloo-rendezvous").as_uri(),
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    try:
        assert dist.get_backend() == "gloo"
        iteration = root / "mcore/iter_0000000"
        from torch.distributed.checkpoint import FileSystemReader
        from torch.distributed.checkpoint.metadata import BytesStorageMetadata

        metadata = FileSystemReader(iteration).read_metadata()
        assert len(list(iteration.glob("*.distcp"))) > 1
        for key, value in expected.items():
            assert tuple(metadata.state_dict_metadata[key].size) == tuple(value.shape)
        assert [
            tuple(chunk.offsets) for chunk in metadata.state_dict_metadata[DENSE_KEY].chunks
        ] == [(0, 0), (4, 0)]
        assert [
            tuple(chunk.offsets) for chunk in metadata.state_dict_metadata[EXPERT_KEY].chunks
        ] == [(0, 0, 0), (0, 3, 0), (1, 0, 0), (1, 3, 0)]
        for key in (
            DENSE_EXTRA + "/shard_0_1",
            EXPERT_EXTRA + "/shard_0_2",
            EXPERT_EXTRA + "/shard_1_2",
        ):
            assert isinstance(metadata.state_dict_metadata[key], BytesStorageMetadata)
        # Exercise metadata discovery too: malformed ShardedObject storage keys
        # cannot pass RETURN_ALL/RAISE_ALL merely by loading tensor payloads.
        native_metadata = serialization.load_sharded_metadata(str(iteration))
        assert native_metadata.keys() == metadata.state_dict_metadata.keys()
        if mode == "single":
            request = _full_request(
                torch, native_mapping.ShardedTensor, native_mapping.ShardedObject, expected
            )
            loaded = dist_checkpointing.load(
                request, str(iteration), validate_access_integrity=True, strict="raise_all"
            )
            _assert_loaded(torch, loaded, expected, {"expert_extra_0", "expert_extra_1"})
        request, targets = _fragment_request(
            torch, native_mapping.ShardedTensor, native_mapping.ShardedObject, expected, rank, mode
        )
        extra_names = {name for name in request["model"] if name.startswith("expert_extra_")}
        assert len(extra_names) == (1 if mode == "ep" else 2)
        loaded = dist_checkpointing.load(
            request, str(iteration), validate_access_integrity=True, strict="raise_all"
        )
        _assert_loaded(torch, loaded, targets, extra_names)
        assert not torch.cuda.is_initialized()
        (root / f"result-{rank}.json").write_text(
            json.dumps(
                {
                    "sources": sources,
                    "mode": mode,
                    "backend": dist.get_backend(),
                    "world_size": dist.get_world_size(),
                    "cuda_initialized": torch.cuda.is_initialized(),
                }
            )
        )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    assert len(sys.argv) == 7 and sys.argv[1] == "--worker"
    _worker(
        Path(sys.argv[2]).resolve(),
        Path(sys.argv[3]).resolve(),
        sys.argv[4],
        int(sys.argv[5]),
        int(sys.argv[6]),
    )

"""Exercise hetero search, pruning and memory calculations on small real configs."""

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.hetero.hetero_generator import HeteroGenerator
from flagscale.runner.auto_tuner.hetero.hetero_pruner import HeteroPruner
from flagscale.runner.auto_tuner.hetero.hetero_searcher import (
    HeteroSearcher,
    _generate_all_partitions_with_max_diff,
)
from flagscale.runner.auto_tuner.hetero.hetero_theoretical_memory import (
    _calculate_attn_activation_components,
    _calculate_mlp_activation_components,
    _get_global_moe_pattern,
    _get_mesh_params_for_stage,
    hetero_compute_activation_memory,
)


def _config(tmp_path, *, layer_split="auto", meshes=None, device_types=None, **tuner):
    return OmegaConf.create(
        {
            "action": "auto_tune",
            "experiment": {
                "exp_dir": str(tmp_path),
                "runner": {},
                "auto_tuner": {
                    "space": {
                        "hetero_process_meshes": meshes or [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                        "hetero_pipeline_layer_split": layer_split,
                        "micro_batch_size": [1],
                        "use_distributed_optimizer": [False],
                        "use_recompute": [False],
                        "sequence_parallel": [False],
                        **{k: v for k, v in tuner.items() if k != "hetero_memory_model"},
                    },
                    **(
                        {"hetero_memory_model": tuner["hetero_memory_model"]}
                        if "hetero_memory_model" in tuner
                        else {}
                    ),
                },
            },
            "train": {
                "system": {
                    "hetero": {"hetero_device_types": device_types or ["A", "B"]},
                    "logging": {"log_interval": 20},
                    "checkpoint": {"save_interval": 10},
                },
                "model": {
                    "num_layers": 2,
                    "hidden_size": 8,
                    "num_attention_heads": 2,
                    "global_batch_size": 2,
                    "untie_embeddings_and_output_weights": True,
                    "train_samples": 100,
                    "optimizer": {
                        "lr_scheduler": {"lr_warmup_samples": 10, "lr_decay_samples": 90}
                    },
                },
            },
        }
    )


def test_partition_generation_is_descending_and_respects_balance_bound():
    splits = list(_generate_all_partitions_with_max_diff(8, 3, 2))
    assert splits and all(sum(parts) == 8 and len(parts) == 3 for parts in splits)
    assert all(parts == sorted(parts, reverse=True) for parts in splits)
    assert all(parts[0] - parts[-1] <= 2 for parts in splits)
    assert [4, 2, 2] in splits and [6, 1, 1] not in splits
    assert list(_generate_all_partitions_with_max_diff(2, 3, 2)) == []
    assert list(_generate_all_partitions_with_max_diff(3, 1, 0)) == [[3]]
    assert list(_generate_all_partitions_with_max_diff(0, 0, 0)) == [[]]


def test_search_emits_supported_mesh_and_layer_split_and_generator_applies_it(tmp_path):
    config = _config(tmp_path)
    original_model = OmegaConf.to_container(config.train.model, resolve=True)
    searcher = HeteroSearcher(
        config, {"first": {"type": "A", "slots": 1}, "second": {"type": "B", "slots": 1}}
    )
    strategy = searcher.search()
    assert strategy is not None and searcher.has_done()
    assert strategy["hetero_process_meshes"] == [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]]
    assert strategy["hetero_device_types"] == ["A", "B"]
    assert strategy["hetero_pipeline_layer_split"] == [1, 1]
    assert sum(strategy["hetero_pipeline_layer_split"]) == config.train.model.num_layers
    assert config.train.system.hetero.hetero_device_types == ["A", "B"]
    assert OmegaConf.to_container(config.train.model, resolve=True) == original_model
    concrete = HeteroGenerator(config).gen({**strategy, "idx": 7})
    assert concrete.train.system.hetero.enable_hetero
    assert concrete.train.system.hetero.hetero_process_meshes == [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    assert concrete.train.system.hetero.hetero_pipeline_layer_split == [1, 1]
    assert concrete.train.system.pipeline_model_parallel_size == 2
    assert concrete.train.system.sequence_parallel is False
    assert concrete.experiment.exp_dir.endswith("auto_tuner/task_7")


@pytest.mark.parametrize(
    "space,resources,error",
    [
        ({"hetero_process_meshes": [1, 2]}, {"a": {"type": "A", "slots": 1}}, "divisible by 5"),
        ({}, {}, "requires resources"),
    ],
)
def test_search_rejects_invalid_templates_or_empty_resources(tmp_path, space, resources, error):
    cfg = _config(tmp_path, **space)
    with pytest.raises(ValueError, match=error):
        HeteroSearcher(cfg, resources)


def test_fixed_layer_split_and_memory_model_are_preserved_in_search(tmp_path):
    cfg = _config(tmp_path, layer_split=[[1, 1], [2, 0]])
    searcher = HeteroSearcher(
        cfg, {"first": {"type": "A", "slots": 1}, "second": {"type": "B", "slots": 1}}
    )
    assert searcher.strategies
    assert all(sum(s["hetero_pipeline_layer_split"]) == 2 for s in searcher.strategies)
    assert {tuple(s["hetero_pipeline_layer_split"]) for s in searcher.strategies} == {
        (1, 1),
        (2, 0),
    }
    fixed = _config(tmp_path, layer_split=[1, 2])
    grid = HeteroSearcher(
        fixed, {"first": {"type": "A", "slots": 1}, "second": {"type": "B", "slots": 1}}
    )
    assert grid.strategies == []


def _strategy(split=(1, 1), meshes=None, **extra):
    return {
        "pipeline_model_parallel_size": len(split),
        "hetero_pipeline_layer_split": list(split),
        "hetero_process_meshes": meshes or [[1, 1, 1, 1, 1], [1, 1, 1, 1, 1]],
        "hetero_device_types": ["A", "B"],
        **extra,
    }


def test_pruner_tracks_invalid_architecture_and_oom_history(tmp_path):
    cfg = _config(tmp_path)
    pruner = HeteroPruner(cfg)
    bad = _strategy(split=(1,))
    assert pruner.prune(bad)
    assert bad["pruned"] and bad["pruned_idx"] == 1 and pruner.pruned_count == 1
    valid = _strategy(
        micro_batch_size=1,
        use_recompute=False,
        recompute_method=None,
        recompute_granularity=None,
        recompute_num_layers=None,
    )
    history = [
        {
            **valid,
            "idx": 4,
            "max_mem": "OOM",
            "use_recompute": False,
            "recompute_method": None,
            "recompute_granularity": None,
            "recompute_num_layers": None,
        }
    ]
    assert pruner.prune(valid, history)
    assert valid["pruned_idx"] == 2
    assert valid["max_mem_per_device"] == "OOM_PREDICTED_HETERO"
    assert "History task 4" in valid["prune_reason"]
    assert pruner.pruned_count == 2 and len(pruner.pruned_strategies) == 2
    pruner.save_pruned_history()
    lines = (tmp_path / "auto_tuner/pruned_history.csv").read_text().splitlines()
    assert len(lines) == 3 and "prune_reason" in lines[0] and "ARCH_INVALID" not in lines[2]


def test_pruner_rejects_structural_and_memory_predictions_without_hiding_valid_strategy(tmp_path):
    cfg = _config(
        tmp_path, hetero_memory_model={"gpu_memory": {"A": 1000}, "gpu_utilization": [0.2, 0.8]}
    )
    pruner = HeteroPruner(cfg)
    mixed_tp = _strategy(meshes=[[2, 1, 1, 1, 1], [1, 1, 1, 1, 1]])
    assert pruner.prune(mixed_tp) and "sequence_parallel=True" in mixed_tp["prune_reason"]
    sp_invalid = _strategy(sequence_parallel=True)
    assert pruner.prune(sp_invalid) and "TP=1" in sp_invalid["prune_reason"]
    memory = _strategy(hetero_memory_model=[850, 50])
    assert pruner._check_memory_model_utilization(memory)[0]
    assert pruner.prune(memory) and memory["max_mem_per_device"] == "OOM_PREDICTED_UTIL_HIGH"
    incomplete = _strategy(hetero_memory_model=[float("inf"), 1])
    assert pruner.prune(incomplete) and "infinite memory" in incomplete["prune_reason"]
    safe = _strategy(hetero_memory_model=[750, 50])
    history = []
    assert pruner.prune(safe, history) is False
    assert history == [safe] and not safe.get("pruned")
    assert pruner.pruned_count == 4


def test_activation_memory_respects_mesh_boundaries_moe_and_recompute():
    args = SimpleNamespace(
        num_layers=4,
        num_experts=4,
        moe_layer_freq=2,
        hidden_size=8,
        num_attention_heads=2,
        ffn_hidden_size=16,
        seq_length=8,
        micro_batch_size=1,
        kv_channels=4,
        num_query_groups=2,
        padded_vocab_size=16,
    )
    assert _get_global_moe_pattern(args) == [1, 0, 1, 0]
    meshes = [[2, 1, 1, 1, 1], [1, 1, 1, 1, 2], [4, 1, 1, 1, 1]]
    assert _get_mesh_params_for_stage(0, meshes) == {
        "tp": 2,
        "cp": 1,
        "ep": 1,
        "dp": 1,
        "mesh_idx": 0,
    }
    assert _get_mesh_params_for_stage(1, meshes)["mesh_idx"] == 1
    assert _get_mesh_params_for_stage(2, meshes)["mesh_idx"] == 1
    assert _get_mesh_params_for_stage(3, meshes)["mesh_idx"] == 2
    assert _get_mesh_params_for_stage(4, meshes) is None
    attn = _calculate_attn_activation_components(args)
    assert attn["tp_scaled"] > 0 and attn["not_tp_scaled"] > 0 and attn["bass"] > 0
    dense = _calculate_mlp_activation_components(args)
    expert = _calculate_mlp_activation_components(args, is_expert=True)
    assert dense["tp_scaled"] == expert["tp_scaled"]
    args.moe_ffn_hidden_size = 32
    args.moe_router_topk = 2
    expert = _calculate_mlp_activation_components(args, is_expert=True)
    assert expert["tp_scaled"] == 4 * 8 * 1 * 32 * 2
    config = OmegaConf.create({"train": {"model": {"global_batch_size": 4}}})
    strategy = {
        "hetero_process_meshes": meshes[:2],
        "hetero_pipeline_layer_split": [2, 2],
        "pipeline_model_parallel_size": 2,
        "micro_batch_size": 1,
        "sequence_parallel": True,
        "recompute_granularity": "full",
        "recompute_method": "uniform",
        "recompute_num_layers": 1,
    }
    peak = hetero_compute_activation_memory(args, strategy, config)
    plain = hetero_compute_activation_memory(args, {**strategy, "recompute_method": None}, config)
    assert len(peak) == 2 and all(x > 0 for x in peak)
    assert all(recomputed <= baseline for recomputed, baseline in zip(peak, plain))

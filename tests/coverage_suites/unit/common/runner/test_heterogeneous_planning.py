"""Exercise hetero search, pruning and memory calculations on small real configs."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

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
    hetero_compute_weight_and_optimizer_memory,
    hetero_report_theoretical_memory,
)
from flagscale.runner.auto_tuner.utils import convert_config_to_megatron_args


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


def test_recompute_templates_require_complete_stage_coverage_and_expand_microbatches(tmp_path):
    searcher = HeteroSearcher(
        _config(tmp_path), {"first": {"type": "A", "slots": 1}, "second": {"type": "B", "slots": 1}}
    )
    searcher.recompute_search_space = {
        "granularity": "auto",
        "method": "auto",
        "num_layers": [[[1, "ALL", 2]], [[1, "ALL", 3], [1, 2, 1]]],
    }
    assert searcher._generate_recompute_configs(0, 4) == [{}]
    options = searcher._generate_recompute_configs(2, 4)
    assert len(options) == 4
    assert {
        (
            o["recompute_granularity_per_stage_micro_batch"][0][2],
            o["recompute_method_per_stage_micro_batch"][0][2],
        )
        for o in options
    } == {(0, 0), (0, 1), (1, 0), (1, 1)}
    for option in options:
        assert option["recompute_num_layers_per_stage_micro_batch"] == [[1, 4, 3], [1, 2, 1]]
    assert searcher._generate_recompute_configs(3, 4) == [{}]


@pytest.fixture
def convert_model(monkeypatch):
    # Keep the external tokenizer contract deterministic without a Megatron installation.
    monkeypatch.setattr(sys, "path", sys.path.copy())
    pad = Mock(return_value=512)
    monkeypatch.setitem(
        sys.modules,
        "megatron.core.tokenizers.utils.build_tokenizer",
        SimpleNamespace(vocab_size_with_padding=pad),
    )
    monkeypatch.setitem(
        sys.modules, "megatron.training.arguments", SimpleNamespace(moe_freq_type=int)
    )

    def convert(**overrides):
        model = dict(
            hidden_size=96,
            num_attention_heads=6,
            num_layers=12,
            seq_length=128,
            global_batch_size=32,
        )
        model.update(overrides)
        cfg = OmegaConf.create(
            {"train": {"model": model, "system": {}, "data": {"tokenizer": {"vocab_size": 455}}}}
        )
        strategy = dict(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=3,
            data_parallel_size=4,
            expert_model_parallel_size=2,
            use_distributed_optimizer=True,
            micro_batch_size=1,
            num_layers_per_virtual_pipeline_stage=2,
            sequence_parallel=True,
            recompute_granularity=None,
            recompute_method=None,
            recompute_num_layers=None,
            context_parallel_size=1,
        )
        args = convert_config_to_megatron_args(cfg, strategy)
        if "padded_vocab_size" not in overrides:
            pad.assert_called_once_with(455, args)
        return args

    return convert


@pytest.mark.parametrize(
    "options,ffn",
    [
        ({}, 384),
        ({"swiglu": True}, 256),
        ({"swiglu": True, "multiple_of": 128, "hidden_dim_multiplier": 1.2}, 384),
        ({"ffn_hidden_size": 160}, 160),
    ],
)
def test_model_conversion_rounds_gated_layers_and_preserves_parallelism(
    convert_model, options, ffn
):
    args = convert_model(**options)
    assert (args.ffn_hidden_size, args.kv_channels, args.num_query_groups) == (ffn, 16, 6)
    assert (args.world_size, args.virtual_pipeline_model_parallel_size) == (24, 2)
    assert (args.padded_vocab_size, args.expert_tensor_parallel_size) == (512, 2)


def test_model_conversion_rejects_invalid_dimensions(convert_model):
    with pytest.raises(AssertionError):
        convert_model(hidden_size=97)
    with pytest.raises(AssertionError, match="multiplier"):
        convert_model(swiglu=True, multiple_of=16, hidden_dim_multiplier=0)


def test_per_mesh_optimizer_sharding_and_peak_memory(convert_model, monkeypatch):
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    args = convert_model(
        padded_vocab_size=512,
        group_query_attention=True,
        num_query_groups=2,
        num_experts=4,
        moe_ffn_hidden_size=128,
        moe_router_topk=2,
        moe_layer_freq=2,
    )
    config = OmegaConf.create({"train": {"model": {"global_batch_size": 32}}})
    strategy = {
        "hetero_process_meshes": [[2, 1, 2, 4, 1], [2, 1, 2, 4, 2]],
        "hetero_pipeline_layer_split": [4, 4, 4],
        "pipeline_model_parallel_size": 3,
        "micro_batch_size": 1,
        "sequence_parallel": True,
    }
    static = hetero_compute_weight_and_optimizer_memory(args, strategy, config)
    assert static[1] > static[0] > 0
    args.use_distributed_optimizer = False
    unsharded = hetero_compute_weight_and_optimizer_memory(args, strategy, config)
    # With DP=4 the distributed optimizer stores 4 + 12/4 bytes instead of 18.
    for idx in (0, 1):
        assert unsharded[idx] == static[idx] * 18 / 7
    acts = hetero_compute_activation_memory(args, strategy, config)
    assert len(acts) == 3 and min(acts) > 0
    assert hetero_report_theoretical_memory(strategy, config, args) == [
        int((unsharded[0] + acts[0]) / 2**20),
        int((unsharded[1] + max(acts[1:])) / 2**20),
    ]
    del args.hidden_size
    assert hetero_report_theoretical_memory(strategy, config, args) == [float("inf")] * 2


@pytest.mark.parametrize("q_rank", [None, 8])
def test_latent_attention_norm_counts_only_active_low_rank_projections(convert_model, q_rank):
    args = convert_model(
        multi_latent_attention=True,
        qk_head_dim=8,
        qk_pos_emb_head_dim=4,
        v_head_dim=8,
        kv_lora_rank=16,
        q_lora_rank=q_rank,
        untie_embeddings_and_output_weights=True,
    )
    strategy = {
        "hetero_process_meshes": [[1, 1, 1, 1, 1]] * 2,
        "hetero_pipeline_layer_split": [6, 6],
    }
    before = hetero_compute_weight_and_optimizer_memory(args, strategy, None)
    args.qk_layernorm = True
    after = hetero_compute_weight_and_optimizer_memory(args, strategy, None)
    for idx in (0, 1):
        assert after[idx] - before[idx] == 6 * (16 + (q_rank or 0)) * 16

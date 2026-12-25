# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Check the configurations the grid tuner actually hands to the launcher."""

import copy

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.generate import Generator, ServeGenerator
from flagscale.runner.auto_tuner.search.searcher import Searcher, ServeSearcher


def training_config(cards=2, *, model=None, **space):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": "/runs/model",
                "runner": {},
                "auto_tuner": {
                    "cards": cards,
                    "nproc_per_node": cards,
                    "platform": {},
                    "space": {"use_recompute": [False], **space},
                },
            },
            "train": {
                "system": {
                    "logging": {"log_interval": 20},
                    "checkpoint": {"load": "/checkpoints", "save_interval": 100},
                    "recompute_granularity": "full",
                    "recompute_method": "block",
                    "recompute_num_layers": 1,
                },
                "model": {
                    "num_layers": 8,
                    "hidden_size": 128,
                    "num_attention_heads": 4,
                    "seq_length": 128,
                    "global_batch_size": 4,
                    "train_samples": 10000,
                    "optimizer": {
                        "lr_scheduler": {"lr_warmup_samples": 100, "lr_decay_samples": 9000}
                    },
                    **(model or {}),
                },
            },
        }
    )


def test_two_cards_grid_to_trial_and_final_training_config():
    config = training_config()
    grid = Searcher(config)
    generator = Generator(config)
    original = copy.deepcopy(config)
    # For two devices exactly one dimension can split in two. DP permits
    # optimizer sharding and TP permits sequence parallelism, independently.
    seen = set()
    for idx, strategy in enumerate(iter(grid.search, None)):
        dp, tp, pp, cp = (
            strategy[dim]
            for dim in (
                "data_parallel_size",
                "tensor_model_parallel_size",
                "pipeline_model_parallel_size",
                "context_parallel_size",
            )
        )
        assert dp * tp * pp * cp == 2
        assert not strategy["sequence_parallel"] or tp == 2
        assert not strategy["use_distributed_optimizer"] or dp == 2
        trial = generator.gen({**strategy, "idx": idx})
        model, system = trial.train.model, trial.train.system
        assert model.micro_batch_size * dp * strategy["acc_step"] == model.global_batch_size == 4
        assert (
            system.tensor_model_parallel_size,
            system.pipeline_model_parallel_size,
            system.context_parallel_size,
        ) == (tp, pp, cp)
        assert trial.experiment.exp_dir == f"/runs/model/auto_tuner/task_{idx}"
        assert system.auto_tune and system.logging.log_interval == 1
        assert model.train_iters == 5 and "train_samples" not in model
        assert not model.optimizer.lr_scheduler
        assert "load" not in system.checkpoint
        assert not any(key.startswith("recompute_") for key in system)
        key = (
            dp,
            tp,
            pp,
            cp,
            model.micro_batch_size,
            system.sequence_parallel,
            system.use_distributed_optimizer,
        )
        assert key not in seen
        seen.add(key)
    # DP: 2 micro-batches x 2 optimizers; TP: 3 x 2 SP settings; PP and CP: 3 each.
    assert len(seen) == 16
    assert grid.has_done()
    assert config == original
    best = next(s for s in grid.strategies if s["tensor_model_parallel_size"] == 2)
    production = generator.gen_best_task(best, copy.deepcopy(config))
    assert production.train.system.tensor_model_parallel_size == 2
    assert production.train.system.checkpoint == original.train.system.checkpoint
    assert production.train.model.train_samples == 10000
    assert production.train.model.optimizer == original.train.model.optimizer
    assert "auto_tune" not in production.train.system


@pytest.mark.parametrize(
    "model,space",
    [
        ({"global_batch_size": 3}, {"data_parallel_size": [2]}),
        ({"num_attention_heads": 3}, {"tensor_model_parallel_size": [2]}),
        ({"hidden_size": 127}, {"tensor_model_parallel_size": [2]}),
        ({"seq_length": 127}, {"context_parallel_size": [2]}),
        ({"num_layers": 1}, {"pipeline_model_parallel_size": [2]}),
        ({"num_experts": 3}, {"expert_model_parallel_size": [2]}),
        ({}, {"micro_batch_size": [3]}),
        ({}, {"pipeline_model_parallel_size": [2], "tensor_model_parallel_size": [2]}),
    ],
)
def test_infeasible_grid_never_dispatches_a_trial(model, space):
    grid = Searcher(training_config(model=model, **space))
    assert grid.has_done()
    assert grid.search() is None


@pytest.mark.parametrize("cards,layers,first,last", [(2, 5, 2, None), (4, 11, 2, 3)])
def test_uneven_pipeline_uses_explicit_boundary_layers(cards, layers, first, last):
    config = training_config(
        cards, model={"num_layers": layers}, pipeline_model_parallel_size=[cards]
    )
    config.experiment.auto_tuner.control = {"train_iters": 7}
    strategy = Searcher(config).search()
    trial = Generator(config).gen({**strategy, "idx": 1})
    assert trial.train.model.train_iters == 7
    assert trial.train.system.decoder_first_pipeline_num_layers == first
    # With two stages the decoder infers the second stage from the residual.
    assert trial.train.system.get("decoder_last_pipeline_num_layers") == last


def test_virtual_stages_require_enough_accumulation_and_valid_recomputation():
    config = training_config(
        4,
        pipeline_model_parallel_size=[4],
        use_recompute=[True],
        num_layers_per_virtual_pipeline_stage=[1, 2, 3],
    )
    grid = Searcher(config)
    # Two layers per physical stage, split into two one-layer chunks.
    assert {(s["acc_step"], s["micro_batch_size"]) for s in grid.strategies} == {(4, 1), (2, 2)}
    actual = set()
    for s in grid.strategies:
        system = Generator(config).gen({**s, "idx": 1}).train.system
        assert system.num_layers_per_virtual_pipeline_stage == 1
        actual.add(
            (
                system.recompute_granularity,
                system.get("recompute_method"),
                system.get("recompute_num_layers"),
            )
        )
    assert actual == {
        ("selective", None, None),
        ("full", "uniform", 2),
        ("full", "block", 1),
        ("full", "block", 2),
    }


@pytest.mark.parametrize("priority,first_dp,first_tp", [("performance", 2, 1), ("memory", 1, 2)])
def test_priority_changes_dispatch_order_without_removing_candidates(priority, first_dp, first_tp):
    config = training_config()
    config.experiment.auto_tuner.algo = {"name": "grid", "priority": priority}
    grid = Searcher(config)
    first = grid.search()
    assert (first["data_parallel_size"], first["tensor_model_parallel_size"]) == (
        first_dp,
        first_tp,
    )
    assert len(grid.strategies) == 16


def serving_config(cards, engine, **space):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": "/runs/serve",
                "auto_tuner": {"cards": cards, "engines": engine, "space": {engine: space}},
            },
            "serve": [{"serve_id": "chat", "engine": engine, "engine_args_specific": {engine: {}}}],
        }
    )


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_serving_replicas_share_fixed_device_budget(engine):
    cfg = serving_config(
        4,
        engine,
        tensor_model_parallel_size="auto",
        pipeline_model_parallel_size=[1],
        instance="auto",
    )
    generator = ServeGenerator(cfg)
    pairs = set()
    for idx, strategy in enumerate(ServeSearcher(cfg).strategies):
        model = generator.gen({**strategy, "idx": idx}).serve[0]
        args = model.engine_args_specific[engine]
        assert args.pipeline_parallel_size == 1
        assert model.resources.num_gpus == args.tensor_parallel_size
        pairs.add((model.resources.num_gpus, model.resources.num_replicas))
    assert pairs == {(1, 4), (2, 2), (4, 1)}
    assert "resources" not in cfg.serve[0]


def test_serving_rejects_insufficient_cards():
    cfg = serving_config(
        2, "vllm", tensor_model_parallel_size=[2], pipeline_model_parallel_size=[2], instance="auto"
    )
    with pytest.raises(ValueError, match="num of strategies should not be 0"):
        ServeSearcher(cfg)

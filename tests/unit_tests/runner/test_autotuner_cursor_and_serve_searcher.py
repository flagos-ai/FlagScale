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

import logging

import pandas as pd
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.search.searcher import (
    _DEFAULT_SERVE_TUNE_SPACE,
    ServeSearcher,
)
from flagscale.runner.auto_tuner.tuner_train import TrainAutoTuner


def _make_train_cfg(exp_dir):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(exp_dir),
                "runner": {"nnodes": 1, "nproc_per_node": 2},
                "auto_tuner": {
                    "space": {
                        "data_parallel_size": [1, 2],
                        "tensor_model_parallel_size": [1, 2],
                        "pipeline_model_parallel_size": [1],
                        "context_parallel_size": [1],
                        "expert_model_parallel_size": [1],
                        "use_distributed_optimizer": [False],
                        "sequence_parallel": [False],
                        "use_recompute": [False],
                        "recompute_method": ["uniform"],
                        "recompute_granularity": ["full"],
                        "recompute_num_layers": [1],
                        "micro_batch_size": [1, 2],
                        "num_layers_per_virtual_pipeline_stage": [0],
                    },
                    "algo": {"name": "grid", "priority": "performance"},
                },
            },
            "train": {
                "model": {
                    "num_layers": 4,
                    "hidden_size": 128,
                    "num_attention_heads": 4,
                    "seq_length": 128,
                    "global_batch_size": 4,
                    "optimizer": {"lr_scheduler": {}},
                },
                "system": {"logging": {}},
            },
        }
    )


def _close_tuner_handler(tuner):
    for handler in list(tuner.logger.handlers):
        if isinstance(handler, logging.FileHandler):
            tuner.logger.removeHandler(handler)
            handler.close()


def test_train_autotuner_fresh_run_starts_at_index_zero_and_visits_each_strategy_once(tmp_path):
    tuner = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert tuner.searcher.algo.idx == 0
        assert tuner.idx == 0
        assert tuner.pruner.pruned_count == 0

        expected = list(tuner.searcher.strategies)
        yielded = []
        while not tuner.searcher.has_done():
            yielded.append(tuner.searcher.search())
        assert len(yielded) == len(expected)
        assert yielded == expected
    finally:
        _close_tuner_handler(tuner)


def test_train_autotuner_resume_mid_task_post_record_and_edge_cases(tmp_path):
    # Initialize config.yaml / auto_tuner dir
    init_tuner = TrainAutoTuner(_make_train_cfg(tmp_path))
    total_strategies = len(init_tuner.searcher.strategies)
    assert total_strategies == 4
    expected_strategies = list(init_tuner.searcher.strategies)
    _close_tuner_handler(init_tuner)

    auto_dir = tmp_path / "auto_tuner"
    log_path = auto_dir / "tuner.log"

    # Case 1: Interrupted mid-task during task_1 (Searching 3 / 4, Pruned 2 -> strategies[2]).
    # Verify actual `resumed.gen()` replays strategies[2] as task_1 and logs exact Searching 3 / 4.
    task1_dir = auto_dir / "task_1"
    task1_dir.mkdir(parents=True, exist_ok=True)
    (task1_dir / "partial.log").write_text("incomplete", encoding="utf-8")
    log_path.write_text(
        "Searching 3 / 4 strategy, Pruned 2 strategy, 2 by memory model.\n",
        encoding="utf-8",
    )

    resumed_mid = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_mid.searcher.algo.idx == 2
        assert resumed_mid.idx == 0
        assert resumed_mid.pruner.pruned_count == 2
        assert not task1_dir.exists()
        resumed_mid.gen()
        assert resumed_mid.idx == 1
        assert resumed_mid.cur_task.experiment.exp_dir.endswith("auto_tuner/task_1")
        assert resumed_mid.cur_strategy["idx"] == 1
        assert (
            resumed_mid.cur_strategy["data_parallel_size"]
            == expected_strategies[2]["data_parallel_size"]
        )
        assert (
            resumed_mid.cur_strategy["micro_batch_size"]
            == expected_strategies[2]["micro_batch_size"]
        )
        # Flush handler and confirm log has Searching 3 / 4 with no double-counted pruned_count.
        for h in resumed_mid.logger.handlers:
            h.flush()
        log_lines = log_path.read_text(encoding="utf-8").splitlines()
        assert any("Searching 3 / 4 strategy, Pruned 2 strategy." in line for line in log_lines)
        # Next strategy must be strategies[3], then done.
        assert resumed_mid.searcher.search() == expected_strategies[3]
        assert resumed_mid.searcher.has_done() is True
    finally:
        _close_tuner_handler(resumed_mid)

    # Case 2: Interrupted with 0 pruned strategies during task_2 (Searching 2 / 4, Pruned 0).
    task2_dir = auto_dir / "task_2"
    task2_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "Searching 1 / 4 strategy, Pruned 0 strategy.\n"
        "Searching 2 / 4 strategy, Pruned 0 strategy.\n",
        encoding="utf-8",
    )
    resumed_no_prune = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_no_prune.searcher.algo.idx == 1
        assert resumed_no_prune.idx == 1
        assert not task2_dir.exists()
        assert resumed_no_prune.searcher.search() == expected_strategies[1]
    finally:
        _close_tuner_handler(resumed_no_prune)

    # Case 3: task_1 ALREADY completed (OOM at mbs=2) and recorded in history.csv
    # (also includes NaN & inf rows). Must NOT delete task_1 or crash on inf/NaN;
    # `gen()` advances to strategies[3] (lower-memory mbs=1) as task_2.
    task1_dir.mkdir(parents=True, exist_ok=True)
    (task1_dir / "done.log").write_text("done", encoding="utf-8")
    rec_row = dict(expected_strategies[2])
    rec_row["idx"] = 1
    rec_row["performance"] = None
    rec_row["max_mem"] = "OOM"
    inf_row = dict(expected_strategies[0])
    inf_row["idx"] = float("inf")
    nan_row = dict(expected_strategies[1])
    nan_row["idx"] = float("nan")
    pd.DataFrame([rec_row, inf_row, nan_row]).to_csv(auto_dir / "history.csv", index=False)
    log_path.write_text("Searching 3 / 4 strategy, Pruned 2 strategy.\n", encoding="utf-8")

    resumed_done = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_done.searcher.algo.idx == 3
        assert resumed_done.idx == 1
        assert task1_dir.exists()
        resumed_done.gen()
        assert resumed_done.idx == 2
        assert resumed_done.cur_task.experiment.exp_dir.endswith("auto_tuner/task_2")
        for h in resumed_done.logger.handlers:
            h.flush()
        assert "Searching 4 / 4 strategy, Pruned 2 strategy." in log_path.read_text(
            encoding="utf-8"
        )
        assert resumed_done.searcher.has_done() is True
    finally:
        _close_tuner_handler(resumed_done)

    # Case 4: All strategies already completed (Searching 4 / 4, Pruned 2, task_2 recorded) -> need_stop True.
    rec_row2 = dict(expected_strategies[3])
    rec_row2["idx"] = 2
    rec_row2["performance"] = 110.0
    rec_row2["max_mem"] = 1100.0
    pd.DataFrame([rec_row, rec_row2]).to_csv(auto_dir / "history.csv", index=False)
    log_path.write_text("Searching 4 / 4 strategy, Pruned 2 strategy.\n", encoding="utf-8")
    resumed_finished = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_finished.searcher.algo.idx == 4
        assert resumed_finished.idx == 2
        assert resumed_finished.need_stop() is True
    finally:
        _close_tuner_handler(resumed_finished)

    # Case 5: Corrupted/truncated log (pruned_count > search_num, or stale pruned with search_num=0).
    (auto_dir / "history.csv").unlink()
    log_path.write_text("Searching 2 / 4 strategy, Pruned 9 strategy.\n", encoding="utf-8")
    resumed_clamped = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_clamped.pruner.pruned_count == 1
        assert resumed_clamped.searcher.algo.idx == 1
        assert resumed_clamped.idx == 0
    finally:
        _close_tuner_handler(resumed_clamped)

    log_path.write_text("Pruned 3 strategy without search header\n", encoding="utf-8")
    resumed_stale = TrainAutoTuner(_make_train_cfg(tmp_path))
    try:
        assert resumed_stale.pruner.pruned_count == 0
        assert resumed_stale.searcher.algo.idx == 0
        assert resumed_stale.idx == 0
    finally:
        _close_tuner_handler(resumed_stale)


def test_serve_searcher_default_engines_omitted_space_and_key_order():
    # 1) Default engines (["vllm", "llama_cpp"]) with omitted `space` must not crash,
    # must include both engines, and must isolate space lists from _DEFAULT_SERVE_TUNE_SPACE globals.
    orig_llama_threads = list(_DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["threads"])
    cfg_default = OmegaConf.create({"experiment": {"auto_tuner": {"cards": 4}}})
    s_default = ServeSearcher(cfg_default)
    engines_seen = {st["engine"] for st in s_default.strategies}
    assert engines_seen == {"vllm", "llama_cpp"}
    llama_strategies = [st for st in s_default.strategies if st["engine"] == "llama_cpp"]
    assert len(llama_strategies) == (
        len(_DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["threads"])
        * len(_DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["n_gpu_layers"])
        * len(_DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["split_mode"])
    )
    assert all(
        st["threads"] in _DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["threads"]
        and st["split_mode"] in _DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["split_mode"]
        for st in llama_strategies
    )
    assert (
        s_default.space["llama_cpp"]["threads"]
        is not _DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["threads"]
    )
    s_default.space["llama_cpp"]["threads"].append(999)
    assert _DEFAULT_SERVE_TUNE_SPACE["llama_cpp"]["threads"] == orig_llama_threads

    # 2) User YAML key order must NOT scramble strategy parameter values for vllm or sglang,
    # including when node-unaware keys use "auto".
    cfg_vllm = OmegaConf.create(
        {
            "experiment": {
                "auto_tuner": {
                    "engines": ["vllm"],
                    "cards": 4,
                    "space": {
                        "vllm": {
                            "block_size": "auto",
                            "swap_space": [8],
                            "tensor_model_parallel_size": [2],
                            "pipeline_model_parallel_size": [1],
                            "instance": [2],
                        }
                    },
                }
            }
        }
    )
    s_vllm = ServeSearcher(cfg_vllm)
    assert s_vllm.strategies == [
        {
            "tensor_model_parallel_size": 2,
            "pipeline_model_parallel_size": 1,
            "instance": 2,
            "block_size": bs,
            "swap_space": 8,
            "engine": "vllm",
        }
        for bs in _DEFAULT_SERVE_TUNE_SPACE["vllm"]["block_size"]
    ]

    # 3) Reversed nodes-aware dim order in YAML + sglang engine.
    cfg_sglang = OmegaConf.create(
        {
            "experiment": {
                "auto_tuner": {
                    "engines": ["sglang"],
                    "cards": 4,
                    "space": {
                        "sglang": {
                            "page_size": [64],
                            "instance": [2],
                            "tensor_model_parallel_size": [2],
                            "chunked_prefill_size": [256],
                            "pipeline_model_parallel_size": [1],
                        }
                    },
                }
            }
        }
    )
    s_sglang = ServeSearcher(cfg_sglang)
    assert s_sglang.strategies == [
        {
            "instance": 2,
            "tensor_model_parallel_size": 2,
            "pipeline_model_parallel_size": 1,
            "page_size": 64,
            "chunked_prefill_size": 256,
            "engine": "sglang",
        }
    ]

    # 4) vllm space with ONLY nodes-aware dims (empty node_unaware_tune_space).
    cfg_nodes_only = OmegaConf.create(
        {
            "experiment": {
                "auto_tuner": {
                    "engines": ["vllm"],
                    "cards": 4,
                    "space": {
                        "vllm": {
                            "tensor_model_parallel_size": [2],
                            "pipeline_model_parallel_size": [2],
                        }
                    },
                }
            }
        }
    )
    s_nodes_only = ServeSearcher(cfg_nodes_only)
    assert s_nodes_only.strategies == [
        {
            "tensor_model_parallel_size": 2,
            "pipeline_model_parallel_size": 2,
            "engine": "vllm",
        }
    ]

    # 5) vllm space with ONLY node-unaware dims (no tp/pp/instance) must not crash.
    cfg_unaware_only = OmegaConf.create(
        {
            "experiment": {
                "auto_tuner": {
                    "engines": ["vllm"],
                    "cards": 4,
                    "space": {"vllm": {"block_size": [16, 32]}},
                }
            }
        }
    )
    s_unaware = ServeSearcher(cfg_unaware_only)
    assert s_unaware.strategies == [
        {"block_size": 16, "engine": "vllm"},
        {"block_size": 32, "engine": "vllm"},
    ]

    # 6) cards=1 default engines, string engines="llama_cpp", space=None, and space={vllm: None}.
    s_one_card = ServeSearcher(
        OmegaConf.create({"experiment": {"auto_tuner": {"cards": 1, "space": None}}})
    )
    assert {st["engine"] for st in s_one_card.strategies} == {"vllm", "llama_cpp"}
    vllm_one = [st for st in s_one_card.strategies if st["engine"] == "vllm"]
    assert all(
        st["tensor_model_parallel_size"] == 1
        and st["pipeline_model_parallel_size"] == 1
        and st["instance"] == 1
        for st in vllm_one
    )

    s_str_engine = ServeSearcher(
        OmegaConf.create({"experiment": {"auto_tuner": {"engines": "llama_cpp", "cards": 1}}})
    )
    assert {st["engine"] for st in s_str_engine.strategies} == {"llama_cpp"}

    s_none_engine = ServeSearcher(
        OmegaConf.create(
            {
                "experiment": {
                    "auto_tuner": {"engines": ["vllm"], "cards": 2, "space": {"vllm": None}}
                }
            }
        )
    )
    assert len(s_none_engine.strategies) > 0
    assert all(
        st["tensor_model_parallel_size"] * st["pipeline_model_parallel_size"] * st["instance"] == 2
        for st in s_none_engine.strategies
    )

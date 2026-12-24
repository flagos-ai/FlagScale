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

from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

from flagscale.runner.auto_tuner.hetero.hetero_pruner import HeteroPruner
from flagscale.runner.auto_tuner.hetero.hetero_recorder import HeteroRecorder
from flagscale.runner.auto_tuner.hetero.hetero_theoretical_memory import (
    _calculate_attn_activation_components,
    _calculate_embedding_activation,
    _calculate_mlp_activation_components,
    _calculate_moe_gate_activation,
    _calculate_output_layer_activation,
    hetero_compute_activation_memory,
    hetero_compute_weight_and_optimizer_memory,
    hetero_report_theoretical_memory,
)
from flagscale.runner.auto_tuner.prune.history import (
    _HISTORY_BASED_PRUNE_FUNC,
    prune_by_micro_batch_size,
    prune_by_sequence_parallel,
)


def _make_base_args(**overrides):
    defaults = dict(
        num_layers=16,
        hidden_size=4096,
        ffn_hidden_size=14336,
        moe_ffn_hidden_size=2048,
        num_attention_heads=32,
        num_query_groups=8,
        kv_channels=128,
        num_experts=64,
        moe_layer_freq=1,
        moe_router_topk=2,
        moe_shared_expert_intermediate_size=0,
        swiglu=True,
        padded_vocab_size=128256,
        seq_length=4096,
        micro_batch_size=1,
        data_parallel_size=2,
        tensor_model_parallel_size=2,
        context_parallel_size=1,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=2,
        pipeline_model_parallel_size=2,
        use_distributed_optimizer=True,
        untie_embeddings_and_output_weights=True,
        sequence_parallel=True,
        multi_latent_attention=False,
        qk_layernorm=False,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_hetero_cfg(exp_dir):
    return OmegaConf.create(
        {
            "experiment": {
                "exp_dir": str(exp_dir),
                "runner": {},
                "auto_tuner": {},
            },
            "train": {
                "model": {
                    "num_layers": 16,
                    "global_batch_size": 16,
                    "untie_embeddings_and_output_weights": True,
                }
            },
        }
    )


def _make_strategy(**overrides):
    base = {
        "idx": 1,
        "pipeline_model_parallel_size": 2,
        "hetero_pipeline_layer_split": [8, 8],
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, 1]],
        "hetero_device_types": ["A100", "910B"],
        "tensor_model_parallel_size": 2,
        "context_parallel_size": 1,
        "expert_model_parallel_size": 1,
        "data_parallel_size": 2,
        "micro_batch_size": 1,
        "use_distributed_optimizer": True,
        "sequence_parallel": True,
        "use_recompute": False,
        "recompute_method": None,
        "recompute_granularity": None,
        "recompute_num_layers": None,
        "num_layers_per_virtual_pipeline_stage": None,
        "decoder_first_pipeline_num_layers": None,
        "decoder_last_pipeline_num_layers": None,
    }
    base.update(overrides)
    return base


def test_hetero_moe_activation_memory_exact_and_flash_attn_delta(monkeypatch):
    base_args = _make_base_args()
    strategy = {
        "hetero_process_meshes": [[2, 1, 2, 2, 1], [2, 1, 2, 2, 1]],
        "hetero_pipeline_layer_split": [8, 8],
        "pipeline_model_parallel_size": 2,
        "micro_batch_size": 1,
        "sequence_parallel": True,
        "recompute_method": None,
        "recompute_granularity": None,
        "recompute_num_layers": 0,
    }
    cfg = OmegaConf.create({"train": {"model": {"global_batch_size": 16}}})

    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    acts_flash = hetero_compute_activation_memory(base_args, strategy, cfg)
    assert all(a > 0 for a in acts_flash)

    # Exact formula check (including embedding/output activations, 8 layers * 2 in-flight microbatches)
    attn_comps = _calculate_attn_activation_components(base_args)
    expert_comps = _calculate_mlp_activation_components(base_args, is_expert=True)
    gate_act = _calculate_moe_gate_activation(base_args)
    emb_act = _calculate_embedding_activation(base_args)
    out_act = _calculate_output_layer_activation(base_args)
    expected_layer_flash = (
        (attn_comps["tp_scaled"] - attn_comps["bass"]) / 2
        + attn_comps["not_tp_scaled"] / 2
        + gate_act / 2
        + expert_comps["tp_scaled"] / 2
        + expert_comps["not_tp_scaled"] / 2
    )
    assert acts_flash[0] == pytest.approx(2 * (8 * expected_layer_flash + emb_act / 2))
    assert acts_flash[1] == pytest.approx(2 * (8 * expected_layer_flash + out_act / 2))

    # NVTE_FLASH_ATTN=0 must exceed NVTE_FLASH_ATTN=1 by exactly (8 * 2 * bass / tp) per stage.
    monkeypatch.setenv("NVTE_FLASH_ATTN", "0")
    acts_no_flash = hetero_compute_activation_memory(base_args, strategy, cfg)
    expected_bass_delta = 2 * 8 * (attn_comps["bass"] / 2)
    assert acts_no_flash[0] - acts_flash[0] == pytest.approx(expected_bass_delta)
    assert acts_no_flash[1] - acts_flash[1] == pytest.approx(expected_bass_delta)

    # Selective recompute with NVTE_FLASH_ATTN=0 must match NVTE_FLASH_ATTN=1 exactly.
    strategy_sel = dict(strategy, recompute_granularity="selective")
    acts_sel = hetero_compute_activation_memory(base_args, strategy_sel, cfg)
    assert acts_sel == pytest.approx(acts_flash)


def test_hetero_flash_attn_bass_divided_by_tp_when_sp_disabled_and_mla(monkeypatch):
    # When TP=4 and sequence_parallel=False (sp_divisor=1), bass must be divided by tp=4,
    # NOT sp_divisor=1. Also checks dense full-recompute partial standard layers and MLA.
    monkeypatch.setenv("NVTE_FLASH_ATTN", "1")
    base_args = _make_base_args(
        num_experts=0,
        moe_layer_freq=0,
        tensor_model_parallel_size=4,
        sequence_parallel=False,
        seq_length=8192,
    )
    strategy = {
        "hetero_process_meshes": [[4, 1, 1, 1, 1]],
        "hetero_pipeline_layer_split": [16],
        "pipeline_model_parallel_size": 1,
        "micro_batch_size": 1,
        "sequence_parallel": False,
        "recompute_method": None,
        "recompute_granularity": None,
        "recompute_num_layers": 0,
    }
    cfg = OmegaConf.create({"train": {"model": {"global_batch_size": 4}}})
    acts = hetero_compute_activation_memory(base_args, strategy, cfg)

    attn_comps = _calculate_attn_activation_components(base_args)
    dense_comps = _calculate_mlp_activation_components(base_args, is_expert=False)
    emb_act = _calculate_embedding_activation(base_args)
    out_act = _calculate_output_layer_activation(base_args)
    expected_attn_per_layer = (attn_comps["tp_scaled"] - attn_comps["bass"]) / 4 + attn_comps[
        "not_tp_scaled"
    ]
    expected_dense_per_layer = dense_comps["tp_scaled"] / 4 + dense_comps["not_tp_scaled"]
    assert expected_attn_per_layer > 0
    assert len(acts) == 1
    assert acts[0] == pytest.approx(
        16 * (expected_attn_per_layer + expected_dense_per_layer) + emb_act + out_act
    )

    # Full recompute on 8 of 16 layers: 8 recomputed (input_act_proxy) + 8 standard (attn + dense).
    strategy_recomp = dict(
        strategy,
        recompute_method="uniform",
        recompute_granularity="full",
        recompute_num_layers=8,
    )
    acts_recomp = hetero_compute_activation_memory(base_args, strategy_recomp, cfg)
    expected_recomp = (
        8 * attn_comps["not_tp_scaled"]
        + 8 * (expected_attn_per_layer + expected_dense_per_layer)
        + emb_act
        + out_act
    )
    assert acts_recomp[0] == pytest.approx(expected_recomp)
    assert acts_recomp[0] < acts[0]

    # Mixed dense/MoE + MLA sanity check: strictly positive and finite.
    mla_args = _make_base_args(
        multi_latent_attention=True,
        qk_head_dim=128,
        qk_pos_emb_head_dim=64,
        v_head_dim=128,
        moe_layer_freq=2,
        tensor_model_parallel_size=4,
        sequence_parallel=False,
    )
    acts_mla = hetero_compute_activation_memory(mla_args, strategy, cfg)
    assert len(acts_mla) == 1 and acts_mla[0] > 0


def test_hetero_static_memory_embeddings_zero_pp_malformed_and_none_etp():
    cfg = OmegaConf.create({"train": {"model": {"global_batch_size": 16}}})
    base_untied = _make_base_args(
        num_experts=0,
        moe_layer_freq=0,
        untie_embeddings_and_output_weights=True,
    )
    base_tied = _make_base_args(
        num_experts=0,
        moe_layer_freq=0,
        untie_embeddings_and_output_weights=False,
    )
    emb_bytes_per_rank = (base_untied.hidden_size * base_untied.padded_vocab_size / 2) * (
        4 + 12 / 2
    )
    final_ln_bytes_per_rank = (2 * base_untied.hidden_size / 2) * (4 + 12 / 2)

    # 1) 2-mesh PP=2: both untied and tied put 1x embedding on mesh 0 and 1x on mesh 1
    # (never 2x + 1x = 3x). Mesh 1 differs from mesh 0 only by final layernorm.
    strategy_2m = {
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, 1]],
        "hetero_pipeline_layer_split": [8, 8],
        "pipeline_model_parallel_size": 2,
    }
    mem_2m_untied = hetero_compute_weight_and_optimizer_memory(base_untied, strategy_2m, cfg)
    mem_2m_tied = hetero_compute_weight_and_optimizer_memory(base_tied, strategy_2m, cfg)
    assert mem_2m_untied[1] - mem_2m_untied[0] == pytest.approx(final_ln_bytes_per_rank)
    assert mem_2m_tied[1] - mem_2m_tied[0] == pytest.approx(final_ln_bytes_per_rank)
    assert mem_2m_untied[0] == pytest.approx(mem_2m_tied[0])

    # 2) Single mesh PP=1: untie=True holds 2x embeddings (input + output) vs 1x when tied.
    strategy_1m_pp1 = {
        "hetero_process_meshes": [[2, 1, 1, 2, 1]],
        "hetero_pipeline_layer_split": [16],
        "pipeline_model_parallel_size": 1,
    }
    mem_1m_untied = hetero_compute_weight_and_optimizer_memory(base_untied, strategy_1m_pp1, cfg)
    mem_1m_tied = hetero_compute_weight_and_optimizer_memory(base_tied, strategy_1m_pp1, cfg)
    assert mem_1m_untied[0] - mem_1m_tied[0] == pytest.approx(emb_bytes_per_rank)

    # 3) Single mesh with PP=2: each rank holds at most 1 stage (1x embedding, not 2x).
    strategy_1m_pp2 = {
        "hetero_process_meshes": [[2, 1, 1, 2, 2]],
        "hetero_pipeline_layer_split": [8, 8],
        "pipeline_model_parallel_size": 2,
    }
    mem_1m_pp2_untied = hetero_compute_weight_and_optimizer_memory(
        base_untied, strategy_1m_pp2, cfg
    )
    mem_1m_pp2_tied = hetero_compute_weight_and_optimizer_memory(base_tied, strategy_1m_pp2, cfg)
    assert mem_1m_pp2_untied[0] == pytest.approx(mem_1m_pp2_tied[0])
    assert mem_1m_untied[0] - mem_1m_pp2_untied[0] == pytest.approx(emb_bytes_per_rank)

    # 4) Inactive mesh with pp_mesh_val == 0 must receive 0 static memory (no embeddings/final norm);
    # active mesh holding the sole stage (PP=1, untie=True) must receive 2x embeddings + final norm.
    strategy_zero_tail = {
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, 0]],
        "hetero_pipeline_layer_split": [16],
        "pipeline_model_parallel_size": 1,
    }
    mem_zero_tail = hetero_compute_weight_and_optimizer_memory(base_untied, strategy_zero_tail, cfg)
    assert mem_zero_tail[0] == pytest.approx(mem_1m_untied[0])
    assert mem_zero_tail[1] == 0

    strategy_zero_head = {
        "hetero_process_meshes": [[2, 1, 1, 2, 0], [2, 1, 1, 2, 2]],
        "hetero_pipeline_layer_split": [8, 8],
        "pipeline_model_parallel_size": 2,
    }
    mem_zero_head = hetero_compute_weight_and_optimizer_memory(base_untied, strategy_zero_head, cfg)
    assert mem_zero_head[0] == 0
    assert mem_zero_head[1] == pytest.approx(mem_1m_pp2_untied[0])

    # 5) Malformed mesh entry must be safely skipped instead of crashing global_pp_size pre-scan.
    strategy_malformed = {
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, "bad"]],
        "hetero_pipeline_layer_split": [16],
        "pipeline_model_parallel_size": 1,
    }
    mem_malformed = hetero_compute_weight_and_optimizer_memory(base_untied, strategy_malformed, cfg)
    assert list(mem_malformed.keys()) == [0]
    assert mem_malformed[0] == pytest.approx(mem_1m_untied[0])

    # 6) Direct callers passing expert_tensor_parallel_size=None must fall back to TP=2 exactly.
    moe_strategy = {
        "hetero_process_meshes": [[2, 1, 2, 2, 1], [2, 1, 2, 2, 1]],
        "hetero_pipeline_layer_split": [8, 8],
        "pipeline_model_parallel_size": 2,
        "micro_batch_size": 1,
        "sequence_parallel": True,
    }
    peaks_none_etp = hetero_report_theoretical_memory(
        moe_strategy, cfg, _make_base_args(expert_tensor_parallel_size=None)
    )
    peaks_explicit_etp = hetero_report_theoretical_memory(
        moe_strategy, cfg, _make_base_args(expert_tensor_parallel_size=2)
    )
    assert peaks_none_etp == peaks_explicit_etp
    assert all(isinstance(p, int) and p > 0 for p in peaks_none_etp)


def test_register_preserves_names_and_hetero_pruner_soundness(tmp_path):
    # 1) @register must preserve __name__ so HeteroPruner does not match all 31 hooks as "wrapper".
    names = [fn.__name__ for fn in _HISTORY_BASED_PRUNE_FUNC]
    assert prune_by_sequence_parallel.__name__ == "prune_by_sequence_parallel"
    assert prune_by_micro_batch_size.__name__ == "prune_by_micro_batch_size"
    assert "wrapper" not in names
    assert len(set(names)) == len(names)

    cfg = _make_hetero_cfg(tmp_path)
    pruner = HeteroPruner(cfg)

    # 2) OOM at (do=False, sp=False, mbs=1) must NOT prune lower-memory (do=True) or (sp=True).
    oom_no_do_sp = _make_strategy(
        idx=1,
        use_distributed_optimizer=False,
        sequence_parallel=False,
        max_mem_per_device={"A100": "OOM", "910B": "OOM"},
        performance=None,
    )
    for do_flag, sp_flag in ((False, True), (True, False), (True, True)):
        cand = _make_strategy(idx=2, use_distributed_optimizer=do_flag, sequence_parallel=sp_flag)
        assert pruner.prune(cand, [oom_no_do_sp]) is False

    # Same (do=False, sp=False, mbs=1) MUST be pruned by Type B hetero OOM history.
    same_cand = _make_strategy(idx=3, use_distributed_optimizer=False, sequence_parallel=False)
    assert pruner.prune(same_cand, [oom_no_do_sp]) is True

    # 3) Dict-formatted OOM AND partial-device OOM (even when max_mem=None & performance set)
    # must trigger standard MBS OOM pruning and SP OOM pruning on identical topology.
    partial_oom = _make_strategy(
        idx=4,
        micro_batch_size=1,
        sequence_parallel=True,
        max_mem=None,
        max_mem_per_device={"A100": "OOM", "910B": 30000.0},
        performance=123.0,
    )
    larger_mbs = _make_strategy(idx=5, micro_batch_size=2, sequence_parallel=True)
    assert pruner.prune(larger_mbs, [partial_oom]) is True
    assert "prune_by_micro_batch_size" in larger_mbs["prune_reason"]
    assert larger_mbs["max_mem"] == "OOM"

    # Smaller MBS against an OOM record with stale performance must NOT be performance-pruned.
    oom_mbs2 = _make_strategy(
        idx=6,
        micro_batch_size=2,
        max_mem=None,
        max_mem_per_device={"A100": "OOM", "910B": 30000.0},
        performance=123.0,
    )
    smaller_mbs = _make_strategy(idx=7, micro_batch_size=1)
    assert pruner.prune(smaller_mbs, [oom_mbs2]) is False

    # SP=False when SP=True OOM'd on same hetero topology -> pruned by _corrected_prune_by_sequence_parallel.
    sp_false = _make_strategy(idx=8, micro_batch_size=1, sequence_parallel=False)
    assert pruner._corrected_prune_by_sequence_parallel(cfg, sp_false, [partial_oom]) is True

    # 4) Performance pruning must preserve `performance` and NOT overwrite `max_mem` with "OOM".
    fast_mbs2 = _make_strategy(
        idx=9,
        micro_batch_size=2,
        max_mem_per_device={"A100": 24000.0, "910B": 22000.0},
        performance=420.5,
    )
    perf_pruned = _make_strategy(idx=10, micro_batch_size=1)
    assert pruner.prune(perf_pruned, [fast_mbs2]) is True
    assert perf_pruned["performance"] == 420.5
    assert perf_pruned["max_mem"] == 24000.0

    # 5) Distinct per-stage refined-recompute schedules must NOT cross-prune (OOM or performance)
    # even though HeteroSearcher stamps identical proxy recompute fields on both.
    oom_refined_off = _make_strategy(
        idx=11,
        micro_batch_size=1,
        use_recompute=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        recompute_granularity_per_stage_micro_batch=[[2, 8, 0]],
        recompute_method_per_stage_micro_batch=[[2, 8, 0]],
        recompute_num_layers_per_stage_micro_batch=[[2, 8, 0]],
        max_mem_per_device={"A100": "OOM", "910B": "OOM"},
        performance=None,
    )
    cand_refined_on = _make_strategy(
        idx=12,
        micro_batch_size=2,
        use_recompute=True,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        recompute_granularity_per_stage_micro_batch=[[2, 4, 1]],
        recompute_method_per_stage_micro_batch=[[2, 4, 1]],
        recompute_num_layers_per_stage_micro_batch=[[2, 4, 8]],
    )
    assert pruner.prune(cand_refined_on, [oom_refined_off]) is False

    # 6) Different hetero layer split must NOT falsely trigger homogeneous MBS pruning.
    diff_split = _make_strategy(idx=13, micro_batch_size=2, hetero_pipeline_layer_split=[6, 10])
    assert pruner.prune(diff_split, [partial_oom]) is False

    # 7) Minimal hetero dicts (missing homogeneous keys) and non-int recompute_num_layers
    # must not crash with KeyError or TypeError.
    minimal_hist = {
        "pipeline_model_parallel_size": 2,
        "hetero_pipeline_layer_split": [8, 8],
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, 1]],
        "hetero_device_types": ["A100", "910B"],
        "max_mem_per_device": {"A100": "OOM", "910B": "OOM"},
    }
    minimal_cand = {
        "pipeline_model_parallel_size": 2,
        "hetero_pipeline_layer_split": [8, 8],
        "hetero_process_meshes": [[2, 1, 1, 2, 1], [2, 1, 1, 2, 1]],
        "hetero_device_types": ["A100", "910B"],
    }
    assert pruner.prune(minimal_cand, [minimal_hist]) is False

    list_recomp_hist = _make_strategy(
        idx=14,
        use_recompute=True,
        recompute_method="block",
        recompute_granularity="full",
        recompute_num_layers=[1, 2],
        max_mem_per_device={"A100": "OOM", "910B": "OOM"},
    )
    list_recomp_cand = _make_strategy(
        idx=15,
        use_recompute=True,
        recompute_method="block",
        recompute_granularity="full",
        recompute_num_layers=None,
    )
    assert pruner.prune(list_recomp_cand, [list_recomp_hist]) is False


def test_hetero_recorder_populates_max_mem_on_oom_and_success(tmp_path):
    cfg = _make_hetero_cfg(tmp_path)
    recorder = HeteroRecorder(cfg)
    recorder.get_all_performance_and_host_paths = lambda task: ("/dev/null", "/dev/null")

    # 1) OOM case
    recorder.grep_max_memory = lambda path: {}
    recorder.grep_performance = lambda path, metric: None
    recorder.grep_error = lambda path: {"OOM"}
    s_oom = _make_strategy(idx=1)
    recorder.record(SimpleNamespace(), s_oom)
    assert s_oom["max_mem_per_device"] == {"A100": "OOM", "910B": "OOM"}
    assert s_oom["max_mem"] == "OOM"
    assert s_oom["performance"] is None

    # 2) Success case (ignores non-numeric / bool values)
    recorder.grep_max_memory = lambda path: {"A100": 31200.5, "910B": 28400.0, "flag": True}
    recorder.grep_performance = lambda path, metric: 512.0
    recorder.grep_error = lambda path: set()
    s_ok = _make_strategy(idx=2)
    recorder.record(SimpleNamespace(), s_ok)
    assert s_ok["max_mem"] == 31200.5
    assert s_ok["performance"] == 512.0

    # 3) Empty memory / non-OOM error case
    recorder.grep_max_memory = lambda path: {}
    recorder.grep_performance = lambda path, metric: None
    recorder.grep_error = lambda path: {"NCCL_TIMEOUT"}
    s_err = _make_strategy(idx=3)
    recorder.record(SimpleNamespace(), s_err)
    assert s_err["max_mem"] is None
    assert s_err["error"] == "NCCL_TIMEOUT"

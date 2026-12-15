# Copyright 2026 FlagOS Contributors
# Licensed under the Apache License, Version 2.0.
"""DSv4 configuration, MTP compatibility and normalization conventions.

No model construction, expected-shape table, storage or independent conversion
pipeline. User-declared tensor layouts are executed by the shared compiler.
"""

import re
from copy import deepcopy

from tools.checkpoint.hf_mcore_dcp import MappingError

LAYER_RATIOS = {
    "sliding_attention": 0,
    "compressed_sparse_attention": 4,
    "heavily_compressed_attention": 128,
}

# DSpark is stored in the MTP namespace, but is not the ordinary mHC MTP
# architecture (enorm/hnorm/e_proj/h_proj) supported by current MCore.
_DSPARK_PARAMETER = re.compile(
    r"mtp\.\d+\.(?:main_proj\.weight|main_norm\.weight|"
    r"markov_head\.markov_w[12]\.weight|confidence_head\.proj\.weight)\Z"
)
_HF_NORM = re.compile(
    r"(?:norm|(?:layers|mtp)\.\d+\.(?:attn_norm|ffn_norm|enorm|hnorm|norm|"
    r"main_norm|attn\.(?:q_norm|kv_norm|(?:indexer\.)?compressor\.norm)))\.weight\Z"
)


def _no_mtp(mapping):
    """Require an explicit, consistent opt-out in both conversion directions."""
    ignore = mapping.get("ignore", {})
    return (
        "mtp.*" in ignore.get("hf", [])
        and "mtp.layers.*" in ignore.get("mcore", [])
        and mapping.get("mcore_args", {}).get("mtp_num_layers") == 0
        and mapping.get("hf_config", {}).get("num_nextn_predict_layers") == 0
    )


def _disable_dspark(config):
    config.update(
        num_nextn_predict_layers=0,
        dspark_block_size=0,
        dspark_target_layer_ids=[],
        dspark_noise_token_id=0,
        dspark_markov_rank=0,
    )


def normalize_config(config, forward, keys):
    config = deepcopy(config)
    if forward:
        if "compress_ratios" not in config:
            rates = {**LAYER_RATIOS, **config.get("compress_rates", {})}
            config["compress_ratios"] = [rates[k] for k in config["layer_types"]]
        if "num_hash_layers" not in config:
            layers = config.get("mlp_layer_types", [])
            config["num_hash_layers"] = next(
                (i for i, kind in enumerate(layers) if kind != "hash_moe"), len(layers)
            )
        config.setdefault("num_nextn_predict_layers", 0)
        # Official DSpark releases can have a stale count in config.json. The
        # actual MTP namespace is authoritative; no tensors are loaded here.
        mtp_layers = {
            int(match.group(1)) for name in keys if (match := re.match(r"mtp\.(\d+)\.", name))
        }
        if mtp_layers:
            count = max(mtp_layers) + 1
            if mtp_layers != set(range(count)):
                raise MappingError("MTP tensor layer ids must be contiguous from zero")
            config["num_nextn_predict_layers"] = count
        if len(config["compress_ratios"]) == config["num_hidden_layers"]:
            config["compress_ratios"] = (
                list(config["compress_ratios"]) + [0] * config["num_nextn_predict_layers"]
            )
        config.setdefault("n_shared_experts", 1)
        config.setdefault("tie_word_embeddings", False)
        config.setdefault(
            "moe_router_enable_expert_bias", any(k.endswith(".ffn.gate.bias") for k in keys)
        )
        scaling = dict(config.get("rope_scaling") or {})
        scaling["rope_type"] = scaling.pop("type", scaling.get("rope_type", "rope"))
        if scaling["rope_type"] == "default":
            scaling["rope_type"] = "rope"
        if scaling["rope_type"] == "yarn":
            scaling.setdefault("mscale", 1.0)
            scaling.setdefault("mscale_all_dim", 0.0)
        config["rope_scaling"] = scaling
    else:
        config["moe_router_enable_expert_bias"] = bool(
            config.get("moe_router_enable_expert_bias")
        ) or (config.get("moe_router_load_balancing_type") == "quantile_balancing")
        config["rope_type"] = config.get("rope_type") or "yarn"
        if config["rope_type"] == "yarn":
            config.setdefault("beta_fast", 32)
            config.setdefault("beta_slow", 1)
    return config


def finish_config(config, forward):
    config = deepcopy(config)
    if forward:
        count = config["num_layers"] + (config.get("mtp_num_layers", 0) or 0)
        config["csa_compress_ratios"] = config["csa_compress_ratios"][:count]
    else:
        layers = config["num_hidden_layers"]
        mtp = config.get("num_nextn_predict_layers", 0) or 0
        ratios = list(config["compress_ratios"])
        if len(ratios) == layers:
            ratios.extend([0] * mtp)
        if len(ratios) < layers + mtp:
            raise MappingError("Compression layout is shorter than the configured layer count")
        config["compress_ratios"] = ratios[: layers + mtp]
        names = {v: k for k, v in LAYER_RATIOS.items()}
        # Unknown ratios can still be used with explicit rules; keep their numeric form.
        config["layer_types"] = [names.get(r, str(r)) for r in ratios[:layers]]
        config["compress_rates"] = {names[r]: r for r in names if r}
        config["mlp_layer_types"] = [
            "hash_moe" if i < config.get("num_hash_layers", 0) else "moe" for i in range(layers)
        ]
        if (config.get("rope_scaling") or {}).get("rope_type") != "yarn":
            config["rope_scaling"] = None
    return config


def prepare_mapping(mapping, configs, specs, forward):
    mapping = deepcopy(mapping)
    hf, mc = configs["hf"], configs["mcore"]
    if _no_mtp(mapping):
        # The standalone override deliberately drops the whole namespace, not
        # just the five unmatched DSpark parameters. Remove scopes as well so
        # mandatory ordinary-MTP rules cannot run on this lossy conversion.
        mapping["scopes"]["layer"] = [
            scope for scope in mapping["scopes"]["layer"] if not scope["hf"].startswith("mtp.")
        ]
        mapping["scopes"]["mtp"] = []
        _disable_dspark(hf)
        hf["compress_ratios"] = list(hf["compress_ratios"][: hf["num_hidden_layers"]])
        mc["mtp_num_layers"] = 0
        mc["csa_compress_ratios"] = list(mc["csa_compress_ratios"][: mc["num_layers"]])
    else:
        unsupported = sorted(name for name in specs if _DSPARK_PARAMETER.fullmatch(name))
        if hf.get("dspark_block_size") or unsupported:
            details = ", ".join(unsupported) or "dspark_block_size is enabled"
            raise MappingError(
                "Official DSv4 MTP/DSpark is not supported by current MCore: "
                "its main_proj/main_norm, Markov and confidence heads have no "
                f"corresponding modules ({details}). Standard mHC MTP projection "
                "rules are not equivalent. To deliberately discard ALL MTP/DSpark "
                "weights, pass --mapping-override "
                "tools/checkpoint/deepseek_v4/no_mtp.yaml; this is a lossy, "
                "base-model-only conversion."
            )
    config = hf if forward else mc
    if config.get("moe_router_enable_expert_bias"):
        return mapping
    biases = [r for r in mapping["rules"] if r["id"] == "router_bias"]
    if not biases:
        return mapping
    mapping["rules"] = [r for r in mapping["rules"] if r["id"] != "router_bias"]
    hf = configs["hf"]
    for rule in biases:
        templates = rule["hf"]
        for scope in mapping["scopes"][rule["scope"]]:
            mtp = scope["hf"].startswith("mtp.")
            count = (hf.get("num_nextn_predict_layers", 0) or 0) if mtp else hf["num_hidden_layers"]
            start = 0 if mtp else hf.get("num_hash_layers", 0)
            for layer in range(start, count):
                for template in templates:
                    name = (scope["hf"] + template).format(layer=layer)
                    if forward:
                        mapping.setdefault("zero_checks", {}).setdefault("hf", []).append(name)
                    else:
                        mapping["rules"].append(
                            {
                                "id": "zero:" + name,
                                "hf": [name],
                                "mcore": [],
                                "generate": {
                                    "side": "hf",
                                    "shape": [hf["n_routed_experts"]],
                                    "dtype": "F32",
                                    "value": 0,
                                },
                            }
                        )
    return mapping


def _norm_to_zero_centered(tensor):
    return tensor - 1


def _norm_from_zero_centered(tensor):
    return tensor + 1


def tensor_transforms(configs, shapes, forward):
    """HF RMSNorm stores gamma, while zero-centered MCore stores gamma - 1.

    Region profiles use HF names in both directions. Limit arithmetic to the
    actual RMSNorm weights; hyper-connection scales and other weights must not
    acquire a normalization offset. The default mapping uses ordinary gamma.
    """
    if not configs["mcore"].get("layernorm_zero_centered_gamma", False):
        return {}
    transform = _norm_to_zero_centered if forward else _norm_from_zero_centered
    return {name: transform for name in shapes if _HF_NORM.fullmatch(name)}


def export_config(config):
    config = deepcopy(config)
    if not (config.get("num_nextn_predict_layers", 0) or 0):
        _disable_dspark(config)
    return config

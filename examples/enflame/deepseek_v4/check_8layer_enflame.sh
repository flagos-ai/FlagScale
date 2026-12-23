#!/usr/bin/env bash
export DSV4_EXP_NAME=${DSV4_EXP_NAME:-deepseek_v4_flash_0731_8layer_enflame_throughput}
export DSV4_HF_PATH=${DSV4_HF_PATH:-/home/pretrained_models/deepseek-v4-flash-0731}
export DSV4_TOKENIZER_PATH=${DSV4_TOKENIZER_PATH:-/home/xijun.gong/data/deepseek_v4/tokenizer_sft}
export DSV4_LOAD=${DSV4_LOAD:-/home/xijun.gong/pretrained_models_deepseek_v4_flash_0731_8layer_tp1_pp2_ep2_etp1}
export DSV4_MEGATRON_PATH=${DSV4_MEGATRON_PATH:-/home/xijun.gong/Megatron-LM-FL}
export DSV4_OUTPUT_DIR=${DSV4_OUTPUT_DIR:-/home/xijun.gong/outputs/deepseek_v4_flash_0731_8layer_enflame}
export DSV4_DATA_PATH=${DSV4_DATA_PATH:-/home/xijun.gong/data/deepseek_v4/code_alpaca_20k_deepseek_text_document}
export DSV4_MASTER_ADDR=${DSV4_MASTER_ADDR:-127.0.0.1}
export DSV4_MASTER_PORT=${DSV4_MASTER_PORT:-28960}
export DSV4_SSH_PORT=${DSV4_SSH_PORT:-2222}
export DSV4_NNODES=${DSV4_NNODES:-1}
export DSV4_NPROC_PER_NODE=${DSV4_NPROC_PER_NODE:-8}
export DSV4_TP=${DSV4_TP:-1}
export DSV4_PP=${DSV4_PP:-2}
export DSV4_CP=${DSV4_CP:-1}
export DSV4_EP=${DSV4_EP:-2}
export DSV4_ETP=${DSV4_ETP:-1}
export DSV4_NUM_LAYERS=${DSV4_NUM_LAYERS:-8}
export DSV4_PP_LAYOUT=${DSV4_PP_LAYOUT:-Et*4|t*4L}
export DSV4_CSA_COMPRESS_RATIOS=${DSV4_CSA_COMPRESS_RATIOS:-"[0,0,4,128,4,128,4,128]"}
export DSV4_SEQ_LENGTH=${DSV4_SEQ_LENGTH:-1024}
export DSV4_MAX_POSITION_EMBEDDINGS=${DSV4_MAX_POSITION_EMBEDDINGS:-1048576}
export DSV4_MICRO_BATCH_SIZE=${DSV4_MICRO_BATCH_SIZE:-1}
export DSV4_GLOBAL_BATCH_SIZE=${DSV4_GLOBAL_BATCH_SIZE:-32}
export DSV4_TRAIN_ITERS=${DSV4_TRAIN_ITERS:-15}
export DSV4_WAIT_TIMEOUT=${DSV4_WAIT_TIMEOUT:-7200}
export DSV4_HOSTFILE=${DSV4_HOSTFILE:-/home/xijun.gong/hostfile.txt}
export DSV4_VISIBLE_DEVICES=${DSV4_VISIBLE_DEVICES:-"$(seq -s, 0 $((DSV4_NPROC_PER_NODE - 1)))"}
export DSV4_FROM_SCRATCH=${DSV4_FROM_SCRATCH:-1}
export DSV4_MOCK_DATA=${DSV4_MOCK_DATA:-0}
export DSV4_SFT=${DSV4_SFT:-0}
export ENFLAME_ENABLE_AUTO_MIGRATION=1
set -euo pipefail

if [[ "$DSV4_MOCK_DATA" == "1" ]]; then
    DSV4_SFT=0
    export DSV4_SFT
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FLAGCALE_ROOT="$SCRIPT_DIR"
while [[ ! -d "$FLAGCALE_ROOT/flagscale" || ! -f "$FLAGCALE_ROOT/pyproject.toml" ]]; do
    PARENT_DIR="$(dirname "$FLAGCALE_ROOT")"
    if [[ "$PARENT_DIR" == "$FLAGCALE_ROOT" ]]; then
        echo "Cannot locate FlagScale root from $SCRIPT_DIR" >&2
        exit 1
    fi
    FLAGCALE_ROOT="$PARENT_DIR"
done

export FLAGCALE_ROOT
DSV4_CONFIG=${DSV4_CONFIG:-$FLAGCALE_ROOT/examples/enflame/deepseek_v4/conf/train_throughput_v4_flash_0731_8layer_enflame.yaml}
export DSV4_CONFIG

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

DSV4_PY_DEPS_PATH=${DSV4_PY_DEPS_PATH:-/opt/py-deps}
if [[ -d "$DSV4_PY_DEPS_PATH" ]]; then
    export PYTHONPATH="$DSV4_PY_DEPS_PATH:${PYTHONPATH:-}"
fi

export FS_PLATFORM=enflame
export MG_FL_PREFER=enflame
export TE_FL_SKIP_CUDA=1
export ENFLAME_FORCE_MEGATRON_PLATFORM=1
export PYTHONPATH="$FLAGCALE_ROOT:$FLAGCALE_ROOT/flagscale/train:$DSV4_MEGATRON_PATH:${PYTHONPATH:-}"

"$PYTHON_BIN" - <<'PY'
import json
import os
import re
import sys
from pathlib import Path

errors = []
warnings = []

def need_dir(value, label):
    path = Path(value)
    if not path.is_dir():
        errors.append(f"{label} directory missing: {path}")
    return path

def need_file(value, label):
    path = Path(value)
    if not path.is_file():
        errors.append(f"{label} file missing: {path}")
    return path

def parse_ratio(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            pass
    return None

config_path = need_file(os.environ["DSV4_CONFIG"], "config")
hf_path = need_dir(os.environ["DSV4_HF_PATH"], "HF")
tokenizer_path = need_dir(os.environ["DSV4_TOKENIZER_PATH"], "tokenizer")
megatron_path = need_dir(os.environ["DSV4_MEGATRON_PATH"], "Megatron-LM-FL")
mock_data = os.environ["DSV4_MOCK_DATA"] == "1"
sft = os.environ["DSV4_SFT"] == "1"
if mock_data and sft:
    errors.append("DSV4_MOCK_DATA=1 requires DSV4_SFT=0")
raw_data_path = os.environ["DSV4_DATA_PATH"]
if mock_data:
    data_path = Path("<mock>")
elif not raw_data_path.strip():
    errors.append("DSV4_DATA_PATH is empty")
    data_path = Path("<unset>")
else:
    data_path = Path(raw_data_path)
    if sft:
        if not data_path.is_file() and not data_path.is_dir():
            errors.append(f"data path missing: {data_path}")
    else:
        bin_path = Path(str(data_path) + ".bin")
        idx_path = Path(str(data_path) + ".idx")
        if not bin_path.is_file():
            errors.append(f"data bin missing: {bin_path}")
        if not idx_path.is_file():
            errors.append(f"data idx missing: {idx_path}")

entrypoint = Path(os.environ["FLAGCALE_ROOT"]) / "flagscale/train/megatron/train_deepseek_v4.py"
need_file(entrypoint, "train entrypoint")

layers = int(os.environ["DSV4_NUM_LAYERS"])
layout = os.environ["DSV4_PP_LAYOUT"]
ratios = parse_ratio(os.environ["DSV4_CSA_COMPRESS_RATIOS"])
if ratios is None:
    errors.append("DSV4_CSA_COMPRESS_RATIOS is not a JSON list")
elif len(ratios) != layers:
    errors.append(f"csa_compress_ratios length {len(ratios)} != num_layers {layers}")

stage_layers = []
for stage in layout.split("|"):
    count = 0
    for token, repeat in re.findall(r"([A-Za-z]+)\*(\d+)", stage):
        if "t" in token:
            count += int(repeat)
    stage_layers.append(count)
for stage in layout.split("|"):
    count = sum(1 for ch in stage if ch == "t" and not re.search(r"t\*\d+", stage))
    if count and not re.search(r"t\*\d+", stage):
        stage_layers[layout.split("|").index(stage)] += count
if len(stage_layers) != int(os.environ["DSV4_PP"]):
    errors.append(f"PP layout stages {len(stage_layers)} != DSV4_PP {os.environ['DSV4_PP']}")
if sum(stage_layers) != layers:
    errors.append(f"PP layout layer count {sum(stage_layers)} != num_layers {layers}")

total_processes = int(os.environ["DSV4_NNODES"]) * int(os.environ["DSV4_NPROC_PER_NODE"])
model_parallel = int(os.environ["DSV4_TP"]) * int(os.environ["DSV4_PP"]) * int(os.environ["DSV4_CP"])
if total_processes % model_parallel != 0:
    errors.append(f"world size {total_processes} not divisible by TP*PP*CP {model_parallel}")
else:
    dp_size = total_processes // model_parallel
    if dp_size % int(os.environ["DSV4_EP"]) != 0:
        errors.append(f"dp size {dp_size} not divisible by EP {os.environ['DSV4_EP']}")

hf_config_path = hf_path / "config.json"
if hf_config_path.is_file():
    hf_config = json.loads(hf_config_path.read_text(encoding="utf-8"))
    hf_layers = hf_config.get("num_hidden_layers")
    if hf_layers != layers:
        errors.append(f"HF num_hidden_layers {hf_layers} != DSV4_NUM_LAYERS {layers}")
    hf_ratios = parse_ratio(hf_config.get("csa_compress_ratios"))
    if hf_ratios is not None and hf_ratios != ratios:
        errors.append("HF csa_compress_ratios differs from DSV4_CSA_COMPRESS_RATIOS")
    for key in ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_layers"):
        if hf_config.get(key, 0) not in (0, None):
            errors.append(f"HF {key} is not disabled: {hf_config.get(key)}")
else:
    errors.append(f"HF config missing: {hf_config_path}")

try:
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(str(config_path))
    cfg_layers = int(cfg.train.model.num_layers)
    cfg_ratios = parse_ratio(cfg.train.model.csa_compress_ratios)
    cfg_layout = str(cfg.train.system.pipeline_model_parallel_layout)
    if cfg_layers != layers:
        errors.append(f"YAML num_layers {cfg_layers} != DSV4_NUM_LAYERS {layers}")
    if cfg_ratios != ratios:
        errors.append(f"YAML csa_compress_ratios {cfg_ratios} != {ratios}")
    if cfg_layout != layout:
        errors.append(f"YAML pp layout {cfg_layout} != DSV4_PP_LAYOUT {layout}")
except Exception as exc:
    errors.append(f"OmegaConf check failed: {type(exc).__name__}: {exc}")

load_path = Path(os.environ["DSV4_LOAD"])
if os.environ.get("DSV4_FROM_SCRATCH", "0") != "1":
    need_dir(load_path, "Megatron load")
    ckpt_files = sorted(load_path.rglob("*.pt"))
    if not ckpt_files:
        errors.append(f"No .pt checkpoint files under {load_path}")
    else:
        print(f"checkpoint_files={len(ckpt_files)} sample={ckpt_files[0]}")
        try:
            import torch
            try:
                ckpt = torch.load(ckpt_files[0], map_location="cpu", weights_only=False)
            except TypeError:
                ckpt = torch.load(ckpt_files[0], map_location="cpu")
            ckpt_args = ckpt.get("args", None) or ckpt.get("checkpoint_args", None)
            ckpt_layers = getattr(ckpt_args, "num_layers", None)
            if ckpt_layers is not None and int(ckpt_layers) != layers:
                errors.append(f"checkpoint num_layers {ckpt_layers} != DSV4_NUM_LAYERS {layers}")
            model_state = ckpt.get("model", None)
            if isinstance(model_state, dict):
                layer_ids = set()
                for key in model_state.keys():
                    match = re.search(r"(?:decoder|transformer)\.layers\.(\d+)\.", key)
                    if match:
                        layer_ids.add(int(match.group(1)))
                if layer_ids:
                    bad = sorted(layer_id for layer_id in layer_ids if layer_id >= layers)
                    if bad:
                        errors.append(f"checkpoint layer ids out of range: {bad[:8]}")
                    print(f"checkpoint_local_layers={sorted(layer_ids)}")
                else:
                    warnings.append("no layer ids matched in checkpoint model state")
        except Exception as exc:
            warnings.append(f"checkpoint inspect skipped: {type(exc).__name__}: {exc}")
else:
    warnings.append("DSV4_FROM_SCRATCH=1, checkpoint check skipped")

try:
    import torch
    import torch_gcu
    if not torch.gcu.is_available():
        errors.append("torch.gcu is not available")
    else:
        available = torch.gcu.device_count()
        required = int(os.environ["DSV4_NPROC_PER_NODE"])
        if available < required:
            errors.append(f"visible GCU devices {available} < required {required}")
        print(f"torch={torch.__version__} torch_gcu={torch_gcu.__version__} devices={available}")
except Exception as exc:
    errors.append(f"torch_gcu check failed: {type(exc).__name__}: {exc}")

try:
    import transformer_engine as te
    provider = getattr(te, "__migration_patch_provider__", None)
    if provider is None:
        errors.append("transformer_engine.__migration_patch_provider__ is None")
    else:
        module = provider.module()
        dtype = getattr(module, "DType", None)
        if dtype is None:
            errors.append(f"{module.__name__} has no DType")
        print(f"te_provider={module.__name__} DType={dtype}")
except Exception as exc:
    errors.append(f"TE provider check failed: {type(exc).__name__}: {exc}")

print(f"config={config_path}")
print(f"hf_path={hf_path}")
print(f"tokenizer_path={tokenizer_path}")
print(f"mock_data={mock_data} sft={sft} data_path={data_path}")
print(f"load_path={load_path if os.environ.get('DSV4_FROM_SCRATCH', '0') != '1' else '<from scratch>'}")
print(f"layers={layers} pp={os.environ['DSV4_PP']} ep={os.environ['DSV4_EP']} etp={os.environ['DSV4_ETP']}")
print(f"pp_layout={layout} stage_layers={stage_layers} csa={ratios}")
for warning in warnings:
    print(f"WARNING: {warning}")
for error in errors:
    print(f"ERROR: {error}", file=sys.stderr)
if errors:
    raise SystemExit(1)
print("CHECK_OK")
PY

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
export DSV4_FROM_SCRATCH=${DSV4_FROM_SCRATCH:-1}
export DSV4_MOCK_DATA=${DSV4_MOCK_DATA:-0}
export DSV4_SFT=${DSV4_SFT:-0}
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
export DSV4_SEQ_LENGTH=${DSV4_SEQ_LENGTH:-4096}
export DSV4_MAX_POSITION_EMBEDDINGS=${DSV4_MAX_POSITION_EMBEDDINGS:-1048576}
export DSV4_MICRO_BATCH_SIZE=${DSV4_MICRO_BATCH_SIZE:-1}
export DSV4_GLOBAL_BATCH_SIZE=${DSV4_GLOBAL_BATCH_SIZE:-32}
export DSV4_TRAIN_ITERS=${DSV4_TRAIN_ITERS:-15}
export DSV4_WAIT_TIMEOUT=${DSV4_WAIT_TIMEOUT:-7200}
export DSV4_HOSTFILE=${DSV4_HOSTFILE:-/home/xijun.gong/hostfile.txt}
export DSV4_VISIBLE_DEVICES=${DSV4_VISIBLE_DEVICES:-"$(seq -s, 0 $((DSV4_NPROC_PER_NODE - 1)))"}
export ENFLAME_ENABLE_AUTO_MIGRATION=1
set -euo pipefail

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

if [[ ! -d "$DSV4_HF_PATH" ]]; then
    echo "Missing HF model directory: $DSV4_HF_PATH" >&2
    exit 1
fi

if [[ ! -f "$DSV4_HF_PATH/config.json" ]]; then
    echo "Missing config.json: $DSV4_HF_PATH/config.json" >&2
    exit 1
fi

"$PYTHON_BIN" - "$DSV4_HF_PATH" "$DSV4_NUM_LAYERS" "$DSV4_CSA_COMPRESS_RATIOS" <<'PY'
import json
import sys
from pathlib import Path

hf_path = Path(sys.argv[1])
layers = int(sys.argv[2])
ratio_raw = sys.argv[3]
ratios = json.loads(ratio_raw)
if not isinstance(ratios, list):
    raise SystemExit("DSV4_CSA_COMPRESS_RATIOS must be a JSON list")
if len(ratios) != layers:
    raise SystemExit(f"DSV4_CSA_COMPRESS_RATIOS length {len(ratios)} != DSV4_NUM_LAYERS {layers}")

config_path = hf_path / "config.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
config["num_hidden_layers"] = layers
config["csa_compress_ratios"] = ratios
for key in ("num_nextn_predict_layers", "num_mtp_layers", "mtp_num_layers"):
    if key in config:
        config[key] = 0
config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
PY

echo "hf_path=$DSV4_HF_PATH"
echo "num_hidden_layers=$DSV4_NUM_LAYERS"
echo "csa_compress_ratios=$DSV4_CSA_COMPRESS_RATIOS"
echo "Updated config.json in place"

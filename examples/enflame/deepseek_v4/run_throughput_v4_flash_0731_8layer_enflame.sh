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
export ENFLAME_ENABLE_AUTO_MIGRATION=1
set -euo pipefail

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
source "$FLAGCALE_ROOT/examples/enflame/enflame_throughput.sh"
CONFIG="$FLAGCALE_ROOT/examples/enflame/deepseek_v4/conf/train_throughput_v4_flash_0731_8layer_enflame.yaml"
CONFIG_DIR="$(dirname "$CONFIG")"
CONFIG_NAME="$(basename "$CONFIG" .yaml)"

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

DSV4_PY_DEPS_PATH=${DSV4_PY_DEPS_PATH:-/opt/py-deps}
if [[ -d "$DSV4_PY_DEPS_PATH" ]]; then
    export PYTHONPATH="$DSV4_PY_DEPS_PATH:${PYTHONPATH:-}"
fi

DSV4_NNODES=${DSV4_NNODES:-1}
DSV4_NPROC_PER_NODE=${DSV4_NPROC_PER_NODE:-8}
DSV4_TP=${DSV4_TP:-1}
DSV4_PP=${DSV4_PP:-2}
DSV4_CP=${DSV4_CP:-1}
DSV4_EP=${DSV4_EP:-2}
DSV4_ETP=${DSV4_ETP:-1}
DSV4_NUM_LAYERS=${DSV4_NUM_LAYERS:-8}
DSV4_PP_LAYOUT=${DSV4_PP_LAYOUT:-Et*4|t*4L}
DSV4_CSA_COMPRESS_RATIOS=${DSV4_CSA_COMPRESS_RATIOS:-"[0,0,4,128,4,128,4,128]"}
DSV4_SEQ_LENGTH=${DSV4_SEQ_LENGTH:-1024}
DSV4_MAX_POSITION_EMBEDDINGS=${DSV4_MAX_POSITION_EMBEDDINGS:-1048576}
DSV4_MICRO_BATCH_SIZE=${DSV4_MICRO_BATCH_SIZE:-1}
DSV4_GLOBAL_BATCH_SIZE=${DSV4_GLOBAL_BATCH_SIZE:-32}
DSV4_TRAIN_ITERS=${DSV4_TRAIN_ITERS:-15}
DSV4_TRAIN_SAMPLES=$((DSV4_TRAIN_ITERS * DSV4_GLOBAL_BATCH_SIZE))
DSV4_WAIT_TIMEOUT=${DSV4_WAIT_TIMEOUT:-7200}
DSV4_HOSTFILE=${DSV4_HOSTFILE:-/home/xijun.gong/hostfile.txt}
DSV4_VISIBLE_DEVICES=${DSV4_VISIBLE_DEVICES:-"$(seq -s, 0 $((DSV4_NPROC_PER_NODE - 1)))"}
export PYTORCH_GCU_ALLOC_CONF=${PYTORCH_GCU_ALLOC_CONF:-expandable_segments:True}

if [[ "${DSV4_FROM_SCRATCH:-0}" == "1" ]]; then
    export DSV4_LOAD=""
elif [[ -z "$DSV4_LOAD" ]]; then
    echo "DSV4_LOAD is required unless DSV4_FROM_SCRATCH=1" >&2
    exit 1
fi

if [[ "$DSV4_MOCK_DATA" == "1" ]]; then
    DSV4_SFT=0
    DSV4_DATA_PATH=""
elif [[ -z "$DSV4_DATA_PATH" ]]; then
    echo "DSV4_DATA_PATH is required unless DSV4_MOCK_DATA=1" >&2
    exit 1
fi

TOTAL_PROCESSES=$((DSV4_NNODES * DSV4_NPROC_PER_NODE))
MODEL_PARALLEL=$((DSV4_TP * DSV4_PP * DSV4_CP))
if (( TOTAL_PROCESSES % MODEL_PARALLEL != 0 )); then
    echo "world size $TOTAL_PROCESSES is not divisible by TP*PP*CP $MODEL_PARALLEL" >&2
    exit 1
fi
DP_SIZE=$((TOTAL_PROCESSES / MODEL_PARALLEL))
if (( DP_SIZE % DSV4_EP != 0 )); then
    echo "dp size $DP_SIZE is not divisible by expert_model_parallel_size $DSV4_EP" >&2
    exit 1
fi

required_paths=("$DSV4_TOKENIZER_PATH" "$DSV4_MEGATRON_PATH")
if [[ -n "$DSV4_LOAD" ]]; then
    required_paths+=("$DSV4_LOAD")
fi
for required_path in "${required_paths[@]}"; do
    if [[ ! -d "$required_path" ]]; then
        echo "Missing directory: $required_path" >&2
        exit 1
    fi
done

if [[ "$DSV4_MOCK_DATA" != "1" ]]; then
    if [[ "$DSV4_SFT" == "1" ]]; then
        if [[ ! -f "$DSV4_DATA_PATH" && ! -d "$DSV4_DATA_PATH" ]]; then
            echo "Missing SFT dataset: $DSV4_DATA_PATH" >&2
            exit 1
        fi
    else
        if [[ ! -f "${DSV4_DATA_PATH}.bin" || ! -f "${DSV4_DATA_PATH}.idx" ]]; then
            echo "Missing Megatron dataset: $DSV4_DATA_PATH{.bin,.idx}" >&2
            exit 1
        fi
    fi
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "Missing config: $CONFIG" >&2
    exit 1
fi

if (( DSV4_NNODES == 1 )) && [[ ! -f "$DSV4_HOSTFILE" ]]; then
    mkdir -p "$(dirname "$DSV4_HOSTFILE")"
    echo "localhost slots=$DSV4_NPROC_PER_NODE" > "$DSV4_HOSTFILE"
fi

if (( DSV4_NNODES > 1 )) && [[ ! -f "$DSV4_HOSTFILE" ]]; then
    echo "Missing hostfile: $DSV4_HOSTFILE" >&2
    exit 1
fi

cd "$FLAGCALE_ROOT"

unset CUDA_VISIBLE_DEVICES TE_FL_STRICT TE_FL_PREFER_VENDOR TE_FL_ALLOW_VENDORS TE_FL_DENY_VENDORS PYTORCH_CUDA_ALLOC_CONF
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$DSV4_OUTPUT_DIR/python-compat:$FLAGCALE_ROOT:$FLAGCALE_ROOT/flagscale/train:$DSV4_MEGATRON_PATH:${PYTHONPATH:-}"

mkdir -p "$DSV4_OUTPUT_DIR"
DSV4_MSC_CONFIG="$DSV4_OUTPUT_DIR/msc_config.yaml"
cat > "$DSV4_MSC_CONFIG" <<'YAML'
profiles:
  default:
    storage_provider:
      type: file
      options:
        base_path: /
YAML
export MSC_CONFIG="$DSV4_MSC_CONFIG"

export HYDRA_FULL_ERROR=1
export FS_PLATFORM=enflame
export MG_FL_PREFER=enflame
export TOPS_VISIBLE_DEVICES="$DSV4_VISIBLE_DEVICES"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export DISTRIBUTED_BACKEND=eccl
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_ALGO=Ring
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export CUDNN_BENCHMARK=false
export CUDNN_DETERMINISTIC=true
export TE_FL_SKIP_CUDA=1
export TE_FL_PREFER="${TE_FL_PREFER:-reference}"
export TE_FL_PER_OP="${TE_FL_PER_OP:-layernorm_fwd=reference|flagos|vendor;layernorm_bwd=reference|flagos|vendor}"
export ENFLAME_FORCE_MEGATRON_PLATFORM=1
export ENFLAME_ENABLE_AUTO_MIGRATION=1
export ENABLE_DIAGNOSTICS=0
export NVTE_FRAMEWORK=pytorch
export NVTE_APPLY_QK_LAYER_SCALING=0
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=0
export NVTE_FLASH_ATTN=0
export NVTE_FUSED_ATTN=0
export NVTE_UNFUSED_ATTN=1
export NVTE_UnfusedDPA_Emulate_FP8=1
export NVTE_TORCH_COMPILE=0
export NVTE_WITH_NCCL_EP=0
export MCORE_FP8_MODE=off
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export DSV4_NNODES
export DSV4_NPROC_PER_NODE
export DSV4_TP
export DSV4_PP
export DSV4_CP
export DSV4_EP
export DSV4_ETP
export DSV4_NUM_LAYERS
export DSV4_PP_LAYOUT
export DSV4_CSA_COMPRESS_RATIOS
export DSV4_SEQ_LENGTH
export DSV4_MAX_POSITION_EMBEDDINGS
export DSV4_MICRO_BATCH_SIZE
export DSV4_GLOBAL_BATCH_SIZE
export DSV4_TRAIN_ITERS
export DSV4_TRAIN_SAMPLES
export DSV4_HF_PATH
export DSV4_TOKENIZER_PATH
export DSV4_LOAD
export DSV4_DATA_PATH
export DSV4_OUTPUT_DIR
export DSV4_MEGATRON_PATH
export DSV4_HOSTFILE
export DSV4_VISIBLE_DEVICES
export DSV4_FROM_SCRATCH
export DSV4_MOCK_DATA
export DSV4_SFT

OVERRIDES=()
if [[ "$DSV4_MOCK_DATA" == "1" ]]; then
    OVERRIDES=("train.system.sft=false" "train.data.mock_data=true")
elif [[ "$DSV4_SFT" == "1" ]]; then
    OVERRIDES=("train.system.sft=true")
else
    OVERRIDES=("train.system.sft=false")
fi

"$PYTHON_BIN" - "$DSV4_NPROC_PER_NODE" <<'PY'
import sys
import torch
import torch_gcu

required = int(sys.argv[1])
assert torch.gcu.is_available(), "torch_gcu is not available"
available = torch.gcu.device_count()
assert available >= required, f"visible GCU devices: {available}, required: {required}"
print(f"Torch: {torch.__version__}")
print(f"torch_gcu: {torch_gcu.__version__}")
print(f"Visible GCU devices: {available}")
PY

echo "world_size=$TOTAL_PROCESSES dp_size=$DP_SIZE hostfile=$DSV4_HOSTFILE"
echo "mock_data=$DSV4_MOCK_DATA sft=$DSV4_SFT data_path=$DSV4_DATA_PATH"
echo "tokenizer_path=$DSV4_TOKENIZER_PATH"
echo "load=$DSV4_LOAD"
echo "output_dir=$DSV4_OUTPUT_DIR"
echo "layers=$DSV4_NUM_LAYERS pp_layout=$DSV4_PP_LAYOUT csa=$DSV4_CSA_COMPRESS_RATIOS"

"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-name "$CONFIG_NAME" action=dryrun "${OVERRIDES[@]}"
"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-name "$CONFIG_NAME" action=run "${OVERRIDES[@]}"

LOG_FILE="$DSV4_OUTPUT_DIR/logs/host_0_localhost.output"
wait_and_summarize_throughput "$LOG_FILE" "$SUMMARY_FILE" "$DSV4_TRAIN_ITERS" "$DSV4_WAIT_TIMEOUT" detail

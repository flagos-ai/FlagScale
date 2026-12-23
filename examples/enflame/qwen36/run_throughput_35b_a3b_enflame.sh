#!/usr/bin/env bash
export QWEN36_HF_PATH=/home/pretrained_models/qwen3.6-35b-a3b
if [[ "${QWEN36_FROM_SCRATCH:-0}" == "1" ]]; then
    export QWEN36_LOAD=""
else
    export QWEN36_LOAD=${QWEN36_LOAD:-/home/xijun.gong/pretrained_models_qwen36_35b_a3b_tp4_ep2}
fi
export QWEN36_MEGATRON_PATH=/home/xijun.gong/Megatron-LM-FL
export QWEN36_OUTPUT_DIR=/home/xijun.gong/outputs/qwen36_35b_a3b_enflame
export QWEN36_DATA_PATH=${QWEN36_DATA_PATH:-/home/xijun.gong/qwen36-data/text}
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
CONFIG="$FLAGCALE_ROOT/examples/enflame/qwen36/conf/train_throughput_35b_a3b_enflame.yaml"
CONFIG_DIR="$(dirname "$CONFIG")"
CONFIG_NAME="$(basename "$CONFIG" .yaml)"

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

QWEN36_PY_DEPS_PATH=${QWEN36_PY_DEPS_PATH:-/opt/py-deps}
if [[ -d "$QWEN36_PY_DEPS_PATH" ]]; then
    export PYTHONPATH="$QWEN36_PY_DEPS_PATH:${PYTHONPATH:-}"
fi

QWEN36_NNODES=${QWEN36_NNODES:-1}
QWEN36_NPROC_PER_NODE=${QWEN36_NPROC_PER_NODE:-8}
QWEN36_TP=${QWEN36_TP:-4}
QWEN36_PP=${QWEN36_PP:-1}
QWEN36_CP=${QWEN36_CP:-1}
QWEN36_EP=${QWEN36_EP:-2}
QWEN36_SEQ_LENGTH=${QWEN36_SEQ_LENGTH:-2048}
QWEN36_MICRO_BATCH_SIZE=${QWEN36_MICRO_BATCH_SIZE:-1}
QWEN36_GLOBAL_BATCH_SIZE=${QWEN36_GLOBAL_BATCH_SIZE:-64}
QWEN36_TRAIN_ITERS=${QWEN36_TRAIN_ITERS:-15}
QWEN36_TRAIN_SAMPLES=$((QWEN36_TRAIN_ITERS * QWEN36_GLOBAL_BATCH_SIZE))
QWEN36_WAIT_TIMEOUT=${QWEN36_WAIT_TIMEOUT:-7200}
QWEN36_HOSTFILE=${QWEN36_HOSTFILE:-/home/xijun.gong/hostfile.txt}
QWEN36_VISIBLE_DEVICES=${QWEN36_VISIBLE_DEVICES:-"$(seq -s, 0 $((QWEN36_NPROC_PER_NODE - 1)))"}
QWEN36_SKIP_CONVERT=${QWEN36_SKIP_CONVERT:-0}
QWEN36_CONVERT_YAML=${QWEN36_CONVERT_YAML:-examples/qwen36/conf/train/35b_a3b_llm_flash.yaml}

if [[ "${QWEN36_FROM_SCRATCH:-0}" != "1" && -z "${QWEN36_LOAD:-}" ]]; then
    echo "QWEN36_LOAD is required unless QWEN36_FROM_SCRATCH=1" >&2
    exit 1
fi

if [[ "${QWEN36_FROM_SCRATCH:-0}" != "1" && "${QWEN36_SKIP_CONVERT:-0}" != "1" && ! -d "$QWEN36_LOAD" ]]; then
    if [[ ! -d "$QWEN36_HF_PATH" ]]; then
        echo "Missing HF model directory: $QWEN36_HF_PATH" >&2
        exit 1
    fi
    echo "Converting HF checkpoint to Megatron: $QWEN36_HF_PATH -> $QWEN36_LOAD"
    mkdir -p "$(dirname "$QWEN36_LOAD")"
    (
        cd "$FLAGCALE_ROOT"
        PYTHONPATH="$FLAGCALE_ROOT:$FLAGCALE_ROOT/flagscale/train:$QWEN36_MEGATRON_PATH:${PYTHONPATH:-}" \
        HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 \
        FS_PLATFORM=enflame \
        MG_FL_PREFER=enflame \
        TE_FL_SKIP_CUDA=1 \
        ENFLAME_FORCE_MEGATRON_PLATFORM=1 \
        "$PYTHON_BIN" tools/checkpoint/qwen35/convert_qwen35.py \
            --direction hf2meg \
            --hf-path "$QWEN36_HF_PATH" \
            --meg-path "$QWEN36_LOAD" \
            --yaml "$QWEN36_CONVERT_YAML" \
            --tp "$QWEN36_TP" \
            --pp "$QWEN36_PP" \
            --ep "$QWEN36_EP"
    )
fi

TOTAL_PROCESSES=$((QWEN36_NNODES * QWEN36_NPROC_PER_NODE))
MODEL_PARALLEL=$((QWEN36_TP * QWEN36_PP * QWEN36_CP))
if (( TOTAL_PROCESSES % MODEL_PARALLEL != 0 )); then
    echo "world size $TOTAL_PROCESSES is not divisible by TP*PP*CP $MODEL_PARALLEL" >&2
    exit 1
fi
DP_SIZE=$((TOTAL_PROCESSES / MODEL_PARALLEL))
if (( DP_SIZE % QWEN36_EP != 0 )); then
    echo "dp size $DP_SIZE is not divisible by expert_model_parallel_size $QWEN36_EP" >&2
    exit 1
fi

required_paths=("$QWEN36_HF_PATH" "$QWEN36_MEGATRON_PATH")
if [[ -n "${QWEN36_LOAD:-}" ]]; then
    required_paths+=("$QWEN36_LOAD")
fi
for required_path in "${required_paths[@]}"; do
    if [[ ! -d "$required_path" ]]; then
        echo "Missing directory: $required_path" >&2
        exit 1
    fi
done

if [[ ! -f "${QWEN36_DATA_PATH}.bin" && ! -d "$QWEN36_DATA_PATH" ]]; then
    echo "Missing text dataset: ${QWEN36_DATA_PATH}.bin" >&2
    exit 1
fi

if [[ ! -f "$CONFIG" ]]; then
    echo "Missing config: $CONFIG" >&2
    exit 1
fi

if (( QWEN36_NNODES == 1 )) && [[ ! -f "$QWEN36_HOSTFILE" ]]; then
    mkdir -p "$(dirname "$QWEN36_HOSTFILE")"
    echo "localhost slots=$QWEN36_NPROC_PER_NODE" > "$QWEN36_HOSTFILE"
fi

if (( QWEN36_NNODES > 1 )) && [[ ! -f "$QWEN36_HOSTFILE" ]]; then
    echo "Missing hostfile: $QWEN36_HOSTFILE" >&2
    exit 1
fi

cd "$FLAGCALE_ROOT"

unset CUDA_VISIBLE_DEVICES TE_FL_STRICT TE_FL_PREFER_VENDOR TE_FL_ALLOW_VENDORS TE_FL_DENY_VENDORS PYTORCH_CUDA_ALLOC_CONF
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$QWEN36_OUTPUT_DIR/python-compat:$FLAGCALE_ROOT:$FLAGCALE_ROOT/flagscale/train:$QWEN36_MEGATRON_PATH:${PYTHONPATH:-}"

mkdir -p "$QWEN36_OUTPUT_DIR"
QWEN36_MSC_CONFIG="$QWEN36_OUTPUT_DIR/msc_config.yaml"
cat > "$QWEN36_MSC_CONFIG" <<'YAML'
profiles:
  default:
    storage_provider:
      type: file
      options:
        base_path: /
YAML
export MSC_CONFIG="$QWEN36_MSC_CONFIG"

export HYDRA_FULL_ERROR=1
export FS_PLATFORM=enflame
export MG_FL_PREFER=enflame
export TOPS_VISIBLE_DEVICES="$QWEN36_VISIBLE_DEVICES"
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

export QWEN36_NNODES
export QWEN36_NPROC_PER_NODE
export QWEN36_TP
export QWEN36_PP
export QWEN36_CP
export QWEN36_EP
export QWEN36_SEQ_LENGTH
export QWEN36_MICRO_BATCH_SIZE
export QWEN36_GLOBAL_BATCH_SIZE
export QWEN36_TRAIN_ITERS
export QWEN36_TRAIN_SAMPLES
export QWEN36_HF_PATH
export QWEN36_LOAD
export QWEN36_DATA_PATH
export QWEN36_OUTPUT_DIR
export QWEN36_MEGATRON_PATH
export QWEN36_HOSTFILE
export QWEN36_VISIBLE_DEVICES

"$PYTHON_BIN" - "$QWEN36_NPROC_PER_NODE" <<'PY'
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

echo "world_size=$TOTAL_PROCESSES dp_size=$DP_SIZE hostfile=$QWEN36_HOSTFILE"
echo "data_path=$QWEN36_DATA_PATH"
echo "hf_path=$QWEN36_HF_PATH"
echo "load=$QWEN36_LOAD"
echo "output_dir=$QWEN36_OUTPUT_DIR"

"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-dir "$FLAGCALE_ROOT/examples/qwen36/conf" --config-name "$CONFIG_NAME" action=dryrun
"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-dir "$FLAGCALE_ROOT/examples/qwen36/conf" --config-name "$CONFIG_NAME" action=run

LOG_FILE="$QWEN36_OUTPUT_DIR/logs/host_0_localhost.output"
wait_and_summarize_throughput "$LOG_FILE" "$SUMMARY_FILE" "$QWEN36_TRAIN_ITERS" "$QWEN36_WAIT_TIMEOUT" detail

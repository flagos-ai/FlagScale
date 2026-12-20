#!/usr/bin/env bash
export QWEN35_HF_PATH=/home/pretrained_models/Qwen3.5-27B
if [[ "${QWEN35_FROM_SCRATCH:-0}" == "1" ]]; then
    export QWEN35_LOAD=""
else
    export QWEN35_LOAD=${QWEN35_LOAD:-/home/xijun.gong/pretrained_models_release_tp4_pp2}
fi
export QWEN35_MEGATRON_PATH=/home/xijun.gong/Megatron-LM-FL
export QWEN35_OUTPUT_DIR=/home/xijun.gong/outputs/qwen35_27b_enflame_throughput_run5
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
CONFIG="$FLAGCALE_ROOT/examples/enflame/qwen35/conf/train_throughput_27b_enflame.yaml"
CONFIG_DIR="$(dirname "$CONFIG")"
CONFIG_NAME="$(basename "$CONFIG" .yaml)"

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

QWEN35_PY_DEPS_PATH=${QWEN35_PY_DEPS_PATH:-/opt/py-deps}
if [[ -d "$QWEN35_PY_DEPS_PATH" ]]; then
    export PYTHONPATH="$QWEN35_PY_DEPS_PATH:${PYTHONPATH:-}"
fi

QWEN35_NNODES=${QWEN35_NNODES:-1}
QWEN35_NPROC_PER_NODE=${QWEN35_NPROC_PER_NODE:-8}
QWEN35_TP=${QWEN35_TP:-4}
QWEN35_PP=${QWEN35_PP:-2}
QWEN35_CP=${QWEN35_CP:-1}
QWEN35_SEQ_LENGTH=${QWEN35_SEQ_LENGTH:-8192}
QWEN35_MICRO_BATCH_SIZE=${QWEN35_MICRO_BATCH_SIZE:-1}
QWEN35_GLOBAL_BATCH_SIZE=${QWEN35_GLOBAL_BATCH_SIZE:-64}
QWEN35_TRAIN_ITERS=${QWEN35_TRAIN_ITERS:-15}
QWEN35_WAIT_TIMEOUT=${QWEN35_WAIT_TIMEOUT:-7200}
QWEN35_VISION_ROOT=${QWEN35_VISION_ROOT:-/home/xijun.gong/qwen35-vision}
QWEN35_WDS_ROOT=${QWEN35_WDS_ROOT:-/home/xijun.gong/qwen35-wds}
QWEN35_HOSTFILE=${QWEN35_HOSTFILE:-/home/xijun.gong/hostfile.txt}
QWEN35_SUBSET_JSON=${QWEN35_SUBSET_JSON:-"$QWEN35_VISION_ROOT/dataset.json"}
QWEN35_VISIBLE_DEVICES=${QWEN35_VISIBLE_DEVICES:-"$(seq -s, 0 $((QWEN35_NPROC_PER_NODE - 1)))"}

if [[ "${QWEN35_FROM_SCRATCH:-0}" != "1" && -z "${QWEN35_LOAD:-}" ]]; then
    echo "QWEN35_LOAD is required unless QWEN35_FROM_SCRATCH=1" >&2
    exit 1
fi

TOTAL_PROCESSES=$((QWEN35_NNODES * QWEN35_NPROC_PER_NODE))
MODEL_PARALLEL=$((QWEN35_TP * QWEN35_PP * QWEN35_CP))
if (( TOTAL_PROCESSES % MODEL_PARALLEL != 0 )); then
    echo "world size $TOTAL_PROCESSES is not divisible by TP*PP*CP $MODEL_PARALLEL" >&2
    exit 1
fi
DP_SIZE=$((TOTAL_PROCESSES / MODEL_PARALLEL))
QWEN35_DATA_PATH=${QWEN35_DATA_PATH:-"$QWEN35_WDS_ROOT/wds-$DP_SIZE"}

required_paths=("$QWEN35_HF_PATH" "$QWEN35_VISION_ROOT" "$QWEN35_MEGATRON_PATH")
if [[ -n "${QWEN35_LOAD:-}" ]]; then
    required_paths+=("$QWEN35_LOAD")
fi
for required_path in "${required_paths[@]}"; do
    if [[ ! -d "$required_path" ]]; then
        echo "Missing directory: $required_path" >&2
        exit 1
    fi
done

if [[ ! -f "$CONFIG" ]]; then
    echo "Missing config: $CONFIG" >&2
    exit 1
fi

if [[ ! -f "$QWEN35_SUBSET_JSON" ]]; then
    echo "Missing subset json: $QWEN35_SUBSET_JSON" >&2
    exit 1
fi

if (( QWEN35_NNODES == 1 )) && [[ ! -f "$QWEN35_HOSTFILE" ]]; then
    echo "localhost slots=$QWEN35_NPROC_PER_NODE" > "$QWEN35_HOSTFILE"
fi

if (( QWEN35_NNODES > 1 )) && [[ ! -f "$QWEN35_HOSTFILE" ]]; then
    echo "Missing hostfile: $QWEN35_HOSTFILE" >&2
    exit 1
fi

cd "$FLAGCALE_ROOT"

"$PYTHON_BIN" - "$QWEN35_SUBSET_JSON" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
data = path.read_bytes()
if data.startswith(b"\xef\xbb\xbf"):
    path.write_bytes(data[3:])
PY

if [[ ! -d "$QWEN35_DATA_PATH" ]]; then
    echo "Converting LLaVA subset to Energon WDS at $QWEN35_DATA_PATH"
    mkdir -p "$QWEN35_WDS_ROOT"
    "$PYTHON_BIN" tools/datasets/qwenvl/convert_custom_dataset_to_wds_chatml_str.py \
        --dataset-root "$QWEN35_VISION_ROOT" \
        --output-root "$QWEN35_WDS_ROOT" \
        --json "$QWEN35_SUBSET_JSON" \
        --images-key image \
        --videos-key video \
        --vision-root "$QWEN35_VISION_ROOT" \
        --dp-size "$DP_SIZE" \
        --max-samples-per-tar 1000 \
        --train-split 1 \
        --val-split 0 \
        --test-split 0 \
        --num-workers 4
fi

unset CUDA_VISIBLE_DEVICES TE_FL_STRICT TE_FL_PREFER_VENDOR TE_FL_ALLOW_VENDORS TE_FL_DENY_VENDORS PYTORCH_CUDA_ALLOC_CONF
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
export PYTHONPATH="$QWEN35_OUTPUT_DIR/python-compat:$FLAGCALE_ROOT:$FLAGCALE_ROOT/flagscale/train:$QWEN35_MEGATRON_PATH:${PYTHONPATH:-}"

mkdir -p "$QWEN35_OUTPUT_DIR"
QWEN35_MSC_CONFIG="$QWEN35_OUTPUT_DIR/msc_config.yaml"
cat > "$QWEN35_MSC_CONFIG" <<'YAML'
profiles:
  default:
    storage_provider:
      type: file
      options:
        base_path: /
YAML
export MSC_CONFIG="$QWEN35_MSC_CONFIG"

export HYDRA_FULL_ERROR=1
export FS_PLATFORM=enflame
export MG_FL_PREFER=enflame
export TOPS_VISIBLE_DEVICES="$QWEN35_VISIBLE_DEVICES"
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

export QWEN35_NNODES
export QWEN35_NPROC_PER_NODE
export QWEN35_TP
export QWEN35_PP
export QWEN35_CP
export QWEN35_SEQ_LENGTH
export QWEN35_MICRO_BATCH_SIZE
export QWEN35_GLOBAL_BATCH_SIZE
export QWEN35_TRAIN_ITERS
export QWEN35_HF_PATH
export QWEN35_LOAD
export QWEN35_VISION_ROOT
export QWEN35_DATA_PATH
export QWEN35_OUTPUT_DIR
export QWEN35_MEGATRON_PATH
export QWEN35_HOSTFILE
export QWEN35_VISIBLE_DEVICES

"$PYTHON_BIN" - "$QWEN35_NPROC_PER_NODE" <<'PY'
import sys
import torch
import torch_gcu

required = int(sys.argv[1])
available = torch.gcu.device_count()
assert torch.gcu.is_available(), "torch_gcu is not available"
assert available >= required, f"visible GCU devices: {available}, required: {required}"
print(f"Torch: {torch.__version__}")
print(f"torch_gcu: {torch_gcu.__version__}")
print(f"Visible GCU devices: {available}")
PY

echo "world_size=$TOTAL_PROCESSES dp_size=$DP_SIZE hostfile=$QWEN35_HOSTFILE"
echo "data_path=$QWEN35_DATA_PATH"
echo "vision_root=$QWEN35_VISION_ROOT"
echo "hf_path=$QWEN35_HF_PATH"
echo "load=$QWEN35_LOAD"
echo "output_dir=$QWEN35_OUTPUT_DIR"

LOG_FILE="$QWEN35_OUTPUT_DIR/logs/host_0_localhost.output"
SUMMARY_FILE="$QWEN35_OUTPUT_DIR/throughput_summary.txt"
rm -f "$LOG_FILE" "$SUMMARY_FILE"

"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-dir "$FLAGCALE_ROOT/examples/qwen35/conf" --config-name "$CONFIG_NAME" action=dryrun
"$PYTHON_BIN" -m flagscale.run --config-path "$CONFIG_DIR" --config-dir "$FLAGCALE_ROOT/examples/qwen35/conf" --config-name "$CONFIG_NAME" action=run

wait_and_summarize_throughput "$LOG_FILE" "$SUMMARY_FILE" "$QWEN35_TRAIN_ITERS" "$QWEN35_WAIT_TIMEOUT" basic

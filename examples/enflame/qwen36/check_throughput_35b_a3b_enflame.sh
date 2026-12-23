#!/usr/bin/env bash
export QWEN36_HF_PATH=/home/pretrained_models/qwen3.6-35b-a3b
if [[ "${QWEN36_FROM_SCRATCH:-0}" == "1" ]]; then
    export QWEN36_LOAD=""
else
    export QWEN36_LOAD=${QWEN36_LOAD:-/home/xijun.gong/pretrained_models_qwen36_35b_a3b_tp4_ep2}
fi
set -uo pipefail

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
source "$FLAGCALE_ROOT/examples/enflame/enflame_check_utils.sh"
CONFIG="$FLAGCALE_ROOT/examples/enflame/qwen36/conf/train_throughput_35b_a3b_enflame.yaml"

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

export TORCH_DEVICE_BACKEND_AUTOLOAD=0
export TORCHDYNAMO_DISABLE=1
export TORCH_COMPILE_DISABLE=1
export DISTRIBUTED_BACKEND=eccl
export CUDA_DEVICE_MAX_CONNECTIONS=1
export FS_PLATFORM=enflame
export MG_FL_PREFER=enflame
export ENFLAME_FORCE_MEGATRON_PLATFORM=1
export TE_FL_SKIP_CUDA=1
export TE_FL_PREFER="${TE_FL_PREFER:-reference}"
export NVTE_FLASH_ATTN=0
export NVTE_FUSED_ATTN=0
export NVTE_UNFUSED_ATTN=1
export NVTE_TORCH_COMPILE=0
export NVTE_WITH_NCCL_EP=0
export MCORE_FP8_MODE=off

QWEN36_NNODES=${QWEN36_NNODES:-1}
QWEN36_NPROC_PER_NODE=${QWEN36_NPROC_PER_NODE:-8}
QWEN36_TP=${QWEN36_TP:-4}
QWEN36_PP=${QWEN36_PP:-1}
QWEN36_CP=${QWEN36_CP:-1}
QWEN36_EP=${QWEN36_EP:-2}
QWEN36_DATA_PATH=${QWEN36_DATA_PATH:-/home/xijun.gong/qwen36-data/text}
QWEN36_MEGATRON_PATH=${QWEN36_MEGATRON_PATH:-/home/xijun.gong/Megatron-LM-FL}
QWEN36_HOSTFILE=${QWEN36_HOSTFILE:-/home/xijun.gong/hostfile.txt}
QWEN36_VISIBLE_DEVICES=${QWEN36_VISIBLE_DEVICES:-"$(seq -s, 0 $((QWEN36_NPROC_PER_NODE - 1)))"}

FAILED=0
WARNED=0

if [[ "${QWEN36_FROM_SCRATCH:-0}" != "1" ]]; then
    if [[ -z "${QWEN36_LOAD:-}" ]]; then
        fail "QWEN36_LOAD is not set"
    else
        require_dir "$QWEN36_LOAD"
    fi
fi

require_dir "$QWEN36_HF_PATH"
require_dir "$QWEN36_MEGATRON_PATH"
require_file "$CONFIG"

if [[ -f "${QWEN36_DATA_PATH}.bin" && -f "${QWEN36_DATA_PATH}.idx" ]]; then
    ok "text dataset ready: $QWEN36_DATA_PATH"
elif [[ -d "$QWEN36_DATA_PATH" ]]; then
    ok "text dataset directory exists: $QWEN36_DATA_PATH"
else
    warn "text dataset not found: ${QWEN36_DATA_PATH}.bin / ${QWEN36_DATA_PATH}.idx"
fi

TOTAL_PROCESSES=$((QWEN36_NNODES * QWEN36_NPROC_PER_NODE))
MODEL_PARALLEL=$((QWEN36_TP * QWEN36_PP * QWEN36_CP))
if (( TOTAL_PROCESSES % MODEL_PARALLEL != 0 )); then
    fail "world size $TOTAL_PROCESSES is not divisible by TP*PP*CP $MODEL_PARALLEL"
else
    DP_SIZE=$((TOTAL_PROCESSES / MODEL_PARALLEL))
    if (( DP_SIZE % QWEN36_EP != 0 )); then
        fail "dp size $DP_SIZE is not divisible by expert_model_parallel_size $QWEN36_EP"
    else
        ok "world_size=$TOTAL_PROCESSES dp_size=$DP_SIZE ep_size=$QWEN36_EP"
    fi
fi

visible_count=$(awk -F, '{print NF}' <<< "$QWEN36_VISIBLE_DEVICES")
if (( visible_count < QWEN36_NPROC_PER_NODE )); then
    fail "visible devices count $visible_count < nproc_per_node $QWEN36_NPROC_PER_NODE"
else
    ok "visible devices count=$visible_count"
fi

if (( QWEN36_NNODES == 1 )); then
    if [[ -f "$QWEN36_HOSTFILE" ]]; then
        ok "hostfile exists: $QWEN36_HOSTFILE"
        first_host=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$QWEN36_HOSTFILE")
        if [[ "$first_host" == "localhost" || "$first_host" == "127.0.0.1" ]]; then
            ok "single-node local launcher: $first_host"
        else
            warn "single-node hostfile uses ssh host: $first_host"
        fi
    else
        warn "hostfile missing; run script will create localhost hostfile: $QWEN36_HOSTFILE"
    fi
else
    if [[ -f "$QWEN36_HOSTFILE" ]]; then
        ok "hostfile exists: $QWEN36_HOSTFILE"
    else
        fail "missing multi-node hostfile: $QWEN36_HOSTFILE"
    fi
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    fail "python not found"
else
    ok "python: $PYTHON_BIN"
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "$PYTHON_BIN" - "$QWEN36_NPROC_PER_NODE" <<'PY'
import importlib
import sys

required = int(sys.argv[1])
critical = [
    "torch",
    "torch_gcu",
    "transformer_engine",
    "megatron.core",
    "megatron.energon",
    "fla",
    "fla.modules.convolution",
]

failures = []
for name in critical:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "")
        print(f"OK: import {name} {version}".rstrip())
    except Exception as exc:
        failures.append(name)
        print(f"FAIL: import {name}: {exc}")

try:
    import torch
    import torch_gcu

    available = torch.gcu.device_count()
    if not torch.gcu.is_available():
        failures.append("torch_gcu unavailable")
        print("FAIL: torch_gcu is not available")
    elif available < required:
        failures.append("insufficient GCU devices")
        print(f"FAIL: visible GCU devices {available} < required {required}")
    else:
        print(f"OK: torch={torch.__version__} torch_gcu={torch_gcu.__version__} devices={available}")
except Exception as exc:
    failures.append("GCU runtime")
    print(f"FAIL: GCU runtime check: {exc}")

if failures:
    raise SystemExit(1)
PY
    if [[ $? -ne 0 ]]; then
        fail "python dependency or GCU runtime check failed"
    fi
fi

echo
echo "Summary"
echo "  FlagScale root: $FLAGCALE_ROOT"
echo "  HF path:        $QWEN36_HF_PATH"
echo "  Load:           ${QWEN36_LOAD:-<unset>}"
echo "  Data path:      $QWEN36_DATA_PATH"
echo "  Hostfile:       $QWEN36_HOSTFILE"
echo "  Parallel:       TP=$QWEN36_TP PP=$QWEN36_PP CP=$QWEN36_CP EP=$QWEN36_EP"
echo "  Processes:      $TOTAL_PROCESSES"

report_preflight_result

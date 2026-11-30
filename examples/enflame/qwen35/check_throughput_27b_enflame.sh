#!/usr/bin/env bash
export QWEN35_HF_PATH=/home/pretrained_models
if [[ "${QWEN35_FROM_SCRATCH:-0}" == "1" ]]; then
    export QWEN35_LOAD=""
else
    export QWEN35_LOAD=${QWEN35_LOAD:-/home/xijun.gong/pretrained_models_release_tp4_pp2}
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
CONFIG="$FLAGCALE_ROOT/examples/enflame/qwen35/conf/train_throughput_27b_enflame.yaml"

PYTHON_BIN=${PYTHON_BIN:-python3}
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    PYTHON_BIN=python
fi

QWEN35_PY_DEPS_PATH=${QWEN35_PY_DEPS_PATH:-/opt/py-deps}
if [[ -d "$QWEN35_PY_DEPS_PATH" ]]; then
    export PYTHONPATH="$QWEN35_PY_DEPS_PATH:${PYTHONPATH:-}"
fi

unset CUDA_VISIBLE_DEVICES TE_FL_STRICT TE_FL_PREFER_VENDOR TE_FL_ALLOW_VENDORS TE_FL_DENY_VENDORS PYTORCH_CUDA_ALLOC_CONF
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
export TE_FL_PER_OP="${TE_FL_PER_OP:-layernorm_fwd=reference|flagos|vendor;layernorm_bwd=reference|flagos|vendor}"
export NVTE_FLASH_ATTN=0
export NVTE_FUSED_ATTN=0
export NVTE_UNFUSED_ATTN=1
export NVTE_TORCH_COMPILE=0
export NVTE_WITH_NCCL_EP=0
export MCORE_FP8_MODE=off

QWEN35_NNODES=${QWEN35_NNODES:-1}
QWEN35_NPROC_PER_NODE=${QWEN35_NPROC_PER_NODE:-8}
QWEN35_TP=${QWEN35_TP:-4}
QWEN35_PP=${QWEN35_PP:-2}
QWEN35_CP=${QWEN35_CP:-1}
QWEN35_VISION_ROOT=${QWEN35_VISION_ROOT:-/home/xijun.gong/qwen35-vision}
QWEN35_WDS_ROOT=${QWEN35_WDS_ROOT:-/home/xijun.gong/qwen35-wds}
QWEN35_MEGATRON_PATH=${QWEN35_MEGATRON_PATH:-/home/xijun.gong/Megatron-LM-FL}
QWEN35_HOSTFILE=${QWEN35_HOSTFILE:-/home/xijun.gong/hostfile.txt}
QWEN35_SUBSET_JSON=${QWEN35_SUBSET_JSON:-"$QWEN35_VISION_ROOT/dataset.json"}
QWEN35_VISIBLE_DEVICES=${QWEN35_VISIBLE_DEVICES:-"$(seq -s, 0 $((QWEN35_NPROC_PER_NODE - 1)))"}

FAILED=0
WARNED=0

if [[ "${QWEN35_FROM_SCRATCH:-0}" != "1" ]]; then
    if [[ -z "${QWEN35_LOAD:-}" ]]; then
        fail "QWEN35_LOAD is not set"
    else
        require_dir "$QWEN35_LOAD"
    fi
fi

require_dir "$QWEN35_HF_PATH"
require_dir "$QWEN35_VISION_ROOT"
require_dir "$QWEN35_MEGATRON_PATH"
require_file "$CONFIG"
require_file "$QWEN35_SUBSET_JSON"

TOTAL_PROCESSES=$((QWEN35_NNODES * QWEN35_NPROC_PER_NODE))
MODEL_PARALLEL=$((QWEN35_TP * QWEN35_PP * QWEN35_CP))
if (( TOTAL_PROCESSES % MODEL_PARALLEL != 0 )); then
    fail "world size $TOTAL_PROCESSES is not divisible by TP*PP*CP $MODEL_PARALLEL"
else
    DP_SIZE=$((TOTAL_PROCESSES / MODEL_PARALLEL))
    QWEN35_DATA_PATH=${QWEN35_DATA_PATH:-"$QWEN35_WDS_ROOT/wds-$DP_SIZE"}
    ok "world_size=$TOTAL_PROCESSES dp_size=$DP_SIZE data_path=$QWEN35_DATA_PATH"
fi

visible_count=$(awk -F, '{print NF}' <<< "$QWEN35_VISIBLE_DEVICES")
if (( visible_count < QWEN35_NPROC_PER_NODE )); then
    fail "visible devices count $visible_count < nproc_per_node $QWEN35_NPROC_PER_NODE"
else
    ok "visible devices count=$visible_count"
fi

if [[ -d "$QWEN35_DATA_PATH" ]]; then
    if [[ -f "$QWEN35_DATA_PATH/.nv-meta/dataset.yaml" ]]; then
        ok "energon wds ready: $QWEN35_DATA_PATH"
    else
        fail "wds directory exists but .nv-meta/dataset.yaml is missing: $QWEN35_DATA_PATH"
    fi
else
    warn "wds not found; run script will convert data to: $QWEN35_DATA_PATH"
fi

if (( QWEN35_NNODES == 1 )); then
    if [[ -f "$QWEN35_HOSTFILE" ]]; then
        ok "hostfile exists: $QWEN35_HOSTFILE"
        first_host=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$QWEN35_HOSTFILE")
        if [[ "$first_host" == "localhost" || "$first_host" == "127.0.0.1" ]]; then
            ok "single-node local launcher: $first_host"
        else
            warn "single-node hostfile uses ssh host: $first_host"
            if ssh -o BatchMode=yes -o ConnectTimeout=5 "$first_host" true >/dev/null 2>&1; then
                ok "ssh $first_host works"
            else
                fail "ssh $first_host failed; use localhost in hostfile or configure passwordless ssh"
            fi
        fi
    else
        warn "hostfile missing; run script will create localhost hostfile: $QWEN35_HOSTFILE"
    fi
else
    if [[ -f "$QWEN35_HOSTFILE" ]]; then
        ok "hostfile exists: $QWEN35_HOSTFILE"
        first_host=$(awk 'NF && $1 !~ /^#/ {print $1; exit}' "$QWEN35_HOSTFILE")
        if [[ "$first_host" == "localhost" || "$first_host" == "127.0.0.1" ]]; then
            warn "multi-node hostfile starts with localhost: $first_host"
        fi
    else
        fail "missing multi-node hostfile: $QWEN35_HOSTFILE"
    fi
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    fail "python not found"
else
    ok "python: $PYTHON_BIN"
    PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python "$PYTHON_BIN" - "$QWEN35_NPROC_PER_NODE" "$QWEN35_SUBSET_JSON" "$QWEN35_VISION_ROOT" <<'PY'
import importlib
import json
import sys
from pathlib import Path

required = int(sys.argv[1])
subset_path = Path(sys.argv[2])
vision_root = Path(sys.argv[3])

critical = [
    "torch",
    "torch_gcu",
    "transformer_engine",
    "megatron.core",
    "megatron.energon",
    "fla",
    "fla.modules.convolution",
]
critical_failures = []
for name in critical:
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "")
        print(f"OK: import {name} {version}".rstrip())
    except Exception as exc:
        critical_failures.append(name)
        print(f"FAIL: import {name}: {exc}")

runtime_failures = []
try:
    import torch
    import torch_gcu
    available = torch.gcu.device_count()
    if not torch.gcu.is_available():
        runtime_failures.append("torch_gcu unavailable")
        print("FAIL: torch_gcu is not available")
    elif available < required:
        runtime_failures.append("insufficient GCU devices")
        print(f"FAIL: visible GCU devices {available} < required {required}")
    else:
        print(f"OK: torch={torch.__version__} torch_gcu={torch_gcu.__version__} devices={available}")
except Exception as exc:
    runtime_failures.append("GCU runtime")
    print(f"FAIL: GCU runtime check: {exc}")

try:
    entries = json.loads(subset_path.read_text(encoding="utf-8-sig"))
    print(f"OK: subset entries={len(entries)}")
    sample = entries[:50]
    missing = []
    for entry in sample:
        relative = entry.get("image") if isinstance(entry, dict) else None
        if not relative:
            continue
        if not (vision_root / relative).is_file():
            missing.append(relative)
    if missing:
        print(f"WARN: missing images in first {len(sample)} entries: {missing[:5]}")
    else:
        print(f"OK: first {len(sample)} image paths exist")
except Exception as exc:
    runtime_failures.append("subset check")
    print(f"FAIL: subset check: {exc}")

if critical_failures or runtime_failures:
    raise SystemExit(1)
PY
    if [[ $? -ne 0 ]]; then
        fail "python dependency or data check failed"
    fi
fi

echo
echo "Summary"
echo "  FlagScale root: $FLAGCALE_ROOT"
echo "  HF path:        $QWEN35_HF_PATH"
echo "  Load:           ${QWEN35_LOAD:-<unset>}"
echo "  Vision root:    $QWEN35_VISION_ROOT"
echo "  WDS root:       $QWEN35_WDS_ROOT"
echo "  Data path:      ${QWEN35_DATA_PATH:-<unresolved>}"
echo "  Hostfile:       $QWEN35_HOSTFILE"
echo "  Parallel:       TP=$QWEN35_TP PP=$QWEN35_PP CP=$QWEN35_CP"
echo "  Processes:      $TOTAL_PROCESSES"

report_preflight_result

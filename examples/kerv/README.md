# KERV in FlagScale

This example integrates KERV training and inference into FlagScale. KERV
accelerates vision-language-action inference with speculative action
generation, kinematic feedback, and batched tree verification.

FlagScale provides a native, model-independent KERV control path for batched
candidate generation, verification-tree construction, relaxed acceptance,
dynamic threshold adjustment, and Kalman completion. The KERV-specific
optimized runtime is bundled under `flagscale/models/kerv/ops`; model
definitions, weights, and datasets remain in their upstream projects and are
selected through reproducible FlagScale configurations.

For OpenVLA or UniVLA on Ascend, MetaX and Moore Threads, follow the
[KERV++ accelerator guide](KERVPP.md). It uses a separate composition and
leaves the original training and inference profiles below unchanged.

## Components

| Stage | Entrypoint | Purpose |
|---|---|---|
| Verifier LoRA | OpenVLA `vla-scripts/finetune.py` | Parameter-efficient OpenVLA adaptation |
| Verifier full training | OpenVLA `vla-scripts/train.py` | Full FSDP OpenVLA training |
| Draft data generation | KERV `training/generate_drafter_data.py` | Frozen-verifier supervision |
| Drafter training | KERV `training/train_drafter.py` | One-layer speculative drafter |
| Inference | KERV `run_kerv_libero.py` | LIBERO rollout with KERV runtime optimization |
| Optimized runtime | FlagScale `flagscale/models/kerv/ops` | KERV operators and model hooks |

## Installation

Clone FlagScale, KERV, and the official OpenVLA training repository. The
integration was validated with KERV commit `4abb3df` and OpenVLA commit
`c8f03f4`:

```bash
git clone https://github.com/flagos-ai/FlagScale.git
git clone https://github.com/zhengzihaoPKU/KERV.git
git clone https://github.com/openvla/openvla.git openvla-training

git -C KERV checkout 4abb3df
git -C openvla-training checkout c8f03f4

cd FlagScale
pip install -r ../KERV/requirements-train.txt
pip install -e ../KERV/openvla
pip install -e . --no-deps
pip install "typer>=0.9" hydra-core omegaconf

git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
pip install -e ../LIBERO
```

Set the source locations. These variables replace all local absolute paths:

```bash
export KERV_SOURCE_ROOT=/path/to/KERV
export OPENVLA_SOURCE_ROOT=/path/to/openvla-training
export KERV_BASE_CHECKPOINT=/path/to/openvla-libero-goal
export KERV_DRAFT_CHECKPOINT=/path/to/kerv-drafter
export KERV_DATA_ROOT=/path/to/modified_libero_rlds
export HF_TOKEN=hf_your_token
export LIBERO_CONFIG_PATH=/path/to/.libero
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
```

If the container does not expose NVIDIA EGL, use an OSMesa runtime instead:

```bash
export PYOPENGL_PLATFORM=osmesa
export MUJOCO_GL=osmesa
export LD_LIBRARY_PATH=/path/to/osmesa/lib:${LD_LIBRARY_PATH:-}
```

## Train the verifier

LoRA fine-tuning follows the official OpenVLA Hugging Face recipe:

```bash
export KERV_TRAIN_STAGE=verifier_lora
flagscale train kerv -c examples/kerv/conf/train.yaml
```

Full training follows the official OpenVLA FSDP recipe and normally requires
eight GPUs. Set `KERV_PRISMATIC_CHECKPOINT` and a registered OpenVLA
`KERV_VLA_CONFIG` before launching:

```bash
export KERV_TRAIN_STAGE=verifier_full
export KERV_TRAIN_GPUS=8
flagscale train kerv -c examples/kerv/conf/train.yaml
```

## Train the drafter

Generate supervision with the frozen verifier:

```bash
flagscale train kerv -c examples/kerv/conf/generate_draft_data.yaml
```

For a short pipeline check, set `KERV_MAX_SAMPLES=8`. Then train the one-layer
drafter with the released DeepSpeed ZeRO-2 configuration:

```bash
export KERV_DRAFT_DATA=$PWD/outputs/kerv_draft_data/samples
export KERV_TRAIN_STAGE=drafter
flagscale train kerv -c examples/kerv/conf/train.yaml
```

The drafter script writes DeepSpeed checkpoints under `state_<epoch>`. Select
the desired `pytorch_model.bin` and place a copy of `drafter_config.json` beside
it as `config.json` before using that directory as `KERV_DRAFT_CHECKPOINT`.

## Run inference

Configure LIBERO and run one BF16-safe KERV rollout:

```bash
export LIBERO_CONFIG_PATH=$HOME/.libero
export KERV_MAX_TASKS=1
export KERV_TRIALS=1
flagscale inference kerv -c examples/kerv/conf/inference.yaml
```

The default BF16 profile keeps KERV's acceptance rule, Kalman logic, model
precision, and action definition unchanged. The FlagScale entrypoint prepends
its bundled `KERVRuntimeOptimization` package to `PYTHONPATH`, so the external
KERV checkout consumes the exact runtime shipped with this integration rather
than another local copy. The package exposes 18 operator interfaces, selects
14 for the KERV profile, keeps three experimental interfaces disabled, and
retains one compatibility interface. Fixed-layout Triton paths are used only
for shapes that pass the A100 timing gate; the same interfaces remain
importable without Triton.

The bundled runtime also contains the model hooks used by the default profile:
packed QKV and Gate-Up projections, in-place SwiGLU, adaptive RoPE, resident KV
write, per-forward rotary caching, fused LogSoftmax/Top-K, and tree-mask
construction. See [`flagscale/models/kerv/ops/README.md`](../../flagscale/models/kerv/ops/README.md)
for the complete operator inventory and benchmark command.

## Native runtime tests

The model-independent control path is directly importable from
`flagscale.models.kerv`. It has no checkpoint dependency and is covered by the
multi-platform unit-test suite:

```bash
pytest tests/unit_tests/models/kerv -v
```

## Configuration check

Configuration composition does not require weights:

```bash
KERV_TRAIN_STAGE=verifier_lora \
  flagscale train kerv -c examples/kerv/conf/train.yaml --dryrun
flagscale inference kerv -c examples/kerv/conf/inference.yaml --dryrun
```

`--dryrun` checks FlagScale configuration composition. Running the generated
stage with `--dry-run` additionally validates the source checkout, entrypoint,
and rendered KERV arguments without loading model weights.

## Upstream references

- [KERV](https://github.com/zhengzihaoPKU/KERV)
- [OpenVLA](https://github.com/openvla/openvla)
- [SpecVLA](https://github.com/PineTreeWss/SpecVLA)

KERV and OpenVLA include their own license and third-party notices. This
FlagScale integration is released under the FlagScale Apache-2.0 license.

# KERV++ inference on Ascend, MetaX and Moore Threads

Run a single LIBERO episode with OpenVLA or the UniVLA image policy.
The [model profiles](conf/inference/) supply the decoding options.
[FlagScale](../../flagscale/platforms/) selects and binds the device.
The worker enables vendor-specific optimizations on matching hardware.
The original
[`inference.yaml`](conf/inference.yaml) and training profiles are unchanged.

| Accelerator | `FS_PLATFORM` | Runtime | OpenVLA | UniVLA |
| --- | --- | --- | --- | --- |
| Huawei Ascend 910C | `npu` | CANN and `torch_npu` | Tree indexing, mask, rotary embedding and optional weight-only INT8 | NPU execution, SDPA and output head offload |
| MetaX C550 | `cuda` | MACA PyTorch with `torch.version.maca` | RMSNorm, rotary embedding and optional group-32 INT8 | Optional folded GQA, fused SwiGLU and W8A16 |
| Moore Threads S5000 | `musa` | MUSA and `torch_musa` | Persistent KV cache, optional vision graph and weight-only INT8 | Output head and cold embedding offload |

## Environment and assets

Work from the FlagScale checkout. Start with the selected vendor's PyTorch
environment, including the corresponding torchvision and Triton builds.
Use separate environments for the two model families. Install FlagScale,
Hydra 1.3, OmegaConf 2.3, Typer, pandas, psutil and aiohttp for the launcher.
Install [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
configure its BDDL, assets and initial-state directories in
`$LIBERO_CONFIG_PATH/config.yaml`. OSMesa is the default rendering backend.

Supply trusted local model checkouts, processors, datasets and checkpoints.
Some processors execute custom Python code. This example does not download
or redistribute model weights. The drafter must match the target model
and suite. A random draft is unsuitable for evaluation.

### OpenVLA

Use the [KERV checkout at 4abb3df](https://github.com/zhengzihaoPKU/KERV/tree/4abb3dfdbe24783a738a23a893a6bd374beca0a3)
with Transformers 4.40.1, tokenizers 0.19.1, timm 0.9.10, TensorFlow 2.15,
NumPy 1.26, Pillow, sentencepiece, accelerate, einops and the model
dependencies from that release. Keep the vendor torch packages installed.

The target directory needs the model shards and index, processor, tokenizer
and action statistics. The draft directory needs `config.json` and
`pytorch_model.bin`. The worker stages a CPU copy of the draft under the
system temporary directory to support checkpoints saved on CUDA devices.

```bash
export KERV_MODEL=openvla
export KERV_SOURCE_ROOT=/path/to/KERV
export KERV_BASE_CHECKPOINT=/path/to/openvla-libero-goal
export KERV_DRAFT_CHECKPOINT=/path/to/kerv-drafter
```

### UniVLA

Use [UniVLA at a91ee5f](https://github.com/baaivision/UniVLA/tree/a91ee5f269d7ad46d46635ee6481d2eb655b4af9)
with Transformers 4.44.0, tokenizers 0.19.1, accelerate, tiktoken, NumPy,
SciPy, safetensors, Pillow and einops. Obtain the
[UniVLA image policy](https://huggingface.co/Yuqi1997/UniVLA) with its
tokenizer, the Emu3 vision tokenizer, and a trained FAST draft. The checkout
must include `reference/Emu3`, `pretrain/fast` and
`configs/normalizer_libero/norm_stats.json` with materialized Git LFS assets.

The draft is a separate project artifact. The loader checks the
`univla_reference_draft_v1` format, trained flag, target identity and
independent parameter keys. Shared embeddings and the output head come from
the target. See [draft.py](../../flagscale/models/kerv/univla/draft.py).
The public base weights alone are insufficient to run speculative decoding.

```bash
export KERV_MODEL=univla
export UNIVLA_SOURCE_ROOT=/path/to/UniVLA
export UNIVLA_VISION_TOKENIZER=/path/to/Emu3-VisionTokenizer
export KERV_BASE_CHECKPOINT=/path/to/UNIVLA_LIBERO_IMG_BS192_8K
export KERV_DRAFT_CHECKPOINT=/path/to/goal-runtime-bf16.pt
```

## Run

Choose a model above. Set `FS_PLATFORM` using the table or leave it unset
for FlagScale to detect the accelerator on the worker. MetaX uses the CUDA
interface and requires a MACA build of PyTorch. Set accelerator visibility
in the vendor runtime before launching. The device index is relative to the
visible devices.

```bash
export FS_PLATFORM=musa    # npu, cuda (MACA) or musa
export KERV_DEVICE_INDEX=0
export LIBERO_CONFIG_PATH=/path/to/libero-config
export KERV_TASK_SUITE=libero_goal
export KERV_TASK_ID=0 KERV_EPISODE_INDEX=0 KERV_SEED=0
export KERV_OUTPUT_ROOT="$PWD/outputs/$(date +%Y%m%d-%H%M%S)"

flagscale inference kerv -c examples/kerv/conf/kervpp.yaml --dryrun
flagscale inference kerv -c examples/kerv/conf/kervpp.yaml
```

The dry run checks configuration composition. A real run loads the models
and executes the simulator. Use a fresh output root for every run. To limit a
smoke test, set `KERV_MAX_EPISODE_STEPS`. Check the success field or episode
results in `$KERV_OUTPUT_ROOT/kervpp_${KERV_MODEL}_${FS_PLATFORM-auto}/rollout/summary.json`.
With automatic detection, the output directory uses the suffix `_auto`.
The summary records the actual accelerator as `ascend`, `metax` or `moore`.
Reaching a step limit does not establish task success.

- **OpenVLA** defaults to one full action decode followed by three actions
  that each run one verifier pass. The target-selected first dimension and
  accepted draft prefix are retained. Kalman prediction fills the missing
  dimensions. `actions.jsonl` records draft accepts and predicted dimensions
  separately. Set `KERV_SUFFIX_STEPS=0` for full decoding at every step.
  `KERV_QUANTIZE=true` opts into platform-specific weight packing. The
  Ascend implementation uses uncalibrated group-128 weights. On Moore Threads,
  the static tree uses up to 24 candidate paths. Set
  `KERV_MUSA_RESIDENT_KV=true` for the preallocated verifier cache and
  `KERV_MUSA_VISION_GRAPH=true` only on drivers supporting graph capture.
  The LIBERO environment seed is fixed at zero independently of the model
  seed, matching the OpenVLA evaluator. Override it with `KERV_ENV_SEED`.
- **UniVLA** supports `KERV_MODE=strict`, `kerv` and `kerv++` (default).
  The FAST decoder records action chunks and executed actions in
  `events.jsonl`. KERV++ offloads the full output head and, on MUSA, cold
  embeddings. MetaX-specific switches are `KERV_METAX_FOLDED_GQA`,
  `KERV_METAX_FUSED_SWIGLU` and `KERV_METAX_W8A16`. Each defaults to false.

## Tests

```bash
python -m pytest -q tests/unit_tests/models/kerv
KERV_TEST_DEVICE=1 python -m pytest -q \
  tests/unit_tests/models/kerv/test_platform_ops.py -k requested_backend
```

The second command checks device numerics on the selected accelerator.
For a rollout comparison, keep the model pair, task, initial state, seed
and step limit fixed. Record the platform and options with each result.

[Third-party notices](../../flagscale/models/kerv/THIRD_PARTY_NOTICES.md)

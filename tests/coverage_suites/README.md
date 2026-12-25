# Product Unit coverage and optional diagnostics

These suites belong to CI. Developer Unit and Functional tests keep their existing
locations and commands. A normal pytest directory search skips these suites.
The bare pytest file entry point is guarded too. Use the planner, which selects
files before their optional accelerator and model imports run.

## Selection

The registry is in `.flagcicd/coverage_suites.yaml`. Register a directory once.
Keep new capability-specific dependencies out of shared modules and conftest.
Planned full Unit jobs run the developer selection first. The common workflow
then calls `unit_product.py` with the same selection. It reuses the developer
evidence and starts one isolated supplemental worker group through the existing
Unit runner. The planner selects shared Runner and CPU tensor conversion tests
on all nine registered devices. Each pilot can add a `validation` list for
requested and nightly full Unit runs. PR and branch runs keep the pilot's
`base` selection. The PPU wheel lock is restricted to PPU full Unit jobs.
Affected-only jobs archive a partial report without running the supplemental group.
Legacy jobs without an identified plan cannot publish a Product Unit score.

| Location | What runs | Profile |
| --- | --- | --- |
| unit/common | Runner, agents, services, topology, tuner and CPU checkpoint layout | all nine, full Unit |
| unit/tools/{data,weights} | Offline datasets and checkpoint conversion | PPU base or validation |
| unit/tools/vision | Qwen-VL sharding and rank files | Needs Qwen3-VL and Qwen2.5-VL |
| unit/tools/transformers4 | Exported model, Hub and transfer APIs | Compatible Transformers 4 / Hub versions |
| unit/tools/dcp | Streaming checkpoint round trips | Compatible PyTorch DCP storage API |
| unit/tools/cuda_transport | Qwen-VL batch transport | Requires working CUDA tensor APIs |
| unit/training, unit/models/{attention,megatron,multimodal,processor} | Training, datasets, model components and preprocessing | PPU base or validation |
| unit/training/swift | Swift templates, batching, sampling, packing and SFT cache | PPU base or validation |
| unit/training/swift_json | Local JSONL ingestion and strict malformed-row checks | PPU base |
| unit/models/image_transforms | Requires the torchvision v2 transform hook used by the product | Validated builds only |
| unit/models/kerv | Fused rotary, cache and decoder correctness | PPU base or validated backends |
| integration/runner | Linux processes and services | base |
| integration/platforms/ppu | Two-device communication, optimizer, batch transport, data cursor | base |
| functional/platforms/ppu | Gradient synchronization, restart and DP/TP/PP evaluation | base |
| unit/models/{vla,diffusion} | Policy models, temporal data, sampling and video timing | extended |
| integration/{media,jsonl} | Dataset storage, video and local cache | extended |

A new platform needs an explicit pilot, a compatible runtime, correct worker
count, a tested runner adapter and evidence from the device. Reuse the same
portable groups. Never enable PPU-only scripts on another backend.

### Reusing a suite on a new backend

Run the existing developer selection first. Use the configured training overlay
and verify the Megatron, Energon and Transformer Engine imports in that same
interpreter. Run a full candidate selection on that platform before registering
it for validation. Keep failures from wider trials alongside the accepted run.
Check the per-rank JUnit and coverage fragments, and compare the product digest
and statement inventory with the reference build. A missing dependency or a
missing rank invalidates the run. Never merge evidence across environments.

Keep the image identity and temporary dependency versions with each result.
MUSA uses its native device API. The training job needs the configured
Transformer Engine FL runtime, Energon and onnxscript. A stock TE build can
alias CUDA availability to MUSA even when CUDA allocation fails. Check real
tensor allocation before diagnosing CUDA failures.
A skipped CUDA-only test does not certify its functionality on MUSA.
Keep DCP and image transforms out of the S5000 validation profile until
`FileSystemWriter.serialization_format` and the torchvision v2 hook have
been verified with the target image. Report failures on wider trials separately.
Enflame starts its coverage workers without Python site initialization. Its
image-provided Transformer Engine bootstrap must run before model collection.

The Swift JSONL loader uses a separate group. The product's Arrow writer
requires `datasets.features.Json` and `List` on datasets 4.x. Some 4.x builds
lack Json. Validate the actual loader in a prepared worker before enabling
this group on another platform. Keep the other Swift tests independent.

KERV rotary kernels need separate device validation, including non-monotonic
positions and writes to a key-cache slice. Neither group is a prerequisite
for the other model or training suites.

## Running on PPU

Use a fresh checkout in the prepared two-PPU training image with the training
overlay, Megatron-LM-FL and TransformerEngine-FL available to the interpreter,
the flagscale CLI on PATH, coverage 7.6.10, and the original Qwen3 data and
tokenizer mounts. Run from the repository root. Give each experiment a new
directory outside the checkout with room for a full optimizer checkpoint.

```sh
python .github/scripts/ci/ppu_shadow.py --out /tmp/ppu-unit-001 --unit-only
python .github/scripts/ci/ppu_shadow.py --out /tmp/ppu-all-001
```

To enable a future Nightly pilot set the repository variable
`FLAGSCALE_PPU_COVERAGE` to `base` after review. Clear it to disable.
It runs after the Product Unit upload, reuses both verified Unit stages and
archives its own reports separately. Inspect the pilot step outcome and artifact
independently of the main job. No extra package is installed by Nightly.

## Optional offline dependencies

For the two-PPU CPython 3.12 Linux x86-64 training environment, use
`tests/coverage_suites/requirements/ppu-cp312.lock`. It pins the extra wheels
and their hashes. The base image still supplies PyTorch, Megatron, the device
runtime and other dependencies. Prepare an approved wheel directory on a
compatible machine and mount it read-only on the worker.

```sh
python -m pip download --no-deps --only-binary=:all: --require-hashes \
  -r tests/coverage_suites/requirements/ppu-cp312.lock -d /tmp/ppu-wheels
```

For a local full Unit run, keep the normal developer selection and its rank
fragments. Use a fresh report directory for each run. From the same checkout
and job, run the product step with the optional wheel directory.

```sh
FLAGSCALE_KEEP_UNIT_RANKS=1 bash tests/test_utils/runners/run_unit_tests.sh \
  --platform ppu --device ppu --coverage-dir "$COVERAGE_REPORT_DIR" \
  --selection-file "$UNIT_SELECTION_FILE"
python .github/scripts/ci/unit_product.py --platform ppu --device ppu \
  --coverage-dir "$COVERAGE_REPORT_DIR" --selection-file "$UNIT_SELECTION_FILE" \
  --wheelhouse /mnt/ppu-wheels
```

For C550, use a full requested or nightly plan and the same commands with
`--platform metax --device c550`, a separate offline directory and
`metax-cp312.lock`. The lock reuses PyArrow, fsspec and s3fs from the image.
Use Diffusers 0.35.2 on the tested C550 image. Version 0.36 imports a Flash
Attention symbol missing from that build. On shared hosts, match
`CUDA_VISIBLE_DEVICES` to the physical IDs in `MACA_VISIBLE_DEVICES` (C550)
or `PPU_VISIBLE_DEVICES` (PPU). With matching numeric masks, the memory
check waits for the assigned devices. With no matching pair it checks all
devices as before.

Omitting `--wheelhouse` preserves the default CI profile. The temporary packages apply only to supplemental workers.
The extended group needs dataset feature registration and local cache detection,
as well as the model and media imports listed in the registry. An unavailable
wheel, hash mismatch, new dependency conflict or existing conflict involving
a pinned package fails the job. Unrelated base conflicts remain visible in
`coverage-summary.json` alongside the lock hash and versions. The directory
is removed when the process leaves the overlay context.

Keep extended and base results separate. The workflow still publishes the
default full Product Unit profile. The standalone `extended.py` launcher is PPU-only.
Do not use it to substitute a combined score for Unit.

## Reports

The fixed scope is the Git-tracked Python tree under flagscale and tools,
plus root run.py. Unexecuted statements remain in the denominator. The
coverage-summary.json breakdown retains core and tools individually.
coverage-unit.json uses developer and supplemental Unit hits. A completed full
run adds coverage-combined.json with the file/line union of Unit, Qwen3, CLI,
gradient, resume and evaluation hits. Integration is tracked independently
in pilot-integration/summary.json. Never treat a missing combined report as
zero or substitute Unit. Do not merge older runs, other checkouts or profiles.
Only `product/coverage-unit.json` from a successful planned full Unit job is
eligible for the FlagCICD upload. It uses the existing coverage action and job name.
Each `coverage.json` produced by coverage.py is a private input for reconciliation
with the per-rank fragments. It must never be used as a fallback. Do not compare
percentages across the old dynamic and the fixed product scopes. If a required
worker, suite or rank fails validation the job cannot publish a Unit metric.
An optional Nightly diagnostic failure does not invalidate the Unit evidence.

Run the controller regression tests without a training environment with
`python -m pytest --confcutdir=tests/ci tests/ci -q`.

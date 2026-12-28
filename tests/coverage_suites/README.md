# Product Unit coverage

These suites belong to CI. Developer Unit and Functional tests keep their existing
locations and commands. A normal pytest directory search skips these suites.
The bare pytest file entry point is guarded too. Use the planner, which selects
files before their optional accelerator and model imports run.

Product Unit counts executable statements in Git-tracked Python files under
`flagscale/` and `tools/` at every depth, plus the root `run.py`. The patterns
in `.flagcicd/coverage_scope.yaml` go directly to `git ls-files`, where
`*` spans subdirectories. A file that no Unit worker imports contributes
its statements to the denominator with zero hits.

Inventory, per-rank reports and merged Unit reports follow the repository's
coverage.py 7.6.10 exclusion policy across runner images. Only explicit
`# pragma: no cover` directives exclude lines. In particular, upgrading the
runner's coverage.py must not silently remove `TYPE_CHECKING` blocks from
the denominator.

## Selection

The registry is in `.flagcicd/coverage_suites.yaml`. Register a directory once.
Keep new capability-specific dependencies out of shared modules and conftest.
All planned Unit jobs reuse the developer selection and its raw rank evidence.
Ordinary PRs (including full developer runs) and affected-only runs archive a
diagnostic Product Unit report. They never run supplemental suites or publish
a full metric to FlagCICD. The same tracked product denominator applies.
Full main pushes (branch), requested and nightly plans add the platform's
base and validation Unit suites through the same runner. Their successful
reports are eligible for publication when credentials are available.
Offline extensions require an explicit platform-specific wheelhouse on a
full requested or nightly run.
Legacy jobs without an identified plan cannot publish a Product Unit score.

| Location | What runs | Profile |
| --- | --- | --- |
| unit/common | Runner, agents, services, topology, tuner and CPU checkpoint layout | all nine, full Unit |
| unit/tools/{data,weights} | Offline datasets and checkpoint conversion | PPU base or validation |
| unit/tools/vision | Qwen-VL sharding and rank files | Needs Qwen3-VL and Qwen2.5-VL |
| unit/tools/decoder | DeepSeek and Qwen3 Engram checkpoint models | Validated Transformers 4 builds including Enflame |
| unit/tools/training_media | Camera data, sample encoding and Parquet | Validated data runtimes |
| unit/tools/transformers4 | Exported model, Hub and transfer APIs | Compatible Transformers 4 / Hub versions |
| unit/tools/dcp | Streaming checkpoint round trips | Compatible PyTorch DCP storage API |
| unit/tools/cuda_transport | Qwen-VL batch transport | Requires working CUDA tensor APIs |
| unit/training, unit/models/{attention,megatron,multimodal,processor} | Training, datasets, model components and preprocessing | PPU base or validation |
| unit/training/swift | Swift templates, batching, sampling, packing and SFT cache | PPU base or validation |
| unit/training/swift_json | Local JSONL ingestion and strict malformed-row checks | PPU base |
| unit/models/image_transforms | Requires the torchvision v2 transform hook used by the product | Validated builds only |
| unit/models/kerv | Fused rotary, cache and decoder correctness | PPU base or validated backends |
| unit/models/robot_data | Episode storage, sampling and video timing | extended, no policy model required |
| unit/models/{vla,diffusion} | Policy and diffusion models | PPU, MetaX, Hygon and Enflame extended |

A new platform needs an explicit pilot, a compatible runtime, correct worker
count, a tested runner adapter and evidence from the device. Reuse the same
portable groups.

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

For Hygon BW1000 (CPython 3.10) and Enflame S60 (CPython 3.12), use
`hygon-cp310.lock` and `enflame-cp312.lock` respectively. These Linux x86-64
locks supply PyAV, Draccus 0.11.5 and its configuration helpers. Hygon uses
Diffusers 0.35.2. Enflame requires 0.36.0 to satisfy Megatron Bridge 0.4.1.
For the policy and diffusion tests, keep the image's
compatible PEFT, Transformers, datasets, PyArrow, torchvision and training
runtime. The local fixtures use the file backend of fsspec. They do not
access S3 or require the optional s3fs backend. Rebuild the offline wheel
directory from the matching lock before enabling the extended job.
Missing imports, mismatched hashes and new dependency conflicts fail the job.
Base jobs do not load this overlay.

After the controller and workflow are deployed, a full requested job can opt
in via the repository variable `FLAGSCALE_UNIT_WHEELHOUSE_<PLATFORM>`
(for example `FLAGSCALE_UNIT_WHEELHOUSE_HYGON`). Its value must be the path
to the approved wheel directory **inside** the runner container. Provision
it read-only in advance. No host mount or network download is added by the
workflow. Leave the variable unset for the base job. Automatic PR, branch and
nightly runs ignore this variable. Extended results are archived with the
environment, versions and lock digest, and cannot update the base metric.

Omitting `--wheelhouse` preserves the default CI profile. The temporary packages apply only to supplemental workers.
The extended group needs dataset feature registration and local cache detection,
as well as the model and media imports listed in the registry. An unavailable
wheel, hash mismatch, new dependency conflict or existing conflict involving
a pinned package fails the job. Unrelated base conflicts remain visible in
`coverage-summary.json` alongside the lock hash and versions. The directory
is removed when the process leaves the overlay context.

Keep extended and base results separate. The workflow still publishes the
default full Product Unit profile. Use `unit_product.py` for all platforms.

## Reports

The fixed scope is the Git-tracked Python tree under flagscale and tools,
plus root run.py. Unexecuted statements remain in the denominator. The
coverage-summary.json breakdown retains core and tools individually.
coverage-unit.json uses only the Unit stages selected for this profile.
Functional, integration and benchmark runs do not contribute to this metric.
Do not merge older runs, other checkouts or profiles.
Only `product/coverage-unit.json` from a successful full base Unit job with supplemental tests is
eligible for the FlagCICD upload. It uses the existing coverage action and job name.
Each `coverage.json` produced by coverage.py is a private input for reconciliation
with the per-rank fragments. It must never be used as a fallback. Do not compare
percentages across the old dynamic and the fixed product scopes. If a required
worker, suite or rank fails validation the job cannot publish a Unit metric.
## Offline audit

Use `python .github/scripts/ci/coverage_audit.py --baseline coverage-unit.json
--source-revision <commit> --out <new-directory>` from the same product revision.
Add `--supplement <report.json>` to inspect incremental lines. The projection
writes summary.json, missing.json and, with a supplement, additional-lines.json.
It cannot publish a CI metric. Check report provenance before comparing runs.

Run the controller regression tests without a training environment with
`python -m pytest --confcutdir=tests/ci tests/ci -q`.

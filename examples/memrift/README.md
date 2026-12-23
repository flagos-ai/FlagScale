# MemRift single-GPU LoRA examples

The two example jobs run five BF16 LoRA steps on synthetic tokens. They read frozen
base parameters from a compressed Hugging Face checkpoint. The model architecture,
vocabulary size and tokenizer settings must match the selected example.

Start in the repository root with the FlagScale Megatron training environment,
Transformer Engine, a matching CUDA toolkit, Zstandard, Transformers, Accelerate
and PEFT installed. Build the optional CUDA extension in place.

```bash
python flagscale/compress/memrift/csrc/setup.py build_ext --inplace
```

## Prepare and check weights

Use a local Hugging Face model directory. The preparation step loads the BF16
model on GPU 0. The verification step reconstructs parameters on CPU, checks
each parameter bit for bit and runs a forward pass with LoRA.

```bash
export MODEL_DIR=/path/to/Llama-3.1-8B
export MEMRIFT_COMPRESSED_WEIGHT_DIR="$PWD/memrift_weights/llama31_8b"

python -m flagscale.compress.memrift.offline_comp.prepare_weight \
    --model "$MODEL_DIR" --outdir "$MEMRIFT_COMPRESSED_WEIGHT_DIR"
python -m flagscale.compress.memrift.offline_comp.restore_from_compressed \
    --model "$MODEL_DIR" --compdir "$MEMRIFT_COMPRESSED_WEIGHT_DIR" --check_diff
```

## Run the example

```bash
python -m flagscale.run --config-path="$PWD/examples/memrift/conf" \
    --config-name=train_llama31_8b_mock action=test
```

For Aquila2-7B, prepare its checkpoint in a separate compressed directory,
set `MEMRIFT_COMPRESSED_WEIGHT_DIR` to that directory and use
`--config-name=train_aquila2_7b_mock`. Set `action=dryrun` to inspect the launch
script first. The default runner launches one local process when no hostfile is set.

Both examples disable checkpoint saving. Weight streaming requires a frozen LoRA
base and uses the compressed directory as its only source. It does not support
`--load` or `--pretrained-checkpoint`. For checkpoint resume with activation
compression alone, enable `--memrift-enable --memrift-activation-enable` on a
regular Megatron training job and omit the weight streaming flags.

## Run regression tests

```bash
python -m pytest -q tests/unit_tests/train/megatron/test_memrift*.py \
    tests/unit_tests/runner/test_backend_megatron.py
```

The kernel tests skip when a CUDA device or the compiled extension is unavailable.

# Text-only Qwen3.5 MoE SFT with Swift

The existing Qwen3.5 entry point supports text conversations from JSONL. Keep the original Hugging Face directory, including its vision metadata. Set `no_enable_vision: true`, `sft_data_backend: swift`, `sft_model_type: qwen3_5_moe` and `sft_template: qwen3`. This selects the language config and loads the tokenizer from the original directory. Use text-only `messages` and binary loss masks. Use the vision entry point for media.

## Data order and shapes

- `sft_dataset_shuffle` defaults to false. Enabling it permutes the combined training rows once using the data seed after sampling and splitting. It leaves validation rows alone. The cyclic sampler operates on the resulting packs. Leave `sft_online_packing` disabled.
- With CP 1, the Qwen3.5 text recipe budgets the actual lengths of individual examples. With CP greater than 1, each example still rounds up to a multiple of twice the CP size.
- `enable_variable_seq_lengths` lets packed text microbatches use the collated length for TP broadcast with CP 1 and microbatch size 1. Leave it off for fixed shapes. Explicit `sft_pad_to_packing_length` keeps fixed padding.
- The encoded and packing caches include preprocessing code and option fingerprints. Use a shared writable cache across all training nodes. A code change can trigger a rebuild.

## 122B-A10B integration example

This optional example depends on FlagScale [#1362](https://github.com/flagos-ai/FlagScale/pull/1362) and Megatron-LM-FL [#259](https://github.com/flagos-ai/Megatron-LM-FL/pull/259), [#261](https://github.com/flagos-ai/Megatron-LM-FL/pull/261), [#262](https://github.com/flagos-ai/Megatron-LM-FL/pull/262) and [#263](https://github.com/flagos-ai/Megatron-LM-FL/pull/263). These dependencies apply to the performance settings in the example. The data path and CPU tests can be used independently.

Use a compatible TransformerEngine-FL build with fused cross entropy, DeepEP with HybridEP, Apex and `binpacking==2.0.1`. The configuration runs ten steps of an 812-step schedule at a maximum of 65,536 tokens per pack and global batch size 128. Checkpoint conversion and multi-node training require hardware validation.

Set the following environment variables to paths shared by the workers.

| Variables | Purpose |
| --- | --- |
| `FLAGSCALE_ROOT`, `MEGATRON_ROOT`, `QWEN35_RUNTIME_PATH` | Absolute checkout paths and the worker PATH including the training environment |
| `QWEN35_HF_DIR`, `QWEN35_DATA_DIR`, `QWEN35_CACHE_DIR` | Original HF model, directory containing train.jsonl, and shared Swift cache |
| `QWEN35_TORCH_RELEASE`, `QWEN35_DCP_ROOT` | Output directories for the intermediate torch and distributed checkpoints |
| `QWEN35_CONVERT_OUTPUT`, `QWEN35_OUTPUT` | Separate conversion and training experiment directories |
| `QWEN35_CONVERT_HOSTFILE`, `QWEN35_HOSTFILE` | Two-node conversion and eight-node training hostfiles, each with eight GPUs per node |
| `QWEN35_SOCKET_IFNAME`, `QWEN35_IB_HCA`, `QWEN35_SSH_PORT` | Socket interface, NCCL HCA selection and optional SSH port (default 22) |

Run from the FlagScale root. Use fresh output directories. The intermediate layout keeps the routed expert weights whole at TP 1 and ETP 1. Verify that the converted checkpoint has a tracker and distributed metadata under `$QWEN35_DCP_ROOT/torch_dist` before loading it at TP 8 and ETP 1.

```bash
recipe="$FLAGSCALE_ROOT/examples/qwen35/conf/swift_sft"
python tools/checkpoint/qwen35/convert_qwen35.py --direction hf2meg \
  --yaml "$recipe/train/122b_convert.yaml" --hf-path "$QWEN35_HF_DIR" \
  --meg-path "$QWEN35_TORCH_RELEASE" --tp 1 --pp 2 --ep 8
python -m flagscale.cli train qwen35 --config "$recipe/convert_2node.yaml"
```

The training example loads the model with `finetune` and fails on a missing checkpoint. It skips optimizer and RNG restoration and disables checkpoint saving for this short run.

```bash
python -m flagscale.cli train qwen35 --config "$recipe/train_8node.yaml" --dryrun
python -m flagscale.cli train qwen35 --config "$recipe/train_8node.yaml"
```

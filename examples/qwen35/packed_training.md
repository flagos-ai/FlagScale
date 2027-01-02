# Qwen3.5 长序列 MoE 训练选项

以下配置片段用于已有的 Qwen3.5-122B-A10B packed SFT 任务。请将对应字段合入
`train` 配置下的 `system` 和 `model`。示例使用 BF16、TP8、PP2、CP1、EP8、
ETP1 和序列并行，每个 microbatch 包含一条最多 65,536 个 token 的 pack。
数据集、优化器、词表和全局批量沿用原任务。

```yaml
system:
  tensor_model_parallel_size: 8
  pipeline_model_parallel_size: 2
  context_parallel_size: 1
  expert_model_parallel_size: 8
  expert_tensor_parallel_size: 1
  sequence_parallel: true
  overlap_param_gather: false
  precision:
    bf16: true
  checkpoint:
    ckpt_format: torch_dist

model:
  seq_length: 65536
  micro_batch_size: 1
  enable_variable_seq_lengths: true
  group_query_attention: true
  num_query_groups: 2
  attention_output_gate: true
  gqa_kv_only: true

  disable_bias_linear: true
  moe_shared_expert_intermediate_size: 1024
  moe_shared_expert_gate: true
  moe_shared_expert_overlap: true
  moe_shared_expert_sequence_local: true

  recompute:
    recompute_granularity: full
    recompute_method: uniform
    recompute_num_layers: 1
    retained_attention_layers_per_stage: [3, 5]

  cross_entropy_loss_fusion: true
  cross_entropy_fusion_impl: native
  chunked_cross_entropy: true
  cross_entropy_chunk_size: 4096

  moe_token_dispatcher_type: flex
  moe_flex_dispatcher_backend: hybridep
  moe_hybridep_max_tokens_per_rank: 8192
  moe_hybridep_pad_uneven_dispatch_inputs: false
```

## 启用条件

各项优化默认关闭，可以单独启用。建议每次改变一个选项，使用同一批数据对比
loss、梯度范数、峰值显存和每步耗时。BF16 归约顺序会随进程组与权重布局变化。

- **GQA**。当 TP 大于 KV 头数时，共享一个 KV 头的 rank 创建一个子组。示例中每组
  4 个 rank，Q 和 gate 留在本地，仅聚合 KV 分片。每个 KV 头的 K、V 总宽度必须能
  被组大小整除。暂不支持 QK clipping、跨头 QK 归一化、单次融合 QKV RoPE 和量化权重。
- **共享专家**。各 TP rank 按需收集 FC1 和 FC2 权重，用本地序列分片计算，反向对权重
  梯度执行 reduce-scatter。可与 `moe_shared_expert_overlap` 配合使用。需要 TP 大于 1、
  序列并行和无偏置的非量化线性层。关闭 FSDP、参数预取重叠和延迟权重梯度计算。
- **保留注意力激活**。`[3, 5]` 选中两个流水段内的前 3 个和前 5 个标准自注意力层，
  跳过 GDN 层。选中的层只重算 MLP 或 MoE，其余层按原计划执行。可用单层
  `uniform` 或 `block`，后者可叠加现有的逐 microbatch 重算层数表。使用虚拟流水线时
  按 VP 在外、PP 在内的顺序为每个模型块指定一个数量。该选项要求关闭 CUDA Graph。
- **分块交叉熵**。沿序列维度分块，最后一块可小于设定值。native 融合路径保存每个
  token 的全局最大值和指数和，反向按块在本地重建 softmax。支持普通 CE 和 native 融合
  CE。当前不支持 TE 融合 CE。分块不会消除 LM head 输出的完整 logits。
- **HybridEP**。输入上限为序列和上下文分片后、路由前每个 rank 的最大 token 数，
  本例为 `65536 / 8 = 8192`。它与接收端的 `moe_expert_rank_capacity_factor` 独立。
  同一通信组内各 rank 等长时，仅设置上限即可避免首次短 pack 决定 buffer 容量。
  如果同一步各 rank 长度不同，须打开 `moe_hybridep_pad_uneven_dispatch_inputs`。
  此时每层会同步组内最大长度，向上对齐到 64 的倍数，补零行不参与路由，合并后
  去掉补齐部分。上限需覆盖对齐后的长度。该模式不支持 CUDA Graph 和按专家容量补齐。

## 切换 GQA 布局与恢复训练

优先使用 `torch_dist`。分布式 checkpoint 保留标准 QKV 全局行顺序。需要切换
`gqa_kv_only` 并恢复分布式优化器时，在保存源 checkpoint 时启用
`dist_ckpt_optim_fully_reshardable: true`。普通 DP 桶只支持相同布局恢复。仅导入模型
权重时可使用 `no_load_optim: true`。

普通 `torch` checkpoint 保留当前 rank 的本地布局。KV-only 权重带有
`linear_qkv.kv_only_weight` 和可选的 `kv_only_bias` 键。相同 TP 下在两种布局之间
导入权重需要所有 TP rank 同时加载。离线转换器若只识别标准键，请先用标准布局重存。

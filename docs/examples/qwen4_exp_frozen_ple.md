# Freeze Qwen4-Exp PLE embeddings

Use these VLM-only options with `tasks/train_vlm.py` to freeze Qwen4-Exp
per-layer embedding (PLE) n-gram tables. The plain-text training entry point
rejects these options as unknown fields.

```yaml
train:
  freeze_ple_embeddings: true
  frozen_ple_dtype: bfloat16
```

`train.freeze_ple_embeddings` defaults to `false` and accepts YAML booleans
(`true` or `false`), not quoted strings. It applies only to models
with `model_type: qwen4_exp` that have
`ple.ple_embedding.ngram_embedding.shard_<n>.weight` parameters. The forward
pass still looks up values in these tables. Freezing disables gradients for
the table weights and excludes them from optimizer parameter groups and Adam
state. Other PLE parameters retain their existing training behavior.

`train.frozen_ple_dtype` accepts `float32` or `bfloat16` and requires
`freeze_ple_embeddings: true`. It sets the in-memory dtype of the frozen
PLE table weights during training. If omitted or set to `null`, the weights
keep the dtype they have after model parallelization.

## Distributed training

- **CPU parameter offload.** General FSDP CPU parameter offload remains
  unsupported for persistent PLE. Use the dedicated `train.ple_cpu_offload`
  switch described below for host-resident frozen or trainable PLE tables.
- **DDP.** Qwen4-Exp configurations with ExtraParallel require
  `fsdp_mode: fsdp2`, the default and the setting in the Qwen4-Exp example.
  DDP does not apply the required sharding plan, independently of PLE freezing.

## Resume from a checkpoint

- **Frozen tables.** Freezing happens before parallelization; the requested dtype
  is applied afterwards, before optimizer construction. Checkpoint loading preserves
  the tables' configured dtype and frozen status.
- **Optimizer state.** If the PLE tables were trainable when the checkpoint
  was saved, the saved optimizer parameter groups may include them.
  Resuming with `freeze_ple_embeddings: true` excludes them from the current
  optimizer. This mismatch can cause optimizer state loading to fail.

## Weight export

- **In-memory weight iteration ([`export_weights`](../../veomni/models/checkpoint/convert.py#L436)).**
  The default export includes frozen PLE tables and crops padded runtime rows
  back to their logical checkpoint row counts via
  [`crop_hf_export_tensor`](../../veomni/models/transformers/qwen4_exp/checkpoint_tensor_converter.py#L107).
  Rollout synchronization can call `export_weights(model, skip_frozen_ple=True)`
  to omit only PLE tables whose parameters have `requires_grad=False`, before
  unsharding their `DTensor` shards. Trainable PLE tables remain included.
- **Distributed Hugging Face checkpoint save (`save_hf_safetensor`).**
  Saves all model parameters (including frozen PLE tables) directly from `DTensor`
  shards at their logical row counts via `RowCropSavePlanner`.

## PLE CPU offload

`train.ple_cpu_offload` defaults to `false`. Enable it to keep each PLE table's
persistent row/column shard in pinned CPU memory. Lookup requests still use
VeOmni's accelerator all-to-all routing. Only selected embedding vectors are
copied to the accelerator. Repeated local row requests are deduplicated.

```yaml
model:
  accelerator:
    init_device: meta
    extra_parallel_names: [ple]
    extra_parallel_sizes: [8] # Example for an 8-rank job
    extra_parallel_placement_innermost: [false]
    fsdp_config:
      fsdp_mode: fsdp2
      offload: false
    torch_compile:
      enable: false
  optimizer:
    type: adamw
train:
  ple_cpu_offload: true
  freeze_ple_embeddings: false
```

The implementation supports Qwen4-Exp, native FSDP2, and the existing
persistent 2D PLE mesh spanning the world (`ple_size > 1`, no HSDP replicas).
The complementary `ple_fsdp` size must divide the embedding head width.
Existing activation checkpointing remains supported. The basic lookup remains
synchronous; the optional pipeline below adds MM-style sender deduplication,
prefetch, pinned asynchronous transfers, and deferred sparse-gradient merging.

Enable the pipeline explicitly (all six options default to `false`):

```yaml
train:
  ple_cpu_offload: true
  ple_cpu_offload_config:
    dedup: true
    prefetch: true
    prefetch_split: true
    async_transfer: true
    device_merge: true
    device_sort: false
model:
  accelerator:
    gradient_checkpointing:
      enable: true
      enable_reentrant: false
```

`dedup` combines `(checkpoint table, row)` requests before expanding them to
column owners. Returned rows are expanded to the original token order; repeated
token gradients are summed in FP32 on the sender before reverse communication.
It costs a `unique` operation and is most useful for inputs with repeated IDs.
Local checkpoint tables share a contiguous pinned allocation through parameter
views, so fetching 128 checkpoint shards still uses a single host gather and
transfer. Row gradients merge in this combined index space and are split back
into table-native ledgers before clipping and optimization. Parameter names and
DTensor placements are unchanged.

`prefetch` hashes and routes all PLE layers' IDs before the decoder stack.
`prefetch_split` delays the return all-to-all until just before the consuming
layer, allowing the host-to-device copy to overlap preceding layers. Completion
is outside the checkpoint boundary: the decoder receives an explicit tensor
input, so recomputation repeats neither hashing nor either lookup collective.
Prefetch requires non-reentrant checkpointing when checkpointing is enabled;
cached inference uses the ordinary lookup path. Packed boundaries and SP halo
handling use the same ID computation as the synchronous path. Prefetched rows
are per-forward activations and increase temporary accelerator memory.

`async_transfer` uses a model-owned side stream for pinned row and gradient
copies. Sources remain alive until completion; clipping or optimization drains
pending gradients before reading them. `device_merge` retains sparse gradient
parts on the accelerator until the end of the step, merges duplicates in FP32,
then transfers unique rows to CPU. With it disabled, gradients transfer during
backward and merge on CPU. `device_sort` sorts each part before that transfer;
it only applies when `device_merge` is disabled. These are alternative strategies
to benchmark, not cumulative speedups.

If pinned lookup-output or gradient-staging allocation fails, a warning is logged
and that buffer falls back to ordinary CPU memory with a synchronous copy, as in
MM Host VP. Later allocations still attempt pinning. This fallback covers staging
buffers, not the persistent parameter-table allocation; ordinary CPU allocation
failure also propagates. Training can continue with reduced transfer performance
when pageable allocation succeeds.

The reference is MindSpeed-MM commit
[`667e008`](https://gitcode.com/Ascend/MindSpeed-MM/tree/667e008061e3d3634ab3e68f1368f125508141a9/mindspeed_mm/fsdp/distributed/vocab_parallel).
Its host fetch uses pinned `index_select` and stream copies, not an EngramFetch
custom kernel. VeOmni retains its checkpoint-native table shards and 2D column
routing rather than changing them to MM's row-window/replica mesh. In particular,
the split return exchange is completed outside the checkpoint to avoid MM's
extra return exchange during recomputation. Numerical and performance validation
must distinguish this adapted pipeline from an identical MM training stack;
full-model throughput equivalence is not implied by migrating the mechanisms.

Trainable table masters stay FP32. Their row-sparse gradients are accumulated
on CPU and included in the same global gradient norm and clipping coefficient
as other parameters. The PLE optimizer uses SparseAdam with the configured
learning rate, betas and epsilon, and zero weight decay. Other model parameters
retain the configured AdamW optimizer. SparseAdam updates only touched rows;
this differs from dense AdamW's momentum and weight decay semantics.

Both Adam moments are dense FP32 CPU tensors. Budget approximately 12 bytes
per local table element for the master weight and two moments, plus sparse
gradients, staging buffers and checkpoint overhead. Moment storage is initialized
when constructing the optimizer so checkpoint schemas also exist on ranks with
no row hits. The scalar step advances once per optimizer step on every owner,
including owners without hits, keeping checkpoint bias-correction clocks
consistent across shards. This intentionally differs from MM's local-hit clock.

To freeze the CPU-resident tables, combine the switch with:

```yaml
train:
  ple_cpu_offload: true
  freeze_ple_embeddings: true
  frozen_ple_dtype: bfloat16
```

Frozen tables have no row gradients or optimizer states. CPU storage is separate
from the general FSDP CPU-offload option, which must remain disabled.

Weights and optimizer moments remain DTensors using the existing global names
and placements, with a CPU mesh for checkpoint collectives. DCP saves and
restores these states. HF export gathers each checkpoint-native table on CPU.
Restart using the same CPU-offload and freeze configuration when restoring an
optimizer checkpoint. A dense AdamW checkpoint's optimizer state should not be
reinterpreted as SparseAdam training state; load weights only when changing
optimization algorithms.

References: [MM Host VP](https://gitcode.com/Ascend/MindSpeed-MM/pull/3359),
[MM DTensor checkpoint integration](https://gitcode.com/Ascend/MindSpeed-MM/pull/3419),
and [MM pinned-storage fix](https://gitcode.com/Ascend/MindSpeed-MM/pull/3592).

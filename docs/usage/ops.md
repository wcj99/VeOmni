# Op Selection (`model.ops_implementation`)

VeOmni selects tensor-level kernel implementations through `OpsImplementationConfig` (`model.ops_implementation.*` in YAML) defined in `veomni/arguments/arguments_types.py`. Modeling classes construct instance-local `VeomniOp` handles (`veomni/ops/registry.py`) from `self.config.ops_config`; explicit selections fail clearly rather than falling back silently to `eager`.

## Quick Reference

| Op | Config field (`model.ops_implementation.*`) | Common values | Default |
|---|---|---|---|
| Attention | `attn_implementation` | `eager`, `sdpa`, `flash_attention_2`, `flash_attention_3`, `flash_attention_4`, `flex_attention`, `aiter`, `magi_attention`, `sage_attention`, `native-sparse` | `flash_attention_2` |
| RMSNorm | `rms_norm_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| RoPE | `rotary_pos_emb_implementation` | `eager`, `liger_kernel`, `torch_npu`, `triton` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU) |
| Vision RoPE | `rotary_pos_emb_vision_implementation` | `eager`, `liger_kernel`, `torch_npu` | `liger_kernel` (GPU/MLU), `torch_npu` (NPU), `eager` (fallback) |
| Gated MLP | `gated_mlp_implementation` | `eager`, `liger_kernel`, `qat`, `torchao`, `deepgemm` | `liger_kernel` (GPU/MLU), `eager` (NPU). Call kwargs (not config): `activation=...`, optional `swiglu_limit=...`, and `clamp_dtype="fp32"\|"input"` (`standard` only; DeepSeek-V4 keeps `fp32`, GLM-5 passes `input`; `qat`/`torchao` default to `input` and honor explicit `fp32`; `deepgemm` always clamps in model dtype and refuses `clamp_dtype!="input"` when `swiglu_limit` is set) |
| Dense projection | `linear_implementation` | `eager`, `qat`, `torchao`, `deepgemm` | `eager` |
| MoE experts | `moe_implementation` | `eager`, `fused_triton`, `fused_quack`, `qat`, `deepgemm`, `fused_npu`, `megamoe`, `fused_mlu` | `fused_triton` (GPU), `fused_npu` (NPU), `fused_mlu` (MLU) |
| Cross-entropy loss | `cross_entropy_loss_implementation` | `eager`, `liger_kernel`, `chunk_loss` | `liger_kernel` (GPU/MLU), `chunk_loss` (NPU) |
| Load-balancing loss | `load_balancing_loss_implementation` | `eager`, `triton` | `triton` (GPU), `eager` (NPU) |
| KV / indexer round | `kv_round_implementation` | `none`, `eager`, `triton` | `none` |
| Qwen4-Exp HC injection | `hc_inject_implementation` | `eager`, `triton` (Ascend) | `eager` |
| Gated RMSNorm | `rms_norm_gated_implementation` | `eager`, `fla`, `torch_npu`, [`triton`](gdn_gated_rmsnorm_triton.md) (Ascend) | `fla` (GPU) |
| Causal Conv1D | `causal_conv1d_implementation` | `eager`, `fla`, `triton` | `fla` (GPU) |
| Gated delta rule | `chunk_gated_delta_rule_implementation` | `eager`, `fla`, `flash_qla`, `triton`, `fla_npu` | `fla` (GPU) |
| Kimi K3 KDA / SituGLU | `chunk_kda_implementation`, `situ_and_mul_implementation` | `eager`, `ascendc` / `fla` / `triton` | `ascendc` / `triton` (NPU), `eager` (GPU) |
| DeepSeek-V4 DSA & mHC | `dsa_indexer_implementation`, `dsa_attention_implementation`, `mhc_implementation` | `eager`, `cudnn`, `flashmla_cudnn`, `tilelang`, `triton`, `cann` | `eager` |
| Qwen4-Exp QHC | `qhc_implementation` | `eager`, `triton`, `triton_tuned`, `ascendc` | `eager` |
| Qwen4-Exp QSA attention | `qsa_attention_implementation` | `eager`, `tilelang`, `torch_npu` | `eager` |
| Qwen4-Exp QSA indexer | `qsa_indexer_implementation` | `eager`, `cann` (Ascend NPU) | `eager` |
| MiniMax sparse attn | `minimax_sparse_attention_implementation` | `eager`, `torch_npu` | `torch_npu` (NPU), `eager` (other) |
| DiffusionGemma dLLM attn | `dllm_hole_attention_implementation`, `wide_varlen_attention_implementation` | `eager`, `triton` | `eager` |

> **Non-EP `fused_triton` weighted gather**: On NVIDIA CUDA, non-EP `fused_triton` (plus `swiglu_oai`, `qat`, `moe_experts_lora` `fused_triton`, and `gpt_oss` `fused_quack`) fuses post-FC2 routing-weight scaling into the top-k gather/scatter kernels. ROCm and MLU retain the unfused `moe_gather`/`moe_scatter` fallback (no non-NVIDIA Triton CI coverage). Direct callers of these MoE entry points must pass `routing_weights` as a 2-D `[B*S, topk]` tensor matching `selected_experts.shape` rather than a flat 1-D tensor.

## Qwen4-Exp gated residual mixing

Select one implementation with `model.ops_implementation.qhc_implementation`.
The default `eager` keeps the original module calls, including adapters.
Fused paths require plain bias-free linear projections with the same
dtype as the input. They support first-order gradients.

| Value | Ascend execution |
|---|---|
| `triton` | Original power-of-two tiles for FP16, BF16 and FP32 |
| `triton_tuned` | Exact-width normalization and split post-processing where possible, for BF16 and FP32 |
| `ascendc` | Fused CANN TextGatedResidual and TextGatedResidualGrad for BF16 and FP16 |

For BF16 training, use `--model.ops_implementation.qhc_implementation triton_tuned`
to enable both fusion and tuned tiling. Width 2560 uses five 512-column post
tiles. The tuned planner retries recognized unified buffer overflows with
smaller tiles and caches the resulting limit. Other errors propagate.
Different reduction orders can change floating-point rounding.

To use the AscendC pair, load the matching CANN environment before launching
training and pass `--model.ops_implementation.qhc_implementation ascendc`.
The registry looks for `cann_ops_transformer.ops.mhc.text_gated_residual`
first, then the corresponding `cann_ops_transformer_custom` module. Both
require matching forward and gradient ACLNN kernels. A toolkit with only
the older `ops.attention` API cannot run this backend.

Pass the raw normalization weight in the input dtype or FP32. The adapter
converts it to FP32 and CANN applies the unit offset. The final mixer
omits the gate projection. Residual injection after each sublayer still
uses `hc_inject_implementation` independently. Unsupported installations
raise an error. Select `triton_tuned` or `eager` explicitly to use another path.

## Qwen4-Exp QSA mask on Ascend

To fuse mask index preparation in the `torch_npu` attention backend, replace
the scalar `qsa_attention_implementation: torch_npu` with the mapping below.

```yaml
model:
  ops_implementation:
    qsa_attention_implementation:
      name: torch_npu
      kwargs:
        use_triton_mask: true
```

An explicit YAML boolean takes precedence over `VEOMNI_QSA_TRITON_MASK`.
Set it to `false` to force the native mask. With the scalar form or the
option omitted, only `VEOMNI_QSA_TRITON_MASK=1` enables the optimization.
The default is off. Enabling it requires Triton-Ascend. Indices with
noncontiguous rows use the native path. The backward pass reuses the forward
choice. This setting works independently of `qsa_indexer_implementation`.

## Qwen4-Exp residual injection

Set `--model.ops_implementation.hc_inject_implementation triton` to fuse
broadcast multiplication and residual addition after both attention and MLP.
This selection is independent of the input mixer. The default `eager` keeps
the original PyTorch expression.

The Ascend Triton kernel supports first-order gradients. All inputs must
have the same dtype. The row-wise kernel supports BF16 or FP32 with hidden
size up to 4096. On Ascend A3, BF16 and FP16 inputs with up to 16 streams
automatically use the tiled kernel, which also handles wider inputs.
Unsupported inputs raise an error.

For four streams of width 2560, A3 processes four rows and 512 columns per
forward tile. The backward kernel processes two rows at a time and writes
the gate gradients directly. If the hidden dimension spans several backward
tiles, a separate reduction sums FP32 partials. Both paths round products
before addition and avoid materializing the expanded update.

## Qwen4-Exp QSA indexer

Use `--model.ops_implementation.qsa_indexer_implementation cann` to select
LightningIndexerV2 on Ascend independently of `qsa_attention_implementation`.
It requires `cann_ops_transformer`, FP16 or BF16 queries and keys, head dimension
128, 1–64 query heads, one KV head, compression ratio 1, 4 or 128, and a budget
of 1–8192 compressed blocks. Unsupported configurations raise an error.
The default `eager` path scores in FP32. Floating-point accumulation and ties
can change the selected blocks near the top-k cutoff.

## DeepSeek-V4 Lightning Indexer Training

Set `model.model_config.dsa_indexer_loss: true` to train the Lightning Indexer.
Select `triton` for both DSA indexer and attention on AMD ROCm, or `tilelang`
for both on NVIDIA SM90+. Mixed backends are rejected. The objective requires
`ulysses_size: 1` and `cp_size: 1`.

## DeepSeek-V4 mHC on ROCm

Set `model.ops_implementation.mhc_implementation: triton` to use the ROCm
Triton backend for DeepSeek-V4 `pre`, `post`, and `head`. The kernels are adapted
from AMD Primus. The mix projection stays in FP32 `F.linear`, and the mix
coefficients stay in FP32. The backend supports `hc_mult` values 1, 2, 4, 8, and
16 and first-order gradients only. DeepSeek-V4.1 staggered mHC is not supported.
This setting is independent of the DSA indexer and attention implementations.

## Quantization-Aware Training & Low-Precision Kernels

- **Per-family QAT**: `linear`, `gated_mlp`, `moe_experts`, and `kv_round` are selected independently (`qat` uses TileLang on NVIDIA SM90+ and Triton on AMD ROCm `gfx942`/`gfx950` for `dtype=fp8`; `dtype=fp4` is NVIDIA SM90+ only). Example (`configs/text/deepseek_v4_qat.yaml`):
  ```yaml
  model:
    ops_implementation:
      linear_implementation: qat
      gated_mlp_implementation: qat
      moe_implementation: qat
      kv_round_implementation: triton
  ```
- **DeepGEMM FP8 MoE**: opt in with `moe_implementation: deepgemm` on NVIDIA SM90/SM100 (requires CUDA, SiLU activation, and one GPU per process; optional `fsdp_config.low_precision_all_gather: [fp8]` requires FSDP2, BF16 mixed precision, no CPU offload, and is incompatible with `torch.compile`).
- **Low-precision (`torchao`)**: install `--extra float8` and see [Low-Precision Training](low_precision_training.md). Note that optional extras (`float8`, `magi`) are excluded from default CI.

## HyperMulticore MegaMoE on Ascend

For standard BF16 SwiGLU experts on Ascend A3, select the optional backend
with this configuration fragment. The default NPU backend remains `fused_npu`.

```yaml
model:
  ops_implementation:
    moe_implementation: megamoe
  accelerator:
    ep_size: 2
```

Install a [HyperMulticore wheel](https://github.com/mindspore-ai/hyper-multicore/blob/master/docs/build.md)
matching Python, Torch, torch-npu and the target SoC. This backend requires
`MegaMoeExperts` with per-call `expert_weights` and `MegaMoeNumericsOptions`.
After activating CANN, run `source "$(command -v hyper_multicore_set_env.bash)"`
before starting Python on each host. Use a CANN installation whose `lib64`
directory meets SHMEM's ownership and permission requirements.

EP size must exceed one and divide the global expert count. Each token needs
distinct global expert IDs. By default, MegaMoE uses the router's expert choices.
It weights outputs after FC2 and owns dispatch and combine. It accepts unclipped
SiLU and EP-local BF16 weights in [expert, out, in] order. Merged gate/up
weights avoid a concatenation. FSDP2 retains parameter ownership. Compatible
serial layers reuse one executor per EP group and geometry. Custom training
loops should call `close_megamoe_executors()` from
`veomni.ops.kernels.moe_experts.standard.megamoe` on every rank after the last
backward and before process group teardown. The built-in trainers do this.

For performance experiments only, set `VEOMNI_MOE_FORCE_BALANCE=1` on all
ranks before launch. As with `fused_npu`, this replaces the router's expert IDs
with an equal number of assignments per expert. It preserves the original top-k
weights and their gradients, pads with zero-weight tokens if needed, and trims
the output to its original shape. Leave the variable unset or set it to `0`
for training and accuracy comparisons.

## Attention Adapter Contract

FlashAttention (`flash_attention_2`/`3`/`4`), `flex_attention`, and `magi_attention` share VeOmni's packed-sequence and Ulysses SP transport adapters (`veomni/ops/kernels/attention/`):

- **MagiAttention (`attn_implementation: magi_attention`, SM100+ `--extra magi`)**: for packed sequences, construct `MagiAttentionMask` via `MagiAttentionMask.from_cu_seqlens` or `MagiAttentionMask.from_ranges` (`veomni/ops/kernels/attention/mask/magi.py`; `magi_attention_mask_builder` builds a single unpacked range and does not preserve packed boundaries). The forward adapter validates packed Q/K range endpoints after sequence exchange and restores FFA's `[sequence, heads]` LSE tensor to `[batch, heads, local_sequence]`. Context parallel (`cp_size > 1`) is outside the current adapter contract.
- **FlexAttention (`attn_implementation: flex_attention`)**: models construct a native `BlockMask` (head-broadcast `BlockMask.shape[1] == 1` required under Ulysses SP); the adapter slices 1D `s_aux` tensors to rank-local query heads and restores LSE layout.
- **Ulysses SP transport**: exchanges local-sequence/global-head Q/K/V to full-sequence/local-head tensors before kernel execution and reverses the layout afterward; pass `skip_ulysses=True` for submodules that execute independently of the active Ulysses group.
- **Qwen-Image masked joint attention**: on FlashAttention rows (`flash_attention_2`/`3`/`4`, `veomni_flash_attention_*`), masked joint attention packs kept tokens into one varlen call without attending to padding and requires an exact 2-D `(batch_size, joint_len)` boolean or binary-integer keep-mask; select `sdpa` / `veomni_sdpa` for 4-D query-specific masks.

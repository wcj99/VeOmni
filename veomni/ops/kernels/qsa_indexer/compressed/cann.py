# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""CANN LightningIndexerV2 selection for compressed QSA blocks.

Adapted from VeOmni 79cc04d8 (songke029/MindSpeed-MM_3047, qwen38_1,
mindspeed_mm/fsdp/ops/qsa/ascendc/qsa_indexer.py). Projections, RoPE, packed
metadata, communication and causal tails are shared with the eager path.
"""

from functools import lru_cache

import torch
import torch.nn.functional as F


def _validate_cann(q, top_k, compress_ratio):
    heads, dim = q.shape[-2:]
    if q.device.type != "npu" or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("CANN QSA indexer requires NPU float16/bfloat16 q/k.")
    if dim != 128 or not 1 <= heads <= 64 or compress_ratio not in (1, 4, 128) or not 1 <= top_k <= 8192:
        raise ValueError("CANN QSA requires D=128, 1<=H<=64, ratio in {1,4,128}, and 1<=top_k<=8192.")


def _validate_segment(q, k, *, top_k, compress_ratio, query_offset):
    """Validate one causal segment per batch row, with preprocessed compressed keys."""
    if q.ndim != 4 or k.ndim != 3 or q.shape[0] != k.shape[0] or q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA indexer expects q=[B,Q,H,D] and k=[B,K,D].")
    if q.device != k.device or q.dtype != k.dtype or not q.is_floating_point():
        raise ValueError("QSA q/k must have the same floating dtype and device.")
    if min(q.shape[0], q.shape[2], q.shape[3], top_k, compress_ratio) <= 0 or query_offset < 0:
        raise ValueError("QSA requires positive batch/heads/dim/top_k/compress_ratio and query_offset >= 0.")
    if k.shape[1] < (query_offset + q.shape[1]) // compress_ratio:
        raise ValueError("QSA compressed keys do not cover all complete blocks through the last query.")


def _dense_prefix(q, *, top_k, compress_ratio, query_offset):
    """Return deterministic block IDs for rows that can see at most top_k blocks."""
    rows = min(q.shape[1], max(0, (top_k + 1) * compress_ratio - 1 - query_offset))
    ids = torch.arange(top_k, dtype=torch.int32, device=q.device)
    counts = (query_offset + torch.arange(rows, device=q.device) + 1) // compress_ratio
    result = ids.view(1, 1, -1).expand(q.shape[0], rows, -1)
    return result.masked_fill(ids.view(1, 1, -1) >= counts.view(1, -1, 1), -1)


def _ops():
    from cann_ops_transformer import ops

    return ops


@lru_cache(maxsize=8)
def _metadata(batch, rows, blocks, heads, dim, top_k, ratio, remainder, device):
    residual = torch.full((batch,), remainder, dtype=torch.int32, device=device)
    metadata = _ops().lightning_indexer_metadata(
        heads,
        1,
        dim,
        top_k,
        cmp_residual_k=residual,
        batch_size=batch,
        max_seqlen_q=rows,
        max_seqlen_k=blocks,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=ratio,
    )
    return metadata, residual


@torch.no_grad()
def qsa_indexer(q, k, *, top_k, compress_ratio, query_offset=0):
    """Return int32 [B,Q,top_k] causal block IDs using LightningIndexerV2.

    Heads below 32 (including Qwen4-Exp's four heads) are zero-padded to 32;
    heads between 33 and 64 are padded to 64. Zero heads do not change the
    sum of ReLU scores. Unsupported inputs raise without an eager fallback.
    """
    _validate_segment(q, k, top_k=top_k, compress_ratio=compress_ratio, query_offset=query_offset)
    batch, rows, heads, dim = q.shape
    _validate_cann(q, top_k, compress_ratio)
    prefix = _dense_prefix(q, top_k=top_k, compress_ratio=compress_ratio, query_offset=query_offset)
    dense_rows = prefix.shape[1]
    if dense_rows == rows:
        return prefix.contiguous()

    # Right-down causality aligns Q to the *end* of the pre-compression keys.
    # Crop future blocks for non-final SP ranks before building the metadata.
    key_end = query_offset + rows
    blocks = key_end // compress_ratio
    kernel_heads = 32 if heads <= 32 else 64
    query = F.pad(q[:, dense_rows:], (0, 0, 0, kernel_heads - heads)).contiguous()
    # CANN checks strides even on singleton axes; contiguous() alone can
    # retain a larger batch stride on a B=1 sliced view.
    keys = k[:, :blocks].clone(memory_format=torch.contiguous_format).unsqueeze(2)
    weights = torch.full((batch, rows - dense_rows, kernel_heads), dim**-0.5, dtype=torch.float32, device=q.device)
    metadata, residual = _metadata(
        batch, rows - dense_rows, blocks, kernel_heads, dim, top_k, compress_ratio, key_end % compress_ratio, q.device
    )
    ids, _ = _ops().lightning_indexer(
        query,
        keys,
        weights,
        top_k,
        cmp_residual_k=residual,
        metadata=metadata,
        layout_q="BSND",
        layout_k="BSND",
        mask_mode=3,
        cmp_ratio=compress_ratio,
        return_value=0,
    )
    return torch.cat((prefix, ids.squeeze(2).to(torch.int32)), dim=1).contiguous()


@torch.no_grad()
def wrapper(q, pooled_keys, query_positions, *, metadata, top_k, compress_ratio):
    """Return int32 token positions for complete blocks, with -1 for unused slots.

    Use host query offsets instead of reading query_positions back from the NPU.
    Each call sees one packed sample and keys in that sample's original order.
    """
    del query_positions
    _validate_cann(q, top_k, compress_ratio)
    selected = torch.full((*q.shape[:2], top_k * compress_ratio), -1, dtype=torch.int32, device=q.device)
    offsets = torch.arange(compress_ratio, dtype=torch.int32, device=q.device)
    for segment in metadata.local_segments:
        if not segment.key_ranges:
            continue
        parts = [pooled_keys[:, start:end] for start, end in segment.key_ranges]
        keys = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        ids = qsa_indexer(
            q[segment.batch : segment.batch + 1, segment.begin : segment.end],
            keys,
            top_k=top_k,
            compress_ratio=compress_ratio,
            query_offset=segment.query_offset,
        )[0]
        # Blocks start at the packed sample's first token, including when a
        # block straddles an SP boundary. The model guards int32 position range.
        starts = ids * compress_ratio + segment.start
        tokens = starts[..., None] + offsets
        tokens.masked_fill_(ids[..., None] < 0, -1)
        selected[segment.batch, segment.begin : segment.end] = tokens.flatten(-2)
    return selected

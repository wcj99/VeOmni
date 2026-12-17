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


"""Chunked PyTorch scoring for gathered QSA blocks."""

import torch

from ..standard import eager as score_topk


def wrapper(q, pooled_keys, query_positions, *, metadata, top_k, compress_ratio):
    """Return int32 token positions for complete blocks, with -1 for unused slots.

    Score queries [B, L, H, D] against gathered keys [1, N, D]. Bound the
    temporary score matrix by chunking local queries, as in the original model.
    """
    batch_size, local_seq_len, heads, dim = q.shape
    block_segment_ids = metadata.block_segment_ids
    block_starts = metadata.block_starts
    local_segment_ids = metadata.local_segment_ids
    if block_starts.numel():
        top_count = min(top_k, block_starts.numel())
        block_offsets = torch.arange(compress_ratio, dtype=torch.int32, device=q.device)
        elements_per_query = max(1, batch_size * block_starts.numel() * heads)
        query_chunk_size = max(1, min(local_seq_len, 16 * 1024 * 1024 // elements_per_query))
        selected_chunks = []
        for query_start in range(0, local_seq_len, query_chunk_size):
            query_end = min(query_start + query_chunk_size, local_seq_len)
            scores = torch.einsum(
                "blhd,nd->blnh",
                q[:, query_start:query_end].float(),
                pooled_keys[0].float(),
            )
            scores = torch.relu(scores).sum(dim=-1) / dim**0.5
            visible = (block_segment_ids[None, None] == local_segment_ids[:, query_start:query_end, None]) & (
                block_starts[None, None] + compress_ratio - 1 <= query_positions[None, query_start:query_end, None]
            )
            top_blocks, top_valid = score_topk.wrapper(scores, visible, top_count)
            selected_starts = block_starts[top_blocks].to(torch.int32)
            selected_chunk = selected_starts[..., None] + block_offsets
            selected_chunks.append(selected_chunk.masked_fill(~top_valid[..., None], -1).flatten(-2))
        selected_local = torch.cat(selected_chunks, dim=1)
    else:
        selected_local = torch.empty(
            batch_size,
            local_seq_len,
            0,
            dtype=torch.int32,
            device=q.device,
        )
    return selected_local

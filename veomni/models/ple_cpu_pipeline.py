# Copyright 2026 Bytedance Ltd. and/or its affiliates
# Copyright 2026 Huawei Technologies Co., Ltd.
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

"""MM-style split row fetching, adapted to VeOmni's persistent 2D PLE mesh.

Reference: MindSpeed-MM 667e008, fsdp/distributed/vocab_parallel. Each model
owns its transfer stream; each forward owns its pending lookups. CPU parameters
and checkpoint names remain those of the existing VeOmni parallel plan.
"""

from dataclasses import dataclass

import torch
import torch.distributed as dist

from ..distributed.moe.comm import all_to_all
from ..distributed.parallel_state import get_parallel_state
from ..utils import logging
from ..utils.device import create_event, create_stream, get_current_stream, switch_to_specified_stream


logger = logging.get_logger(__name__)


def host_staging(shape, dtype, *, pin_memory=True, purpose):
    """Fall back to pageable staging when host pinning fails, as in MM Host VP."""
    if not pin_memory:
        return torch.empty(shape, dtype=dtype, device="cpu")
    try:
        return torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
    except Exception as exc:
        logger.warning(
            "PLE pinned %s allocation failed (%s); falling back to pageable memory and synchronous copy", purpose, exc
        )
    return torch.empty(shape, dtype=dtype, device="cpu")


class PLETransfers:
    """Keep asynchronous copy sources alive until their completion events."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.stream = None
        self.pending = []

    def copy(self, source, destination, asynchronous):
        if (source.device.type == "cpu" and not source.is_pinned()) or (
            destination.device.type == "cpu" and not destination.is_pinned()
        ):
            asynchronous = False
        if not asynchronous or not self.enabled or source.device == destination.device:
            destination.copy_(source)
            return None
        if self.stream is None:
            self.stream = create_stream()
        self.pending = [(event, tensor) for event, tensor in self.pending if not event.query()]
        ready = create_event()
        ready.record()
        with switch_to_specified_stream(self.stream):
            self.stream.wait_event(ready)
            destination.copy_(source, non_blocking=True)
            done = create_event()
            done.record()
        self.pending.append((done, source))
        return done

    def synchronize(self):
        if self.pending:
            self.pending[-1][0].synchronize()
            self.pending.clear()


class PLERowGrad:
    """Defer merging microbatch row gradients until clipping or optimization."""

    def __init__(self, params, transfers, options):
        self.params = params
        self.rows_per_table = params[0].to_local().shape[0]
        self.shape = (self.rows_per_table * len(params), params[0].to_local().shape[1])
        self.transfers = transfers
        self.options = options
        self.parts = []

    def add(self, rows, values):
        rows, values = rows.detach(), values.detach()
        if self.options.device_merge:
            self.parts.append((rows, values))
            return
        if self.options.device_sort and rows.numel() > 1:
            order = torch.argsort(rows.to(torch.int32))
            rows, values = rows[order], values[order]
        self.parts.append(self._to_host(rows, values))

    def _to_host(self, rows, values):
        if values.device.type == "cpu":
            return rows.cpu(), values.float()
        host_rows = host_staging(rows.shape, torch.int64, purpose="gradient indices")
        host_values = host_staging(values.shape, values.dtype, purpose="gradient values")
        self.transfers.copy(rows, host_rows, self.options.async_transfer)
        self.transfers.copy(values, host_values, self.options.async_transfer)
        return host_rows, host_values

    def finalize(self):
        if not self.parts:
            return
        if self.options.device_merge:
            rows = self.parts[0][0] if len(self.parts) == 1 else torch.cat([p[0] for p in self.parts])
            values = (self.parts[0][1] if len(self.parts) == 1 else torch.cat([p[1] for p in self.parts])).float()
            if self.shape[0] <= torch.iinfo(torch.int32).max:
                rows = rows.to(torch.int32)
            unique, inverse = torch.unique(rows, sorted=True, return_inverse=True)
            merged = values.new_zeros((unique.numel(), values.shape[1]))
            merged.index_add_(0, inverse, values)
            rows, values = self._to_host(unique, merged)
            self.transfers.synchronize()
            grad = torch.sparse_coo_tensor(rows.unsqueeze(0), values.float(), self.shape, is_coalesced=True)
        else:
            self.transfers.synchronize()
            rows = self.parts[0][0] if len(self.parts) == 1 else torch.cat([p[0] for p in self.parts])
            values = (self.parts[0][1] if len(self.parts) == 1 else torch.cat([p[1] for p in self.parts])).float()
            ordered = rows.numel() <= 1 or bool((rows[1:] > rows[:-1]).all())
            grad = torch.sparse_coo_tensor(rows.unsqueeze(0), values, self.shape, is_coalesced=ordered).coalesce()
        self.parts.clear()
        # The sorted combined IDs make every table one contiguous interval.
        # Split only once per step; keep checkpoint/optimizer state table-native.
        rows, values = grad.indices()[0], grad.values()
        boundaries = torch.arange(len(self.params) + 1, dtype=torch.long) * self.rows_per_table
        offsets = torch.searchsorted(rows, boundaries).tolist()
        for index, param in enumerate(self.params):
            start, end = offsets[index : index + 2]
            if start == end or not param.requires_grad:
                continue
            part = torch.sparse_coo_tensor(
                (rows[start:end] - index * self.rows_per_table).unsqueeze(0),
                values[start:end],
                param.to_local().shape,
                is_coalesced=True,
            )
            previous = param._ple_sparse_grad
            param._ple_sparse_grad = part if previous is None else (previous + part).coalesce()

    def clear(self):
        # zero_grad may discard an unfinished backward, so drain before dropping buffers.
        self.transfers.synchronize()
        self.parts.clear()


class _ExpandRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, inverse):
        ctx.save_for_backward(inverse)
        ctx.num_unique = rows.shape[0]
        return rows.index_select(0, inverse)

    @staticmethod
    def backward(ctx, grad):
        (inverse,) = ctx.saved_tensors
        merged = torch.zeros((ctx.num_unique, grad.shape[1]), dtype=torch.float32, device=grad.device)
        merged.index_add_(0, inverse, grad.float())
        return merged.to(grad.dtype), None


class _ScaleGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, factor):
        ctx.factor = factor
        return rows

    @staticmethod
    def backward(ctx, grad):
        return grad / ctx.factor, None


class _FetchRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, requests, module, dtype, ready):
        weight = module._ple_host_weight
        indices = requests[:, 0] * module._ple_group_grad.rows_per_table + requests[:, 1]
        host_indices = indices.cpu()
        output = host_staging(
            (requests.shape[0], weight.shape[1]),
            dtype=weight.dtype,
            pin_memory=requests.device.type != "cpu",
            purpose="lookup output",
        )
        torch.index_select(weight, 0, host_indices, out=output)
        ctx.accumulator = module._ple_group_grad
        ctx.save_for_backward(indices)
        result = torch.empty(output.shape, dtype=weight.dtype, device=requests.device)
        ready.append(module._ple_transfers.copy(output, result, module._ple_options.async_transfer))
        return result

    @staticmethod
    def backward(ctx, grad):
        (indices,) = ctx.saved_tensors
        if indices.numel():
            ctx.accumulator.add(indices, grad)
        return None, None, None, None, None


@dataclass
class PendingPLELookup:
    rows: torch.Tensor
    ready: object
    group: object
    send_counts: list
    recv_counts: list
    order_inverse: torch.Tensor
    dedup_inverse: torch.Tensor | None
    unique_count: int
    column_size: int
    gradient_divisor: float
    output_dtype: object = None
    shape: tuple | None = None

    def finish(self):
        if self.ready is not None:
            get_current_stream().wait_event(self.ready)
        rows = self.rows.to(self.output_dtype) if self.output_dtype is not None else self.rows
        result = all_to_all(self.group, rows, self.send_counts, self.recv_counts)
        result = result[self.order_inverse]
        result = _ScaleGradient.apply(result, self.gradient_divisor)
        result = result.reshape(self.unique_count, self.column_size * self.rows.shape[1])
        if self.dedup_inverse is not None:
            result = _ExpandRows.apply(result, self.dedup_inverse)
        if self.shape is not None:
            result = result.view(*self.shape, -1).flatten(-2)
        return result


def prepare_lookup(module, shard_ids, row_ids, dtype):
    """Prepare one 2D lookup and finish it before entering the decoder checkpoint."""
    ps = get_parallel_state()
    ple_size = ps.extra_parallel_sizes["ple"]
    mesh = ps.extra_parallel_fsdp_device_mesh["ple"]
    column_size = mesh.size(0)
    group = ps.extra_parallel_flat_group("ple")
    group_size = ple_size * column_size
    local_rows = module.padded_rows_per_shard // ple_size
    first = module.ngram_embedding["shard_0"].weight.to_local()
    if tuple(first.shape) != (local_rows, module.ngram_embedding["shard_0"].embedding_dim // column_size):
        raise RuntimeError("Host PLE lookup requires the persistent 2D row/column shard layout")
    inverse = None
    if module._ple_options.dedup:
        keys = shard_ids * module.padded_rows_per_shard + row_ids
        if len(module.ngram_embedding) * module.padded_rows_per_shard <= torch.iinfo(torch.int32).max:
            keys = keys.to(torch.int32)
        keys, inverse = torch.unique(keys, sorted=True, return_inverse=True)
        keys = keys.long()
        shard_ids = torch.div(keys, module.padded_rows_per_shard, rounding_mode="floor")
        row_ids = keys.remainder(module.padded_rows_per_shard)
    unique_count = row_ids.numel()
    owners = torch.div(row_ids, local_rows, rounding_mode="floor")
    local_ids = row_ids.remainder(local_rows)
    columns = torch.arange(column_size, device=row_ids.device).repeat(unique_count)
    rank_table = row_ids.new_tensor(ps.extra_parallel_2d_rank_table("ple"))
    destinations = rank_table[columns, owners.repeat_interleave(column_size)]
    # NPU integer argsort uses AI CPU; small owner IDs are exactly representable in FP32.
    order = torch.argsort(destinations.float() if row_ids.device.type == "npu" else destinations)
    send = torch.bincount(destinations, minlength=group_size).long()
    receive = torch.empty_like(send)
    dist.all_to_all_single(receive, send, group=group)
    send_counts, recv_counts = send.tolist(), receive.tolist()
    requests = torch.stack(
        (shard_ids.repeat_interleave(column_size)[order], local_ids.repeat_interleave(column_size)[order]), dim=1
    )
    received = requests.new_empty((sum(recv_counts), 2))
    dist.all_to_all_single(received, requests, recv_counts, send_counts, group=group)
    ready = []
    sink = torch.empty((), device=row_ids.device, requires_grad=any(p.requires_grad for p in module.parameters()))
    rows = _FetchRows.apply(sink, received, module, dtype or first.dtype, ready)
    order_inverse = torch.empty_like(order)
    order_inverse[order] = torch.arange(order.numel(), device=order.device)
    return PendingPLELookup(
        rows,
        ready[0],
        group,
        send_counts,
        recv_counts,
        order_inverse,
        inverse,
        unique_count,
        column_size,
        float(ps.extra_parallel_gradient_divide_factor("ple")),
        dtype,
    )

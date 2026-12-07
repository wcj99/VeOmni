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

"""Host PLE lookup and row gradients, following MindSpeed-MM Host VP.

VeOmni retains its checkpoint-native tables and persistent 2D routing.
"""

import math

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor

from .frozen_ple import is_ple_table


def validate_ple_cpu_offload(model, enabled, *, fsdp_mode, ple_size, fsdp_offload, compile_enabled):
    if not isinstance(enabled, bool):
        raise ValueError("ple_cpu_offload must be a boolean")
    if not enabled:
        return
    if getattr(model.config, "model_type", None) != "qwen4_exp":
        raise ValueError("ple_cpu_offload currently supports qwen4_exp")
    if fsdp_mode != "fsdp2" or ple_size <= 1:
        raise ValueError("ple_cpu_offload requires FSDP2 and extra_parallel_sizes.ple > 1")
    if fsdp_offload:
        raise ValueError("Use ple_cpu_offload with fsdp_config.offload=false")
    if compile_enabled:
        raise ValueError("ple_cpu_offload currently requires torch_compile.enable=false")
    if not any(is_ple_table(name) for name, _ in model.named_parameters()):
        raise ValueError("ple_cpu_offload requested but no PLE tables were found")


def host_ple_meshes(model, meshes):
    """Use CPU state I/O, keeping accelerator groups for request routing."""
    if not getattr(model, "_ple_cpu_offload", False):
        return meshes
    mesh = meshes["ple"]
    result = dict(meshes)
    # Explicit Gloo avoids inheriting the accelerator-only default process group.
    result["ple"] = DeviceMesh(
        "cpu",
        mesh.mesh,
        mesh_dim_names=mesh.mesh_dim_names,
        backend_override=tuple(("gloo", None) for _ in range(mesh.ndim)),
    )
    return result


def materialize_host_tables(model, device):
    """Allocate host shards directly without staging the table on device."""
    entries = []
    for name, param in list(model.named_parameters()):
        if is_ple_table(name):
            parent_name, leaf = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            entries.append((parent, leaf, param))
            del parent._parameters[leaf]
    try:
        model.to_empty(device=device)
    finally:
        for parent, leaf, param in entries:
            parent.register_parameter(leaf, param)
    for parent, leaf, param in entries:
        if not isinstance(param, DTensor) or param.device_mesh.device_type != "cpu":
            raise RuntimeError("Host PLE requires a CPU DTensor mesh before materialization")
        local = torch.empty(param.to_local().shape, dtype=param.dtype, device="cpu")
        replacement = torch.nn.Parameter(
            DTensor.from_local(
                local, param.device_mesh, param.placements, run_check=False, shape=param.shape, stride=param.stride()
            ),
            requires_grad=param.requires_grad,
        )
        replacement.spec_info = param.spec_info
        parent.register_parameter(leaf, replacement)


def prepare_host_tables(model):
    """Pin actual parameter storage after all loading/dtype conversions."""
    from ..utils.device import get_device_type
    from .ple_cpu_pipeline import PLERowGrad, PLETransfers

    options = model._ple_options
    transfers = PLETransfers(options.async_transfer and get_device_type() != "cpu")
    model._ple_transfers = transfers

    params = []
    for name, param in model.named_parameters():
        if not is_ple_table(name):
            continue
        local = param.to_local().detach()
        if local.device.type != "cpu":
            raise RuntimeError(f"Host PLE table {name} is on {local.device}")
        if param.requires_grad and param.dtype != torch.float32:
            raise ValueError("Trainable host PLE tables require float32 master weights")
        if not any(vars(options).values()) and get_device_type() != "cpu" and not local.is_pinned():
            param._local_tensor = local.pin_memory()
        param._ple_cpu_offload = True
        param._ple_sparse_grad = None
        params.append(param)
    model._ple_cpu_params = params
    model._persistent_extra_parallel_param_ids = {
        id(p)
        for p in model.parameters()
        if getattr(getattr(p, "spec_info", None), "persistent_fsdp_shard_dim", None) is not None
    }
    for module in model.modules():
        if type(module).__name__ == "Qwen4ExpTextModel":
            module._ple_prefetch_enabled = options.prefetch
        if type(module).__name__ == "Qwen4ExpTextNGramEmbedding":
            module._ple_cpu_offload = True
            module._ple_options = options
            module._ple_transfers = transfers
            tables = tuple(embedding.weight for embedding in module.ngram_embedding.values())
            module._ple_group_grad = PLERowGrad(tables, transfers, options)
            if any(vars(options).values()):
                rows, columns = tables[0].to_local().shape
                combined = torch.empty(
                    (rows * len(tables), columns),
                    dtype=tables[0].dtype,
                    device="cpu",
                    pin_memory=get_device_type() != "cpu",
                )
                for index, param in enumerate(tables):
                    view = combined[index * rows : (index + 1) * rows]
                    view.copy_(param.to_local().detach())
                    param._local_tensor = view
                # Plain storage alias: parameters retain their names, shapes and DTensor placements.
                module._ple_host_weight = combined
            for param in tables:
                param._ple_row_grad = module._ple_group_grad


class _HostLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sink, shard_ids, row_ids, tables, output_dtype):
        from .ple_cpu_pipeline import host_staging

        shards = shard_ids.cpu()
        rows = row_ids.cpu()
        first = tables[0].to_local().detach()
        output = host_staging(
            (rows.numel(), first.shape[1]),
            dtype=output_dtype,
            pin_memory=shard_ids.device.type != "cpu",
            purpose="lookup output",
        )
        selections = []
        for index, param in enumerate(tables):
            positions = torch.where(shards == index)[0]
            local_rows = rows[positions]
            unique, inverse = torch.unique(local_rows, return_inverse=True)
            values = param.to_local().detach().index_select(0, unique)
            output.index_copy_(0, positions, values[inverse].to(output_dtype))
            selections.append((positions, local_rows))
        ctx.tables = tables
        ctx.selections = selections
        return output.to(shard_ids.device, non_blocking=output.is_pinned())

    @staticmethod
    def backward(ctx, grad_output):
        grad = grad_output.to("cpu")
        for param, (positions, rows) in zip(ctx.tables, ctx.selections):
            if not param.requires_grad or rows.numel() == 0:
                continue
            sparse = torch.sparse_coo_tensor(
                rows.unsqueeze(0),
                grad[positions].to(param.dtype),
                size=param.to_local().shape,
                device="cpu",
            ).coalesce()
            previous = param._ple_sparse_grad
            param._ple_sparse_grad = sparse if previous is None else (previous + sparse).coalesce()
        return None, None, None, None, None


def host_lookup(module, shard_ids, row_ids, output_dtype):
    tables = tuple(embedding.weight for embedding in module.ngram_embedding.values())
    sink = torch.empty((), device=shard_ids.device, requires_grad=any(p.requires_grad for p in tables))
    return _HostLookup.apply(sink, shard_ids, row_ids, tables, output_dtype or tables[0].dtype)


def host_grad_stat(model, norm_type, device, group):
    """Reduce sparse values on every rank, including ranks without touched rows."""
    value = torch.zeros((), dtype=torch.float32)
    model._ple_transfers.synchronize()
    for param in model._ple_cpu_params:
        param._ple_row_grad.finalize()
        grad = param._ple_sparse_grad
        if grad is None or grad._nnz() == 0:
            continue
        values = grad.values()
        if math.isinf(norm_type):
            value = torch.maximum(value, values.abs().max().float())
        else:
            value += torch.linalg.vector_norm(values, ord=norm_type, dtype=torch.float32).pow(norm_type)
    value = value.to(device)
    dist.all_reduce(value, op=dist.ReduceOp.MAX if math.isinf(norm_type) else dist.ReduceOp.SUM, group=group)
    return value


def clip_host_grads(model, max_norm, total_norm):
    coefficient = (max_norm / (total_norm.detach().cpu() + 1e-6)).clamp(max=1.0)
    for param in model._ple_cpu_params:
        if param._ple_sparse_grad is not None:
            param._ple_sparse_grad.values().mul_(coefficient)

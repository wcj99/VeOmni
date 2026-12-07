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

"""CPU SparseAdam for persistent PLE table shards and their row-gradient ledger."""

import torch
from torch.distributed.tensor import DTensor
from torch.optim import _functional
from torch.optim.optimizer import Optimizer


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


class CpuSparseAdam(Optimizer):
    """Update only rows in ``parameter._ple_sparse_grad`` on the host.

    Weights and dense moments remain CPU FP32. Moments retain the parameter's
    DTensor metadata so the existing DCP path saves their global row/column
    layout. The ledger is a CPU COO tensor with one sparse (row) dimension.
    It already contains the distributed gradient scaling and clipping.

    Like torch.optim.SparseAdam and MindSpeed-MM's host optimizer, this uses
    masked moment updates without weight decay. Every optimizer step advances
    every table clock, including shards with no selected rows. This keeps the
    scalar step identical across ranks for DCP and global-step bias correction.
    Empty shards retain their parameter values and moments.
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.95), eps=1e-8):
        if lr < 0 or eps < 0 or any(beta < 0 or beta >= 1 for beta in betas):
            raise ValueError("CpuSparseAdam requires lr/eps >= 0 and betas in [0, 1).")
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=0.0))
        # DCP must see all moment buffers before loading, including on ranks
        # with no selected rows. Initializing here avoids DCP's synthetic step.
        for group in self.param_groups:
            if group["weight_decay"] != 0:
                raise ValueError("CpuSparseAdam does not support weight decay.")
            for param in group["params"]:
                local = _local(param)
                if local.device.type != "cpu" or local.dtype != torch.float32 or local.ndim != 2:
                    raise ValueError("CpuSparseAdam requires two-dimensional CPU FP32 parameters.")
                state = self.state[param]
                state["step"] = torch.tensor(0.0, device="cpu")
                state["exp_avg"] = torch.zeros_like(param)
                state["exp_avg_sq"] = torch.zeros_like(param)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for param in group["params"]:
                state = self.state[param]
                ledger = getattr(param, "_ple_row_grad", None)
                if ledger is not None:
                    ledger.finalize()
                state["step"].add_(1)
                grad = getattr(param, "_ple_sparse_grad", None)
                if grad is None:
                    continue
                local = _local(param)
                if grad.layout != torch.sparse_coo or grad.sparse_dim() != 1:
                    raise RuntimeError("PLE gradient ledger must be row-sparse COO.")
                if grad.device.type != "cpu" or grad.shape != local.shape:
                    raise RuntimeError("PLE gradient ledger must match the local CPU table shard.")
                _functional.sparse_adam(
                    [local],
                    [grad.coalesce()],
                    [_local(state["exp_avg"])],
                    [_local(state["exp_avg_sq"])],
                    [int(state["step"].item())],
                    eps=group["eps"],
                    beta1=beta1,
                    beta2=beta2,
                    lr=group["lr"],
                    maximize=False,
                )
        return loss

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Flattened DCP state may omit options other than lr. Preserve the
        # configured defaults instead of failing on the next optimizer step.
        for group in self.param_groups:
            for name, value in self.defaults.items():
                group.setdefault(name, value)
            if group["weight_decay"] != 0:
                raise ValueError("CpuSparseAdam cannot restore a checkpoint with weight decay.")
            for param in group["params"]:
                state = self.state[param]
                state["step"] = torch.as_tensor(state.get("step", 0), dtype=torch.float32, device="cpu")
                for name in ("exp_avg", "exp_avg_sq"):
                    if name not in state:
                        state[name] = torch.zeros_like(param)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for group in self.param_groups:
            for param in group["params"]:
                ledger = getattr(param, "_ple_row_grad", None)
                if ledger is not None:
                    ledger.clear()
                param._ple_sparse_grad = None

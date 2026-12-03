# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

"""Lossless, CPU-offloaded replay of selected attention cores inside checkpoints.

Each checkpoint invocation owns its tape. Only raw forward results are cached;
QKV and normalization are reconstructed by the surrounding autograd Function.
"""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from functools import wraps

import torch

from ..distributed.async_offload import PinnedBufferPool
from .device import create_event, create_stream, get_current_stream, switch_to_specified_stream


_active_replay: ContextVar = ContextVar("veomni_core_replay", default=None)


class _HostTensor:
    def __init__(self, tensor, owner):
        self.owner = owner
        self.device = tensor.device
        self.host, self.pool_key = owner.pool.acquire(tensor)
        self.source = tensor.detach()
        self.restored = None
        self.d2h_event = None
        self.h2d_event = None
        if self.device.type == "cpu":
            self.host.copy_(self.source)
            self.source = None
            return
        owner.ensure_streams()
        ready = create_event()
        ready.record()
        with switch_to_specified_stream(owner.d2h_stream):
            owner.d2h_stream.wait_event(ready)
            self.host.copy_(self.source, non_blocking=True)
            self.d2h_event = create_event()
            self.d2h_event.record()
            self.host._last_swap_event = self.d2h_event

    def finish_offload(self):
        # Keep a private source reference until the copy finishes. In particular,
        # never resize or rebind the original output still used by norm/projection.
        if self.source is not None:
            self.d2h_event.synchronize()
            self.source = None

    def prefetch(self):
        if self.restored is not None:
            return
        if self.device.type == "cpu":
            self.restored = self.host.clone()
            return
        # Allocate on the compute stream so its allocator lifetime includes the
        # subsequent backward consumers, then order the copy on the H2D stream.
        self.restored = torch.empty_strided(
            self.host.shape, self.host.stride(), dtype=self.host.dtype, device=self.device
        )
        ready = create_event()
        ready.record()
        with switch_to_specified_stream(self.owner.h2d_stream):
            self.owner.h2d_stream.wait_event(ready)
            self.owner.h2d_stream.wait_event(self.d2h_event)
            self.restored.copy_(self.host, non_blocking=True)
            self.h2d_event = create_event()
            self.h2d_event.record()
            self.host._last_swap_event = self.h2d_event

    def take(self):
        self.prefetch()
        if self.h2d_event is not None:
            get_current_stream().wait_event(self.h2d_event)
        result, self.restored = self.restored, None
        return result

    def discard_prefetch(self):
        if self.restored is not None:
            if self.h2d_event is not None:
                self.h2d_event.synchronize()
            self.restored = None

    def __del__(self):
        try:
            self.finish_offload()
            self.discard_prefetch()
            self.owner.pool.release(self.host, self.pool_key)
        except Exception:
            # Device shutdown may precede collection of an abandoned graph.
            pass


class _Tape:
    def __init__(self, owner, kinds):
        self.kinds = kinds
        self.owner = owner
        self.entries = []
        self.cursor = 0

    def prefetch(self):
        if self.entries:
            for value in self.entries[0][1]:
                if value is not None:
                    value.prefetch()

    def run(self, function, args, kwargs, recomputing):
        if not recomputing:
            result = function(*args, **kwargs)
            cached = tuple(_HostTensor(value, self.owner) if value is not None else None for value in result)
            self.entries.append((function, cached))
            return result
        if self.cursor >= len(self.entries) or self.entries[self.cursor][0] is not function:
            raise RuntimeError("Checkpoint core replay order differs from the original forward.")
        _, cached = self.entries[self.cursor]
        self.cursor += 1
        return tuple(value.take() if value is not None else None for value in cached)


class _ReplayScope(AbstractContextManager):
    def __init__(self, tape, recomputing, inner):
        self.tape = tape
        self.recomputing = recomputing
        self.inner = inner

    def __enter__(self):
        if _active_replay.get() is not None:
            raise RuntimeError("Core replay does not support nested checkpoint scopes.")
        self.inner.__enter__()
        self.token = _active_replay.set((self.tape, self.recomputing))
        try:
            if self.recomputing:
                self.tape.cursor = 0
                with torch.no_grad():
                    self.tape.prefetch()
        except BaseException:
            import sys

            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        _active_replay.reset(self.token)
        try:
            for _, cached in self.tape.entries:
                for value in cached:
                    if value is not None:
                        if self.recomputing:
                            value.discard_prefetch()
                        else:
                            value.finish_offload()
            if exc_type is not None and not self.recomputing:
                self.tape.entries.clear()
        finally:
            self.inner.__exit__(exc_type, exc_value, traceback)
        return False


class CoreReplay:
    """Share transfer streams and a bounded idle-buffer pool across selected layers.

    Live tapes belong to their checkpoint graphs, including retained graphs.
    Prefetch is limited to the first core call of the currently replayed layer.
    The pool limit bounds idle buffers, not live saved activations.
    """

    def __init__(self):
        self.pool = PinnedBufferPool(max_cached_bytes=1024**3)
        self.d2h_stream = None
        self.h2d_stream = None

    def ensure_streams(self):
        """Create transfer streams lazily on the rank's active accelerator."""
        if self.d2h_stream is None:
            self.d2h_stream = create_stream()
            self.h2d_stream = create_stream()

    def contexts(self, context_fn=None, *, kinds=("gdn",)):
        """Build independent, reusable recording/replay contexts for one call."""
        forward, recompute = context_fn() if context_fn is not None else (nullcontext(), nullcontext())
        tape = _Tape(self, kinds)
        return _ReplayScope(tape, False, forward), _ReplayScope(tape, True, recompute)


def replay_core(kind):
    """Record raw forward outputs only for the requested core in this checkpoint."""

    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            active = _active_replay.get()
            if active is None:
                return function(*args, **kwargs)
            tape, recomputing = active
            if kind not in tape.kinds:
                return function(*args, **kwargs)
            if torch.is_grad_enabled():
                raise RuntimeError(f"{kind} replay must run inside the raw autograd forward, with grad disabled.")
            return tape.run(function, args, kwargs, recomputing)

        return wrapped

    return decorate

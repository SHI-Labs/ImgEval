"""Helpers for optional distributed execution via Accelerate."""

from __future__ import annotations

import os
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, TypeVar, cast

T = TypeVar("T")


@dataclass(frozen=True)
class DistributedContext:
    """Runtime distributed context abstraction."""

    enabled: bool
    world_size: int
    rank: int
    local_rank: int
    is_main_process: bool
    _state: Any | None = None

    def barrier(self) -> None:
        """Synchronize all workers when distributed mode is active."""
        if self.enabled and self._state is not None:
            self._state.wait_for_everyone()


def shard_round_robin(items: list[T], distributed: DistributedContext) -> list[T]:
    """Round-robin shard a list by rank for distributed execution."""
    if not distributed.enabled or distributed.world_size <= 1:
        return items
    return [item for idx, item in enumerate(items) if idx % distributed.world_size == distributed.rank]


def shard_batches(
    items: list[T],
    distributed: DistributedContext,
    batch_size: int,
    group_key: Callable[[T], Hashable] | None = None,
) -> list[list[T]]:
    """Return this rank's share of ``items`` split into batches of at most ``batch_size``.

    Without ``group_key`` items are dealt round-robin and cut into fixed-size batches. With it, items that share a
    key are never separated: whole groups are dealt round-robin and packed into batches, and a group larger than
    ``batch_size`` becomes a batch of its own.
    """
    batch_size = max(1, int(batch_size))
    if group_key is None:
        local = shard_round_robin(items, distributed)
        return [local[start : start + batch_size] for start in range(0, len(local), batch_size)]

    groups: dict[Hashable, list[T]] = {}
    for item in items:
        groups.setdefault(group_key(item), []).append(item)
    batches: list[list[T]] = []
    current: list[T] = []
    for group in shard_round_robin(list(groups.values()), distributed):
        if current and len(current) + len(group) > batch_size:
            batches.append(current)
            current = []
        current.extend(group)
    if current:
        batches.append(current)
    return batches


def single_process_context() -> DistributedContext:
    """Return a non-distributed fallback context."""
    return DistributedContext(
        enabled=False,
        world_size=1,
        rank=0,
        local_rank=0,
        is_main_process=True,
        _state=None,
    )


_TIMEOUT_ENV = "IMG_EVAL_DIST_TIMEOUT_S"


def process_group_timeout() -> timedelta:
    """Maximum wait for peers at a barrier or collective.

    Dataset downloads and slow image generation can exceed NCCL's ten-minute default; the launcher
    still stops the group promptly when a worker crashes.
    """
    return timedelta(seconds=float(os.getenv(_TIMEOUT_ENV, str(3 * 3600))))


def get_distributed_context() -> DistributedContext:
    """Resolve current Accelerate process context.

    Returns single-process context when Accelerate is unavailable or not active.
    """
    try:
        from accelerate import PartialState

        # The first PartialState creates the process group; later ones (Accelerator() in adapters) reuse it.
        state = PartialState(timeout=process_group_timeout())
    except Exception:
        return single_process_context()

    return DistributedContext(
        enabled=state.num_processes > 1,
        world_size=state.num_processes,
        rank=state.process_index,
        local_rank=state.local_process_index,
        is_main_process=state.is_main_process,
        _state=state,
    )


def configure_cuda_device(context: DistributedContext) -> None:
    """Bind current process to its local CUDA device when distributed."""
    if not context.enabled:
        return
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        return
    torch.cuda.set_device(context.local_rank)


def disable_cudnn_attention() -> None:
    """Disable cuDNN SDPA kernels to keep autoregressive generation reproducible.

    Attention over a KV cache can vary for identical inputs, changing sampled tokens and images
    despite a fixed seed. Other SDPA backends remain available.
    """
    try:
        import torch
    except Exception:
        return
    torch.backends.cuda.enable_cudnn_sdp(False)


def visible_cuda_device_count() -> int:
    """Return CUDA device count constrained by CUDA_VISIBLE_DEVICES when set."""
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        tokens = [token.strip() for token in visible.split(",") if token.strip()]
        return len(tokens)

    try:
        import torch

        return int(torch.cuda.device_count())
    except Exception:
        return 0


def all_reduce_sum_int(value: int, context: DistributedContext) -> int:
    """Sum integer values across distributed workers."""
    if not context.enabled or context.world_size == 1:
        return value

    try:
        import torch
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return value

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tensor = torch.tensor([value], dtype=torch.int64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return int(tensor.item())
    except Exception:
        return value


def all_reduce_max_int(value: int, context: DistributedContext) -> int:
    """Compute max integer value across distributed workers."""
    if not context.enabled or context.world_size == 1:
        return value

    try:
        import torch
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return value

        device = "cuda" if torch.cuda.is_available() else "cpu"
        tensor = torch.tensor([value], dtype=torch.int64, device=device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return int(tensor.item())
    except Exception:
        return value


def all_gather_objects(value: T, context: DistributedContext) -> list[T]:
    """Gather one picklable object from each distributed worker."""
    if not context.enabled or context.world_size == 1:
        return [value]

    try:
        import torch.distributed as dist

        if not dist.is_available() or not dist.is_initialized():
            return [value]

        gathered: list[Any] = [None] * context.world_size
        dist.all_gather_object(gathered, value)
        return [cast(T, item) for item in gathered]
    except Exception:
        return [value]


def destroy_distributed_process_group(context: DistributedContext) -> None:
    """Best-effort teardown for distributed process groups."""
    if not context.enabled:
        return

    if context._state is not None:
        try:
            context._state.destroy_process_group()
            return
        except Exception:
            pass

    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
    except Exception:
        return

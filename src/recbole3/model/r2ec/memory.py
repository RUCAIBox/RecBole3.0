"""Optional memory controls for Gemma RecPO training."""

from __future__ import annotations

from datetime import timedelta
from functools import wraps
from unittest.mock import patch

import accelerate.accelerator as accelerator
import torch
import torch.distributed as dist


_MIN_BYTES = 64 * 2**20
_native_tanh = torch.tanh


def _cpu_copy(tensor):
    saved = torch.empty_like(tensor, device="cpu", pin_memory=tensor.is_cuda)
    return saved.copy_(tensor)


def _pack(tensor):
    if tensor.is_cuda and not tensor.is_leaf:
        return tensor.device, _cpu_copy(tensor)
    return tensor.detach()


def _unpack(saved):
    if isinstance(saved, tuple):
        device, tensor = saved
        return tensor.to(device, non_blocking=True)
    return saved


class _RowTanh(torch.autograd.Function):
    """Keep Gemma's vocabulary softcap on the CPU between forward and backward."""

    @staticmethod
    def forward(ctx, tensor):
        result = _native_tanh(tensor)
        ctx.save_for_backward(*(_cpu_copy(row) for row in result.unbind(0)))
        return result

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad):
        result = torch.empty_like(grad)
        for index, saved in enumerate(ctx.saved_tensors):
            row = saved.to(grad.device, non_blocking=True)
            torch.ops.aten.tanh_backward.grad_input(grad[index], row, grad_input=result[index])
            del row
        return result


def _tanh(input, *args, **kwargs):
    if (
        not args and not kwargs and input.is_cuda and input.requires_grad
        and input.ndim == 3 and input.shape[-1] == 256000 and input.nbytes >= _MIN_BYTES
    ):
        return _RowTanh.apply(input)
    return _native_tanh(input, *args, **kwargs)


def _cpu_exchange(method, group, *, profiles=False):
    def gather(values):
        if not isinstance(values, list) or len(values) != 1:
            raise TypeError("Expected a single RecPO object per rank.")
        value = values[0]
        if profiles:
            if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
                raise TypeError("Expected a dictionary of generated profiles.")
        else:
            if not isinstance(value, torch.Tensor) or value.requires_grad:
                raise TypeError("Expected a detached RecPO tensor.")
            value = value.to("cpu", copy=True, memory_format=torch.contiguous_format)
        output = [None] * dist.get_world_size(group)
        dist.all_gather_object(output, value, group=group)
        return output

    @wraps(method)
    def wrapped(*args, **kwargs):
        # Keep Accelerate's end-of-dataloader handling and the trainer's local gradient path.
        with patch.object(accelerator, "gather_object", gather):
            return method(*args, **kwargs)

    return wrapped


def install_memory_support(trainer) -> None:
    """Install once per trainer after all training ranks have initialized."""
    if getattr(trainer, "_r2ec_memory_support", False):
        return
    if not dist.is_initialized():
        raise RuntimeError("Initialize distributed training before installing R²ec memory support.")
    group = dist.new_group(backend="gloo", timeout=timedelta(hours=4))
    trainer.compute_sim_train = _cpu_exchange(trainer.compute_sim_train, group)
    trainer._gather_and_cat = _cpu_exchange(trainer._gather_and_cat, group)
    if trainer.args.use_vllm:
        trainer._update_eval_set = _cpu_exchange(trainer._update_eval_set, group, profiles=True)

    forward = trainer.batch_forward

    @wraps(forward)
    def batch_forward(*args, **kwargs):
        with patch.object(torch, "tanh", _tanh), torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            return forward(*args, **kwargs)

    trainer.batch_forward = batch_forward
    trainer._r2ec_memory_support = True

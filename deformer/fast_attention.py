# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Faster attention for inference, without changing the model code.

Under autocast `JointAttention` promotes queries and keys to fp32 for QK-RMSNorm and FIS-RoPE, then
casts them back for the attention kernel. On long sequences these copies cost more than the attention
itself. `fast_attention` folds the norm scale into the rotary factors and applies both in the dtype of
the projections. Only the norms and factors are computed in fp32, so the outputs differ by rounding.
`FastAttentionSeparator` is a `Separator` that separates inside this context.
"""
from __future__ import annotations

import contextlib
import functools
import typing as tp
import warnings

import torch
import torch.nn.functional as F

from .inference import Separator
from .low_memory import LowMemorySeparator
from .model import DeFormer
from .model.layers import JointAttention, RMSNorm


def _swap_pairs(x: torch.Tensor) -> torch.Tensor:
    """Swap adjacent channels: (x0, x1, x2, x3, ...) -> (x1, x0, x3, x2, ...)."""
    return x.unflatten(-1, (-1, 2)).flip(-1).flatten(-2)


def _norm_rotate(x: torch.Tensor, norm: RMSNorm, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """`RotaryEmbedding.rotate(norm(x), cos, sin)` for x [B, H, L, head_dim], in the dtype of x."""
    mean_square = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32).square() / x.shape[-1]
    sign = torch.ones_like(norm.scale)
    sign[0::2] = -1
    direct = (norm.scale * cos).to(x.dtype)
    crossed = (_swap_pairs(norm.scale) * sign * sin).to(x.dtype)
    x = x * torch.rsqrt(mean_square + norm.eps).to(x.dtype)
    return (x * direct).addcmul_(_swap_pairs(x), crossed)


def _forward(self: JointAttention, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """`JointAttention.forward` with the fused norm and rotation."""
    B, L, C = x.shape
    q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
    cos, sin = self.rope(ids)
    q = _norm_rotate(q, self.q_norm, cos, sin)
    k = _norm_rotate(k, self.k_norm, cos, sin)
    o = F.scaled_dot_product_attention(q, k, v)
    return self.out(o.transpose(1, 2).reshape(B, L, C))


@contextlib.contextmanager
def fast_attention(model: DeFormer) -> tp.Iterator[DeFormer]:
    """Use the fused attention of every `JointAttention` inside the context; the model is restored on exit."""
    layers = [m for m in model.modules() if isinstance(m, JointAttention)]
    try:
        for layer in layers:
            layer.forward = functools.partial(_forward, layer)
        yield model
    finally:
        for layer in layers:
            vars(layer).pop("forward", None)


class FastAttentionSeparator(Separator):
    """`Separator` that uses the fused attention (see `fast_attention`); outputs match up to bf16 rounding."""

    def __init__(self, *args, **kwargs):
        """Same arguments as `Separator`; warns that the scores may change slightly."""
        super().__init__(*args, **kwargs)
        warnings.warn(f"Using the {type(self).__name__} configuration may slightly change the results: MoisesDB "
                      "scores varied by up to 0.06 dB from the reported ones.", UserWarning, stacklevel=2)

    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """[C, N] at the model rate -> [K, C, N] (on CPU), under `fast_attention`."""
        with fast_attention(self.model):
            return super().separate_tensor(wav)


class FastLowMemorySeparator(FastAttentionSeparator, LowMemorySeparator):
    """Both `fast_attention` and `low_memory`."""

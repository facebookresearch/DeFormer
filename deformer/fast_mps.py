# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Opt-in mixed-precision inference on Apple Silicon. No changes to training or checkpoint keys."""
import contextlib
import functools
import warnings

import torch
import torch.nn.functional as F
from torch import nn

from .inference import Separator
from .low_memory import _sliced
from .model.blocks import JointFusionLayer
from .model.layers import JointAttention, ResidualAttention, ResidualMLP
from .mps import (
    MPSLowMemorySeparator,
    MPSSeparator,
    _bf16_autocast_supported,
    mps_inference,
)


@functools.lru_cache(maxsize=1)
def _kernel():
    """One SIMD group reduces and rotates one 64-wide head from packed BF16 QKV."""
    return torch.mps.compile_shader("""
        #include <metal_stdlib>
        using namespace metal;
        #pragma clang fp contract(off)
        kernel void rotate_norm(device bfloat2* out, device const bfloat2* packed,
                device const float2* scale, device const float2* cosines, device const float2* sines,
                constant uint& heads, constant uint& length, constant uint& slot,
                constant float& eps, uint i [[thread_position_in_grid]]) {
            uint pair = i % 32, head = (i / 32) % heads, token = i / (32 * heads);
            float2 x = float2(packed[((token * 3 + slot) * heads + head) * 32 + pair]);
            float inv = rsqrt(simd_sum(dot(x, x)) / 64.0f + eps);
            float2 n = float2(bfloat2(x * inv)) * scale[pair];
            uint pos = (token % length) * 32 + pair;
            out[i] = bfloat2(n * cosines[pos] + float2(-n.y, n.x) * sines[pos]);
        }
    """).rotate_norm


def _rotate(packed, norm, cos, sin, slot):
    """Read queries or keys directly from a contiguous [batch, length, 3 * width] projection."""
    batch, length, width = packed.shape
    heads = width // 192
    out = packed.new_empty(batch, length, heads, 64)
    _kernel()(out, packed, norm.scale, cos, sin, heads, length, slot, norm.eps,
              threads=out.numel() // 2, group_size=256)
    return out.transpose(1, 2)


def _attention(layer: JointAttention, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Use native SDPA over complete sequences, bounding the number of independent rows."""
    batch, length, width = x.shape
    cos, sin = layer.rope(ids)
    chunks = []
    for rows in x.split(8):
        packed = layer.qkv(rows).contiguous()
        if (layer.head_dim == 64 and packed.dtype == torch.bfloat16 and cos.shape == sin.shape == (length, 64)
                and all(t.dtype == torch.float32 and t.is_contiguous()
                        for t in (cos, sin, layer.q_norm.scale, layer.k_norm.scale))):
            q = _rotate(packed, layer.q_norm, cos, sin, 0)
            k = _rotate(packed, layer.k_norm, cos, sin, 1)
            v = packed.view(len(rows), length, 3, layer.num_heads, 64)[:, :, 2].transpose(1, 2)
        else:
            q, k, v = packed.view(len(rows), length, 3, layer.num_heads, -1).permute(2, 0, 3, 1, 4)
            q = layer.rope.rotate(layer.q_norm(q), cos, sin).to(v.dtype)
            k = layer.rope.rotate(layer.k_norm(k), cos, sin).to(v.dtype)
        chunks.append(F.scaled_dot_product_attention(q, k, v))
    return layer.out(torch.cat(chunks).transpose(1, 2).reshape(batch, length, width))


def _bf16_norm(layer):
    """Cache the converted affine parameters and avoid autocast promoting the residual to FP32."""
    weight = layer.weight.detach().bfloat16()
    bias = layer.bias.detach().bfloat16()

    def forward(x):
        """Normalize in the dtype of the De-Mix residual stream."""
        with torch.autocast("mps", enabled=False):
            return F.layer_norm(x, layer.normalized_shape, weight, bias, layer.eps)
    return forward


def _supported(device):
    """Probe once per separation, before changing the model or allocating attention scores."""
    if torch.__version__ < (2, 16) or not _bf16_autocast_supported(device):
        return False
    try:
        _kernel()
    except (AttributeError, RuntimeError, SyntaxError):
        return False
    return True


@contextlib.contextmanager
def _fast_blocks(model, low_memory):
    """Temporarily specialize the MPS context, restoring every override even after an error."""
    net = model.bottleneck
    blocks = set(net.blocks.modules())
    # Medium at batch size one: four attention rows and one MLP time step.
    limit = 2**21 if low_memory else 7 * 2**20
    with contextlib.ExitStack() as stack:
        stack.callback(setattr, net, "embed", net.embed)
        net.embed = nn.Parameter(net.embed.detach().bfloat16(), requires_grad=False)
        for module in model.modules():
            if isinstance(module, JointAttention):
                forward = functools.partial(_attention, module)
            elif isinstance(module, nn.LayerNorm) and module in blocks:
                forward = _bf16_norm(module)
            elif isinstance(module, ResidualAttention):
                forward = _sliced(module.forward, limit if module in blocks else min(limit, 2**22))
            elif isinstance(module, ResidualMLP):
                forward = _sliced(module.forward, 2**21 if module in blocks else min(limit, 2**22), dim=-2)
            elif isinstance(module, JointFusionLayer):
                forward = _sliced(module.forward, min(limit, 2**22), streams=2)
            else:
                continue
            if "forward" in vars(module):
                stack.callback(setattr, module, "forward", module.forward)
            else:
                stack.callback(delattr, module, "forward")
            module.forward = forward
        yield


class FastMPSSeparator(MPSSeparator):
    """Opt-in fused attention with the compatibility implementation as a fallback."""

    low_memory = False

    def separate_tensor(self, wav: torch.Tensor) -> torch.Tensor:
        """Select the implementation once per track, outside the overlap-add loop."""
        if not _supported(self.device):
            warnings.warn("Fast MPS needs PyTorch 2.16+, BF16 and Metal shader support. Using tiled MPS instead.",
                          stacklevel=2)
            return super().separate_tensor(wav)
        with mps_inference(self.model), _fast_blocks(self.model, self.low_memory):
            return Separator.separate_tensor(self, wav)


class FastMPSLowMemorySeparator(FastMPSSeparator, MPSLowMemorySeparator):
    """Use smaller slices on the fast path and preserve low-memory mode on fallback."""

    low_memory = True

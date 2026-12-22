# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Opt-in mixed-precision inference on Apple Silicon. No changes to training or checkpoint keys."""
import functools

import torch
import torch.nn.functional as F
from torch import nn

from .model import DeFormer
from .model.layers import JointAttention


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


class _Attention(nn.Module):
    """Run native SDPA on small groups of independent rows, preserving the entire attended axis."""

    def __init__(self, layer: JointAttention):
        """Reuse the loaded projection and positional weights."""
        super().__init__()
        self.layer = layer

    def forward(self, x: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """Keep the original sequence positions and normalization scales."""
        layer = self.layer
        batch, length, width = x.shape
        cos, sin = layer.rope(ids)
        chunks = []
        for rows in x.split(8):
            packed = layer.qkv(rows).contiguous()
            if layer.head_dim == 64 and packed.dtype == torch.bfloat16:
                q = _rotate(packed, layer.q_norm, cos, sin, 0)
                k = _rotate(packed, layer.k_norm, cos, sin, 1)
                v = packed.view(len(rows), length, 3, layer.num_heads, 64)[:, :, 2].transpose(1, 2)
            else:
                q, k, v = packed.view(len(rows), length, 3, layer.num_heads, -1).permute(2, 0, 3, 1, 4)
                q = layer.rope.rotate(layer.q_norm(q), cos, sin).to(v.dtype)
                k = layer.rope.rotate(layer.k_norm(k), cos, sin).to(v.dtype)
            chunks.append(F.scaled_dot_product_attention(q, k, v))
        return layer.out(torch.cat(chunks).transpose(1, 2).reshape(batch, length, width))


class _Rows(nn.Module):
    """Bound intermediates on an independent axis. The residual stays in BF16 in De-Mix."""

    def __init__(self, layer: nn.Module, axis: int, size: int):
        """Set a fixed limit on independent rows."""
        super().__init__()
        self.layer, self.axis, self.size = layer, axis, size

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        """Pair corresponding chunks for the two-input decoder fusion layers."""
        parts = [x.split(self.size, self.axis) for x in inputs]
        result = torch.cat([self.layer(*group) for group in zip(*parts)], self.axis)
        torch.mps.synchronize()
        return result


class _Norm(nn.Module):
    """Avoid promoting the residual stream back to FP32 under MPS autocast."""

    def __init__(self, layer: nn.LayerNorm):
        """Convert the private copy of the affine parameters once."""
        super().__init__()
        self.layer = layer.bfloat16()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Use BF16 input and output for LayerNorm."""
        with torch.autocast("mps", enabled=False):
            return self.layer(x)


class FastMPS(DeFormer):
    """Inference-only adapter for a strictly loaded, FP32 release model."""

    def __init__(self, source: DeFormer):
        """Construct a private module tree so the caller can still use the reference model."""
        if torch.__version__ < (2, 16) or not torch.backends.mps.is_available():
            raise RuntimeError("--fast-mps requires Apple MPS and PyTorch 2.16 or newer")
        if not torch.backends.mps.is_macos_or_newer(14, 0):
            raise RuntimeError("--fast-mps requires BF16 support on macOS 14 or newer")
        super().__init__(source.cfg)
        self.load_state_dict(source.state_dict())
        self.eval().to("mps")
        net = self.bottleneck
        net.embed = nn.Parameter(net.embed.detach().bfloat16(), requires_grad=False)
        for block in net.blocks:
            for residual in (block.time_attn, block.freq_attn, block.mlp):
                residual.norm = _Norm(residual.norm)
            block.time_attn.attn = _Attention(block.time_attn.attn)
            block.freq_attn.attn = _Attention(block.freq_attn.attn)
            block.time_attn = _Rows(block.time_attn, 0, 4)
            block.freq_attn = _Rows(block.freq_attn, 0, 4)
            block.mlp = _Rows(block.mlp, -2, 1)
        for i, fusion in enumerate(self.fusions):
            fusion.attn.attn = _Attention(fusion.attn.attn)
            self.fusions[i] = _Rows(fusion, 0, 1)
        self.eval()

    def _body_autocast(self, x):
        """Leave both spectral transforms outside autocast."""
        return torch.autocast("mps", dtype=torch.bfloat16)

    @torch.no_grad()
    def forward(self, mix: torch.Tensor) -> torch.Tensor:
        """Run the upstream forward and release cached workspace after the frame exits."""
        out = super().forward(mix)
        torch.mps.synchronize()
        torch.mps.empty_cache()
        return out

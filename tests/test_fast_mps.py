# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The Metal adapter is opt-in and leaves the reference model usable."""
import pytest
import torch

from deformer.cli import parse_args
from deformer.fast_mps import (
    FastMPSLowMemorySeparator,
    FastMPSSeparator,
    _fast_blocks,
    _rotate,
)
from deformer.inference import Separator
from deformer.model import DeFormer, DeFormerConfig
from deformer.model.layers import RMSNorm, RotaryEmbedding, stream_position_ids
from deformer.separators import build_separator


@pytest.mark.parametrize("extra,cls", [([], FastMPSSeparator), (["--low-memory"], FastMPSLowMemorySeparator)])
def test_fast_mps_opt_in(extra, cls):
    """Both modes use the shared registry and preserve window settings."""
    args = parse_args(["--ckpt", "model.pt", "in.wav", "--device", "mps", "--fast-mps", *extra])
    model = DeFormer(DeFormerConfig(segment_samples=8192, dims=[4, 16, 64], slot_width=64, n_demix_layers=1))
    separator = build_separator(args, model)
    assert type(separator) is cls and separator.overlap == 0.5
    with pytest.warns(UserWarning, match="Using tiled MPS"):
        result = separator.separate_tensor(torch.zeros(2, 8192))
    assert result.shape == (12, 2, 8192)
    assert not any("forward" in vars(m) or m._forward_hooks for m in model.modules())


@pytest.mark.parametrize("flags", [["--device", "cpu"], ["--device", "mps", "--no-mps-inference"]])
def test_conflicting_options(flags):
    """Reject incompatible device or separator options."""
    args = parse_args(["--ckpt", "model.pt", "in.wav", "--fast-mps", *flags])
    with pytest.raises(ValueError, match="--fast-mps"):
        build_separator(args, None)


def test_restore_on_error():
    """Temporary dtype and forward changes must not escape a failed run."""
    model = DeFormer(DeFormerConfig(segment_samples=8192, dims=[4, 16, 64], slot_width=64, n_demix_layers=1))
    original = model.bottleneck.embed
    with pytest.raises(RuntimeError, match="abort"), _fast_blocks(model, True):
        assert model.bottleneck.embed.dtype == torch.bfloat16
        raise RuntimeError("abort")
    assert model.bottleneck.embed is original
    assert not any("forward" in vars(m) for m in model.modules())


metal = pytest.mark.skipif(not torch.backends.mps.is_available() or torch.__version__ < (2, 16),
                           reason="requires MPS and PyTorch 2.16")


@metal
@pytest.mark.parametrize("slot", [0, 1])
def test_rotation(slot):
    """Exercise a partial final threadgroup and both QKV offsets."""
    torch.manual_seed(17)
    packed = torch.randn(3, 65, 576, device="mps", dtype=torch.bfloat16)
    norm = RMSNorm(64).to("mps")
    with torch.no_grad():
        norm.scale.normal_()
        rope = RotaryEmbedding(64).to("mps")
        cos, sin = rope(stream_position_ids(1, 65).to("mps"))
        x = packed.view(3, 65, 3, 3, 64)[:, :, slot].transpose(1, 2)
        expected = rope.rotate(norm(x), cos, sin).bfloat16().float()
        actual = _rotate(packed, norm, cos, sin, slot).float()
        assert (actual - expected).norm() < 0.001 * expected.norm()


@metal
def test_overlapping_windows():
    """Compare a small model against its FP32 reference without changing its weights."""
    torch.manual_seed(8)
    cfg = DeFormerConfig(segment_samples=8192, dims=[4, 16, 64], slot_width=64, n_demix_layers=1)
    model = DeFormer(cfg).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            if not parameter.any():
                parameter.normal_(std=0.02)
    wav = torch.randn(2, 12288) * 0.1
    ref = Separator(model).separate_tensor(wav)
    model.to("mps")
    original = model.bottleneck.embed
    out = FastMPSSeparator(model).separate_tensor(wav)
    assert model.bottleneck.embed is original
    assert not any("forward" in vars(m) or m._forward_hooks for m in model.modules())
    model.cpu()
    assert out.shape == ref.shape and torch.isfinite(out).all()
    assert (out - ref).norm() < 0.05 * ref.norm()
    assert torch.equal(Separator(model).separate_tensor(wav), ref)

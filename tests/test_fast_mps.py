# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The Metal adapter is opt-in and leaves the reference model usable."""
import pytest
import torch

from deformer.cli import parse_args
from deformer.fast_mps import FastMPS, _rotate
from deformer.inference import Separator
from deformer.model import DeFormer, DeFormerConfig
from deformer.model.layers import RMSNorm, RotaryEmbedding, stream_position_ids


def test_fast_mps_opt_in():
    """Do not accept conflicting device requests."""
    args = ["--ckpt", "model.pt", "in.wav"]
    assert not parse_args(args).fast_mps
    assert parse_args(args + ["--fast-mps"]).overlap == 0.5
    with pytest.raises(SystemExit):
        parse_args(args + ["--fast-mps", "--device", "cpu"])


def test_no_mps(monkeypatch):
    """Fail clearly instead of silently switching devices."""
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="requires Apple MPS"):
        FastMPS(None)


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
    out = Separator(FastMPS(model)).separate_tensor(wav)
    assert out.shape == ref.shape and torch.isfinite(out).all()
    assert (out - ref).norm() < 0.05 * ref.norm()
    assert torch.equal(Separator(model).separate_tensor(wav), ref)

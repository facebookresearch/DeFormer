# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""The fused attention matches the original one and leaves the model as it was."""
import pytest
import torch

from deformer.fast_attention import FastAttentionSeparator, FastLowMemorySeparator, fast_attention
from deformer.inference import Separator
from deformer.model import DeFormer, DeFormerConfig

SMALL = dict(segment_samples=44100, dims=[4, 16, 32], slot_width=32, n_demix_layers=1)


@pytest.fixture
def model():
    """A small DeFormer with nonzero residual branches and norm scales away from 1."""
    torch.manual_seed(0)
    model = DeFormer(DeFormerConfig(**SMALL)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.any():                    # the residual branches start at zero
                p.normal_(std=0.02)
            elif name.endswith(("q_norm.scale", "k_norm.scale")):
                p.uniform_(0.5, 1.5)
    return model


def is_patched(model):
    """Whether any module still has an instance-level forward."""
    return any("forward" in vars(m) for m in model.modules())


def test_matches_original_attention(model):
    """The fused attention matches the original one, and the model is restored on exit."""
    mix = torch.randn(2, 2, 44100) * 0.1
    with torch.no_grad():
        expected = model(mix)
        with fast_attention(model):
            assert is_patched(model)
            out = model(mix)
    assert not is_patched(model)
    assert torch.allclose(out, expected, atol=1e-5)


@pytest.mark.parametrize("separator_cls", [FastAttentionSeparator, FastLowMemorySeparator])
def test_separators(model, separator_cls):
    """Both separators warn, match the default one and leave the model unpatched."""
    wav = torch.randn(2, 60000) * 0.1
    expected = Separator(model).separate_tensor(wav)
    with pytest.warns(UserWarning, match=f"{separator_cls.__name__} configuration may slightly change the results"):
        separator = separator_cls(model)
    out = separator.separate_tensor(wav)
    assert not is_patched(model)
    assert torch.allclose(out, expected, atol=1e-5)

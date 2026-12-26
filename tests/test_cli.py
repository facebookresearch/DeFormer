# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import pytest
import soundfile as sf
import torch

from deformer import cli
from deformer.inference import Separator, export_checkpoint
from deformer.model import DeFormer, DeFormerConfig


def test_unknown_stem_raises_before_separating(tmp_path, monkeypatch):
    """A name in --stems that is not a slot is reported before any audio is separated."""
    ckpt, song = tmp_path / "deformer_tiny.pt", tmp_path / "song.wav"
    export_checkpoint(DeFormer(DeFormerConfig(dims=[4, 16, 32], slot_width=32, n_demix_layers=1)), ckpt)
    sf.write(song, torch.zeros(1000, 2).numpy(), 44100)
    calls = []

    def separate_tensor(self, wav):
        calls.append(wav.shape)
        return torch.zeros(len(self.cfg.sources), *wav.shape)

    monkeypatch.setattr(Separator, "separate_tensor", separate_tensor)
    argv = ["--ckpt", str(ckpt), str(song), "-o", str(tmp_path / "out"), "--device", "cpu"]
    with pytest.raises(ValueError) as error:
        cli.main([*argv, "--stems", "vocals,guitar"])
    assert not calls
    assert "unknown stems 'guitar'; available: drums, bass, vocals, piano, ac_guitar" in str(error.value)
    cli.main([*argv, "--stems", "vocals,ac_guitar"])
    assert sorted(p.name for p in (tmp_path / "out" / "song").iterdir()) == ["ac_guitar.wav", "vocals.wav"]

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Adversarial training starts every process from the same discriminator."""
import shutil

import torch

from deformer.config import CONFIG_DIR, load_config
from deformer.train import AdversarialTrainer, distributed, trainer


def _save_discriminator(rank: int, tmp: str) -> None:
    """Build the trainer as one of two CPU processes and save its discriminator."""
    store = torch.distributed.FileStore(f"{tmp}/store", 2)
    torch.distributed.init_process_group("gloo", store=store, rank=rank, world_size=2)
    distributed.setup = lambda: torch.device("cpu")                        # instead of NCCL and CUDA
    trainer.DistributedDataParallel = lambda model, device_ids: model      # device_ids needs GPUs
    cfg = load_config("deformer_s_adv", [f"env.runs_dir={tmp}", "train.compile=false", "model.dims=[4,16,32]",
                                         "model.slot_width=32", "model.n_demix_layers=1"])
    torch.save(AdversarialTrainer(cfg).adv.state_dict(), f"{tmp}/{rank}.pt")
    torch.distributed.destroy_process_group()


def test_processes_start_from_the_same_discriminator(tmp_path, monkeypatch):
    shutil.copy(CONFIG_DIR / "env.example.yaml", tmp_path / "env.yaml")
    monkeypatch.setenv("DEFORMER_ENV", str(tmp_path / "env.yaml"))
    torch.multiprocessing.spawn(_save_discriminator, (str(tmp_path),), nprocs=2)
    first, second = (torch.load(tmp_path / f"{rank}.pt") for rank in range(2))
    assert all(torch.equal(first[k], second[k]) for k in first)

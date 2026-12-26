# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Adversarial fine-tuning: the separation objective plus a multi-scale STFT discriminator.

The discriminator scores, on one shared random crop, every present-slot estimate
against its reference and the remix (sum of present estimates) against the
mixture. Its hinge and feature-matching losses enter the generator's balancer
as two extra buckets (the adversarial weight ramps up over `adv_warmup` steps).
It is updated once per optimizer step, on the last micro-batch, at the
generator's learning rate.
"""
from __future__ import annotations

import typing as tp

import torch

from ..adversarial import AdversarialLoss, MultiScaleSTFTDiscriminator
from .separation import SeparationTrainer


class AdversarialTrainer(SeparationTrainer):
    """SeparationTrainer + discriminator."""

    def __init__(self, cfg):
        super().__init__(cfg)
        acfg = self.tcfg.adversarial
        discriminator = MultiScaleSTFTDiscriminator(n_ffts=acfg.n_ffts, filters=acfg.filters)
        self.adv = AdversarialLoss(discriminator).to(self.device)
        # Processes are seeded differently: start them all from rank 0's discriminator, as DDP does for the model.
        if torch.distributed.is_initialized():
            for p in self.adv.parameters():
                torch.distributed.broadcast(p.data, src=0)
        self.disc_optimizer = torch.optim.AdamW(self.adv.discriminator.parameters(), lr=self.tcfg.lr,
                                                betas=tuple(self.tcfg.betas))
        self.crop = int(acfg.crop_seconds * self.cfg.model.sample_rate)
        self._micro = 0

    def state_dict(self) -> dict:
        """Training state plus discriminator and its optimizer."""
        return super().state_dict() | {"discriminator": self.adv.state_dict(),
                                       "disc_optimizer": self.disc_optimizer.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        """Restore training state, discriminator and its optimizer."""
        super().load_state_dict(state)
        self.adv.load_state_dict(state["discriminator"])
        self.disc_optimizer.load_state_dict(state["disc_optimizer"])

    def _disc_pairs(self, y: torch.Tensor, batch: dict) -> tp.Tuple[torch.Tensor, torch.Tensor]:
        """(fake, real) rows [N, C, crop]: present stems vs references, remix vs mixture."""
        stems, present = y[:, :-1], batch["present"]
        remix = (stems * present[:, :, None, None]).sum(1)
        fake = torch.cat([stems[present], remix])
        real = torch.cat([batch["targets"][present], batch["mix"]])
        start = int(torch.randint(0, fake.shape[-1] - self.crop + 1, (1,)))
        return fake[..., start:start + self.crop], real[..., start:start + self.crop]

    def train_step(self, batch: dict, scale: float) -> tp.Dict[str, float]:
        """Separation + adversarial losses through the balancer; discriminator step on the last micro-batch."""
        # Separation losses, as in pretraining.
        y = self.forward(batch)
        losses = self.losses(y, batch)
        # Generator side of the GAN on one shared crop: estimates vs references, remix vs mixture.
        fake, real = self._disc_pairs(y, batch)
        losses["adv"], losses["feat"] = self.adv.generator_losses(fake, real)
        # Ramp the adversarial share up from 0 over the first `adv_warmup` steps.
        ramp = min(1.0, (self.step + 1) / self.tcfg.adversarial.adv_warmup)
        self.balancer.weights["adv"] = self.tcfg.loss_weights.adv * ramp
        stats = self.balancer.backward(losses, y, scale)
        # One discriminator update per optimizer step, on the last micro-batch of the accumulation.
        self._micro += 1
        if self._micro % self.grad_accum == 0:
            stats["disc_loss"] = self._update_discriminator(fake.detach(), real)
        return {k: v.item() for k, v in losses.items()} | stats

    def _update_discriminator(self, fake: torch.Tensor, real: torch.Tensor) -> float:
        """One discriminator step at the generator's current learning rate; grads averaged over processes."""
        for group in self.disc_optimizer.param_groups:
            group["lr"] = self.optimizer.param_groups[0]["lr"]
        self.disc_optimizer.zero_grad(set_to_none=True)
        loss = self.adv.discriminator_loss(fake, real)
        loss.backward()
        if torch.distributed.is_initialized():
            for p in self.adv.parameters():
                if p.grad is not None:
                    torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.AVG)
        self.disc_optimizer.step()
        return loss.item()

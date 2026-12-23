# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Separator registry: the supported separators, their command-line options, and construction.

Every supported inference configuration is listed in `SEPARATORS`. Entry points (`deformer-separate`,
`scripts/evaluate.py`) declare the options with `add_separator_args` and build the separator from the
parsed arguments with `build_separator`, so the choice of class lives only in this module:

    p = argparse.ArgumentParser()
    add_separator_args(p)
    separator = build_separator(p.parse_args(), model)

A configuration that is not registered raises `ValueError`.
"""
from __future__ import annotations

import argparse
import typing as tp

from .fast_attention import FastAttentionSeparator, FastLowMemorySeparator
from .inference import Separator
from .low_memory import LowMemorySeparator
from .model import DeFormer
from .mps import MPSSeparator, MPSLowMemorySeparator
from .utils import resolve_device

SEPARATORS: tp.Dict[str, tp.Type[Separator]] = {
    "default": Separator,
    "low_memory": LowMemorySeparator,
    "mps": MPSSeparator,
    "mps_low_memory": MPSLowMemorySeparator,
    "fast_attention": FastAttentionSeparator,
    "fast_attention_low_memory": FastLowMemorySeparator,
}
# Separator constructor arguments that may come from the command line.
_SEPARATOR_KWARGS = ("overlap", "batch_size")


def add_separator_args(parser: argparse.ArgumentParser) -> None:
    """Add the options that choose and configure the separator."""
    parser.add_argument("--low-memory", action="store_true", help="run the large layers in slices (fits 16 GB GPUs)")
    parser.add_argument("--fast-attention", action="store_true", help="faster attention, outputs differ by rounding")
    parser.add_argument("--mps-inference", action=argparse.BooleanOptionalAction, default=None,
                        help="use the MPS inference path (default: on for --device mps)")


def _mps_enabled(args: argparse.Namespace) -> bool:
    """Whether the parsed options ask for the MPS path; by default it follows `--device`."""
    mps = getattr(args, "mps_inference", None)
    if mps is not None:
        return bool(mps)
    device = getattr(args, "device", None)
    return device is not None and resolve_device(device).type == "mps"


def separator_name(args: argparse.Namespace) -> str:
    """Registry name of the separator that the parsed options ask for.

    Raises:
        ValueError: if the options ask for a combination that is not supported.
    """
    mps = _mps_enabled(args)
    fast_attention = getattr(args, "fast_attention", False)
    low_memory = getattr(args, "low_memory", False)
    if mps and fast_attention:
        raise ValueError("unsupported separator configuration: --fast-attention cannot be combined with the MPS path")
    if mps:
        return "mps_low_memory" if low_memory else "mps"
    if fast_attention:
        return "fast_attention_low_memory" if low_memory else "fast_attention"
    return "low_memory" if low_memory else "default"


def build_separator(args: argparse.Namespace, model: DeFormer) -> Separator:
    """Build the separator for `model` from the parsed options.

    `overlap` and `batch_size` are passed to the constructor when the options define them; otherwise the
    `Separator` defaults apply.

    Raises:
        ValueError: if the options ask for a configuration that is not in `SEPARATORS`.
    """
    name = separator_name(args)
    if name not in SEPARATORS:
        raise ValueError(f"unsupported separator configuration {name!r}; available: {', '.join(sorted(SEPARATORS))}")
    kwargs = {k: getattr(args, k) for k in _SEPARATOR_KWARGS if getattr(args, k, None) is not None}
    return SEPARATORS[name](model, **kwargs)

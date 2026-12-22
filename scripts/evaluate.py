# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluate a checkpoint on a window set (paper protocol: per-slot median cSDR).

    python scripts/evaluate.py --checkpoint deformer_m.pt --set moisesdb_test_windows --output results.json

`--set` is the bundled `moisesdb_test_windows`, a name from the `eval_sets` block of env.yaml,
or a path to a set JSON (audio under `data_root`).
`--checkpoint` accepts a release checkpoint or a training checkpoint (best.pt / checkpoint.pt).
"""
import argparse
from pathlib import Path

import torch

from deformer.config import load_env, resolve_eval_set
from deformer.evaluate import evaluate, write_results
from deformer.model import DeFormer, DeFormerConfig


def load_any(path: str, device: str) -> DeFormer:
    """Load a release checkpoint, or the model of a training checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=False)
    config = state["config"] if "format_version" in state else state["config"]["model"]
    model = DeFormer(DeFormerConfig(**config))
    model.load_state_dict({k: v.float() for k, v in state["model"].items()})
    return model.eval().to(device)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--set", default="moisesdb_test_windows")
    p.add_argument("--output", required=True)
    p.add_argument("--workers", type=int, default=32, help="CPU processes for cSDR")
    p.add_argument("--fast-mps", action="store_true", help="evaluate the opt-in BF16 Apple Silicon path")
    p.add_argument("--limit", type=int, default=None, help="score only the first N windows")
    args = p.parse_args()
    eval_set, root = resolve_eval_set(load_env(), args.set)
    if args.fast_mps:
        from deformer.fast_mps import FastMPS
        model = FastMPS(load_any(args.checkpoint, "cpu"))
    else:
        model = load_any(args.checkpoint, "cuda" if torch.cuda.is_available() else "cpu")
    results = evaluate(model, eval_set, root, args.workers, limit=args.limit)
    write_results(results | {"checkpoint": str(Path(args.checkpoint).resolve()), "set": str(eval_set)}, args.output)
    print({k: round(v, 2) for k, v in results["summary"].items()})


if __name__ == "__main__":
    main()

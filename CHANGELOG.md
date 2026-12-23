# Changelog

All notable changes to this project are documented in this file.

## [1.0.1]

- Low-memory inference: `--low-memory` in `deformer-separate` and `scripts/evaluate.py`, and
  `deformer.low_memory.LowMemorySeparator` in Python. It runs the attention, MLP and fusion layers in
  slices, cutting peak GPU memory per 4 s window from about 23-25 GiB to 5-7 GiB (H100, released
  checkpoints). Outputs match the default up to bf16 rounding: MoisesDB scores stay within 0.01 dB.
  `Separator` and the default path are unchanged. (#4, thanks @0xDELUXA)
- Apple Silicon (MPS) inference: `--device mps` in `deformer-separate` and `scripts/evaluate.py` (the
  default `--device auto` picks CUDA, then MPS, then CPU; `--no-mps-inference` turns the MPS path off),
  and `deformer.mps.MPSSeparator` in Python. It can be combined with `--low-memory`. It runs in bf16
  with tiled attention and decodes one stem at a time to bound memory. MoisesDB scores match the
  default within about 0.1 dB (within 0.015 dB on All). `Separator` and the CUDA and CPU paths are
  unchanged. (#1, thanks @djtuBIG-MaliceX)
- Faster attention: `--fast-attention` in `deformer-separate` and `scripts/evaluate.py`, and
  `deformer.fast_attention.FastAttentionSeparator` in Python. It applies the QK-norm and rotary embedding
  in bf16, making separation 19-29% faster per window and lowering peak memory from 23-25 GiB to
  17-18 GiB (H100, released checkpoints). It can be combined with `--low-memory` but not with the MPS
  path. MoisesDB scores match the default within about 0.06 dB (within 0.01 dB on All); the separator
  warns about this when created. (#5, thanks @0xDELUXA)

## [1.0.0]

Open source release.

- DeFormer training (supervised pretraining and adversarial fine-tuning), evaluation and inference code.
- Checkpoints on Hugging Face: the paper model `deformer_paper.pt` and its adversarial fine-tune
  `deformer_paper_adv.pt`, DeFormer-S `deformer_s.pt` and DeFormer-M `deformer_m.pt`.

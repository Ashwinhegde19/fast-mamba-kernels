---
library_name: kernels
license: apache-2.0
base_model: nvidia/NVIDIA-NemotronLabs-RE-USE
tags:
- speech-enhancement
- mamba
- cuda
- windows
---

# fast-reuse

Faster, lighter inference for [NVIDIA NemotronLabs RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), a
model that cleans up noisy voice recordings. It runs on **Windows and Linux**, without `mamba-ssm`, a CUDA toolkit or a
C++ compiler: the CUDA code is compiled when first used, by the compiler library that ships with PyTorch.

This is an independent project. It is not made or endorsed by NVIDIA.

## Use

```bash
pip install kernels einops safetensors huggingface_hub numpy
```

```python
import torch
from kernels import get_kernel

reuse = get_kernel("ashwinhegde19/fast-reuse", version=1, trust_remote_code=True)
reuse.full_speed()  # optional: stops Windows from throttling this process

model = reuse.load_model()
clean = reuse.enhance(model, noisy, rate)  # noisy: 1-D float tensor on cuda, from -1 to 1; rate: 8000 to 48000
```

Or clean a 16-bit `.wav` file with `python examples/enhance.py noisy.wav clean.wav`.

`trust_remote_code=True` is needed because this is a personal repository. Read the code before you run it. `load_model`
also downloads and runs NVIDIA's model code, at a fixed revision.

## Speed

RTX 3050 6GB Laptop GPU, Linux (WSL2), PyTorch 2.12.1, NVIDIA's 5.1-second sample at 44.1 kHz, median of 5 runs, spectrum
transforms included. The original runs on `kernels-community/mamba-ssm` version 7.

| | time | speed | peak memory | difference from the original |
|---|--:|--:|--:|--:|
| original | 4678 ms | 1.1x real time | 2.63 GB | |
| fast-reuse, float32 | 1651 ms | 3.1x real time | 2.16 GB | 83 dB below the signal |
| **fast-reuse, float16 (default)** | **947 ms** | **5.4x real time** | **1.25 GB** | 61 dB below the signal |

At 16 kHz, the model itself takes 339 ms for the same clip, against 1449 ms. On Windows 11 with PyTorch 2.16.0, the model
takes 944 ms at 44.1 kHz and 342 ms at 16 kHz.

The original nearly fills this 6 GB card on the 44.1 kHz clip, which may slow it down, so the gain may be smaller on a
card with more memory. No other GPU has been measured. Run `benchmarks/compare.py` to measure yours.

## Accuracy

The output was compared with the original's on clips from 0.1 to 5.1 seconds, at rates from 8 to 48 kHz, all from one
recording. In float16, the difference is 54 to 63 dB below the signal for clips of a second or more, 36 dB for 0.3 seconds
and 27 dB for 0.1 seconds. Adding noise of one 16-bit step to the input changes the original's own output by more than that
in every case. Pass `dtype=torch.float32` to `load_model` for a closer match.

## How it works

- **One kernel for the selective scan, the time-step projection and the gate.** Waiting for memory was the bottleneck, so
  each team of 128 GPU threads requests 64 steps at once into shared memory, one chunk ahead, eight channels per access.
- **No flips or transposes.** RE-USE runs Mamba along time and frequency, in both directions. The kernels walk one array
  with a stride and a direction instead of rearranging it.
- **Merged matrix products.** The forward and backward passes share one input and one output product.
- **Less memory.** The convolution stages write into one buffer instead of concatenating copies.

## Limits

- Inference only, on NVIDIA GPUs, for RE-USE's standard settings.
- `enhance` splits recordings longer than about 11 seconds into 10-second pieces with a crossfade, so its result differs
  slightly from processing the whole file at once.
- It uses PyTorch's private run-time compiler functions, tested with PyTorch 2.12.1 and 2.16.0, so another version may
  break it.

## Licence and credits

This code is under Apache 2.0. The RE-USE model and its code are NVIDIA's, under the
[OpenMDW License Agreement 1.1](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE/blob/main/LICENSE), and are not
included here. RE-USE builds on [SEMamba](https://github.com/RoyChao19477/SEMamba) and
[Mamba](https://github.com/state-spaces/mamba).

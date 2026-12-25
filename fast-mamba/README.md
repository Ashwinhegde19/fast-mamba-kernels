---
library_name: kernels
license: apache-2.0
tags:
- mamba
- cuda
- windows
---

# fast-mamba

Fast inference for Mamba-1 models on one NVIDIA GPU, on **Windows and Linux**. The CUDA code is compiled when first used,
by the compiler library that ships with PyTorch, so no CUDA toolkit or C++ compiler is needed.

## Use

```python
import torch
from kernels import get_kernel
from transformers import AutoModelForCausalLM, AutoTokenizer

fast_mamba = get_kernel("ashwinhegde19/fast-mamba", version=1, trust_remote_code=True)
fast_mamba.full_speed()  # optional: stops Windows from throttling this process

name = "state-spaces/mamba-130m-hf"
tokenizer = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).cuda().eval()

fm = fast_mamba.FastMamba(model)
ids = tokenizer("Once upon a time, a small robot", return_tensors="pt").input_ids.cuda()
print(tokenizer.decode(fm.generate(ids, 60)[0]))
```

`trust_remote_code=True` is needed because this is a personal repository. Read the code before you run it.

## Speed

RTX 3050 6GB Laptop GPU, `mamba-130m-hf`, float16, batch size 1, median times.

Linux (WSL2), PyTorch 2.12.1, compared with `kernels-community/mamba-ssm` version 7:

| | read 64 tokens | read 512 | read 2048 | write |
|---|--:|--:|--:|--:|
| transformers with mamba-ssm kernels | 20.6 ms | 24.1 ms | 72.7 ms | 61 tokens/s |
| mamba-ssm's own generator, with CUDA graphs | 17.0 ms | 17.3 ms | 45.4 ms | 477 tokens/s |
| **fast-mamba** | **9.8 ms** | **12.9 ms** | **40.8 ms** | **505 tokens/s** |

The selective scan alone, one layer, 2048 tokens: 361 µs, against 560 µs for mamba-ssm.

Windows 11, PyTorch 2.16.0, compared with transformers' PyTorch fallback:

| | read 64 tokens | read 512 | read 2048 | write |
|---|--:|--:|--:|--:|
| transformers, no kernels | 140.7 ms | 915.8 ms | 3483.9 ms | 40 tokens/s |
| **fast-mamba** | **9.7 ms** | **11.4 ms** | **39.2 ms** | **536 tokens/s** |

These numbers come from one GPU and one model. Other GPUs, larger models and larger batches have not been measured.
Run `benchmarks/speed.py` to measure your own.

## Accuracy

- Scan against a float64 calculation: relative error at most 3.7e-07.
- Next-token scores over 60 steps against the float32 model: mean error 0.040, against 0.069 for transformers in float16,
  with the same top choice every time.
- Greedy text over 36 prompts, 20 new tokens each: the same as the float32 model on 33, against 25 for transformers in
  float16. Where fast-mamba differed, the two best tokens were within 0.006 in score. So its text can differ from
  transformers in float16, usually because it is closer to float32.

## Limits

- Inference only, batch size 1, greedy decoding.
- Mamba-1 models in float16 with standard settings: convolution width 4, SiLU, no projection bias, and hidden and inner
  sizes that are multiples of 256. Other models raise a `ValueError`.
- NVIDIA GPUs only. It uses PyTorch's private run-time compiler functions, tested with PyTorch 2.12.1 and 2.16.0, so
  another version may break it.
- [`kernels-community/mamba-ssm`](https://huggingface.co/kernels-community/mamba-ssm) also covers training, batches,
  Mamba-2 and more hardware. Use it if you need those.

## How it works

- **Reading a prompt.** Waiting for memory was the bottleneck, not arithmetic. Each team of 128 GPU threads takes a group
  of channels, requests 64 steps of input at once into shared memory, and requests the next 64 before working through the
  current ones. Two states per thread was the fastest split on this GPU.
- **Writing a token.** Each layer is four combined launches instead of many small PyTorch operations. The whole step is
  recorded as a CUDA graph and replayed with one call per token.

Mamba is by Albert Gu and Tri Dao ([paper](https://arxiv.org/abs/2312.00752), [code](https://github.com/state-spaces/mamba)).

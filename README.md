# fast-mamba-kernels

Fast CUDA kernels for Mamba models on **Windows and Linux**. They are compiled when first used, by the compiler library
that ships with PyTorch, so they need no CUDA toolkit, C++ compiler or `mamba-ssm`.

| Package | What it does | Result on an RTX 3050 6GB Laptop GPU |
|---|---|---|
| [fast-reuse](fast-reuse) | Runs [NVIDIA RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), which cleans up noisy voice recordings | 5.1 s of 44.1 kHz audio in **0.95 s**, against 4.68 s for the original on `mamba-ssm` kernels, with half the peak memory |
| [fast-mamba](fast-mamba) | Generates text with Mamba-1 models | **505 tokens/s**, against 477 for `mamba-ssm`'s own generator; reads 2048 tokens in **40.8 ms**, against 45.4 ms |

Both are for inference only, and have been measured on this one GPU. Each package's page has the full results, accuracy
checks and limits. Results from other GPUs are welcome: please open an issue.

## Try it

The packages follow the layout of Hugging Face's [`kernels`](https://github.com/huggingface/kernels) library. They are not
on the Hub yet, so load them from a copy of this repository. Install PyTorch with CUDA first, then:

```bash
git clone https://github.com/Ashwinhegde19/fast-mamba-kernels
cd fast-mamba-kernels
pip install kernels transformers einops safetensors huggingface_hub numpy
```

Clean up a voice recording (16-bit `.wav`):

```bash
python fast-reuse/examples/enhance.py noisy.wav clean.wav fast-reuse
```

Measure text generation:

```bash
python fast-mamba/benchmarks/speed.py fast-mamba
```

From Python:

```python
from pathlib import Path
from kernels import get_local_kernel

reuse = get_local_kernel(Path("fast-reuse"))
```

## Licence

Apache 2.0. The models are not included and have their own licences. This project is not made or endorsed by NVIDIA.

import json
import os
import sys

import torch

from .fast_reuse import accelerate, provide_mamba

REPO, REVISION = "nvidia/NVIDIA-NemotronLabs-RE-USE", "31f82f2efad1095034492f236e8dac9239ba713b"


def load_model(folder=None, dtype=torch.float16):
    """Load RE-USE onto the GPU. Downloads NVIDIA's code and weights, at a pinned revision, unless `folder` holds a copy."""
    if folder is None:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(REPO, revision=REVISION, allow_patterns=["config.json", "model.safetensors", "models/*.py"])
    from safetensors.torch import load_file
    provide_mamba()
    if folder not in sys.path:
        sys.path.insert(0, folder)
    from models.generator_SEMamba_time_d4 import SEMamba
    with open(os.path.join(folder, "config.json")) as f:
        model = SEMamba(json.load(f))
    model.load_state_dict(load_file(os.path.join(folder, "model.safetensors")))
    return accelerate(model.cuda().eval(), dtype)


@torch.inference_mode()
def clean(model, x, rate):
    """x: (samples,) float tensor on cuda. The same steps as NVIDIA's inference.py."""
    from models.stfts import mag_phase_istft, mag_phase_stft
    even = lambda v: int(v) + int(v) % 2
    n, hop = even(320 * rate // 8000), even(40 * rate // 8000)
    mag, pha, _ = mag_phase_stft(x[None], n, hop, n, "relu_log1p")
    mag, pha, _ = model(mag, pha)
    silent = (torch.expm1(mag.clamp(min=0)) == 0).float().mean(1)[0] > 0.5
    mag[:, :, silent] = 0
    y = mag_phase_istft(mag, pha, n, hop, n, "relu_log1p")[0]
    return torch.nn.functional.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]


@torch.inference_mode()
def enhance(model, x, rate, piece=10.0, overlap=1.0):
    """Like `clean`, but long recordings are processed in pieces (in seconds) with a crossfade."""
    size, lap = int(piece * rate), int(overlap * rate)
    if len(x) <= size + lap:
        return clean(model, x, rate)
    out, fade = torch.zeros_like(x), torch.linspace(0, 1, lap, device=x.device)
    start = 0
    while True:
        end = len(x) if len(x) - start <= size + lap else start + size
        y = clean(model, x[start:end], rate)
        if start:
            y[:lap] = y[:lap] * fade + out[start:start + lap] * (1 - fade)
        out[start:end] = y
        if end == len(x):
            return out
        start = end - lap

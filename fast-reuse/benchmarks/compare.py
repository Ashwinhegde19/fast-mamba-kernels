"""Linux only: compare with the original model running on kernels-community/mamba-ssm.

python compare.py voice.wav [local copy of this repository]        (16-bit PCM .wav)
"""
import json
import statistics
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from kernels import get_kernel, get_local_kernel
from safetensors.torch import load_file

reuse = get_local_kernel(Path(sys.argv[2])) if len(sys.argv) > 2 else get_kernel(
    "ashwinhegde19/fast-reuse", version=1, trust_remote_code=True)
sys.modules["mamba_ssm"] = get_kernel("kernels-community/mamba-ssm", version=7)
folder = snapshot_download("nvidia/NVIDIA-NemotronLabs-RE-USE", revision="31f82f2efad1095034492f236e8dac9239ba713b",
                           allow_patterns=["config.json", "model.safetensors", "models/*.py"])
sys.path.insert(0, folder)
from models.generator_SEMamba_time_d4 import SEMamba  # noqa: E402

with wave.open(sys.argv[1]) as f:
    rate = f.getframerate()
    x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32).reshape(-1, f.getnchannels())[:, 0] / 32768
x = torch.from_numpy(x.copy()).cuda()
sync, seconds = torch.cuda.synchronize, len(x) / rate


def run(name, model, reference=None):
    y = reuse.clean(model, x, rate)
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(5):
        sync()
        start = time.perf_counter()
        reuse.clean(model, x, rate)
        sync()
        times.append(time.perf_counter() - start)
    t = statistics.median(times)
    text = f"{name:22}{t * 1e3:7.0f} ms  {seconds / t:5.1f}x real time  peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB"
    if reference is not None:
        text += f"  difference {10 * torch.log10(reference.pow(2).sum() / (reference - y).pow(2).sum()):.0f} dB below the signal"
    print(text, flush=True)
    return y


def original():
    model = SEMamba(json.loads((Path(folder) / "config.json").read_text()))
    model.load_state_dict(load_file(Path(folder) / "model.safetensors"))
    return model.cuda().eval()


print(f"{seconds:.1f} s at {rate} Hz on {torch.cuda.get_device_name(0)}")
with torch.inference_mode():
    reference = run("original", original())
    torch.cuda.empty_cache()
    for dtype in (torch.float32, torch.float16):
        run("fast-reuse " + str(dtype)[6:], reuse.accelerate(original(), dtype), reference)
        torch.cuda.empty_cache()

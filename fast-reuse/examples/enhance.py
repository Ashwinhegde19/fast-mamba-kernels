"""Clean up a voice recording:  python enhance.py noisy.wav clean.wav [local copy of this repository]

Reads and writes 16-bit PCM .wav files, 8 to 48 kHz.
"""
import sys
import time
import wave
from pathlib import Path

import numpy as np
import torch
from kernels import get_kernel, get_local_kernel

if len(sys.argv) < 3:
    sys.exit(__doc__)
reuse = get_local_kernel(Path(sys.argv[3])) if len(sys.argv) > 3 else get_kernel(
    "ashwinhegde19/fast-reuse", version=1, trust_remote_code=True)
reuse.full_speed()

with wave.open(sys.argv[1]) as f:
    rate, channels = f.getframerate(), f.getnchannels()
    if f.getsampwidth() != 2:
        sys.exit("Please convert the file to 16-bit PCM .wav first.")
    x = np.frombuffer(f.readframes(f.getnframes()), np.int16).astype(np.float32).reshape(-1, channels) / 32768
model = reuse.load_model()
x = torch.from_numpy(x.T.copy()).cuda()
reuse.clean(model, x[0, :rate], rate)  # compile the kernels before timing
torch.cuda.synchronize()
start = time.perf_counter()
y = torch.stack([reuse.enhance(model, c, rate) for c in x])
torch.cuda.synchronize()
took, length = time.perf_counter() - start, x.shape[1] / rate
with wave.open(sys.argv[2], "wb") as f:
    f.setnchannels(channels)
    f.setsampwidth(2)
    f.setframerate(rate)
    f.writeframes((y.clamp(-1, 1) * 32767).round().short().cpu().numpy().T.tobytes())
print(f"{length:.1f} s of audio cleaned in {took:.2f} s ({length / took:.1f}x real time), saved to {sys.argv[2]}")

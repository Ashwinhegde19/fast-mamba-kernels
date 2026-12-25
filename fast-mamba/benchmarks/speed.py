"""python benchmarks/speed.py [path to a local copy of this repository]"""
import statistics
import sys
import time
from pathlib import Path

import torch
from kernels import get_kernel, get_local_kernel
from transformers import AutoModelForCausalLM

NAME = "state-spaces/mamba-130m-hf"
sync = torch.cuda.synchronize


def ms(f, n=5):
    times = []
    for _ in range(n):
        sync()
        start = time.perf_counter()
        f()
        sync()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times)


k = get_local_kernel(Path(sys.argv[1])) if len(sys.argv) > 1 else get_kernel(
    "ashwinhegde19/fast-mamba", version=1, trust_remote_code=True)
k.full_speed()
model = AutoModelForCausalLM.from_pretrained(sys.argv[2] if len(sys.argv) > 2 else NAME, dtype=torch.float16).cuda().eval()
fm = k.FastMamba(model)
ids = torch.randint(100, 50000, (1, 2048), device="cuda")
fm.generate(ids[:, :16], 8)
for n in (64, 512, 2048):
    print(f"read {n:4} tokens: {ms(lambda: fm.read(ids[0, :n])):6.1f} ms")
step = (ms(lambda: fm.generate(ids[:, :16], 201)) - ms(lambda: fm.generate(ids[:, :16], 1))) / 200
print(f"write one token:  {step:6.2f} ms = {1000 / step:.0f} tokens/s")
prompt = ids[:, :16]
with torch.inference_mode():
    same = torch.equal(fm.generate(prompt, 20), model.generate(
        prompt, max_new_tokens=20, min_new_tokens=20, do_sample=False, pad_token_id=0))
print("same tokens as transformers:", same)

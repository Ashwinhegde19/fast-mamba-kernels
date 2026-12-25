"""Fast inference for NVIDIA RE-USE (SEMamba) speech enhancement on one NVIDIA GPU, on Windows and Linux.

The 60 bidirectional Mamba blocks run on fused CUDA kernels, compiled at run time by PyTorch's own NVRTC. Features stay
in one (frequency, time, channel) array: the kernels walk it along time or frequency, forwards or backwards, so nothing
is flipped or transposed. Both directions share one input and one output matrix product.
"""
import ctypes
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

SOURCE = r"""
typedef unsigned short half_t;
#define ALL 0xffffffffu
#define EACH(k, n) _Pragma("unroll") for (int k = 0; k < (n); ++k)
__device__ __forceinline__ float h2f(half_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ half_t f2h(float f) { half_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
#if HALF
typedef half_t num;
__device__ __forceinline__ float rd(num v) { return h2f(v); }
__device__ __forceinline__ num wr(float v) { return f2h(v); }
// neighbouring channels move in one 16-byte access: single values would cost one cache lookup per thread each
typedef uint4 pack;   // 8 channels
__device__ __forceinline__ pack get8(const num* p) { return *(const uint4*)p; }
__device__ __forceinline__ void open8(const pack& a, float* v) {
    v[0] = h2f(a.x & 0xffff); v[1] = h2f(a.x >> 16); v[2] = h2f(a.y & 0xffff); v[3] = h2f(a.y >> 16);
    v[4] = h2f(a.z & 0xffff); v[5] = h2f(a.z >> 16); v[6] = h2f(a.w & 0xffff); v[7] = h2f(a.w >> 16); }
__device__ __forceinline__ void put8(num* p, const float* v) {
    *(uint4*)p = make_uint4(f2h(v[0]) | (unsigned)f2h(v[1]) << 16, f2h(v[2]) | (unsigned)f2h(v[3]) << 16,
                            f2h(v[4]) | (unsigned)f2h(v[5]) << 16, f2h(v[6]) | (unsigned)f2h(v[7]) << 16); }
typedef uint2 pack4;  // 4 values
__device__ __forceinline__ pack4 get4(const num* p) { return *(const uint2*)p; }
__device__ __forceinline__ void open4(const pack4& a, float* v) {
    v[0] = h2f(a.x & 0xffff); v[1] = h2f(a.x >> 16); v[2] = h2f(a.y & 0xffff); v[3] = h2f(a.y >> 16); }
#else
typedef float num;
__device__ __forceinline__ float rd(num v) { return v; }
__device__ __forceinline__ num wr(float v) { return v; }
struct pack { float4 a, b; };
__device__ __forceinline__ pack get8(const num* p) { pack r; r.a = *(const float4*)p; r.b = *(const float4*)(p + 4); return r; }
__device__ __forceinline__ void open8(const pack& p, float* v) {
    v[0] = p.a.x; v[1] = p.a.y; v[2] = p.a.z; v[3] = p.a.w; v[4] = p.b.x; v[5] = p.b.y; v[6] = p.b.z; v[7] = p.b.w; }
__device__ __forceinline__ void put8(num* p, const float* v) {
    *(float4*)p = make_float4(v[0], v[1], v[2], v[3]); *(float4*)(p + 4) = make_float4(v[4], v[5], v[6], v[7]); }
typedef float4 pack4;
__device__ __forceinline__ pack4 get4(const num* p) { return *(const float4*)p; }
__device__ __forceinline__ void open4(const pack4& a, float* v) { v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; }
#endif
__device__ __forceinline__ float softplus(float t) { return t <= 20.f ? log1pf(expf(t)) : t; }
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float wsum(float v) { for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(ALL, v, k); return v; }
// row of step l of sequence s; sequences are ss rows apart, steps sl rows apart
#define ROW(s, l) ((size_t)(s) * ss + (size_t)(rev ? len - 1 - (l) : (l)) * sl)

// causal width-4 depthwise convolution + silu; each thread walks 8 channels of one sequence, 8 steps at a time
extern "C" __global__ void conv(const num* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                                num* __restrict__ out, int cx, int co, int D, int seqs, int len, int ss, int sl, int rev) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x, d = g % (D / 8) * 8, s = g / (D / 8);
    if (s >= seqs) return;
    float k[8][4], c[8], h0[8], h1[8], h2[8];
    EACH(i, 8) { c[i] = b[d + i]; h0[i] = h1[i] = h2[i] = 0.f; EACH(j, 4) k[i][j] = w[(d + i) * 4 + j]; }
    pack now[8], next[8];
    EACH(i, 8) next[i] = get8(x + ROW(s, min(i, len - 1)) * cx + d);
    for (int l0 = 0; l0 < len; l0 += 8) {
        EACH(i, 8) now[i] = next[i];
        if (l0 + 8 < len) EACH(i, 8) next[i] = get8(x + ROW(s, min(l0 + 8 + i, len - 1)) * cx + d);
        EACH(i, 8) if (l0 + i < len) {
            float v[8], o[8];
            open8(now[i], v);
            EACH(j, 8) {
                o[j] = silu(c[j] + k[j][0] * h0[j] + k[j][1] * h1[j] + k[j][2] * h2[j] + k[j][3] * v[j]);
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = v[j];
            }
            put8(out + ROW(s, l0 + i) * co + d, o);
        }
    }
}

// Selective scan with the time-step projection and the gate built in. 128 threads own 16 channels of one sequence, two
// states each, 64 steps at a time. Waiting for memory is the bottleneck, so each chunk is requested in one go, one chunk
// ahead. Steps past the end get t = x = 0, which leaves the state unchanged.
#define SPT 2
#define SCALE 0.03125f   // the output only feeds a layer norm, which cancels it; float16 would overflow without it
#define G (NS / SPT)
#define R (128 / G)
#define H (R / 2)
#define AT(row, step) ((row) * 65 + (step))
#define FLY(h) if (G > h) { EACH(j, h) { const bool up = n & h; const float p = y[j % G], w = y[(j + h) % G]; \
                                         y[j % G] = (up ? w : p) + __shfl_xor_sync(ALL, up ? p : w, h); } }
struct Chunk { pack u[H / 8], z[H / 8]; pack4 m[NS / 4], q[RK / 4]; };
extern "C" __global__ void scan(
    const num* __restrict__ u, const num* __restrict__ z, const num* __restrict__ P, const float* __restrict__ W,
    const float* __restrict__ bias, const float* __restrict__ A, const float* __restrict__ Dv, num* __restrict__ out,
    int cu, int cz, int co, int D, int len, int ss, int sl, int rev)
{
    __align__(16) __shared__ float sB[G * 65 * SPT], sC[G * 65 * SPT];
    __shared__ float sT[R * 65], sX[R * 65], sY[R * 65];
    const int tid = threadIdx.x, me = tid & 63, half = tid >> 6, n = tid % G, r = tid / G, per = D / R;
    const int s_ = blockIdx.x / per, d0 = (blockIdx.x % per) * R, mine = d0 + half * H, cp = RK + 2 * NS;
    float a[SPT], s[SPT], y[G], w[H][RK], db[H], dv[H];
    EACH(k, SPT) { s[k] = 0.f; a[k] = A[(d0 + r) * NS + n * SPT + k]; }
    EACH(k, H) { db[k] = bias[mine + k]; dv[k] = Dv[mine + k]; EACH(j, RK) w[k][j] = W[(mine + k) * RK + j]; }
    Chunk now, next;
#define FETCH(c_, l0_) { const size_t q = ROW(s_, min((l0_) + me, len - 1));                          \
        EACH(k, H / 8) { c_.u[k] = get8(u + q * cu + mine + k * 8); c_.z[k] = get8(z + q * cz + mine + k * 8); } \
        EACH(k, RK / 4) c_.q[k] = get4(P + q * cp + k * 4);                                            \
        EACH(k, NS / 4) c_.m[k] = get4(P + q * cp + RK + half * NS + k * 4); }
    FETCH(next, 0)
    for (int l0 = 0; l0 < len; l0 += 64) {
        now = next;
        const bool in = l0 + me < len;
        float m[NS], e[RK], x[H], o[H];
        EACH(k, NS / 4) open4(now.m[k], m + k * 4);
        EACH(k, RK / 4) open4(now.q[k], e + k * 4);
        EACH(k, H / 8) open8(now.u[k], x + k * 8);
        EACH(k, NS) { const int q = ((k / SPT) * 65 + me) * SPT + k % SPT; if (half) sC[q] = m[k]; else sB[q] = m[k]; }
        EACH(k, H) {
            float t = db[k];
            EACH(j, RK) t += w[k][j] * e[j];
            sX[AT(k + half * H, me)] = in ? x[k] : 0.f;
            sT[AT(k + half * H, me)] = in ? softplus(t) : 0.f;
        }
        if (l0 + 64 < len) FETCH(next, l0 + 64)
        __syncthreads();
        const int stop = min(64, len - l0);
        for (int i = 0; i < stop; i += G) {
            EACH(j, G) {
                const float t = sT[AT(r, i + j)], tx = t * sX[AT(r, i + j)];
                const int q = (n * 65 + i + j) * SPT;
                y[j] = 0.f;
                EACH(k, SPT) { s[k] = exp2f(t * a[k]) * s[k] + sB[q + k] * tx; y[j] += s[k] * sC[q + k]; }
            }
            FLY(16) FLY(8) FLY(4) FLY(2) FLY(1)   // butterfly exchange: lane n ends up with the full sum for step i + n
            sY[AT(r, i + n)] = y[0];
        }
        __syncthreads();
        if (in) {
            const size_t q = ROW(s_, l0 + me) * co + mine;
            EACH(k, H / 8) open8(now.z[k], o + k * 8);
            EACH(k, H) { const int c = AT(k + half * H, me); o[k] = (sY[c] + dv[k] * sX[c]) * silu(o[k]) * SCALE; }
            EACH(k, H / 8) put8(out + q + k * 8, o + k * 8);
        }
        __syncthreads();
    }
}

// x += layernorm(m) over 64 channels; xh is a copy of x in the working precision
extern "C" __global__ void norm_add(float* __restrict__ x, const num* __restrict__ m, const float* __restrict__ w,
                                    const float* __restrict__ b, num* __restrict__ xh, float eps, int rows) {
    const int lane = threadIdx.x & 31, r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (r >= rows) return;
    const size_t q = (size_t)r * 64 + lane * 2;
    const float v0 = rd(m[q]), v1 = rd(m[q + 1]), x0 = x[q], x1 = x[q + 1];
    const float mean = wsum(v0 + v1) / 64, e0 = v0 - mean, e1 = v1 - mean;
    const float g = rsqrtf(wsum(e0 * e0 + e1 * e1) / 64 + eps);
    const float o0 = x0 + e0 * g * w[lane * 2] + b[lane * 2], o1 = x1 + e1 * g * w[lane * 2 + 1] + b[lane * 2 + 1];
    x[q] = o0; x[q + 1] = o1;
#if HALF
    xh[q] = wr(o0); xh[q + 1] = wr(o1);
#endif
}
"""
NAMES = ["conv", "scan", "norm_add"]
LOG2E = 1.4426950408889634
SCALE = 0.03125
_modules = {}


def kernels(ns, rank, half):
    key = (ns, rank, half, torch.cuda.current_device())
    if key not in _modules:
        from torch.cuda import _utils as u
        from torch.utils import cpp_extension as ext
        home = ext.CUDA_HOME
        if home is None:  # PyTorch wants a toolkit path for headers; this source includes none, so any folder will do
            ext.CUDA_HOME = os.path.dirname(os.path.abspath(__file__))
        try:
            code, _ = u._nvrtc_compile(SOURCE, "scan", nvcc_options=[
                f"-DNS={ns}", f"-DRK={rank}", f"-DHALF={int(half)}", "--use_fast_math"])
        finally:
            ext.CUDA_HOME = home
        _modules[key] = u._cuda_load_module(code, NAMES)
    return _modules[key]


def launch(kernel, blocks, block, args):
    vals = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
            else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
    ptrs = (ctypes.c_void_p * len(vals))(*[ctypes.addressof(v) for v in vals])
    u = torch.cuda._utils
    u._check_cuda(u._get_gpu_runtime_library().cuLaunchKernel(
        kernel.func, blocks, 1, 1, block, 1, 1, 0, torch.cuda.current_stream()._as_parameter_, ptrs, None))


class Mamba(nn.Module):
    """Holds the weights of a mamba_ssm.Mamba layer, so RE-USE loads where mamba_ssm cannot be installed."""

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        d, rank = expand * d_model, -(-d_model // 16)
        self.in_proj = nn.Linear(d_model, 2 * d, bias=False)
        self.conv1d = nn.Conv1d(d, d, d_conv, groups=d, padding=d_conv - 1)
        self.x_proj = nn.Linear(d, rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(rank, d)
        self.A_log = nn.Parameter(torch.zeros(d, d_state))
        self.D = nn.Parameter(torch.ones(d))
        self.out_proj = nn.Linear(d, d_model, bias=False)

    def forward(self, x):
        raise RuntimeError("call fast_reuse.accelerate(model) first")


def provide_mamba():
    """Let `from mamba_ssm import Mamba` work without mamba_ssm. Call before importing RE-USE's model code."""
    if "mamba_ssm" not in sys.modules:
        sys.modules["mamba_ssm"] = types.ModuleType("mamba_ssm")
        sys.modules["mamba_ssm"].Mamba = Mamba


class Block:
    """One bidirectional MambaBlock with both directions merged."""

    def __init__(self, blk, dtype):
        f, b = blk.forward_blocks, blk.backward_blocks
        self.D, self.N = f.A_log.shape
        self.rank = f.dt_proj.weight.shape[1]
        if self.N != 16 or self.D % 16 or self.rank % 4 or f.conv1d.kernel_size != (4,):
            raise ValueError("unsupported Mamba settings")
        self.inp = torch.cat([f.in_proj.weight, b.in_proj.weight]).to(dtype)
        w1, w2 = blk.output_proj.weight.float().chunk(2, 1)
        # proj([fw + x, bw + x]) = (w1 Of) yf + (w2 Ob) yb + (w1 + w2) x + bias
        self.out = torch.cat([w1 @ f.out_proj.weight.float(), w2 @ b.out_proj.weight.float()], 1).to(dtype).t().contiguous()
        self.skip, self.bias = ((w1 + w2) * SCALE).to(dtype), (blk.output_proj.bias.float() * SCALE).to(dtype)
        self.nw, self.nb, self.eps = blk.norm.weight.float(), blk.norm.bias.float(), float(blk.norm.eps) * SCALE ** 2
        self.dirs = [dict(cw=m.conv1d.weight.float().contiguous(), cb=m.conv1d.bias.float(), par=m.x_proj.weight.to(dtype),
                          W=m.dt_proj.weight.float(), b=m.dt_proj.bias.float(),
                          A=(-torch.exp(m.A_log.float()) * LOG2E).contiguous(), D=m.D.float()) for m in (f, b)]

    def __call__(self, x, xh, seqs, length, ss, sl):
        """x: (rows, 64) float32, updated in place; xh: the same in the working precision."""
        k, D, rows = kernels(self.N, self.rank, xh.dtype == torch.float16), self.D, x.shape[0]
        xz = F.linear(xh, self.inp)                       # x forward, z forward, x backward, z backward
        y = torch.empty(rows, 2 * D, device=x.device, dtype=xh.dtype)
        for i, w in enumerate(self.dirs):
            c = torch.empty(rows, D, device=x.device, dtype=xh.dtype)
            launch(k["conv"], -(-seqs * (D // 8) // 128), 128, [xz[:, 2 * i * D:], w["cw"], w["cb"], c, 4 * D, D, D, seqs, length, ss, sl, i])
            p = F.linear(c, w["par"])
            launch(k["scan"], seqs * (D * (self.N // 2) // 128), 128,
                   [c, xz[:, (2 * i + 1) * D:], p, w["W"], w["b"], w["A"], w["D"], y[:, i * D:], D, 4 * D, 2 * D, D, length, ss, sl, i])
        del xz, c, p
        m = torch.addmm(F.linear(xh, self.skip, self.bias), y, self.out)
        launch(k["norm_add"], -(-rows // 4), 128, [x, m, self.nw, self.nb, xh, self.eps, rows])


def norm(m, x):
    """InstanceNorm2d on float16 input, with the statistics and weights in float32."""
    return F.instance_norm(x, weight=m.weight.float(), bias=m.bias.float(), eps=m.eps)


def stage(seq, x, out=None):
    """convolution, instance norm, PReLU"""
    x = norm(seq[1], seq[0](x))
    x = F.prelu(x, seq[2].weight)
    if out is None:
        return x
    out.copy_(x)
    return out


def dense(block, x):
    """DenseBlock with every layer's features written into one buffer, back to front, instead of concatenated."""
    b, c, h, w = x.shape
    n = block.depth
    if b != 1:  # channel slices are only contiguous for a single item
        return torch.cat([dense(block, x[i:i + 1]) for i in range(b)])
    buf = torch.empty(1, n * c, h, w, device=x.device, dtype=x.dtype)
    buf[:, (n - 1) * c:] = x
    del x
    for i in range(n - 1):
        stage(block.dense_block[i], buf[:, (n - 1 - i) * c:], buf[:, (n - 2 - i) * c:(n - 1 - i) * c])
    return stage(block.dense_block[n - 1], buf)


def accelerate(model, dtype=torch.float16):
    """Replace the Mamba blocks of a RE-USE model (on cuda, eval mode) with the fused kernels. Inference only."""
    with torch.no_grad():
        blocks = [(Block(b.time_mamba, dtype), Block(b.freq_mamba, dtype)) for b in model.TSMamba]

    class Fused(nn.Module):
        @torch.no_grad()
        def forward(self, x):
            b, c, t, f = x.shape
            x = x.permute(0, 3, 2, 1).contiguous().float()              # (batch, freq, time, channel)
            for i in range(b):
                r = x[i].view(f * t, c)
                h = r.to(dtype) if dtype != torch.float32 else r
                for time, freq in blocks:
                    time(r, h, f, t, t, 1)
                    freq(r, h, t, f, 1, t)
            return x.permute(0, 3, 2, 1).to(dtype).contiguous()

    enc, mag, pha = model.dense_encoder, model.mask_decoder, model.phase_decoder
    for part in (enc, mag, pha):
        for m in part.modules():
            if isinstance(m, (nn.Conv2d, nn.PReLU)):
                m.to(dtype)

    def encode(x):
        return stage(enc.dense_conv_2, dense(enc.dense_block, stage(enc.dense_conv_1, x.to(dtype))))

    def up(part, x):
        x = stage(part.up_conv1, dense(part.dense_block, x))
        return stage(part.up_conv2, x.permute(0, 1, 3, 2)).permute(0, 1, 3, 2)

    def last(conv, x):  # 1x1 convolution to one channel, summed in float32
        w = conv.weight.float().view(-1)
        return torch.einsum("bcij,c->bij", x.float(), w)[:, None] + conv.bias.float()

    def decode_phase(x):
        x = up(pha, x)
        return torch.atan2(last(pha.phase_conv_i, x), last(pha.phase_conv_r, x))

    enc.forward, pha.forward = encode, decode_phase
    mag.forward = lambda x: last(mag.final_conv, up(mag, x))
    model.TSMamba = nn.ModuleList([Fused()])
    return model

"""Fast Mamba-1 inference on one NVIDIA GPU: fused CUDA kernels compiled at run time by PyTorch's own NVRTC.

    fm = FastMamba(model)              # transformers MambaForCausalLM, float16, on cuda
    ids = fm.generate(input_ids, 100)  # greedy, batch size 1

Reading a prompt uses one selective-scan launch per layer. Writing a token uses four launches per layer,
recorded in a CUDA graph so the CPU issues a single call per token.
"""
import ctypes
import os

import torch
import torch.nn.functional as F

SOURCE = r"""
typedef unsigned short half_t;
#define ALL 0xffffffffu
#define LOG2E 1.4426950408889634f
__device__ __forceinline__ float h2f(half_t h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ half_t f2h(float f) { half_t h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ float lo(unsigned v) { return h2f((half_t)(v & 0xffffu)); }
__device__ __forceinline__ float hi(unsigned v) { return h2f((half_t)(v >> 16)); }
__device__ __forceinline__ float softplus(float t) { return t <= 20.f ? log1pf(expf(t)) : t; }
__device__ __forceinline__ float silu(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float wsum(float v) {
    for (int k = 16; k; k >>= 1) v += __shfl_xor_sync(ALL, v, k);
    return v; }

#if IN_HALF
typedef half_t in_t;  __device__ __forceinline__ float rd(const in_t* p) { return h2f(*p); }
#else
typedef float in_t;   __device__ __forceinline__ float rd(const in_t* p) { return *p; }
#endif
#if OUT_HALF
typedef half_t out_t; __device__ __forceinline__ out_t wr(float f) { return f2h(f); }
#else
typedef float out_t;  __device__ __forceinline__ out_t wr(float f) { return f; }
#endif

// ---- reading: u, dt, z, out (batch, D, len); B, C (batch, NS, len); A = -exp(A_log) * log2(e)
// A block of 128 threads owns R rows and walks the sequence 64 steps at a time; each half fetches half the inputs. Waiting for memory, not arithmetic, is
// the bottleneck, so every load of a chunk is issued back to back before any is used, and the next chunk is requested
// before the current one is walked. Steps past the end get t = x = 0, which leaves the state unchanged.
#define G (NS / SPT)
#define R (128 / G)
#define AT(row, step) ((row) * 65 + (step))   // 65, not 64, so that lanes on different rows use different banks
#define EACH(k, n) _Pragma("unroll") for (int k = 0; k < (n); ++k)
#define FLY(h) if (G > h) { EACH(j, h) { const bool up = n & h; const float p = y[j % G], w = y[(j + h) % G]; \
                                         y[j % G] = (up ? w : p) + __shfl_xor_sync(ALL, up ? p : w, h); } }
#define H (R / 2)
struct Chunk { in_t u[H], t[H], z[H], b[NS / 2], c[NS / 2]; };
extern "C" __global__ void scan(
    const in_t* __restrict__ u, const in_t* __restrict__ dt, const in_t* __restrict__ B, const in_t* __restrict__ C,
    const in_t* __restrict__ z, const float* __restrict__ A, const float* __restrict__ D,
    const float* __restrict__ bias, out_t* __restrict__ out, float* __restrict__ state, int channels, int len)
{
    __align__(16) __shared__ float sB[G * 65 * SPT], sC[G * 65 * SPT];
    __shared__ float sT[R * 65], sX[R * 65], sY[R * 65];
    const int tid = threadIdx.x, me = tid & 63, top = (tid >> 6) * (R / 2), n = tid % G, r = tid / G, per = (channels + R - 1) / R;
    const int b = blockIdx.x / per, d0 = (blockIdx.x % per) * R, rows = min(R, channels - d0);
    const size_t bo = (size_t)b * NS * len, base = ((size_t)b * channels + d0) * len;
    const int ar = d0 + min(r, rows - 1);
    float a[SPT], s[SPT], y[G];
    EACH(k, SPT) { s[k] = 0.f; a[k] = A[ar * NS + n * SPT + k]; }
    Chunk now, next;
#define FETCH(c_, l0_) { const size_t at = min((l0_) + me, len - 1);                                             \
        EACH(k, NS / 2) { const int m = k + (tid >> 6) * (NS / 2); c_.b[k] = B[bo + (size_t)m * len + at]; c_.c[k] = C[bo + (size_t)m * len + at]; }          \
        EACH(k, H) { const size_t q = base + (size_t)min(k + top, rows - 1) * len + at; c_.u[k] = u[q]; c_.t[k] = dt[q]; c_.z[k] = z[q]; } }
    FETCH(next, 0)
    for (int l0 = 0; l0 < len; l0 += 64) {
        now = next;
        const bool in = l0 + me < len;
        EACH(k, NS / 2) { const int m = k + (tid >> 6) * (NS / 2), q = ((m / SPT) * 65 + me) * SPT + m % SPT; sB[q] = rd(&now.b[k]); sC[q] = rd(&now.c[k]); }
        EACH(k, H) { sX[AT(k + top, me)] = in ? rd(&now.u[k]) : 0.f;
                     sT[AT(k + top, me)] = in ? softplus(rd(&now.t[k]) + bias[d0 + min(k + top, rows - 1)]) : 0.f; }
        if (l0 + 64 < len) FETCH(next, l0 + 64)
        __syncthreads();
        for (int i = 0; i < 64; i += G) {
            EACH(j, G) {
                const float t = sT[AT(r, i + j)], tx = t * sX[AT(r, i + j)];
                const int q = (n * 65 + i + j) * SPT;
                float bv[SPT], cv[SPT];
#if SPT == 4
                *(float4*)bv = *(const float4*)(sB + q); *(float4*)cv = *(const float4*)(sC + q);
#else
                EACH(k, SPT) { bv[k] = sB[q + k]; cv[k] = sC[q + k]; }
#endif
                y[j] = 0.f;
                EACH(k, SPT) { s[k] = exp2f(t * a[k]) * s[k] + bv[k] * tx; y[j] += s[k] * cv[k]; }
            }
            FLY(16) FLY(8) FLY(4) FLY(2) FLY(1)   // butterfly exchange: lane n ends up with the full sum for step i + n
            sY[AT(r, i + n)] = y[0];
        }
        __syncthreads();
        if (in) EACH(k, H) if (k + top < rows)
            out[base + (size_t)(k + top) * len + l0 + me] = wr((sY[AT(k + top, me)] + D[d0 + k + top] * sX[AT(k + top, me)]) * silu(rd(&now.z[k])));
        __syncthreads();
    }
    if (r < rows) EACH(k, SPT) state[((size_t)b * channels + d0 + r) * NS + n * SPT + k] = s[k];
}
// x += add (if given), then h = rmsnorm(x) * nw; x, add, h (dim, len). 256 threads take 64 steps, a quarter of dim each.
extern "C" __global__ void add_norm(float* __restrict__ x, const half_t* __restrict__ add, const half_t* __restrict__ nw,
                                half_t* __restrict__ h, float eps, int dim, int len, int has_add) {
    __shared__ float part[4 * 64];
    const int me = threadIdx.x & 63, q = threadIdx.x >> 6, at = blockIdx.x * 64 + me, k0 = q * (dim / 4), k1 = k0 + dim / 4;
    const bool in = at < len;
    float sq = 0.f;
    if (in) for (int k = k0; k < k1; k += 16) {
        float v[16]; half_t a[16];
        EACH(j, 16) v[j] = x[(size_t)(k + j) * len + at];
        if (has_add) {
            EACH(j, 16) a[j] = add[(size_t)(k + j) * len + at];
            EACH(j, 16) { v[j] += h2f(a[j]); x[(size_t)(k + j) * len + at] = v[j]; }
        }
        EACH(j, 16) sq += v[j] * v[j];
    }
    part[threadIdx.x] = sq;
    __syncthreads();
    const float scale = rsqrtf((part[me] + part[64 + me] + part[128 + me] + part[192 + me]) / dim + eps);
    if (in) for (int k = k0; k < k1; k += 16) {
        float v[16]; half_t w[16];
        EACH(j, 16) { v[j] = x[(size_t)(k + j) * len + at]; w[j] = nw[k + j]; }
        EACH(j, 16) h[(size_t)(k + j) * len + at] = f2h(v[j] * scale * h2f(w[j]));
    }
}
// causal width-4 depthwise convolution + silu; u, c (D, len)
extern "C" __global__ void conv(const half_t* __restrict__ u, const half_t* __restrict__ cw, const half_t* __restrict__ cb,
                                half_t* __restrict__ c, int D, int len) {
    const long long g = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= (long long)D * len) return;
    const int d = g / len, l = g % len;
    float v = h2f(cb[d]);
    #pragma unroll
    for (int k = 0; k < 4; ++k) if (l - 3 + k >= 0) v += h2f(cw[d * 4 + k]) * h2f(u[g - 3 + k]);
    c[g] = f2h(silu(v));
}

// ---- writing: one warp computes one matrix row. Columns must be a multiple of 256.
#define ROW const int lane = threadIdx.x & 31, r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
__device__ __forceinline__ float dot(const half_t* w, const float* x, int cols, int lane) {
    float a = 0.f;
    for (int c = lane * 8; c < cols; c += 256) {
        const uint4 v = *(const uint4*)(w + c); const float4 p = *(const float4*)(x + c), q = *(const float4*)(x + c + 4);
        a += lo(v.x) * p.x + hi(v.x) * p.y + lo(v.y) * p.z + hi(v.y) * p.w + lo(v.z) * q.x + hi(v.z) * q.y + lo(v.w) * q.z + hi(v.w) * q.w;
    }
    return wsum(a);
}
// dot(w, rmsnorm(x)): the norm's scale is a common factor, so both sums are taken in one pass
__device__ __forceinline__ float ndot(const half_t* w, const float* x, const half_t* nw, float eps, int cols, int lane) {
    float a = 0.f, sq = 0.f;
    for (int c = lane * 8; c < cols; c += 256) {
        const uint4 v = *(const uint4*)(w + c), m = *(const uint4*)(nw + c);
        const float4 p = *(const float4*)(x + c), q = *(const float4*)(x + c + 4);
        a += lo(v.x) * p.x * lo(m.x) + hi(v.x) * p.y * hi(m.x) + lo(v.y) * p.z * lo(m.y) + hi(v.y) * p.w * hi(m.y)
           + lo(v.z) * q.x * lo(m.z) + hi(v.z) * q.y * hi(m.z) + lo(v.w) * q.z * lo(m.w) + hi(v.w) * q.w * hi(m.w);
        sq += p.x * p.x + p.y * p.y + p.z * p.z + p.w * p.w + q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    }
    return wsum(a) * rsqrtf(wsum(sq) / cols + eps);
}
extern "C" __global__ void embed(const half_t* E, const long long* tok, float* x, int dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < dim) x[i] = h2f(E[(size_t)*tok * dim + i]);
}
// norm + input projection + convolution + silu
extern "C" __global__ void step_in(const half_t* W, const float* x, const half_t* nw, const half_t* cw, const half_t* cb,
                                   float* hist, float* c, float* z, float eps, int dim, int D) {
    ROW if (r >= 2 * D) return;
    const float v = ndot(W + (size_t)r * dim, x, nw, eps, dim, lane);
    if (lane) return;
    if (r >= D) { z[r - D] = silu(v); return; }
    float* h = hist + r * 3; const half_t* k = cw + r * 4;
    c[r] = silu(h2f(k[0]) * h[0] + h2f(k[1]) * h[1] + h2f(k[2]) * h[2] + h2f(k[3]) * v + h2f(cb[r]));
    h[0] = h[1]; h[1] = h[2]; h[2] = v;
}
// projection to time step, B and C
extern "C" __global__ void step_par(const half_t* W, const float* c, float* p, int D, int rows) {
    ROW if (r >= rows) return;
    const float v = dot(W + (size_t)r * D, c, D, lane);
    if (!lane) p[r] = v;
}
// time step projection + state update + gate
extern "C" __global__ void step_ssm(const half_t* W, const float* p, const float* bias, const float* A, const float* Dv,
                                    const float* c, const float* z, float* state, float* o, int D, int rank) {
    ROW if (r >= D) return;
    float t = 0.f;
    for (int j = lane; j < rank; j += 32) t += h2f(W[(size_t)r * rank + j]) * p[j];
    t = softplus(wsum(t) + bias[r]);
    float y = 0.f;
    if (lane < NS) {
        float* sp = state + r * NS + lane;
        const float s = exp2f(t * A[r * NS + lane]) * *sp + t * p[rank + lane] * c[r];
        *sp = s; y = s * p[rank + NS + lane];
    }
    y = wsum(y);
    if (!lane) o[r] = (y + Dv[r] * c[r]) * z[r];
}
// output projection + residual
extern "C" __global__ void step_out(const half_t* W, const float* o, float* x, int D, int dim) {
    ROW if (r >= dim) return;
    const float v = dot(W + (size_t)r * D, o, D, lane);
    if (!lane) x[r] += v;
}
extern "C" __global__ void head(const half_t* W, const float* x, const half_t* nw, float* logits, float eps, int dim, int vocab) {
    ROW if (r >= vocab) return;
    const float v = ndot(W + (size_t)r * dim, x, nw, eps, dim, lane);
    if (!lane) logits[r] = v;
}
"""
NAMES = ["scan", "add_norm", "conv", "embed", "step_in", "step_par", "step_ssm", "step_out", "head"]
BLOCK = 128
LOG2E = 1.4426950408889634
_modules = {}


def states_per_thread(ns):
    return 2  # fastest on an RTX 3050 among 1, 2, 4 and 8


def kernels(ns, in_half=True, out_half=True):
    spt = states_per_thread(ns)
    key = (ns, spt, in_half, out_half, torch.cuda.current_device())
    if key not in _modules:
        from torch.cuda import _utils as u
        from torch.utils import cpp_extension as ext
        home = ext.CUDA_HOME
        if home is None:  # PyTorch wants a toolkit path for headers; this source includes none, so any folder will do
            ext.CUDA_HOME = os.path.dirname(os.path.abspath(__file__))
        try:
            code, _ = u._nvrtc_compile(SOURCE, "scan", nvcc_options=[
                f"-DNS={ns}", f"-DSPT={spt}", f"-DIN_HALF={int(in_half)}", f"-DOUT_HALF={int(out_half)}", "--use_fast_math"])
        finally:
            ext.CUDA_HOME = home
        _modules[key] = u._cuda_load_module(code, NAMES)
    return _modules[key]


class Launch:
    """A kernel call with its arguments packed once, so repeating it costs only the driver call."""

    def __init__(self, kernel, threads, args, block=BLOCK):
        self.keep, self.func, self.block, self.grid = args, kernel.func, block, (threads + block - 1) // block
        self.vals = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor)
                     else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args]
        self.ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(v) for v in self.vals])
        self.lib = torch.cuda._utils._get_gpu_runtime_library()

    def __call__(self, stream):
        err = self.lib.cuLaunchKernel(self.func, self.grid, 1, 1, self.block, 1, 1, 0, stream, self.ptrs, None)
        if err:
            torch.cuda._utils._check_cuda(err)


def scan(u, dt, A, B, C, D, z, bias, out_half=True):
    """u, dt, z: (b, d, l); B, C: (b, n, l); A = -exp(A_log). Returns output (b, d, l) and final state (b, d, n)."""
    (b, d, l), n = u.shape, A.shape[-1]
    assert u.dtype in (torch.float16, torch.float32) and 8 <= n <= 32 and n & (n - 1) == 0
    i = [t.to(u.dtype).contiguous() for t in (u, dt, B, C, z)]
    out = torch.empty(b, d, l, device=u.device, dtype=torch.float16 if out_half else torch.float32)
    state = torch.empty(b, d, n, device=u.device)
    rows = 128 * states_per_thread(n) // n  # per block of 128 threads; a block never spans two batch items
    Launch(kernels(n, u.dtype == torch.float16, out_half)["scan"], b * ((d + rows - 1) // rows) * 128,
           [*i, (A.float() * LOG2E).contiguous(), D.float(), bias.float(), out, state, d, l], block=128)(
               torch.cuda.current_stream()._as_parameter_)
    return out, state


class FastMamba:
    def __init__(self, model):
        cfg, bb = model.config, model.backbone
        E = bb.embeddings.weight
        ok = (E.dtype == torch.float16 and E.is_cuda and cfg.conv_kernel == 4 and cfg.hidden_act == "silu"
              and not cfg.use_bias and cfg.use_conv_bias and cfg.hidden_size % 256 == 0
              and cfg.intermediate_size % 256 == 0 and 8 <= cfg.state_size <= 32 and cfg.state_size & (cfg.state_size - 1) == 0)
        if not ok:
            raise ValueError("FastMamba needs a float16 CUDA Mamba-1 model with standard settings")
        self.dim, self.D, self.N, self.rank = cfg.hidden_size, cfg.intermediate_size, cfg.state_size, int(cfg.time_step_rank)
        self.eps, self.E, self.H, self.nf = float(cfg.layer_norm_epsilon), E, model.lm_head.weight, bb.norm_f.weight
        dev, D, N = E.device, self.D, self.N
        z = lambda *s: torch.zeros(*s, device=dev)
        self.x, self.logits, self.tok = z(self.dim), z(self.H.shape[0]), torch.zeros((), dtype=torch.long, device=dev)
        c, gate, p, o = z(D), z(D), z(self.rank + 2 * N), z(D)
        k = kernels(N)
        self.layers, self.calls = [], [Launch(k["embed"], self.dim, [E, self.tok, self.x, self.dim])]
        for blk in bb.layers:
            m = blk.mixer
            L = dict(nw=blk.norm.weight, inp=m.in_proj.weight, cw=m.conv1d.weight.contiguous(), cb=m.conv1d.bias,
                     par=m.x_proj.weight, dt=m.dt_proj.weight, bias=m.dt_proj.bias.float(), out=m.out_proj.weight,
                     A=-torch.exp(m.A_log.float()), D=m.D.float(), hist=z(D, 3), state=z(D, N))
            L = {a: t.detach() for a, t in L.items()}
            self.layers.append(L)
            self.calls += [
                Launch(k["step_in"], 2 * D * 32, [L["inp"], self.x, L["nw"], L["cw"], L["cb"], L["hist"], c, gate, self.eps, self.dim, D]),
                Launch(k["step_par"], (self.rank + 2 * N) * 32, [L["par"], c, p, D, self.rank + 2 * N]),
                Launch(k["step_ssm"], D * 32, [L["dt"], p, L["bias"], (L["A"] * LOG2E).contiguous(), L["D"], c, gate, L["state"], o, D, self.rank]),
                Launch(k["step_out"], self.dim * 32, [L["out"], o, self.x, D, self.dim])]
        self.head = Launch(k["head"], self.H.shape[0] * 32, [self.H, self.x, self.nf, self.logits, self.eps, self.dim, self.H.shape[0]])
        self.graph = None

    def _step(self):
        s = torch.cuda.current_stream()._as_parameter_
        for c in self.calls:
            c(s)
        self.head(s)
        self.tok.copy_(self.logits.argmax())

    @torch.inference_mode()
    def read(self, ids):
        """Process a prompt (1-D ids), leaving every layer's state ready and the next token chosen."""
        # everything stays (features, length), so no large tensor is ever transposed
        x, r, N = F.embedding(ids, self.E).t().float().contiguous(), self.rank, self.N
        h = torch.empty(self.dim, ids.numel(), device=x.device, dtype=torch.float16)
        add = None
        n, s = ids.numel(), torch.cuda.current_stream()._as_parameter_
        for L in self.layers:
            Launch(kernels(N)["add_norm"], (n + 63) // 64 * 256,
                   [x, h if add is None else add, L["nw"], h, self.eps, self.dim, n, int(add is not None)], block=256)(s)
            u, z = (L["inp"] @ h).chunk(2)
            L["hist"].copy_(F.pad(u[:, -3:].float(), (3 - min(n, 3), 0)))
            c = torch.empty_like(u)
            Launch(kernels(N)["conv"], self.D * n, [u, L["cw"], L["cb"], c, self.D, n])(s)
            p = L["par"] @ c
            o, st = scan(c[None], (L["dt"] @ p[:r])[None], L["A"], p[None, r:r + N], p[None, r + N:], L["D"], z[None], L["bias"])
            L["state"].copy_(st[0])
            add = L["out"] @ o[0]
        self.x.copy_(x[:, -1] + add[:, -1])
        self.head(torch.cuda.current_stream()._as_parameter_)
        self.tok.copy_(self.logits.argmax())

    @torch.inference_mode()
    def write(self):
        """Feed the chosen token back in and choose the next one."""
        if self.graph is None:
            keep = [t.clone() for L in self.layers for t in (L["hist"], L["state"])] + [self.tok.clone()]
            live = [t for L in self.layers for t in (L["hist"], L["state"])] + [self.tok]
            self._step()  # warm up outside the recording, then put the state back
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._step()
            for a, b in zip(live, keep):
                a.copy_(b)
            self.graph = g
        self.graph.replay()

    def generate(self, input_ids, max_new_tokens, eos=None):
        ids = input_ids.reshape(-1)
        self.read(ids)
        new = [self.tok.item()]
        while len(new) < max_new_tokens and new[-1] != eos:
            self.write()
            new.append(self.tok.item())
        return torch.cat([ids, torch.tensor(new, device=ids.device)])[None]

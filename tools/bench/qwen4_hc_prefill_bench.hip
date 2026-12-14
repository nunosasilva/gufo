// HC combine + residual prefill section (Qwen4-35B-A3B / qwen4exp) on
// gfx1151: the two combines and the arms `ay1` pre-registered.
//
// `ay1` maps the HC section at 17.4 % of a prefill pass's kernel time (20.8 %
// of the wall) and prices its two combines on the true bytes: K1
// (HcCombineVec4Kernel, __half residual, defer + inject) 78.5 ms at 213 GB/s
// = 89 % of the DRAM ceiling, K2 (HcCombineMoeF16Kernel, MoE epilogue +
// deferred residual + next norm + inject) 190.1 ms at 188 GB/s = 79 %. The
// remaining loss is 107.4 GB of L2 constant re-reads per 8,192 rows (`gamma`
// 21.5 GB + `inject_w` 85.9 GB, read once per token) plus K1's 33 KB
// inject-transpose LDS capping it at one block per CU.
//
// What is reproduced, and what is not:
//   * Both `__global__`s below are copied **verbatim** from
//     `src/families/qwen/qwen4exp_engine/rocm/kernels.hip.cpp`
//     (HcCombineVec4Kernel 504-683, HcCombineMoeF16Kernel 693-930,
//     HcInjectPart 419-471), with their helpers (InjectParts, LoadRes4,
//     StoreRes4, Bf16Bits, the tiled-Q8 store). The only edits are the
//     `BENCH:` template knobs (a token loop, kStoreQ8, kConstFixed,
//     kHoistGamma, a narrowed block_out type) and the `BENCH:` call sites that
//     read them; every knob is a template argument so the shipped
//     instantiation is the control.
//   * Two arms are extra kernels in the same TU: `HcCombineHiddenMajorKernel`
//     (K1 in K2's hidden-major loop shape, class B: the norm ss tree changes
//     thread ownership) and `InjectGemmKernel` (a separate token-tiled
//     4 x 8,192 x n inject projection, the net price of candidate 3).
//   * Every launch is the launch the engine issues: same grid, same
//     kHalves/kMaxChunks/inject_parts, same kDefer/kInject. Geometry is the
//     model's (hidden 2,048, 4 streams, used 8, inject_parts 2).
//   * Four independent copies of every buffer, rotated launch to launch, so
//     nothing is measured out of the 32 MiB MALL. Constants (gamma, inject_w)
//     are rotated too; the const-fixed arm is the residency control.
//   * Every arm is compared bit for bit against its kernel's shipped cell on
//     the same inputs (res16, xn_half, xn_q8t, inject partials, defer_w), with
//     a one-element constant perturbation as the non-vacuity check.
//
//   tools/bench/build.sh qwen4_hc_prefill_bench
//   /tmp/qwen4_hc_prefill_bench [rounds] [iters]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

// ---- helpers copied from kernels.hip.cpp -----------------------------------

__device__ __forceinline__ float4 LoadRes4(const float* p) {
  return *reinterpret_cast<const float4*>(p);
}
__device__ __forceinline__ float4 LoadRes4(const std::uint16_t* p) {
  const uint2 u = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u)};
}
__device__ __forceinline__ void StoreRes4(float* p, float4 v) {
  *reinterpret_cast<float4*>(p) = v;
}
__device__ __forceinline__ std::uint32_t Bf16Bits(float x) {
  const std::uint32_t u = __float_as_uint(x);
  return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
__device__ __forceinline__ void StoreRes4(std::uint16_t* p, float4 v) {
  *reinterpret_cast<uint2*>(p) = uint2{Bf16Bits(v.x) | (Bf16Bits(v.y) << 16),
                                       Bf16Bits(v.z) | (Bf16Bits(v.w) << 16)};
}

__device__ __forceinline__ void QuantizeQ8TiledLane(
    float v, void* xn_q8, std::uint32_t t, std::uint32_t s, std::uint32_t i,
    std::uint32_t hidden, std::uint32_t streams) {
  float max_abs = fabsf(v);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(v * id));
  const std::size_t num_blocks =
      (static_cast<std::size_t>(streams) * hidden) / 32;
  const std::size_t kb = (static_cast<std::size_t>(s) * hidden + i) / 32;
  const std::size_t lane = threadIdx.x & 31u;
  std::int8_t* tile = Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
  const std::size_t tl = t % kQ8ActTileTokens;
  tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
  if (lane == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

struct InjectParts {
  static constexpr std::uint32_t kMaxParts = 16;
  const float* parts;
  std::uint32_t n;
  float v[kMaxParts];

  __device__ __forceinline__ InjectParts(const float* p, std::uint32_t count)
      : parts(p), n(count) {
    if (n - 1 < kMaxParts) {
#pragma unroll
      for (std::uint32_t i = 0; i < kMaxParts; ++i) {
        v[i] = parts[i < n ? i : n - 1];
      }
    }
  }

  __device__ __forceinline__ float Sum() const {
    float total = Materialize(0.0f);
    if (n - 1 >= kMaxParts) {
      for (std::uint32_t i = 0; i < n; ++i) {
        total += parts[i];
      }
      return total;
    }
#pragma unroll
    for (std::uint32_t i = 0; i < kMaxParts; ++i) {
      if (i < n) {
        total = Materialize(total + v[i]);
      }
    }
    return total;
  }
};

// BENCH: kConstFixed addresses inject_w from a 4 KB window (L1-resident), a
// bound on the per-token constant re-read; it changes the values read.
template<bool kConstFixed = false>
__device__ __forceinline__ void HcInjectPart(
    const float4 (&xh)[4], const float* inject_w, float* inject,
    float (*shared)[8], std::uint32_t t, std::uint32_t part,
    std::uint32_t parts, std::uint32_t hidden, std::uint32_t tx = threadIdx.x,
    bool store = true) {
  constexpr std::uint32_t kStreams = 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const std::uint32_t i = (part * kThreads + tx) * 4;
  const bool live = i < hidden;
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
  float dots[kStreams];
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    float4 wq[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t idx = (static_cast<std::size_t>(o) * hc_dim) +
                              (static_cast<std::size_t>(s) * hidden) + i;
      const std::size_t widx = kConstFixed ? (idx & 1023u) : idx;
      wq[s] = live ? *reinterpret_cast<const float4*>(inject_w + widx)
                   : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
    float dot = __fmul_rn(wq[0].x, xh[0].x);
    dot = __fmaf_rn(wq[0].y, xh[0].y, dot);
    dot = __fmaf_rn(wq[0].z, xh[0].z, dot);
    dot = __fmaf_rn(wq[0].w, xh[0].w, dot);
#pragma unroll
    for (std::uint32_t s = 1; s < kStreams; ++s) {
      dot = __fmaf_rn(wq[s].x, xh[s].x, dot);
      dot = __fmaf_rn(wq[s].y, xh[s].y, dot);
      dot = __fmaf_rn(wq[s].z, xh[s].z, dot);
      dot = __fmaf_rn(wq[s].w, xh[s].w, dot);
    }
    dots[o] = WaveSum(dot);
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o)
      shared[o][wave] = dots[o];
  }
  __syncthreads();
  if (store && tx < kStreams) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total = __fadd_rn(total, shared[tx][q]);
    }
    inject[(static_cast<std::size_t>(t) * kStreams + tx) * parts + part] =
        total;
  }
}

// ---- K1: HcCombineVec4Kernel, copied verbatim plus BENCH knobs ------------

template<typename XnT, bool kDefer = false, bool kInject = false,
         std::uint32_t kMaxChunks = 4 * kMaxKnownHidden / 4 / kThreads,
         typename ResT = float, std::uint32_t kHalves = 1,
         // BENCH knobs:
         std::uint32_t kTokLoop = 1, bool kStoreQ8 = true,
         bool kConstFixed = false, bool kHoistGamma = false,
         typename BlockOutT = float>
__global__ void HcCombineVec4KernelB(
    ResT* res, const BlockOutT* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, XnT* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    std::uint32_t n_tokens = ~0U) {
  constexpr std::uint32_t kStreams = 4;
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  __shared__ __half2
      s_xn_parts[kHalves][kInject ? kMaxChunks * kThreads * 2 : 1];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  auto& s_xn = s_xn_parts[half];
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  // BENCH: hoist the token-independent gamma row into registers for the
  // token loop (same values, same arithmetic).
  float4 gcache[kMaxChunks];
  if constexpr (kHoistGamma && kTokLoop > 1) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + tx) * 4;
      const std::uint32_t gi = kConstFixed ? (e & 1023u) : e;
      gcache[c] = gamma != nullptr
                      ? *reinterpret_cast<const float4*>(gamma + gi)
                      : float4{0.0F, 0.0F, 0.0F, 0.0F};
    }
  }
  // BENCH: kTokLoop tokens per 256-thread part (the shipped cell is 1).
#pragma unroll 1
  for (std::uint32_t u = 0; u < kTokLoop; ++u) {
    if constexpr (kTokLoop > 1) {
      __syncthreads();
    }
    const std::uint32_t t_raw = (blockIdx.x * kHalves + half) * kTokLoop + u;
    const bool tok_live = t_raw < n_tokens;
    // A part past the last token reads that token and stores nothing.
    const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
    const std::size_t limit = tok_live ? hc_dim : 0;
    float w[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      float logit = 0.0f;
      for (std::uint32_t p = 0; p < inject_parts; ++p) {
        logit = __fadd_rn(
            logit,
            inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                   p]);
      }
      w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
    }
    if constexpr (kDefer) {
      if (tok_live && tx < kStreams) {
        defer_w[static_cast<std::size_t>(t) * kStreams + tx] = w[tx];
      }
    }
    ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
    const BlockOutT* src = block_out + static_cast<std::size_t>(t) * hidden;
    const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
    float4 v[kMaxChunks];
    float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + tx) * 4;
      v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < limit) {
        const std::uint32_t s = e / hidden;
        const std::uint32_t i = e - (s * hidden);
        const float ws = w[s];
        const float4 r = LoadRes4(dst + e);
        const float4 b = Load4(src + i);
        v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                      r.w + b.w * ws};
        if constexpr (!kDefer) {
          StoreRes4(dst + e, v[c]);
        }
        const float sq = v[c].x * v[c].x + v[c].y * v[c].y + v[c].z * v[c].z +
                         v[c].w * v[c].w;
#pragma unroll
        for (std::uint32_t k = 0; k < kStreams; ++k) {
          ss[k] += (k == s) ? sq : 0.0F;
        }
      }
    }
    if (gamma == nullptr) {
      return;
    }
    const std::uint32_t lane = tx & 31u;
    const std::uint32_t wave = tx >> 5u;
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      ss[k] = WaveSum(ss[k]);
      if (lane == 0) {
        shared[k][wave] = ss[k];
      }
    }
    __syncthreads();
    float scale[kStreams];
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    const std::size_t num_blocks = hc_dim / 32;
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t e = (c * kThreads + tx) * 4;
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (e < limit) {
        const std::uint32_t s = e / hidden;
        const float sc = scale[s];
        // BENCH: gcache[c] carries the same value as the load below.
        const std::uint32_t gi = kConstFixed ? (e & 1023u) : e;
        const float4 gm = (kHoistGamma && kTokLoop > 1)
                              ? gcache[c]
                              : *reinterpret_cast<const float4*>(gamma + gi);
        n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                   v[c].w * sc * gm.w};
        XnT* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        if constexpr (std::is_same_v<XnT, float>) {
          *reinterpret_cast<float4*>(out) = n;
        } else {
          const __half2 lo = __floats2half2_rn(n.x, n.y);
          const __half2 hi = __floats2half2_rn(n.z, n.w);
          *reinterpret_cast<__half2*>(out) = lo;
          *reinterpret_cast<__half2*>(out + 2) = hi;
          if constexpr (kInject) {
            s_xn[e / 2] = lo;
            s_xn[e / 2 + 1] = hi;
          }
        }
      }
      // BENCH: kStoreQ8=false skips the tiled-Q8 store (bound only).
      if constexpr (!kStoreQ8) {
        continue;
      }
      if (xn_q8 == nullptr) {
        continue;
      }
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (e < limit) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        const std::size_t tl = t % kQ8ActTileTokens;
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
    if constexpr (kInject) {
      const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
      __syncthreads();
      for (std::uint32_t c = 0; c < parts; ++c) {
        const std::uint32_t i = (c * kThreads + tx) * 4;
        float4 part[kStreams];
#pragma unroll
        for (std::uint32_t s = 0; s < kStreams; ++s) {
          part[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
          if (i < hidden) {
            const std::size_t e = static_cast<std::size_t>(s) * hidden + i;
            const __half2 lo = s_xn[e / 2];
            const __half2 hi = s_xn[e / 2 + 1];
            part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                             __high2float(hi)};
          }
        }
        HcInjectPart<kConstFixed>(part, inject_w, inject_out, shared, t, c,
                                  parts, hidden, tx, tok_live);
      }
    }
  }
}

// ---- K2: HcCombineMoeF16Kernel, copied verbatim plus BENCH knobs ----------

template<
    bool kNormalize, bool kPrior = false, bool kInject = false,
    std::uint32_t kMaxChunks = (kMaxKnownHidden / 4 + kThreads - 1) / kThreads,
    typename ResIn = float, typename ResOut = float, std::uint32_t kHalves = 1,
    // BENCH knobs:
    std::uint32_t kTokLoop = 1, bool kStoreQ8 = true, bool kConstFixed = false,
    bool kHoistGamma = false, typename PriorT = float>
__global__ void HcCombineMoeF16KernelB(
    ResOut* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, __half* xn, void* xn_q8, std::uint32_t hidden,
    float eps, const PriorT* prior_out, const float* prior_w,
    const float* inject_w, float* inject_out, const ResIn* res_src,
    std::uint32_t n_tokens) {
  constexpr std::uint32_t kStreams = 4;
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float4 gcache[kMaxChunks][kStreams];
  if constexpr (kHoistGamma && kTokLoop > 1) {
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const std::uint32_t i = (c * kThreads + tx) * 4;
        const std::uint32_t e = s * hidden + i;
        const std::uint32_t gi = kConstFixed ? (e & 1023u) : e;
        gcache[c][s] = *reinterpret_cast<const float4*>(gamma + gi);
      }
    }
  }
#pragma unroll 1
  for (std::uint32_t u = 0; u < kTokLoop; ++u) {
    if constexpr (kTokLoop > 1) {
      __syncthreads();
    }
    const std::uint32_t t_raw = (blockIdx.x * kHalves + half) * kTokLoop + u;
    const bool tok_live = t_raw < n_tokens;
    const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
    const std::uint32_t limit = tok_live ? hidden : 0;
    float w[kStreams];
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      float logit = 0.0f;
      for (std::uint32_t p = 0; p < inject_parts; ++p) {
        logit = __fadd_rn(
            logit,
            inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                   p]);
      }
      w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
    }
    ResOut* dst = res + static_cast<std::size_t>(t) * hc_dim;
    const ResIn* src_res = res_src + static_cast<std::size_t>(t) * hc_dim;
    const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
    const __half* rows =
        expert_out + static_cast<std::size_t>(t) * used * hidden;
    float4 v[kStreams][kMaxChunks];
    float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 prior{0.0F, 0.0F, 0.0F, 0.0F};
      if constexpr (kPrior) {
        if (i < limit)
          prior = Load4(prior_out + static_cast<std::size_t>(t) * hidden + i);
      }
      float4 r_in[kStreams];
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        r_in[s] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < limit)
          r_in[s] =
              LoadRes4(src_res + (static_cast<std::size_t>(s) * hidden) + i);
      }
      float4 b{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
#pragma unroll 8
        for (std::uint32_t k = 0; k < used; ++k) {
          const float wk = weights[t * used + k];
          const float4 e =
              Load4(rows + static_cast<std::size_t>(k) * hidden + i);
          b.x = __fmaf_rn(wk, e.x, b.x);
          b.y = __fmaf_rn(wk, e.y, b.y);
          b.z = __fmaf_rn(wk, e.z, b.z);
          b.w = __fmaf_rn(wk, e.w, b.w);
        }
        const float4 sh = *reinterpret_cast<const float4*>(
            shared_out + static_cast<std::size_t>(t) * hidden + i);
        b.x += g * sh.x;
        b.y += g * sh.y;
        b.z += g * sh.z;
        b.w += g * sh.w;
      }
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < limit) {
          const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
          float4 r = r_in[s];
          if constexpr (kPrior) {
            const float pw =
                prior_w[static_cast<std::size_t>(t) * kStreams + s];
            r = float4{__fmaf_rn(prior.x, pw, r.x), __fmaf_rn(prior.y, pw, r.y),
                       __fmaf_rn(prior.z, pw, r.z),
                       __fmaf_rn(prior.w, pw, r.w)};
            asm volatile("" : "+v"(r.x), "+v"(r.y), "+v"(r.z), "+v"(r.w));
          }
          v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                           r.w + b.w * w[s]};
          StoreRes4(dst + e, v[s][c]);
          {
            const float4 n = v[s][c];
            if (s == 3) {
              ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
              ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
              ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
              ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
            } else {
              if (s == 0 && c == 0) {
                ss[s] = __fmul_rn(n.y, n.y);
                ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
              } else {
                ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
                ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
              }
              ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
              ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
            }
          }
        }
      }
    }
    if constexpr (!kNormalize)
      return;
    const std::uint32_t lane = tx & 31u;
    const std::uint32_t wave = tx >> 5u;
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      ss[k] = WaveSum(ss[k]);
      if (lane == 0) {
        shared[k][wave] = ss[k];
      }
    }
    __syncthreads();
    float scale[kStreams];
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
    const std::size_t num_blocks = hc_dim / 32;
    const std::size_t tl = t % kQ8ActTileTokens;
    const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
    for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
      const std::uint32_t i = (c * kThreads + tx) * 4;
      float4 part[kInject ? kStreams : 1] = {};
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        float4 n{0.0F, 0.0F, 0.0F, 0.0F};
        if (i < limit) {
          const std::uint32_t gi = kConstFixed ? (e & 1023u) : e;
          const float4 gm = (kHoistGamma && kTokLoop > 1)
                                ? gcache[c][s]
                                : *reinterpret_cast<const float4*>(gamma + gi);
          const float4 g =
              float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                     __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
          n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                     __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
          __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
          const __half2 lo = __floats2half2_rn(n.x, n.y);
          const __half2 hi = __floats2half2_rn(n.z, n.w);
          *reinterpret_cast<__half2*>(out) = lo;
          *reinterpret_cast<__half2*>(out + 2) = hi;
          if constexpr (kInject) {
            part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                             __high2float(hi)};
          }
        }
        if constexpr (!kStoreQ8) {
          continue;
        }
        float max_abs =
            fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
        for (int off = 4; off > 0; off >>= 1) {
          max_abs = fmaxf(max_abs, XorLane(max_abs, off));
        }
        if (i < limit) {
          const float d = max_abs / 127.0F;
          const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
          const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.x * id))));
          const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.y * id))));
          const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.z * id))));
          const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(n.w * id))));
          const std::size_t kb = e / 32;
          const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
          std::int8_t* tile =
              Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
          *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                            (tl * 16) + (pos & 15u)) =
              q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
          if (pos == 0) {
            *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                      (tl * sizeof(float))) = d;
          }
        }
      }
      if constexpr (kInject) {
        if (c < parts) {
          HcInjectPart<kConstFixed>(part, inject_w, inject_out, shared, t, c,
                                    parts, hidden, tx, tok_live);
        }
      }
    }
  }
}

// ---- BENCH arm: K1 in K2's hidden-major loop shape (class B) ---------------

template<bool kInject = true, typename ResT = std::uint16_t,
         std::uint32_t kHalves = 2, std::uint32_t kMaxChunks = 2>
__global__ void HcCombineHiddenMajorKernel(
    ResT* res, const float* block_out, const float* inject,
    std::uint32_t inject_parts, const float* gamma, __half* xn, void* xn_q8,
    std::uint32_t hidden, float eps, float* defer_w,
    const float* inject_w = nullptr, float* inject_out = nullptr,
    std::uint32_t n_tokens = ~0U) {
  constexpr std::uint32_t kStreams = 4;
  __shared__ float shared_parts[kHalves][kStreams][kThreads / 32];
  const std::uint32_t tx = threadIdx.x % kThreads;
  const std::uint32_t half = threadIdx.x / kThreads;
  auto& shared = shared_parts[half];
  const std::uint32_t t_raw = blockIdx.x * kHalves + half;
  const bool tok_live = t_raw < n_tokens;
  const std::uint32_t t = tok_live ? t_raw : n_tokens - 1;
  const std::uint32_t limit = tok_live ? hidden : 0;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit = __fadd_rn(
          logit,
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p]);
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  if (tok_live && tx < kStreams) {
    defer_w[static_cast<std::size_t>(t) * kStreams + tx] = w[tx];
  }
  ResT* dst = res + static_cast<std::size_t>(t) * hc_dim;
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
  float4 v[kStreams][kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 b{0.0F, 0.0F, 0.0F, 0.0F};
    if (i < limit) {
      b = *reinterpret_cast<const float4*>(src + i);
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      v[s][c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
        const float4 r = LoadRes4(dst + e);
        v[s][c] = float4{r.x + b.x * w[s], r.y + b.y * w[s], r.z + b.z * w[s],
                         r.w + b.w * w[s]};
        const float4 n = v[s][c];
        ss[s] = __fmaf_rn(n.x, n.x, ss[s]);
        ss[s] = __fmaf_rn(n.y, n.y, ss[s]);
        ss[s] = __fmaf_rn(n.z, n.z, ss[s]);
        ss[s] = __fmaf_rn(n.w, n.w, ss[s]);
      }
    }
  }
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  const std::size_t num_blocks = hc_dim / 32;
  const std::size_t tl = t % kQ8ActTileTokens;
  const std::uint32_t parts = (hidden + kThreads * 4 - 1) / (kThreads * 4);
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t i = (c * kThreads + tx) * 4;
    float4 part[kInject ? kStreams : 1] = {};
#pragma unroll
    for (std::uint32_t s = 0; s < kStreams; ++s) {
      const std::size_t e = (static_cast<std::size_t>(s) * hidden) + i;
      float4 n{0.0F, 0.0F, 0.0F, 0.0F};
      if (i < limit) {
        const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
        const float4 g =
            float4{__fmul_rn(gm.x, scale[s]), __fmul_rn(gm.y, scale[s]),
                   __fmul_rn(gm.z, scale[s]), __fmul_rn(gm.w, scale[s])};
        n = float4{__fmul_rn(v[s][c].x, g.x), __fmul_rn(v[s][c].y, g.y),
                   __fmul_rn(v[s][c].z, g.z), __fmul_rn(v[s][c].w, g.w)};
        __half* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
        const __half2 lo = __floats2half2_rn(n.x, n.y);
        const __half2 hi = __floats2half2_rn(n.z, n.w);
        *reinterpret_cast<__half2*>(out) = lo;
        *reinterpret_cast<__half2*>(out + 2) = hi;
        if constexpr (kInject) {
          part[s] = float4{__low2float(lo), __high2float(lo), __low2float(hi),
                           __high2float(hi)};
        }
      }
      float max_abs =
          fmaxf(fmaxf(fabsf(n.x), fabsf(n.y)), fmaxf(fabsf(n.z), fabsf(n.w)));
      for (int off = 4; off > 0; off >>= 1) {
        max_abs = fmaxf(max_abs, XorLane(max_abs, off));
      }
      if (i < limit) {
        const float d = max_abs / 127.0F;
        const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
        const auto q0 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.x * id))));
        const auto q1 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.y * id))));
        const auto q2 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.z * id))));
        const auto q3 = static_cast<std::uint32_t>(static_cast<std::uint8_t>(
            static_cast<std::int8_t>(roundf(n.w * id))));
        const std::size_t kb = e / 32;
        const std::uint32_t pos = e % 32;  // 0, 4, ..., 28
        std::int8_t* tile =
            Q8ActTile(xn_q8, num_blocks, t / kQ8ActTileTokens, kb);
        *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) +
                                          (tl * 16) + (pos & 15u)) =
            q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (pos == 0) {
          *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                    (tl * sizeof(float))) = d;
        }
      }
    }
    if constexpr (kInject) {
      if (c < parts) {
        HcInjectPart<false>(part, inject_w, inject_out, shared, t, c, parts,
                            hidden, tx, tok_live);
      }
    }
  }
}

// ---- BENCH arm: separate token-tiled inject projection (candidate 3) -------
// M = 4 outputs, K = 4 * hidden (8,192), N = tokens. One block owns kTok=8
// tokens and reads inject_w once for all of them: 16 KB/token of xn_half and
// 128 KB per 8 tokens of weights, instead of 128 KB per token inside the
// combine. Writes inject_out[t * 4 + o] (1 part per logit).
template<std::uint32_t kTok = 8>
__global__ void InjectGemmKernel(const __half* xn, const float* inject_w,
                                 float* inject_out, std::uint32_t n_tokens,
                                 std::uint32_t hidden) {
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t kdim = kStreams * hidden;
  const std::uint32_t tx = threadIdx.x;
  const std::uint32_t t0 = blockIdx.x * kTok;
  float acc[kTok][kStreams];
#pragma unroll
  for (std::uint32_t u = 0; u < kTok; ++u) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o) {
      acc[u][o] = 0.0F;
    }
  }
  for (std::uint32_t k = tx; k < kdim; k += kThreads) {
    float wq[kStreams];
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o) {
      wq[o] = inject_w[static_cast<std::size_t>(o) * kdim + k];
    }
#pragma unroll
    for (std::uint32_t u = 0; u < kTok; ++u) {
      const std::uint32_t t = t0 + u;
      if (t < n_tokens) {
        const float x =
            __half2float(xn[static_cast<std::size_t>(t) * kdim + k]);
#pragma unroll
        for (std::uint32_t o = 0; o < kStreams; ++o) {
          acc[u][o] = __fmaf_rn(wq[o], x, acc[u][o]);
        }
      }
    }
  }
  __shared__ float partial[kThreads / 32][kTok * kStreams];
  const std::uint32_t lane = tx & 31u;
  const std::uint32_t wave = tx >> 5u;
#pragma unroll
  for (std::uint32_t u = 0; u < kTok; ++u) {
#pragma unroll
    for (std::uint32_t o = 0; o < kStreams; ++o) {
      const float d = WaveSum(acc[u][o]);
      if (lane == 0) {
        partial[wave][u * kStreams + o] = d;
      }
    }
  }
  __syncthreads();
  if (tx < kTok * kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < kThreads / 32; ++w) {
      total = __fadd_rn(total, partial[w][tx]);
    }
    const std::uint32_t u = tx / kStreams;
    const std::uint32_t o = tx % kStreams;
    const std::uint32_t t = t0 + u;
    if (t < n_tokens) {
      inject_out[static_cast<std::size_t>(t) * kStreams + o] = total;
    }
  }
}

// ---- bitwise diff ----------------------------------------------------------

__global__ void CountDiffWords(const unsigned* a, const unsigned* b,
                               std::size_t nwords, unsigned long long* out) {
  unsigned long long c = 0;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < nwords; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    c += (a[i] != b[i]) ? 1ULL : 0ULL;
  }
  if (c != 0) {
    atomicAdd(out, c);
  }
}

// ---- host ------------------------------------------------------------------

constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kStreams = 4;
constexpr std::uint32_t kHcDim = kStreams * kHidden;
constexpr std::uint32_t kInjectParts = 2;  // HcInjectPartsVec4(2048)
constexpr std::uint32_t kUsed = 8;
constexpr std::uint32_t kGateStride = 8;
constexpr std::size_t kMaxRows = 14336;
constexpr int kCopies = 4;
constexpr std::uint64_t kCeilingGb = 238;  // printed as 238.57 below

struct Buffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

Buffer Alloc(std::size_t bytes) {
  Buffer b;
  b.bytes = (bytes + 255) & ~std::size_t{255};
  if (hipMalloc(&b.ptr, b.bytes) != hipSuccess || b.ptr == nullptr) {
    std::printf("FATAL: hipMalloc(%zu) failed\n", b.bytes);
    std::exit(1);
  }
  return b;
}

struct BufSet {
  void* res16 = nullptr;        // ResT residual (BF16 bits)
  void* block_out = nullptr;    // F32 block_out (has tiled later)
  void* block_out16 = nullptr;  // F16 block_out (block-out-f16 arm)
  void* expert_out = nullptr;   // F16 [n][used][hidden]
  void* weights = nullptr;      // F32 [n][used]
  void* shared_out = nullptr;   // F32 [n][hidden]
  void* gate = nullptr;         // F32 [n][gate_stride]
  void* inject_in = nullptr;    // F32 [n][4][2]
  void* gamma = nullptr;        // F32 [4*hidden]
  void* xn = nullptr;           // F16 [n][4*hidden] out
  void* xn_q8 = nullptr;        // tiled Q8 out
  void* defer_out = nullptr;    // F32 [n][4] out (K1)
  void* prior_w = nullptr;      // F32 [n][4] in (K2)
  void* inject_w = nullptr;     // F32 [4][4*hidden]
  void* inject_out = nullptr;   // F32 [n][4][2] out
  void* gemm_out = nullptr;     // F32 [n][4] out (inject-gemm arm)
};

// Sizes of one copy's buffers for n rows (all multiples of 16).
std::size_t Res16Bytes(std::size_t n) {
  return n * kHcDim * 2;
}
std::size_t XnBytes(std::size_t n) {
  return n * kHcDim * 2;
}
std::size_t XnQ8Bytes(std::size_t n) {
  return (n / kQ8ActTileTokens) * (kHcDim / 32) * kQ8ActTileBytes;
}

using ArmFn = void (*)(const BufSet& b, std::size_t n);
struct Attributes {
  int vgpr = 0;
  int lds = 0;
  int scratch = 0;
};

struct Arm {
  const char* name;
  ArmFn fn;
  const void* func = nullptr;  // kernel for resource attributes
  bool class_a = true;         // false: bound / class B (diff expected)
  bool bound = false;          // output not valid at all
  std::uint32_t grid_div = 1;  // tokens per block (for the grid column)
  std::uint32_t threads = 512;
};

// Resource attributes from the compiled kernel.
Attributes Attr(const void* fn) {
  hipFuncAttributes a{};
  if (hipFuncGetAttributes(&a, fn) != hipSuccess) {
    return {};
  }
  return {a.numRegs, static_cast<int>(a.sharedSizeBytes),
          static_cast<int>(a.localSizeBytes)};
}

int Waves(int vgpr) {
  const int granule = ((std::max(vgpr, 1) + 23) / 24) * 24;
  return std::min(16, 1536 / granule);
}

// ---- fills ------------------------------------------------------------------

std::uint16_t HostBf16Bits(float x) {
  const std::uint32_t u = __builtin_bit_cast(std::uint32_t, x);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void FillRandomBits(std::uint16_t* dst, std::size_t n, unsigned seed) {
  unsigned s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525U + 1013904223U;
    const float u = static_cast<float>(s >> 8) / 16777216.0F - 0.5F;
    dst[i] = HostBf16Bits(u);
  }
}

void FillRandomF32(float* dst, std::size_t n, unsigned seed, float scale) {
  unsigned s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525U + 1013904223U;
    const float u = static_cast<float>(s >> 8) / 16777216.0F - 0.5F;
    dst[i] = u * scale;
  }
}

void FillRandomF16(__half* dst, std::size_t n, unsigned seed, float scale) {
  unsigned s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    s = s * 1664525U + 1013904223U;
    const float u = static_cast<float>(s >> 8) / 16777216.0F - 0.5F;
    dst[i] = __float2half(u * scale);
  }
}

// ---- kernel launches --------------------------------------------------------

// K1: HcCombineVec4KernelB<__half, true, kInject, 8, uint16, kHalves, T, ...>
template<bool kInject, std::uint32_t kHalves, std::uint32_t kTokLoop,
         bool kStoreQ8, bool kConstFixed, bool kHoistGamma>
void LaunchK1(const BufSet& b, std::size_t n, int block_out_kind) {
  auto* res = static_cast<std::uint16_t*>(b.res16);
  auto* xn = static_cast<__half*>(b.xn);
  const auto grid = static_cast<unsigned>((n + kHalves * kTokLoop - 1) /
                                          (kHalves * kTokLoop));
  if (block_out_kind == 1) {
    hipLaunchKernelGGL(
        (HcCombineVec4KernelB<__half, true, kInject, 8, std::uint16_t, kHalves,
                              kTokLoop, kStoreQ8, kConstFixed, kHoistGamma,
                              __half>),
        dim3(grid), dim3(kThreads * kHalves), 0, nullptr, res,
        static_cast<const __half*>(b.block_out16),
        static_cast<const float*>(b.inject_in), kInjectParts,
        static_cast<const float*>(b.gamma), xn, b.xn_q8, kHidden, 1e-6F,
        static_cast<float*>(b.defer_out), static_cast<const float*>(b.inject_w),
        static_cast<float*>(b.inject_out), static_cast<std::uint32_t>(n));
    return;
  }
  hipLaunchKernelGGL(
      (HcCombineVec4KernelB<__half, true, kInject, 8, std::uint16_t, kHalves,
                            kTokLoop, kStoreQ8, kConstFixed, kHoistGamma,
                            float>),
      dim3(grid), dim3(kThreads * kHalves), 0, nullptr, res,
      static_cast<const float*>(b.block_out),
      static_cast<const float*>(b.inject_in), kInjectParts,
      static_cast<const float*>(b.gamma), xn, b.xn_q8, kHidden, 1e-6F,
      static_cast<float*>(b.defer_out), static_cast<const float*>(b.inject_w),
      static_cast<float*>(b.inject_out), static_cast<std::uint32_t>(n));
}

// K2: HcCombineMoeF16KernelB<true, true, kInject, 2, uint16, uint16, kHalves,
//                            T, kStoreQ8, kConstFixed, kHoistGamma, PriorT>
template<bool kInject, std::uint32_t kHalves, std::uint32_t kTokLoop,
         bool kStoreQ8, bool kConstFixed, bool kHoistGamma, typename PriorT>
void LaunchK2(const BufSet& b, std::size_t n) {
  auto* res = static_cast<std::uint16_t*>(b.res16);
  auto* xn = static_cast<__half*>(b.xn);
  const auto grid = static_cast<unsigned>((n + kHalves * kTokLoop - 1) /
                                          (kHalves * kTokLoop));
  hipLaunchKernelGGL(
      (HcCombineMoeF16KernelB<true, true, kInject, 2, std::uint16_t,
                              std::uint16_t, kHalves, kTokLoop, kStoreQ8,
                              kConstFixed, kHoistGamma, PriorT>),
      dim3(grid), dim3(kThreads * kHalves), 0, nullptr, res,
      static_cast<const __half*>(b.expert_out),
      static_cast<const float*>(b.weights),
      static_cast<const float*>(b.shared_out),
      static_cast<const float*>(b.gate), kGateStride, kUsed,
      static_cast<const float*>(b.inject_in), kInjectParts,
      static_cast<const float*>(b.gamma), xn, b.xn_q8, kHidden, 1e-6F,
      static_cast<const PriorT*>(std::is_same_v<PriorT, __half> ? b.block_out16
                                                                : b.block_out),
      static_cast<const float*>(b.prior_w),
      static_cast<const float*>(b.inject_w), static_cast<float*>(b.inject_out),
      static_cast<const std::uint16_t*>(b.res16),
      static_cast<std::uint32_t>(n));
}

void LaunchInjectGemm(const BufSet& b, std::size_t n) {
  constexpr std::uint32_t kTok = 8;
  hipLaunchKernelGGL(
      (InjectGemmKernel<kTok>),
      dim3(static_cast<unsigned>((n + kTok - 1) / kTok)), dim3(kThreads), 0,
      nullptr, static_cast<const __half*>(b.xn),
      static_cast<const float*>(b.inject_w), static_cast<float*>(b.gemm_out),
      static_cast<std::uint32_t>(n), kHidden);
}

// ---- arms -------------------------------------------------------------------

#define K1_ARM(label, INJ, H, T, SQ8, CF, HG, KIND)    \
  void ArmK1_##label(const BufSet& b, std::size_t n) { \
    LaunchK1<INJ, H, T, SQ8, CF, HG>(b, n, KIND);      \
  }

K1_ARM(control, true, 2, 1, true, false, false, 0)
K1_ARM(tok2, true, 2, 2, true, false, false, 0)
K1_ARM(tok4, true, 2, 4, true, false, false, 0)
K1_ARM(tok8, true, 2, 8, true, false, false, 0)
K1_ARM(tok4g, true, 2, 4, true, false, true, 0)
K1_ARM(tok8g, true, 2, 8, true, false, true, 0)
K1_ARM(injectoff, false, 2, 1, true, false, false, 0)
K1_ARM(constfixed, true, 2, 1, true, true, false, 0)
K1_ARM(notiled, true, 2, 1, false, false, false, 0)
K1_ARM(blockoutf16, true, 2, 1, true, false, false, 1)
K1_ARM(khalves1, true, 1, 1, true, false, false, 0)
#undef K1_ARM

#define K2_ARM(label, INJ, H, T, SQ8, CF, HG, PRIOR)   \
  void ArmK2_##label(const BufSet& b, std::size_t n) { \
    LaunchK2<INJ, H, T, SQ8, CF, HG, PRIOR>(b, n);     \
  }

K2_ARM(control, true, 2, 1, true, false, false, float)
K2_ARM(tok2, true, 2, 2, true, false, false, float)
K2_ARM(tok4, true, 2, 4, true, false, false, float)
K2_ARM(tok8, true, 2, 8, true, false, false, float)
K2_ARM(tok4g, true, 2, 4, true, false, true, float)
K2_ARM(tok8g, true, 2, 8, true, false, true, float)
K2_ARM(injectoff, false, 2, 1, true, false, false, float)
K2_ARM(constfixed, true, 2, 1, true, true, false, float)
K2_ARM(notiled, true, 2, 1, false, false, false, float)
K2_ARM(blockoutf16, true, 2, 1, true, false, false, __half)
K2_ARM(khalves1, true, 1, 1, true, false, false, float)
#undef K2_ARM

// Loop-shape arm (K1 in K2's hidden-major loop shape), class B.
void ArmK1_loopshape(const BufSet& b, std::size_t n) {
  constexpr std::uint32_t kH = 2;
  hipLaunchKernelGGL(
      (HcCombineHiddenMajorKernel<true, std::uint16_t, kH, 2>),
      dim3(static_cast<unsigned>((n + kH - 1) / kH)), dim3(kThreads * kH), 0,
      nullptr, static_cast<std::uint16_t*>(b.res16),
      static_cast<const float*>(b.block_out),
      static_cast<const float*>(b.inject_in), kInjectParts,
      static_cast<const float*>(b.gamma), static_cast<__half*>(b.xn), b.xn_q8,
      kHidden, 1e-6F, static_cast<float*>(b.defer_out),
      static_cast<const float*>(b.inject_w), static_cast<float*>(b.inject_out),
      static_cast<std::uint32_t>(n));
}

// Inject-gemm arms: the combine with kInject off, then the separate GEMM.
void ArmK1_injectgemm(const BufSet& b, std::size_t n) {
  LaunchK1<false, 2, 1, true, false, false>(b, n, 0);
  LaunchInjectGemm(b, n);
}
void ArmK2_injectgemm(const BufSet& b, std::size_t n) {
  LaunchK2<false, 2, 1, true, false, false, float>(b, n);
  LaunchInjectGemm(b, n);
}

// Resource probe: the kernel pointer of every arm, for hipFuncGetAttributes.
template<typename XnT, bool INJ, std::uint32_t H, std::uint32_t T, bool SQ8,
         bool CF, bool HG, typename BO = float>
const void* K1Fn() {
  return reinterpret_cast<const void*>(
      &HcCombineVec4KernelB<XnT, true, INJ, 8, std::uint16_t, H, T, SQ8, CF, HG,
                            BO>);
}
template<bool INJ, std::uint32_t H, std::uint32_t T, bool SQ8, bool CF, bool HG,
         typename PRIOR = float>
const void* K2Fn() {
  return reinterpret_cast<const void*>(
      &HcCombineMoeF16KernelB<true, true, INJ, 2, std::uint16_t, std::uint16_t,
                              H, T, SQ8, CF, HG, PRIOR>);
}
const void* const kK1LoopShapeFn = reinterpret_cast<const void*>(
    &HcCombineHiddenMajorKernel<true, std::uint16_t, 2, 2>);
const void* const kInjectGemmFn =
    reinterpret_cast<const void*>(&InjectGemmKernel<8>);

const Arm kK1Arms[] = {
    {"control (shipped)", &ArmK1_control,
     K1Fn<__half, true, 2, 1, true, false, false>(), true, false, 2, 512},
    {"tok T=2", &ArmK1_tok2, K1Fn<__half, true, 2, 2, true, false, false>(),
     true, false, 4, 512},
    {"tok T=4", &ArmK1_tok4, K1Fn<__half, true, 2, 4, true, false, false>(),
     true, false, 8, 512},
    {"tok T=8", &ArmK1_tok8, K1Fn<__half, true, 2, 8, true, false, false>(),
     true, false, 16, 512},
    {"tok T=4 hoist-gamma", &ArmK1_tok4g,
     K1Fn<__half, true, 2, 4, true, false, true>(), true, false, 8, 512},
    {"tok T=8 hoist-gamma", &ArmK1_tok8g,
     K1Fn<__half, true, 2, 8, true, false, true>(), true, false, 16, 512},
    {"inject-off (bound)", &ArmK1_injectoff,
     K1Fn<__half, false, 2, 1, true, false, false>(), false, true, 2, 512},
    {"const-fixed (bound)", &ArmK1_constfixed,
     K1Fn<__half, true, 2, 1, true, true, false>(), false, true, 2, 512},
    {"no-tiled-store (bound)", &ArmK1_notiled,
     K1Fn<__half, true, 2, 1, false, false, false>(), false, true, 2, 512},
    {"block-out-f16 (class B)", &ArmK1_blockoutf16,
     K1Fn<__half, true, 2, 1, true, false, false, __half>(), false, false, 2,
     512},
    {"kHalves=1", &ArmK1_khalves1,
     K1Fn<__half, true, 1, 1, true, false, false>(), true, false, 1, 256},
    {"loop-shape (class B)", &ArmK1_loopshape, kK1LoopShapeFn, false, false, 2,
     512},
    {"inject-gemm (bound)", &ArmK1_injectgemm,
     K1Fn<__half, false, 2, 1, true, false, false>(), false, true, 2, 512},
};

const Arm kK2Arms[] = {
    {"control (shipped)", &ArmK2_control,
     K2Fn<true, 2, 1, true, false, false>(), true, false, 2, 512},
    {"tok T=2", &ArmK2_tok2, K2Fn<true, 2, 2, true, false, false>(), true,
     false, 4, 512},
    {"tok T=4", &ArmK2_tok4, K2Fn<true, 2, 4, true, false, false>(), true,
     false, 8, 512},
    {"tok T=8", &ArmK2_tok8, K2Fn<true, 2, 8, true, false, false>(), true,
     false, 16, 512},
    {"tok T=4 hoist-gamma", &ArmK2_tok4g, K2Fn<true, 2, 4, true, false, true>(),
     true, false, 8, 512},
    {"tok T=8 hoist-gamma", &ArmK2_tok8g, K2Fn<true, 2, 8, true, false, true>(),
     true, false, 16, 512},
    {"inject-off (bound)", &ArmK2_injectoff,
     K2Fn<false, 2, 1, true, false, false>(), false, true, 2, 512},
    {"const-fixed (bound)", &ArmK2_constfixed,
     K2Fn<true, 2, 1, true, true, false>(), false, true, 2, 512},
    {"no-tiled-store (bound)", &ArmK2_notiled,
     K2Fn<true, 2, 1, false, false, false>(), false, true, 2, 512},
    {"block-out-f16 (class B)", &ArmK2_blockoutf16,
     K2Fn<true, 2, 1, true, false, false, __half>(), false, false, 2, 512},
    {"kHalves=1", &ArmK2_khalves1, K2Fn<true, 1, 1, true, false, false>(), true,
     false, 1, 256},
    {"inject-gemm (bound)", &ArmK2_injectgemm,
     K2Fn<false, 2, 1, true, false, false>(), false, true, 2, 512},
};

// ---- byte model (ay1 bytes.py) ---------------------------------------------

struct Bytes {
  double read;
  double write;
};

Bytes ModelK1(std::size_t n) {
  // res16 read, block_out read, gamma + inject_w + inject partials read;
  // xn_half + xn_q8t + inject partials + defer_w written (kDefer).
  const double r = static_cast<double>(n) * (kHcDim * 2 + kHidden * 4 + 32) +
                   32768.0 + 131072.0;
  const double w = static_cast<double>(n) * (kHcDim * 2 + 9216 + 32 + 16);
  return {r, w};
}
Bytes ModelK2(std::size_t n) {
  const double r =
      static_cast<double>(n) * (kHcDim * 2 + kHidden * 4 + kUsed * kHidden * 2 +
                                kHidden * 4 + 32 + 32 + 16) +
      32768.0 + 131072.0;
  const double w =
      static_cast<double>(n) * (kHcDim * 2 + kHcDim * 2 + 9216 + 32);
  return {r, w};
}
double ConstL2(std::size_t n) {
  return static_cast<double>(n) * (32768.0 + 131072.0);
}

// ---- run --------------------------------------------------------------------

struct Result {
  double ms = 0.0;
  double mad = 0.0;
};

Result Time(const Arm& arm, const BufSet sets[kCopies], std::size_t n,
            int rounds, int iters) {
  for (int i = 0; i < 3; ++i) {
    arm.fn(sets[i % kCopies], n);
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::printf("FATAL: launch error\n");
    std::exit(1);
  }
  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  std::vector<double> ms;
  for (int r = 0; r < rounds; ++r) {
    (void)hipEventRecord(start, nullptr);
    for (int i = 0; i < iters; ++i) {
      arm.fn(sets[(r * iters + i) % kCopies], n);
    }
    (void)hipEventRecord(stop, nullptr);
    (void)hipEventSynchronize(stop);
    float elapsed = 0.0F;
    (void)hipEventElapsedTime(&elapsed, start, stop);
    ms.push_back(elapsed / iters);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(ms.begin(), ms.end());
  const double med = ms[ms.size() / 2];
  std::vector<double> dev;
  for (double v : ms)
    dev.push_back(std::fabs(v - med));
  std::sort(dev.begin(), dev.end());
  return {med, dev[dev.size() / 2]};
}

unsigned long long DiffCount(const void* a, const void* b, std::size_t bytes,
                             Buffer& counter) {
  (void)hipMemset(counter.ptr, 0, sizeof(unsigned long long));
  const std::size_t nwords = bytes / 4;
  if (nwords == 0)
    return 0;
  const unsigned grid =
      static_cast<unsigned>(std::min<std::size_t>(1024, (nwords + 255) / 256));
  hipLaunchKernelGGL(CountDiffWords, dim3(grid), dim3(256), 0, nullptr,
                     static_cast<const unsigned*>(a),
                     static_cast<const unsigned*>(b), nwords,
                     static_cast<unsigned long long*>(counter.ptr));
  unsigned long long host = 0;
  (void)hipMemcpy(&host, counter.ptr, sizeof(host), hipMemcpyDeviceToHost);
  return host;
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

int main(int argc, char** argv) {
  using namespace gufo::models::qwen4exp::rocm;
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 3;
  std::printf(
      "qwen4_hc_prefill_bench: rounds=%d iters=%d (median of rounds x "
      "iters launches, buffers rotated)\n",
      rounds, iters);

  const std::size_t n_max = kMaxRows;
  // Host fills (one pristine copy each).
  std::vector<std::uint16_t> h_res16(n_max * kHcDim);
  FillRandomBits(h_res16.data(), h_res16.size(), 0x1234567U);
  std::vector<float> h_block(n_max * kHidden);
  FillRandomF32(h_block.data(), h_block.size(), 0x2345678U, 1.0F);
  std::vector<__half> h_block16(n_max * kHidden);
  for (std::size_t i = 0; i < h_block.size(); ++i) {
    h_block16[i] = __float2half_rn(h_block[i]);
  }
  std::vector<__half> h_expert(n_max * kUsed * kHidden);
  FillRandomF16(h_expert.data(), h_expert.size(), 0x3456789U, 0.25F);
  std::vector<float> h_weights(n_max * kUsed);
  FillRandomF32(h_weights.data(), h_weights.size(), 0x456789AU, 0.25F);
  std::vector<float> h_shared(n_max * kHidden);
  FillRandomF32(h_shared.data(), h_shared.size(), 0x56789ABU, 1.0F);
  std::vector<float> h_gate(n_max * kGateStride);
  FillRandomF32(h_gate.data(), h_gate.size(), 0x6789ABCU, 2.0F);
  std::vector<float> h_inject(n_max * kStreams * kInjectParts);
  FillRandomF32(h_inject.data(), h_inject.size(), 0x789ABCDU, 1.0F);
  std::vector<float> h_gamma(kHcDim);
  for (std::size_t i = 0; i < h_gamma.size(); ++i)
    h_gamma[i] = 1.0F;
  FillRandomF32(h_gamma.data(), h_gamma.size(), 0x89ABCDEU, 0.5F);
  for (float& v : h_gamma)
    v += 1.0F;
  std::vector<float> h_injectw(kStreams * kHcDim);
  FillRandomF32(h_injectw.data(), h_injectw.size(), 0x9ABCDEFU, 0.05F);
  std::vector<float> h_priorw(n_max * kStreams);
  for (std::size_t i = 0; i < h_priorw.size(); ++i) {
    h_priorw[i] = 1.0F + 0.1F * static_cast<float>(i % 7);
  }

  BufSet sets[kCopies];
  for (int c = 0; c < kCopies; ++c) {
    BufSet& s = sets[c];
    auto upload = [&](Buffer& buf, const void* host, std::size_t bytes) {
      buf = Alloc(bytes);
      (void)hipMemcpy(buf.ptr, host, bytes, hipMemcpyHostToDevice);
    };
    Buffer tmp;
    upload(tmp, h_res16.data(), Res16Bytes(n_max));
    s.res16 = tmp.ptr;
    upload(tmp, h_block.data(), n_max * kHidden * 4);
    s.block_out = tmp.ptr;
    upload(tmp, h_block16.data(), n_max * kHidden * 2);
    s.block_out16 = tmp.ptr;
    upload(tmp, h_expert.data(), n_max * kUsed * kHidden * 2);
    s.expert_out = tmp.ptr;
    upload(tmp, h_weights.data(), n_max * kUsed * 4);
    s.weights = tmp.ptr;
    upload(tmp, h_shared.data(), n_max * kHidden * 4);
    s.shared_out = tmp.ptr;
    upload(tmp, h_gate.data(), n_max * kGateStride * 4);
    s.gate = tmp.ptr;
    upload(tmp, h_inject.data(), n_max * kStreams * kInjectParts * 4);
    s.inject_in = tmp.ptr;
    upload(tmp, h_gamma.data(), kHcDim * 4);
    s.gamma = tmp.ptr;
    upload(tmp, h_injectw.data(), kStreams * kHcDim * 4);
    s.inject_w = tmp.ptr;
    upload(tmp, h_priorw.data(), n_max * kStreams * 4);
    s.prior_w = tmp.ptr;
    s.xn = Alloc(XnBytes(n_max)).ptr;
    s.xn_q8 = Alloc(XnQ8Bytes(n_max)).ptr;
    s.defer_out = Alloc(n_max * kStreams * 4).ptr;
    s.inject_out = Alloc(n_max * kStreams * kInjectParts * 4).ptr;
    s.gemm_out = Alloc(n_max * kStreams * 4).ptr;
  }
  // Pristine res16 for restoring before bitwise runs.
  Buffer pristine_res = Alloc(Res16Bytes(n_max));
  (void)hipMemcpy(pristine_res.ptr, h_res16.data(), Res16Bytes(n_max),
                  hipMemcpyHostToDevice);
  // Reference outputs (the control's).
  Buffer ref[5];
  ref[0] = Alloc(Res16Bytes(n_max));                    // res16
  ref[1] = Alloc(XnBytes(n_max));                       // xn
  ref[2] = Alloc(XnQ8Bytes(n_max));                     // xn_q8
  ref[3] = Alloc(n_max * kStreams * kInjectParts * 4);  // inject_out (or defer)
  ref[4] = Alloc(n_max * kStreams * 4);                 // defer_out / gemm_out
  Buffer diff_counter = Alloc(sizeof(unsigned long long));

  std::printf(
      "buffers: %d copies of every buffer incl. constants; rows "
      "{2048,4096,8192,14336}\n",
      kCopies);
  std::printf(
      "# kernel\tarm\tn\tms\tmad\tGB/s\t%%ceil\tconstGB/s\tgrid\t"
      "wg\tVGPR\tLDS\tspillB\twaves\tdiff\tnote\n");

  const std::size_t rows_list[] = {2048, 4096, 8192, 14336};

  // Resource print.
  auto print_attr = [](const char* name, const void* fn) {
    if (fn == nullptr)
      return;
    const Attributes a = Attr(fn);
    std::printf("# %s: VGPR %d, LDS %d, scratch(thread) %d, waves %d\n", name,
                a.vgpr, a.lds, a.scratch, Waves(a.vgpr));
  };
  print_attr("inject-gemm", kInjectGemmFn);

  struct KernelSpec {
    const char* name;
    const Arm* arms;
    int count;
    bool is_k1;
  };
  const KernelSpec specs[] = {
      {"K1", kK1Arms, static_cast<int>(sizeof(kK1Arms) / sizeof(kK1Arms[0])),
       true},
      {"K2", kK2Arms, static_cast<int>(sizeof(kK2Arms) / sizeof(kK2Arms[0])),
       false},
  };

  for (const KernelSpec& spec : specs) {
    for (std::size_t n : rows_list) {
      const std::size_t res_bytes = (spec.is_k1 ? 0 : Res16Bytes(n));
      const std::size_t xn_bytes = XnBytes(n);
      const std::size_t q8_bytes = XnQ8Bytes(n);
      const std::size_t inj_bytes = n * kStreams * kInjectParts * 4;
      const std::size_t def_bytes = n * kStreams * 4;
      const std::size_t gem_bytes = n * kStreams * 4;
      // ---- bitwise: run the control on copy 0 and snapshot its outputs ----
      BufSet& b0 = sets[0];
      auto reset_inputs = [&]() {
        (void)hipMemcpy(b0.res16, pristine_res.ptr, Res16Bytes(n),
                        hipMemcpyDeviceToDevice);
      };
      auto zero_outputs = [&]() {
        (void)hipMemset(b0.xn, 0, xn_bytes);
        (void)hipMemset(b0.xn_q8, 0, q8_bytes);
        (void)hipMemset(b0.inject_out, 0, inj_bytes);
        (void)hipMemset(b0.gemm_out, 0, gem_bytes);
        (void)hipMemset(b0.defer_out, 0, def_bytes);
      };
      reset_inputs();
      zero_outputs();
      spec.arms[0].fn(b0, n);
      (void)hipDeviceSynchronize();
      (void)hipMemcpy(ref[0].ptr, b0.res16, Res16Bytes(n),
                      hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref[1].ptr, b0.xn, xn_bytes, hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref[2].ptr, b0.xn_q8, q8_bytes, hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref[3].ptr, b0.inject_out, inj_bytes,
                      hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref[4].ptr, spec.is_k1 ? b0.defer_out : b0.gemm_out,
                      def_bytes, hipMemcpyDeviceToDevice);

      for (int a = 0; a < spec.count; ++a) {
        const Arm& arm = spec.arms[a];
        unsigned long long diff = 0;
        if (a != 0) {
          reset_inputs();
          zero_outputs();
          arm.fn(b0, n);
          (void)hipDeviceSynchronize();
          diff += DiffCount(ref[0].ptr, b0.res16, Res16Bytes(n), diff_counter);
          diff += DiffCount(ref[1].ptr, b0.xn, xn_bytes, diff_counter);
          diff += DiffCount(ref[2].ptr, b0.xn_q8, q8_bytes, diff_counter);
          diff += DiffCount(ref[3].ptr, b0.inject_out, inj_bytes, diff_counter);
          if (spec.is_k1) {
            diff +=
                DiffCount(ref[4].ptr, b0.defer_out, def_bytes, diff_counter);
          } else {
            diff += DiffCount(ref[4].ptr, b0.gemm_out, gem_bytes, diff_counter);
          }
        }
        const Result r = Time(arm, sets, n, rounds, iters);
        const Bytes by = spec.is_k1 ? ModelK1(n) : ModelK2(n);
        const double total = by.read + by.write;
        const double gbs = total / (r.ms * 1e6);
        const double const_gbs = ConstL2(n) / (r.ms * 1e6);
        const Attributes at = Attr(arm.func);
        const unsigned grid =
            static_cast<unsigned>((n + arm.grid_div - 1) / arm.grid_div);
        std::printf("%s\t%s\t%zu\t%.3f\t%.3f\t%.1f\t%.1f\t%.1f\t%u\t%u\t",
                    spec.name, arm.name, n, r.ms, r.mad, gbs,
                    100.0 * gbs / 238.57, const_gbs, grid, arm.threads);
        if (at.vgpr != 0) {
          std::printf("%d\t%d\t%d\t%d", at.vgpr, at.lds, at.scratch,
                      Waves(at.vgpr));
        } else {
          std::printf("-\t-\t-\t-");
        }
        if (a == 0) {
          std::printf("\tref\tcontrol\n");
        } else if (arm.bound) {
          std::printf("\t%llu\tbound (not valid)\n", diff);
        } else if (arm.class_a) {
          std::printf("\t%llu\t%s\n", diff,
                      diff == 0 ? "class A exact" : "DIFFERS");
        } else {
          std::printf("\t%llu\tclass B (differs by design)\n", diff);
        }
        std::fflush(stdout);
      }
      // Non-vacuity: one gamma element perturbed by 1e-2 must move the
      // control's outputs at this row count.
      if (n == 2048) {
        std::vector<float> gamma_mod = h_gamma;
        gamma_mod[17] += 1e-2F;
        (void)hipMemcpy(sets[0].gamma, gamma_mod.data(), kHcDim * 4,
                        hipMemcpyHostToDevice);
        reset_inputs();
        zero_outputs();
        spec.arms[0].fn(b0, n);
        (void)hipDeviceSynchronize();
        const unsigned long long dxn =
            DiffCount(ref[1].ptr, b0.xn, xn_bytes, diff_counter);
        const unsigned long long dinj =
            DiffCount(ref[3].ptr, b0.inject_out, inj_bytes, diff_counter);
        std::printf(
            "# non-vacuity %s n=%zu: gamma[17]+=1e-2 moves %llu xn "
            "words and %llu inject words\n",
            spec.name, n, dxn, dinj);
        (void)hipMemcpy(sets[0].gamma, h_gamma.data(), kHcDim * 4,
                        hipMemcpyHostToDevice);
      }
    }
  }

  std::printf("# done\n");
  return 0;
}

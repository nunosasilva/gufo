// Gated DeltaNet prefill recurrence (Qwen4-35B-A3B / qwen4exp) on gfx1151:
// the shipped `GdnPrefillKernel<kRaw>` and the arms `ba1` pre-registered.
//
// `ba1` puts the GDN bucket at 14.0 % of a served prefill pass's wall and the
// recurrence kernel `GdnPrefillKernel<kRaw>` at 123 ms of it (10.1 % of wall):
// 32 blocks on 40 CUs (one block per value head, 256 threads = 8 waves, 2
// waves/SIMD), 192 VGPR, 16.9 KB LDS, scalar fp32 VALU only, 256 VALU
// instructions per lane per token at a measured 0.20-0.25 IPC stalled on
// 32-deep FMA chains, a barrier per 4-token window and LDS reads. Its rows are
// independent, so splitting a head over blocks, halving the state rows per lane
// (`kRows = 1`) and widening the staging window are pure block/window remaps:
// every one of them keeps each row's arithmetic and FMA order.
//
// What is reproduced, and what is not:
//   * `GdnPrefillKernelB` below is `GdnPrefillKernel` copied from
//     `src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp` with the
//     five geometry constants turned into template arguments (marked BENCH:):
//     kWaves (block waves), kRows (state rows per lane), kW (tokens per LDS
//     window), kAhead (windows of loads in flight) and kRowBlocks (blocks per
//     value head). The shipped instantiation `<kOutput, 8, 2, 4, 3, 1>` is the
//     control; `GdnRawEpilogueKernel` and every helper come from the
//     production translation unit, included verbatim.
//   * The two-stream arm runs the production `DenseF16GEMMKernel` Z-tile
//     launch of `DenseF16SsmGemm` (m = 12,288 = 8,192 q/k/v + 4,096 z,
//     k = 2,048, first_row_tile 32, grid (32, 16) = 512 blocks, Q8_0 weights,
//     `kernels_gemm.hip.cpp` included verbatim) on a side stream beside the
//     recurrence, waits on its completion event before the epilogue: the
//     engine's per-layer critical path (`GatedDeltaNet` with `z_ready`). The
//     engine's fixed 0.77 ms of alpha/beta + conv work that runs before the
//     recurrence (and so gives Z a head start) is not modelled: Z starts
//     simultaneously with the recurrence here, which is the conservative
//     direction for a gain that exposes Z.
//   * Geometry is Qwen4's: v_heads 32, k_heads 16, d 128, conv channels 8,192,
//     z 4,096, projection 12,288, hidden 2,048.
//   * Four independent copies of every buffer, rotated launch to launch (the
//     state included), so nothing is measured out of the 32 MiB MALL.
//   * Every arm is compared bit for bit against the shipped control on the
//     same inputs (state, raw rows, F16 output bytes) at ragged widths
//     1/7/31/2,048/4,095/4,096 and with an in-pass checkpoint at rows 31
//     (token 17) and 4,095 (token 2,048), with a one-element gate perturbation
//     as the per-arm non-vacuity column.
//
//   tools/bench/build.sh qwen4_gdn_prefill_bench
//   /tmp/qwen4_gdn_prefill_bench [rounds] [iters]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp"

namespace gufo::models::qwen4exp::rocm {

// The wave64 W8A8 unit and the grouped small GEMM are not linked here and
// never called.
void W8A8GemmWave64(const void*, const void*, float*, std::size_t, std::size_t,
                    std::size_t, hipStream_t) {
  std::abort();
}
void SmallGemm(const void*, WeightType, const float*, float*, std::uint32_t,
               std::uint32_t, std::uint32_t, hipStream_t) {
  std::abort();
}
std::uint32_t HcInjectPartsVec4(std::uint32_t hidden) {
  return (hidden + 1023) / 1024;
}

namespace {

// ---- BENCH: GdnPrefillKernel with its geometry as template knobs -----------

template<GdnOutput kOutput, int kWaves, int kRows, int kW, int kAhead,
         int kRowBlocks>
__launch_bounds__(kWaves * 32) __global__
    void GdnPrefillKernelB(const float* conv_out, const float* alpha_beta,
                           const float* a, const float* dt, const float* z,
                           std::uint32_t z_stride, const float* norm_w,
                           float* state, float* out, void* out_q8,
                           __half* out_half, void* out_q8_1,
                           std::uint32_t out_half_stride,
                           std::uint32_t n_tokens, std::uint32_t k_heads,
                           std::uint32_t v_heads, float eps,
                           GdnCheckpoint checkpoint) {
  constexpr int d = kGdnDim;
  constexpr int kKeysPerLane = 32;
  constexpr int kVec = kKeysPerLane / 4;
  constexpr int kLanesPerRow = d / kKeysPerLane;
  constexpr int kRowsPerWave = (32 / kLanesPerRow) * kRows;
  constexpr int kLoadWaves = kWaves / 2;
  constexpr int kTokPerWave = kW / kLoadWaves;
  constexpr int kPerLane = d / 32;
  static_assert(kW % kLoadWaves == 0, "a load wave stages kTokPerWave tokens");
  static_assert(kRowsPerWave * kWaves * kRowBlocks == d,
                "one head per block set");
  static_assert(kAhead >= 2, "two windows ahead keeps cur and next apart");
  static_assert(d == 32 * 4, "one float4 of q, k, v or z per lane and token");
  // kRaw runs beside the side stream's Z projection: raising the wave
  // priority keeps the serial recurrence from queuing behind its WMMA waves.
  if constexpr (kOutput == GdnOutput::kRaw)
    __builtin_amdgcn_s_setprio(3);
  const int h = blockIdx.x;
  const int row_block = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int segment = lane % kLanesPerRow;
  const int row_group = lane / kLanesPerRow;
  const int kh = h % k_heads;
  const int vec0 = segment * kVec;
  const int channels = 2 * k_heads * d + v_heads * d;
  const int last = static_cast<int>(n_tokens) - 1;
  const int n_windows = (static_cast<int>(n_tokens) + kW - 1) / kW;

  // Row rr of this lane within the head.
  const auto row_local = [&](int rr) {
    return row_block * (kRowsPerWave * kWaves) + wave * kRowsPerWave +
           rr * (32 / kLanesPerRow) + row_group;
  };

  // q and k rows, the head's v rows and the three scales and two gates per
  // token in two window slots; the raw output rows in two, and z in three:
  // a window's z is committed with it, while the previous window's epilogue
  // may still read its own.
  __shared__ float4 s_qk[2][2][kW][d / 4];
  __shared__ float4 s_v[2][kW][d / 4];
  __shared__ float s_misc[2][kW][5];
  __shared__ float s_o[2][kW][d];
  __shared__ float4 s_z[3][kW][d / 4];

  float4 s[kRows][kVec];
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    const auto* state4 = reinterpret_cast<const float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      s[rr][i] = state4[vec0 + i];
    }
  }

  // BENCH: waves 0..kLoadWaves-1 stage q/k, the rest v (and z); each stages
  // kTokPerWave tokens per commit.
  const bool qk_wave = wave < kLoadWaves;
  const int load_base = (wave % kLoadWaves) * kTokPerWave;
  // q or v, then k or z: float4 `lane` of the token's rows.
  const float* src0 =
      conv_out + (qk_wave ? kh * d : (2 * k_heads + h) * d) + lane * 4;
  const float* src1 = qk_wave ? src0 + k_heads * d : z + h * d + lane * 4;
  const std::size_t stride1 = qk_wave ? channels : z_stride;
  // Even lanes load alpha, odd lanes beta.
  const float* gate_src = alpha_beta + h + (lane % 2 == 1 ? v_heads : 0);
  const float a_h = a[h];
  const float dt_h = dt[h];
  // A token's 32 q/k float4 are stored [i][segment] so the four segments of
  // a row's lanes read adjacent 16-byte chunks.
  const int qk_slot = ((lane % kVec) * kLanesPerRow) + (lane / kVec);

  struct Window {
    float4 x0[kTokPerWave];
    float4 x1[kTokPerWave];
    float gate[kTokPerWave];
  };
  Window r[kAhead];
  // Past the last token the rows are clamped to it and never used.
  const auto load_window = [&](int w, Window& win) {
#pragma unroll
    for (int kk = 0; kk < kTokPerWave; ++kk) {
      const auto t =
          static_cast<std::size_t>(min((w * kW) + load_base + kk, last));
      win.x0[kk] = *reinterpret_cast<const float4*>(src0 + t * channels);
      if (kOutput != GdnOutput::kRaw || qk_wave)
        win.x1[kk] = *reinterpret_cast<const float4*>(src1 + t * stride1);
      win.gate[kk] = gate_src[t * 2 * v_heads];
    }
  };
  const auto commit_window = [&](const Window& win, int lds, int zslot) {
    if (qk_wave) {
#pragma unroll
      for (int kk = 0; kk < kTokPerWave; ++kk) {
        const int tl = load_base + kk;
        const float4 q4 = win.x0[kk];
        const float4 k4 = win.x1[kk];
        s_qk[lds][0][tl][qk_slot] = q4;
        s_qk[lds][1][tl][qk_slot] = k4;
        // The products and sums of the former standalone norm kernel,
        // spelled out: inlined here, fast-math reassociated them (and added
        // eps before the last butterfly step).
        const auto dot4 = [](float4 x, float4 y) {
          return Materialize(__builtin_fmaf(
              x.w, y.w,
              __builtin_fmaf(x.z, y.z, __builtin_fmaf(x.y, y.y, x.x * y.x))));
        };
        float qs = dot4(q4, q4);
        float ks = dot4(k4, k4);
        float kq = dot4(k4, q4);
#pragma unroll
        for (unsigned offset = 16; offset > 0; offset >>= 1) {
          qs = Materialize(qs + XorLane(qs, offset));
          ks = Materialize(ks + XorLane(ks, offset));
          kq = Materialize(kq + XorLane(kq, offset));
        }
        if (lane == 0) {
          s_misc[lds][tl][0] = rsqrtf(ks + eps);
          s_misc[lds][tl][1] = rsqrtf(qs + eps) * rsqrtf(static_cast<float>(d));
          s_misc[lds][tl][2] = kq;
        }
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < kTokPerWave; ++kk) {
        const int tl = load_base + kk;
        s_v[lds][tl][lane] = win.x0[kk];
        if constexpr (kOutput != GdnOutput::kRaw)
          s_z[zslot][tl][lane] = win.x1[kk];
        if (lane == 0) {
          s_misc[lds][tl][3] = __expf(a_h * SoftplusF(win.gate[kk] + dt_h));
        } else if (lane == 1) {
          s_misc[lds][tl][4] = SigmoidF(win.gate[kk]);
        }
      }
    }
  };

  const int epilogue_group = wave / kLoadWaves;
  float nw[kPerLane];
#pragma unroll
  for (int r = 0; r < kPerLane; ++r) {
    nw[r] = norm_w[r * 32 + lane];
  }
  const auto epilogue = [&](int w, int zslot) {
#pragma unroll
    for (int kk = 0; kk < kTokPerWave; ++kk) {
      const int tl = load_base + kk;
      const int t = (w * kW) + tl;
      if (t >= static_cast<int>(n_tokens)) {
        continue;
      }
      if constexpr (kOutput == GdnOutput::kRaw) {
        // BENCH: a row-split block writes only its own state rows.
        constexpr int kOutPerLane = (kRowsPerWave * kWaves) / 32;
        const int row_base = row_block * (kRowsPerWave * kWaves);
        float* dst = out + ((static_cast<std::size_t>(t) * v_heads) + h) * d +
                     row_base + lane;
#pragma unroll
        for (int r = 0; r < kOutPerLane; ++r)
          dst[r * 32] = s_o[w & 1][tl][row_base + r * 32 + lane];
        continue;
      }
      const auto* zrow = reinterpret_cast<const float*>(s_z[zslot][tl]);
      float v[kPerLane];
      float zv[kPerLane];
#pragma unroll
      for (int r = 0; r < kPerLane; ++r) {
        v[r] = s_o[w & 1][tl][r * 32 + lane];
        zv[r] = zrow[r * 32 + lane];
      }
      GdnEpilogueRow(
          v, zv, nw, (static_cast<std::size_t>(t) * v_heads) + h, lane, v_heads,
          eps, out, kOutput == GdnOutput::kQ8 ? out_q8 : nullptr,
          kOutput == GdnOutput::kHalf ? out_half : nullptr,
          kOutput == GdnOutput::kF32Q8_1 ? out_q8_1 : nullptr, out_half_stride);
    }
  };
  // Only LDS needs ordering at the window barriers; a full __syncthreads
  // would also drain the loads still in flight for later windows.
  const auto lds_barrier = [] {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
  };

  std::uint32_t next_checkpoint = NextCheckpoint(checkpoint, 0);
#pragma unroll
  for (int k = 0; k < kAhead; ++k)
    load_window(k, r[k]);
  commit_window(r[0], 0, 0);
  lds_barrier();
  // Window w = kAhead*m + k: `cur` held it (committed already) and takes
  // window w + kAhead; `next` holds window w + 1, committed after this
  // window's tokens. Window w's z slot is w % 3 (three slots, so it is
  // overwritten only two windows after its barrier).
  const auto window = [&](int w, Window& cur, const Window& next) {
    if (w >= n_windows) {
      return;
    }
    const int lds = w & 1;
    load_window(w + kAhead, cur);
    const int t_end = min(kW, static_cast<int>(n_tokens) - (w * kW));
    for (int tl = 0; tl < t_end; ++tl) {
      const float4* q4 = s_qk[lds][0][tl];
      const float4* k4 = s_qk[lds][1][tl];
      // Wave-uniform: from an SGPR, the decays pair into dual issues.
      const float decay = __builtin_bit_cast(
          float, __builtin_amdgcn_readfirstlane(
                     __builtin_bit_cast(int, s_misc[lds][tl][3])));
      float u[kRows];
      float p[kRows];
      float4 kc[kVec];
      // Each row's u and p are one sequential FMA chain over its 32 keys in
      // natural order, the first term a plain product: the order the
      // single-row kernel compiled to, written out so it cannot change.
#pragma unroll
      for (int i = 0; i < kVec; ++i) {
        const float4 qv = q4[(i * kLanesPerRow) + segment];
        kc[i] = k4[(i * kLanesPerRow) + segment];
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          s[rr][i].x *= decay;
          s[rr][i].y *= decay;
          s[rr][i].z *= decay;
          s[rr][i].w *= decay;
          if (i == 0) {
            u[rr] = s[rr][i].x * kc[i].x;
            p[rr] = s[rr][i].x * qv.x;
          } else {
            u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
            p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
          }
          u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
          u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
          p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
        }
      }
      const float inv_k = s_misc[lds][tl][0];
      const float q_scale = s_misc[lds][tl][1];
      const float kq = s_misc[lds][tl][2];
      const float beta = s_misc[lds][tl][4];
#pragma unroll
      for (int rr = 0; rr < kRows; ++rr) {
        GdnRowReduce(u[rr], p[rr]);
        const int row = row_local(rr);
        const float v = reinterpret_cast<const float*>(s_v[lds][tl])[row];
        // (v - u * inv_k) * beta with the product fused into the subtract.
        float delta = __builtin_fmaf(-u[rr], inv_k, v) * beta;
        // Keeps fast-math from folding beta * inv_k across the two products.
        asm volatile("" : "+v"(delta));
        const float update = delta * inv_k;
        // The row's four lanes hold the same reduced value and store it
        // together: a branch here would split the rows' code into separate
        // blocks and serialize their FMA chains.
        s_o[lds][tl][row] = __builtin_fmaf(kq, update, p[rr]) * q_scale;
#pragma unroll
        for (int i = 0; i < kVec; ++i) {
          s[rr][i].x = __builtin_fmaf(update, kc[i].x, s[rr][i].x);
          s[rr][i].y = __builtin_fmaf(update, kc[i].y, s[rr][i].y);
          s[rr][i].z = __builtin_fmaf(update, kc[i].z, s[rr][i].z);
          s[rr][i].w = __builtin_fmaf(update, kc[i].w, s[rr][i].w);
        }
      }
      const auto done = static_cast<std::uint32_t>((w * kW) + tl + 1);
      if (done == next_checkpoint) [[unlikely]] {
        float* const captured = CheckpointState(checkpoint, done);
#pragma unroll
        for (int rr = 0; rr < kRows; ++rr) {
          auto* target = reinterpret_cast<float4*>(
              captured + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
          for (int i = 0; i < kVec; ++i)
            target[vec0 + i] = s[rr][i];
        }
        next_checkpoint = NextCheckpoint(checkpoint, done);
      }
    }
    // The other q/k/v slot was last read one window ago (before the
    // previous barrier), so window w + 1 goes in without a second barrier.
    // Its output rows were read by the previous window's epilogue, which
    // finished before this window started.
    if (w + 1 < n_windows) {
      commit_window(next, lds ^ 1, (w + 1) % 3);
    }
    lds_barrier();
    if (epilogue_group == lds) {
      epilogue(w, w % 3);
    }
  };
  for (int w = 0; w < n_windows; w += kAhead) {
#pragma unroll
    for (int k = 0; k < kAhead; ++k)
      window(w + k, r[k], r[(k + 1) % kAhead]);
  }
#pragma unroll
  for (int rr = 0; rr < kRows; ++rr) {
    auto* state4 = reinterpret_cast<float4*>(
        state + (static_cast<std::size_t>(h) * d + row_local(rr)) * d);
#pragma unroll
    for (int i = 0; i < kVec; ++i) {
      state4[vec0 + i] = s[rr][i];
    }
  }
}

// ---- harness ---------------------------------------------------------------

constexpr std::uint32_t kKHeads = 16;
constexpr std::uint32_t kVHeads = 32;
constexpr std::uint32_t kDim = 128;
constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kChannels =
    2 * kKHeads * kDim + kVHeads * kDim;         // 8192
constexpr std::uint32_t kZ = kVHeads * kDim;     // 4096
constexpr std::uint32_t kProj = kChannels + kZ;  // 12288
constexpr std::uint32_t kHalfStride = kZ + 32;
constexpr int kCopies = 4;
constexpr int kMaxRows = 8192;
constexpr double kPeakDram = 238.57;  // GB/s, tools/bench/gfx1151_peak.hip

struct Buffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

Buffer Alloc(std::size_t bytes) {
  Buffer b;
  b.bytes = bytes;
  if (hipMalloc(&b.ptr, bytes) != hipSuccess || b.ptr == nullptr) {
    std::printf("FATAL: hipMalloc(%zu) failed\n", bytes);
    std::exit(1);
  }
  return b;
}

void Upload(Buffer& buf, const void* host, std::size_t bytes) {
  buf = Alloc(bytes);
  if (hipMemcpy(buf.ptr, host, bytes, hipMemcpyHostToDevice) != hipSuccess) {
    std::printf("FATAL: upload\n");
    std::exit(1);
  }
}

unsigned g_seed = 0x1234567U;
void FillRandomF32(float* dst, std::size_t n, float scale,
                   float offset = 0.0F) {
  for (std::size_t i = 0; i < n; ++i) {
    g_seed = g_seed * 1664525U + 1013904223U;
    const float u = static_cast<float>(g_seed >> 8) / 16777216.0F - 0.5F;
    dst[i] = offset + scale * u;
  }
}
void FillRandomF16(__half* dst, std::size_t n, float scale) {
  for (std::size_t i = 0; i < n; ++i) {
    g_seed = g_seed * 1664525U + 1013904223U;
    const float u = static_cast<float>(g_seed >> 8) / 16777216.0F - 0.5F;
    dst[i] = __float2half_rn(scale * u);
  }
}
// Q8_0 rows like the dense bench: 34 B per 32 values, power-of-two scales.
void FillWeights(Q8_0Block* w, std::size_t rows, std::size_t k) {
  const std::size_t blocks = k / 32;
  unsigned state = 0x2468ace1U;
  for (std::size_t r = 0; r < rows; ++r) {
    for (std::size_t b = 0; b < blocks; ++b) {
      Q8_0Block& blk = w[r * blocks + b];
      for (int i = 0; i < 32; ++i) {
        state = state * 1664525U + 1013904223U;
        blk.qs[i] = static_cast<std::int8_t>(state >> 24);
      }
      blk.d = __float2half(0.015625F * static_cast<float>(1 + (state % 4)));
    }
  }
}

struct BufSet {
  float* conv;       // conv_scratch [rows][8192]
  float* qkvz;       // [rows][12288]; z rows at +kChannels, stride kProj
  float* raw;        // [rows][4096]
  __half* out_half;  // [rows][kHalfStride]
  float* state;      // [32][128][128]
  float* alpha_beta;
  float* a;
  float* dt;
  float* norm_w;
  float* conv_w;
  float* conv_state;
  const __half* x;     // Z GEMM input [rows][2048]
  const Q8_0Block* w;  // Z GEMM weights [12288][2048] Q8_0
};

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

struct Attributes {
  int vgpr = 0;
  int lds = 0;
  int scratch = 0;
};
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

// ---- arms ------------------------------------------------------------------

using LaunchFn = void (*)(const BufSet&, std::uint32_t rows,
                          hipStream_t stream);

template<GdnOutput kOut, int kWaves, int kRows, int kW, int kAhead,
         int kRowBlocks>
constexpr auto GdnArm =
    &GdnPrefillKernelB<kOut, kWaves, kRows, kW, kAhead, kRowBlocks>;

template<GdnOutput kOut, int kWaves, int kRows, int kW, int kAhead,
         int kRowBlocks>
void LaunchKernel(const BufSet& b, std::uint32_t rows, hipStream_t stream) {
  hipLaunchKernelGGL(
      (GdnPrefillKernelB<kOut, kWaves, kRows, kW, kAhead, kRowBlocks>),
      dim3(kVHeads, kRowBlocks), dim3(kWaves * 32), 0, stream, b.conv,
      b.alpha_beta, b.a, b.dt, b.qkvz + kChannels, kProj, b.norm_w, b.state,
      kOut == GdnOutput::kRaw ? b.raw : nullptr, nullptr,
      kOut == GdnOutput::kHalf ? b.out_half : nullptr, nullptr,
      kOut == GdnOutput::kHalf ? kHalfStride : 0, rows, kKHeads, kVHeads, 1e-6F,
      GdnCheckpoint{});
}

template<GdnOutput kOut, int kWaves, int kRows, int kW, int kAhead,
         int kRowBlocks>
const void* KernelPtr() {
  return reinterpret_cast<const void*>(
      &GdnPrefillKernelB<kOut, kWaves, kRows, kW, kAhead, kRowBlocks>);
}

void LaunchZ(const BufSet& b, std::uint32_t rows, hipStream_t stream) {
  const unsigned token_tiles = (rows + 127) / 128;
  const unsigned qkv_tiles = kChannels / 256;  // 32
  LaunchDense<DenseKernel<false, 256, 128, 2, 8, 1, 2, false, true>>(
      dim3(token_tiles, kProj / 256 - qkv_tiles), dim3(kThreads), stream, b.w,
      b.x, b.qkvz, rows, kProj, kHidden, nullptr, nullptr, nullptr, b.conv_w,
      b.conv, AttentionProjectionOutput{}, PassCheckpoints{}, 0, qkv_tiles,
      kChannels);
}

void LaunchEpilogue(const BufSet& b, std::uint32_t rows, hipStream_t stream) {
  const std::uint32_t n_rows = rows * kVHeads;
  hipLaunchKernelGGL((GdnRawEpilogueKernel<GdnOutput::kHalf>),
                     dim3((n_rows + 7) / 8), dim3(256), 0, stream, b.raw,
                     b.qkvz + kChannels, kProj, b.norm_w, nullptr, nullptr,
                     b.out_half, nullptr, kHalfStride, n_rows, kVHeads, 1e-6F);
}

// Checkpoint at `tok` rows into `dst` (one state buffer).
void MakeCheckpoint(GdnCheckpoint& c, std::uint32_t tok, float* dst) {
  c = GdnCheckpoint{};
  c.tokens[0] = tok;
  c.state[0] = dst;
  c.count = 1;
}

struct Arm {
  const char* name;
  LaunchFn fn;
  const void* kernel;
  int waves;
  int row_blocks;
  bool class_a;
  bool fused;
};

#define GDN_ARM(label, WAVES, ROWS, WIN, AHEAD, RBLK, CLASS_A, FUSED)      \
  void Arm_##label(const BufSet& b, std::uint32_t n, hipStream_t s) {      \
    LaunchKernel<GdnOutput::kRaw, WAVES, ROWS, WIN, AHEAD, RBLK>(b, n, s); \
  }

GDN_ARM(control, 8, 2, 4, 3, 1, true, false)
GDN_ARM(split2, 4, 2, 2, 3, 2, true, false)
GDN_ARM(split4, 2, 2, 1, 3, 4, true, false)
GDN_ARM(rows1_w8, 8, 1, 4, 3, 2, true, false)
GDN_ARM(rows1_w8_win8, 8, 1, 8, 2, 2, true, false)
GDN_ARM(rows1_w16_win8, 16, 1, 8, 3, 1, true, false)
GDN_ARM(win8_w8, 8, 2, 8, 3, 1, true, false)
GDN_ARM(win8_w8_ahead2, 8, 2, 8, 2, 1, true, false)
GDN_ARM(ahead2, 8, 2, 4, 2, 1, true, false)
GDN_ARM(ahead4, 8, 2, 4, 4, 1, true, false)
#undef GDN_ARM

void Arm_fused(const BufSet& b, std::uint32_t n, hipStream_t s) {
  LaunchKernel<GdnOutput::kHalf, 8, 2, 4, 3, 1>(b, n, s);
}

const Arm kArms[] = {
    {"control (shipped)", &Arm_control,
     KernelPtr<GdnOutput::kRaw, 8, 2, 4, 3, 1>(), 8, 1, true, false},
    {"split2 (64 blk x 128)", &Arm_split2,
     KernelPtr<GdnOutput::kRaw, 4, 2, 2, 3, 2>(), 4, 2, true, false},
    {"split4 (128 blk x 64)", &Arm_split4,
     KernelPtr<GdnOutput::kRaw, 2, 2, 1, 3, 4>(), 2, 4, true, false},
    {"rows1-w8 (64 blk x 256)", &Arm_rows1_w8,
     KernelPtr<GdnOutput::kRaw, 8, 1, 4, 3, 2>(), 8, 2, true, false},
    {"rows1-w8-win8", &Arm_rows1_w8_win8,
     KernelPtr<GdnOutput::kRaw, 8, 1, 8, 2, 2>(), 8, 2, true, false},
    {"rows1-w16-win8 (512)", &Arm_rows1_w16_win8,
     KernelPtr<GdnOutput::kRaw, 16, 1, 8, 3, 1>(), 16, 1, true, false},
    {"win8-w8 (2 tok/wave)", &Arm_win8_w8,
     KernelPtr<GdnOutput::kRaw, 8, 2, 8, 3, 1>(), 8, 1, true, false},
    {"win8-w8 ahead2", &Arm_win8_w8_ahead2,
     KernelPtr<GdnOutput::kRaw, 8, 2, 8, 2, 1>(), 8, 1, true, false},
    {"ahead2", &Arm_ahead2, KernelPtr<GdnOutput::kRaw, 8, 2, 4, 2, 1>(), 8, 1,
     true, false},
    {"ahead4", &Arm_ahead4, KernelPtr<GdnOutput::kRaw, 8, 2, 4, 4, 1>(), 8, 1,
     true, false},
    {"fused kHalf (shipped)", &Arm_fused,
     KernelPtr<GdnOutput::kHalf, 8, 2, 4, 3, 1>(), 8, 1, true, true},
};

// ---- timing ----------------------------------------------------------------

struct Result {
  double ms = 0.0;
  double mad = 0.0;
};

Result TimeSingle(const LaunchFn fn, const BufSet sets[kCopies],
                  std::uint32_t rows, int rounds, int iters) {
  for (int i = 0; i < 3; ++i)
    fn(sets[i % kCopies], rows, nullptr);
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
    for (int i = 0; i < iters; ++i)
      fn(sets[(r * iters + i) % kCopies], rows, nullptr);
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

struct TwoStreamResult {
  double layer_ms = 0.0;  // start .. epilogue end (main stream)
  double mad = 0.0;
  double span_ms = 0.0;  // recurrence launch .. wait end (gate metric)
  double gap_ms = 0.0;   // wait stall: e_r -> e_w on main
};

// The engine's per-layer chain: Z tiles on the side stream (started by
// z_start recorded on main), recurrence on main, wait z_ready, epilogue.
TwoStreamResult TimeTwoStream(const Arm& arm, const BufSet sets[kCopies],
                              std::uint32_t rows, int rounds, int iters) {
  hipStream_t main_stream = nullptr, side_stream = nullptr;
  if (hipStreamCreate(&main_stream) != hipSuccess ||
      hipStreamCreate(&side_stream) != hipSuccess) {
    std::printf("FATAL: hipStreamCreate\n");
    std::exit(1);
  }
  constexpr int kRing = 8;
  hipEvent_t z_start[kRing], z_ready[kRing], e_rs[kRing], e_r[kRing],
      e_w[kRing];
  for (int i = 0; i < kRing; ++i) {
    (void)hipEventCreate(&z_start[i]);
    (void)hipEventCreate(&z_ready[i]);
    (void)hipEventCreate(&e_rs[i]);
    (void)hipEventCreate(&e_r[i]);
    (void)hipEventCreate(&e_w[i]);
  }
  hipEvent_t start, stop;
  (void)hipEventCreate(&start);
  (void)hipEventCreate(&stop);
  int slot = 0;
  const auto iterate = [&](const BufSet& b, bool traced) {
    const int s = slot;
    slot = (slot + 1) % kRing;
    if (traced)
      (void)hipEventRecord(e_rs[s], main_stream);
    (void)hipEventRecord(z_start[s], main_stream);
    (void)hipStreamWaitEvent(side_stream, z_start[s], 0);
    LaunchZ(b, rows, side_stream);
    (void)hipEventRecord(z_ready[s], side_stream);
    if (arm.fused) {
      // The fused kernel reads z from its first token.
      (void)hipStreamWaitEvent(main_stream, z_ready[s], 0);
      arm.fn(b, rows, main_stream);
      if (traced)
        (void)hipEventRecord(e_r[s], main_stream);
    } else {
      arm.fn(b, rows, main_stream);
      if (traced)
        (void)hipEventRecord(e_r[s], main_stream);
      (void)hipStreamWaitEvent(main_stream, z_ready[s], 0);
      if (traced)
        (void)hipEventRecord(e_w[s], main_stream);
      LaunchEpilogue(b, rows, main_stream);
    }
  };
  // Monotonic iteration index for the buffer rotation.
  int iter_no = 0;
  for (int i = 0; i < 3; ++i) {
    iterate(sets[iter_no % kCopies], false);
    ++iter_no;
  }
  if (hipDeviceSynchronize() != hipSuccess) {
    std::printf("FATAL: two-stream launch error\n");
    std::exit(1);
  }
  TwoStreamResult out;
  std::vector<double> ms;
  for (int r = 0; r < rounds; ++r) {
    if (hipDeviceSynchronize() != hipSuccess) {
      std::printf("FATAL: sync\n");
      std::exit(1);
    }
    (void)hipEventRecord(start, main_stream);
    for (int i = 0; i < iters; ++i) {
      iterate(sets[iter_no % kCopies], false);
      ++iter_no;
    }
    (void)hipEventRecord(stop, main_stream);
    (void)hipEventSynchronize(stop);
    float elapsed = 0.0F;
    (void)hipEventElapsedTime(&elapsed, start, stop);
    ms.push_back(elapsed / iters);
  }
  std::sort(ms.begin(), ms.end());
  out.layer_ms = ms[ms.size() / 2];
  std::vector<double> dev;
  for (double v : ms)
    dev.push_back(std::fabs(v - out.layer_ms));
  std::sort(dev.begin(), dev.end());
  out.mad = dev[dev.size() / 2];
  // Traced pass for the recurrence span and the wait gap.
  std::vector<double> spans, gaps;
  const std::size_t base_slot = static_cast<std::size_t>(slot);
  const int gap_iters = std::max(iters, 3);
  for (int i = 0; i < gap_iters; ++i) {
    iterate(sets[iter_no % kCopies], true);
    ++iter_no;
  }
  (void)hipDeviceSynchronize();
  for (int i = 0; i < gap_iters; ++i) {
    const int s = static_cast<int>((base_slot + i) % kRing);
    float span = 0.0F, gap = 0.0F;
    if (arm.fused) {
      (void)hipEventElapsedTime(&span, e_rs[s], e_r[s]);
    } else {
      (void)hipEventElapsedTime(&span, e_rs[s], e_w[s]);
      (void)hipEventElapsedTime(&gap, e_r[s], e_w[s]);
    }
    spans.push_back(span);
    gaps.push_back(gap);
  }
  std::sort(spans.begin(), spans.end());
  std::sort(gaps.begin(), gaps.end());
  out.span_ms = spans[spans.size() / 2];
  out.gap_ms = gaps[0];  // smallest observed: the steady-state stall
  for (int i = 0; i < kRing; ++i) {
    (void)hipEventDestroy(z_start[i]);
    (void)hipEventDestroy(z_ready[i]);
    (void)hipEventDestroy(e_rs[i]);
    (void)hipEventDestroy(e_r[i]);
    (void)hipEventDestroy(e_w[i]);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  (void)hipStreamDestroy(main_stream);
  (void)hipStreamDestroy(side_stream);
  return out;
}

// ---- bitwise ---------------------------------------------------------------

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
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 3;
  std::printf(
      "qwen4_gdn_prefill_bench: Qwen4 geometry (v_heads %u, k_heads %u, d %u, "
      "channels %u, z %u), rounds=%d iters=%d, %d rotated buffer copies\n",
      kVHeads, kKHeads, kDim, kChannels, kZ, rounds, iters, kCopies);

  // ---- host fills ----
  std::vector<float> h_conv(std::size_t{kMaxRows} * kChannels);
  FillRandomF32(h_conv.data(), h_conv.size(), 1.0F);
  std::vector<float> h_qkvz(std::size_t{kMaxRows} * kProj);
  FillRandomF32(h_qkvz.data(), h_qkvz.size(), 1.0F);
  std::vector<float> h_state(std::size_t{kVHeads} * kDim * kDim);
  FillRandomF32(h_state.data(), h_state.size(), 0.2F);
  std::vector<float> h_ab(std::size_t{kMaxRows} * 2 * kVHeads);
  FillRandomF32(h_ab.data(), h_ab.size(), 2.0F);
  std::vector<float> h_a(kVHeads);
  FillRandomF32(h_a.data(), h_a.size(), 2.5F, -2.0F);  // (-3.25, -0.75)
  std::vector<float> h_dt(kVHeads);
  FillRandomF32(h_dt.data(), h_dt.size(), 0.5F, 1.0F);  // (0.75, 1.25)
  std::vector<float> h_nw(kDim);
  FillRandomF32(h_nw.data(), h_nw.size(), 0.5F, 1.0F);
  std::vector<float> h_convw(std::size_t{kChannels} * 4);
  FillRandomF32(h_convw.data(), h_convw.size(), 0.5F);
  std::vector<float> h_convstate(std::size_t{3} * kChannels);
  FillRandomF32(h_convstate.data(), h_convstate.size(), 1.0F);
  std::vector<__half> h_x(std::size_t{kMaxRows} * kHidden);
  FillRandomF16(h_x.data(), h_x.size(), 2.0F);
  std::vector<Q8_0Block> h_w(std::size_t{kProj} * (kHidden / 32));
  FillWeights(h_w.data(), kProj, kHidden);

  // ---- device buffers ----
  BufSet sets[kCopies];
  for (int c = 0; c < kCopies; ++c) {
    BufSet& s = sets[c];
    Buffer b;
    Upload(b, h_conv.data(), std::size_t{kMaxRows} * kChannels * 4);
    s.conv = static_cast<float*>(b.ptr);
    Upload(b, h_qkvz.data(), std::size_t{kMaxRows} * kProj * 4);
    s.qkvz = static_cast<float*>(b.ptr);
    s.raw = static_cast<float*>(Alloc(std::size_t{kMaxRows} * kZ * 4).ptr);
    s.out_half = static_cast<__half*>(
        Alloc(std::size_t{kMaxRows} * kHalfStride * 2).ptr);
    Upload(b, h_state.data(), h_state.size() * 4);
    s.state = static_cast<float*>(b.ptr);
    Upload(b, h_ab.data(), h_ab.size() * 4);
    s.alpha_beta = static_cast<float*>(b.ptr);
    Upload(b, h_a.data(), kVHeads * 4);
    s.a = static_cast<float*>(b.ptr);
    Upload(b, h_dt.data(), kVHeads * 4);
    s.dt = static_cast<float*>(b.ptr);
    Upload(b, h_nw.data(), kDim * 4);
    s.norm_w = static_cast<float*>(b.ptr);
    Upload(b, h_convw.data(), std::size_t{kChannels} * 4 * 4);
    s.conv_w = static_cast<float*>(b.ptr);
    Upload(b, h_convstate.data(), std::size_t{3} * kChannels * 4);
    s.conv_state = static_cast<float*>(b.ptr);
    Upload(b, h_x.data(), std::size_t{kMaxRows} * kHidden * 2);
    s.x = static_cast<const __half*>(b.ptr);
    Upload(b, h_w.data(), h_w.size() * sizeof(Q8_0Block));
    s.w = static_cast<const Q8_0Block*>(b.ptr);
  }
  Buffer pristine_state, pristine_qkvz;
  Upload(pristine_state, h_state.data(), h_state.size() * 4);
  Upload(pristine_qkvz, h_qkvz.data(), std::size_t{kMaxRows} * kProj * 4);
  Buffer diff_counter = Alloc(sizeof(unsigned long long));
  // Reference outputs of the control (kRaw + epilogue) and its checkpoint.
  Buffer ref_state = Alloc(h_state.size() * 4);
  Buffer ref_raw = Alloc(std::size_t{kMaxRows} * kZ * 4);
  Buffer ref_half = Alloc(std::size_t{kMaxRows} * kHalfStride * 2);
  Buffer ref_cp = Alloc(h_state.size() * 4);
  Buffer cp_state = Alloc(h_state.size() * 4);

  // ---- resources ----
  std::printf("\n### resources (hipFuncGetAttributes; waves = 1536/granule)\n");
  std::printf(
      "# arm                    grid     threads VGPR  LDS   scratch waves "
      "blk/CU ws/SIMD\n");
  for (const Arm& arm : kArms) {
    const Attributes at = Attr(arm.kernel);
    const int blocks = static_cast<int>(kVHeads) * arm.row_blocks;
    const int per_cu = (blocks + 39) / 40;
    std::printf("# %-22s %3u x %-3d %5d   %4d  %5d  %5d   %4d %4d   %4d\n",
                arm.name, kVHeads, arm.row_blocks, arm.waves * 32, at.vgpr,
                at.lds, at.scratch, Waves(at.vgpr), per_cu,
                per_cu * (arm.waves / 4));
  }

  // ---- bitwise ----
  std::printf(
      "\n### bitwise against control (state + raw + out_half + checkpoint)\n");
  std::printf(
      "# rows  cp    arm                    diff_state diff_raw diff_half "
      "diff_cp  class\n");
  const std::uint32_t bit_rows[] = {1, 7, 31, 2048, 4095, 4096};
  int bit_failures = 0;
  // Per-arm non-vacuity at rows 31: perturbing alpha_beta[5] must move bytes.
  std::printf("\n### non-vacuity (rows 31, alpha_beta[5] += 0.5)\n");
  std::printf("# arm                    moved_raw moved_half\n");
  for (const Arm& arm : kArms) {
    BufSet& b0 = sets[0];
    std::vector<float> perturbed = h_ab;
    perturbed[5] += 0.5F;
    const std::uint32_t rows = 31;
    (void)hipMemcpy(b0.state, pristine_state.ptr, h_state.size() * 4,
                    hipMemcpyDeviceToDevice);
    (void)hipMemset(b0.raw, 0, std::size_t{rows} * kZ * 4);
    (void)hipMemset(b0.out_half, 0, std::size_t{rows} * kHalfStride * 2);
    arm.fn(b0, rows, nullptr);
    if (!arm.fused)
      LaunchEpilogue(b0, rows, nullptr);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(ref_raw.ptr, b0.raw, std::size_t{rows} * kZ * 4,
                    hipMemcpyDeviceToDevice);
    (void)hipMemcpy(ref_half.ptr, b0.out_half,
                    std::size_t{rows} * kHalfStride * 2,
                    hipMemcpyDeviceToDevice);
    (void)hipMemcpy(b0.alpha_beta, perturbed.data(), h_ab.size() * 4,
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(b0.state, pristine_state.ptr, h_state.size() * 4,
                    hipMemcpyDeviceToDevice);
    (void)hipMemset(b0.raw, 0, std::size_t{rows} * kZ * 4);
    (void)hipMemset(b0.out_half, 0, std::size_t{rows} * kHalfStride * 2);
    arm.fn(b0, rows, nullptr);
    if (!arm.fused)
      LaunchEpilogue(b0, rows, nullptr);
    (void)hipDeviceSynchronize();
    const unsigned long long moved_raw = DiffCount(
        ref_raw.ptr, b0.raw, std::size_t{rows} * kZ * 4, diff_counter);
    const unsigned long long moved_half =
        DiffCount(ref_half.ptr, b0.out_half,
                  std::size_t{rows} * kHalfStride * 2, diff_counter);
    std::printf("# %-22s %9llu %10llu%s\n", arm.name, moved_raw, moved_half,
                moved_raw + moved_half == 0 ? "  VACUOUS" : "");
    if (moved_raw + moved_half == 0) {
      ++bit_failures;
    }
    (void)hipMemcpy(b0.alpha_beta, h_ab.data(), h_ab.size() * 4,
                    hipMemcpyHostToDevice);
  }

  // The bitwise sweep: control first, then every arm at every row count.
  std::printf(
      "\n# rows  cp    arm                    diff_state diff_raw diff_half "
      "diff_cp  class\n");
  for (const std::uint32_t rows : bit_rows) {
    const std::uint32_t cp_list[] = {
        0U, rows == 31 ? 17U : (rows == 4095 ? 2048U : 0U)};
    const int cp_count = cp_list[1] != 0 ? 2 : 1;
    for (int ci = 0; ci < cp_count; ++ci) {
      const std::uint32_t cp = cp_list[ci];
      const bool with_cp = cp != 0;
      BufSet& b0 = sets[0];
      // Control reference.
      (void)hipMemcpy(b0.state, pristine_state.ptr, h_state.size() * 4,
                      hipMemcpyDeviceToDevice);
      (void)hipMemset(b0.raw, 0, std::size_t{rows} * kZ * 4);
      (void)hipMemset(b0.out_half, 0, std::size_t{rows} * kHalfStride * 2);
      GdnCheckpoint ck{};
      if (with_cp)
        MakeCheckpoint(ck, cp, static_cast<float*>(cp_state.ptr));
      // Control is the kRaw arm at index 0, with a checkpoint when asked.
      hipLaunchKernelGGL((GdnPrefillKernelB<GdnOutput::kRaw, 8, 2, 4, 3, 1>),
                         dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv,
                         b0.alpha_beta, b0.a, b0.dt, b0.qkvz + kChannels, kProj,
                         b0.norm_w, b0.state, b0.raw, nullptr, nullptr, nullptr,
                         0, rows, kKHeads, kVHeads, 1e-6F, ck);
      LaunchEpilogue(b0, rows, nullptr);
      (void)hipDeviceSynchronize();
      (void)hipMemcpy(ref_state.ptr, b0.state, h_state.size() * 4,
                      hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref_raw.ptr, b0.raw, std::size_t{rows} * kZ * 4,
                      hipMemcpyDeviceToDevice);
      (void)hipMemcpy(ref_half.ptr, b0.out_half,
                      std::size_t{rows} * kHalfStride * 2,
                      hipMemcpyDeviceToDevice);
      if (with_cp) {
        (void)hipMemcpy(ref_cp.ptr, cp_state.ptr, h_state.size() * 4,
                        hipMemcpyDeviceToDevice);
      }
      for (int ai = 1; ai < static_cast<int>(sizeof(kArms) / sizeof(kArms[0]));
           ++ai) {
        const Arm& arm = kArms[ai];
        (void)hipMemcpy(b0.state, pristine_state.ptr, h_state.size() * 4,
                        hipMemcpyDeviceToDevice);
        (void)hipMemset(b0.raw, 0, std::size_t{rows} * kZ * 4);
        (void)hipMemset(b0.out_half, 0, std::size_t{rows} * kHalfStride * 2);
        if (with_cp)
          (void)hipMemset(cp_state.ptr, 0, h_state.size() * 4);
        ck = GdnCheckpoint{};
        if (with_cp)
          MakeCheckpoint(ck, cp, static_cast<float*>(cp_state.ptr));
        // Launch the arm's instantiation with the checkpoint argument.
        const auto run_arm = [&] {
          if (arm.fn == &Arm_split2) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 4, 2, 2, 3, 2>),
                dim3(kVHeads, 2), dim3(128), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_split4) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 2, 2, 1, 3, 4>),
                dim3(kVHeads, 4), dim3(64), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_rows1_w8) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 1, 4, 3, 2>),
                dim3(kVHeads, 2), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_rows1_w8_win8) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 1, 8, 2, 2>),
                dim3(kVHeads, 2), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_rows1_w16_win8) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 16, 1, 8, 3, 1>),
                dim3(kVHeads, 1), dim3(512), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_win8_w8) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 2, 8, 3, 1>),
                dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_win8_w8_ahead2) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 2, 8, 2, 1>),
                dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_ahead2) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 2, 4, 2, 1>),
                dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else if (arm.fn == &Arm_ahead4) {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kRaw, 8, 2, 4, 4, 1>),
                dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                b0.raw, nullptr, nullptr, nullptr, 0, rows, kKHeads, kVHeads,
                1e-6F, ck);
          } else {
            hipLaunchKernelGGL(
                (GdnPrefillKernelB<GdnOutput::kHalf, 8, 2, 4, 3, 1>),
                dim3(kVHeads, 1), dim3(256), 0, nullptr, b0.conv, b0.alpha_beta,
                b0.a, b0.dt, b0.qkvz + kChannels, kProj, b0.norm_w, b0.state,
                nullptr, nullptr, b0.out_half, nullptr, kHalfStride, rows,
                kKHeads, kVHeads, 1e-6F, ck);
          }
        };
        run_arm();
        if (!arm.fused)
          LaunchEpilogue(b0, rows, nullptr);
        (void)hipDeviceSynchronize();
        std::printf("%6u  %4u  %-22s", rows, cp, arm.name);
        const unsigned long long d_state = DiffCount(
            ref_state.ptr, b0.state, h_state.size() * 4, diff_counter);
        const unsigned long long d_raw =
            arm.fused ? 0ULL
                      : DiffCount(ref_raw.ptr, b0.raw,
                                  std::size_t{rows} * kZ * 4, diff_counter);
        const unsigned long long d_half =
            DiffCount(ref_half.ptr, b0.out_half,
                      std::size_t{rows} * kHalfStride * 2, diff_counter);
        const unsigned long long d_cp =
            with_cp ? DiffCount(ref_cp.ptr, cp_state.ptr, h_state.size() * 4,
                                diff_counter)
                    : 0ULL;
        const unsigned long long total = d_state + d_raw + d_half + d_cp;
        std::printf("  %9llu %8llu %9llu %8llu  %s%s\n", d_state, d_raw, d_half,
                    d_cp,
                    total == 0 ? (arm.class_a ? "A exact" : "same")
                               : (arm.class_a ? "DIFFERS" : "differs"),
                    arm.fused ? " (raw n/a)" : "");
        if (arm.class_a && total != 0) {
          ++bit_failures;
        }
      }
    }
  }

  // ---- single-stream timing ----
  std::printf("\n### single stream: recurrence kernel, median of %d x %d\n",
              rounds, iters);
  std::printf(
      "# arm                    rows    ms     mad   us/row  grid blk  "
      "threads\n");
  const std::uint32_t time_rows[] = {2048, 4096, 8192};
  for (const Arm& arm : kArms) {
    for (const std::uint32_t rows : time_rows) {
      const Result r = TimeSingle(arm.fn, sets, rows, rounds, iters);
      std::printf("# %-22s %5u %6.3f %6.3f  %6.3f  %2u x %-2d %4d\n", arm.name,
                  rows, r.ms, r.mad, r.ms * 1000.0F / static_cast<float>(rows),
                  kVHeads, arm.row_blocks, arm.waves * 32);
    }
  }
  std::printf("\n### epilogue kernel (GdnRawEpilogueKernel<kHalf>)\n");
  std::printf("# rows    ms     mad   us/row\n");
  for (const std::uint32_t rows : time_rows) {
    const Result r = TimeSingle(&LaunchEpilogue, sets, rows, rounds, iters);
    std::printf("# %5u %6.3f %6.3f  %6.3f\n", rows, r.ms, r.mad,
                r.ms * 1000.0F / static_cast<float>(rows));
  }
  std::printf(
      "\n### Z tiles kernel (DenseF16GEMMKernel ssm z, single stream)\n");
  std::printf("# rows    ms     mad   us/row\n");
  for (const std::uint32_t rows : time_rows) {
    const Result r = TimeSingle(&LaunchZ, sets, rows, rounds, iters);
    std::printf("# %5u %6.3f %6.3f  %6.3f\n", rows, r.ms, r.mad,
                r.ms * 1000.0F / static_cast<float>(rows));
  }

  // ---- two-stream timing ----
  std::printf(
      "\n### two stream: recurrence (main) + Z tiles (side) + wait + "
      "epilogue\n");
  std::printf(
      "# arm                    rows  layer_ms  mad  span_ms us/row  gap_ms "
      "span%%  note\n");
  for (const std::uint32_t rows : time_rows) {
    const TwoStreamResult ctrl =
        TimeTwoStream(kArms[0], sets, rows, rounds, iters);
    for (const Arm& arm : kArms) {
      const TwoStreamResult r =
          &arm == &kArms[0] ? ctrl
                            : TimeTwoStream(arm, sets, rows, rounds, iters);
      const double rel = 100.0 * (r.span_ms - ctrl.span_ms) / ctrl.span_ms;
      std::printf("# %-22s %5u %7.3f %6.3f %7.3f %6.3f %6.3f %+6.1f%% %s\n",
                  arm.name, rows, r.layer_ms, r.mad, r.span_ms,
                  r.span_ms * 1000.0F / static_cast<float>(rows), r.gap_ms, rel,
                  arm.fused ? "fused waits for z" : "");
    }
  }

  std::printf("\n# bitwise failures: %d\n", bit_failures);
  std::printf("# done\n");
  return bit_failures == 0 ? 0 : 1;
}

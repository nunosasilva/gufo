// Dense F16 / W8A8 prefill projections: tile, K-stage and raster sweep for
// Qwen4-35B-A3B (qwen4exp) on gfx1151.
//
// The dense projection block is 44.5 % of a prefill pass's kernel time
// (`~/.cache/gufo-perf/au1/REPORT.md`), and `av1` names the two K = 2,048
// input projections as the cheapest concrete place to look. This bench prices
// every bit-exact knob in the block -- the K-stage depth (BK), the (BM, BN)
// tile, the (WM, WN) wave map, kRowGroup and the raster group -- on the
// production kernel bodies, at the row counts a served pass issues
// (512 / 2,048 / 4,096 / 8,192 / 14,336).
//
// What is reproduced, and what is not:
//   * Both `__global__`s below are copied **verbatim** from
//     `src/families/qwen/qwen4exp_engine/rocm/kernels_gemm.hip.cpp`
//     (W8A8BlockedWmmaGEMMKernel 104-396, DenseF16GEMMKernel 1860-2526) with
//     their helpers. The only edits are a trailing `raster_group` argument
//     (0 keeps the production RasterGroupTokens) and the two call sites that
//     read it; all three are marked `BENCH:`.
//   * Each launch is the launch the engine issues: same tile flags, same
//     kRowGroup, same grid. The GDN input projection is measured as its two
//     real launches (8,192 x 2,048 qkv and 4,096 x 2,048 z) rather than the
//     engine's single m = 12,288 call with `first_row_tile`, which differs
//     only in the store bound.
//   * Weights are Q8_0 blocks in the engine's layout, four independent copies
//     rotated launch to launch, so nothing is measured out of the 32 MiB MALL.
//   * Every arm is compared bit for bit against its matrix's shipped
//     instantiation, so a tiling or launch-order arm may only move *which*
//     block computes a result.
//
//   tools/bench/build.sh qwen4_dense_proj_bench
//   /tmp/qwen4_dense_proj_bench [rounds] [iters]

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

/// [hidden, *]: projections back onto the stream (the shared expert's down).
constexpr bool IsStreamOutput(std::size_t m) noexcept {
  return AnyKnownGeometry([&](const Geometry& g) { return m == g.hidden; });
}

/// True when pass row `tok` is one of the three raw rows before an in-pass
/// checkpoint, which its convolution history copies.
__device__ __forceinline__ bool CheckpointHistoryRow(const PassCheckpoints& c,
                                                     std::size_t tok) {
  for (std::uint32_t i = 0; i < c.count; ++i)
    if (tok < c.tokens[i] && tok + 3 >= c.tokens[i])
      return true;
  return false;
}

using v16bf = __attribute__((ext_vector_type(16))) short;

__device__ __forceinline__ v8f WmmaBf16(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
      __builtin_bit_cast(v16bf, a), __builtin_bit_cast(v16bf, b), c);
}

/// W8A8TailKernel limits: tokens past the last full tile and K width.
constexpr std::size_t kW8A8TailMaxTokens = 16;

constexpr std::size_t kW8A8TailMaxK = 10240;

using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;

using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

/// Tile order of the wide prefill GEMMs (grid.x token tiles, grid.y row
/// tiles): token tiles go in groups, and each group sweeps every row tile in
/// launch order before the next group starts, so a group's activations stay
/// in the caches while the weights stream past. A smaller group keeps them
/// cached more surely but streams the weights once more per group, so the
/// group size follows the weight bytes (RasterGroupTokens). Grids up to one
/// group keep their order. Only the block-to-tile assignment changes, so
/// every output tile is computed by the same code from the same operands.
struct RasterTile {
  unsigned token_tile;  // absolute token tile
  unsigned group_tile;  // token tile within its group
  unsigned row_tile;
  unsigned group_width;  // token tiles in this group
};

/// Token rows per raster group for an m x k weight matrix stored in
/// `block_bytes` per 32 values (34 for Q8_0, 64 for F16/BF16). Measured on
/// gfx1151 (dense GEMM bench, 4,096 and 14,208 tokens): matrices up to
/// 8 MiB (router, recurrent gates, indexer, shared-expert and HC
/// projections) are fastest with 256-token groups, larger ones (attention,
/// GDN input and output projections) with 1,024; a single 4,096-token group
/// was up to a third slower on the small matrices. The larger matrices keep
/// one group below 4,096 tokens: 1,024-token groups slowed Qwen4 prefill by
/// up to 2 % at 1,536 to 3,072 tokens.
__device__ __forceinline__ unsigned RasterGroupTokens(std::size_t batch,
                                                      std::size_t m,
                                                      std::size_t k,
                                                      unsigned block_bytes) {
  if (m * (k / 32) * block_bytes <= (std::size_t{8} << 20))
    return 256U;
  return batch >= 4096 ? 1024U : 4096U;
}

template<int BN>
__device__ __forceinline__ RasterTile GroupedRasterTile(unsigned group_tokens) {
  const unsigned group_tiles = max(1U, group_tokens / BN);
  const unsigned per_group = group_tiles * gridDim.y;
  const unsigned linear = (blockIdx.y * gridDim.x) + blockIdx.x;
  const unsigned group = linear / per_group;
  const unsigned first = group * group_tiles;
  const unsigned width = min(group_tiles, gridDim.x - first);
  const unsigned rem = linear - (group * per_group);
  return {first + (rem % width), rem % width, rem / width, width};
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
/// kRowsFastest orders the grid (row blocks, token blocks), so the row
/// blocks of one activation tile run back to back and share it in L2.
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false,
         bool kRowsFastest = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k,
    unsigned raster_group = 0) {  // BENCH: raster sweep
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  // kRowsFastest launches keep their (row blocks, token blocks) grid; the
  // others take the grouped raster order.
  const RasterTile tile =
      GroupedRasterTile<BN>(raster_group != 0  // BENCH: raster sweep
                                ? raster_group
                                : RasterGroupTokens(batch, m, k, 34));
  const std::size_t r_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.x : tile.row_tile) * BM;
  const std::size_t t_block =
      static_cast<std::size_t>(kRowsFastest ? blockIdx.y : tile.token_tile) *
      BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The order fast-math compiled (dw * dx) * c to, written out
            // so W8A8TailKernel can repeat it: (dx * c), then one FMA.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                     dw[i][l], acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
                                      : (k / 32) * sizeof(Q8_0Block);
}

constexpr unsigned kSsmProjectionTileTokens = 32;

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const qwen::vision::DeviceRope* rope;
  YarnRope yarn;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. SSM waves retain their
/// decoded Q8_0 rows in registers instead of staging them in LDS; F16 weights
/// skip decoding, stage through LDS on every route and use the same ordered
/// K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false, bool kStrided = false,
         bool kYarn = false, bool kF16Weights = false>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const __half* xn = nullptr, __half* mixed_half = nullptr,
    void* mixed_q8 = nullptr, const float* conv_w = nullptr,
    float* conv_out = nullptr, AttentionProjectionOutput attention = {},
    PassCheckpoints checkpoint_rows = {}, std::size_t input_stride = 0,
    std::uint32_t first_row_tile = 0, std::uint32_t conv_channels = 0,
    unsigned raster_group = 0) {  // BENCH: raster sweep
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(!(kBf16 && kHalfWeights));
  static_assert(!(kF16Weights && (kBf16 || kHalfWeights)));
  // 16-bit weight rows staged as they are: F16, or BF16 with BF16
  // activations. kF16Weights: F16 projection rows (a BF16 projection
  // uploaded as F16) on the Q8_0 routes, with the same single K16 chain.
  constexpr bool kRawWeights = kHalfWeights || kBf16 || kF16Weights;
  // F16 rows stage through LDS: in registers, their prefetch spills.
  constexpr bool kRegisterWeights = kSsmConv && !kF16Weights;
  // Register-held rows are decoded Q8_0 codes only.
  static_assert(!(kRegisterWeights && kRawWeights));
  static_assert(!kRegisterWeights ||
                (BM == 256 && BK == 2 && WM == 8 && WN == 1));
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + 255) / 256;
  constexpr int kBPer = (kBUnits + 255) / 256;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * ((kRegisterWeights ? 0 : BM) + BN) * 4;
  constexpr int kTransposeChunks = 8 *
                                   (kSsmConv ? kSsmProjectionTileTokens : 16) *
                                   36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(
      s_lds + (kRegisterWeights ? 0 : BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Group row tiles for the narrow HC up projection. The tile grid's row
  // count is divisible by kRowGroup; every dot product keeps its K order.
  const RasterTile tile = GroupedRasterTile<BN>(
      raster_group != 0  // BENCH: raster sweep
          ? raster_group
          : RasterGroupTokens(batch, m, k, kRawWeights ? 64 : 34));
  const unsigned row_group = tile.row_tile / kRowGroup;
  const unsigned within =
      (tile.row_tile % kRowGroup) * tile.group_width + tile.group_tile;
  const int r_block =
      (first_row_tile + row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block =
      (tile.token_tile - tile.group_tile + within / kRowGroup) * BN;
  const auto token_of = [&](int local) { return t_block + local; };

  // SSM thread tid owns row tid and K block p of the stage. Other paths
  // use row (p*256+tid)/BK and K block (p*256+tid)%BK; rows past m read
  // the last row with a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * 256) + tid;
    const int r = r_block + (kRegisterWeights ? tid : idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * (kRawWeights ? 64 : 34);
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * 256) + tid;
    const int t = token_of(idx / BK);
    b_ptr[p] =
        idx < kBUnits && t < static_cast<int>(batch)
            ? x + (static_cast<std::size_t>(t) * (kStrided ? input_stride : k))
            : nullptr;
  }
  uint4 a_codes[kAPer][2];
  // F16 rows of one-block stages (attention, the wide 1 x 4 x 2
  // tiles) are read at commit: prefetching their 64 bytes per unit across
  // the matrix work spills those tiles (attention 12.0 -> 8.4 ms at 4,096
  // tokens). Two-block stages keep the prefetch (2048 x 4096: 6.7 -> 2.7 ms).
  constexpr bool kCommitLoad = kF16Weights && BK == 1;
  uint4 a_half[kRawWeights && !kCommitLoad ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 b_data[kBPer][4];
  int a_kb0 = 0;  // the stage fetch_stage last addressed

  const auto fetch_stage = [&](int kb0) {
    a_kb0 = kb0;
#pragma unroll
    for (int p = 0; p < (kCommitLoad ? 0 : kAPer); ++p) {
      const int kb = kb0 + (kRegisterWeights ? p : (((p * 256) + tid) % BK));
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kRawWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(kb) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  // Preserve this stage's rounded fragments before prefetch overwrites
  // the raw Q8 codes. Each SSM wave owns both of its 16-row output tiles.
  v16h own_a_lo[BK];
  v16h own_a_hi[BK];
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kCommitLoad) {
        const int kb = a_kb0 + kk;
        const bool live = a_live[p] && kb < num_kb;
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(live ? kb : 0) * 64);
        uint4 v[4];
#pragma unroll
        for (int c = 0; c < 4; ++c)
          v[c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = v[c];
      } else if constexpr (kRawWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
        if constexpr (kRegisterWeights) {
          __builtin_memcpy(&own_a_lo[p], &h[0], 32);
          __builtin_memcpy(&own_a_hi[p], &h[8], 32);
        } else {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint4 v;
            __builtin_memcpy(&v, &h[4 * c], 16);
            s_a[kk][row][swizzle(row, c)] = v;
          }
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * 256) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[kHalfWeights ? kWaveRowTiles : 1]
              [kHalfWeights ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  // Keep full tiles free of per-K bounds branches. The wide SSM paths can
  // omit whole 16-token subtiles in their final partial tile while retaining
  // the original WMMA order for every live output. One launch preserves
  // weight reuse between neighboring token tiles.
  const auto accumulate = [&]<bool partial>() {
    fetch_stage(0);
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      commit_stage();
      __syncthreads();
      if (kb0 + BK < num_kb) {
        fetch_stage(kb0 + BK);
      }
      // Keeps the next stage's loads ahead of the matrix work: scheduled
      // freely, the compiler sinks them below it and the commit waits on
      // the full memory latency.
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int kb = 0; kb < BK; ++kb) {
        v16h a_lo[kWaveRowTiles];
        v16h a_hi[kWaveRowTiles];
        if constexpr (kRegisterWeights) {
          using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
          const v8u own_lo = __builtin_bit_cast(v8u, own_a_lo[kb]);
          const v8u own_hi = __builtin_bit_cast(v8u, own_a_hi[kb]);
          v8u peer_lo;
          v8u peer_hi;
#pragma unroll
          for (int q = 0; q < 8; ++q) {
            peer_lo[q] = XorLane(own_lo[q], 16);
            peer_hi[q] = XorLane(own_hi[q], 16);
          }
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            a_lo[i] = __builtin_bit_cast(v16h, half_id == i ? own_lo : peer_lo);
            a_hi[i] = __builtin_bit_cast(v16h, half_id == i ? own_hi : peer_hi);
          }
        } else {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
            uint4 c[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              c[q] = s_a[kb][row][swizzle(row, q)];
            }
            __builtin_memcpy(&a_lo[i], &c[0], 32);
            __builtin_memcpy(&a_hi[i], &c[2], 32);
          }
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          if constexpr (partial) {
            if (token_of(((wave_tok * kWaveTokTiles) + j) * 16) >= batch)
              continue;
          }
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
          uint4 c[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            c[q] = s_b[kb][t][swizzle(t, q)];
          }
          v16h b_lo;
          v16h b_hi;
          __builtin_memcpy(&b_lo, &c[0], 32);
          __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            if constexpr (kBf16) {
              // One K16 chain in K order for every token.
              acc[i][j] = WmmaBf16(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = WmmaBf16(a_hi[i], b_hi, acc[i][j]);
            } else if constexpr (kHalfWeights) {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
            } else {
              acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
              acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
            }
          }
        }
      }
      __syncthreads();
    }
  };
  if constexpr (kSsmConv || kStrided) {
    if (t_block + BN <= batch)
      accumulate.template operator()<false>();
    else
      accumulate.template operator()<true>();
  } else {
    accumulate.template operator()<false>();
  }

  if constexpr (kHalfWeights) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv);
    // Rows: [query | gate] per query head, then two key and two value heads.
    constexpr unsigned stride = 36, dim = 256, kvwidth = 512;
    const unsigned gated_rows = static_cast<unsigned>(m / dim) - 4;
    const unsigned width = gated_rows / 2 * dim;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query =
        projection_head < gated_rows && (projection_head % 2) == 0;
    const bool key =
        projection_head >= gated_rows && projection_head < gated_rows + 2;
    const bool gate =
        projection_head < gated_rows && (projection_head % 2) == 1;
    const unsigned head = projection_head < gated_rows ? projection_head / 2
                                                       : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            float freq = powf(attention.theta,
                              -2.0F * static_cast<float>(lane_id) / 64.0F);
            if constexpr (kYarn)
              freq = YarnFrequency(freq, lane_id, attention.yarn);
            float sn = 0.0F, cs = 0.0F;
            qwen::vision::RopeSinCos(
                qwen::vision::RopePosition(attention.rope,
                                           *attention.position + tok, lane_id) *
                    freq,
                &sn, &cs);
            if constexpr (kYarn)
              YarnScale(sn, cs, attention.yarn);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM == 4 && WN == 2);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        __syncthreads();
        // A half-wave writes all 64 hidden values of one token. The stream
        // planes are padded to avoid the gate transpose's LDS bank conflicts.
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        if (token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v = Load4(xn + token * m + stream * hidden + h);
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          if (y != nullptr)
            *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h + 2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, XorLane(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(8 * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) + wave_id * kOutputTokens * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // scratch[token][row], with 32 output rows per token.
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                       half_id] = acc[i][j + group][l];
          tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                       (2 * l) + half_id] = acc[i + 1][j + group][l];
        }
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          static_cast<std::size_t>(r_block) +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 = static_cast<std::size_t>(
          token_of(((wave_tok * kWaveTokTiles) + j) * 16));
#pragma unroll
      for (unsigned group = 0; group < kOutputGroups; ++group) {
        // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
        const int tok_l = (lane_id >> 1) + group * 16;
        const int row_l = (lane_id & 1) * 16;
        const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
        const auto* src = reinterpret_cast<const float4*>(
            tile_scratch + (tok_l * kOutputStride) + row_l);
        if constexpr (kSsmConv) {
          static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 &&
                        WN == 1);
          static_assert(!kHcMix);
          // The convolved q|k|v rows; the z rows after them pass through.
          const std::uint32_t channels = conv_channels;
          if (tok < batch) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
              const unsigned row = r0 + row_l + v * 4;
              if (row >= m)
                continue;
              const float4 current = src[v];
              if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                  tok + 3 >= batch ||
                  CheckpointHistoryRow(checkpoint_rows, tok)) {
                *reinterpret_cast<float4*>(y + tok * m + row) = current;
              }
              if (row < channels && tok_l >= 3) {
                const float4 x0 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                const float4 x1 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                const float4 x2 = *reinterpret_cast<const float4*>(
                    tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                const float4 w0 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                const float4 w1 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                const float4 w2 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                const float4 w3 =
                    *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                const float4 value{
                    SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                    SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                    SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                    SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                    value;
              }
            }
          }
        } else {
          if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
            auto* dst = reinterpret_cast<float4*>(
                y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              dst[q] = src[q];
            }
          } else if (tok < batch) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
              const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
              if (r < m) {
                y[(tok * m) + r] =
                    tile_scratch[(tok_l * kOutputStride) + row_l + q];
              }
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// DenseF16GEMMKernel over Q8_0 codes (false) or F16 projection rows (true).
template<bool kF16W, int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kBf16 = false, bool kStrided = false,
         bool kYarn = false>
constexpr auto DenseKernel =
    &DenseF16GEMMKernel<BM, BN, BK, WM, WN, kRowGroup, kHcMix, kSsmConv,
                        kAttention, kHalfWeights, kBf16, kStrided, kYarn,
                        kF16W>;

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------
namespace gufo::models::qwen4exp::rocm {
namespace {

constexpr double kPeakF16 = 51.91;    // fp16 TOPS, tools/bench/gfx1151_peak.hip
constexpr double kSustainF16 = 44.0;  // measured, power-limited (ai1 A6)
constexpr double kPeakI8 = 53.87;     // int8 TOPS
constexpr double kSustainI8 = 46.0;

// Raster group override: 0 keeps the production choice.
unsigned g_raster = 0;

// Host mirror of the device rule in RasterGroupTokens (which is __device__),
// so the table can print what production would pick for a cell.
unsigned HostRasterGroupTokens(std::size_t batch, std::size_t m, std::size_t k,
                               unsigned block_bytes) {
  if (m * (k / 32) * block_bytes <= (std::size_t{8} << 20))
    return 256U;
  return batch >= 4096 ? 1024U : 4096U;
}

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

void Free(Buffer& b) {
  if (b.ptr != nullptr)
    (void)hipFree(b.ptr);
  b.ptr = nullptr;
}

// One arm is one instantiation; the production kernel signature plus the
// harness's activation/output side buffers is all an arm needs.
using Fn = void (*)(const void* w, const void* x, void* y, const void* aux,
                    std::size_t batch, std::size_t m, std::size_t k,
                    std::size_t stride);

template<int BM, int BN, auto kKernel>
struct DenseArm {
  static void Run(const void* w, const void* x, void* y, const void*,
                  std::size_t batch, std::size_t m, std::size_t k,
                  std::size_t stride) {
    const dim3 grid(static_cast<unsigned>((batch + BN - 1) / BN),
                    static_cast<unsigned>((m + BM - 1) / BM));
    hipLaunchKernelGGL(kKernel, grid, dim3(kThreads), 0, nullptr, w,
                       static_cast<const __half*>(x), static_cast<float*>(y),
                       batch, m, k, nullptr, nullptr, nullptr, nullptr, nullptr,
                       AttentionProjectionOutput{}, PassCheckpoints{}, stride,
                       0U, 0U, g_raster);
  }
};

// HC up writes its F16 output through `mixed_half` and reads the four-stream
// norm `xn` in the epilogue; it has no F32 output at all.
template<int BM, int BN, auto kKernel>
struct HcUpArm {
  static void Run(const void* w, const void* x, void* y, const void* aux,
                  std::size_t batch, std::size_t m, std::size_t k,
                  std::size_t) {
    const dim3 grid(static_cast<unsigned>((batch + BN - 1) / BN),
                    static_cast<unsigned>((m + BM - 1) / BM));
    hipLaunchKernelGGL(kKernel, grid, dim3(kThreads), 0, nullptr, w,
                       static_cast<const __half*>(x), nullptr, batch, m, k,
                       static_cast<const __half*>(aux), static_cast<__half*>(y),
                       nullptr, nullptr, nullptr, AttentionProjectionOutput{},
                       PassCheckpoints{}, 0U, 0U, 0U, g_raster);
  }
};

template<int BM, int BN, typename Y, auto kKernel>
struct W8A8Arm {
  static void Run(const void* w, const void* x, void* y, const void*,
                  std::size_t batch, std::size_t m, std::size_t k,
                  std::size_t) {
    const dim3 grid(static_cast<unsigned>((batch + BN - 1) / BN),
                    static_cast<unsigned>((m + BM - 1) / BM));
    hipLaunchKernelGGL(kKernel, grid, dim3(kThreads), 0, nullptr, w, x,
                       static_cast<Y*>(y), batch, m, k, g_raster);
  }
};

struct Arm {
  const char* name;
  Fn fn;
  int ref = 0;  // the arm this one must match bit for bit
};

struct Matrix {
  const char* name;
  std::size_t m;
  std::size_t k;
  bool int8;     // W8A8 (tiled Q8 activations) instead of F16 rows
  bool strided;  // input rows padded to `stride`
  bool hc_up;    // F16 output through mixed_half, `xn` epilogue operand
  std::size_t stride;
  const Arm* arms;
  int arm_count;
};

// ---- fills -----------------------------------------------------------------
constexpr std::size_t kMaxRows = 14336;

// Q8_0 rows: 34 B per 32 values, power-of-two block scales so nothing is
// denormal, random codes.
void FillWeights(Q8_0Block* w, std::size_t rows, std::size_t k,
                 unsigned seed = 0x1234567U) {
  const std::size_t blocks = k / 32;
  unsigned state = seed;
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

void FillHalves(__half* x, std::size_t count) {
  unsigned state = 0x9e3779b9U;
  for (std::size_t i = 0; i < count; ++i) {
    state = state * 1664525U + 1013904223U;
    const float u = static_cast<float>(state >> 8) / 16777216.0F - 0.5F;
    x[i] = __float2half(2.0F * u);
  }
}

// The tiled Q8 activation layout QuantizeQ8Tiled writes: one 576 B tile per
// (16 tokens, 32 values), codes first (tokens 0-15 low halves, then high
// halves) and sixteen scales at offset 512.
void FillQ8Blocks(std::int8_t* tiles, std::size_t batch, std::size_t k) {
  const std::size_t blocks = k / 32;
  unsigned state = 0x51ed2701U;
  for (std::size_t tt = 0; tt < batch / kQ8ActTileTokens; ++tt) {
    for (std::size_t kb = 0; kb < blocks; ++kb) {
      auto* tile = tiles + (tt * blocks + kb) * kQ8ActTileBytes;
      for (std::size_t tl = 0; tl < kQ8ActTileTokens; ++tl) {
        for (std::size_t pos = 0; pos < 32; ++pos) {
          state = state * 1664525U + 1013904223U;
          tile[(pos >> 4) * 256 + tl * 16 + (pos & 15)] =
              static_cast<std::int8_t>(state >> 24);
        }
        *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                  tl * sizeof(float)) =
            0.0078125F * static_cast<float>(1 + (state % 4));
      }
    }
  }
}

struct Result {
  double ms = 0.0;
  double spread = 0.0;
};

// Copies of every matrix, rotated launch to launch: the MALL is 32 MiB and the
// largest matrix here is 20 MB, so one copy would be measured warm.
constexpr int kCopies = 4;

Result Time(Fn fn, const void* const* w, const void* x, void* y,
            const void* aux, std::size_t batch, std::size_t m, std::size_t k,
            std::size_t stride, int rounds, int iters) {
  for (int i = 0; i < 3; ++i)
    fn(w[i % kCopies], x, y, aux, batch, m, k, stride);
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
      fn(w[(r * iters + i) % kCopies], x, y, aux, batch, m, k, stride);
    (void)hipEventRecord(stop, nullptr);
    (void)hipEventSynchronize(stop);
    float elapsed = 0.0F;
    (void)hipEventElapsedTime(&elapsed, start, stop);
    ms.push_back(elapsed / iters);
  }
  (void)hipEventDestroy(start);
  (void)hipEventDestroy(stop);
  std::sort(ms.begin(), ms.end());
  return {ms[ms.size() / 2], ms.back() - ms.front()};
}

// ---- arms -------------------------------------------------------------------
// The shipped instantiation of each route is the first entry of its list; the
// rest are one knob away from it.
const Arm kSsmArms[] = {
    {"ssm 256x128 BK2 WM8x1 rg2 (shipped)",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 2, 8, 1, 2, false, true>>::Run},
    {"ssm 256x128 BK2 WM8x1 rg1",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 2, 8, 1, 1, false, true>>::Run},
    {"ssm 256x128 BK2 WM8x1 rg4",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 2, 8, 1, 4, false, true>>::Run},
    {"ssm 256x128 BK2 WM8x1 rg8",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 2, 8, 1, 8, false, true>>::Run},
    {"plain 256x128 BK2 WM8x1 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 8, 1>>::Run},
    {"plain 256x128 BK1 WM8x1 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 1, 8, 1>>::Run},
};

const Arm kInputArms[] = {
    {"256x128 BK2 WM8x1 rg1 (shipped)",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 8, 1>>::Run},
    {"256x128 BK1 WM8x1 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 1, 8, 1>>::Run},
    {"256x128 BK1 WM8x1 rg2",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 1, 8, 1, 2>>::Run},
    {"256x128 BK2 WM8x1 rg2",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 8, 1, 2>>::Run},
    {"128x128 BK2 WM4x2 rg1",
     &DenseArm<128, 128, DenseKernel<false, 128, 128, 2, 4, 2>>::Run},
    {"128x256 BK2 WM4x2 rg1",
     &DenseArm<128, 256, DenseKernel<false, 128, 256, 2, 4, 2>>::Run},
    {"256x128 BK2 WM4x2 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 4, 2>>::Run},
    {"256x128 BK2 WM2x4 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 2, 4>>::Run},
    {"256x128 BK1 WM4x2 rg1",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 1, 4, 2>>::Run},
};

const Arm kOutputArms[] = {
    {"strided 256x128 BK2 WM8x1 rg4 (shipped)",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 2, 8, 1, 4, false, false, false,
                           false, false, true>>::Run},
    {"strided 256x128 BK1 WM8x1 rg4",
     &DenseArm<256, 128,
               DenseKernel<false, 256, 128, 1, 8, 1, 4, false, false, false,
                           false, false, true>>::Run},
    // The stride-0 arms read the rows at stride k instead of 4128, so they are
    // a different operand: each is checked against the stride-0 BK=2 arm.
    {"plain 256x128 BK2 WM8x1 rg4",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 2, 8, 1, 4>>::Run, 2},
    {"plain 256x128 BK1 WM8x1 rg4",
     &DenseArm<256, 128, DenseKernel<false, 256, 128, 1, 8, 1, 4>>::Run, 2},
};

const Arm kHcUpArms[] = {
    {"hc up 256x128 BK1 WM4x2 rg32 (shipped)",
     &HcUpArm<256, 128, DenseKernel<false, 256, 128, 1, 4, 2, 32, true>>::Run},
    {"hc up 256x128 BK1 WM4x2 rg8",
     &HcUpArm<256, 128, DenseKernel<false, 256, 128, 1, 4, 2, 8, true>>::Run},
};

const Arm kAttnOutArms[] = {
    {"w8a8 128x128 BK2 WM4x2 (shipped)",
     &W8A8Arm<128, 128, float,
              W8A8BlockedWmmaGEMMKernel<128, 128, 2, 4, 2>>::Run},
    {"w8a8 256x128 BK2 WM8x1",
     &W8A8Arm<256, 128, float,
              W8A8BlockedWmmaGEMMKernel<256, 128, 2, 8, 1>>::Run},
    {"w8a8 64x128 BK4 WM2x4",
     &W8A8Arm<64, 128, float,
              W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4>>::Run},
    {"w8a8 128x128 BK2 WM2x4",
     &W8A8Arm<128, 128, float,
              W8A8BlockedWmmaGEMMKernel<128, 128, 2, 2, 4>>::Run},
};

const Arm kHcDownArms[] = {
    {"w8a8 64x128 BK4 WM2x4 hcdown (shipped)",
     &W8A8Arm<64, 128, __half,
              W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true>>::Run},
    {"w8a8 32x128 BK8 WM1x8 hcdown",
     &W8A8Arm<32, 128, __half,
              W8A8BlockedWmmaGEMMKernel<32, 128, 8, 1, 8, true>>::Run},
};

const Matrix kMatrices[] = {
    {"ssm_in qkv 8192x2048", 8192, 2048, false, false, false, 0, kSsmArms, 6},
    {"ssm_in z 4096x2048", 4096, 2048, false, false, false, 0, kSsmArms, 6},
    {"attn_qkv 9216x2048", 9216, 2048, false, false, false, 0, kInputArms, 9},
    {"ssm_out 2048x4096", 2048, 4096, false, true, false, 4128, kOutputArms, 4},
    {"hc_up 8192x256", 8192, 256, false, false, true, 0, kHcUpArms, 2},
    {"attn_out 2048x4096", 2048, 4096, true, false, false, 0, kAttnOutArms, 4},
    {"hc_down 256x8192", 256, 8192, true, false, false, 0, kHcDownArms, 2},
};

const std::size_t kRows[] = {512, 2048, 4096, 8192, 14336};

bool HalfOut(const Matrix& mat) {
  return mat.hc_up || (mat.int8 && mat.m == 256);
}

std::size_t OutRows(const Matrix& mat) {
  return mat.hc_up ? mat.m / 4 : mat.m;
}

// ---- weight sets ------------------------------------------------------------
struct WeightSet {
  std::size_t m = 0;
  std::size_t k = 0;
  Buffer copies[kCopies];
  const void* ptr[kCopies] = {};
  void* host = nullptr;
};

void Allocate(WeightSet& set, std::size_t m, std::size_t k) {
  set.m = m;
  set.k = k;
  const std::size_t bytes = m * (k / 32) * sizeof(Q8_0Block);
  set.host = std::malloc(bytes);
  FillWeights(static_cast<Q8_0Block*>(set.host), m, k);
  for (int c = 0; c < kCopies; ++c) {
    set.copies[c] = Alloc(bytes);
    (void)hipMemcpy(set.copies[c].ptr, set.host, bytes, hipMemcpyHostToDevice);
    set.ptr[c] = set.copies[c].ptr;
  }
}

void Release(WeightSet& set) {
  for (int c = 0; c < kCopies; ++c)
    Free(set.copies[c]);
  std::free(set.host);
  set.host = nullptr;
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

int main(int argc, char** argv) {
  using namespace gufo::models::qwen4exp::rocm;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 3;

  hipDeviceProp_t props;
  if (hipGetDeviceProperties(&props, 0) != hipSuccess) {
    std::printf("FATAL: no device\n");
    return 1;
  }
  std::printf("device: %s (gfx%s)\n", props.name, props.gcnArchName + 3);
  std::printf("ceilings: fp16 %.2f TOPS (%.0f sustained), int8 %.2f (%.0f)\n\n",
              kPeakF16, kSustainF16, kPeakI8, kSustainI8);

  // Activations, sized for the widest cell of each kind.
  Buffer x_half = Alloc(kMaxRows * 2048 * sizeof(__half));
  Buffer x_strided = Alloc(kMaxRows * 4128 * sizeof(__half));
  Buffer x_q8_2048 =
      Alloc(kMaxRows / kQ8ActTileTokens * (2048 / 32) * kQ8ActTileBytes);
  Buffer x_q8_4096 =
      Alloc(kMaxRows / kQ8ActTileTokens * (4096 / 32) * kQ8ActTileBytes);
  Buffer x_q8_8192 =
      Alloc(kMaxRows / kQ8ActTileTokens * (8192 / 32) * kQ8ActTileBytes);
  Buffer xn = Alloc(kMaxRows * 8192 * sizeof(__half));
  Buffer mixed = Alloc(kMaxRows * 2048 * sizeof(__half));
  Buffer y_f32 = Alloc(kMaxRows * 9216 * sizeof(float));
  Buffer y_half = Alloc(kMaxRows * 256 * sizeof(__half));
  FillHalves(static_cast<__half*>(x_half.ptr), kMaxRows * 2048);
  FillHalves(static_cast<__half*>(x_strided.ptr), kMaxRows * 4128);
  FillHalves(static_cast<__half*>(xn.ptr), kMaxRows * 8192);
  FillHalves(static_cast<__half*>(mixed.ptr), kMaxRows * 2048);
  FillQ8Blocks(static_cast<std::int8_t*>(x_q8_2048.ptr), kMaxRows, 2048);
  FillQ8Blocks(static_cast<std::int8_t*>(x_q8_4096.ptr), kMaxRows, 4096);
  FillQ8Blocks(static_cast<std::int8_t*>(x_q8_8192.ptr), kMaxRows, 8192);

  WeightSet sets[6];
  Allocate(sets[0], 8192, 2048);
  Allocate(sets[1], 4096, 2048);
  Allocate(sets[2], 9216, 2048);
  Allocate(sets[3], 2048, 4096);
  Allocate(sets[4], 8192, 256);
  Allocate(sets[5], 256, 8192);

  auto weights_for = [&](const Matrix& mat) -> const void* const* {
    for (WeightSet& s : sets)
      if (s.m == mat.m && s.k == mat.k)
        return s.ptr;
    return nullptr;
  };
  auto activations_for = [&](const Matrix& mat) -> const void* {
    if (mat.int8)
      return mat.k == 8192   ? x_q8_8192.ptr
             : mat.k == 4096 ? x_q8_4096.ptr
                             : x_q8_2048.ptr;
    return mat.strided ? x_strided.ptr : x_half.ptr;
  };

  for (const Matrix& mat : kMatrices) {
    const void* const* wptr = weights_for(mat);
    if (wptr == nullptr) {
      std::printf("FATAL: no weight set for %s\n", mat.name);
      return 1;
    }
    const double peak = mat.int8 ? kPeakI8 : kPeakF16;
    const double sustain = mat.int8 ? kSustainI8 : kSustainF16;
    void* y = mat.hc_up ? mixed.ptr : (HalfOut(mat) ? y_half.ptr : y_f32.ptr);
    const void* x = activations_for(mat);
    const void* aux = mat.hc_up ? xn.ptr : nullptr;
    std::printf("### %s%s%s\n", mat.name, mat.strided ? " (stride 4128)" : "",
                mat.hc_up ? " (F16 out + xn epilogue)" : "");
    std::printf(
        "| arm | rows | ms | spread | TFLOP/s | %% peak | %% sust | GB/s |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
    // Rows major: every arm of one width is measured back to back, so a slow
    // drift of the box cannot be read as an arm difference. The shipped arm
    // is measured again after the whole block as the anchor.
    for (std::size_t rows : kRows) {
      for (int a = 0; a < mat.arm_count; ++a) {
        g_raster = 0;
        const Result r =
            Time(mat.arms[a].fn, wptr, x, y, aux, rows, mat.m, mat.k,
                 mat.strided ? mat.stride : 0, rounds, iters);
        const double tflops =
            2.0 * static_cast<double>(rows) * mat.m * mat.k / (r.ms * 1e9);
        const double wbytes = static_cast<double>(mat.m) * (mat.k / 32) * 34.0;
        std::printf("| %s | %zu | %.3f | %.3f | %.1f | %.1f | %.1f | %.1f |\n",
                    mat.arms[a].name, rows, r.ms, r.spread, tflops,
                    100.0 * tflops / peak, 100.0 * tflops / sustain,
                    wbytes / (r.ms * 1e6));
      }
    }
    // The raster group is the one bit-exact knob that costs no instantiation,
    // so it is swept on the shipped tile at the three widths that matter.
    for (unsigned group : {256U, 512U, 1024U, 4096U}) {
      for (std::size_t rows :
           {std::size_t{2048}, std::size_t{8192}, std::size_t{14336}}) {
        g_raster = group;
        const Result r =
            Time(mat.arms[0].fn, wptr, x, y, aux, rows, mat.m, mat.k,
                 mat.strided ? mat.stride : 0, rounds, iters);
        const double tflops =
            2.0 * static_cast<double>(rows) * mat.m * mat.k / (r.ms * 1e9);
        std::printf(
            "| raster %u (shipped tile) | %zu | %.3f | %.3f | %.1f | %.1f | "
            "%.1f | — |\n",
            group, rows, r.ms, r.spread, tflops, 100.0 * tflops / peak,
            100.0 * tflops / sustain);
        g_raster = 0;
      }
    }
    // Anchor: the shipped arm again, after everything else in this block.
    for (std::size_t rows : {std::size_t{8192}}) {
      g_raster = 0;
      const Result r = Time(mat.arms[0].fn, wptr, x, y, aux, rows, mat.m, mat.k,
                            mat.strided ? mat.stride : 0, rounds, iters);
      const double tflops =
          2.0 * static_cast<double>(rows) * mat.m * mat.k / (r.ms * 1e9);
      std::printf(
          "| anchor: shipped arm again | %zu | %.3f | %.3f | %.1f | "
          "%.1f | %.1f | — |\n",
          rows, r.ms, r.spread, tflops, 100.0 * tflops / peak,
          100.0 * tflops / sustain);
    }
    std::printf("\n");
  }

  // ---- pass 2: the raster-group curve -----------------------------------
  // Pass 1 shows the raster group swamping kRowGroup on the two input
  // projections, so this is the curve it comes from: the shipped tile of every
  // wide matrix, one raster group at a time, at the widths a pass issues.
  // Group 0 is the production choice for that (batch, m, k).
  struct Curve {
    const Matrix* mat;
    const Arm* arm;
  };
  const Curve curves[] = {
      {&kMatrices[0], &kSsmArms[0]},      // ssm_in qkv, 32 row tiles, 17.8 MB
      {&kMatrices[1], &kSsmArms[0]},      // ssm_in z,   16 row tiles, 8.9 MB
      {&kMatrices[2], &kInputArms[0]},    // attn_qkv,   36 row tiles, 20.0 MB
      {&kMatrices[3], &kOutputArms[0]},   // ssm_out,     8 row tiles, 8.9 MB
      {&kMatrices[4], &kHcUpArms[0]},     // hc_up,      32 row tiles, 2.2 MB
      {&kMatrices[5], &kAttnOutArms[0]},  // attn_out W8A8, 8 row tiles
  };
  const unsigned kRasters[] = {0, 128, 256, 512, 1024, 2048};
  std::printf("### pass 2: the raster-group curve (shipped tiles)\n");
  std::printf(
      "| matrix | rows | raster | ms | spread | TFLOP/s | %% sust |\n"
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n");
  for (const Curve& c : curves) {
    const Matrix& mat = *c.mat;
    const void* const* wptr = weights_for(mat);
    const double peak = mat.int8 ? kPeakI8 : kPeakF16;
    const double sustain = mat.int8 ? kSustainI8 : kSustainF16;
    void* y = mat.hc_up ? mixed.ptr : (HalfOut(mat) ? y_half.ptr : y_f32.ptr);
    const void* x = activations_for(mat);
    const void* aux = mat.hc_up ? xn.ptr : nullptr;
    for (std::size_t rows : {std::size_t{2048}, std::size_t{4096},
                             std::size_t{8192}, std::size_t{14336}}) {
      unsigned prod = HostRasterGroupTokens(rows, mat.m, mat.k, 34);
      for (unsigned group : kRasters) {
        if (group == 0 && rows != 2048 && rows != 4096 && rows != 8192 &&
            rows != 14336)
          continue;
        g_raster = group;
        const Result r = Time(c.arm->fn, wptr, x, y, aux, rows, mat.m, mat.k,
                              mat.strided ? mat.stride : 0, rounds, iters);
        const double tflops =
            2.0 * static_cast<double>(rows) * mat.m * mat.k / (r.ms * 1e9);
        char label[16];
        if (group == 0)
          std::snprintf(label, sizeof(label), "prod(%u)", prod);
        else
          std::snprintf(label, sizeof(label), "%u", group);
        std::printf("| %s | %zu | %s | %.3f | %.3f | %.1f | %.1f |\n", mat.name,
                    rows, label, r.ms, r.spread, tflops,
                    100.0 * tflops / sustain);
        g_raster = 0;
      }
      (void)peak;
    }
  }
  std::printf("\n");

  // ---- bitwise: every arm against its matrix's shipped instantiation ------
  std::printf("### bitwise, arm vs the shipped cell\n");
  std::printf(
      "| matrix | arm | rows | differing |\n| --- | --- | ---: | ---: |\n");
  int bit_failures = 0;
  for (const Matrix& mat : kMatrices) {
    const void* const* wptr = weights_for(mat);
    void* y = mat.hc_up ? mixed.ptr : (HalfOut(mat) ? y_half.ptr : y_f32.ptr);
    const void* x = activations_for(mat);
    const void* aux = mat.hc_up ? xn.ptr : nullptr;
    const std::size_t elem = HalfOut(mat) ? sizeof(__half) : sizeof(float);
    for (std::size_t rows : {std::size_t{512}, std::size_t{2051}}) {
      const std::size_t elems = rows * OutRows(mat);
      std::vector<std::vector<float>> refs(mat.arm_count);
      for (int a = 0; a < mat.arm_count; ++a) {
        if (a != mat.arms[a].ref)
          continue;
        refs[a].resize(elems);
        mat.arms[a].fn(wptr[0], x, y, aux, rows, mat.m, mat.k,
                       mat.strided ? mat.stride : 0);
        if (hipDeviceSynchronize() != hipSuccess) {
          std::printf("FATAL: launch error\n");
          return 1;
        }
        (void)hipMemcpy(refs[a].data(), y, elems * elem, hipMemcpyDeviceToHost);
      }
      std::vector<float> probe(elems);
      mat.arms[0].fn(wptr[0], x, y, aux, rows, mat.m, mat.k,
                     mat.strided ? mat.stride : 0);
      if (hipDeviceSynchronize() != hipSuccess) {
        std::printf("FATAL: launch error\n");
        return 1;
      }
      for (int a = 0; a < mat.arm_count; ++a) {
        const int r = mat.arms[a].ref;
        if (a == r)
          continue;
        (void)hipMemset(y, 0, elems * elem);
        mat.arms[a].fn(wptr[0], x, y, aux, rows, mat.m, mat.k,
                       mat.strided ? mat.stride : 0);
        if (hipDeviceSynchronize() != hipSuccess) {
          std::printf("FATAL: launch error\n");
          return 1;
        }
        (void)hipMemcpy(probe.data(), y, elems * elem, hipMemcpyDeviceToHost);
        const std::vector<float>& ref = refs[r];
        std::size_t differing = 0;
        for (std::size_t i = 0; i < elems; ++i)
          differing += std::memcmp(&ref[i], &probe[i], elem) != 0;
        if (differing != 0)
          ++bit_failures;
        std::printf("| %s | %s | %zu | %zu / %zu |\n", mat.name,
                    mat.arms[a].name, rows, differing, elems);
      }
    }
  }
  // Non-vacuity: one perturbed weight block must show up, so a "0 differing"
  // row above means what it says.
  {
    const Matrix& mat = kMatrices[2];
    const std::size_t rows = 512;
    const std::size_t elems = rows * mat.m;
    std::vector<float> a(elems), b(elems);
    const void* w0 = weights_for(mat)[0];
    mat.arms[0].fn(w0, x_half.ptr, y_f32.ptr, nullptr, rows, mat.m, mat.k, 0);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(a.data(), y_f32.ptr, elems * sizeof(float),
                    hipMemcpyDeviceToHost);
    Buffer scratch = Alloc(sizeof(Q8_0Block));
    (void)hipMemcpy(scratch.ptr, w0, sizeof(Q8_0Block),
                    hipMemcpyDeviceToDevice);
    Q8_0Block blk;
    (void)hipMemcpy(&blk, scratch.ptr, sizeof(Q8_0Block),
                    hipMemcpyDeviceToHost);
    blk.qs[7] = static_cast<std::int8_t>(blk.qs[7] ^ 0x5a);
    (void)hipMemcpy(scratch.ptr, &blk, sizeof(Q8_0Block),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(const_cast<void*>(w0), scratch.ptr, sizeof(Q8_0Block),
                    hipMemcpyDeviceToDevice);
    (void)hipDeviceSynchronize();
    mat.arms[0].fn(w0, x_half.ptr, y_f32.ptr, nullptr, rows, mat.m, mat.k, 0);
    (void)hipDeviceSynchronize();
    (void)hipMemcpy(b.data(), y_f32.ptr, elems * sizeof(float),
                    hipMemcpyDeviceToHost);
    std::size_t differing = 0;
    for (std::size_t i = 0; i < elems; ++i)
      differing += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    std::printf(
        "| non-vacuity: one perturbed weight block | attn_qkv | %zu | %zu / "
        "%zu |\n",
        rows, differing, elems);
    if (differing == 0)
      ++bit_failures;
    Free(scratch);
  }

  for (WeightSet& s : sets)
    Release(s);
  Free(x_half);
  Free(x_strided);
  Free(x_q8_2048);
  Free(x_q8_4096);
  Free(x_q8_8192);
  Free(xn);
  Free(mixed);
  Free(y_f32);
  Free(y_half);

  std::printf("\n%s\n",
              bit_failures == 0
                  ? "PASS: every arm bit-identical to its shipped cell"
                  : "FAIL: an arm changed a result");
  return bit_failures == 0 ? 0 : 1;
}

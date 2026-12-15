// Causal attention K/V reader and indexer scoring tile (Qwen4-35B-A3B /
// qwen4exp) on gfx1151: the two prefill candidates `be1` ranked first and
// second.
//
// `be1` maps the sparse WmmaCausalAttentionKernel<4,16,true,16,q8> at 76-85 %
// of the attention+indexer bucket and its Q8_0 K/V reader at 4.6-5.6 % of the
// whole prefill at 32 K (`KvQ8Load8Half`: eight scalar int8 loads, one scale,
// four packed half multiplies per 8 values), and SelectScoreWmmaKernel's
// kSelKeys = 128 at 35,328 B LDS = 1 block/CU.
//
// What is reproduced, and what is not:
//   * Both `__global__`s below are copied **verbatim** from
//     `src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp`
//     (SelectScoreWmmaKernel 611-710, WmmaCausalAttentionKernel 1787-2557)
//     with one added template knob each (marked BENCH:): the attention kernel
//     takes `kReader` (0 = the shipped KvQ8Load8Half, 1 = the packed 64-bit
//     load + inline v_cvt_f16_i16 .l/.h conversion) at its two reader call
//     sites; the score kernel takes kBenchKeys for kSelKeys. The production
//     translation unit is included so every helper and constant is the
//     shipped one.
//   * The attention shapes are the pass shapes: 4,096 rows at 32 K
//     (start_pos 28,672, union 959 blocks, mask_words 256) and at 131 K
//     (start_pos 122,880, union 1,050 blocks, mask_words 992). The score
//     shapes are the engine's select_chunk launches at the same depths:
//     n_tokens 512 / max_blocks 8,192 / live 7,296 at 32 K and n_tokens 165 /
//     max_blocks 31,744 / live 30,761 at 131 K.
//   * Four independent copies of every buffer (q, gate, K, V, mask, out;
//     score q, blocks, scores, start_pos), rotated launch to launch, so
//     nothing is measured out of the 32 MiB MALL.
//   * Every arm is compared bit for bit against its shipped control on the
//     same inputs (attention: the full 4,096 x 4,096 output; score: every
//     score word plus the 128 key_max words), on a normal input and on a
//     perturbed input, with the moved-word count as the non-vacuity column.
//
//   tools/bench/build.sh qwen4_attention_bench
//   /tmp/qwen4_attention_bench [attn_rounds] [score_rounds]

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

// ---- BENCH: packed q8 K/V reader -------------------------------------------

/// BENCH arm 1: one 64-bit load per 8 int8 plus a packed conversion that
/// avoids the shipped helper's 16-bit move per value: sign-extended bytes
/// feed `v_cvt_f16_i16` into low halves, one `v_perm_b32` packs each pair,
/// then one `__hmul2` by the stored f16 scale. Each half is converted exactly
/// as `__short2half_rn`, so it is bit-identical to KvQ8Load8Half by
/// construction, checked below.
__device__ __forceinline__ uint4 KvQ8Load8HalfPacked(const std::uint8_t* row,
                                                     std::uint32_t kv_dim,
                                                     std::uint32_t offset) {
  const auto* q8 = KvQ8Quants(row, kv_dim) + offset;
  const __half2 d2 = __half2half2(__float2half_rn(KvQ8Scale(row, offset)));
  const uint2 w = *reinterpret_cast<const uint2*>(q8);
  uint4 out;
  auto* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j) {
    const std::uint32_t word = (j < 2) ? w.x : w.y;
    const int sh = static_cast<int>((j & 1u) * 16u);
    const int b0 = static_cast<std::int8_t>((word >> sh) & 0xffu);
    const int b1 = static_cast<std::int8_t>((word >> (sh + 8)) & 0xffu);
    std::uint32_t lo, hi;
    asm("v_cvt_f16_i16_e64 %0.l, %2.l\n\t"
        "v_cvt_f16_i16_e64 %1.l, %3.l"
        : "=&v"(lo), "=&v"(hi)
        : "v"(b0), "v"(b1));
    const std::uint32_t packed = __builtin_amdgcn_perm(hi, lo, 0x05040100u);
    h2[j] = __hmul2(*reinterpret_cast<const __half2*>(&packed), d2);
  }
  return out;
}

/// BENCH arm 2: packed conversion through the f16 mantissa of 1024.0. Each
/// signed int8 code becomes q + 128 (xor 0x80), a v_perm_b32 splices two
/// codes into [u0, 0x64, u1, 0x64] = the f16 bits of 1024 + u, a packed half
/// add subtracts 1152 (exact: the result is q), and one packed half multiply
/// applies the stored scale. Same single f16 rounding as KvQ8Load8Half.
__device__ __forceinline__ uint4 KvQ8Load8HalfMagic(const std::uint8_t* row,
                                                    std::uint32_t kv_dim,
                                                    std::uint32_t offset) {
  const auto* q8 = KvQ8Quants(row, kv_dim) + offset;
  const __half2 d2 = __half2half2(__float2half_rn(KvQ8Scale(row, offset)));
  uint2 w = *reinterpret_cast<const uint2*>(q8);
  w.x ^= 0x80808080u;
  w.y ^= 0x80808080u;
  constexpr std::uint32_t kMagic = 0x64646464u;
  const __half2 minus1152 =
      __halves2half2(__float2half_rn(-1152.0F), __float2half_rn(-1152.0F));
  const std::uint32_t p0 = __builtin_amdgcn_perm(w.x, kMagic, 0x00050004u);
  const std::uint32_t p1 = __builtin_amdgcn_perm(w.x, kMagic, 0x00070006u);
  const std::uint32_t p2 = __builtin_amdgcn_perm(w.y, kMagic, 0x00050004u);
  const std::uint32_t p3 = __builtin_amdgcn_perm(w.y, kMagic, 0x00070006u);
  uint4 out;
  auto* h2 = reinterpret_cast<__half2*>(&out);
  h2[0] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p0), minus1152), d2);
  h2[1] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p1), minus1152), d2);
  h2[2] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p2), minus1152), d2);
  h2[3] = __hmul2(__hadd2(__builtin_bit_cast(__half2, p3), minus1152), d2);
  return out;
}

template<int kReader>
__device__ __forceinline__ uint4 KvQ8Load8HalfB(const std::uint8_t* row,
                                                std::uint32_t kv_dim,
                                                std::uint32_t offset) {
  if constexpr (kReader == 0) {
    return KvQ8Load8Half(row, kv_dim, offset);
  } else if constexpr (kReader == 1) {
    return KvQ8Load8HalfPacked(row, kv_dim, offset);
  } else {
    return KvQ8Load8HalfMagic(row, kv_dim, offset);
  }
}

// ---- SelectScoreWmmaKernelB
// --------------------------------------------------

template<std::uint32_t kBenchKeys>
__global__ __launch_bounds__(256) void SelectScoreWmmaKernelB(
    const float* q, const __half* blocks, float* scores, std::uint32_t n_tokens,
    const std::uint32_t* start_pos, std::uint32_t first_token,
    std::uint32_t ratio, std::uint32_t budget, std::uint32_t max_blocks,
    std::uint32_t grid_blocks, std::uint32_t* key_max) {
  __shared__
      __attribute__((aligned(16))) __half k_lds[kBenchKeys * kSelKStride];
  __shared__ std::uint32_t dim_max[kSelectDim];
  // The last row tile stages every key any row of this launch scores.
  const bool track_max = blockIdx.x + 1 == gridDim.x;
  if (track_max && threadIdx.x < kSelectDim)
    dim_max[threadIdx.x] = 0;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t wave = tid >> 5U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4U;
  const std::uint32_t tok0 = blockIdx.x * kSelTok;
  const std::uint32_t start = *start_pos + first_token;
  // A fragment: lane sub holds query row sub = (token sub / 4, head sub % 4).
  const std::uint32_t row_tok = tok0 + wave * 4U + sub / 4U;
  const bool row_live = row_tok < n_tokens;
  const float* q_row =
      q + ((static_cast<std::size_t>(row_live ? row_tok : 0) * kSelectHeads) +
           (sub % 4U)) *
              kSelectDim;
  v16h qh[kSelectDim / 16];
#pragma unroll
  for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
#pragma unroll
    for (std::uint32_t j = 0; j < 16; j += 4) {
      const float4 v =
          row_live ? *reinterpret_cast<const float4*>(q_row + (ks * 16) + j)
                   : float4{0, 0, 0, 0};
      const float f[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (std::uint32_t u = 0; u < 4; ++u) {
        qh[ks][j + u] = static_cast<_Float16>(f[u]);
      }
    }
  }
  const std::uint32_t last_tok = min(tok0 + kSelTok, n_tokens) - 1U;
  const std::uint32_t limit =
      min(min((start + last_tok + 1U) / ratio, max_blocks), grid_blocks);
  const std::uint32_t key_base = blockIdx.y * kBenchKeys * kSelChunks;
  for (std::uint32_t c = 0; c < kSelChunks; ++c) {
    const std::uint32_t k0 = key_base + (c * kBenchKeys);
    if (k0 >= limit)
      break;  // uniform over the workgroup
    __syncthreads();
    for (std::uint32_t i = tid; i < kBenchKeys * (kSelectDim / 8); i += 256) {
      const std::uint32_t kb = i / (kSelectDim / 8);
      const std::uint32_t part = i % (kSelectDim / 8);
      uint4 v = {0, 0, 0, 0};
      if (k0 + kb < limit)
        v = reinterpret_cast<const uint4*>(
            blocks + (static_cast<std::size_t>(k0 + kb) * kSelectDim))[part];
      *reinterpret_cast<uint4*>(&k_lds[(kb * kSelKStride) + (part * 8)]) = v;
      if (track_max) {
        // F16 magnitude bits order like their values (NaN above infinity).
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (std::uint32_t j = 0; j < 4; ++j) {
          atomicMax(&dim_max[(part * 8) + (2 * j)], w[j] & 0x7FFFU);
          atomicMax(&dim_max[(part * 8) + (2 * j) + 1], (w[j] >> 16) & 0x7FFFU);
        }
      }
    }
    __syncthreads();
#pragma unroll 1
    for (std::uint32_t ct = 0; ct < kBenchKeys / 16; ++ct) {
      v8f acc = {};
      const __half* kr = k_lds + (((ct * 16) + sub) * kSelKStride);
#pragma unroll
      for (std::uint32_t ks = 0; ks < kSelectDim / 16; ++ks) {
        const v16h kf = LoadFrag(kr + (ks * 16));
        acc = Wmma(qh[ks], kf, acc);
      }
      // D fragment: acc[i] is row 2i + half_id, column sub. Token t holds
      // rows 4t..4t+3 (its four heads): two in each half of the wave.
      const std::uint32_t b = k0 + (ct * 16) + sub;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        float part_sum =
            fmaxf(acc[2 * t], 0.0F) + fmaxf(acc[(2 * t) + 1], 0.0F);
        part_sum += __shfl_xor(part_sum, 16, 32);
        const std::uint32_t tok = tok0 + (wave * 4U) + t;
        if (half_id == 0 && tok < n_tokens) {
          const std::uint32_t complete = (start + tok + 1U) / ratio;
          if (complete > budget && b < complete && b < max_blocks)
            scores[(static_cast<std::size_t>(tok) * max_blocks) + b] = part_sum;
        }
      }
    }
  }
  if (track_max) {
    __syncthreads();
    if (threadIdx.x < kSelectDim)
      atomicMax(&key_max[threadIdx.x], dim_max[threadIdx.x]);
  }
}

// ---- WmmaCausalAttentionKernelB
// ----------------------------------------------

template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         std::uint32_t kQueryHeads, bool kQ8, int kReader>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernelB(
    const float* __restrict__ q, const float* __restrict__ gate,
    const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  // Query heads per KV head, and the row width of the q and output rows.
  constexpr std::uint32_t kWmmaGqa = kQueryHeads / kWmmaKvHeads;
  constexpr std::uint32_t kWmmaAttnWidth = kQueryHeads * kWmmaHeadDim;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || (kQueryRows * kWmmaGqa) % 16 == 0,
                "packed queries x heads fill whole 16-row tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(2 * kSTiles <= 8, "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kWmmaGqa
                 : (kv_head * kWmmaGqa) +
                       ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kWmmaGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kWmmaGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kWmmaGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __attribute__((aligned(16))) __half v_lds[kHeadDim * kVtStride];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kWmmaAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
      const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
      for (std::uint32_t v = 0; v < 4; ++v) {
        const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
        q_frag[ks][(v * 4) + 0] = static_cast<_Float16>(f.x * attention_scale);
        q_frag[ks][(v * 4) + 1] = static_cast<_Float16>(f.y * attention_scale);
        q_frag[ks][(v * 4) + 2] = static_cast<_Float16>(f.z * attention_scale);
        q_frag[ks][(v * 4) + 3] = static_cast<_Float16>(f.w * attention_scale);
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores the union words of wider selections used by operator callers
  // while they fit.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = kWmmaMemberShift;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  const unsigned word_count = (n_blocks + 31) / 32;
  // A non-compact union keeps its words in LDS while they fit; past that the
  // walk recomputes each word from the rows' masks.
  const bool words_in_lds = word_count <= kListCapacity;
  const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
  // Union word `w` once the always-visible tail and the live extent apply.
  const auto clip_word = [&](unsigned w, unsigned bits) {
    if (w * 32 >= tail_block)
      bits = ~0u;
    else if ((w + 1) * 32 > tail_block)
      bits |= ~0u << (tail_block % 32);
    if ((w + 1) * 32 > n_blocks)
      bits &= (1u << (n_blocks % 32)) - 1u;
    return bits;
  };
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    // A pass covers 256 x 8 words; wider extents take several in block order.
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned pass_first = 0;
    unsigned pass_words = 0;
    unsigned words_per_thread = 0;
    const auto load_pass = [&](unsigned first_word) {
      pass_first = first_word;
      pass_words = min(word_count - first_word, kWmmaPassWords);
      words_per_thread = (pass_words + 255) / 256;
      unsigned count = 0;
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        const unsigned w = first_word + offset;
        unsigned bits = 0;
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r)
          row_words[j][r] = 0;
        if (j < words_per_thread && offset < pass_words) {
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r) {
            if (r < live_rows) {
              row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
              bits |= row_words[j][r];
            }
          }
          bits = clip_word(w, bits);
        }
        local_words[j] = bits;
        count += __popc(bits);
      }
      return count;
    };
    // Block-wide exclusive prefix of `count` in thread order, and the total.
    const auto scan_counts = [&](unsigned count, unsigned* prefix) {
      unsigned scan = count;
#pragma unroll
      for (unsigned offset = 1; offset < 32; offset *= 2) {
        unsigned before = __shfl_up(scan, offset, 32);
        if (lane >= offset)
          scan += before;
      }
      if (lane == 31)
        wave_counts[wave] = scan;
      __syncthreads();
      unsigned before = scan - count;
      unsigned total = 0;
#pragma unroll
      for (unsigned w = 0; w < 8; ++w) {
        if (w < wave)
          before += wave_counts[w];
        total += wave_counts[w];
      }
      *prefix = before;
      return total;
    };
    // This thread's list entries of the loaded pass from `index` on; a
    // bounded emission drops the entries past the list capacity.
    const auto emit_entries = [&](unsigned index, bool bounded) {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned word = pass_first + tid * words_per_thread + j;
        unsigned bits = local_words[j];
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          if (!bounded || index < kListCapacity)
            union_words[index] = (word * 32 + bit) | (members << kMemberShift);
          ++index;
          bits &= bits - 1;
        }
      }
    };
    const auto store_words = [&] {
#pragma unroll
      for (unsigned j = 0; j < 8; ++j) {
        const unsigned offset = tid * words_per_thread + j;
        if (j < words_per_thread && offset < pass_words)
          union_words[pass_first + offset] = local_words[j];
      }
    };
    if (word_count <= kWmmaPassWords) {
      unsigned prefix = 0;
      selected = scan_counts(load_pass(0), &prefix);
      compact = selected <= kListCapacity;
      if (compact)
        emit_entries(prefix, false);
      else
        store_words();
    } else {
      // Count and emit in one read of the masks. Entries keep block order
      // across passes, so the first kListCapacity are exact; an overflowing
      // union is rewritten as words when they fit LDS.
      for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
        if (first != 0)
          __syncthreads();  // every wave has read wave_counts
        unsigned prefix = 0;
        const unsigned total = scan_counts(load_pass(first), &prefix);
        emit_entries(selected + prefix, true);
        selected += total;
      }
      compact = selected <= kListCapacity;
      if (!compact && words_in_lds) {
        __syncthreads();  // the dropped list is overwritten
        for (unsigned first = 0; first < word_count; first += kWmmaPassWords) {
          load_pass(first);
          store_words();
        }
      }
    }
    __syncthreads();
  }
  // Word `w` of the non-compact union.
  const auto union_word = [&](std::uint32_t w) -> std::uint32_t {
    if (words_in_lds)
      return union_words[w];
    unsigned bits = 0;
#pragma unroll
    for (unsigned r = 0; r < kMaskRows; ++r) {
      if (r < live_rows)
        bits |= mask[size_t(query_start + r) * mask_words + w];
    }
    return clip_word(w, bits);
  };
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_word(b / 32) >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  // f16 rows are addressed in halves, Q8_0 rows in bytes (kv_layout.hpp).
  const std::size_t kv_row_bytes = KvRowBytesOf(kWmmaKvWidth, kQ8);
  const auto* v_rows = static_cast<const std::uint8_t*>(v_cache);
  const auto* k_rows = static_cast<const std::uint8_t*>(k_cache);
  const std::uint32_t kv_off = kv_head * kHeadDim;

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* row =
        v_rows +
        (static_cast<std::size_t>(live ? key_position : 0) * kv_row_bytes);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      if constexpr (kQ8) {
        dst[j] = live ? KvQ8Load8HalfB<kReader>(row, kWmmaKvWidth,
                                                kv_off + v_slice + (j * 8))
                      : make_uint4(0u, 0u, 0u, 0u);
      } else {
        dst[j] = live ? *reinterpret_cast<const uint4*>(
                            row + (((kv_off + v_slice + (j * 8)) * 2)))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      const auto* row =
          k_rows +
          (static_cast<std::size_t>(live ? key_position : 0) * kv_row_bytes);
      if constexpr (kQ8) {
        dst[n] = live ? KvQ8Load8HalfB<kReader>(row, kWmmaKvWidth, kv_off + d8)
                      : make_uint4(0u, 0u, 0u, 0u);
      } else {
        dst[n] =
            live ? *reinterpret_cast<const uint4*>(row + (((kv_off + d8) * 2)))
                 : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = v_slice + (j * 8) + (2 * w) + (odd ? 1 : 0);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[(dim * kVtStride) + (v_key & ~1u)]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&] {
    if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        if constexpr (kPackHeads) {
          // Bound temporary K fragments without changing the dot-product
          // sequence. Hoisting all eight LDS fragments raises register use.
          if ((ks + 1) % 2 == 0)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end && block_selected;
        vals[m] = valid ? (s0v[m] + s1v[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
      if constexpr (kVectorSoftmax) {
        const auto* factors = reinterpret_cast<const float4*>(
            &row_scale[(rb * 16) + (half_id * 8)]);
        const float4 f0 = factors[0];
        const float4 f1 = factors[1];
        scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
        scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs);
    load_v(cur, v_regs);
  }
  stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores();
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0)
    load_k(k_tile, k_regs);
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores();
    accumulate(cur);
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    stage_k(k_regs);
    cur = next;
    next = k_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0)
      load_k(k_tile, k_regs);
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kWmmaAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}

// ---- resources and helpers -------------------------------------------------

struct Buffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;

  Buffer() = default;
  explicit Buffer(std::size_t n) { Alloc(n); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
    other.ptr = nullptr;
    other.bytes = 0;
  }
  Buffer& operator=(Buffer&& other) noexcept {
    if (this != &other) {
      Free();
      ptr = other.ptr;
      bytes = other.bytes;
      other.ptr = nullptr;
      other.bytes = 0;
    }
    return *this;
  }
  ~Buffer() { Free(); }

  void Alloc(std::size_t n) {
    Free();
    if (n == 0)
      return;
    if (hipMalloc(&ptr, n) != hipSuccess) {
      std::fprintf(stderr, "hipMalloc %zu failed\n", n);
      std::exit(1);
    }
    bytes = n;
  }
  void Free() {
    if (ptr != nullptr) {
      void* p = ptr;
      ptr = nullptr;
      bytes = 0;
      (void)hipFree(p);
    }
  }
};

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

// gfx1151: 64 KiB LDS per CU, 2 waves/SIMD per 256-thread block.
int BlocksPerCu(const Attributes& a) {
  const int by_lds = a.lds > 0 ? (64 * 1024) / a.lds : 16;
  const int by_vgpr = Waves(a.vgpr) / 2;
  return std::max(1, std::min(by_lds, by_vgpr));
}

__device__ __forceinline__ std::uint32_t Hash32(std::uint32_t x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  x ^= x >> 16;
  return x;
}

__device__ __forceinline__ std::uint32_t ScaleBits(std::uint32_t r) {
  if ((r & 63u) == 0u)
    return 0u;  // zero scale
  if ((r & 63u) == 1u)
    return 1u;  // smallest subnormal
  const std::uint32_t e = 1u + ((r >> 1) % 15u);
  const std::uint32_t m = (r >> 5) & 0x3ffu;
  return (e << 10) | m;
}

__global__ void FillFloatsKernel(float* p, std::size_t n, float scale,
                                 std::uint32_t seed) {
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::uint32_t h = Hash32(seed ^ static_cast<std::uint32_t>(i));
    const float u =
        static_cast<float>(static_cast<std::int32_t>(h)) / 2147483648.0F;
    p[i] = u * scale;
  }
}

__global__ void FillHalfsKernel(__half* p, std::size_t n, float scale,
                                std::uint32_t seed) {
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::uint32_t h = Hash32(seed ^ static_cast<std::uint32_t>(i));
    const float u =
        static_cast<float>(static_cast<std::int32_t>(h)) / 2147483648.0F;
    p[i] = __float2half_rn(u * scale);
  }
}

/// Q8_0 rows in the engine's layout: [16 fp16 scales][512 int8], 544 B per
/// row. Rows 17-20 carry deterministic edge patterns (all 256 byte values,
/// -128, +127, zero) besides the hash fill; scales vary over finite normal and
/// subnormal f16 values.
__global__ void FillQ8RowsKernel(std::uint8_t* buf, std::size_t rows,
                                 std::uint32_t row_bytes, std::uint32_t seed) {
  const std::size_t chunks = row_bytes / 8;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < rows * chunks;
       i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t row = i / chunks;
    const std::size_t ch = i % chunks;
    std::uint64_t v = 0;
    if (ch < 4) {
      std::uint16_t h[4];
      for (std::uint32_t j = 0; j < 4; ++j) {
        const std::uint32_t r =
            Hash32(seed ^ static_cast<std::uint32_t>(row * 16 + ch * 4 + j));
        h[j] = static_cast<std::uint16_t>(ScaleBits(r));
      }
      v = static_cast<std::uint64_t>(h[0]) |
          (static_cast<std::uint64_t>(h[1]) << 16) |
          (static_cast<std::uint64_t>(h[2]) << 32) |
          (static_cast<std::uint64_t>(h[3]) << 48);
    } else if (row == 17) {
      for (std::uint32_t j = 0; j < 8; ++j)
        v |= static_cast<std::uint64_t>(
                 static_cast<std::uint8_t>((ch - 4) * 8 + j))
             << (8 * j);
    } else if (row == 18) {
      v = 0x8080808080808080ULL;
    } else if (row == 19) {
      v = 0x7f7f7f7f7f7f7f7fULL;
    } else if (row == 20) {
      v = 0ULL;
    } else {
      const std::uint32_t lo = Hash32(seed ^ static_cast<std::uint32_t>(2 * i));
      const std::uint32_t hi =
          Hash32(seed ^ static_cast<std::uint32_t>(2 * i + 1));
      v = (static_cast<std::uint64_t>(hi) << 32) | lo;
    }
    *reinterpret_cast<std::uint64_t*>(buf + i * 8) = v;
  }
}

__global__ void DiffCountKernel(const std::uint32_t* a, const std::uint32_t* b,
                                std::size_t n, unsigned long long* out) {
  unsigned long long c = 0;
  for (std::size_t i =
           static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    c += (a[i] != b[i]) ? 1ULL : 0ULL;
  }
  if (c != 0)
    atomicAdd(out, c);
}

unsigned long long DiffCount(const Buffer& a, const Buffer& b,
                             std::size_t words) {
  Buffer counter(sizeof(unsigned long long));
  (void)hipMemsetAsync(counter.ptr, 0, counter.bytes);
  const unsigned blocks =
      static_cast<unsigned>(std::min<std::size_t>(1024, (words + 255) / 256));
  static_assert(sizeof(std::uint32_t) * 2 == 8, "64-bit words");
  DiffCountKernel<<<blocks, 256>>>(
      static_cast<const std::uint32_t*>(a.ptr),
      static_cast<const std::uint32_t*>(b.ptr), words,
      static_cast<unsigned long long*>(counter.ptr));
  unsigned long long value = 0;
  (void)hipMemcpy(&value, counter.ptr, sizeof(value), hipMemcpyDeviceToHost);
  return value;
}

float Median(std::vector<float> v) {
  if (v.empty())
    return 0.0F;
  std::sort(v.begin(), v.end());
  const std::size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5F * (v[n / 2 - 1] + v[n / 2]);
}

float Mad(std::vector<float> v, float med) {
  for (float& x : v)
    x = std::fabs(x - med);
  return Median(v);
}

// ---- attention bench -------------------------------------------------------

constexpr std::uint32_t kAttnPackedQueries = 4;
constexpr std::uint32_t kAttnHeads = 16;
constexpr std::uint32_t kAttnHeadDim = 256;
constexpr std::uint32_t kAttnWidth = kAttnHeads * kAttnHeadDim;
constexpr std::uint32_t kAttnRowBytes = 544;  // KvRowBytesOf(512, true)

struct AttnShape {
  const char* name;
  std::uint32_t n_tokens;
  std::uint32_t start_pos;
  std::uint32_t union_blocks;
};

constexpr AttnShape kAttnShapes[] = {
    {"d32k-u959", 4096, 28672, 959},
    {"d131k-u1050", 4096, 122880, 1050},
};

struct AttnSet {
  Buffer q;
  Buffer gate;
  Buffer k;
  Buffer v;
  Buffer mask;
  Buffer out;
};

struct ScoreShape {
  const char* name;
  std::uint32_t n_tokens;
  std::uint32_t start_pos;
  std::uint32_t max_blocks;
  std::uint32_t grid_blocks;
};

constexpr ScoreShape kScoreShapes[] = {
    {"d32k-n512", 512, 28672, 8192, 7296},
    {"d131k-n165", 165, 122880, 31744, 30761},
};

struct ScoreSet {
  Buffer q;
  Buffer blocks;
  Buffer scores;
  Buffer start_pos;
};

struct Rng {
  std::uint64_t state;
  explicit Rng(std::uint64_t seed) : state(seed | 1ULL) {}
  std::uint32_t Next() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return static_cast<std::uint32_t>(state >> 16);
  }
};

std::uint32_t MaskWords(std::uint32_t n_tokens, std::uint32_t start_pos) {
  const std::uint32_t blocks = (start_pos + n_tokens + 3) / 4;
  return (blocks + 31) / 32;
}

/// Builds four-query-group masks whose union is `union_blocks` blocks, each
/// query selecting 512 of them. Returns block U[0] of group 0 for the
/// perturbation check.
std::uint32_t BuildMask(std::vector<std::uint32_t>& mask,
                        const AttnShape& shape, std::uint32_t mask_words,
                        std::uint64_t seed) {
  mask.assign(static_cast<std::size_t>(shape.n_tokens) * mask_words, 0u);
  Rng rng(seed);
  std::uint32_t chosen = 0;
  for (std::uint32_t g = 0; g < shape.n_tokens / kAttnPackedQueries; ++g) {
    const std::uint32_t query_start = g * kAttnPackedQueries;
    const std::uint32_t tail_block = (shape.start_pos + query_start + 1) / 4;
    const std::uint32_t want =
        std::min(shape.union_blocks, std::min(tail_block, 2048u));
    std::vector<std::uint8_t> avail(tail_block, 0);
    std::vector<std::uint32_t> pool;
    pool.reserve(want);
    while (pool.size() < want) {
      const std::uint32_t b = rng.Next() % tail_block;
      if (avail[b] == 0) {
        avail[b] = 1;
        pool.push_back(b);
      }
    }
    if (g == 0 && !pool.empty())
      chosen = pool[0];
    std::vector<std::vector<std::uint8_t>> used(
        4, std::vector<std::uint8_t>(pool.size(), 0));
    std::uint32_t counts[4] = {0, 0, 0, 0};
    for (std::size_t j = 0; j < pool.size(); ++j) {
      const std::uint32_t q = static_cast<std::uint32_t>(j % 4);
      used[q][j] = 1;
      counts[q]++;
      const std::uint32_t b = pool[j];
      mask[static_cast<std::size_t>(query_start + q) * mask_words + b / 32] |=
          1u << (b % 32);
    }
    for (std::uint32_t q = 0; q < 4; ++q) {
      while (counts[q] < 512) {
        const std::uint32_t idx = rng.Next() % pool.size();
        if (used[q][idx] != 0)
          continue;
        used[q][idx] = 1;
        counts[q]++;
        const std::uint32_t b = pool[idx];
        mask[static_cast<std::size_t>(query_start + q) * mask_words + b / 32] |=
            1u << (b % 32);
      }
    }
  }
  return chosen;
}

template<int kReader>
void LaunchAttention(const AttnSet& s, const AttnShape& shape,
                     std::uint32_t mask_words, hipStream_t stream) {
  const dim3 grid(
      (shape.n_tokens + kAttnPackedQueries - 1) / kAttnPackedQueries,
      kWmmaKvHeads);
  hipLaunchKernelGGL(
      (WmmaCausalAttentionKernelB<kAttnPackedQueries, kWmmaKeys, true,
                                  kAttnHeads, true, kReader>),
      grid, dim3(kThreads), 0, stream, static_cast<const float*>(s.q.ptr),
      static_cast<const float*>(s.gate.ptr), s.k.ptr, s.v.ptr,
      static_cast<const std::uint32_t*>(s.mask.ptr), mask_words,
      static_cast<float*>(s.out.ptr), shape.start_pos, shape.n_tokens, 0u);
}

const void* AttnKernelPtr(int reader) {
  if (reader == 0)
    return reinterpret_cast<const void*>(
        &WmmaCausalAttentionKernelB<kAttnPackedQueries, kWmmaKeys, true,
                                    kAttnHeads, true, 0>);
  if (reader == 1)
    return reinterpret_cast<const void*>(
        &WmmaCausalAttentionKernelB<kAttnPackedQueries, kWmmaKeys, true,
                                    kAttnHeads, true, 1>);
  return reinterpret_cast<const void*>(
      &WmmaCausalAttentionKernelB<kAttnPackedQueries, kWmmaKeys, true,
                                  kAttnHeads, true, 2>);
}

struct AttnArm {
  const char* name;
  void (*launch)(const AttnSet&, const AttnShape&, std::uint32_t, hipStream_t);
  const void* kernel;
};

const AttnArm kAttnArms[] = {
    {"shipped KvQ8Load8Half", LaunchAttention<0>, AttnKernelPtr(0)},
    {"packed64+v_cvt.l/h", LaunchAttention<1>, AttnKernelPtr(1)},
    {"packed64+perm+magic", LaunchAttention<2>, AttnKernelPtr(2)},
};

void AttentionBench(int rounds) {
  std::printf(
      "\n### attention sparse WmmaCausalAttentionKernel<4,16,true,16,q8>\n");
  std::printf("# resources: VGPR LDS scratch waves blk/CU\n");
  for (const AttnArm& arm : kAttnArms) {
    const Attributes a = Attr(arm.kernel);
    std::printf("# %-24s VGPR %3d LDS %6d scratch %4d waves %2d blk/CU %d\n",
                arm.name, a.vgpr, a.lds, a.scratch, Waves(a.vgpr),
                BlocksPerCu(a));
  }
  int failures = 0;
  constexpr int kAttnArmCount = sizeof(kAttnArms) / sizeof(kAttnArms[0]);
  for (const AttnShape& shape : kAttnShapes) {
    const std::uint32_t mask_words = MaskWords(shape.n_tokens, shape.start_pos);
    const std::uint32_t context_rows = shape.start_pos + shape.n_tokens;
    const std::size_t q_bytes =
        static_cast<std::size_t>(shape.n_tokens) * kAttnWidth * sizeof(float);
    const std::size_t kv_bytes =
        static_cast<std::size_t>(context_rows) * kAttnRowBytes;
    const std::size_t mask_bytes = static_cast<std::size_t>(shape.n_tokens) *
                                   mask_words * sizeof(std::uint32_t);
    std::vector<AttnSet> sets(4);
    for (int i = 0; i < 4; ++i) {
      AttnSet& s = sets[i];
      s.q.Alloc(q_bytes);
      s.gate.Alloc(q_bytes);
      s.k.Alloc(kv_bytes);
      s.v.Alloc(kv_bytes);
      s.mask.Alloc(mask_bytes);
      s.out.Alloc(q_bytes);
      const std::uint32_t seed =
          0x9e3779b9u * static_cast<std::uint32_t>(i + 1);
      FillFloatsKernel<<<512, 256>>>(static_cast<float*>(s.q.ptr),
                                     q_bytes / sizeof(float), 1.0F, seed);
      FillFloatsKernel<<<512, 256>>>(static_cast<float*>(s.gate.ptr),
                                     q_bytes / sizeof(float), 1.0F, seed ^ 51u);
      FillQ8RowsKernel<<<1024, 256>>>(static_cast<std::uint8_t*>(s.k.ptr),
                                      context_rows, kAttnRowBytes, seed ^ 7u);
      FillQ8RowsKernel<<<1024, 256>>>(static_cast<std::uint8_t*>(s.v.ptr),
                                      context_rows, kAttnRowBytes, seed ^ 99u);
      std::vector<std::uint32_t> h_mask;
      (void)BuildMask(h_mask, shape, mask_words,
                      0x1234567ULL * (i + 1) + shape.start_pos);
      (void)hipMemcpy(s.mask.ptr, h_mask.data(), mask_bytes,
                      hipMemcpyHostToDevice);
    }
    (void)hipDeviceSynchronize();

    const std::size_t out_words = q_bytes / sizeof(std::uint32_t);
    Buffer ref_norm(q_bytes);
    Buffer ref_pert(q_bytes);
    auto launch_set0 = [&](const AttnArm& arm) {
      (void)hipMemsetAsync(sets[0].out.ptr, 0, q_bytes);
      arm.launch(sets[0], shape, mask_words, nullptr);
      (void)hipDeviceSynchronize();
    };
    launch_set0(kAttnArms[0]);
    (void)hipMemcpyAsync(ref_norm.ptr, sets[0].out.ptr, q_bytes,
                         hipMemcpyDeviceToDevice);
    (void)hipDeviceSynchronize();
    std::vector<unsigned long long> diff_norm(kAttnArmCount, 0);
    for (int i = 0; i < kAttnArmCount; ++i) {
      launch_set0(kAttnArms[i]);
      diff_norm[i] = DiffCount(sets[0].out, ref_norm, out_words);
    }

    // Timing: rotate the four buffer sets launch to launch.
    const std::uint32_t swept = shape.union_blocks + 1;
    const std::uint64_t tiles = (swept + 3) / 4;
    const std::uint64_t blocks =
        static_cast<std::uint64_t>(shape.n_tokens / 4) * kWmmaKvHeads;
    const double flops = static_cast<double>(blocks) * tiles * 524288.0;
    const double logical_bytes = static_cast<double>(blocks) * tiles * 8704.0;
    std::printf(
        "\n# shape %s: rows %u start %u union %u (swept %u blocks), mask_words "
        "%u\n",
        shape.name, shape.n_tokens, shape.start_pos, shape.union_blocks,
        shape.union_blocks + 1, mask_words);
    std::printf("# timing: median of %d launches (rotated sets)\n", rounds);
    std::printf(
        "# arm                      ms      mad    spread  TFLOP/s  "
        "GB/s(logical)  vs ctrl\n");
    hipEvent_t ev_start, ev_stop;
    (void)hipEventCreate(&ev_start);
    (void)hipEventCreate(&ev_stop);
    float ctrl_ms = 0.0F;
    for (int ai = 0; ai < kAttnArmCount; ++ai) {
      const AttnArm& arm = kAttnArms[ai];
      for (int w = 0; w < 2; ++w)
        arm.launch(sets[w & 3], shape, mask_words, nullptr);
      (void)hipDeviceSynchronize();
      std::vector<float> samples;
      samples.reserve(static_cast<std::size_t>(rounds));
      for (int r = 0; r < rounds; ++r) {
        (void)hipEventRecord(ev_start, nullptr);
        arm.launch(sets[r & 3], shape, mask_words, nullptr);
        (void)hipEventRecord(ev_stop, nullptr);
        (void)hipEventSynchronize(ev_stop);
        float ms = 0.0F;
        (void)hipEventElapsedTime(&ms, ev_start, ev_stop);
        samples.push_back(ms);
      }
      const float med = Median(samples);
      const float mad = Mad(samples, med);
      const float spread = (med > 0) ? (mad / med * 100.0F) : 0.0F;
      const float pct =
          (ctrl_ms > 0) ? (med - ctrl_ms) / ctrl_ms * 100.0F : 0.0F;
      if (ai == 0)
        ctrl_ms = med;
      std::printf("# %-24s %7.3f %7.3f %6.2f%%  %6.2f   %7.1f        %+.2f%%\n",
                  arm.name, med, mad, spread, flops / (med * 1e9),
                  logical_bytes / (med * 1e6), pct);
    }
    (void)hipEventDestroy(ev_start);
    (void)hipEventDestroy(ev_stop);

    // Perturbation: zeroing the K and V cache must change the output.
    (void)hipMemsetAsync(sets[0].k.ptr, 0, kv_bytes);
    (void)hipMemsetAsync(sets[0].v.ptr, 0, kv_bytes);
    launch_set0(kAttnArms[0]);
    (void)hipMemcpyAsync(ref_pert.ptr, sets[0].out.ptr, q_bytes,
                         hipMemcpyDeviceToDevice);
    (void)hipDeviceSynchronize();
    const unsigned long long moved_ref =
        DiffCount(ref_norm, ref_pert, out_words);
    std::printf("\n# bitwise: normal input and zeroed-K/V input vs control\n");
    std::printf(
        "# arm                      diff_norm diff_pert moved_words  class\n");
    for (int ai = 0; ai < kAttnArmCount; ++ai) {
      launch_set0(kAttnArms[ai]);
      const unsigned long long d_pert =
          DiffCount(sets[0].out, ref_pert, out_words);
      const unsigned long long moved =
          DiffCount(sets[0].out, ref_norm, out_words);
      const bool exact = diff_norm[ai] == 0 && d_pert == 0;
      const bool live = moved > 0;
      std::printf("# %-24s %9llu %9llu %10llu  %s\n", kAttnArms[ai].name,
                  diff_norm[ai], d_pert, moved,
                  exact && live ? "A exact" : (exact ? "VACUOUS" : "DIFFERS"));
      if (!exact || !live)
        ++failures;
    }
    std::printf("# non-vacuity reference moved words: %llu\n", moved_ref);
  }
  if (failures != 0)
    std::exit(1);
}

// ---- indexer scoring bench -------------------------------------------------

constexpr std::uint32_t kScoreHeads = kSelectHeads;
constexpr std::uint32_t kScoreDim = kSelectDim;

template<std::uint32_t kBenchKeys>
void LaunchScore(const ScoreSet& s, const ScoreShape& shape,
                 hipStream_t stream) {
  const dim3 grid((shape.n_tokens + kSelTok - 1) / kSelTok,
                  (shape.grid_blocks + kBenchKeys * kSelChunks - 1) /
                      (kBenchKeys * kSelChunks));
  auto* scores = static_cast<float*>(s.scores.ptr);
  auto* key_max = reinterpret_cast<std::uint32_t*>(
      scores + static_cast<std::size_t>(shape.n_tokens) * shape.max_blocks);
  hipLaunchKernelGGL((SelectScoreWmmaKernelB<kBenchKeys>), grid, dim3(256), 0,
                     stream, static_cast<const float*>(s.q.ptr),
                     static_cast<const __half*>(s.blocks.ptr), scores,
                     shape.n_tokens,
                     static_cast<const std::uint32_t*>(s.start_pos.ptr), 0u, 4u,
                     512u, shape.max_blocks, shape.grid_blocks, key_max);
}

struct ScoreArm {
  const char* name;
  void (*launch)(const ScoreSet&, const ScoreShape&, hipStream_t);
  const void* kernel;
  std::uint32_t keys;
};

const ScoreArm kScoreArms[] = {
    {"kSelKeys 128 (shipped)", LaunchScore<128>,
     reinterpret_cast<const void*>(&SelectScoreWmmaKernelB<128>), 128},
    {"kSelKeys 64", LaunchScore<64>,
     reinterpret_cast<const void*>(&SelectScoreWmmaKernelB<64>), 64},
};

void ScoreBench(int rounds) {
  std::printf("\n### indexer SelectScoreWmmaKernel (kSelKeys arms)\n");
  std::printf("# resources: VGPR LDS scratch waves blk/CU\n");
  for (const ScoreArm& arm : kScoreArms) {
    const Attributes a = Attr(arm.kernel);
    std::printf("# %-24s VGPR %3d LDS %6d scratch %4d waves %2d blk/CU %d\n",
                arm.name, a.vgpr, a.lds, a.scratch, Waves(a.vgpr),
                BlocksPerCu(a));
  }
  int failures = 0;
  const std::size_t kScoreBatch = 8;
  for (const ScoreShape& shape : kScoreShapes) {
    const std::size_t q_words =
        static_cast<std::size_t>(shape.n_tokens) * kScoreHeads * kScoreDim;
    const std::size_t block_halfs =
        static_cast<std::size_t>(shape.max_blocks) * kScoreDim;
    const std::size_t score_words =
        static_cast<std::size_t>(shape.n_tokens) * shape.max_blocks + kScoreDim;
    const std::size_t score_bytes = score_words * sizeof(float);
    std::vector<ScoreSet> sets(4);
    for (int i = 0; i < 4; ++i) {
      ScoreSet& s = sets[i];
      s.q.Alloc(q_words * sizeof(float));
      s.blocks.Alloc(block_halfs * sizeof(__half));
      s.scores.Alloc(score_bytes);
      s.start_pos.Alloc(sizeof(std::uint32_t));
      const std::uint32_t seed =
          0x85ebca6bu * static_cast<std::uint32_t>(i + 1);
      FillFloatsKernel<<<256, 256>>>(static_cast<float*>(s.q.ptr), q_words,
                                     2.0F, seed);
      FillHalfsKernel<<<256, 256>>>(static_cast<__half*>(s.blocks.ptr),
                                    block_halfs, 2.0F, seed ^ 17u);
      (void)hipMemcpy(s.start_pos.ptr, &shape.start_pos, sizeof(std::uint32_t),
                      hipMemcpyHostToDevice);
    }
    (void)hipDeviceSynchronize();

    // Perturb one key element (block 17, dim 5).
    const std::size_t p_idx = static_cast<std::size_t>(17) * kScoreDim + 5;
    std::uint16_t original = 0;
    (void)hipMemcpy(&original, static_cast<__half*>(sets[0].blocks.ptr) + p_idx,
                    sizeof(original), hipMemcpyDeviceToHost);
    const std::uint16_t perturbed = original == 0x3c00u
                                        ? static_cast<std::uint16_t>(0x4000u)
                                        : static_cast<std::uint16_t>(0x3c00u);
    auto set_perturb = [&](bool on) {
      const std::uint16_t v = on ? perturbed : original;
      (void)hipMemcpy(static_cast<__half*>(sets[0].blocks.ptr) + p_idx, &v,
                      sizeof(v), hipMemcpyHostToDevice);
    };
    auto zero_scores = [&]() {
      (void)hipMemsetAsync(sets[0].scores.ptr, 0, score_bytes);
    };
    Buffer ref_norm(score_bytes);
    Buffer ref_pert(score_bytes);
    auto run = [&](const ScoreArm& arm, Buffer& dst, bool pert) {
      set_perturb(pert);
      zero_scores();
      arm.launch(sets[0], shape, nullptr);
      (void)hipDeviceSynchronize();
      (void)hipMemcpyAsync(dst.ptr, sets[0].scores.ptr, score_bytes,
                           hipMemcpyDeviceToDevice);
      (void)hipDeviceSynchronize();
    };
    run(kScoreArms[0], ref_norm, false);
    run(kScoreArms[0], ref_pert, true);
    const unsigned long long moved_ref =
        DiffCount(ref_norm, ref_pert, score_words);
    std::printf(
        "\n# shape %s: n_tokens %u start %u max_blocks %u grid_blocks %u\n",
        shape.name, shape.n_tokens, shape.start_pos, shape.max_blocks,
        shape.grid_blocks);
    std::printf(
        "# arm                      grid        diff_norm diff_pert "
        "moved_words  class\n");
    for (const ScoreArm& arm : kScoreArms) {
      const std::uint32_t gx = (shape.n_tokens + kSelTok - 1) / kSelTok;
      const std::uint32_t gy = (shape.grid_blocks + arm.keys * kSelChunks - 1) /
                               (arm.keys * kSelChunks);
      set_perturb(false);
      zero_scores();
      arm.launch(sets[0], shape, nullptr);
      (void)hipDeviceSynchronize();
      const unsigned long long d_norm =
          DiffCount(sets[0].scores, ref_norm, score_words);
      set_perturb(true);
      zero_scores();
      arm.launch(sets[0], shape, nullptr);
      (void)hipDeviceSynchronize();
      const unsigned long long d_pert =
          DiffCount(sets[0].scores, ref_pert, score_words);
      const unsigned long long moved =
          DiffCount(sets[0].scores, ref_norm, score_words);
      set_perturb(false);
      const bool exact = d_norm == 0 && d_pert == 0;
      const bool live = moved > 0;
      char grid_text[32];
      std::snprintf(grid_text, sizeof(grid_text), "%ux%u", gx, gy);
      std::printf("# %-24s %-10s %9llu %9llu %10llu  %s\n", arm.name, grid_text,
                  d_norm, d_pert, moved,
                  exact && live ? "A exact" : (exact ? "VACUOUS" : "DIFFERS"));
      if (!exact || !live)
        ++failures;
    }
    std::printf("# non-vacuity reference moved words: %llu\n", moved_ref);

    const double flops =
        static_cast<double>(shape.n_tokens) * shape.grid_blocks * 1024.0;
    std::printf(
        "# timing: median of %d batches x %zu launches (rotated sets)\n",
        rounds, kScoreBatch);
    std::printf(
        "# arm                      us/launch   mad    spread  TFLOP/s\n");
    hipEvent_t ev_start, ev_stop;
    (void)hipEventCreate(&ev_start);
    (void)hipEventCreate(&ev_stop);
    std::vector<float> ctrl_us;
    for (const ScoreArm& arm : kScoreArms) {
      for (int w = 0; w < 4; ++w)
        arm.launch(sets[w & 3], shape, nullptr);
      (void)hipDeviceSynchronize();
      std::vector<float> samples;
      samples.reserve(static_cast<std::size_t>(rounds));
      for (int r = 0; r < rounds; ++r) {
        (void)hipEventRecord(ev_start, nullptr);
        for (std::size_t b = 0; b < kScoreBatch; ++b)
          arm.launch(sets[(r + static_cast<int>(b)) & 3], shape, nullptr);
        (void)hipEventRecord(ev_stop, nullptr);
        (void)hipEventSynchronize(ev_stop);
        float ms = 0.0F;
        (void)hipEventElapsedTime(&ms, ev_start, ev_stop);
        samples.push_back(ms * 1000.0F / static_cast<float>(kScoreBatch));
      }
      const float med = Median(samples);
      const float mad = Mad(samples, med);
      const float spread = (med > 0) ? (mad / med * 100.0F) : 0.0F;
      if (ctrl_us.empty())
        ctrl_us.push_back(med);
      const float pct = ctrl_us.empty() || ctrl_us[0] == 0
                            ? 0.0F
                            : (med - ctrl_us[0]) / ctrl_us[0] * 100.0F;
      std::printf("# %-24s %8.2f %7.2f %6.2f%%  %6.2f\n", arm.name, med, mad,
                  spread, flops / (med * 1e6));
      if (&arm != &kScoreArms[0])
        std::printf("#   vs control: %+.2f %%\n", pct);
    }
    (void)hipEventDestroy(ev_start);
    (void)hipEventDestroy(ev_stop);
  }
  if (failures != 0)
    std::exit(1);
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

int main(int argc, char** argv) {
  const int attn_rounds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int score_rounds = argc > 2 ? std::atoi(argv[2]) : 12;
  gufo::models::qwen4exp::rocm::AttentionBench(attn_rounds);
  gufo::models::qwen4exp::rocm::ScoreBench(score_rounds);
  std::printf("\n# done\n");
  return 0;
}

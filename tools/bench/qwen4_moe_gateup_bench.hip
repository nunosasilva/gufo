// Routed gate/up expert-window sweep for Qwen4-35B-A3B (`MoeBatch`).
//
// The engine sends every verification pass wider than eight rows to
// `mul_mat_vec_moe_batch_wave32_split`, which groups the batch's tokens by
// expert and holds one expert's gate/up rows in registers for up to
// MMVQ_MAX_BATCH_SIZE = 8 of them (`moe_wave32.hip.cpp:157`; the group builder
// emits one window per 8 tokens of an expert, `mmvq.hip.cpp:700,706`). An
// expert used by nine tokens therefore emits an 8-token window and a 1-token
// remainder, the remainder takes the `count == 1` route to the single-token
// kernel, and that expert's gate+up rows are read twice.
//
// At c=8 users the pass measures 8.75 rank slots per touched expert
// (`~/.cache/gufo-perf/q1/REPORT.md` §2), 1.27x the union floor: 41.10 MB per
// layer call against 32.56 for Q4_K and 50.70 against 39.79 for Q5_K, i.e.
// +361 MB and ~2.4 ms of a 78.8 ms pass. That is a *bytes* argument. This
// bench asks the time question:
//
//   does an expert's 9th..16th rank cost a second full weight read, and how
//   many ms per pass does that add?
//
// Three measurements answer it, at the real geometry (hidden 2048, expert_ff
// 512, 256 experts, 8 used, both of the formats the model stores: Q4_K on
// layers 0-23, Q5_K on 24-39):
//
//   A. equal union, varying straddle -- 24 experts, 8 / 9 / 12 / 16 / 18 ranks
//      each, so the union a pass must read is identical and only the number of
//      windows changes. If the 9th rank costs a full read, ms(9)/ms(8) ~= 2.
//   B. equal slot budget, varying concentration -- 224 slots spread over
//      224/56/28/24/18/14/12/16/16 experts (1, 4, 8, 9, 12, 16, 18, 24, 32
//      ranks each): the shipped window's cost as the same batch becomes more
//      or less concentrated.
//   C. the pass's own cohort -- 28 tokens x 8 experts whose rank-per-expert
//      histogram reproduces the traced amplification exactly (28 experts,
//      224 slots, 35 windows = 1.25x, against the tracer's 1.262x), run
//      through the shipped 8-token window and through candidate 12/16/24/32
//      windows. Same experts, same tokens, same bytes of union; only the
//      number of windows differs. The deltas are what a production change
//      would collect, in ms per layer call and per pass.
//
// The kernels below are the production bodies (`moe_wave32.hip.cpp`) with the
// window as a template parameter and nothing else changed, so the shipped
// 8-token instantiation is the kernel the engine launches. Pass D compares the
// wide windows against the shipped one bit for bit: a window is bit-exact by
// construction, because a token's accumulation order depends only on `lane`
// and `kb`, never on how many tokens share its group -- a mismatch therefore
// means a grouping bug, not a rounding change.
//
// Discipline borrowed from `qwen4_head_q6k_bench.hip`: the whole 256-expert
// pair is allocated (302 MB Q4_K, 369 MB Q5_K, both far past the 32 MiB MALL),
// and every cell rotates over four copies of its cohort whose expert ids are
// shifted, so a cell's working set is 4x its own bytes and nothing is measured
// out of cache. Weights are `hipMalloc` device memory, which is what the
// engine's WeightUpload produces for this model.
//
// Registers, spills and VGPR-limited waves come from
// -Rpass-analysis=kernel-resource-usage in the build log (see .res.txt).
//
//   tools/bench/build.sh qwen4_moe_gateup_bench
//   /tmp/qwen4_moe_gateup_bench [rounds] [iters]

#include "src/families/qwen/qwen4exp_mmq/qwen4exp_mmq_prelude.h"

namespace qwen4exp_mmq {
#include "src/families/qwen/qwen4exp_mmq/mmvq.hpp"
#include "src/families/qwen/qwen4exp_mmq/vecdotq.hpp"

// ---------------------------------------------------------------------------
// Group storage. `GroupW<8>` is byte-compatible with the production
// `MoeBatchGroup` (two ints, then MMVQ_MAX_BATCH_SIZE token ids and masks);
// a wider window only widens the two arrays.
// ---------------------------------------------------------------------------
template<int window>
struct GroupW {
  int expert;
  int anchor;
  int token[window];
  uint32_t slots[window];
};

// The production helper of the Q4_K single-token kernel, verbatim.
static __device__ __forceinline__ void load_q8_pair(
    const block_q8_1* __restrict__ bq8_1, int iqs, int u[4], float d8[2],
    int dot2[2]) {
  const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
#pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
    d8[i] = __low2float(bq8i->ds);
    const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
    u[2 * i + 0] = q8[0];
    u[2 * i + 1] = q8[4];
    dot2[i] = ggml_hip_dp4a(0x01010101, u[2 * i + 1],
                            ggml_hip_dp4a(0x01010101, u[2 * i + 0], 0));
  }
}

// Q4_K accumulation of one weight block against preloaded q8_1 quants
// (`dot_q4k_frag_preloaded`, verbatim).
static __device__ __forceinline__ float dot_q4k_frag_preloaded(
    const Q4MoeFragment& frag, const int u[4], const float d8[2],
    const int dot2[2]) {
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(frag.aux);
  const uint8_t* m = sc + 2;
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (frag.v[0] >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (frag.v[1] >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 =
        ggml_hip_dp4a(v1i, u[2 * i + 1], ggml_hip_dp4a(v0i, u[2 * i + 0], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2[i] * m[i]);
  }
  const float2 dm4f = __half22float2(frag.dm);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// `dot_q4k_preloaded` (the single-token kernel's per-row decode), verbatim.
static __device__ __forceinline__ float dot_q4k_preloaded(
    const void* __restrict__ vbq, int kbx, int iqs, const int u[4],
    const float d8[2], const int dot2[2]) {
  const block_q4_K* bq4_K = static_cast<const block_q4_K*>(vbq) + kbx;
  const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
  const int* q4 = reinterpret_cast<const int*>(bq4_K->qs + 16 * bq8_offset +
                                               4 * ((iqs / 2) % 4));
  const int v0 = q4[0];
  const int v1 = q4[4];
  uint16_t aux[2];
  q4_K_scale_pair(bq4_K, bq8_offset / 2, aux);
  const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
  const uint8_t* m = sc + 2;
  float sumf_d = 0.0f;
  float sumf_m = 0.0f;
#pragma unroll
  for (int i = 0; i < QR4_K; ++i) {
    const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
    const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
    const int dot1 =
        ggml_hip_dp4a(v1i, u[2 * i + 1], ggml_hip_dp4a(v0i, u[2 * i + 0], 0));
    sumf_d += d8[i] * (dot1 * sc[i]);
    sumf_m += d8[i] * (dot2[i] * m[i]);
  }
  const float2 dm4f = __half22float2(bq4_K->dm);
  return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

// ---------------------------------------------------------------------------
// The group builder (`group_moe_batch_split`, mmvq.hip.cpp:671-723) with the
// window as a parameter instead of MMVQ_MAX_BATCH_SIZE. Emits one multi-token
// group per `window` tokens of an expert, and routes a one-token group to the
// single-token list.
// ---------------------------------------------------------------------------
template<int window>
static __global__ void build_groups(const int32_t* ids, int32_t* storage,
                                    int tokens, int experts_used) {
  const int anchor = blockIdx.x * blockDim.x + threadIdx.x;
  if (anchor >= tokens * experts_used)
    return;
  const int expert = ids[anchor];
  const int first = anchor / experts_used;
  auto* multi_groups = reinterpret_cast<GroupW<window>*>(storage + 2);
  auto* single_groups = multi_groups + tokens * experts_used;
  if (expert < 0) {
    auto& group = multi_groups[atomicAdd(storage, 1)];
    group.expert = -2;
    group.anchor = anchor;
    return;
  }
  for (int j = 0; j < anchor % experts_used; ++j)
    if (ids[first * experts_used + j] == expert)
      return;
  int before = 0;
  for (int t = 0; t < first; ++t) {
    bool found = false;
    for (int j = 0; j < experts_used; ++j)
      found |= ids[t * experts_used + j] == expert;
    before += found;
  }
  if (before % window != 0)
    return;
  GroupW<window> g;
  g.expert = expert;
  g.anchor = anchor;
  int count = 0;
  for (int t = first; t < tokens && count < window; ++t) {
    uint32_t mask = 0;
    for (int j = 0; j < experts_used; ++j)
      if (ids[t * experts_used + j] == expert)
        mask |= uint32_t{1} << j;
    if (mask) {
      g.token[count] = t;
      g.slots[count++] = mask;
    }
  }
  if (count == 1) {
    auto& group = single_groups[atomicAdd(storage + 1, 1)];
    group.expert = expert;
    group.anchor = anchor;
    group.token[0] = g.token[0];
    group.slots[0] = g.slots[0];
    return;
  }
  for (int i = count; i < window; ++i) {
    g.token[i] = 0;
    g.slots[i] = 0;
  }
  multi_groups[atomicAdd(storage, 1)] = g;
}

// ---------------------------------------------------------------------------
// `mul_mat_vec_moe_batch_split_multi_w32` (Q4_K), verbatim except for the
// window parameter. One block per output row; walks the group list with the
// grid's y stride.
// ---------------------------------------------------------------------------
template<int window>
__launch_bounds__(32) static __global__
    void multi_q4k(const void* __restrict__ gate, const void* __restrict__ up,
                   const block_q8_1* __restrict__ input,
                   const int32_t* __restrict__ storage,
                   float* __restrict__ output, int k, int rows,
                   int experts_used, int input_stride) {
  const int count = storage[0];
  if (blockIdx.y >= count)
    return;
  const auto* groups = reinterpret_cast<const GroupW<window>*>(storage + 2);
  constexpr int qk = QK_K;
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    const auto& group = groups[anchor];
    const int expert = group.expert;
    if (expert < 0) {
      if (expert == -2 && lane == 0)
        output[group.anchor * rows + row] = 0.0f;
      continue;
    }
    int tok[window];
    uint32_t slots[window];
    int ntok = 0;
#pragma unroll
    for (int t = 0; t < window; ++t) {
      tok[t] = group.token[t];
      slots[t] = group.slots[t];
      if (slots[t] != 0)
        ++ntok;
    }
    float sum_g[window] = {};
    float sum_u[window] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const int blk = (expert * rows + row) * blocks_per_row + kb;
      const Q4MoeFragment wg(gate, blk, kqs);
      const Q4MoeFragment wu(up, blk, kqs);
#pragma unroll
      for (int t = 0; t < window; ++t) {
        if (t >= ntok)
          break;
        int u[4];
        float d8[2];
        int dot2[2];
        load_q8_pair(input + tok[t] * input_stride + kb * (qk / QK8_1), kqs, u,
                     d8, dot2);
        sum_g[t] += dot_q4k_frag_preloaded(wg, u, d8, dot2);
        sum_u[t] += dot_q4k_frag_preloaded(wu, u, d8, dot2);
      }
    }
#pragma unroll
    for (int t = 0; t < window; ++t) {
      if (t >= ntok)
        break;
      const float rg = warp_reduce_sum<32>(sum_g[t]);
      const float ru = warp_reduce_sum<32>(sum_u[t]);
      if (lane == 0) {
        const float g = isfinite(rg) ? rg : 0.0f;
        const float u = isfinite(ru) ? ru : 0.0f;
        const float val = (g * (1.0f / (1.0f + __expf(-g)))) * u;
        uint32_t bits = slots[t];
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(tok[t] * experts_used + slot) * rows + row] = val;
          bits &= bits - 1;
        }
      }
    }
  }
}

// `mul_mat_vec_moe_batch_split_single_w32` (Q4_K), verbatim except for the
// group layout: four output rows per block, one token per group.
template<int window>
__launch_bounds__(32) static __global__
    void single_q4k(const void* __restrict__ gate, const void* __restrict__ up,
                    const block_q8_1* __restrict__ input,
                    const int32_t* __restrict__ storage,
                    float* __restrict__ output, int k, int rows, int n_tokens,
                    int experts_used, int input_stride) {
  const int count = storage[1];
  if (blockIdx.y >= count)
    return;
  const auto* multi_groups =
      reinterpret_cast<const GroupW<window>*>(storage + 2);
  const auto* groups = multi_groups + n_tokens * experts_used;
  constexpr int qk = QK_K;
  constexpr int qi = QI4_K;
  constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * 4;
  const int r0 = row0;
  const int r1 = min(row0 + 1, rows - 1);
  const int r2 = min(row0 + 2, rows - 1);
  const int r3 = min(row0 + 3, rows - 1);
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    const auto& group = groups[anchor];
    const int expert = group.expert;
    const int token = group.token[0];
    const uint32_t mask = group.slots[0];
    float sum_g0 = 0.0f, sum_u0 = 0.0f;
    float sum_g1 = 0.0f, sum_u1 = 0.0f;
    float sum_g2 = 0.0f, sum_u2 = 0.0f;
    float sum_g3 = 0.0f, sum_u3 = 0.0f;
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const auto* x = input + token * input_stride + kb * (qk / QK8_1);
      int u[4];
      float d8[2];
      int dot2[2];
      load_q8_pair(x, kqs, u, d8, dot2);
      const int b0 = (expert * rows + r0) * blocks_per_row + kb;
      const int b1 = (expert * rows + r1) * blocks_per_row + kb;
      const int b2 = (expert * rows + r2) * blocks_per_row + kb;
      const int b3 = (expert * rows + r3) * blocks_per_row + kb;
      sum_g0 += dot_q4k_preloaded(gate, b0, kqs, u, d8, dot2);
      sum_u0 += dot_q4k_preloaded(up, b0, kqs, u, d8, dot2);
      sum_g1 += dot_q4k_preloaded(gate, b1, kqs, u, d8, dot2);
      sum_u1 += dot_q4k_preloaded(up, b1, kqs, u, d8, dot2);
      sum_g2 += dot_q4k_preloaded(gate, b2, kqs, u, d8, dot2);
      sum_u2 += dot_q4k_preloaded(up, b2, kqs, u, d8, dot2);
      sum_g3 += dot_q4k_preloaded(gate, b3, kqs, u, d8, dot2);
      sum_u3 += dot_q4k_preloaded(up, b3, kqs, u, d8, dot2);
    }
    sum_g0 = warp_reduce_sum<32>(sum_g0);
    sum_u0 = warp_reduce_sum<32>(sum_u0);
    sum_g1 = warp_reduce_sum<32>(sum_g1);
    sum_u1 = warp_reduce_sum<32>(sum_u1);
    sum_g2 = warp_reduce_sum<32>(sum_g2);
    sum_u2 = warp_reduce_sum<32>(sum_u2);
    sum_g3 = warp_reduce_sum<32>(sum_g3);
    sum_u3 = warp_reduce_sum<32>(sum_u3);
    if (lane < 4 && row0 + lane < rows) {
      const float rg = lane == 0   ? sum_g0
                       : lane == 1 ? sum_g1
                       : lane == 2 ? sum_g2
                                   : sum_g3;
      const float ru = lane == 0   ? sum_u0
                       : lane == 1 ? sum_u1
                       : lane == 2 ? sum_u2
                                   : sum_u3;
      const float g = isfinite(rg) ? rg : 0.0f;
      const float u = isfinite(ru) ? ru : 0.0f;
      const float val = (g * (1.0f / (1.0f + __expf(-g)))) * u;
      uint32_t bits = mask;
      while (bits) {
        const int slot = __ffs(static_cast<int>(bits)) - 1;
        output[(token * experts_used + slot) * rows + row0 + lane] = val;
        bits &= bits - 1;
      }
    }
  }
}

// `mul_mat_vec_moe_batch_split_multi_q5k_w32`, verbatim except for the window.
template<int window>
__launch_bounds__(32) static __global__
    void multi_q5k(const void* __restrict__ gate, const void* __restrict__ up,
                   const block_q8_1* __restrict__ input,
                   const int32_t* __restrict__ storage,
                   float* __restrict__ output, int k, int rows,
                   int experts_used, int input_stride) {
  const int count = storage[0];
  if (blockIdx.y >= count)
    return;
  const auto* groups = reinterpret_cast<const GroupW<window>*>(storage + 2);
  constexpr int qk = QK_K;
  constexpr int qi = QI5_K;
  constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row = blockIdx.x;
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    const auto& group = groups[anchor];
    const int expert = group.expert;
    if (expert < 0) {
      if (expert == -2 && lane == 0)
        output[group.anchor * rows + row] = 0.0f;
      continue;
    }
    int tok[window];
    uint32_t slots[window];
    int ntok = 0;
#pragma unroll
    for (int t = 0; t < window; ++t) {
      tok[t] = group.token[t];
      slots[t] = group.slots[t];
      if (slots[t] != 0)
        ++ntok;
    }
    float sum_g[window] = {};
    float sum_u[window] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const int blk = (expert * rows + row) * blocks_per_row + kb;
      const Q5MoeFragment wg(gate, blk, kqs);
      const Q5MoeFragment wu(up, blk, kqs);
#pragma unroll
      for (int t = 0; t < window; ++t) {
        if (t >= ntok)
          break;
        const auto* x = input + tok[t] * input_stride + kb * (qk / QK8_1);
        sum_g[t] = wg.Accumulate(sum_g[t], x, kqs);
        sum_u[t] = wu.Accumulate(sum_u[t], x, kqs);
      }
    }
#pragma unroll
    for (int t = 0; t < window; ++t) {
      if (t >= ntok)
        break;
      const float rg = warp_reduce_sum<32>(sum_g[t]);
      const float ru = warp_reduce_sum<32>(sum_u[t]);
      if (lane == 0) {
        const float g = isfinite(rg) ? rg : 0.0f;
        const float u = isfinite(ru) ? ru : 0.0f;
        const float val = (g * (1.0f / (1.0f + __expf(-g)))) * u;
        uint32_t bits = slots[t];
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(tok[t] * experts_used + slot) * rows + row] = val;
          bits &= bits - 1;
        }
      }
    }
  }
}

// `mul_mat_vec_moe_batch_split_single_q5k_w32`, verbatim except for the group
// layout.
template<int window>
__launch_bounds__(32) static __global__
    void single_q5k(const void* __restrict__ gate, const void* __restrict__ up,
                    const block_q8_1* __restrict__ input,
                    const int32_t* __restrict__ storage,
                    float* __restrict__ output, int k, int rows, int n_tokens,
                    int experts_used, int input_stride) {
  constexpr int kRows = 4;
  const int count = storage[1];
  if (blockIdx.y >= count)
    return;
  const auto* multi_groups =
      reinterpret_cast<const GroupW<window>*>(storage + 2);
  const auto* groups = multi_groups + n_tokens * experts_used;
  constexpr int qk = QK_K;
  constexpr int qi = QI5_K;
  constexpr int vdr = VDR_Q5_K_Q8_1_MMVQ;
  constexpr int blocks_per_iter = vdr * 32 / qi;
  const int lane = threadIdx.x;
  const int row0 = blockIdx.x * kRows;
  const int blocks_per_row = k / qk;
  const int kqs = vdr * (lane % (qi / vdr));
  for (int anchor = blockIdx.y; anchor < count; anchor += gridDim.y) {
    const auto& group = groups[anchor];
    const int expert = group.expert;
    const int token = group.token[0];
    const uint32_t mask = group.slots[0];
    float sum_g[kRows] = {};
    float sum_u[kRows] = {};
    for (int kb = lane / (qi / vdr); kb < blocks_per_row;
         kb += blocks_per_iter) {
      const auto* x = input + token * input_stride + kb * (qk / QK8_1);
#pragma unroll
      for (int r = 0; r < kRows; ++r) {
        const int blk =
            (expert * rows + min(row0 + r, rows - 1)) * blocks_per_row + kb;
        sum_g[r] = Q5MoeFragment(gate, blk, kqs).Accumulate(sum_g[r], x, kqs);
        sum_u[r] = Q5MoeFragment(up, blk, kqs).Accumulate(sum_u[r], x, kqs);
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float rg = warp_reduce_sum<32>(sum_g[r]);
      const float ru = warp_reduce_sum<32>(sum_u[r]);
      if (lane == r && row0 + r < rows) {
        const float g = isfinite(rg) ? rg : 0.0f;
        const float u = isfinite(ru) ? ru : 0.0f;
        const float val = (g * (1.0f / (1.0f + __expf(-g)))) * u;
        uint32_t bits = mask;
        while (bits) {
          const int slot = __ffs(static_cast<int>(bits)) - 1;
          output[(token * experts_used + slot) * rows + row0 + r] = val;
          bits &= bits - 1;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// One layer call: build the group list, then the two split launches
// (`mul_mat_vec_moe_batch_wave32_split`, verbatim grid shapes).
// ---------------------------------------------------------------------------
template<int window>
static void LaunchCall(const void* gate, const void* up,
                       const block_q8_1* input, int32_t* storage,
                       const int32_t* ids, float* output, int k, int rows,
                       int tokens, int experts_used, int input_stride, bool q5k,
                       hipStream_t stream) {
  (void)hipMemsetAsync(storage, 0, 2 * sizeof(int32_t), stream);
  build_groups<window><<<(tokens * experts_used + 127) / 128, 128, 0, stream>>>(
      ids, storage, tokens, experts_used);
  const int total_slots = tokens * experts_used;
  const int multi_y = min(64, max(1, total_slots / 2));
  const int single_y = min(256, total_slots);
  if (q5k) {
    multi_q5k<window><<<dim3(rows, multi_y), 32, 0, stream>>>(
        gate, up, input, storage, output, k, rows, experts_used, input_stride);
    single_q5k<window><<<dim3((rows + 3) / 4, single_y), 32, 0, stream>>>(
        gate, up, input, storage, output, k, rows, tokens, experts_used,
        input_stride);
    return;
  }
  multi_q4k<window><<<dim3(rows, multi_y), 32, 0, stream>>>(
      gate, up, input, storage, output, k, rows, experts_used, input_stride);
  single_q4k<window><<<dim3((rows + 3) / 4, single_y), 32, 0, stream>>>(
      gate, up, input, storage, output, k, rows, tokens, experts_used,
      input_stride);
}

}  // namespace qwen4exp_mmq

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <numeric>
#include <vector>

#define CHECK(expr)                                          \
  do {                                                       \
    const hipError_t status = (expr);                        \
    if (status != hipSuccess) {                              \
      std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, \
                   hipGetErrorString(status));               \
      std::exit(1);                                          \
    }                                                        \
  } while (0)

namespace {

using qwen4exp_mmq::block_q4_K;
using qwen4exp_mmq::block_q5_K;
using qwen4exp_mmq::block_q8_1;
using qwen4exp_mmq::LaunchCall;

// The model's geometry (`ffn_{gate,up}_exps = [2048, 512, 256]`).
constexpr int kK = 2048;    // hidden
constexpr int kRows = 512;  // expert_ff, one output row per block
constexpr int kExperts = 256;
constexpr int kUsed = 8;        // num_experts_used
constexpr int kTokensMax = 64;  // kWideRows, the largest pass the engine sends
constexpr int kBlocksPerRow = kK / 256;
// GGML_PAD(hidden, MATRIX_ROW_PADDING) / QK8_1: the engine's q8_1 row stride.
constexpr int kInputStride = 2048 / 32;
constexpr int kVariants = 4;  // cohort rotations, so MALL cannot hold a cell

constexpr int kQ4BlockBytes = sizeof(block_q4_K);  // 144
constexpr int kQ5BlockBytes = sizeof(block_q5_K);  // 176
constexpr std::int64_t kQ4PairBytes =
    2LL * kRows * kBlocksPerRow * kQ4BlockBytes;  // one expert's gate+up
constexpr std::int64_t kQ5PairBytes =
    2LL * kRows * kBlocksPerRow * kQ5BlockBytes;

// tools/bench/gfx1151_peak.hip measures 240.24 GB/s read on this host. The
// pass's own pair runs at 151 GB/s (i1), so the fraction is what matters.
double CeilingGBs() {
  return 240.24;
}

struct Buffer {
  void* ptr = nullptr;
  std::size_t bytes = 0;
};

Buffer Alloc(std::size_t bytes) {
  Buffer b;
  b.bytes = bytes;
  CHECK(hipMalloc(&b.ptr, bytes));
  return b;
}

void Free(Buffer& b) {
  if (b.ptr != nullptr)
    CHECK(hipFree(b.ptr));
  b.ptr = nullptr;
}

// Random payloads with a power-of-two block scale, so nothing is denormal or
// NaN and the decode cost is the real one.
std::uint32_t g_state = 0x9E3779B9u;
std::uint32_t Next() {
  g_state ^= g_state << 13;
  g_state ^= g_state >> 17;
  g_state ^= g_state << 5;
  return g_state;
}

template<typename Block>
void FillMatrix(void* dst, std::int64_t blocks) {
  auto* words = static_cast<std::uint32_t*>(dst);
  for (std::int64_t i = 0; i < blocks * std::int64_t{sizeof(Block) / 4}; ++i)
    words[i] = Next();
  auto* b = static_cast<Block*>(dst);
  for (std::int64_t i = 0; i < blocks; ++i)
    b[i].dm =
        __floats2half2_rn(0.00390625f * float(1 + (Next() % 4)), 0.001953125f);
}

void FillInput(block_q8_1* x, int tokens) {
  for (int t = 0; t < tokens; ++t)
    for (int b = 0; b < kInputStride; ++b) {
      block_q8_1& blk = x[static_cast<std::size_t>(t) * kInputStride + b];
      for (int i = 0; i < 32; ++i)
        blk.qs[i] = static_cast<std::int8_t>(Next());
      blk.ds = __floats2half2_rn(0.015625f, 0.0f);
    }
}

// A cohort: `tokens` rows, each routed to `kUsed` distinct experts.
struct Cohort {
  int tokens{0};
  std::vector<std::int32_t> ids;  // tokens * kUsed
};

// `counts[e]` is how many rows reach expert e; slots must be a multiple of
// kUsed. Each row takes the kUsed experts with the most remaining rank slots,
// so no row repeats an expert and every expert gets exactly its count.
Cohort MakeCohort(std::vector<int> counts) {
  int slots = 0;
  for (int c : counts)
    slots += c;
  if (slots % kUsed != 0) {
    std::fprintf(stderr, "cohort slots %d not a multiple of %d\n", slots,
                 kUsed);
    std::exit(1);
  }
  Cohort co;
  co.tokens = slots / kUsed;
  co.ids.assign(static_cast<std::size_t>(co.tokens) * kUsed, 0);
  std::vector<int> left = counts;
  std::vector<int> idx(counts.size());
  std::iota(idx.begin(), idx.end(), 0);
  for (int t = 0; t < co.tokens; ++t) {
    std::partial_sort(idx.begin(), idx.begin() + kUsed, idx.end(),
                      [&](int a, int b) { return left[a] > left[b]; });
    for (int j = 0; j < kUsed; ++j) {
      const int e = idx[j];
      if (left[e] <= 0) {
        std::fprintf(stderr, "infeasible cohort\n");
        std::exit(1);
      }
      co.ids[static_cast<std::size_t>(t) * kUsed + j] = e;
      --left[e];
    }
  }
  for (int c : left)
    if (c != 0) {
      std::fprintf(stderr, "cohort leftover %d\n", c);
      std::exit(1);
    }
  return co;
}

// Uniform concentration: `experts` experts with `ranks` rows each.
Cohort EqualRanks(int experts, int ranks) {
  return MakeCohort(std::vector<int>(experts, ranks));
}

// The pass's cohort, from the traced histogram (q1 §2): 28 experts touched by
// 224 slots, 35 windows of eight = 1.25x the union floor, against the
// tracer's 41.10 MB / 32.56 MB = 1.262x. Seven experts straddle, twenty-one
// do not.
Cohort RealisticCohort() {
  std::vector<int> counts = {
      9, 9, 10, 10, 11, 12, 12,        // seven straddlers
      7, 7, 7,  7,  7,  7,  7,  7, 7,  // seventeen at seven
      7, 7, 7,  7,  7,  7,  7,  7,     // ranks, four at eight
      8, 8, 8,  8};                    // (224 slots, 28 experts)
  return MakeCohort(counts);
}

// Expert-id shifted copy: same rank structure, different rows of the matrix.
Cohort Rotate(const Cohort& co, int shift) {
  Cohort out = co;
  for (auto& id : out.ids)
    if (id >= 0)
      id = (id + shift) % kExperts;
  return out;
}

struct Arena {
  Buffer q4_gate, q4_up, q5_gate, q5_up;
  Buffer input, output, storage;
  int32_t* storage_ptr() const { return static_cast<int32_t*>(storage.ptr); }
  const block_q8_1* in_ptr() const {
    return static_cast<const block_q8_1*>(input.ptr);
  }
  float* out_ptr() const { return static_cast<float*>(output.ptr); }
};

struct Cell {
  double ms{0.0};
  int multi{0};
  int single{0};
  double q4{0.0};
  double q5{0.0};
};

// Times a whole layer call, rotating over the cohort's kVariants copies so a
// cell never reads its working set out of the 32 MiB MALL.
template<int window>
Cell TimeCall(const Arena& a, const std::vector<Cohort>& variants, bool q5k,
              int rounds, int iters) {
  const void* gate = q5k ? a.q5_gate.ptr : a.q4_gate.ptr;
  const void* up = q5k ? a.q5_up.ptr : a.q4_up.ptr;
  std::vector<Buffer> ids(kVariants);
  for (int v = 0; v < kVariants; ++v) {
    ids[v] = Alloc(variants[v].ids.size() * sizeof(std::int32_t));
    CHECK(hipMemcpy(ids[v].ptr, variants[v].ids.data(), ids[v].bytes,
                    hipMemcpyHostToDevice));
  }
  const int tokens = variants[0].tokens;
  auto call = [&](int v) {
    LaunchCall<window>(gate, up, a.in_ptr(), a.storage_ptr(),
                       static_cast<const std::int32_t*>(ids[v].ptr),
                       a.out_ptr(), kK, kRows, tokens, kUsed, kInputStride, q5k,
                       nullptr);
  };
  hipEvent_t start, stop;
  CHECK(hipEventCreate(&start));
  CHECK(hipEventCreate(&stop));
  for (int i = 0; i < 3; ++i)
    call(i % kVariants);
  CHECK(hipDeviceSynchronize());
  std::vector<double> round_ms;
  for (int r = 0; r < rounds; ++r) {
    CHECK(hipEventRecord(start, nullptr));
    for (int i = 0; i < iters; ++i)
      call(i % kVariants);
    CHECK(hipEventRecord(stop, nullptr));
    CHECK(hipEventSynchronize(stop));
    float ms = 0.0f;
    CHECK(hipEventElapsedTime(&ms, start, stop));
    round_ms.push_back(ms / iters);
  }
  CHECK(hipEventDestroy(start));
  CHECK(hipEventDestroy(stop));
  CHECK(hipGetLastError());
  std::sort(round_ms.begin(), round_ms.end());
  Cell cell;
  cell.ms = round_ms[round_ms.size() / 2];
  // The group counts come from the device list the builder wrote.
  std::int32_t counters[2] = {0, 0};
  CHECK(hipMemcpy(counters, a.storage.ptr, sizeof(counters),
                  hipMemcpyDeviceToHost));
  cell.multi = counters[0];
  cell.single = counters[1];
  for (auto& b : ids)
    Free(b);
  return cell;
}

double PairBytes(bool q5k) {
  return static_cast<double>(q5k ? kQ5PairBytes : kQ4PairBytes);
}

void PrintHeader() {
  std::printf(
      "| format | ranks | tokens | experts | window | multi / single | MB "
      "read | MB union | ms/call | GB/s read | GB/s union | re-read |\n");
  std::printf(
      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
      "| ---: | ---: | ---: |\n");
}

void PrintCell(const char* ranks, int tokens, int experts, int window, bool q5k,
               const Cell& cell) {
  const int groups = cell.multi + cell.single;
  const double read = groups * PairBytes(q5k) / 1e6;
  const double ideal = experts * PairBytes(q5k) / 1e6;
  std::printf(
      "| %s | %s | %d | %d | %d | %d / %d | %.2f | %.2f | %.4f | %.1f | "
      "%.1f | %.3f |\n",
      q5k ? "Q5_K" : "Q4_K", ranks, tokens, experts, window, cell.multi,
      cell.single, read, ideal, cell.ms, read / cell.ms, ideal / cell.ms,
      read / ideal);
}

// Bit-for-bit: the same cohort through each window against the shipped one.
template<int window>
std::size_t DifferingRows(const Arena& a, const Cohort& co, bool q5k) {
  const void* gate = q5k ? a.q5_gate.ptr : a.q4_gate.ptr;
  const void* up = q5k ? a.q5_up.ptr : a.q4_up.ptr;
  Buffer ids = Alloc(co.ids.size() * sizeof(std::int32_t));
  CHECK(hipMemcpy(ids.ptr, co.ids.data(), ids.bytes, hipMemcpyHostToDevice));
  const std::size_t out_floats = std::size_t{kRows} * co.tokens * kUsed;
  Buffer ref = Alloc(out_floats * sizeof(float));
  Buffer cand = Alloc(out_floats * sizeof(float));
  CHECK(hipMemset(ref.ptr, 0, ref.bytes));
  CHECK(hipMemset(cand.ptr, 0, cand.bytes));
  LaunchCall<8>(gate, up, a.in_ptr(), a.storage_ptr(),
                static_cast<const std::int32_t*>(ids.ptr),
                static_cast<float*>(ref.ptr), kK, kRows, co.tokens, kUsed,
                kInputStride, q5k, nullptr);
  LaunchCall<window>(gate, up, a.in_ptr(), a.storage_ptr(),
                     static_cast<const std::int32_t*>(ids.ptr),
                     static_cast<float*>(cand.ptr), kK, kRows, co.tokens, kUsed,
                     kInputStride, q5k, nullptr);
  CHECK(hipDeviceSynchronize());
  CHECK(hipGetLastError());
  std::vector<float> r(out_floats), c(out_floats);
  CHECK(hipMemcpy(r.data(), ref.ptr, ref.bytes, hipMemcpyDeviceToHost));
  CHECK(hipMemcpy(c.data(), cand.ptr, cand.bytes, hipMemcpyDeviceToHost));
  std::size_t differing = 0;
  for (std::size_t i = 0; i < out_floats; ++i)
    differing += std::memcmp(&r[i], &c[i], sizeof(float)) != 0;
  Free(ids);
  Free(ref);
  Free(cand);
  return differing;
}

}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  const int rounds = argc > 1 ? std::atoi(argv[1]) : 5;
  const int iters = argc > 2 ? std::atoi(argv[2]) : 20;

  int device = 0;
  CHECK(hipGetDevice(&device));
  hipDeviceProp_t props;
  CHECK(hipGetDeviceProperties(&props, device));
  std::printf("device: %s (gfx%s)\n", props.name, props.gcnArchName + 3);

  Arena a;
  a.q4_gate = Alloc(kExperts * kQ4PairBytes / 2);
  a.q4_up = Alloc(kExperts * kQ4PairBytes / 2);
  a.q5_gate = Alloc(kExperts * kQ5PairBytes / 2);
  a.q5_up = Alloc(kExperts * kQ5PairBytes / 2);
  FillMatrix<block_q4_K>(a.q4_gate.ptr, kExperts * kRows * kBlocksPerRow);
  FillMatrix<block_q4_K>(a.q4_up.ptr, kExperts * kRows * kBlocksPerRow);
  FillMatrix<block_q5_K>(a.q5_gate.ptr, kExperts * kRows * kBlocksPerRow);
  FillMatrix<block_q5_K>(a.q5_up.ptr, kExperts * kRows * kBlocksPerRow);
  a.input = Alloc(std::size_t{kTokensMax} * kInputStride * sizeof(block_q8_1));
  {
    std::vector<block_q8_1> host(std::size_t{kTokensMax} * kInputStride);
    FillInput(host.data(), kTokensMax);
    CHECK(hipMemcpy(a.input.ptr, host.data(), host.size() * sizeof(block_q8_1),
                    hipMemcpyHostToDevice));
  }
  a.output = Alloc(std::size_t{kRows} * kTokensMax * kUsed * sizeof(float));
  // Two counters plus both group lists for every slot, at the widest window.
  constexpr int kMaxWindow = 32;
  a.storage = Alloc((2 + 2 * kTokensMax * kUsed * (2 + 2 * kMaxWindow)) *
                    sizeof(std::int32_t));

  std::printf(
      "geometry: k=%d rows=%d experts=%d used=%d, q8_1 stride %d blocks\n", kK,
      kRows, kExperts, kUsed, kInputStride);
  std::printf(
      "one expert's gate+up: %.3f MB Q4_K (144 B/block), %.3f MB Q5_K (176 "
      "B/block)\n",
      kQ4PairBytes / 1e6, kQ5PairBytes / 1e6);
  std::printf(
      "matrix: %.0f MB Q4_K pair, %.0f MB Q5_K pair; ceiling %.2f GB/s; every "
      "cell rotates %d cohorts\n\n",
      kExperts * kQ4PairBytes / 1e6, kExperts * kQ5PairBytes / 1e6,
      CeilingGBs(), kVariants);

  // ---- A/B: equal union, then equal slot budget ---------------------------
  std::printf("A. equal union floor (24 experts), rank count swept\n");
  PrintHeader();
  for (bool q5k : {false, true}) {
    for (int ranks : {1, 4, 8, 9, 12, 16, 18}) {
      Cohort co = EqualRanks(24, ranks);
      std::vector<Cohort> variants;
      for (int v = 0; v < kVariants; ++v)
        variants.push_back(Rotate(co, v * 71));
      char label[16];
      std::snprintf(label, sizeof(label), "%d", ranks);
      PrintCell(label, co.tokens, 24, 8, q5k,
                TimeCall<8>(a, variants, q5k, rounds, iters));
    }
  }

  std::printf("\nB. equal slot budget (224 slots), concentration swept\n");
  PrintHeader();
  struct Shape {
    int experts, ranks;
  };
  const Shape shapes[] = {{224, 1}, {56, 4},  {28, 8},  {24, 9}, {18, 12},
                          {14, 16}, {12, 18}, {16, 24}, {16, 32}};
  for (bool q5k : {false, true}) {
    for (const Shape& s : shapes) {
      Cohort co = EqualRanks(s.experts, s.ranks);
      std::vector<Cohort> variants;
      for (int v = 0; v < kVariants; ++v)
        variants.push_back(Rotate(co, v * 71));
      char label[16];
      std::snprintf(label, sizeof(label), "%d", s.ranks);
      PrintCell(label, co.tokens, s.experts, 8, q5k,
                TimeCall<8>(a, variants, q5k, rounds, iters));
    }
  }

  // ---- C: the pass's own cohort, shipped window against wider ones --------
  std::printf(
      "\nC. the pass's cohort (28 experts, 224 slots, 35 windows of eight = "
      "1.25x), window swept\n");
  PrintHeader();
  Cohort pass_co = RealisticCohort();
  // The straddle-free control at the same union: the same 28 experts and 28
  // tokens, every expert reached exactly eight times.
  Cohort control = EqualRanks(28, 8);
  struct PassCell {
    int window;
    Cell q4, q5;
  };
  std::vector<PassCell> pass;
  {
    std::vector<Cohort> variants;
    for (int v = 0; v < kVariants; ++v)
      variants.push_back(Rotate(pass_co, v * 71));
    auto add = [&](int window, Cell q4, Cell q5) {
      pass.push_back({window, q4, q5});
      PrintCell("8.0", pass_co.tokens, 28, window, false, q4);
      PrintCell("8.0", pass_co.tokens, 28, window, true, q5);
    };
    add(8, TimeCall<8>(a, variants, false, rounds, iters),
        TimeCall<8>(a, variants, true, rounds, iters));
    add(12, TimeCall<12>(a, variants, false, rounds, iters),
        TimeCall<12>(a, variants, true, rounds, iters));
    add(16, TimeCall<16>(a, variants, false, rounds, iters),
        TimeCall<16>(a, variants, true, rounds, iters));
    add(24, TimeCall<24>(a, variants, false, rounds, iters),
        TimeCall<24>(a, variants, true, rounds, iters));
    add(32, TimeCall<32>(a, variants, false, rounds, iters),
        TimeCall<32>(a, variants, true, rounds, iters));
  }
  std::printf(
      "\nwindow | MB read/pass | ms/pass | vs shipped | %% of a 78.8 ms "
      "pass\n");
  std::printf("| ---: | ---: | ---: | ---: | ---: |\n");
  const double shipped_ms = 24 * pass[0].q4.ms + 16 * pass[0].q5.ms;
  for (const PassCell& p : pass) {
    const double calls = 24 * p.q4.ms + 16 * p.q5.ms;
    const double read =
        24 * (p.q4.multi + p.q4.single) * PairBytes(false) / 1e6 +
        16 * (p.q5.multi + p.q5.single) * PairBytes(true) / 1e6;
    std::printf("| %d | %.1f | %.4f | %+.2f %% | %+.2f %% |\n", p.window, read,
                calls, 100.0 * (calls - shipped_ms) / shipped_ms,
                100.0 * (calls - shipped_ms) / 78.8);
  }

  // ---- E: the decisive table, interleaved --------------------------------
  // Single-shot cells above disagree with each other by up to 4 % across the
  // run, which is the same size as the effect being measured. These three
  // cells are therefore re-timed alternately, in both orders, and reported as
  // per-repetition pairs.
  std::printf(
      "\nE. interleaved cells: %d repetitions, each a median of 3 rounds of "
      "12 launches\n",
      7);
  std::printf(
      "| format | cell | windows | MB read | median ms/call | min | max |\n");
  std::printf("| --- | --- | ---: | ---: | ---: | ---: | ---: |\n");
  struct CellSpec {
    const char* label;
    int window;
    const Cohort* co;
  };
  const CellSpec specs[] = {{"mixed w8 (shipped)", 8, &pass_co},
                            {"control w8 (28 x 8)", 8, &control},
                            {"mixed w16", 16, &pass_co}};
  const int kSpecs = 3;
  const int reps = 7;
  std::vector<Cell> median_cell(kSpecs);
  for (bool q5k : {false, true}) {
    std::vector<std::vector<Cell>> got(kSpecs);
    std::vector<std::vector<Cohort>> variants(kSpecs);
    for (int i = 0; i < kSpecs; ++i)
      for (int v = 0; v < kVariants; ++v)
        variants[i].push_back(Rotate(*specs[i].co, v * 71));
    for (int rep = 0; rep < reps; ++rep) {
      for (int k = 0; k < kSpecs; ++k) {
        const int i = (rep % 2 == 0) ? k : kSpecs - 1 - k;
        Cell cell;
        switch (specs[i].window) {
          case 8:
            cell = TimeCall<8>(a, variants[i], q5k, 3, 12);
            break;
          default:
            cell = TimeCall<16>(a, variants[i], q5k, 3, 12);
            break;
        }
        got[i].push_back(cell);
      }
    }
    for (int i = 0; i < kSpecs; ++i) {
      std::vector<double> ms;
      for (const Cell& c : got[i])
        ms.push_back(c.ms);
      std::sort(ms.begin(), ms.end());
      const Cell& best = got[i].front();
      const double med = ms[ms.size() / 2];
      const int windows = best.multi + best.single;
      const double read = windows * PairBytes(q5k) / 1e6;
      std::printf("| %s | %s | %d | %.2f | %.4f | %.4f | %.4f |\n",
                  q5k ? "Q5_K" : "Q4_K", specs[i].label, windows, read, med,
                  ms.front(), ms.back());
      // Keep each format's median for the pass projection below.
      if (!q5k)
        median_cell[i].q4 = med;
      else
        median_cell[i].q5 = med;
    }
    // Paired deltas, repetition by repetition.
    std::printf("\n%s paired deltas (%d adjacent pairs):\n",
                q5k ? "Q5_K" : "Q4_K", reps);
    std::printf(
        "| comparison | pairs (%%) | mean | median |\n| --- | --- | ---: | "
        "---: |\n");
    for (int i = 0; i < kSpecs; ++i) {
      for (int j = 0; j < kSpecs; ++j) {
        if (i == j)
          continue;
        std::vector<double> deltas;
        std::string text;
        for (int rep = 0; rep < reps; ++rep) {
          const double a_ms = got[i][rep].ms, b_ms = got[j][rep].ms;
          const double d = 100.0 * (b_ms - a_ms) / a_ms;
          deltas.push_back(d);
          char buf[24];
          std::snprintf(buf, sizeof(buf), "%+.1f ", d);
          text += buf;
        }
        std::sort(deltas.begin(), deltas.end());
        double sum = 0.0;
        for (double d : deltas)
          sum += d;
        std::printf("| %s -> %s | %s | %+.2f %% | %+.2f %% |\n", specs[i].label,
                    specs[j].label, text.c_str(), sum / deltas.size(),
                    deltas[deltas.size() / 2]);
      }
    }
    std::printf("\n");
  }
  std::printf(
      "E2. pass projection from the interleaved medians (24 Q4_K layers + 16 "
      "Q5_K layers = 40 calls)\n");
  std::printf("| cell | ms/pass | vs shipped | %% of a 78.8 ms pass |\n");
  std::printf("| --- | ---: | ---: | ---: |\n");
  {
    std::vector<double> pass_ms(kSpecs);
    for (int i = 0; i < kSpecs; ++i)
      pass_ms[i] = 24 * median_cell[i].q4 + 16 * median_cell[i].q5;
    for (int i = 0; i < kSpecs; ++i)
      std::printf("| %s | %.3f | %+.2f %% | %+.2f %% |\n", specs[i].label,
                  pass_ms[i], 100.0 * (pass_ms[i] - pass_ms[0]) / pass_ms[0],
                  100.0 * (pass_ms[i] - pass_ms[0]) / 78.8);
  }

  // ---- D: bits ------------------------------------------------------------
  std::printf("\nD. bitwise: every window against the shipped 8-token one\n");
  std::printf("| format | window | differing floats |\n");
  std::printf("| --- | ---: | ---: |\n");
  const std::size_t expected = std::size_t{kRows} * pass_co.tokens * kUsed;
  int failures = 0;
  for (bool q5k : {false, true}) {
    for (int window : {12, 16, 24, 32}) {
      std::size_t differing = 0;
      switch (window) {
        case 12:
          differing = DifferingRows<12>(a, pass_co, q5k);
          break;
        case 16:
          differing = DifferingRows<16>(a, pass_co, q5k);
          break;
        case 24:
          differing = DifferingRows<24>(a, pass_co, q5k);
          break;
        default:
          differing = DifferingRows<32>(a, pass_co, q5k);
          break;
      }
      if (differing != 0)
        ++failures;
      std::printf("| %s | %d | %zu / %zu |\n", q5k ? "Q5_K" : "Q4_K", window,
                  differing, expected);
    }
  }

  Free(a.q4_gate);
  Free(a.q4_up);
  Free(a.q5_gate);
  Free(a.q5_up);
  Free(a.input);
  Free(a.output);
  Free(a.storage);

  std::printf("\n%s\n", failures == 0
                            ? "PASS: every window bit-identical to the "
                              "shipped one"
                            : "FAIL: a window changed a result");
  return failures == 0 ? 0 : 1;
}

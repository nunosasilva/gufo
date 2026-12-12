// Q8_0 K/V row helpers (kv_layout.hpp), shared by the attention kernels.
// A row is [scales][quants]: one fp16 scale per 32 values, then the int8
// values. The writer divides by the scale it stores, so a value reads back as
// exactly `q * d` and requantizing unchanged values is a fixed point. Readers
// produce the same fp16 registers the f16 path loads, so no arithmetic, order
// or reduction changes: `if constexpr (kQ8)` keeps the f16 instruction stream
// the one this engine already ran.
#pragma once

#include <cstdint>

#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {
namespace {

// A row is [scales][quants]: one fp16 scale per 32 values, then the int8
// values. The writer divides by the scale it stores, so a value reads back as
// exactly `q * d` and requantizing unchanged values is a fixed point. Readers
// produce the same fp16 registers the f16 path loads, so no arithmetic, order
// or reduction changes: `if constexpr (kQ8)` keeps the f16 instruction stream
// the one this engine already ran.

__device__ __forceinline__ float KvQ8Scale(const std::uint8_t* row,
                                           std::uint32_t index) {
  return __half2float(reinterpret_cast<const __half*>(row)[index / kKvQ8Group]);
}

__device__ __forceinline__ std::uint8_t* KvQ8Quants(std::uint8_t* row,
                                                    std::uint32_t kv_dim) {
  return row + KvScaleBytes(kv_dim);
}

__device__ __forceinline__ const std::uint8_t* KvQ8Quants(
    const std::uint8_t* row, std::uint32_t kv_dim) {
  return row + KvScaleBytes(kv_dim);
}

/// One value of a Q8_0 row: `q * d`, through a single f16 rounding.
__device__ __forceinline__ float KvQ8Value(const std::uint8_t* row,
                                           std::uint32_t kv_dim,
                                           std::uint32_t index) {
  const __half q =
      __short2half_rn(static_cast<std::int8_t>(KvQ8Quants(row, kv_dim)[index]));
  return __half2float(__hmul(q, __float2half_rn(KvQ8Scale(row, index))));
}

/// The same eight values packed as halves, for the paths that stage a tile
/// into LDS unchanged.
__device__ __forceinline__ uint4 KvQ8Load8Half(const std::uint8_t* row,
                                               std::uint32_t kv_dim,
                                               std::uint32_t offset) {
  const auto* q8 = KvQ8Quants(row, kv_dim) + offset;
  const __half2 d2 = __half2half2(__float2half_rn(KvQ8Scale(row, offset)));
  uint4 out;
  auto* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (std::uint32_t j = 0; j < 4; ++j)
    h2[j] =
        __hmul2(__halves2half2(
                    __short2half_rn(static_cast<std::int8_t>(q8[2 * j])),
                    __short2half_rn(static_cast<std::int8_t>(q8[2 * j + 1]))),
                d2);
  return out;
}

/// Quantizes the 32 values one warp holds (`value` is the calling lane's) and
/// returns its int8 code; `scale` receives the stored f16 scale as a float, so
/// the reader reproduces `q * d` bit for bit. All 32 lanes must be active and
/// hold consecutive values of one block.
__device__ __forceinline__ std::int8_t KvQ8QuantizeLane(float value,
                                                        float* scale) {
  float amax = fabsf(value);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    amax = fmaxf(amax, XorLane(amax, offset));
  // A block with no finite positive magnitude stores zero scale and zero
  // codes, which decode as zero. Tested *before* any clamp: fminf returns the
  // non-NaN operand, so clamping a NaN `amax` first would store a saturated
  // block instead of a zeroed one.
  if (!(amax > 0.0f) || !isfinite(amax)) {
    *scale = 0.0f;
    return 0;
  }
  // The scale lands in an fp16 slot, and the writer divides by that rounded
  // value: a requantize of q * d returns q, so repeated writes converge. The
  // reader multiplies in f16, so 127 * d must stay finite: clamp to
  // kKvQ8MaxScale, or a wide block would store a scale whose product overflows
  // and decode as NaN where the f16 path stays finite. Clamp the quotient, not
  // the rounded scale: above ~8.3e6 the quotient itself is past f16's range, so
  // rounding first would overflow to infinity and zero the whole block. Clamped
  // first, a block that wide saturates at 127 * kKvQ8MaxScale instead.
  const float scaled = fminf(amax / 127.0f, kKvQ8MaxScale);
  const float d = __half2float(__float2half_rn(scaled));
  // Below fp16's subnormal step the scale underflows to zero; codes divided by
  // it would be meaningless, so such a block stores zero as well.
  if (!(d > 0.0f)) {
    *scale = 0.0f;
    return 0;
  }
  *scale = d;
  const float q = roundf(value / d);
  return static_cast<std::int8_t>(fminf(fmaxf(q, -127.0f), 127.0f));
}

/// Writer: one warp's block of values. `value` is the calling lane's value and
/// `offset` the block-aligned value index it belongs to.
__device__ __forceinline__ void KvQ8StoreWarp(float value, std::uint8_t* row,
                                              std::uint32_t kv_dim,
                                              std::uint32_t offset) {
  const std::uint32_t lane = threadIdx.x & 31u;
  float d = 0.0f;
  const std::int8_t q = KvQ8QuantizeLane(value, &d);
  if (lane == 0)
    reinterpret_cast<__half*>(row)[offset / kKvQ8Group] = __float2half_rn(d);
  KvQ8Quants(row, kv_dim)[offset + lane] = static_cast<std::uint8_t>(q);
}

/// Writer: `count` values (whole blocks) from `src` into one row, starting at
/// the block-aligned value `row_offset`. One block per warp per pass.
__device__ __forceinline__ void KvQ8StoreValues(const float* src,
                                                std::uint8_t* row,
                                                std::uint32_t kv_dim,
                                                std::uint32_t row_offset,
                                                std::uint32_t count) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t waves = blockDim.x >> 5u;
  const std::uint32_t blocks = count / kKvQ8Group;
  for (std::uint32_t b = wave; b < blocks; b += waves) {
    float d = 0.0f;
    const std::int8_t q = KvQ8QuantizeLane(src[b * kKvQ8Group + lane], &d);
    if (lane == 0)
      reinterpret_cast<__half*>(row)[row_offset / kKvQ8Group + b] =
          __float2half_rn(d);
    KvQ8Quants(row, kv_dim)[row_offset + (b * kKvQ8Group) + lane] =
        static_cast<std::uint8_t>(q);
  }
}

/// Bytes of one K or V row of `kv_dim` values in a `kQ8` cache.
constexpr std::size_t KvRowBytesOf(std::uint32_t kv_dim, bool kQ8) {
  return KvRowBytes(kv_dim, kQ8 ? KvDtype::kQ8_0 : KvDtype::kF16);
}

}  // namespace
}  // namespace gufo::models::qwen4exp::rocm

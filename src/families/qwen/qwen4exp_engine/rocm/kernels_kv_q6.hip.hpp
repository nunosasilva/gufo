// Q6_0 K/V row helpers (kv_layout.hpp), shared by the attention kernels.
// A row is [scales][low nibbles][high 2-bit plane]: one fp16 scale per 32
// values, then 4 low bits per value packed two per nibble byte (even value in
// the low nibble, odd value in the high nibble), then the two high bits per
// value packed four per byte (value v at bits 2 * (v & 3)). A value is
// `q * d` through a single f16 rounding, with q the sign-extended 6-bit code;
// the writer divides by the stored scale, so requantizing unchanged values is
// a fixed point. Readers produce the same fp16 registers the f16 path loads.
#pragma once

#include <cstdint>
#include <type_traits>

#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels_common.hip.hpp"

namespace gufo::models::qwen4exp::rocm {

/// Calls `fn` with `std::integral_constant<KvDtype, ...>` for the runtime
/// storage selector; false when the selector names no storage.
template<typename Fn>
bool WithKvDtype(int dtype, Fn&& fn) {
  switch (dtype) {
    case static_cast<int>(KvDtype::kF16):
      fn(std::integral_constant<KvDtype, KvDtype::kF16>{});
      return true;
    case static_cast<int>(KvDtype::kQ8_0):
      fn(std::integral_constant<KvDtype, KvDtype::kQ8_0>{});
      return true;
    case static_cast<int>(KvDtype::kQ6_0):
      fn(std::integral_constant<KvDtype, KvDtype::kQ6_0>{});
      return true;
    default:
      return false;
  }
}

inline namespace kv_q6_detail {

__device__ __forceinline__ float KvQ6Scale(const std::uint8_t* row,
                                           std::uint32_t index) {
  return __half2float(reinterpret_cast<const __half*>(row)[index / kKvQ6Group]);
}

__device__ __forceinline__ int KvQ6Signed(std::uint32_t code) {
  return code >= 32u ? static_cast<int>(code) - 64 : static_cast<int>(code);
}

/// One value's 6-bit code from the nibble and high-bit planes.
__device__ __forceinline__ std::uint32_t KvQ6Code(const std::uint8_t* row,
                                                  std::uint32_t kv_dim,
                                                  std::uint32_t index) {
  const std::size_t scales = KvScaleBytes(kv_dim);
  const std::uint32_t low_byte = row[scales + (index >> 1)];
  const std::uint32_t low = (low_byte >> ((index & 1u) * 4u)) & 0xFu;
  const std::uint32_t high_byte = row[scales + kv_dim / 2 + (index >> 2)];
  const std::uint32_t high = (high_byte >> ((index & 3u) * 2u)) & 0x3u;
  return low | (high << 4);
}

/// One value of a Q6_0 row: `q * d`, through a single f16 rounding.
__device__ __forceinline__ float KvQ6Value(const std::uint8_t* row,
                                           std::uint32_t kv_dim,
                                           std::uint32_t index) {
  const __half q = __short2half_rn(
      static_cast<short>(KvQ6Signed(KvQ6Code(row, kv_dim, index))));
  return __half2float(__hmul(q, __float2half_rn(KvQ6Scale(row, index))));
}

/// The same eight values packed as halves, for the paths that stage a tile
/// into LDS unchanged. `offset` is a multiple of 8 within a block (so all
/// eight share one scale), and the row's scale bytes plus the offset keep the
/// nibble load 4-byte aligned and the high-bit load 2-byte aligned at the
/// model's 512-value row (and TP=2's 256-value row).
__device__ __forceinline__ uint4 KvQ6Load8Half(const std::uint8_t* row,
                                               std::uint32_t kv_dim,
                                               std::uint32_t offset) {
  const std::size_t scales = KvScaleBytes(kv_dim);
  const std::uint32_t nib =
      *reinterpret_cast<const std::uint32_t*>(row + scales + (offset >> 1));
  const std::uint32_t hi = *reinterpret_cast<const std::uint16_t*>(
      row + scales + kv_dim / 2 + (offset >> 2));
  const __half2 d2 = __half2half2(__float2half_rn(KvQ6Scale(row, offset)));
  uint4 out;
  auto* h2 = reinterpret_cast<__half2*>(&out);
#pragma unroll
  for (std::uint32_t p = 0; p < 4; ++p) {
    const std::uint32_t c0 =
        ((nib >> (8 * p)) & 0xFu) | (((hi >> (4 * p)) & 0x3u) << 4);
    const std::uint32_t c1 =
        ((nib >> (8 * p + 4)) & 0xFu) | (((hi >> (4 * p + 2)) & 0x3u) << 4);
    h2[p] = __hmul2(
        __halves2half2(__short2half_rn(static_cast<short>(KvQ6Signed(c0))),
                       __short2half_rn(static_cast<short>(KvQ6Signed(c1)))),
        d2);
  }
  return out;
}

/// Quantizes the 32 values one warp holds (`value` is the calling lane's) and
/// returns its 6-bit code; `scale` receives the stored f16 scale as a float,
/// so the reader reproduces `q * d` bit for bit. All 32 lanes must be active
/// and hold consecutive values of one block.
__device__ __forceinline__ std::uint8_t KvQ6QuantizeLane(float value,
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
  // Clamp the quotient before rounding to f16: above ~31 * 65504 the quotient
  // itself overflows f16, and clamping after rounding would zero the block.
  const float scaled = fminf(amax / 31.0f, kKvQ6MaxScale);
  const float d = __half2float(__float2half_rn(scaled));
  // Below fp16's subnormal step the scale underflows to zero; codes divided by
  // it would be meaningless, so such a block stores zero as well.
  if (!(d > 0.0f)) {
    *scale = 0.0f;
    return 0;
  }
  *scale = d;
  const float q = roundf(value / d);
  const int qi = static_cast<int>(fminf(fmaxf(q, -31.0f), 31.0f));
  return static_cast<std::uint8_t>(qi < 0 ? qi + 64 : qi);
}

/// Writer: one warp's block of codes and its scale into one row block.
/// `offset` is the block-aligned value index; all 32 lanes must be active.
__device__ __forceinline__ void KvQ6StoreBlock(std::uint8_t code, float d,
                                               std::uint8_t* row,
                                               std::uint32_t kv_dim,
                                               std::uint32_t offset) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::size_t scales = KvScaleBytes(kv_dim);
  if (lane == 0)
    reinterpret_cast<__half*>(row)[offset / kKvQ6Group] = __float2half_rn(d);
  const std::uint32_t c = code;
  const std::uint32_t partner = XorLane(c, 1);
  if ((lane & 1u) == 0u)
    row[scales + ((offset + lane) >> 1)] =
        static_cast<std::uint8_t>((c & 0xFu) | ((partner & 0xFu) << 4));
  const std::uint32_t hi = c >> 4;
  const std::uint32_t h1 = XorLane(hi, 1);
  const std::uint32_t h2 = XorLane(hi, 2);
  const std::uint32_t h3 = XorLane(h1, 2);
  if ((lane & 3u) == 0u)
    row[scales + kv_dim / 2 + ((offset + lane) >> 2)] =
        static_cast<std::uint8_t>(hi | (h1 << 2) | (h2 << 4) | (h3 << 6));
}

/// Writer: one warp's block of values. `value` is the calling lane's value and
/// `offset` the block-aligned value index it belongs to.
__device__ __forceinline__ void KvQ6StoreWarp(float value, std::uint8_t* row,
                                              std::uint32_t kv_dim,
                                              std::uint32_t offset) {
  float d = 0.0f;
  const std::uint8_t code = KvQ6QuantizeLane(value, &d);
  KvQ6StoreBlock(code, d, row, kv_dim, offset);
}

/// Writer: `count` values (whole blocks) from `src` into one row at the
/// block-aligned destination `row_offset`; `src` is indexed from zero. One
/// block per warp per pass.
__device__ __forceinline__ void KvQ6StoreValues(const float* src,
                                                std::uint8_t* row,
                                                std::uint32_t kv_dim,
                                                std::uint32_t row_offset,
                                                std::uint32_t count) {
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
  const std::uint32_t waves = blockDim.x >> 5u;
  const std::uint32_t blocks = count / kKvQ6Group;
  for (std::uint32_t b = wave; b < blocks; b += waves) {
    float d = 0.0f;
    const std::uint8_t code = KvQ6QuantizeLane(src[b * kKvQ6Group + lane], &d);
    KvQ6StoreBlock(code, d, row, kv_dim, row_offset + b * kKvQ6Group);
  }
}

}  // namespace kv_q6_detail
}  // namespace gufo::models::qwen4exp::rocm

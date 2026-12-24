// Storage of the qwen4exp trunk's persistent K/V rows.
//
// One row is one (layer, token) plane. On a whole model that is the model's
// two KV heads of 256 values: 1,024 B as f16, and the quantized rows share the
// 32-value block family and keep every lane load aligned inside the row:
//
//   Q8_0: [16 fp16 scales][512 int8] = 32 + 512 = 544 B
//   Q6_0: [16 fp16 scales][256 nibble bytes][128 high-bit bytes] = 416 B
//
// A TP=2 rank holds one KV head of 256 values: 512 B f16, 272 B Q8_0 (8
// scales + 256 codes) or 208 B Q6_0 (8 scales + 128 nibble bytes + 64
// high-bit bytes); the row helpers below take that width too.
//
// Q8_0 values are `q * d`, `d = amax / 127` (ggml Q8_0 semantics, q rounded to
// nearest and clamped to -127..127, stored int8). Q6_0 values are `q * d`,
// `d = amax / 31`, q rounded to nearest and clamped to -31..31, stored as the
// 6-bit two's complement code `q & 0x3F` (codes 0..31 decode as 0..+31 and
// codes 33..63 as -31..-1; code 32 would decode as -32 and is never written;
// low four bits in a nibble byte, high two bits in the high-bit plane). In
// both, `d` is the stored fp16 scale; readers dequantize
// into exactly the fp16 registers the f16 path loads, so no attention,
// softmax or reduction order changes: the f16 instruction stream is the one
// this engine already runs. Writers and readers agree bit for bit
// (qwen4exp_kv_storage_test).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::models::qwen4exp {

/// Storage of the trunk's persistent K/V rows. The MTP block's own context
/// rows and the indexer's pooled keys are separate buffers and stay f16.
enum class KvDtype : int {
  kF16 = 0,
  kQ8_0 = 1,
  kQ6_0 = 2,
};

// The values travel: `SnapshotHeader::kv_dtype` and the K/V components'
// `layout_version` are on disk, so the enumerators are pinned.
static_assert(static_cast<int>(KvDtype::kF16) == 0);
static_assert(static_cast<int>(KvDtype::kQ8_0) == 1);
static_assert(static_cast<int>(KvDtype::kQ6_0) == 2);

/// Values per quantization block (ggml Q8_0 and this fork's Q6_0: 32).
inline constexpr std::uint32_t kKvQ8Group = 32;
inline constexpr std::uint32_t kKvQ6Group = 32;
static_assert(kKvQ6Group == kKvQ8Group);
/// Bytes of one block's scale (shared by Q8_0 and Q6_0).
inline constexpr std::size_t kKvQ8ScaleBytes = sizeof(std::uint16_t);
/// Largest scale a Q8_0 block may store. The reader computes `q * d` in f16,
/// so the largest code times the scale must stay inside f16: 127 * 515.5 =
/// 65,468.5, below f16's largest finite value (65,504), and 515.5 is the
/// largest f16 for which that holds (the next one, 516, overflows). The writer
/// clamps the quotient `amax / 127` to this before rounding it, so a block
/// whose largest value is above 127 * 515.5 saturates at +-65,468 rather than
/// overflowing a scale to infinity. A block whose maximum magnitude is not a
/// finite positive number (all zero, NaN or infinite) stores a zero scale and
/// zero codes, and it decodes as zero, never as NaN; a block mixing a NaN with
/// finite values is quantized from the finite values and the NaN lane
/// saturates to the clamp.
inline constexpr float kKvQ8MaxScale = 515.5F;
/// Largest scale a Q6_0 block may store: 31 * 2112 = 65,472 <= 65,504, while
/// the next f16 scale (2,114) gives 31 * 2,114 = 65,534 > 65,504; 2,112 is
/// therefore the largest f16 for which `31 * d` stays finite. As for Q8_0,
/// the writer clamps the quotient `amax / 31` to this before rounding it.
inline constexpr float kKvQ6MaxScale = 2112.0F;
/// Bytes of one Q8_0 block: one fp16 scale plus 32 int8 values.
inline constexpr std::size_t kKvQ8BlockBytes = kKvQ8ScaleBytes + kKvQ8Group;

/// Whether `dtype` names one of the stored layouts. Runtime entry points
/// validate it before sizing state or launching kernels.
[[nodiscard]] constexpr bool KvDtypeValid(KvDtype dtype) noexcept {
  return dtype == KvDtype::kF16 || dtype == KvDtype::kQ8_0 ||
         dtype == KvDtype::kQ6_0;
}

/// Bytes of one K or V row of `kv_dim` values (the two KV heads of one
/// layer). Q6_0 row layout: [kv_dim/32 fp16 scales][kv_dim/2 nibble bytes]
/// [kv_dim/4 high-bit bytes], low nibble = even value, high nibble = odd,
/// high two bits at byte `scales + kv_dim/2 + v/4`, bits 2*(v % 4).
[[nodiscard]] constexpr std::size_t KvRowBytes(std::uint32_t kv_dim,
                                               KvDtype dtype) {
  const std::size_t scales =
      static_cast<std::size_t>(kv_dim / kKvQ8Group) * kKvQ8ScaleBytes;
  if (dtype == KvDtype::kQ8_0)
    return scales + kv_dim;
  if (dtype == KvDtype::kQ6_0)
    return scales + static_cast<std::size_t>(kv_dim) / 2 +
           static_cast<std::size_t>(kv_dim) / 4;
  return static_cast<std::size_t>(kv_dim) * sizeof(std::uint16_t);
}

/// Bytes of the scales the row of `kv_dim` values carries as Q8_0/Q6_0.
[[nodiscard]] constexpr std::size_t KvScaleBytes(std::uint32_t kv_dim) {
  return static_cast<std::size_t>(kv_dim / kKvQ8Group) * kKvQ8ScaleBytes;
}

/// Whether `kv_dim` can be stored quantized (Q8_0 or Q6_0): whole blocks of
/// 32 values.
[[nodiscard]] constexpr bool KvQuantizable(std::uint32_t kv_dim) {
  return kv_dim != 0 && kv_dim % kKvQ8Group == 0;
}

/// Q6_0's 8-value load reads a 4-byte nibble word at
/// `KvScaleBytes(kv_dim) + offset / 2` and rows are 4-byte strided, so both
/// need `kv_dim % 64 == 0` (two 32-value blocks).
[[nodiscard]] constexpr bool KvQ6Aligned(std::uint32_t kv_dim) {
  return kv_dim != 0 && kv_dim % (2 * kKvQ6Group) == 0;
}
static_assert(KvQ6Aligned(256) && KvQ6Aligned(512));

/// Whether this model's attention geometry can be stored quantized (Q8_0 or
/// Q6_0). The row being whole blocks is not enough:
///  - `PrepareAttention` quantizes one head at a time, at `head * head_dim`,
///    with one warp per 32-value block, so a head must itself be whole blocks
///    or two heads would share a block and its scale;
///  - the re-rotation kernel decodes a head into shared memory (256 floats,
///    or 1 KiB);
///  - it runs one block per rotated pair, so the launch has a full warp only
///    when `rotary_dim` is a positive multiple of 64 (below 64 `waves` would
///    be 0, and a non-multiple leaves a partial warp in the last wave).
[[nodiscard]] constexpr bool KvQuantGeometry(std::uint32_t head_dim,
                                             std::uint32_t rotary_dim) {
  return KvQuantizable(head_dim) && head_dim <= 256 &&
         rotary_dim >= 2 * kKvQ8Group && rotary_dim % (2 * kKvQ8Group) == 0;
}

/// Whether `dtype` is a known storage that fits this attention geometry.
/// Callers reject an unknown enum separately when they need to name it.
[[nodiscard]] constexpr bool KvStorageGeometryValid(KvDtype dtype,
                                                    std::uint32_t kv_dim,
                                                    std::uint32_t head_dim,
                                                    std::uint32_t rotary_dim) {
  return KvDtypeValid(dtype) &&
         (dtype == KvDtype::kF16 ||
          (KvQuantizable(kv_dim) && KvQuantGeometry(head_dim, rotary_dim) &&
           (dtype != KvDtype::kQ6_0 || KvQ6Aligned(kv_dim))));
}

[[nodiscard]] inline std::string_view KvDtypeName(KvDtype dtype) {
  if (dtype == KvDtype::kQ8_0)
    return "q8_0";
  if (dtype == KvDtype::kQ6_0)
    return "q6_0";
  return "f16";
}

/// Parses "f16", "q8_0" or "q6_0"; throws std::invalid_argument for anything
/// else.
[[nodiscard]] inline KvDtype ParseKvDtype(std::string_view value) {
  if (value == "f16")
    return KvDtype::kF16;
  if (value == "q8_0")
    return KvDtype::kQ8_0;
  if (value == "q6_0")
    return KvDtype::kQ6_0;
  throw std::invalid_argument("unknown --kv-dtype '" + std::string{value} +
                              "': expected f16, q8_0 or q6_0");
}

/// `layout_version` of the K/V components a storage writes: 1 as f16 (the
/// value every existing continuation carries), 2 as Q8_0, 3 as Q6_0, so a
/// payload never pairs with a session that stores its rows differently.
[[nodiscard]] constexpr std::uint32_t KvLayoutVersion(KvDtype dtype) {
  if (dtype == KvDtype::kQ8_0)
    return 2;
  if (dtype == KvDtype::kQ6_0)
    return 3;
  return 1;
}

}  // namespace gufo::models::qwen4exp

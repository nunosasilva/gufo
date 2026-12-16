// Persistent K/V row layout of an Inkling 2 Mini session.
//
// One row holds the 1,024 values of one (token, plane) — 8 KV heads of 128
// dimensions each — for one layer visit. The target visits store it as fp16
// (`KvDtype::kF16`, 2,048 B), Q8_0 (`KvDtype::kQ8_0`, 1,088 B) or Q6_0
// (`KvDtype::kQ6_0`, 832 B); the DFlash2 drafter's own context rows always
// stay fp16.
//
// A Q8_0 row is a ggml-style 32-value block with one fp16 scale per block,
// but stored as two arrays inside the row instead of 34-byte interleaved
// blocks:
//
//   [ 32 x fp16 scale, 64 B ][ 1,024 x int8 q, 1,024 B ]   1,088 B
//
// value = q[d] * scale[d / 32]. That keeps every access in a kernel aligned:
// a row is 16 B aligned (68 x 16), head h's four scales sit at byte 8 h (8 B
// aligned) and its 128 quants at byte 64 + 128 h (64 B aligned), where the
// interleaved block layout would leave both at 2 B alignment. The block
// boundaries never straddle a row, so a row is encoded and decoded on its own:
// rewriting row p cannot disturb row p - 1 (rollback, cancellation, verifier
// rewrites and dirty tile tails all rely on this).
//
// A Q6_0 row is the same 32-value block family with 6-bit two's-complement
// codes (`d = amax / 31`, codes clamped to -31..31, stored as `q & 0x3F`):
//
//   [ 32 x fp16 scale, 64 B ][ 512 B nibbles ][ 256 B high 2-bit ]   832 B
//
// Byte 64 + d/2 holds value d in its low nibble (even d) or high nibble
// (odd d); high bits are at byte 576 + v/4, bits 2 * (v & 3). Head h's four
// scales sit at byte 8 h, its 128 low nibbles at byte 64 + 64 h and its 128
// high-bit fields at byte 576 + 32 h. A row is still 16 B aligned (52 x 16).
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace gufo::models::inkling2 {

/// Storage of the target visits' persistent K/V rows.
enum class KvDtype : std::uint8_t {
  kF16 = 0,
  kQ8_0 = 1,
  kQ6_0 = 2,
};

// The enumerators are the runtime codes the kernel launchers dispatch on
// (fast.hpp's `kv_dtype`); renumbering would silently retarget them.
static_assert(static_cast<int>(KvDtype::kF16) == 0);
static_assert(static_cast<int>(KvDtype::kQ8_0) == 1);
static_assert(static_cast<int>(KvDtype::kQ6_0) == 2);

/// KV heads x head dimension of one row (the engine's kKV).
inline constexpr std::size_t kKvWidth = 1024;
/// Values per quantized block, ggml Q8_0's QK8_0.
inline constexpr std::size_t kKvQ8Block = 32;
inline constexpr std::size_t kKvQ6Block = 32;
static_assert(kKvQ6Block == kKvQ8Block);
inline constexpr std::size_t kKvQ8Blocks = kKvWidth / kKvQ8Block;  // 32
inline constexpr std::size_t kKvHeads = 8;
inline constexpr std::size_t kKvDim = 128;
inline constexpr std::size_t kKvBlocksPerHead = kKvDim / kKvQ8Block;  // 4

inline constexpr std::size_t kKvF16RowBytes = kKvWidth * sizeof(std::uint16_t);
/// Byte of the first quant inside a Q8_0 row (after the 32 fp16 scales).
inline constexpr std::size_t kKvQ8QuantOffset = kKvQ8Blocks * 2;
inline constexpr std::size_t kKvQ8RowBytes = kKvQ8QuantOffset + kKvWidth;
/// Largest Q8_0 block scale the readers can multiply by 127 in fp16 without
/// overflowing: 127 * 515.5 = 65468.5 <= 65504; the next fp16 scale, 516,
/// overflows (127 * 516 = 65532). Writers clamp the quotient before rounding.
inline constexpr float kKvQ8MaxScale = 515.5F;
/// Byte of the first nibble byte and of the first high-bit byte in a Q6_0
/// row (after the 32 fp16 scales and the low-nibble plane).
inline constexpr std::size_t kKvQ6NibbleOffset = kKvQ8Blocks * 2;  // 64
inline constexpr std::size_t kKvQ6HighOffset =
    kKvQ6NibbleOffset + kKvWidth / 2;  // 576
inline constexpr std::size_t kKvQ6RowBytes =
    kKvQ6HighOffset + kKvWidth / 4;  // 832
/// Largest scale a Q6_0 block may store: 31 * 2112 = 65,472 <= 65,504, while
/// the next f16 scale (2,114) gives 31 * 2,114 = 65,534 > 65,504. The writer
/// clamps the quotient `amax / 31` to this before rounding it.
inline constexpr float kKvQ6MaxScale = 2112.0F;

static_assert(kKvQ8RowBytes == 1088);
static_assert(kKvQ6RowBytes == 832);
static_assert(kKvF16RowBytes == 2048);
static_assert(kKvQ8RowBytes % 16 == 0);
static_assert(kKvQ6RowBytes % 16 == 0);
static_assert(kKvQ8QuantOffset + kKvHeads * kKvDim == kKvQ8RowBytes);
static_assert(kKvQ6NibbleOffset == kKvQ8QuantOffset);
static_assert(kKvQ6HighOffset + kKvHeads * kKvDim / 4 == kKvQ6RowBytes);

/// Bytes of one target K/V row in `dtype`.
[[nodiscard]] constexpr std::size_t KvRowBytes(KvDtype dtype) {
  switch (dtype) {
    case KvDtype::kF16:
      return kKvF16RowBytes;
    case KvDtype::kQ8_0:
      return kKvQ8RowBytes;
    case KvDtype::kQ6_0:
      return kKvQ6RowBytes;
  }
  throw std::invalid_argument("unknown KV dtype");
}

/// The DFlash2 drafter's own context rows always stay f16.
inline constexpr std::size_t kDraftKvRowBytes = kKvF16RowBytes;

/// Byte of head `head`'s first fp16 scale inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadScaleOffset(
    std::size_t head) noexcept {
  return head * kKvBlocksPerHead * 2;
}
/// Byte of head `head`'s first int8 quant inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadQuantOffset(
    std::size_t head) noexcept {
  return kKvQ8QuantOffset + head * kKvDim;
}
/// Byte of head `head`'s first fp16 scale inside a Q6_0 row (same scale
/// layout as Q8_0).
[[nodiscard]] constexpr std::size_t KvQ6HeadScaleOffset(
    std::size_t head) noexcept {
  return head * kKvBlocksPerHead * 2;
}
/// Byte of head `head`'s first nibble byte inside a Q6_0 row (64 B per head).
[[nodiscard]] constexpr std::size_t KvQ6HeadNibbleOffset(
    std::size_t head) noexcept {
  return kKvQ6NibbleOffset + head * kKvDim / 2;
}
/// Byte of head `head`'s first high-bit byte inside a Q6_0 row (32 B per
/// head).
[[nodiscard]] constexpr std::size_t KvQ6HeadHighOffset(
    std::size_t head) noexcept {
  return kKvQ6HighOffset + head * kKvDim / 4;
}

[[nodiscard]] constexpr std::string_view KvDtypeName(KvDtype dtype) {
  switch (dtype) {
    case KvDtype::kF16:
      return "f16";
    case KvDtype::kQ8_0:
      return "q8_0";
    case KvDtype::kQ6_0:
      return "q6_0";
  }
  throw std::invalid_argument("unknown KV dtype");
}

[[nodiscard]] inline KvDtype ParseKvDtype(std::string_view value) {
  if (value == "f16")
    return KvDtype::kF16;
  if (value == "q8_0")
    return KvDtype::kQ8_0;
  if (value == "q6_0")
    return KvDtype::kQ6_0;
  throw std::invalid_argument("KV dtype must be f16, q8_0 or q6_0");
}

/// `layout_version` of the K/V components a storage writes: 1 as f16 (the
/// value every existing continuation carries), 2 as Q8_0, 3 as Q6_0, so a
/// payload never pairs with a session that stores its rows differently.
[[nodiscard]] constexpr std::uint32_t KvLayoutVersion(KvDtype dtype) {
  if (dtype == KvDtype::kQ8_0)
    return 2;
  if (dtype == KvDtype::kQ6_0)
    return 3;
  if (dtype == KvDtype::kF16)
    return 1;
  throw std::invalid_argument("unknown KV dtype");
}

}  // namespace gufo::models::inkling2

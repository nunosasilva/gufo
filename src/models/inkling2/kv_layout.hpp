// Persistent K/V row layout of an Inkling 2 Mini session.
//
// One row holds the 1,024 values of one (token, plane) — 8 KV heads of 128
// dimensions each — for one layer visit. The target visits store it as fp16
// (`KvDtype::kF16`, 2,048 B), as Q8_0 (`KvDtype::kQ8_0`, 1,088 B) or as Q4_0
// (`KvDtype::kQ4_0`, 576 B) — the two planes may differ (`KvStorage`); the
// DFlash2 drafter's own context rows always stay fp16.
//
// A Q8_0 row is ggml's Q8_0 block (32 values + one fp16 scale), stored as two
// arrays inside the row instead of 34-byte interleaved blocks:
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
// A Q4_0 row is the same two-array shape over nibbles instead of int8
// quants:
//
//   [ 32 x fp16 scale, 64 B ][ 512 x nibble, 512 B ]   576 B
//
// value = (q[d] - 8) * scale[d / 32] with q[d] in [0, 15], stored low nibble
// first: byte 64 + n holds values 2 n and 2 n + 1 (low, high). Again a row is
// 16 B aligned (36 x 16), head h's four scales sit at byte 8 h (as Q8_0) and
// its 128 nibbles at byte 64 + 64 h (64 B aligned). The block boundaries
// never straddle a row either (one 16-byte nibble run per 32-value block),
// so a row is encoded and decoded on its own.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace gufo::models::inkling2 {

/// Storage of one of the two planes of a target visit's persistent rows.
enum class KvDtype : std::uint8_t {
  kF16 = 0,
  kQ8_0 = 1,
  kQ4_0 = 2,
};

/// The storage of the target visits' persistent K and V rows. Both planes may
/// differ (`q8_0/q4_0`: Q8_0 keys, Q4_0 values).
struct KvStorage {
  KvDtype k = KvDtype::kF16;
  KvDtype v = KvDtype::kF16;
};

/// KV heads x head dimension of one row (the engine's kKV).
inline constexpr std::size_t kKvWidth = 1024;
/// Values per quantized block, ggml Q8_0's QK8_0.
inline constexpr std::size_t kKvQ8Block = 32;
inline constexpr std::size_t kKvQ8Blocks = kKvWidth / kKvQ8Block;  // 32
inline constexpr std::size_t kKvHeads = 8;
inline constexpr std::size_t kKvDim = 128;
inline constexpr std::size_t kKvBlocksPerHead = kKvDim / kKvQ8Block;  // 4

inline constexpr std::size_t kKvF16RowBytes = kKvWidth * sizeof(std::uint16_t);
/// Byte of the first quant inside a Q8_0 or Q4_0 row (after the 32 fp16
/// scales).
inline constexpr std::size_t kKvQ8QuantOffset = kKvQ8Blocks * 2;
inline constexpr std::size_t kKvQ8RowBytes = kKvQ8QuantOffset + kKvWidth;
inline constexpr std::size_t kKvQ4QuantOffset = kKvQ8QuantOffset;  // 64
inline constexpr std::size_t kKvQ4RowBytes = kKvQ4QuantOffset + kKvWidth / 2;

static_assert(kKvQ8RowBytes == 1088);
static_assert(kKvQ4RowBytes == 576);
static_assert(kKvF16RowBytes == 2048);
static_assert(kKvQ8RowBytes % 16 == 0);
static_assert(kKvQ4RowBytes % 16 == 0);
static_assert(kKvQ8QuantOffset + kKvHeads * kKvDim == kKvQ8RowBytes);
static_assert(kKvQ4QuantOffset + kKvHeads * kKvDim / 2 == kKvQ4RowBytes);

/// Bytes of one target K/V row in `dtype`.
[[nodiscard]] constexpr std::size_t KvRowBytes(KvDtype dtype) noexcept {
  if (dtype == KvDtype::kQ8_0)
    return kKvQ8RowBytes;
  if (dtype == KvDtype::kQ4_0)
    return kKvQ4RowBytes;
  return kKvF16RowBytes;
}

/// The DFlash2 drafter's own context rows always stay f16.
inline constexpr std::size_t kDraftKvRowBytes = kKvF16RowBytes;

/// Byte of head `head`'s first fp16 scale inside a Q8_0 or Q4_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadScaleOffset(
    std::size_t head) noexcept {
  return head * kKvBlocksPerHead * 2;
}
/// Byte of head `head`'s first int8 quant inside a Q8_0 row.
[[nodiscard]] constexpr std::size_t KvQ8HeadQuantOffset(
    std::size_t head) noexcept {
  return kKvQ8QuantOffset + head * kKvDim;
}
/// Byte of head `head`'s first fp16 scale inside a Q4_0 row (identical
/// layout to Q8_0: one scale per 32-value block, 4 per head).
[[nodiscard]] constexpr std::size_t KvQ4HeadScaleOffset(
    std::size_t head) noexcept {
  return KvQ8HeadScaleOffset(head);
}
/// Byte of head `head`'s first nibble inside a Q4_0 row (half as wide).
[[nodiscard]] constexpr std::size_t KvQ4HeadQuantOffset(
    std::size_t head) noexcept {
  return kKvQ4QuantOffset + head * kKvDim / 2;
}

[[nodiscard]] constexpr std::string_view KvDtypeName(KvDtype dtype) noexcept {
  if (dtype == KvDtype::kQ8_0)
    return "q8_0";
  if (dtype == KvDtype::kQ4_0)
    return "q4_0";
  return "f16";
}

/// The `kv_dtype=` token of the cache identity: one spelling per plane pair.
/// The diagonal pairs keep the pre-pair spelling (`f16`, `q8_0`) so cache
/// payloads written before the per-plane refactor stay valid.
[[nodiscard]] inline std::string KvStorageName(KvStorage storage) {
  if (storage.k == storage.v)
    return std::string(KvDtypeName(storage.k));
  return std::string(KvDtypeName(storage.k)) + "/" +
         std::string(KvDtypeName(storage.v));
}

[[nodiscard]] inline KvDtype ParseKvDtype(std::string_view value) {
  if (value.empty() || value == "f16")
    return KvDtype::kF16;
  if (value == "q8_0")
    return KvDtype::kQ8_0;
  if (value == "q4_0")
    return KvDtype::kQ4_0;
  throw std::invalid_argument("KV dtype must be f16, q8_0 or q4_0");
}

/// The pairs the kernels can run, in K/V order: f16/f16, Q8_0/Q8_0,
/// Q4_0/Q4_0 and Q8_0/Q4_0. The predicate is the one place the set is
/// encoded; the parser, the cache-format version and the kernel launchers all
/// consult it.
[[nodiscard]] constexpr bool KvStorageValid(KvStorage storage) noexcept {
  if (storage.k == KvDtype::kF16)
    return storage.v == KvDtype::kF16;
  if (storage.k == KvDtype::kQ8_0)
    return storage.v == KvDtype::kQ8_0 || storage.v == KvDtype::kQ4_0;
  if (storage.k == KvDtype::kQ4_0)
    return storage.v == KvDtype::kQ4_0;
  return false;
}

// The kernels receive a plane's dtype as an int and dispatch on it
// (`DispatchPlanes` in hip/fast.hip), so the enumerators are part of that
// contract: renumbering KvDtype would silently retarget them.
static_assert(static_cast<int>(KvDtype::kF16) == 0);
static_assert(static_cast<int>(KvDtype::kQ8_0) == 1);
static_assert(static_cast<int>(KvDtype::kQ4_0) == 2);

/// `kv` selects the pair, `K/V` order; a bare dtype selects it for both
/// planes. Empty string is fp16.
[[nodiscard]] inline KvStorage ParseKvStorage(std::string_view value) {
  if (value.empty())
    return {KvDtype::kF16, KvDtype::kF16};
  const auto slash = value.find('/');
  if (slash == std::string_view::npos) {
    const auto dtype = ParseKvDtype(value);
    return {dtype, dtype};
  }
  const std::string_view k = value.substr(0, slash);
  const std::string_view v = value.substr(slash + 1);
  const KvStorage storage{ParseKvDtype(k), ParseKvDtype(v)};
  if (!KvStorageValid(storage)) {
    if ((storage.k == KvDtype::kF16) != (storage.v == KvDtype::kF16))
      throw std::invalid_argument(
          "f16 may only pair with f16 (quantized planes in K and V "
          "together)");
    if (storage.k == KvDtype::kQ4_0 && storage.v == KvDtype::kQ8_0)
      throw std::invalid_argument(
          "q4_0 may only be the V plane: K q4_0 with V q8_0 takes the same "
          "1,664 B per row pair as q8_0/q4_0 and quantizes worse than it");
    throw std::invalid_argument("unsupported KV plane pair");
  }
  return storage;
}

/// The `layout_version` the target visits' components carry for a storage
/// pair: the cache's format marker, contiguous and injective across the valid
/// pairs (1 = f16/f16, 2 = q8_0/q8_0, 3 = q4_0/q4_0, 4 = q8_0/q4_0; f16 and
/// Q8_0 keep the numbers the pre-pair-era caches carry, so a payload written
/// before the pair refactor still matches its engine). Throws for a pair the
/// kernels cannot run.
[[nodiscard]] inline std::uint32_t KvStorageVersion(KvStorage storage) {
  if (!KvStorageValid(storage))
    throw std::invalid_argument("unsupported KV plane pair");
  if (storage.k == KvDtype::kF16 && storage.v == KvDtype::kF16)
    return 1;
  if (storage.k == KvDtype::kQ8_0 && storage.v == KvDtype::kQ8_0)
    return 2;
  if (storage.k == KvDtype::kQ4_0 && storage.v == KvDtype::kQ4_0)
    return 3;
  return 4;  // q8_0/q4_0, the only valid pair left
}

}  // namespace gufo::models::inkling2

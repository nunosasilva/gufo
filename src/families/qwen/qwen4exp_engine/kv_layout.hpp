// Storage of the qwen4exp trunk's persistent K/V rows.
//
// One row is one (layer, token) plane: the model's two KV heads of 256 values.
// As f16 that is 1,024 B. As Q8_0 it is 544 B: 16 blocks of one fp16 scale
// plus 32 int8 values each, laid out as two arrays inside the row --
//
//   [16 fp16 scales][512 int8] = 32 + 512 = 544 B
//
// so every lane load of eight consecutive values is one 8-byte read from the
// quant array plus one 2-byte scale read, both aligned. Values are `q * d`,
// `d` the stored fp16 scale (ggml Q8_0 semantics: `d = amax / 127`, `q`
// rounded to nearest and clamped to -127..127).
//
// The readers dequantize into exactly the fp16 registers the f16 path loads,
// so no attention, softmax or reduction order changes: the f16 instruction
// stream is the one this engine already runs. Writers and readers agree bit
// for bit (qwen4exp_kv_storage_test).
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
};

// The values travel: `SnapshotHeader::kv_dtype` and the K/V components'
// `layout_version` are on disk, so the enumerators are pinned.
static_assert(static_cast<int>(KvDtype::kF16) == 0);
static_assert(static_cast<int>(KvDtype::kQ8_0) == 1);

/// Values per quantization block (ggml Q8_0: 32).
inline constexpr std::uint32_t kKvQ8Group = 32;
/// Bytes of one block's scale.
inline constexpr std::size_t kKvQ8ScaleBytes = sizeof(std::uint16_t);
/// Bytes of one block: one fp16 scale plus 32 int8 values.
inline constexpr std::size_t kKvQ8BlockBytes = kKvQ8ScaleBytes + kKvQ8Group;

/// Bytes of one K or V row of `kv_dim` values (the two KV heads of one
/// layer).
[[nodiscard]] constexpr std::size_t KvRowBytes(std::uint32_t kv_dim,
                                               KvDtype dtype) {
  if (dtype == KvDtype::kQ8_0) {
    return static_cast<std::size_t>(kv_dim / kKvQ8Group) * kKvQ8ScaleBytes +
           kv_dim;
  }
  return static_cast<std::size_t>(kv_dim) * sizeof(std::uint16_t);
}

/// Bytes of the scales the row of `kv_dim` values carries as Q8_0.
[[nodiscard]] constexpr std::size_t KvScaleBytes(std::uint32_t kv_dim) {
  return static_cast<std::size_t>(kv_dim / kKvQ8Group) * kKvQ8ScaleBytes;
}

/// Whether `kv_dim` can be stored as Q8_0: whole blocks of 32 values.
[[nodiscard]] constexpr bool KvQ8able(std::uint32_t kv_dim) {
  return kv_dim != 0 && kv_dim % kKvQ8Group == 0;
}

[[nodiscard]] inline std::string_view KvDtypeName(KvDtype dtype) {
  return dtype == KvDtype::kQ8_0 ? "q8_0" : "f16";
}

/// Parses "f16" or "q8_0"; throws std::invalid_argument for anything else.
[[nodiscard]] inline KvDtype ParseKvDtype(std::string_view value) {
  if (value == "f16")
    return KvDtype::kF16;
  if (value == "q8_0")
    return KvDtype::kQ8_0;
  throw std::invalid_argument("unknown --kv-dtype '" + std::string{value} +
                              "': expected f16 or q8_0");
}

/// `layout_version` of the K/V components a storage writes: 1 as f16 (the
/// value every existing continuation carries) and 2 as Q8_0, so a payload
/// never pairs with a session that stores its rows differently.
[[nodiscard]] constexpr std::uint32_t KvLayoutVersion(KvDtype dtype) {
  return dtype == KvDtype::kQ8_0 ? 2 : 1;
}

}  // namespace gufo::models::qwen4exp

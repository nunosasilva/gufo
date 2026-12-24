// GPU test of the qwen4exp trunk's quantized K/V rows (kv_layout.hpp).
//
//   qwen4exp_kv_storage_test [--verbose]
//
// The engine stores one row per (full-attention layer, token): the model's two
// KV heads of 256 values, 1,024 B as f16, 544 B as Q8_0 ([16 fp16
// scales][512 int8]) or 416 B as Q6_0 ([16 fp16 scales][256 nibble bytes][128
// high-bit bytes]). Three things have to hold, and each phase pins one:
//
// 1. Row format. StoreKv quantizes synthetic rows; the row's scales must sit at
//    bytes [0, 32), the codes immediately after them, every block whose values
//    are not all zero must quantize its largest magnitude to the full code,
//    every scale must be finite and non-negative, and a dequantize-then-
//    requantize of the stored values must keep every code and move the scale
//    by at most one f16 ulp, with a second requantize byte-identical (the
//    writer divides by the stored scale, but max_code * d rounds when read
//    back, so the round trip is idempotent after one pass, not a strict fixed
//    point).
//
// 2. Readers dequantize exactly as documented. This phase builds one synthetic
//    cache, encodes it to Q8_0 or Q6_0 rows, and decodes those rows into an f16
//    shadow cache with a host implementation written from kv_layout.hpp's
//    description -- not from the production helpers. The attention kernels
//    over the quantized cache and the f16 kernels over the shadow cache must
//    agree *bit for bit*: same arguments, same logical values, one instruction
//    path. A
//    wrong scale index, head offset, quant stride or dequantize rounding
//    cannot pass. Both reader kernels are covered: `Attention` (decode and
//    narrow batches, dense and block-sparse) and `WmmaCausalAttention`
//    (prefill, masked and dense).
//
// 3. Writers and re-rotations. `PrepareAttention` writes K after RoPE and V
//    from the raw projection; its quantized rows must dequantize to within the
//    quantization bound of the f16 rows the same kernel writes from the same
//    inputs. `RerotateKeys` re-encodes a quantized K cache under a changed YaRN
//    factor: the result must match what re-rotating the f16 cache and
//    re-quantizing it gives, which is also what a session adopting a factor
//    twice converges to.
//
// Needs a HIP device; no model file. A full run takes about a second.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/kernels.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace qfn = gufo::models::qwen4exp;

namespace {

// The full-attention geometry both models share: 24 or 16 query heads (the
// WMMA dispatch knows both) over 2 KV heads of 256, 4-token selection blocks.
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kRatio = 4;
constexpr std::uint32_t kKvWidth = kKvHeads * kDim;  // 512 values per row
constexpr std::size_t kQ8Row = qfn::KvRowBytes(kKvWidth, qfn::KvDtype::kQ8_0);
constexpr std::size_t kQ6Row = qfn::KvRowBytes(kKvWidth, qfn::KvDtype::kQ6_0);
constexpr std::size_t kF16Row = qfn::KvRowBytes(kKvWidth, qfn::KvDtype::kF16);

static_assert(kF16Row == 1024);
static_assert(kQ8Row == 544, "16 scales then 512 codes");
static_assert(kQ6Row == 416, "16 scales then 256 nibbles and 128 high bits");

std::size_t RowBytes(qfn::KvDtype dtype) {
  return qfn::KvRowBytes(kKvWidth, dtype);
}

std::string Name(qfn::KvDtype dtype) {
  return std::string{qfn::KvDtypeName(dtype)};
}

bool g_verbose = false;

void CheckHip(hipError_t error, const char* what) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " +
                             hipGetErrorString(error));
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

template<typename T>
class DeviceBuffer {
public:
  explicit DeviceBuffer(std::size_t count) : count_(count) {
    void* allocation = nullptr;
    CheckHip(hipMalloc(&allocation, count * sizeof(T)), "hipMalloc");
    CheckHip(hipMemset(allocation, 0, count * sizeof(T)), "hipMemset");
    data_ = static_cast<T*>(allocation);
  }
  ~DeviceBuffer() {
    if (data_ != nullptr)
      (void)hipFree(data_);
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  [[nodiscard]] T* get() const noexcept { return data_; }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return count_ * sizeof(T);
  }

private:
  T* data_{nullptr};
  std::size_t count_{0};
};

std::uint32_t NextRandom(std::uint32_t* state) noexcept {
  *state ^= *state << 13;
  *state ^= *state >> 17;
  *state ^= *state << 5;
  return *state;
}

std::vector<float> MakeValues(std::size_t count, std::uint32_t seed,
                              float scale) {
  std::vector<float> values(count);
  for (float& value : values)
    value = scale *
            static_cast<float>(static_cast<int>(NextRandom(&seed) & 0xFFFFU) -
                               32768) /
            32768.0F;
  return values;
}

template<typename T>
void Upload(DeviceBuffer<T>* destination, const std::vector<T>& source) {
  CheckHip(hipMemcpy(destination->get(), source.data(),
                     source.size() * sizeof(T), hipMemcpyHostToDevice),
           "upload");
}

template<typename T>
std::vector<T> Download(const DeviceBuffer<T>& source, std::size_t count) {
  std::vector<T> values(count);
  CheckHip(hipMemcpy(values.data(), source.get(), count * sizeof(T),
                     hipMemcpyDeviceToHost),
           "download");
  return values;
}

/// The signed 6-bit (Q6_0) or int8 (Q8_0) value at `index`, from the row
/// layout alone, for the row-format assertions.
int SignedCode(const std::vector<std::uint8_t>& row, qfn::KvDtype dtype,
               std::uint32_t index) {
  const std::size_t scales = qfn::KvScaleBytes(kKvWidth);
  if (dtype == qfn::KvDtype::kQ8_0)
    return static_cast<std::int8_t>(row[scales + index]);
  const std::uint8_t low_byte = row[scales + (index >> 1)];
  const std::uint32_t low = (low_byte >> ((index & 1U) * 4U)) & 0xFU;
  const std::uint8_t high_byte = row[scales + kKvWidth / 2 + (index >> 2)];
  const std::uint32_t high = (high_byte >> ((index & 3U) * 2U)) & 0x3U;
  const int code = static_cast<int>(low | (high << 4));
  return code >= 32 ? code - 64 : code;
}

/// Decodes one quantized row into f16, from kv_layout.hpp's description only:
/// the scales are the first `512 / 32` fp16 values of the row. Q8_0 follows
/// with 512 int8 codes; Q6_0 follows with 256 nibble bytes (low nibble for
/// even values, high nibble for odd) and 128 high-bit bytes (value v at bits
/// 2 * (v & 3)). A value is `q * d` through one f16 rounding.
std::vector<__half> DecodeRowWidth(const std::vector<std::uint8_t>& row,
                                   qfn::KvDtype dtype, std::uint32_t kv_width) {
  std::vector<__half> out(kv_width);
  const auto* scales = reinterpret_cast<const __half*>(row.data());
  const std::size_t scales_bytes = qfn::KvScaleBytes(kv_width);
  if (dtype == qfn::KvDtype::kQ8_0) {
    const std::uint8_t* codes = row.data() + scales_bytes;
    for (std::uint32_t i = 0; i < kv_width; ++i) {
      out[i] = __float2half_rn(
          static_cast<float>(static_cast<std::int8_t>(codes[i])) *
          __half2float(scales[i / qfn::kKvQ8Group]));
    }
    return out;
  }
  const std::uint8_t* low = row.data() + scales_bytes;
  const std::uint8_t* high = low + kv_width / 2;
  for (std::uint32_t i = 0; i < kv_width; ++i) {
    const std::uint32_t low_nibble = (low[i >> 1] >> ((i & 1U) * 4U)) & 0xFU;
    const std::uint32_t high_bits = (high[i >> 2] >> ((i & 3U) * 2U)) & 0x3U;
    const int code = static_cast<int>(low_nibble | (high_bits << 4));
    const int q = code >= 32 ? code - 64 : code;
    out[i] = __float2half_rn(static_cast<float>(q) *
                             __half2float(scales[i / qfn::kKvQ6Group]));
  }
  return out;
}

std::vector<__half> DecodeRow(const std::vector<std::uint8_t>& row,
                              qfn::KvDtype dtype) {
  return DecodeRowWidth(row, dtype, kKvWidth);
}

std::vector<__half> ToHalfRow(const std::vector<float>& values) {
  std::vector<__half> row(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    row[i] = __float2half_rn(values[i]);
  return row;
}

// ---------------------------------------------------------------------------
// Phase 1: the row format StoreKv writes.
// ---------------------------------------------------------------------------
void RowFormat(qfn::KvDtype dtype) {
  constexpr std::size_t kRows = 8;
  // Rows, by the regime each one's first block exercises:
  constexpr std::size_t kZeroRow = 1;   // an all-zero block: scale 0
  constexpr std::size_t kFullRow = 2;   // an in-range block: |code| reaches max
  constexpr std::size_t kClampRow = 3;  // amax 1e5: the scale clamps
  // amax 1e9: `1e9 / max_code` is past f16's range, so the *quotient* is what
  // the clamp has to catch. Rounding first overflowed the scale to zero and
  // wiped the block; clamped first, this block saturates like kClampRow.
  constexpr std::size_t kWideRow = 5;
  // A non-finite block: the only case that still stores a zero scale.
  constexpr std::size_t kFallbackRow = 4;
  // One value whose stored scale moves by one f16 ulp on the first requantize:
  // max_code * d is not exactly representable in f16 for these scales.
  constexpr std::size_t kRequantRow = 7;
  const bool q8 = dtype == qfn::KvDtype::kQ8_0;
  const int max_code = q8 ? 127 : 31;
  const float max_scale = q8 ? qfn::kKvQ8MaxScale : qfn::kKvQ6MaxScale;
  const std::size_t row_bytes = RowBytes(dtype);
  const std::size_t group = q8 ? qfn::kKvQ8Group : qfn::kKvQ6Group;
  std::vector<float> values = MakeValues(kRows * kKvWidth, 0x9e3779b9U, 3.0F);
  std::fill(values.begin() + kZeroRow * kKvWidth,
            values.begin() + (kZeroRow + 1) * kKvWidth, 0.0F);
  for (std::uint32_t i = 0; i < group; ++i)
    values[kFullRow * kKvWidth + i] = 1000.0F + static_cast<float>(i);
  // Whole rows, so every block of each row is in the same regime.
  std::fill(values.begin() + kClampRow * kKvWidth,
            values.begin() + (kClampRow + 1) * kKvWidth, 1.0e5F);
  std::fill(values.begin() + kWideRow * kKvWidth,
            values.begin() + (kWideRow + 1) * kKvWidth, 1.0e9F);
  // Infinite values have no scale at all: the writer stores a zero scale and
  // zero codes, and the block decodes as zero rather than as NaN.
  std::fill(values.begin() + kFallbackRow * kKvWidth,
            values.begin() + (kFallbackRow + 1) * kKvWidth,
            std::numeric_limits<float>::infinity());
  std::fill(values.begin() + kRequantRow * kKvWidth,
            values.begin() + (kRequantRow + 1) * kKvWidth, 0.0F);
  values[kRequantRow * kKvWidth] = q8 ? 134.9375F : 32.453125F;
  std::vector<std::uint32_t> positions = {0, 1, 2, 3, 4, 5, 6, 7};

  DeviceBuffer<float> src(values.size());
  DeviceBuffer<std::uint32_t> pos(positions.size());
  Upload(&src, values);
  Upload(&pos, positions);
  DeviceBuffer<__half> cache(kRows * row_bytes / 2 + 8);
  q::StoreKv(src.get(), cache.get(), static_cast<std::uint32_t>(kRows),
             kKvWidth, pos.get(), nullptr, static_cast<int>(dtype));
  CheckHip(hipDeviceSynchronize(), "StoreKv");

  std::vector<std::uint8_t> bytes(kRows * row_bytes);
  CheckHip(hipMemcpy(bytes.data(), cache.get(), kRows * row_bytes,
                     hipMemcpyDeviceToHost),
           "download rows");

  double worst = 0.0;
  for (std::size_t r = 0; r < kRows; ++r) {
    std::vector<std::uint8_t> row(bytes.begin() + r * row_bytes,
                                  bytes.begin() + (r + 1) * row_bytes);
    const auto* scales = reinterpret_cast<const __half*>(row.data());
    const std::vector<__half> decoded = DecodeRow(row, dtype);
    for (std::uint32_t b = 0; b < kKvWidth / group; ++b) {
      float amax = 0.0F;
      for (std::uint32_t i = 0; i < group; ++i)
        amax = std::max(amax, std::fabs(values[r * kKvWidth + b * group + i]));
      const float d = __half2float(scales[b]);
      Require(std::isfinite(d) && d >= 0.0F, "a stored scale is not finite");
      if (amax == 0.0F) {
        Require(d == 0.0F, "an all-zero block stored a non-zero scale");
        continue;
      }
      std::int32_t peak = 0;
      for (std::uint32_t i = 0; i < group; ++i)
        peak = std::max(peak, std::abs(SignedCode(row, dtype, b * group + i)));
      // Every decoded value must stay finite and inside f16's range.
      for (std::uint32_t i = 0; i < group; ++i) {
        const float got = __half2float(decoded[b * group + i]);
        Require(std::isfinite(got), "a decoded value is not finite");
        Require(std::fabs(got) <= 65504.0F,
                "a decoded value exceeds f16's range");
      }
      if (r == kFallbackRow) {
        // No scale exists for a non-finite block: the writer stores a zero
        // scale and zero codes, so it decodes as zero. Its codes are not full
        // scale and its values are not within a step of the input -- by design.
        Require(d == 0.0F, "a non-finite block kept a scale");
        Require(peak == 0, "a non-finite block stored codes");
        continue;
      }
      // Every other non-zero block is a block whose largest value quantizes to
      // full scale, which ties d = amax / max_code to a saturated code.
      Require(peak == max_code, "a non-zero block did not reach full scale");
      if (r == kClampRow || r == kWideRow) {
        const float saturated = __half2float(decoded[b * group]);
        Require(saturated > 60000.0F,
                "a clamped block did not saturate against the clamp");
        Require(d == max_scale,
                "a clamped block did not store the clamped scale");
        continue;
      }
      for (std::uint32_t i = 0; i < group; ++i) {
        const float want = values[r * kKvWidth + b * group + i];
        worst = std::max(
            worst, static_cast<double>(
                       std::fabs(__half2float(decoded[b * group + i]) - want)));
        Require(std::fabs(__half2float(decoded[b * group + i]) - want) <=
                    d * 0.5F + 1e-3F,
                "a stored value exceeds half a step of its scale");
      }
    }
    // A dequantize-then-requantize keeps every code and moves each scale by
    // at most one f16 ulp: d = f16(amax / max_code), while a requantize
    // computes f16(f16(max_code * d) / max_code), which need not round back
    // to d. The map is idempotent after one pass, so a second requantize is
    // byte-identical.
    std::vector<float> again(kKvWidth);
    for (std::uint32_t i = 0; i < kKvWidth; ++i)
      again[i] = __half2float(decoded[i]);
    DeviceBuffer<float> resrc(kKvWidth);
    DeviceBuffer<std::uint32_t> repos(1);
    const std::uint32_t zero = 0;
    Upload(&resrc, again);
    CheckHip(hipMemcpy(repos.get(), &zero, sizeof(zero), hipMemcpyHostToDevice),
             "position");
    DeviceBuffer<__half> recache(row_bytes / 2 + 8);
    q::StoreKv(resrc.get(), recache.get(), 1, kKvWidth, repos.get(), nullptr,
               static_cast<int>(dtype));
    CheckHip(hipDeviceSynchronize(), "StoreKv again");
    std::vector<std::uint8_t> requant(row_bytes);
    CheckHip(hipMemcpy(requant.data(), recache.get(), row_bytes,
                       hipMemcpyDeviceToHost),
             "download requantized");
    const auto* requant_scales =
        reinterpret_cast<const __half*>(requant.data());
    bool moved = false;
    for (std::uint32_t b = 0; b < kKvWidth / group; ++b) {
      for (std::uint32_t i = 0; i < group; ++i)
        Require(SignedCode(row, dtype, b * group + i) ==
                    SignedCode(requant, dtype, b * group + i),
                "requantizing a decoded row changed a code");
      std::uint16_t a = 0;
      std::uint16_t c = 0;
      std::memcpy(&a, scales + b, sizeof(a));
      std::memcpy(&c, requant_scales + b, sizeof(c));
      const int ulps = std::abs(static_cast<int>(a) - static_cast<int>(c));
      Require(ulps <= 1,
              "requantizing a decoded row moved the scale more than one ulp");
      if (ulps == 1)
        moved = true;
    }
    if (r == kRequantRow)
      Require(moved, "the requantize probe row did not move its scale");
    std::vector<float> again2(kKvWidth);
    const std::vector<__half> decoded2 = DecodeRow(requant, dtype);
    for (std::uint32_t i = 0; i < kKvWidth; ++i)
      again2[i] = __half2float(decoded2[i]);
    Upload(&resrc, again2);
    CheckHip(hipMemcpy(repos.get(), &zero, sizeof(zero), hipMemcpyHostToDevice),
             "position");
    q::StoreKv(resrc.get(), recache.get(), 1, kKvWidth, repos.get(), nullptr,
               static_cast<int>(dtype));
    CheckHip(hipDeviceSynchronize(), "StoreKv twice requantized");
    std::vector<std::uint8_t> twice(row_bytes);
    CheckHip(hipMemcpy(twice.data(), recache.get(), row_bytes,
                       hipMemcpyDeviceToHost),
             "download twice-requantized");
    Require(std::memcmp(twice.data(), requant.data(), row_bytes) == 0,
            "a second requantize changed the row");
  }
  if (g_verbose)
    std::printf("row format (%s): %zu rows, worst |error| %.6f\n",
                Name(dtype).c_str(), kRows, worst);
}

// ---------------------------------------------------------------------------
// Phase 2a: the per-token reader, with and without a sparse selection.
// ---------------------------------------------------------------------------
void DecodeReader(std::uint32_t heads, qfn::KvDtype dtype) {
  constexpr std::uint32_t kRows = 96;
  const std::uint32_t q_width = heads * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = RowBytes(dtype);
  const std::string name = Name(dtype);
  // K and V come from different generators, so a swap of the two planes (or of
  // their `value ? v_rows : k_rows` selection) cannot pass unnoticed.
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x51ed270bU, 1.5F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0xb5297a4dU, 0.625F);
  // Row 0 of both planes is all zero: a zero scale must decode as zero.
  std::fill(kvals.begin(), kvals.begin() + kKvWidth, 0.0F);
  std::fill(vvals.begin(), vvals.begin() + kKvWidth, 0.0F);

  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> v_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> k_q(kRows * row_bytes / 2 + 8);
  DeviceBuffer<__half> v_q(kRows * row_bytes / 2 + 8);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&pos, positions);
  const auto store = [&](const std::vector<float>& values, __half* f16,
                         __half* quant) {
    DeviceBuffer<float> src(values.size());
    Upload(&src, values);
    q::StoreKv(src.get(), f16, kRows, kKvWidth, pos.get(), nullptr,
               static_cast<int>(qfn::KvDtype::kF16));
    q::StoreKv(src.get(), quant, kRows, kKvWidth, pos.get(), nullptr,
               dtype_int);
  };
  store(kvals, k_f16.get(), k_q.get());
  store(vvals, v_f16.get(), v_q.get());

  // The shadow: the documented decode of the quantized rows, in f16, per
  // plane.
  std::vector<__half> shadow_k(kRows * kKvWidth);
  std::vector<__half> shadow_v(kRows * kKvWidth);
  std::vector<std::uint8_t> quant_bytes(kRows * row_bytes);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(quant_bytes.data(), plane == 0 ? k_q.get() : v_q.get(),
                       quant_bytes.size(), hipMemcpyDeviceToHost),
             "download plane");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(
          quant_bytes.begin() + r * row_bytes,
          quant_bytes.begin() + (r + 1) * row_bytes);
      const auto decoded = DecodeRow(row, dtype);
      std::memcpy(&shadow[std::size_t{r} * kKvWidth], decoded.data(),
                  kKvWidth * sizeof(__half));
    }
  }
  DeviceBuffer<__half> k_shadow(shadow_k.size());
  DeviceBuffer<__half> v_shadow(shadow_v.size());
  Upload(&k_shadow, shadow_k);
  Upload(&v_shadow, shadow_v);

  const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
  std::uint32_t mask_union = 0;
  for (const std::uint32_t block : {0U, 2U, 5U, 7U, 11U, 13U})
    mask_union |= 1U << (block % 32);
  constexpr std::uint32_t kMaxTokens = 3;
  std::vector<std::uint32_t> mask(kMaxTokens * mask_words, 0);
  for (std::uint32_t t = 0; t < kMaxTokens; ++t)
    std::fill_n(mask.begin() + std::ptrdiff_t{t * mask_words}, mask_words,
                mask_union);

  for (const std::uint32_t tokens : {2U, 3U}) {
    // `tokens == 2` dispatches AttentionKernel<2>, the single-row-pair twin;
    // 3 dispatches <4>. Both must read a quantized row the same way.
    DeviceBuffer<std::uint32_t> maskb(mask.size());
    Upload(&maskb, mask);
    std::vector<float> qv =
        MakeValues(std::size_t{tokens} * q_width, 0x2545f491U, 1.0F);
    DeviceBuffer<float> qb(qv.size());
    Upload(&qb, qv);
    std::vector<std::uint32_t> starts(tokens);
    for (std::uint32_t t = 0; t < tokens; ++t)
      starts[t] = 24 + t;
    DeviceBuffer<std::uint32_t> startb(starts.size());
    Upload(&startb, starts);
    std::vector<std::uint32_t> lists(std::size_t{tokens} * (kRows / kRatio), 0);
    std::vector<std::uint32_t> counts(tokens, 0);
    DeviceBuffer<std::uint32_t> listsb(lists.size());
    DeviceBuffer<std::uint32_t> countsb(counts.size());
    for (const std::uint32_t splits : {1U, 2U}) {
      DeviceBuffer<float> partials(
          splits > 1 ? std::size_t{tokens} * heads * splits * (kDim + 2) : 1);
      const auto run = [&](const __half* k, const __half* v, int run_dtype,
                           bool sparse, bool use_lists) {
        DeviceBuffer<float> out(std::size_t{tokens} * q_width);
        q::Attention(qb.get(), k, v, sparse ? maskb.get() : nullptr, mask_words,
                     out.get(), splits > 1 ? partials.get() : nullptr, splits,
                     tokens, startb.get(), heads, kKvHeads, kDim, kRatio,
                     nullptr, use_lists ? listsb.get() : nullptr,
                     use_lists ? countsb.get() : nullptr,
                     use_lists ? kRows / kRatio : 0, sparse ? 0 : kRows, false,
                     nullptr, nullptr, run_dtype);
        CheckHip(hipDeviceSynchronize(), "Attention");
        return Download(out, std::size_t{tokens} * q_width);
      };
      struct Arm {
        const char* what;
        std::vector<float> quant;
        std::vector<float> shadow;
      };
      const std::array<Arm, 3> arms = {{
          {"dense", run(k_q.get(), v_q.get(), dtype_int, false, true),
           run(k_shadow.get(), v_shadow.get(), 0, false, true)},
          {"block-list", run(k_q.get(), v_q.get(), dtype_int, true, true),
           run(k_shadow.get(), v_shadow.get(), 0, true, true)},
          {"raw-mask", run(k_q.get(), v_q.get(), dtype_int, true, false),
           run(k_shadow.get(), v_shadow.get(), 0, true, false)},
      }};
      for (const Arm& arm : arms)
        for (std::size_t i = 0; i < arm.quant.size(); ++i)
          Require(
              std::memcmp(&arm.quant[i], &arm.shadow[i], sizeof(float)) == 0,
              "the " + name + " " + arm.what +
                  " reader disagrees with the documented decode");
      for (std::size_t a = 1; a < arms.size(); ++a) {
        bool differs = false;
        for (std::size_t i = 0; i < arms[0].quant.size(); ++i)
          differs = differs || arms[0].quant[i] != arms[a].quant[i];
        Require(differs,
                std::string{"the "} + arms[a].what + " walk changed nothing");
      }
      if (g_verbose)
        std::printf(
            "%s decode reader: %u heads, %u tokens, %u split(s), dense + "
            "block-list + raw-mask %zu values bit-identical, both masked walks "
            "differ\n",
            name.c_str(), heads, tokens, splits, arms[0].quant.size());
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 2b: the prefill reader (WMMA), masked and dense.
// ---------------------------------------------------------------------------
void PrefillReader(std::uint32_t heads, qfn::KvDtype dtype) {
  constexpr std::uint32_t kRows = 128;
  const std::uint32_t q_width = heads * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = RowBytes(dtype);
  const std::string name = Name(dtype);
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x68e31da4U, 1.25F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x31f2a9c7U, 0.5F);
  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> v_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> k_q(kRows * row_bytes / 2 + 8);
  DeviceBuffer<__half> v_q(kRows * row_bytes / 2 + 8);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&pos, positions);
  for (std::uint32_t plane = 0; plane < 2; ++plane) {
    DeviceBuffer<float> src(kRows * kKvWidth);
    Upload(&src, plane == 0 ? kvals : vvals);
    q::StoreKv(src.get(), plane == 0 ? k_f16.get() : v_f16.get(), kRows,
               kKvWidth, pos.get(), nullptr, 0);
    q::StoreKv(src.get(), plane == 0 ? k_q.get() : v_q.get(), kRows, kKvWidth,
               pos.get(), nullptr, dtype_int);
  }
  std::vector<std::uint8_t> quant_bytes(kRows * row_bytes);
  std::vector<__half> shadow_k(kRows * kKvWidth), shadow_v(kRows * kKvWidth);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(quant_bytes.data(), plane == 0 ? k_q.get() : v_q.get(),
                       quant_bytes.size(), hipMemcpyDeviceToHost),
             "download");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(
          quant_bytes.begin() + r * row_bytes,
          quant_bytes.begin() + (r + 1) * row_bytes);
      const auto decoded = DecodeRow(row, dtype);
      std::memcpy(&shadow[std::size_t{r} * kKvWidth], decoded.data(),
                  kKvWidth * sizeof(__half));
    }
  }
  DeviceBuffer<__half> k_shadow(shadow_k.size());
  DeviceBuffer<__half> v_shadow(shadow_v.size());
  Upload(&k_shadow, shadow_k);
  Upload(&v_shadow, shadow_v);

  constexpr std::uint32_t kTokens = 20;
  std::vector<float> qv =
      MakeValues(std::size_t{kTokens} * q_width, 0x7f4a7c15U, 1.0F);
  std::vector<float> gates(qv.size());
  for (std::size_t i = 0; i < gates.size(); ++i)
    gates[i] = 0.5F + 0.25F * std::sin(static_cast<float>(i));
  DeviceBuffer<float> qb(qv.size());
  DeviceBuffer<float> gb(gates.size());
  Upload(&qb, qv);
  Upload(&gb, gates);
  const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
  std::vector<std::uint32_t> mask(std::size_t{kTokens} * mask_words, 0);
  for (std::uint32_t t = 0; t < kTokens; ++t)
    for (std::uint32_t b = 0; b < (t + 1) / kRatio; ++b)
      mask[std::size_t{t} * mask_words + b / 32] |= 1U << (b % 32);
  DeviceBuffer<std::uint32_t> maskb(mask.size());
  Upload(&maskb, mask);

  const auto run = [&](const __half* k, const __half* v, int run_dtype,
                       bool masked) {
    DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
    const bool ok = q::WmmaCausalAttention(
        qb.get(), gb.get(), k, v, masked ? maskb.get() : nullptr,
        masked ? mask_words : 0, out.get(), kTokens, 0, heads, kKvHeads, kDim,
        kRatio, nullptr, false, run_dtype);
    Require(ok, "WmmaCausalAttention reported an unsupported geometry");
    CheckHip(hipDeviceSynchronize(), "WmmaCausalAttention");
    return Download(out, std::size_t{kTokens} * q_width);
  };
  for (const bool masked : {false, true}) {
    const auto from_quant = run(k_q.get(), v_q.get(), dtype_int, masked);
    const auto from_shadow = run(k_shadow.get(), v_shadow.get(), 0, masked);
    for (std::size_t i = 0; i < from_quant.size(); ++i)
      Require(std::memcmp(&from_quant[i], &from_shadow[i], sizeof(float)) == 0,
              "the " + name +
                  " prefill reader disagrees with the documented decode");
    if (g_verbose)
      std::printf("%s prefill reader: %u heads, %s, %zu values bit-identical\n",
                  name.c_str(), heads, masked ? "masked" : "dense",
                  from_quant.size());
  }
}

// ---------------------------------------------------------------------------
// Phase 2c: the TP=2 rank geometry (12 query heads, one KV head), whose rows
// are 256 values wide: the kernels must address the narrower row without the
// full 512-value width.
// ---------------------------------------------------------------------------
void RankReader(qfn::KvDtype dtype) {
  constexpr std::uint32_t kRankHeads = 12;
  constexpr std::uint32_t kRankKvHeads = 1;
  constexpr std::uint32_t kRankKvWidth = kRankKvHeads * kDim;
  constexpr std::uint32_t kRows = 128;
  constexpr std::uint32_t kTokens = 20;
  const std::uint32_t q_width = kRankHeads * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t quant_bytes = qfn::KvRowBytes(kRankKvWidth, dtype);
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kRankKvWidth, 0x51ed270bU, 1.5F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kRankKvWidth, 0xb5297a4dU, 0.625F);
  std::fill(kvals.begin(), kvals.begin() + kRankKvWidth, 0.0F);
  std::fill(vvals.begin(), vvals.begin() + kRankKvWidth, 0.0F);
  DeviceBuffer<__half> k_q(kRows * quant_bytes / 2 + 8);
  DeviceBuffer<__half> v_q(kRows * quant_bytes / 2 + 8);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&pos, positions);
  const auto store = [&](const std::vector<float>& values, __half* quant) {
    DeviceBuffer<float> src(values.size());
    Upload(&src, values);
    q::StoreKv(src.get(), quant, kRows, kRankKvWidth, pos.get(), nullptr,
               dtype_int);
  };
  store(kvals, k_q.get());
  store(vvals, v_q.get());
  std::vector<__half> shadow_k(kRows * kRankKvWidth);
  std::vector<__half> shadow_v(kRows * kRankKvWidth);
  std::vector<std::uint8_t> rows(kRows * quant_bytes);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(rows.data(), plane == 0 ? k_q.get() : v_q.get(),
                       rows.size(), hipMemcpyDeviceToHost),
             "download rank plane");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(rows.begin() + r * quant_bytes,
                                          rows.begin() + (r + 1) * quant_bytes);
      const auto decoded = DecodeRowWidth(row, dtype, kRankKvWidth);
      std::memcpy(&shadow[std::size_t{r} * kRankKvWidth], decoded.data(),
                  kRankKvWidth * sizeof(__half));
    }
  }
  DeviceBuffer<__half> k_shadow(shadow_k.size());
  DeviceBuffer<__half> v_shadow(shadow_v.size());
  Upload(&k_shadow, shadow_k);
  Upload(&v_shadow, shadow_v);
  std::vector<float> qv =
      MakeValues(std::size_t{kTokens} * q_width, 0x7f4a7c15U, 1.0F);
  std::vector<float> gates(qv.size());
  for (std::size_t i = 0; i < gates.size(); ++i)
    gates[i] = 0.5F + 0.25F * std::sin(static_cast<float>(i));
  DeviceBuffer<float> qb(qv.size());
  DeviceBuffer<float> gb(gates.size());
  Upload(&qb, qv);
  Upload(&gb, gates);
  const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
  std::vector<std::uint32_t> mask(std::size_t{kTokens} * mask_words, 0);
  for (std::uint32_t t = 0; t < kTokens; ++t)
    for (std::uint32_t b = 0; b < (t + 1) / kRatio; ++b)
      mask[std::size_t{t} * mask_words + b / 32] |= 1U << (b % 32);
  DeviceBuffer<std::uint32_t> maskb(mask.size());
  Upload(&maskb, mask);
  const auto run = [&](const __half* k, const __half* v, int run_dtype,
                       bool masked) {
    DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
    const bool ok = q::WmmaCausalAttention(
        qb.get(), gb.get(), k, v, masked ? maskb.get() : nullptr,
        masked ? mask_words : 0, out.get(), kTokens, 0, kRankHeads,
        kRankKvHeads, kDim, kRatio, nullptr, false, run_dtype);
    Require(ok, "tp-rank WmmaCausalAttention rejected the rank geometry");
    CheckHip(hipDeviceSynchronize(), "tp-rank WmmaCausalAttention");
    return Download(out, std::size_t{kTokens} * q_width);
  };
  for (const bool masked : {false, true}) {
    const auto from_quant = run(k_q.get(), v_q.get(), dtype_int, masked);
    const auto from_shadow = run(k_shadow.get(), v_shadow.get(), 0, masked);
    for (std::size_t i = 0; i < from_quant.size(); ++i)
      Require(std::memcmp(&from_quant[i], &from_shadow[i], sizeof(float)) == 0,
              "the " + Name(dtype) +
                  " TP-rank prefill reader disagrees with the documented "
                  "decode");
    if (g_verbose)
      std::printf(
          "%s rank prefill reader: %u heads, %u KV head, %s, %zu values "
          "bit-identical\n",
          Name(dtype).c_str(), kRankHeads, kRankKvHeads,
          masked ? "masked" : "dense", from_quant.size());
  }

  // The same 256-value row geometry through the per-token and batched
  // decode kernels at the actual Qwen4 TP=2 query geometry (8 query heads,
  // 1 KV head), which Qwen4 uses for quantized prefill because
  // WmmaCausalAttention rejects that head split. Dense and compacted-mask
  // walks must match the f16 shadow cache bit for bit.
  {
    constexpr std::uint32_t kTpHeads = 8;
    constexpr std::uint32_t kDecodeTokens = 3;
    const std::uint32_t tp_q_width = kTpHeads * kDim;
    const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
    std::uint32_t mask_union = 0;
    for (const std::uint32_t block : {0U, 2U, 5U, 7U, 11U, 13U})
      mask_union |= 1U << (block % 32);
    std::vector<std::uint32_t> dmask(std::size_t{kDecodeTokens} * mask_words,
                                     0);
    for (std::uint32_t t = 0; t < kDecodeTokens; ++t)
      std::fill_n(dmask.begin() + std::ptrdiff_t{t * mask_words}, mask_words,
                  mask_union);
    DeviceBuffer<std::uint32_t> dmaskb(dmask.size());
    Upload(&dmaskb, dmask);
    std::vector<float> dqv =
        MakeValues(std::size_t{kDecodeTokens} * tp_q_width, 0x2545f491U, 1.0F);
    DeviceBuffer<float> dqb(dqv.size());
    Upload(&dqb, dqv);
    DeviceBuffer<std::uint32_t> dstart(kDecodeTokens);
    const std::vector<std::uint32_t> dstarts = {24, 25, 26};
    Upload(&dstart, dstarts);
    const auto nonzero = [](const std::vector<float>& values) {
      return std::any_of(values.begin(), values.end(),
                         [](float value) { return value != 0.0F; });
    };
    const auto run_single = [&](const __half* k, const __half* v, int run_dtype,
                                bool masked) {
      DeviceBuffer<float> out(std::size_t{kDecodeTokens} * tp_q_width);
      q::Attention(dqb.get(), k, v, masked ? dmaskb.get() : nullptr,
                   masked ? mask_words : 0, out.get(), nullptr, 1,
                   kDecodeTokens, dstart.get(), kTpHeads, kRankKvHeads, kDim,
                   kRatio, nullptr, nullptr, nullptr, 0, masked ? 0 : kRows,
                   false, nullptr, nullptr, run_dtype);
      CheckHip(hipDeviceSynchronize(), "tp-rank Attention");
      return Download(out, std::size_t{kDecodeTokens} * tp_q_width);
    };
    for (const bool masked : {false, true}) {
      const auto from_quant =
          run_single(k_q.get(), v_q.get(), dtype_int, masked);
      const auto from_shadow =
          run_single(k_shadow.get(), v_shadow.get(), 0, masked);
      Require(nonzero(from_quant),
              "the TP-rank Attention reader produced no output");
      Require(std::memcmp(from_quant.data(), from_shadow.data(),
                          from_quant.size() * sizeof(float)) == 0,
              "the " + Name(dtype) +
                  " TP-rank Attention reader disagrees with the documented "
                  "decode");
    }
    DeviceBuffer<std::uint32_t> dstart0(1), dstart1(1);
    const std::uint32_t ds0 = 24, ds1 = 26;
    CheckHip(hipMemcpy(dstart0.get(), &ds0, sizeof(ds0), hipMemcpyHostToDevice),
             "tp-rank start0");
    CheckHip(hipMemcpy(dstart1.get(), &ds1, sizeof(ds1), hipMemcpyHostToDevice),
             "tp-rank start1");
    const std::vector<q::AttentionBatchRow> drowsh = {
        {dstart0.get(), 0, 0}, {dstart0.get(), 1, 0}, {dstart1.get(), 0, 1}};
    DeviceBuffer<q::AttentionBatchRow> drowb(kDecodeTokens);
    Upload(&drowb, drowsh);
    const auto batch_sessions = [&](__half* k, __half* v,
                                    q::AttentionBatchSession* out) {
      out[0] = {k, v, nullptr, nullptr, nullptr, nullptr, 0, 0};
      out[1] = {k, v, nullptr, nullptr, nullptr, nullptr, 0, 0};
    };
    q::AttentionBatchSession q_sessions_host[2];
    q::AttentionBatchSession f_sessions_host[2];
    batch_sessions(k_q.get(), v_q.get(), q_sessions_host);
    batch_sessions(k_shadow.get(), v_shadow.get(), f_sessions_host);
    DeviceBuffer<q::AttentionBatchSession> q_sessions(2), f_sessions(2);
    Upload(&q_sessions, std::vector(q_sessions_host, q_sessions_host + 2));
    Upload(&f_sessions, std::vector(f_sessions_host, f_sessions_host + 2));
    const q::AttentionBatchTable q_table{drowb.get(), q_sessions.get()};
    const q::AttentionBatchTable f_table{drowb.get(), f_sessions.get()};
    DeviceBuffer<float> partials(std::size_t{kDecodeTokens} * kTpHeads *
                                 (kDim + 2));
    DeviceBuffer<uint32_t> d_lists(std::size_t{kDecodeTokens} *
                                   (kRows / kRatio));
    DeviceBuffer<uint32_t> d_counts(kDecodeTokens);
    const auto run_batch = [&](const q::AttentionBatchTable& table,
                               int run_dtype, bool masked) {
      DeviceBuffer<float> out(std::size_t{kDecodeTokens} * tp_q_width);
      q::AttentionBatch(
          dqb.get(), masked ? dmaskb.get() : nullptr, masked ? mask_words : 0,
          out.get(), partials.get(), 1, kDecodeTokens, kTpHeads, kRankKvHeads,
          kDim, kRatio, masked ? d_lists.get() : nullptr,
          masked ? d_counts.get() : nullptr, masked ? kRows / kRatio : 0,
          masked ? 0 : kRows, table, run_dtype, nullptr);
      CheckHip(hipDeviceSynchronize(), "tp-rank AttentionBatch");
      return Download(out, std::size_t{kDecodeTokens} * tp_q_width);
    };
    for (const bool masked : {false, true}) {
      const auto from_quant = run_batch(q_table, dtype_int, masked);
      const auto from_shadow = run_batch(f_table, 0, masked);
      Require(nonzero(from_quant),
              "the TP-rank AttentionBatch reader produced no output");
      Require(std::memcmp(from_quant.data(), from_shadow.data(),
                          from_quant.size() * sizeof(float)) == 0,
              "the " + Name(dtype) +
                  " TP-rank AttentionBatch reader disagrees with the "
                  "documented decode");
    }
    if (g_verbose)
      std::printf(
          "%s rank decode readers: 8 query heads, 1 KV head, per-token + "
          "batch dense/masked bit-identical\n",
          Name(dtype).c_str());
  }
}

// ---------------------------------------------------------------------------
// Phase 2c-2: the TP=2 Qwen4 writer geometry (8 query heads, 1 KV head, rows
// 256 values wide). PrepareAttention and PrepareAttentionBatch must agree and
// quantize the narrower rows.
// ---------------------------------------------------------------------------
void RankWriter(qfn::KvDtype dtype) {
  constexpr std::uint32_t kRankHeads = 8;
  constexpr std::uint32_t kRankKvHeads = 1;
  constexpr std::uint32_t kRankKvWidth = kRankKvHeads * kDim;
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kTokens = 3;
  constexpr std::uint32_t kCacheRows = 16;
  const std::uint32_t width = kRankHeads * kDim;
  const std::size_t stride = 2 * (kRankHeads + kRankKvHeads) * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = qfn::KvRowBytes(kRankKvWidth, dtype);
  const std::size_t f16_row_bytes =
      qfn::KvRowBytes(kRankKvWidth, qfn::KvDtype::kF16);
  std::vector<float> packed = MakeValues(stride * kTokens, 0x1b56c4e9U, 2.0F);
  std::vector<float> gamma = MakeValues(kDim, 0x2f9a5b17U, 1.0F);
  for (float& g : gamma)
    g += 1.5F;
  DeviceBuffer<float> packedb(packed.size());
  DeviceBuffer<float> gammab(gamma.size());
  Upload(&packedb, packed);
  Upload(&gammab, gamma);
  const std::vector<std::uint32_t> positions = {5, 6, 9};
  DeviceBuffer<std::uint32_t> posb(kTokens);
  Upload(&posb, positions);

  const auto write_single = [&](__half* k, __half* v, int run_dtype,
                                std::vector<float>* qout,
                                std::vector<float>* gout) {
    DeviceBuffer<float> q(std::size_t{kTokens} * width);
    DeviceBuffer<float> g(std::size_t{kTokens} * width);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      const bool ok = q::PrepareAttention(
          packedb.get() + std::size_t{t} * stride,
          static_cast<std::uint32_t>(stride), gammab.get(), gammab.get(),
          q.get() + std::size_t{t} * width, g.get() + std::size_t{t} * width, k,
          v, 1, kRankHeads, kRankKvHeads, kDim, kRotary, posb.get() + t,
          10000.0F, 1e-6F, nullptr, nullptr, false, {}, run_dtype);
      Require(ok, "tp-rank PrepareAttention refused the geometry");
    }
    CheckHip(hipDeviceSynchronize(), "tp-rank PrepareAttention");
    if (qout != nullptr)
      *qout = Download(q, std::size_t{kTokens} * width);
    if (gout != nullptr)
      *gout = Download(g, std::size_t{kTokens} * width);
  };

  DeviceBuffer<__half> fk(kCacheRows * f16_row_bytes / 2),
      fv(kCacheRows * f16_row_bytes / 2);
  DeviceBuffer<__half> rk(kCacheRows * row_bytes / 2 + 8),
      rv(kCacheRows * row_bytes / 2 + 8);
  write_single(fk.get(), fv.get(), static_cast<int>(qfn::KvDtype::kF16),
               nullptr, nullptr);
  std::vector<float> qref, gref;
  write_single(rk.get(), rv.get(), dtype_int, &qref, &gref);

  std::vector<__half> f16_rows(kCacheRows * f16_row_bytes / sizeof(__half));
  std::vector<std::uint8_t> quant_rows(kCacheRows * row_bytes);
  double worst = 0.0;
  for (const bool plane_v : {false, true}) {
    CheckHip(hipMemcpy(f16_rows.data(), plane_v ? fv.get() : fk.get(),
                       f16_rows.size() * sizeof(__half), hipMemcpyDeviceToHost),
             plane_v ? "tp-rank download f16 V" : "tp-rank download f16 K");
    CheckHip(hipMemcpy(quant_rows.data(), plane_v ? rv.get() : rk.get(),
                       quant_rows.size(), hipMemcpyDeviceToHost),
             plane_v ? "tp-rank download quantized V"
                     : "tp-rank download quantized K");
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      const std::uint32_t row_index = positions[t];
      std::vector<std::uint8_t> row(
          quant_rows.begin() + std::size_t{row_index} * row_bytes,
          quant_rows.begin() + std::size_t{row_index + 1} * row_bytes);
      const auto decoded = DecodeRowWidth(row, dtype, kRankKvWidth);
      const auto* scales = reinterpret_cast<const __half*>(row.data());
      for (std::uint32_t i = 0; i < kRankKvWidth; ++i) {
        const float d = __half2float(scales[i / qfn::kKvQ8Group]);
        const float want =
            __half2float(f16_rows[std::size_t{row_index} * kRankKvWidth + i]);
        const float got = __half2float(decoded[i]);
        worst = std::max(worst, static_cast<double>(std::fabs(got - want)));
        Require(std::fabs(got - want) <= d * 0.5F + 2e-3F,
                "a TP-rank written row exceeds half a step of its scale");
      }
    }
  }

  const std::size_t words = kCacheRows * row_bytes / sizeof(__half);
  DeviceBuffer<__half> k0(words), v0(words), k1(words), v1(words);
  const std::vector<q::AttentionBatchSession> sessions_host = {
      {k0.get(), v0.get(), nullptr, nullptr, nullptr, nullptr, 0, 0},
      {k1.get(), v1.get(), nullptr, nullptr, nullptr, nullptr, 0, 0}};
  DeviceBuffer<uint32_t> bstart0(1), bstart1(1);
  const std::uint32_t bs0 = 5, bs1 = 9;
  CheckHip(hipMemcpy(bstart0.get(), &bs0, sizeof(bs0), hipMemcpyHostToDevice),
           "tp-rank bstart0");
  CheckHip(hipMemcpy(bstart1.get(), &bs1, sizeof(bs1), hipMemcpyHostToDevice),
           "tp-rank bstart1");
  const std::vector<q::AttentionBatchRow> rows_host = {
      {bstart0.get(), 0, 0}, {bstart0.get(), 1, 0}, {bstart1.get(), 0, 1}};
  DeviceBuffer<q::AttentionBatchRow> rowb(kTokens);
  Upload(&rowb, rows_host);
  DeviceBuffer<q::AttentionBatchSession> sessionsb(2);
  Upload(&sessionsb, sessions_host);
  DeviceBuffer<float> qb(std::size_t{kTokens} * width),
      gb(std::size_t{kTokens} * width);
  const q::AttentionBatchTable table{rowb.get(), sessionsb.get()};
  const bool ok = q::PrepareAttentionBatch(
      packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
      gammab.get(), qb.get(), gb.get(), kTokens, kRankHeads, kRankKvHeads, kDim,
      kRotary, 10000.0F, 1e-6F, table, dtype_int, nullptr);
  Require(ok, "tp-rank PrepareAttentionBatch refused the geometry");
  CheckHip(hipDeviceSynchronize(), "tp-rank PrepareAttentionBatch");
  const auto qgot = Download(qb, std::size_t{kTokens} * width);
  const auto ggot = Download(gb, std::size_t{kTokens} * width);
  Require(
      std::memcmp(qgot.data(), qref.data(), qref.size() * sizeof(float)) == 0 &&
          std::memcmp(ggot.data(), gref.data(), gref.size() * sizeof(float)) ==
              0,
      "the TP-rank batched writer's q/gate differs from the single-row writer");
  const std::vector<std::pair<const __half*, const __half*>> batch_caches = {
      {k0.get(), v0.get()}, {k1.get(), v1.get()}};
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    const std::size_t off = std::size_t{positions[t]} * row_bytes;
    const auto& cache = t < 2 ? batch_caches[0] : batch_caches[1];
    for (const bool plane_v : {false, true}) {
      const __half* batch = plane_v ? cache.second : cache.first;
      const __half* single = plane_v ? rv.get() : rk.get();
      Require(std::memcmp(static_cast<const std::uint8_t*>(
                              static_cast<const void*>(batch)) +
                              off,
                          static_cast<const std::uint8_t*>(
                              static_cast<const void*>(single)) +
                              off,
                          row_bytes) == 0,
              "the TP-rank batched " + Name(dtype) +
                  " writer differs from the single-row writer");
    }
  }
  if (g_verbose)
    std::printf("rank writer (%s): worst |quant - f16| %.6f\n",
                Name(dtype).c_str(), worst);
}

// ---------------------------------------------------------------------------
// Phase 3a: the writers (PrepareAttention: RoPE for K, raw rows for V).
// ---------------------------------------------------------------------------
void Writers(qfn::KvDtype dtype) {
  constexpr std::uint32_t kTokens = 6;
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kHeads = 16;
  const std::size_t width = std::size_t{kHeads} * kDim;
  const std::size_t stride = 2 * (kHeads + kKvHeads) * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = RowBytes(dtype);
  const std::string name = Name(dtype);
  std::vector<float> packed = MakeValues(stride * kTokens, 0x1b56c4e9U, 2.0F);
  std::vector<float> gamma = MakeValues(kDim, 0x2f9a5b17U, 1.0F);
  for (float& g : gamma)
    g += 1.5F;
  std::vector<std::uint32_t> starts(kTokens);
  for (std::uint32_t t = 0; t < kTokens; ++t)
    starts[t] = t;

  DeviceBuffer<float> packedb(packed.size());
  DeviceBuffer<float> gammab(gamma.size());
  DeviceBuffer<std::uint32_t> posb(kTokens);
  Upload(&packedb, packed);
  Upload(&gammab, gamma);
  Upload(&posb, starts);
  DeviceBuffer<float> qb(width * kTokens);
  DeviceBuffer<float> gateb(width * kTokens);
  DeviceBuffer<__half> k_f16(kTokens * kF16Row / 2);
  DeviceBuffer<__half> v_f16(kTokens * kF16Row / 2);
  DeviceBuffer<__half> k_q(kTokens * row_bytes / 2 + 8);
  DeviceBuffer<__half> v_q(kTokens * row_bytes / 2 + 8);

  const auto write = [&](__half* k, __half* v, int which) {
    const bool ok = q::PrepareAttention(
        packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
        gammab.get(), qb.get(), gateb.get(), k, v, kTokens, kHeads, kKvHeads,
        kDim, kRotary, posb.get(), 10000.0F, 1e-6F, nullptr, nullptr, true, {},
        which);
    Require(ok, "PrepareAttention refused the geometry");
    CheckHip(hipDeviceSynchronize(), "PrepareAttention");
  };
  write(k_f16.get(), v_f16.get(), 0);
  write(k_q.get(), v_q.get(), dtype_int);
  for (const std::uint32_t rows : {1U, 3U}) {
    const auto narrow = [&](__half* k, __half* v, int which) {
      const bool ok = q::PrepareAttention(
          packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
          gammab.get(), qb.get(), gateb.get(), k, v, rows, kHeads, kKvHeads,
          kDim, kRotary, posb.get(), 10000.0F, 1e-6F, nullptr, nullptr, false,
          {}, which);
      Require(ok, "PrepareAttention refused the narrow geometry");
      CheckHip(hipDeviceSynchronize(), "PrepareAttention narrow");
    };
    DeviceBuffer<__half> nk_f16(kTokens * kF16Row / 2);
    DeviceBuffer<__half> nv_f16(kTokens * kF16Row / 2);
    DeviceBuffer<__half> nk_q(kTokens * row_bytes / 2 + 8);
    DeviceBuffer<__half> nv_q(kTokens * row_bytes / 2 + 8);
    narrow(nk_f16.get(), nv_f16.get(), 0);
    narrow(nk_q.get(), nv_q.get(), dtype_int);
    std::vector<__half> wide_k(kTokens * kKvWidth);
    std::vector<__half> narrow_k(kTokens * kKvWidth);
    CheckHip(hipMemcpy(wide_k.data(), k_f16.get(), kTokens * kF16Row,
                       hipMemcpyDeviceToHost),
             "download wide K");
    CheckHip(hipMemcpy(narrow_k.data(), nk_f16.get(), kTokens * kF16Row,
                       hipMemcpyDeviceToHost),
             "download narrow K");
    for (std::uint32_t t = 0; t < rows; ++t)
      for (std::uint32_t i = 0; i < kKvWidth; ++i)
        Require(__half2float(narrow_k[std::size_t{t} * kKvWidth + i]) ==
                    __half2float(wide_k[std::size_t{t} * kKvWidth + i]),
                "the narrow K writer differs from the wide one");
    std::vector<std::uint8_t> narrow_q(rows * row_bytes);
    std::vector<std::uint8_t> wide_q(rows * row_bytes);
    CheckHip(hipMemcpy(narrow_q.data(), nk_q.get(), narrow_q.size(),
                       hipMemcpyDeviceToHost),
             "download narrow quantized K");
    CheckHip(hipMemcpy(wide_q.data(), k_q.get(), wide_q.size(),
                       hipMemcpyDeviceToHost),
             "download wide quantized K");
    Require(std::memcmp(narrow_q.data(), wide_q.data(), narrow_q.size()) == 0,
            "the narrow " + name + " K writer differs from the wide one");
    std::vector<__half> wide_v(kTokens * kKvWidth);
    std::vector<__half> narrow_v(kTokens * kKvWidth);
    CheckHip(hipMemcpy(wide_v.data(), v_f16.get(), kTokens * kF16Row,
                       hipMemcpyDeviceToHost),
             "download wide V");
    CheckHip(hipMemcpy(narrow_v.data(), nv_f16.get(), kTokens * kF16Row,
                       hipMemcpyDeviceToHost),
             "download narrow V");
    for (std::uint32_t t = 0; t < rows; ++t)
      for (std::uint32_t i = 0; i < kKvWidth; ++i)
        Require(__half2float(narrow_v[std::size_t{t} * kKvWidth + i]) ==
                    __half2float(wide_v[std::size_t{t} * kKvWidth + i]),
                "the narrow V writer differs from the wide one");
    std::vector<std::uint8_t> narrow_q_v(rows * row_bytes);
    std::vector<std::uint8_t> wide_q_v(rows * row_bytes);
    CheckHip(hipMemcpy(narrow_q_v.data(), nv_q.get(), narrow_q_v.size(),
                       hipMemcpyDeviceToHost),
             "download narrow quantized V");
    CheckHip(hipMemcpy(wide_q_v.data(), v_q.get(), wide_q_v.size(),
                       hipMemcpyDeviceToHost),
             "download wide quantized V");
    Require(
        std::memcmp(narrow_q_v.data(), wide_q_v.data(), narrow_q_v.size()) == 0,
        "the narrow " + name + " V writer differs from the wide one");
  }

  std::vector<__half> f16_k(kTokens * kKvWidth), f16_v(kTokens * kKvWidth);
  CheckHip(hipMemcpy(f16_k.data(), k_f16.get(), kTokens * kF16Row,
                     hipMemcpyDeviceToHost),
           "download f16 K");
  CheckHip(hipMemcpy(f16_v.data(), v_f16.get(), kTokens * kF16Row,
                     hipMemcpyDeviceToHost),
           "download f16 V");
  std::vector<std::uint8_t> quant_k(kTokens * row_bytes),
      quant_v(kTokens * row_bytes);
  CheckHip(hipMemcpy(quant_k.data(), k_q.get(), quant_k.size(),
                     hipMemcpyDeviceToHost),
           "download quantized K");
  CheckHip(hipMemcpy(quant_v.data(), v_q.get(), quant_v.size(),
                     hipMemcpyDeviceToHost),
           "download quantized V");

  double worst = 0.0;
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    for (int plane = 0; plane < 2; ++plane) {
      const auto& quantized = plane == 0 ? quant_k : quant_v;
      const auto& halves = plane == 0 ? f16_k : f16_v;
      const std::vector<std::uint8_t> row(
          quantized.begin() + t * row_bytes,
          quantized.begin() + (t + 1) * row_bytes);
      const auto decoded = DecodeRow(row, dtype);
      const auto* scales = reinterpret_cast<const __half*>(row.data());
      for (std::uint32_t b = 0; b < kKvWidth / qfn::kKvQ8Group; ++b) {
        const float d = __half2float(scales[b]);
        for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i) {
          const std::uint32_t at = b * qfn::kKvQ8Group + i;
          const float want =
              __half2float(halves[std::size_t{t} * kKvWidth + at]);
          const float got = __half2float(decoded[at]);
          worst = std::max(worst, static_cast<double>(std::fabs(got - want)));
          Require(std::fabs(got - want) <= d * 0.5F + 2e-3F,
                  "a written row exceeds half a step of its scale");
        }
      }
    }
  }
  if (g_verbose)
    std::printf("writers (%s): %u tokens, worst |quant - f16| %.6f\n",
                name.c_str(), kTokens, worst);
}

// ---------------------------------------------------------------------------
// Phase 3a-raw: PrepareAttention with raw indexer keys (decode path).
// The extra key-producing blocks must leave Q/gate/K/V bit-identical to the
// same launch without keys, and the ring must match SmallGemm+StoreRows.
// ---------------------------------------------------------------------------
void RawKeysPath(qfn::KvDtype dtype) {
  constexpr std::uint32_t kTokens = 4;
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t kIndexWidth = 128;
  constexpr std::uint32_t kIndexHidden = 2048;
  constexpr std::uint32_t kCapacity = 8;
  constexpr std::uint32_t kStart = 5;
  constexpr std::uint32_t kCacheRows = kStart + kTokens + 2;
  const std::size_t width = std::size_t{kHeads} * kDim;
  const std::size_t stride = 2 * (kHeads + kKvHeads) * kDim;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = RowBytes(dtype);
  std::vector<float> packed = MakeValues(stride * kTokens, 0x317a3c99U, 2.0F);
  std::vector<float> gamma = MakeValues(kDim, 0x6d2b79f5U, 1.0F);
  for (float& g : gamma)
    g += 1.5F;
  std::vector<float> weight_values =
      MakeValues(std::size_t{kIndexWidth} * kIndexHidden, 0x41c64e6dU, 0.125F);
  std::vector<std::uint16_t> weights(weight_values.size());
  for (std::size_t i = 0; i < weights.size(); ++i) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &weight_values[i], sizeof(bits));
    weights[i] = static_cast<std::uint16_t>(bits >> 16);
  }
  std::vector<float> input =
      MakeValues(std::size_t{kTokens} * kIndexHidden, 0x7a1b2c3dU, 2.0F);
  DeviceBuffer<float> packedb(packed.size());
  DeviceBuffer<float> gammab(gamma.size());
  DeviceBuffer<std::uint32_t> posb(1);
  Upload(&packedb, packed);
  Upload(&gammab, gamma);
  Upload(&posb, std::vector<std::uint32_t>{kStart});
  DeviceBuffer<std::uint16_t> weightsb(weights.size());
  DeviceBuffer<float> inputb(input.size());
  Upload(&weightsb, weights);
  Upload(&inputb, input);
  DeviceBuffer<float> expected_rows(std::size_t{kTokens} * kIndexWidth);
  DeviceBuffer<float> expected_ring(std::size_t{kCapacity} * kIndexWidth);
  DeviceBuffer<float> actual_ring(std::size_t{kCapacity} * kIndexWidth);
  q::RawIndexerKeys keys{weightsb.get(), inputb.get(), actual_ring.get(),
                         kCapacity};
  q::SmallGemm(keys.weights, q::WeightType::kBF16, keys.input,
               expected_rows.get(), kTokens, kIndexWidth, kIndexHidden,
               nullptr);
  q::StoreRows(expected_rows.get(), expected_ring.get(), kTokens, kIndexWidth,
               posb.get(), kCapacity, nullptr);
  DeviceBuffer<float> q_with(width * kTokens), gate_with(width * kTokens);
  DeviceBuffer<float> q_without(width * kTokens), gate_without(width * kTokens);
  DeviceBuffer<__half> k_with((kCacheRows * row_bytes) / 2 + 8);
  DeviceBuffer<__half> v_with((kCacheRows * row_bytes) / 2 + 8);
  DeviceBuffer<__half> k_without((kCacheRows * row_bytes) / 2 + 8);
  DeviceBuffer<__half> v_without((kCacheRows * row_bytes) / 2 + 8);
  const auto prepare = [&](float* q, float* gate, __half* k, __half* v,
                           q::RawIndexerKeys raw) {
    const bool ok = q::PrepareAttention(
        packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
        gammab.get(), q, gate, k, v, kTokens, kHeads, kKvHeads, kDim, kRotary,
        posb.get(), 10000.0F, 1e-6F, nullptr, nullptr, false, {}, dtype_int,
        raw);
    Require(ok, "PrepareAttention refused the raw-key geometry");
    CheckHip(hipDeviceSynchronize(), "PrepareAttention raw keys");
  };
  prepare(q_with.get(), gate_with.get(), k_with.get(), v_with.get(), keys);
  prepare(q_without.get(), gate_without.get(), k_without.get(), v_without.get(),
          {});
  const auto same = [&](auto* a, auto* b, std::size_t bytes, const char* what) {
    std::vector<std::uint8_t> av(bytes), bv(bytes);
    CheckHip(hipMemcpy(av.data(), a, bytes, hipMemcpyDeviceToHost),
             "download raw-key comparison");
    CheckHip(hipMemcpy(bv.data(), b, bytes, hipMemcpyDeviceToHost),
             "download raw-key comparison");
    Require(std::memcmp(av.data(), bv.data(), bytes) == 0, what);
  };
  same(q_with.get(), q_without.get(), width * kTokens * sizeof(float),
       "raw-key preparation changed queries");
  same(gate_with.get(), gate_without.get(), width * kTokens * sizeof(float),
       "raw-key preparation changed gates");
  same(k_with.get(), k_without.get(), kCacheRows * row_bytes,
       "raw-key preparation changed the K cache");
  same(v_with.get(), v_without.get(), kCacheRows * row_bytes,
       "raw-key preparation changed the V cache");
  same(actual_ring.get(), expected_ring.get(),
       std::size_t{kCapacity} * kIndexWidth * sizeof(float),
       "raw indexer keys differ from SmallGemm+StoreRows");
  if (g_verbose)
    std::printf(
        "%s raw-key preparation: Q/gate/K/V bit-identical and ring exact "
        "(%u cache rows)\n",
        Name(dtype).c_str(), kCacheRows);
}

// ---------------------------------------------------------------------------
// Phase 3b: RerotateKeys on a quantized cache.
// ---------------------------------------------------------------------------
void Rerotate(qfn::KvDtype dtype) {
  constexpr std::uint32_t kRows = 8;
  constexpr std::uint32_t kHeadsPerRow = kKvHeads;
  constexpr std::uint32_t kRotary = 64;
  const int dtype_int = static_cast<int>(dtype);
  const std::size_t row_bytes = RowBytes(dtype);
  const std::string name = Name(dtype);
  std::vector<float> kv =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x4815e2abU, 2.0F);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r * 3;
  DeviceBuffer<float> src(kv.size());
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&src, kv);
  Upload(&pos, positions);
  DeviceBuffer<__half> k_q(kRows * row_bytes / 2 + 8);
  q::StoreKv(src.get(), k_q.get(), kRows, kKvWidth, pos.get(), nullptr,
             dtype_int);
  // The reference is the *same* input the quantized kernel will read: the
  // decoded rows, stored as f16. Rotating that cache and rotating the
  // quantized cache then differ only by the re-encode's own rounding.
  std::vector<std::uint8_t> stored(kRows * row_bytes);
  CheckHip(
      hipMemcpy(stored.data(), k_q.get(), stored.size(), hipMemcpyDeviceToHost),
      "download stored rows");
  std::vector<float> decoded_f32(kRows * kKvWidth);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(stored.begin() + r * row_bytes,
                                        stored.begin() + (r + 1) * row_bytes);
    const auto decoded = DecodeRow(row, dtype);
    for (std::uint32_t i = 0; i < kKvWidth; ++i)
      decoded_f32[std::size_t{r} * kKvWidth + i] = __half2float(decoded[i]);
  }
  DeviceBuffer<float> refsrc(decoded_f32.size());
  Upload(&refsrc, decoded_f32);
  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  q::StoreKv(refsrc.get(), k_f16.get(), kRows, kKvWidth, pos.get(), nullptr, 0);

  qfn::YarnRope to;
  to.enabled = 1;
  to.low = 8.0F;
  to.high = 32.0F;
  to.inv_factor = 0.5F;
  to.mscale = 1.0F;
  qfn::YarnRope off;
  q::RerotateKeys(k_f16.get(), k_f16.get(), 0, kRows, kHeadsPerRow, kDim,
                  kRotary, 1, 10000.0F, nullptr, off, to, nullptr, 0);
  q::RerotateKeys(k_q.get(), k_q.get(), 0, kRows, kHeadsPerRow, kDim, kRotary,
                  1, 10000.0F, nullptr, off, to, nullptr, dtype_int);
  CheckHip(hipDeviceSynchronize(), "RerotateKeys");

  std::vector<__half> f16_rows(kRows * kKvWidth);
  CheckHip(hipMemcpy(f16_rows.data(), k_f16.get(), kRows * kF16Row,
                     hipMemcpyDeviceToHost),
           "download re-rotated f16");
  std::vector<std::uint8_t> quant_rows(kRows * row_bytes);
  CheckHip(hipMemcpy(quant_rows.data(), k_q.get(), quant_rows.size(),
                     hipMemcpyDeviceToHost),
           "download re-rotated quantized rows");
  double worst = 0.0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(
        quant_rows.begin() + r * row_bytes,
        quant_rows.begin() + (r + 1) * row_bytes);
    const auto decoded = DecodeRow(row, dtype);
    const auto* scales = reinterpret_cast<const __half*>(row.data());
    for (std::uint32_t b = 0; b < kKvWidth / qfn::kKvQ8Group; ++b) {
      const float d = __half2float(scales[b]);
      for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i) {
        const std::uint32_t at = b * qfn::kKvQ8Group + i;
        const float want =
            __half2float(f16_rows[std::size_t{r} * kKvWidth + at]);
        const float got = __half2float(decoded[at]);
        worst = std::max(worst, static_cast<double>(std::fabs(got - want)));
        Require(std::fabs(got - want) <= d * 0.5F + 2e-3F,
                "a re-rotated row exceeds half a step of its scale");
      }
    }
  }
  if (g_verbose)
    std::printf("rerotate (%s): %u rows, worst |quant - f16| %.6f\n",
                name.c_str(), kRows, worst);
}

// ---------------------------------------------------------------------------
// Phase 4: the batched decode path (AttentionBatchTable, kRows kernels).
// Upstream added PrepareAttentionBatch/AttentionBatch for multi-session
// decode; both touch trunk K/V rows and must take every storage layout.
// ---------------------------------------------------------------------------
void BatchPaths() {
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kHeads = 16;
  constexpr std::uint32_t kTokens = 3;
  const std::size_t width = std::size_t{kHeads} * kDim;
  const std::size_t stride = 2 * (kHeads + kKvHeads) * kDim;
  std::vector<float> packed = MakeValues(stride * kTokens, 0x1b56c4e9U, 2.0F);
  std::vector<float> gamma = MakeValues(kDim, 0x2f9a5b17U, 1.0F);
  for (float& g : gamma)
    g += 1.5F;
  DeviceBuffer<float> packedb(packed.size());
  DeviceBuffer<float> gammab(gamma.size());
  Upload(&packedb, packed);
  Upload(&gammab, gamma);

  constexpr std::uint32_t kCacheRows = 16;
  DeviceBuffer<std::uint32_t> start0(1), start1(1);
  const std::uint32_t s0 = 5, s1 = 9;
  CheckHip(hipMemcpy(start0.get(), &s0, sizeof(s0), hipMemcpyHostToDevice),
           "start0");
  CheckHip(hipMemcpy(start1.get(), &s1, sizeof(s1), hipMemcpyHostToDevice),
           "start1");
  std::vector<q::AttentionBatchRow> rows_host = {
      {start0.get(), 0, 0}, {start0.get(), 1, 0}, {start1.get(), 0, 1}};
  DeviceBuffer<q::AttentionBatchRow> rows(kTokens);
  Upload(&rows, rows_host);

  DeviceBuffer<float> qb(std::size_t{kTokens} * width);
  DeviceBuffer<float> gb(std::size_t{kTokens} * width);
  const auto write_batch = [&](__half* k0, __half* v0, __half* k1, __half* v1,
                               int dtype) {
    std::vector<q::AttentionBatchSession> sessions_host = {
        {k0, v0, nullptr, nullptr, nullptr, nullptr, 0, 0},
        {k1, v1, nullptr, nullptr, nullptr, nullptr, 0, 0}};
    DeviceBuffer<q::AttentionBatchSession> sessions(2);
    Upload(&sessions, sessions_host);
    const q::AttentionBatchTable table{rows.get(), sessions.get()};
    const bool ok = q::PrepareAttentionBatch(
        packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
        gammab.get(), qb.get(), gb.get(), kTokens, kHeads, kKvHeads, kDim,
        kRotary, 10000.0F, 1e-6F, table, dtype, nullptr);
    Require(ok, "PrepareAttentionBatch refused the geometry");
    CheckHip(hipDeviceSynchronize(), "PrepareAttentionBatch");
  };
  // Single-session decode: PrepareAttention with prefill=false and one row
  // takes PrepareAttentionKernel<1, false, false, dtype>, the same
  // one-head-per-block decomposition as PrepareAttentionBatch's
  // <1, false, true, dtype>.
  const auto write_single = [&](__half* refk, __half* refv, int dtype) {
    DeviceBuffer<std::uint32_t> pos(kTokens);
    const std::vector<std::uint32_t> positions = {5, 6, 9};
    Upload(&pos, positions);
    DeviceBuffer<float> qref(std::size_t{kTokens} * width);
    DeviceBuffer<float> gref(std::size_t{kTokens} * width);
    for (std::uint32_t t = 0; t < kTokens; ++t) {
      const bool ok = q::PrepareAttention(
          packedb.get() + std::size_t{t} * stride,
          static_cast<std::uint32_t>(stride), gammab.get(), gammab.get(),
          qref.get() + std::size_t{t} * width,
          gref.get() + std::size_t{t} * width, refk, refv, 1, kHeads, kKvHeads,
          kDim, kRotary, pos.get() + t, 10000.0F, 1e-6F, nullptr, nullptr,
          false, {}, dtype);
      Require(ok, "PrepareAttention reference refused the geometry");
    }
    CheckHip(hipDeviceSynchronize(), "PrepareAttention reference");
    return std::pair{Download(qref, std::size_t{kTokens} * width),
                     Download(gref, std::size_t{kTokens} * width)};
  };
  for (const auto dtype :
       {qfn::KvDtype::kF16, qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
    const int dtype_int = static_cast<int>(dtype);
    const std::size_t row_bytes = RowBytes(dtype);
    const std::string name = Name(dtype);
    const std::size_t words = kCacheRows * row_bytes / sizeof(__half);
    DeviceBuffer<__half> k0(words), v0(words), k1(words), v1(words);
    DeviceBuffer<__half> rk(words), rv(words);
    write_batch(k0.get(), v0.get(), k1.get(), v1.get(), dtype_int);
    const auto [qref, gref] = write_single(rk.get(), rv.get(), dtype_int);
    const auto qgot = Download(qb, std::size_t{kTokens} * width);
    const auto ggot = Download(gb, std::size_t{kTokens} * width);
    Require(std::memcmp(qgot.data(), qref.data(),
                        qref.size() * sizeof(float)) == 0 &&
                std::memcmp(ggot.data(), gref.data(),
                            gref.size() * sizeof(float)) == 0,
            "the batched " + name +
                " writer's q/gate differs from the single-row writer");
    for (const std::uint32_t p : {5U, 6U}) {
      const std::size_t off = p * row_bytes;
      Require(
          std::memcmp(static_cast<const std::uint8_t*>(
                          static_cast<const void*>(k0.get())) +
                          off,
                      static_cast<const std::uint8_t*>(
                          static_cast<const void*>(rk.get())) +
                          off,
                      row_bytes) == 0 &&
              std::memcmp(static_cast<const std::uint8_t*>(
                              static_cast<const void*>(v0.get())) +
                              off,
                          static_cast<const std::uint8_t*>(
                              static_cast<const void*>(rv.get())) +
                              off,
                          row_bytes) == 0,
          "the batched " + name + " writer differs from the single-row writer");
    }
    {
      const std::size_t off = 9 * row_bytes;
      Require(std::memcmp(static_cast<const std::uint8_t*>(
                              static_cast<const void*>(k1.get())) +
                              off,
                          static_cast<const std::uint8_t*>(
                              static_cast<const void*>(rk.get())) +
                              off,
                          row_bytes) == 0 &&
                  std::memcmp(static_cast<const std::uint8_t*>(
                                  static_cast<const void*>(v1.get())) +
                                  off,
                              static_cast<const std::uint8_t*>(
                                  static_cast<const void*>(rv.get())) +
                                  off,
                              row_bytes) == 0,
              "the batched " + name + " writer differs on the second session");
    }
  }

  // Reader: two sessions over the same logical cache, quantized against its
  // f16 shadow decode, dense and masked.
  constexpr std::uint32_t kRows = 32;
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x51ed270bU, 1.5F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0xb5297a4dU, 0.625F);
  std::fill(kvals.begin(), kvals.begin() + kKvWidth, 0.0F);
  std::fill(vvals.begin(), vvals.begin() + kKvWidth, 0.0F);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
    const int dtype_int = static_cast<int>(dtype);
    const std::size_t row_bytes = RowBytes(dtype);
    const std::string name = Name(dtype);
    DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
    DeviceBuffer<__half> v_f16(kRows * kF16Row / 2);
    DeviceBuffer<__half> k_q(kRows * row_bytes / 2 + 8);
    DeviceBuffer<__half> v_q(kRows * row_bytes / 2 + 8);
    DeviceBuffer<std::uint32_t> pos(kRows);
    Upload(&pos, positions);
    for (int plane = 0; plane < 2; ++plane) {
      DeviceBuffer<float> src(std::size_t{kRows} * kKvWidth);
      Upload(&src, plane == 0 ? kvals : vvals);
      q::StoreKv(src.get(), plane == 0 ? k_f16.get() : v_f16.get(), kRows,
                 kKvWidth, pos.get(), nullptr, 0);
      q::StoreKv(src.get(), plane == 0 ? k_q.get() : v_q.get(), kRows, kKvWidth,
                 pos.get(), nullptr, dtype_int);
    }
    std::vector<std::uint8_t> quant_bytes(std::size_t{kRows} * row_bytes);
    std::vector<__half> shadow_k(std::size_t{kRows} * kKvWidth);
    std::vector<__half> shadow_v(std::size_t{kRows} * kKvWidth);
    for (int plane = 0; plane < 2; ++plane) {
      CheckHip(hipMemcpy(quant_bytes.data(), plane == 0 ? k_q.get() : v_q.get(),
                         quant_bytes.size(), hipMemcpyDeviceToHost),
               "download plane");
      auto& shadow = plane == 0 ? shadow_k : shadow_v;
      for (std::uint32_t r = 0; r < kRows; ++r) {
        const std::vector<std::uint8_t> row(
            quant_bytes.begin() + r * row_bytes,
            quant_bytes.begin() + (r + 1) * row_bytes);
        const auto decoded = DecodeRow(row, dtype);
        std::memcpy(&shadow[std::size_t{r} * kKvWidth], decoded.data(),
                    kKvWidth * sizeof(__half));
      }
    }
    DeviceBuffer<__half> k_shadow(shadow_k.size());
    DeviceBuffer<__half> v_shadow(shadow_v.size());
    Upload(&k_shadow, shadow_k);
    Upload(&v_shadow, shadow_v);
    DeviceBuffer<std::uint32_t> rstart0(1), rstart1(1);
    const std::uint32_t rs0 = 24, rs1 = 26;
    CheckHip(hipMemcpy(rstart0.get(), &rs0, sizeof(rs0), hipMemcpyHostToDevice),
             "rstart0");
    CheckHip(hipMemcpy(rstart1.get(), &rs1, sizeof(rs1), hipMemcpyHostToDevice),
             "rstart1");
    std::vector<q::AttentionBatchRow> rrows_host = {
        {rstart0.get(), 0, 0}, {rstart0.get(), 1, 0}, {rstart1.get(), 0, 1}};
    DeviceBuffer<q::AttentionBatchRow> rrows(kTokens);
    Upload(&rrows, rrows_host);
    const auto make_sessions = [&](__half* k, __half* v,
                                   q::AttentionBatchSession* out) {
      out[0] = {k, v, nullptr, nullptr, nullptr, nullptr, 0, 0};
      out[1] = {k, v, nullptr, nullptr, nullptr, nullptr, 0, 0};
    };
    q::AttentionBatchSession q_sessions_host[2];
    q::AttentionBatchSession f16_sessions_host[2];
    make_sessions(k_q.get(), v_q.get(), q_sessions_host);
    make_sessions(k_shadow.get(), v_shadow.get(), f16_sessions_host);
    DeviceBuffer<q::AttentionBatchSession> q_sessions(2);
    DeviceBuffer<q::AttentionBatchSession> f16_sessions(2);
    Upload(&q_sessions, std::vector(q_sessions_host, q_sessions_host + 2));
    Upload(&f16_sessions,
           std::vector(f16_sessions_host, f16_sessions_host + 2));
    const q::AttentionBatchTable q_table{rrows.get(), q_sessions.get()};
    const q::AttentionBatchTable f16_table{rrows.get(), f16_sessions.get()};
    const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
    std::uint32_t mask_union = 0;
    for (const std::uint32_t block : {0U, 2U, 5U, 7U, 11U, 13U})
      mask_union |= 1U << (block % 32);
    std::vector<std::uint32_t> mask(std::size_t{kTokens} * mask_words, 0);
    for (std::uint32_t t = 0; t < kTokens; ++t)
      std::fill_n(mask.begin() + std::ptrdiff_t{t * mask_words}, mask_words,
                  mask_union);
    DeviceBuffer<std::uint32_t> maskb(mask.size());
    Upload(&maskb, mask);
    const std::uint32_t q_width = kHeads * kDim;
    std::vector<float> qv =
        MakeValues(std::size_t{kTokens} * q_width, 0x2545f491U, 1.0F);
    DeviceBuffer<float> rqb(qv.size());
    Upload(&rqb, qv);
    DeviceBuffer<float> partials(std::size_t{kTokens} * kHeads * (kDim + 2));
    DeviceBuffer<std::uint32_t> lists(std::size_t{kTokens} * (kRows / kRatio));
    DeviceBuffer<std::uint32_t> counts(kTokens);
    const auto read_batch = [&](const q::AttentionBatchTable& table, int which,
                                bool masked) {
      DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
      q::AttentionBatch(rqb.get(), masked ? maskb.get() : nullptr, mask_words,
                        out.get(), partials.get(), 1, kTokens, kHeads, kKvHeads,
                        kDim, kRatio, masked ? lists.get() : nullptr,
                        masked ? counts.get() : nullptr,
                        masked ? kRows / kRatio : 0, 0, table, which, nullptr);
      CheckHip(hipDeviceSynchronize(), "AttentionBatch");
      return Download(out, std::size_t{kTokens} * q_width);
    };
    for (const bool masked : {false, true}) {
      const auto from_quant = read_batch(q_table, dtype_int, masked);
      const auto from_shadow = read_batch(f16_table, 0, masked);
      Require(std::memcmp(from_quant.data(), from_shadow.data(),
                          from_quant.size() * sizeof(float)) == 0,
              "the batched " + name +
                  " reader disagrees with the documented decode");
      if (g_verbose)
        std::printf("%s batch reader: %s, %zu values bit-identical\n",
                    name.c_str(), masked ? "masked" : "dense",
                    from_quant.size());
    }
  }
}

template<typename Fn>
void Refuses(const char* what, Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument&) {
    return;
  }
  throw std::runtime_error(std::string{what} + " was accepted");
}

void GuardChecks() {
  Refuses("StoreKv unknown storage", [] {
    q::StoreKv(nullptr, nullptr, 0, kKvWidth, nullptr, nullptr, 3);
  });
  Refuses("StoreKv misaligned Q6_0 row", [] {
    q::StoreKv(nullptr, nullptr, 0, 96, nullptr, nullptr,
               static_cast<int>(qfn::KvDtype::kQ6_0));
  });
  Refuses("Attention unknown storage", [] {
    q::Attention(nullptr, nullptr, nullptr, nullptr, 0, nullptr, nullptr, 1, 1,
                 nullptr, 24, 2, kDim, kRatio, nullptr, nullptr, nullptr, 0, 0,
                 false, nullptr, nullptr, 3);
  });
  Refuses("AttentionBatch unknown storage", [] {
    const q::AttentionBatchTable table{nullptr, nullptr};
    q::AttentionBatch(nullptr, nullptr, 0, nullptr, nullptr, 1, 1, 24, 2, kDim,
                      kRatio, nullptr, nullptr, 0, 0, table, 3, nullptr);
  });
  Refuses("WmmaCausalAttention unknown storage", [] {
    q::WmmaCausalAttention(nullptr, nullptr, nullptr, nullptr, nullptr, 0,
                           nullptr, 0, 0, 24, kKvHeads, kDim, kRatio, nullptr,
                           false, 3);
  });
  Refuses("RerotateKeys unknown storage", [] {
    qfn::YarnRope off;
    q::RerotateKeys(nullptr, nullptr, 0, 1, kKvHeads, kDim, 64, 1, 10000.0F,
                    nullptr, off, off, nullptr, 3);
  });
  Refuses("PrepareAttention zero-row unknown storage", [] {
    q::PrepareAttention(nullptr, 2 * (24 + kKvHeads) * kDim, nullptr, nullptr,
                        nullptr, nullptr, nullptr, nullptr, 0, 24, kKvHeads,
                        kDim, 64, nullptr, 10000.0F, 1e-5F, nullptr, nullptr,
                        false, qfn::YarnRope{}, 3);
  });
  Refuses("PrepareAttentionBatch zero-row unknown storage", [] {
    const q::AttentionBatchTable table{nullptr, nullptr};
    q::PrepareAttentionBatch(nullptr, 2 * (24 + kKvHeads) * kDim, nullptr,
                             nullptr, nullptr, nullptr, 0, 24, kKvHeads, kDim,
                             64, 10000.0F, 1e-5F, table, 3, nullptr);
  });
  Refuses("RerotateKeys zero-row unknown storage", [] {
    qfn::YarnRope off;
    q::RerotateKeys(nullptr, nullptr, 0, 0, kKvHeads, kDim, 64, 1, 10000.0F,
                    nullptr, off, off, nullptr, 3);
  });
}

}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--verbose")
      g_verbose = true;
    else {
      std::fprintf(stderr, "usage: %s [--verbose]\n", argv[0]);
      return 2;
    }
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    // 77 keeps a CTest registration honest (SKIP_RETURN_CODE).
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  try {
    GuardChecks();
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
      RowFormat(dtype);
      std::printf(
          "PASS row format (%s): scales, saturation, bounds, fixed "
          "point\n",
          Name(dtype).c_str());
    }
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
      DecodeReader(24, dtype);
      DecodeReader(16, dtype);
    }
    std::printf(
        "PASS decode reader: q8_0 and q6_0 equal the documented f16 "
        "decode bit for bit\n");
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
      PrefillReader(24, dtype);
      PrefillReader(16, dtype);
    }
    std::printf(
        "PASS prefill reader: q8_0 and q6_0 equal the documented f16 "
        "decode bit for bit\n");
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0}) {
      RankReader(dtype);
      RankWriter(dtype);
    }
    std::printf(
        "PASS TP-rank readers and writers: q8_0 and q6_0 equal the documented "
        "f16 decode bit for bit\n");
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0})
      Writers(dtype);
    std::printf("PASS writers: PrepareAttention rows within half a step\n");
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0})
      RawKeysPath(dtype);
    std::printf(
        "PASS raw-key preparation: Q/gate/K/V unchanged and indexer ring "
        "exact\n");
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kQ6_0})
      Rerotate(dtype);
    std::printf(
        "PASS rerotate: quantized K caches re-encode within half a "
        "step\n");
    BatchPaths();
    std::printf(
        "PASS batch: PrepareAttentionBatch and AttentionBatch match "
        "the single-row path\n");
    std::printf("PASS: quantized K/V storage (q8_0, q6_0), every phase\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}

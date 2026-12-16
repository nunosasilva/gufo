// GPU test of the qwen4exp trunk's Q8_0 K/V rows (kv_layout.hpp).
//
//   qwen4exp_kv_storage_test [--verbose]
//
// The engine stores one row per (full-attention layer, token): the model's two
// KV heads of 256 values, 1,024 B as f16 or 544 B as Q8_0 ([16 fp16
// scales][512 int8]). Three things have to hold, and each phase pins one:
//
// 1. Row format. StoreKv quantizes synthetic rows; the row's scales must sit at
//    bytes [0, 32) and its codes at [32, 544), every block whose values are not
//    all zero must quantize its largest magnitude to +-127, every scale must be
//    finite and non-negative, and a dequantize-then-requantize of the stored
//    values must return the same codes (the writer divides by the scale it
//    keeps, so the round trip is a fixed point).
//
// 2. Readers dequantize exactly as documented. This phase builds one synthetic
//    cache, encodes it to Q8_0 rows, and decodes those rows into an f16 shadow
//    cache with a host implementation written from kv_layout.hpp's description
//    -- not from the production helpers. The Q8_0 attention kernels over the
//    quantized cache and the f16 kernels over the shadow cache must agree *bit
//    for bit*: same arguments, same logical values, one instruction path. A
//    wrong scale index, head offset, quant stride or dequantize rounding
//    cannot pass. Both reader kernels are covered: `Attention` (decode and
//    narrow batches, dense and block-sparse) and `WmmaCausalAttention`
//    (prefill, masked and dense).
//
// 3. Writers and re-rotations. `PrepareAttention` writes K after RoPE and V
//    from the raw projection; its Q8_0 rows must dequantize to within the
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
constexpr std::size_t kF16Row = qfn::KvRowBytes(kKvWidth, qfn::KvDtype::kF16);

static_assert(kF16Row == 1024);
static_assert(kQ8Row == 544, "16 scales then 512 codes");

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

/// Decodes one Q8_0 row into f16, from kv_layout.hpp's description only: the
/// scales are the first `512 / 32` fp16 values of the row and the codes follow
/// them, one int8 per value; a value is `q * d` through one f16 rounding.
std::vector<__half> DecodeRow(const std::vector<std::uint8_t>& row) {
  std::vector<__half> out(kKvWidth);
  const auto* scales = reinterpret_cast<const __half*>(row.data());
  const std::uint8_t* codes =
      row.data() + kKvWidth / qfn::kKvQ8Group * qfn::kKvQ8ScaleBytes;
  for (std::uint32_t i = 0; i < kKvWidth; ++i) {
    // One f16 rounding of q * d: an exact int8 times an f16, in f16.
    out[i] =
        __float2half_rn(static_cast<float>(static_cast<std::int8_t>(codes[i])) *
                        __half2float(scales[i / qfn::kKvQ8Group]));
  }
  return out;
}

/// A device cache of `rows` rows of `kv_width` values, uploaded row by row.
struct Cache {
  DeviceBuffer<__half> f16;
  DeviceBuffer<__half> q8;
  explicit Cache(std::size_t rows)
      : f16(rows * kF16Row / 2), q8(rows * kQ8Row / 2 + 8) {}
};

std::vector<__half> ToHalfRow(const std::vector<float>& values) {
  std::vector<__half> row(values.size());
  for (std::size_t i = 0; i < values.size(); ++i)
    row[i] = __float2half_rn(values[i]);
  return row;
}

// ---------------------------------------------------------------------------
// Phase 1: the row format StoreKv writes.
// ---------------------------------------------------------------------------
void RowFormat() {
  constexpr std::size_t kRows = 7;
  // Rows, by the regime each one's first block exercises:
  constexpr std::size_t kZeroRow = 1;   // an all-zero block: scale 0
  constexpr std::size_t kFullRow = 2;   // an in-range block: |code| reaches 127
  constexpr std::size_t kClampRow = 3;  // amax 1e5: the scale clamps to 515.5
  // amax 1e9: `1e9 / 127` is past f16's range, so the *quotient* is what the
  // clamp has to catch. Rounding first overflowed the scale to zero and wiped
  // the block; clamped first, this block saturates like kClampRow.
  constexpr std::size_t kWideRow = 5;
  // A non-finite block: the only case that still stores a zero scale.
  constexpr std::size_t kFallbackRow = 4;
  std::vector<float> values = MakeValues(kRows * kKvWidth, 0x9e3779b9U, 3.0F);
  std::fill(values.begin() + kZeroRow * kKvWidth,
            values.begin() + (kZeroRow + 1) * kKvWidth, 0.0F);
  for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i)
    values[kFullRow * kKvWidth + i] = 1000.0F + static_cast<float>(i);
  // 1e5 / 127 = 787 is a representable f16, so the scale survives rounding and
  // only the clamp to 515.5 applies: the block saturates at 127 * 515.5 =
  // 65,468, inside f16's range, rather than overflowing. Whole rows, so every
  // block of each row is in the same regime.
  std::fill(values.begin() + kClampRow * kKvWidth,
            values.begin() + (kClampRow + 1) * kKvWidth, 1.0e5F);
  std::fill(values.begin() + kWideRow * kKvWidth,
            values.begin() + (kWideRow + 1) * kKvWidth, 1.0e9F);
  // Infinite values have no scale at all: the writer stores a zero scale and
  // zero codes, and the block decodes as zero rather than as NaN.
  std::fill(values.begin() + kFallbackRow * kKvWidth,
            values.begin() + (kFallbackRow + 1) * kKvWidth,
            std::numeric_limits<float>::infinity());
  std::vector<std::uint32_t> positions = {0, 1, 2, 3, 4, 5, 6};

  DeviceBuffer<float> src(values.size());
  DeviceBuffer<std::uint32_t> pos(positions.size());
  Upload(&src, values);
  Upload(&pos, positions);
  DeviceBuffer<__half> cache(kRows * kQ8Row / 2 + 8);
  q::StoreKv(src.get(), cache.get(), static_cast<std::uint32_t>(kRows),
             kKvWidth, pos.get(), nullptr,
             static_cast<int>(qfn::KvDtype::kQ8_0));
  CheckHip(hipDeviceSynchronize(), "StoreKv");

  std::vector<std::uint8_t> bytes(kRows * kQ8Row);
  CheckHip(hipMemcpy(bytes.data(), cache.get(), kRows * kQ8Row,
                     hipMemcpyDeviceToHost),
           "download rows");

  double worst = 0.0;
  for (std::size_t r = 0; r < kRows; ++r) {
    std::vector<std::uint8_t> row(bytes.begin() + r * kQ8Row,
                                  bytes.begin() + (r + 1) * kQ8Row);
    const auto* scales = reinterpret_cast<const __half*>(row.data());
    const std::uint8_t* codes =
        row.data() + kKvWidth / qfn::kKvQ8Group * qfn::kKvQ8ScaleBytes;
    const std::vector<__half> decoded = DecodeRow(row);
    for (std::uint32_t b = 0; b < kKvWidth / qfn::kKvQ8Group; ++b) {
      float amax = 0.0F;
      for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i)
        amax = std::max(
            amax, std::fabs(values[r * kKvWidth + b * qfn::kKvQ8Group + i]));
      const float d = __half2float(scales[b]);
      Require(std::isfinite(d) && d >= 0.0F, "a stored scale is not finite");
      if (amax == 0.0F) {
        Require(d == 0.0F, "an all-zero block stored a non-zero scale");
        continue;
      }
      std::int32_t peak = 0;
      for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i)
        peak =
            std::max(peak, std::abs(static_cast<int>(static_cast<std::int8_t>(
                               codes[b * qfn::kKvQ8Group + i]))));
      // Every decoded value must stay finite and inside f16's range.
      for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i) {
        const float got = __half2float(decoded[b * qfn::kKvQ8Group + i]);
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
      // full scale, which is the assertion that ties d = amax / 127 to a
      // saturated code.
      Require(peak == 127, "a non-zero block did not reach full scale");
      if (r == kClampRow || r == kWideRow) {
        // Clamped: saturates at 127 * kKvQ8MaxScale, still inside f16. The
        // wide row is the case that used to decode as exactly zero.
        const float saturated = __half2float(decoded[b * qfn::kKvQ8Group]);
        Require(saturated > 60000.0F,
                "a clamped block did not saturate against the clamp");
        Require(d == qfn::kKvQ8MaxScale,
                "a clamped block did not store the clamped scale");
        continue;
      }
      for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i) {
        const float want = values[r * kKvWidth + b * qfn::kKvQ8Group + i];
        worst = std::max(
            worst, static_cast<double>(std::fabs(
                       __half2float(decoded[b * qfn::kKvQ8Group + i]) - want)));
        Require(std::fabs(__half2float(decoded[b * qfn::kKvQ8Group + i]) -
                          want) <= d * 0.5F + 1e-3F,
                "a stored value exceeds half a step of its scale");
      }
    }
    // A dequantize-then-requantize returns the same codes: the writer divided
    // by the scale it kept, so the round trip is a fixed point.
    std::vector<float> again(kKvWidth);
    for (std::uint32_t i = 0; i < kKvWidth; ++i)
      again[i] = __half2float(decoded[i]);
    DeviceBuffer<float> resrc(kKvWidth);
    DeviceBuffer<std::uint32_t> repos(1);
    const std::uint32_t zero = 0;
    Upload(&resrc, again);
    CheckHip(hipMemcpy(repos.get(), &zero, sizeof(zero), hipMemcpyHostToDevice),
             "position");
    DeviceBuffer<__half> recache(kQ8Row / 2 + 8);
    q::StoreKv(resrc.get(), recache.get(), 1, kKvWidth, repos.get(), nullptr,
               static_cast<int>(qfn::KvDtype::kQ8_0));
    CheckHip(hipDeviceSynchronize(), "StoreKv again");
    std::vector<std::uint8_t> requant(kQ8Row);
    CheckHip(
        hipMemcpy(requant.data(), recache.get(), kQ8Row, hipMemcpyDeviceToHost),
        "download requantized");
    Require(std::memcmp(requant.data(), row.data(), kQ8Row) == 0,
            "requantizing a decoded row changed it");
  }
  if (g_verbose)
    std::printf("row format: %zu rows, worst |error| %.6f\n", kRows, worst);
}

// ---------------------------------------------------------------------------
// Phase 2a: the per-token reader, with and without a sparse selection.
// ---------------------------------------------------------------------------
void DecodeReader(std::uint32_t heads) {
  constexpr std::uint32_t kRows = 96;
  const std::uint32_t q_width = heads * kDim;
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
  DeviceBuffer<__half> k_q8(kRows * kQ8Row / 2 + 8);
  DeviceBuffer<__half> v_q8(kRows * kQ8Row / 2 + 8);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&pos, positions);
  const auto store = [&](const std::vector<float>& values, __half* f16,
                         __half* q8) {
    DeviceBuffer<float> src(values.size());
    Upload(&src, values);
    q::StoreKv(src.get(), f16, kRows, kKvWidth, pos.get(), nullptr,
               static_cast<int>(qfn::KvDtype::kF16));
    q::StoreKv(src.get(), q8, kRows, kKvWidth, pos.get(), nullptr,
               static_cast<int>(qfn::KvDtype::kQ8_0));
  };
  store(kvals, k_f16.get(), k_q8.get());
  store(vvals, v_f16.get(), v_q8.get());

  // The shadow: the documented decode of the Q8_0 rows, in f16, per plane.
  std::vector<__half> shadow_k(kRows * kKvWidth);
  std::vector<__half> shadow_v(kRows * kKvWidth);
  std::vector<std::uint8_t> q8_bytes(kRows * kQ8Row);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(q8_bytes.data(), plane == 0 ? k_q8.get() : v_q8.get(),
                       q8_bytes.size(), hipMemcpyDeviceToHost),
             "download plane");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(q8_bytes.begin() + r * kQ8Row,
                                          q8_bytes.begin() + (r + 1) * kQ8Row);
      const auto decoded = DecodeRow(row);
      std::memcpy(&shadow[std::size_t{r} * kKvWidth], decoded.data(),
                  kKvWidth * sizeof(__half));
    }
  }
  DeviceBuffer<__half> k_shadow(shadow_k.size());
  DeviceBuffer<__half> v_shadow(shadow_v.size());
  Upload(&k_shadow, shadow_k);
  Upload(&v_shadow, shadow_v);

  const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
  // A genuinely sparse mask: blocks 0, 2, 5, 7, 11 and 13 visible, every other
  // block hidden. Key 0 (block 0) stays visible for every row, so no row's
  // softmax is empty. `dense_extent` is 0, so the kernel takes the list walk
  // rather than ignoring the mask (it ignores it while `n_kv <= dense_extent`).
  std::vector<std::uint32_t> starts_of(3);
  std::uint32_t mask_union = 0;
  for (const std::uint32_t block : {0U, 2U, 5U, 7U, 11U, 13U})
    mask_union |= 1U << (block % 32);
  // Rows sit at positions 24..26, so each sees keys across blocks 0..6 and a
  // mask that hides blocks 1, 3 and 4 must change the result.
  // One row of words per token the phase runs; the kernel indexes
  // `mask + t * mask_words`, so a short buffer is an out-of-bounds read that
  // both arms make identically and no comparison could catch.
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
    // Two splits exercise the partial/merge path over quantized rows; both
    // runs take it, so the comparison stays bit for bit.
    for (const std::uint32_t splits : {1U, 2U}) {
      DeviceBuffer<float> partials(
          splits > 1 ? std::size_t{tokens} * heads * splits * (kDim + 2) : 1);
      const auto run = [&](const __half* k, const __half* v, int dtype,
                           bool sparse, bool use_lists) {
        DeviceBuffer<float> out(std::size_t{tokens} * q_width);
        q::Attention(qb.get(), k, v, sparse ? maskb.get() : nullptr, mask_words,
                     out.get(), splits > 1 ? partials.get() : nullptr, splits,
                     tokens, startb.get(), heads, kKvHeads, kDim, kRatio,
                     nullptr, use_lists ? listsb.get() : nullptr,
                     use_lists ? countsb.get() : nullptr,
                     use_lists ? kRows / kRatio : 0,
                     // `dense_extent` decides whether the kernel reads the
                     // mask at all (`words = n_kv <= dense_extent ? nullptr :
                     // mask`), so the dense arm passes the whole cache and the
                     // sparse arm 0: same buffers, different walk.
                     sparse ? 0 : kRows, dtype);
        CheckHip(hipDeviceSynchronize(), "Attention");
        return Download(out, std::size_t{tokens} * q_width);
      };
      // `run` selects the walk the way the engine does: `sparse` passes the
      // mask and zeroes `dense_extent`, `use_lists` selects the block-list
      // walk. An unsplit pass has the mask but *no* lists
      // (`DefaultAttention`: `split ? s_.attn_lists : nullptr`), so it walks
      // the raw mask -- a combination no list-arm run reaches.
      struct Arm {
        const char* what;
        std::vector<float> q8;
        std::vector<float> shadow;
      };
      const std::array<Arm, 3> arms = {{
          {"dense", run(k_q8.get(), v_q8.get(), 1, false, true),
           run(k_shadow.get(), v_shadow.get(), 0, false, true)},
          {"block-list", run(k_q8.get(), v_q8.get(), 1, true, true),
           run(k_shadow.get(), v_shadow.get(), 0, true, true)},
          {"raw-mask", run(k_q8.get(), v_q8.get(), 1, true, false),
           run(k_shadow.get(), v_shadow.get(), 0, true, false)},
      }};
      for (const Arm& arm : arms)
        for (std::size_t i = 0; i < arm.q8.size(); ++i)
          Require(std::memcmp(&arm.q8[i], &arm.shadow[i], sizeof(float)) == 0,
                  std::string{"the Q8_0 "} + arm.what +
                      " reader disagrees with the documented decode");
      // Each masked walk must have *changed* something, or it is the dense run
      // wearing a mask.
      for (std::size_t a = 1; a < arms.size(); ++a) {
        bool differs = false;
        for (std::size_t i = 0; i < arms[0].q8.size(); ++i)
          differs = differs || arms[0].q8[i] != arms[a].q8[i];
        Require(differs,
                std::string{"the "} + arms[a].what + " walk changed nothing");
      }
      if (g_verbose)
        std::printf(
            "decode reader: %u heads, %u tokens, %u split(s), dense + "
            "block-list + raw-mask %zu values bit-identical, both masked walks "
            "differ\n",
            heads, tokens, splits, arms[0].q8.size());
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 2b: the prefill reader (WMMA), masked and dense.
// ---------------------------------------------------------------------------
void PrefillReader(std::uint32_t heads) {
  constexpr std::uint32_t kRows = 128;
  const std::uint32_t q_width = heads * kDim;
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x68e31da4U, 1.25F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x31f2a9c7U, 0.5F);
  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> v_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> k_q8(kRows * kQ8Row / 2 + 8);
  DeviceBuffer<__half> v_q8(kRows * kQ8Row / 2 + 8);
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
    q::StoreKv(src.get(), plane == 0 ? k_q8.get() : v_q8.get(), kRows, kKvWidth,
               pos.get(), nullptr, 1);
  }
  std::vector<std::uint8_t> q8_bytes(kRows * kQ8Row);
  std::vector<__half> shadow_k(kRows * kKvWidth), shadow_v(kRows * kKvWidth);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(q8_bytes.data(), plane == 0 ? k_q8.get() : v_q8.get(),
                       q8_bytes.size(), hipMemcpyDeviceToHost),
             "download");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(q8_bytes.begin() + r * kQ8Row,
                                          q8_bytes.begin() + (r + 1) * kQ8Row);
      const auto decoded = DecodeRow(row);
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

  const auto run = [&](const __half* k, const __half* v, int dtype,
                       bool masked) {
    DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
    const bool ok = q::WmmaCausalAttention(
        qb.get(), gb.get(), k, v, masked ? maskb.get() : nullptr,
        masked ? mask_words : 0, out.get(), kTokens, 0, heads, kKvHeads, kDim,
        kRatio, nullptr, false, dtype);
    Require(ok, "WmmaCausalAttention reported an unsupported geometry");
    CheckHip(hipDeviceSynchronize(), "WmmaCausalAttention");
    return Download(out, std::size_t{kTokens} * q_width);
  };
  for (const bool masked : {false, true}) {
    const auto from_q8 = run(k_q8.get(), v_q8.get(), 1, masked);
    const auto from_shadow = run(k_shadow.get(), v_shadow.get(), 0, masked);
    for (std::size_t i = 0; i < from_q8.size(); ++i)
      Require(std::memcmp(&from_q8[i], &from_shadow[i], sizeof(float)) == 0,
              "the Q8_0 prefill reader disagrees with the documented decode");
    if (g_verbose)
      std::printf("prefill reader: %u heads, %s, %zu values bit-identical\n",
                  heads, masked ? "masked" : "dense", from_q8.size());
  }
}

// ---------------------------------------------------------------------------
// Phase 3a: the writers (PrepareAttention: RoPE for K, raw rows for V).
// ---------------------------------------------------------------------------
void Writers() {
  constexpr std::uint32_t kTokens = 6;
  constexpr std::uint32_t kRotary = 64;
  constexpr std::uint32_t kHeads = 16;
  const std::size_t width = std::size_t{kHeads} * kDim;
  const std::size_t stride = 2 * (kHeads + kKvHeads) * kDim;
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
  DeviceBuffer<__half> k_q8(kTokens * kQ8Row / 2 + 8);
  DeviceBuffer<__half> v_q8(kTokens * kQ8Row / 2 + 8);

  const auto write = [&](__half* k, __half* v, int dtype) {
    const bool ok = q::PrepareAttention(
        packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
        gammab.get(), qb.get(), gateb.get(), k, v, kTokens, kHeads, kKvHeads,
        kDim, kRotary, posb.get(), 10000.0F, 1e-6F, nullptr, nullptr, true, {},
        dtype);
    Require(ok, "PrepareAttention refused the geometry");
    CheckHip(hipDeviceSynchronize(), "PrepareAttention");
  };
  write(k_f16.get(), v_f16.get(), 0);
  write(k_q8.get(), v_q8.get(), 1);
  // Decode and short verification batches take PrepareAttentionKernel<1>, a
  // second instantiation with its own block decomposition: the same inputs
  // must still produce the wide kernel's rows.
  for (const std::uint32_t rows : {1U, 3U}) {
    const auto narrow = [&](__half* k, __half* v, int dtype) {
      const bool ok = q::PrepareAttention(
          packedb.get(), static_cast<std::uint32_t>(stride), gammab.get(),
          gammab.get(), qb.get(), gateb.get(), k, v, rows, kHeads, kKvHeads,
          kDim, kRotary, posb.get(), 10000.0F, 1e-6F, nullptr, nullptr, false,
          {}, dtype);
      Require(ok, "PrepareAttention refused the narrow geometry");
      CheckHip(hipDeviceSynchronize(), "PrepareAttention narrow");
    };
    DeviceBuffer<__half> nk_f16(kTokens * kF16Row / 2);
    DeviceBuffer<__half> nv_f16(kTokens * kF16Row / 2);
    DeviceBuffer<__half> nk_q8(kTokens * kQ8Row / 2 + 8);
    DeviceBuffer<__half> nv_q8(kTokens * kQ8Row / 2 + 8);
    narrow(nk_f16.get(), nv_f16.get(), 0);
    narrow(nk_q8.get(), nv_q8.get(), 1);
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
    std::vector<std::uint8_t> narrow_q8(rows * kQ8Row);
    std::vector<std::uint8_t> wide_q8(rows * kQ8Row);
    CheckHip(hipMemcpy(narrow_q8.data(), nk_q8.get(), narrow_q8.size(),
                       hipMemcpyDeviceToHost),
             "download narrow q8 K");
    CheckHip(hipMemcpy(wide_q8.data(), k_q8.get(), wide_q8.size(),
                       hipMemcpyDeviceToHost),
             "download wide q8 K");
    Require(
        std::memcmp(narrow_q8.data(), wide_q8.data(), narrow_q8.size()) == 0,
        "the narrow Q8_0 K writer differs from the wide one");
    // The value plane too: decode fills it from the raw projection rather than
    // from a rotated row, so it takes its own path through the writer.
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
    std::vector<std::uint8_t> narrow_q8_v(rows * kQ8Row);
    std::vector<std::uint8_t> wide_q8_v(rows * kQ8Row);
    CheckHip(hipMemcpy(narrow_q8_v.data(), nv_q8.get(), narrow_q8_v.size(),
                       hipMemcpyDeviceToHost),
             "download narrow q8 V");
    CheckHip(hipMemcpy(wide_q8_v.data(), v_q8.get(), wide_q8_v.size(),
                       hipMemcpyDeviceToHost),
             "download wide q8 V");
    Require(std::memcmp(narrow_q8_v.data(), wide_q8_v.data(),
                        narrow_q8_v.size()) == 0,
            "the narrow Q8_0 V writer differs from the wide one");
  }

  std::vector<__half> f16_k(kTokens * kKvWidth), f16_v(kTokens * kKvWidth);
  CheckHip(hipMemcpy(f16_k.data(), k_f16.get(), kTokens * kF16Row,
                     hipMemcpyDeviceToHost),
           "download f16 K");
  CheckHip(hipMemcpy(f16_v.data(), v_f16.get(), kTokens * kF16Row,
                     hipMemcpyDeviceToHost),
           "download f16 V");
  std::vector<std::uint8_t> q8_k(kTokens * kQ8Row), q8_v(kTokens * kQ8Row);
  CheckHip(
      hipMemcpy(q8_k.data(), k_q8.get(), q8_k.size(), hipMemcpyDeviceToHost),
      "download q8 K");
  CheckHip(
      hipMemcpy(q8_v.data(), v_q8.get(), q8_v.size(), hipMemcpyDeviceToHost),
      "download q8 V");

  double worst = 0.0;
  for (std::uint32_t t = 0; t < kTokens; ++t) {
    for (int plane = 0; plane < 2; ++plane) {
      const auto& quantized = plane == 0 ? q8_k : q8_v;
      const auto& halves = plane == 0 ? f16_k : f16_v;
      const std::vector<std::uint8_t> row(quantized.begin() + t * kQ8Row,
                                          quantized.begin() + (t + 1) * kQ8Row);
      const auto decoded = DecodeRow(row);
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
    std::printf("writers: %u tokens, worst |q8 - f16| %.6f\n", kTokens, worst);
}

// ---------------------------------------------------------------------------
// Phase 3b: RerotateKeys on a quantized cache.
// ---------------------------------------------------------------------------
void Rerotate() {
  constexpr std::uint32_t kRows = 8;
  constexpr std::uint32_t kHeadsPerRow = kKvHeads;
  constexpr std::uint32_t kRotary = 64;
  std::vector<float> kv =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x4815e2abU, 2.0F);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r * 3;
  DeviceBuffer<float> src(kv.size());
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&src, kv);
  Upload(&pos, positions);
  DeviceBuffer<__half> k_q8(kRows * kQ8Row / 2 + 8);
  q::StoreKv(src.get(), k_q8.get(), kRows, kKvWidth, pos.get(), nullptr, 1);
  // The reference is the *same* input the Q8_0 kernel will read: the decoded
  // rows, stored as f16. Rotating that cache and rotating the quantized cache
  // then differ only by the re-encode's own rounding, which is what this phase
  // bounds -- rotating the raw f32 rows instead would add the input's
  // quantization error and prove nothing.
  std::vector<std::uint8_t> stored(kRows * kQ8Row);
  CheckHip(hipMemcpy(stored.data(), k_q8.get(), stored.size(),
                     hipMemcpyDeviceToHost),
           "download stored rows");
  std::vector<float> decoded_f32(kRows * kKvWidth);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(stored.begin() + r * kQ8Row,
                                        stored.begin() + (r + 1) * kQ8Row);
    const auto decoded = DecodeRow(row);
    for (std::uint32_t i = 0; i < kKvWidth; ++i)
      decoded_f32[std::size_t{r} * kKvWidth + i] = __half2float(decoded[i]);
  }
  DeviceBuffer<float> refsrc(decoded_f32.size());
  Upload(&refsrc, decoded_f32);
  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  q::StoreKv(refsrc.get(), k_f16.get(), kRows, kKvWidth, pos.get(), nullptr, 0);

  // A YaRN factor adopted mid-session: re-rotate both caches from off to on.
  // `low`/`high` name the ramped rotary pairs and `inv_factor` is 1 / factor.
  qfn::YarnRope to;
  to.enabled = 1;
  to.low = 8.0F;
  to.high = 32.0F;
  to.inv_factor = 0.5F;
  to.mscale = 1.0F;
  qfn::YarnRope off;
  q::RerotateKeys(k_f16.get(), k_f16.get(), 0, kRows, kHeadsPerRow, kDim,
                  kRotary, 1, 10000.0F, nullptr, off, to, nullptr, 0);
  q::RerotateKeys(k_q8.get(), k_q8.get(), 0, kRows, kHeadsPerRow, kDim, kRotary,
                  1, 10000.0F, nullptr, off, to, nullptr, 1);
  CheckHip(hipDeviceSynchronize(), "RerotateKeys");

  std::vector<__half> f16_rows(kRows * kKvWidth);
  CheckHip(hipMemcpy(f16_rows.data(), k_f16.get(), kRows * kF16Row,
                     hipMemcpyDeviceToHost),
           "download re-rotated f16");
  std::vector<std::uint8_t> q8_rows(kRows * kQ8Row);
  CheckHip(hipMemcpy(q8_rows.data(), k_q8.get(), q8_rows.size(),
                     hipMemcpyDeviceToHost),
           "download re-rotated q8");
  double worst = 0.0;
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(q8_rows.begin() + r * kQ8Row,
                                        q8_rows.begin() + (r + 1) * kQ8Row);
    const auto decoded = DecodeRow(row);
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
    std::printf("rerotate: %u rows, worst |q8 - f16| %.6f\n", kRows, worst);
}

// ---------------------------------------------------------------------------
// Phase 4: the batched decode path (AttentionBatchTable, kRows kernels).
// Upstream added PrepareAttentionBatch/AttentionBatch for multi-session
// decode; both touch trunk K/V rows and must take the same Q8_0 layout.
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

  // Two sessions, three rows: positions 5, 6 (session 0) and 9 (session 1).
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
  // <1, false, true, dtype>. prefill=true would launch <4, false, false, dtype>
  // instead, whose f16 q/gate normalization is not bitwise-stable against the
  // one-head kernel under fast-math (a few ulp on ROCm 10.2); the batched
  // decode path replaces the one-head single-row kernel, not the wide one.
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
  for (const int dtype : {0, 1}) {
    const bool q8 = dtype == 1;
    const std::size_t row_bytes = q8 ? kQ8Row : kF16Row;
    const std::size_t words = kCacheRows * row_bytes / sizeof(__half);
    DeviceBuffer<__half> k0(words), v0(words), k1(words), v1(words);
    DeviceBuffer<__half> rk(words), rv(words);
    write_batch(k0.get(), v0.get(), k1.get(), v1.get(), dtype);
    const auto [qref, gref] = write_single(rk.get(), rv.get(), dtype);
    const auto qgot = Download(qb, std::size_t{kTokens} * width);
    const auto ggot = Download(gb, std::size_t{kTokens} * width);
    Require(std::memcmp(qgot.data(), qref.data(),
                        qref.size() * sizeof(float)) == 0 &&
                std::memcmp(ggot.data(), gref.data(),
                            gref.size() * sizeof(float)) == 0,
            "the batched writer's q/gate differs from the single-row writer");
    for (const std::uint32_t p : {5U, 6U}) {
      const std::size_t off = p * row_bytes;
      Require(std::memcmp(static_cast<const std::uint8_t*>(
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
              "the batched Q8_0/f16 writer differs from the single-row writer");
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
              "the batched Q8_0/f16 writer differs on the second session");
    }
  }

  // Reader: two sessions over the same logical cache, Q8_0 against its f16
  // shadow decode, dense and masked.
  constexpr std::uint32_t kRows = 32;
  std::vector<float> kvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x51ed270bU, 1.5F);
  std::vector<float> vvals =
      MakeValues(std::size_t{kRows} * kKvWidth, 0xb5297a4dU, 0.625F);
  std::fill(kvals.begin(), kvals.begin() + kKvWidth, 0.0F);
  std::fill(vvals.begin(), vvals.begin() + kKvWidth, 0.0F);
  DeviceBuffer<__half> k_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> v_f16(kRows * kF16Row / 2);
  DeviceBuffer<__half> k_q8(kRows * kQ8Row / 2 + 8);
  DeviceBuffer<__half> v_q8(kRows * kQ8Row / 2 + 8);
  std::vector<std::uint32_t> positions(kRows);
  for (std::uint32_t r = 0; r < kRows; ++r)
    positions[r] = r;
  DeviceBuffer<std::uint32_t> pos(kRows);
  Upload(&pos, positions);
  for (int plane = 0; plane < 2; ++plane) {
    DeviceBuffer<float> src(std::size_t{kRows} * kKvWidth);
    Upload(&src, plane == 0 ? kvals : vvals);
    q::StoreKv(src.get(), plane == 0 ? k_f16.get() : v_f16.get(), kRows,
               kKvWidth, pos.get(), nullptr, 0);
    q::StoreKv(src.get(), plane == 0 ? k_q8.get() : v_q8.get(), kRows, kKvWidth,
               pos.get(), nullptr, 1);
  }
  std::vector<std::uint8_t> q8_bytes(std::size_t{kRows} * kQ8Row);
  std::vector<__half> shadow_k(std::size_t{kRows} * kKvWidth);
  std::vector<__half> shadow_v(std::size_t{kRows} * kKvWidth);
  for (int plane = 0; plane < 2; ++plane) {
    CheckHip(hipMemcpy(q8_bytes.data(), plane == 0 ? k_q8.get() : v_q8.get(),
                       q8_bytes.size(), hipMemcpyDeviceToHost),
             "download plane");
    auto& shadow = plane == 0 ? shadow_k : shadow_v;
    for (std::uint32_t r = 0; r < kRows; ++r) {
      const std::vector<std::uint8_t> row(q8_bytes.begin() + r * kQ8Row,
                                          q8_bytes.begin() + (r + 1) * kQ8Row);
      const auto decoded = DecodeRow(row);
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
  q::AttentionBatchSession q8_sessions_host[2];
  q::AttentionBatchSession f16_sessions_host[2];
  make_sessions(k_q8.get(), v_q8.get(), q8_sessions_host);
  make_sessions(k_shadow.get(), v_shadow.get(), f16_sessions_host);
  DeviceBuffer<q::AttentionBatchSession> q8_sessions(2);
  DeviceBuffer<q::AttentionBatchSession> f16_sessions(2);
  Upload(&q8_sessions, std::vector(q8_sessions_host, q8_sessions_host + 2));
  Upload(&f16_sessions, std::vector(f16_sessions_host, f16_sessions_host + 2));
  const q::AttentionBatchTable q8_table{rrows.get(), q8_sessions.get()};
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
  const auto read_batch = [&](const q::AttentionBatchTable& table, int dtype,
                              bool masked) {
    DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
    q::AttentionBatch(rqb.get(), masked ? maskb.get() : nullptr, mask_words,
                      out.get(), partials.get(), 1, kTokens, kHeads, kKvHeads,
                      kDim, kRatio, masked ? lists.get() : nullptr,
                      masked ? counts.get() : nullptr,
                      masked ? kRows / kRatio : 0, 0, table, dtype, nullptr);
    CheckHip(hipDeviceSynchronize(), "AttentionBatch");
    return Download(out, std::size_t{kTokens} * q_width);
  };
  for (const bool masked : {false, true}) {
    const auto from_q8 = read_batch(q8_table, 1, masked);
    const auto from_shadow = read_batch(f16_table, 0, masked);
    Require(std::memcmp(from_q8.data(), from_shadow.data(),
                        from_q8.size() * sizeof(float)) == 0,
            "the batched Q8_0 reader disagrees with the documented decode");
    if (g_verbose)
      std::printf("batch reader: %s, %zu values bit-identical\n",
                  masked ? "masked" : "dense", from_q8.size());
  }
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
    RowFormat();
    std::printf("PASS row format: scales, saturation, bounds, fixed point\n");
    DecodeReader(24);
    DecodeReader(16);
    std::printf(
        "PASS decode reader: Q8_0 equals the documented f16 decode "
        "bit for bit\n");
    PrefillReader(24);
    PrefillReader(16);
    std::printf(
        "PASS prefill reader: Q8_0 equals the documented f16 decode "
        "bit for bit\n");
    Writers();
    std::printf("PASS writers: PrepareAttention rows within half a step\n");
    Rerotate();
    std::printf(
        "PASS rerotate: a quantized K cache re-encodes within half a "
        "step\n");
    BatchPaths();
    std::printf(
        "PASS batch: PrepareAttentionBatch and AttentionBatch match the "
        "single-row path\n");
    std::printf("PASS: q8_0 K/V storage, every phase\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}

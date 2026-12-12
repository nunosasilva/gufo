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
  constexpr std::size_t kRows = 5;
  std::vector<float> values = MakeValues(kRows * kKvWidth, 0x9e3779b9U, 3.0F);
  // Row 1 is all zero (a zero scale), row 2 saturates a single block.
  std::fill(values.begin() + kKvWidth, values.begin() + 2 * kKvWidth, 0.0F);
  for (std::uint32_t i = 0; i < qfn::kKvQ8Group; ++i)
    values[2 * kKvWidth + i] = 1000.0F + static_cast<float>(i);
  std::vector<std::uint32_t> positions = {0, 1, 2, 3, 4};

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
      Require(peak == 127, "a non-zero block did not reach full scale");
      // Dequantized within one step of the block's scale.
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
  constexpr std::uint32_t kTokens = 3;
  const std::uint32_t q_width = heads * kDim;
  std::vector<float> kv =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x51ed270bU, 1.5F);
  // Empty rows 0 of K and V so the dense extent and the selection both see
  // zeros, and a zero scale.
  std::fill(kv.begin(), kv.begin() + kKvWidth, 0.0F);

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
    Upload(&src, kv);
    q::StoreKv(src.get(), plane == 0 ? k_f16.get() : v_f16.get(), kRows,
               kKvWidth, pos.get(), nullptr,
               static_cast<int>(qfn::KvDtype::kF16));
    q::StoreKv(src.get(), plane == 0 ? k_q8.get() : v_q8.get(), kRows, kKvWidth,
               pos.get(), nullptr, static_cast<int>(qfn::KvDtype::kQ8_0));
  }
  // The shadow: the documented decode of the Q8_0 rows, in f16.
  std::vector<std::uint8_t> q8_bytes(kRows * kQ8Row);
  CheckHip(hipMemcpy(q8_bytes.data(), k_q8.get(), q8_bytes.size(),
                     hipMemcpyDeviceToHost),
           "download K");
  std::vector<__half> shadow(kRows * kKvWidth);
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(q8_bytes.begin() + r * kQ8Row,
                                        q8_bytes.begin() + (r + 1) * kQ8Row);
    const auto decoded = DecodeRow(row);
    std::memcpy(&shadow[std::size_t{r} * kKvWidth], decoded.data(),
                kKvWidth * sizeof(__half));
  }
  DeviceBuffer<__half> k_shadow(shadow.size());
  Upload(&k_shadow, shadow);

  std::vector<__half> v_shadow_half(kRows * kKvWidth);
  CheckHip(hipMemcpy(q8_bytes.data(), v_q8.get(), q8_bytes.size(),
                     hipMemcpyDeviceToHost),
           "download V");
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const std::vector<std::uint8_t> row(q8_bytes.begin() + r * kQ8Row,
                                        q8_bytes.begin() + (r + 1) * kQ8Row);
    const auto decoded = DecodeRow(row);
    std::memcpy(&v_shadow_half[std::size_t{r} * kKvWidth], decoded.data(),
                kKvWidth * sizeof(__half));
  }
  DeviceBuffer<__half> v_shadow(v_shadow_half.size());
  Upload(&v_shadow, v_shadow_half);

  // Queries, one row per token, and the mask of the sparse walk.
  std::vector<float> qv =
      MakeValues(std::size_t{kTokens} * q_width, 0x2545f491U, 1.0F);
  DeviceBuffer<float> qb(qv.size());
  Upload(&qb, qv);
  const std::uint32_t mask_words = (kRows / kRatio + 31) / 32;
  std::vector<std::uint32_t> mask(std::size_t{kTokens} * mask_words, 0);
  for (std::uint32_t t = 0; t < kTokens; ++t)
    for (std::uint32_t b = 0; b < kRows / kRatio; b += 2)
      mask[std::size_t{t} * mask_words + b / 32] |= 1U << (b % 32);
  DeviceBuffer<std::uint32_t> maskb(mask.size());
  Upload(&maskb, mask);
  std::vector<std::uint32_t> starts = {0, 1, 2};
  DeviceBuffer<std::uint32_t> startb(starts.size());
  Upload(&startb, starts);
  std::vector<std::uint32_t> lists(std::size_t{kTokens} * (kRows / kRatio), 0);
  std::vector<std::uint32_t> counts(kTokens, 0);
  DeviceBuffer<std::uint32_t> listsb(lists.size());
  DeviceBuffer<std::uint32_t> countsb(counts.size());

  const auto run = [&](const __half* k, const __half* v, int dtype,
                       bool sparse) {
    DeviceBuffer<float> out(std::size_t{kTokens} * q_width);
    DeviceBuffer<float> partials(1);
    q::Attention(qb.get(), k, v, sparse ? maskb.get() : nullptr, mask_words,
                 out.get(), nullptr, 1, kTokens, startb.get(), heads, kKvHeads,
                 kDim, kRatio, nullptr, sparse ? listsb.get() : nullptr,
                 sparse ? countsb.get() : nullptr, sparse ? kRows / kRatio : 0,
                 kRows, dtype);
    CheckHip(hipDeviceSynchronize(), "Attention");
    return Download(out, std::size_t{kTokens} * q_width);
  };

  for (const bool sparse : {false, true}) {
    const auto from_q8 = run(k_q8.get(), v_q8.get(), 1, sparse);
    const auto from_shadow = run(k_shadow.get(), v_shadow.get(), 0, sparse);
    for (std::size_t i = 0; i < from_q8.size(); ++i) {
      Require(std::memcmp(&from_q8[i], &from_shadow[i], sizeof(float)) == 0,
              "the Q8_0 decode reader disagrees with the documented decode");
    }
    if (g_verbose)
      std::printf("decode reader: %u heads, %s, %zu values bit-identical\n",
                  heads, sparse ? "sparse" : "dense", from_q8.size());
  }
}

// ---------------------------------------------------------------------------
// Phase 2b: the prefill reader (WMMA), masked and dense.
// ---------------------------------------------------------------------------
void PrefillReader(std::uint32_t heads) {
  constexpr std::uint32_t kRows = 128;
  const std::uint32_t q_width = heads * kDim;
  std::vector<float> kv =
      MakeValues(std::size_t{kRows} * kKvWidth, 0x68e31da4U, 1.25F);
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
    Upload(&src, kv);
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
    std::printf("PASS: q8_0 K/V storage, every phase\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}

// GPU test of the Inkling 2 Mini K/V contract: the stored rows, the readers
// that decode them, the writers that produce them, and the addressing.
//
//   inkling2_kv_contract_test [--rows N] [--verbose]
//                              [--kv-dtype q8_0|q6_0]
//
// Without --kv-dtype both quantized storages run in turn (q8_0, q6_0), with
// one summary per storage; --kv-dtype runs one. `f16` is rejected on the
// command line: an fp16 run compares the fp16 path with itself and can only
// pass. Needs a HIP device but no model file; a full run takes a few seconds.
//
// The Q8_0 and Q6_0 layouts only work because every reader dequantizes into the
// same fp16 registers the fp16 path loads: no attention, softmax or reduction
// arithmetic may change. The reader phase proves that on the real kernels. It
// builds one synthetic K/V cache, encodes it to Q8_0/Q6_0 rows with a host
// implementation of `kv_layout.hpp` written from that header's documentation
// (not from the production helpers), dequantizes those rows into an fp16 shadow
// cache, and runs the decode kernels over the same arguments and the same
// logical values: once on the shadow cache, once on the quantized rows. Every
// output float, split maximum and split normalizer must be bit-identical. A
// wrong scale index, head offset, quant stride or dequantize rounding cannot
// pass.
//
// Both decode bodies read K through `q8_load_half`/`q6_load_half` ->
// `q8_load8`/`q6_load8` (the helpers the prefill flash kernel's staging calls
// with the same arguments) and V through `q8_load_quad`/`q6_load_quad`;
// running the single-row, the batched (AttnDecodeRows), the segmented
// (AttnDecodeSegs) and the fused (KvAttnDecode) entry points therefore covers
// both loaders, both quantized layouts and both indexing schemes (ring
// `row(pk)` and the global visits' linear `pk`).
//
// Addressing. A differential run cannot see an address that both paths compute
// the same way, so three more phases pin addressing to an oracle instead of
// comparing the two paths with each other:
//   * the same cache is read with ring sizes that wrap `pos` to different rows
//     (pos 600 reads rows 600, 24 and 8 with cap 601, 64 and 37). Each
//     quantized run must still equal its own fp16 run bit for bit, and the
//     three outputs must differ from each other. So a reader that ignores the
//     ring (reads row `pos` whatever cap says) cannot pass.
//   * the fused launch (the engine's default decode path) writes a row at
//     `pos % cap` and reads it back in the same launch. Its output must differ
//     from the same read over the zeroed cache (so the reader really reads the
//     cell the writer wrote -- the two agree) and must equal AttnDecode's read
//     of the cache it left behind. It is run for the storage under test and
//     for f16, and the store-side oracle below checks its rows. The launch has
//     no cross-block ordering, so this case keeps the ring unwrapped (pos <
//     cap): a wrapped cell would be read by another split's block while the
//     writing block runs.
//   * the segmented launch (AttnDecodeSegs, the only user of the `rowj`
//     gather) runs two sessions of two rows under a non-identity `rowj`
//     ({0, 1, 0, 1}) whose caches sit 256 rows apart: every row must equal
//     AttnDecode's over its own session, and the two sessions must not return
//     the same values.
//
// The writer phase proves the *writers*, which the host encoding above cannot:
// it runs KvPrep (`kvprep_block`) and AttnPrefill (`k_kv_write` and
// `k_kv_conv_write`) over identical arguments with the cache at f16 and with
// the storage under test, and checks every written row against the f16 row of
// the same launch, the stored *quant index* against the f16 value's own index,
// and the set of written rows against the launch's positions (see below). The
// two `kvprep capture` cases reach KvPrepArgs::cap and its per-row index `ri`.
//
// The prefill phase closes the last reader gap. AttnPrefill also runs the flash
// kernel `attn_prefill_db`, whose staging has reads of its own
// (`rk[j] = q6_load8(q6_row(a.kc, pos % a.cap), kvh, c)` and the `rv[j][..]`
// pair); the writer phase runs that launch for its rows alone and never looks
// at `out`. The prefill phase runs AttnPrefill twice with identical arguments
// — once with kv_dtype = 0 over the f16 shadow cache, once with the storage
// under test over the encoded rows — and requires `out` to be bit-identical:
// the same invariant, on the flash kernel. See PrefillPhase for how the rows
// the launch itself writes are kept out of the comparison.
// pos0 = 0 reads only the rows its own launch writes; the harness's planted
// rows are read by the pos0 = 600 cases (one of them with cap = 601, wrapped).
//
// The mutation phase corrupts one scale, low-nibble/int8, or high-bit/int8
// byte of a cache row at a time and requires the quantized reader's output to
// change: a reader that ignores any of those fields cannot pass.
//
// The row-format phase sends crafted 32-value blocks through the production
// writers (`AttnPrefill` and `KvPrep`) and checks the stored rows against the
// host encoder: mixed NaN + finite, all-NaN, Inf, scale saturation, subnormal
// and underflowing scales, and write -> read -> write fixed point.
//
// Not covered: `swa = 1` (the sliding window's ring over WIN keys) — every
// launch here is a global visit (the engine's AttnPrefill also serves window
// visits, and the 12,888-position cache test wraps the window rings end to
// end; the 2,048-position kv_dtype_test exercises window masking without
// wrapping) — and the deep-prefill flash variants
// `attn_prefill_db<8, 32, REV, kKv>` (including the Q6_0 dispatch group),
// which AttnPrefill only selects from nq >= 512 queries, plus p0 >= 1,024 keys
// for REV = false and p0 >= 12,288 for REV = true. All are compiled (the
// dispatch names them) and never selected here: a launch with fewer queries
// runs the 64-query variant.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/models/inkling2/hip/fast.hpp"
#include "src/models/inkling2/kv_layout.hpp"

namespace i2 = gufo::models::inkling2;

namespace {

constexpr int kHd = 128;       // head dimension
constexpr int kNh = 24;        // query heads (3 per KV head)
constexpr int kNkv = 8;        // KV heads
constexpr int kWin = 1024;     // the model's sliding window
constexpr int kMaxRows = 4;    // AttnDecodeRows batches below
constexpr int kMaxSplit = 16;  // the engine's deepest split at 2,048 keys
constexpr std::size_t kRow = i2::kKvWidth;

void Chk(const char* what) {
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    std::fprintf(stderr, "inkling2 kv contract: %s: %s\n", what,
                 hipGetErrorString(e));
    std::exit(1);
  }
}

void Sync() {
  if (hipStreamSynchronize(nullptr) != hipSuccess)
    throw std::runtime_error("stream sync failed");
}

std::string Name(i2::KvDtype dtype) {
  return std::string(i2::KvDtypeName(dtype));
}

template<class T>
struct Dev {
  T* p = nullptr;
  std::size_t n = 0;
  explicit Dev(std::size_t count) : n(count) {
    if (hipMalloc(&p, sizeof(T) * count) != hipSuccess)
      throw std::runtime_error("hipMalloc failed");
  }
  explicit Dev(const std::vector<T>& v) : Dev(v.size()) { Put(v); }
  ~Dev() {
    if (p)
      (void)hipFree(p);
  }
  Dev(const Dev&) = delete;
  Dev& operator=(const Dev&) = delete;
  void Put(const std::vector<T>& v) {
    if (hipMemcpy(p, v.data(), sizeof(T) * v.size(), hipMemcpyHostToDevice) !=
        hipSuccess)
      throw std::runtime_error("hipMemcpy to device failed");
  }
  std::vector<T> Get(std::size_t count) const {
    std::vector<T> v(count);
    if (hipMemcpy(v.data(), p, sizeof(T) * count, hipMemcpyDeviceToHost) !=
        hipSuccess)
      throw std::runtime_error("hipMemcpy to host failed");
    return v;
  }
};

// One Q8_0 row of `kv_layout.hpp`, written from its documentation: block b's
// fp16 scale at byte 2 b, its 32 quants at byte 64 + 32 b, and value i's quant
// at byte 64 + i with `value = quant * scale[i / 32]`.
struct Q8Row {
  std::vector<std::uint8_t> bytes;
  std::vector<__half> dequantized;
};

Q8Row EncodeQ8Row(const float* values) {
  Q8Row row;
  row.bytes.assign(i2::kKvQ8RowBytes, 0);
  row.dequantized.assign(kRow, __float2half(0.0f));
  auto* scales = reinterpret_cast<__half*>(row.bytes.data());
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    float amax = 0.0f;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      amax = std::fmax(amax, std::fabs(values[b * i2::kKvQ8Block + i]));
    __half scale = __float2half(0.0f);
    if (amax > 0.0f && std::isfinite(amax))
      scale = __float2half(std::fmin(i2::kKvQ8MaxScale, amax / 127.0f));
    scales[b] = scale;
    const float d = __half2float(scale);
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      const std::size_t at = b * i2::kKvQ8Block + i;
      int q = 0;
      if (d > 0.0f) {
        const float r = values[at] / d;
        if (std::isfinite(r)) {
          const float clamped = std::fmin(127.0f, std::fmax(-127.0f, r));
          q = static_cast<int>(std::round(clamped));
        }
      }
      row.bytes[i2::kKvQ8QuantOffset + at] =
          static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
      // The readers dequantize with one f16 rounding of q * d.
      row.dequantized[at] = __float2half(static_cast<float>(q) * d);
    }
  }
  return row;
}

// One Q6_0 row of `kv_layout.hpp`, written from its documentation: block b's
// fp16 scale at byte 2 b, the low nibbles at byte 64 + i/2 (low nibble for even
// i, high nibble for odd i), the high two bits at byte 576 + i/4 (value i at
// bits 2*(i&3)), `d = amax / 31` clamped to kKvQ6MaxScale, codes clamped to
// +-31 and stored as `q & 0x3F`, `value = code * scale[i / 32]`.
struct Q6Row {
  std::vector<std::uint8_t> bytes;
  std::vector<__half> dequantized;
};

Q6Row EncodeQ6Row(const float* values) {
  Q6Row row;
  row.bytes.assign(i2::kKvQ6RowBytes, 0);
  row.dequantized.assign(kRow, __float2half(0.0f));
  auto* scales = reinterpret_cast<__half*>(row.bytes.data());
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    float amax = 0.0f;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      amax = std::fmax(amax, std::fabs(values[b * i2::kKvQ8Block + i]));
    __half scale = __float2half(0.0f);
    if (amax > 0.0f && std::isfinite(amax)) {
      const float scaled = std::fmin(amax / 31.0f, i2::kKvQ6MaxScale);
      const __half rounded = __float2half_rn(scaled);
      if (__half2float(rounded) > 0.0f)
        scale = rounded;
    }
    scales[b] = scale;
    const float d = __half2float(scale);
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      const std::size_t at = b * i2::kKvQ8Block + i;
      int code = 0;
      if (d > 0.0f) {
        const float r = values[at] / d;
        if (std::isfinite(r)) {
          const float q = std::round(r);
          const int qi =
              static_cast<int>(std::fmin(std::fmax(q, -31.0f), 31.0f));
          code = qi < 0 ? qi + 64 : qi;
        }
      }
      const std::size_t nib = i2::kKvQ6NibbleOffset + (at >> 1);
      if ((at & 1) == 0)
        row.bytes[nib] |= static_cast<std::uint8_t>(code & 0x0F);
      else
        row.bytes[nib] |= static_cast<std::uint8_t>((code & 0x0F) << 4);
      const std::size_t high = i2::kKvQ6HighOffset + (at >> 2);
      row.bytes[high] |=
          static_cast<std::uint8_t>((code >> 4) << (2 * (at & 3)));
      const int q = code >= 32 ? code - 64 : code;
      row.dequantized[at] = __float2half(static_cast<float>(q) * d);
    }
  }
  return row;
}

// The encoded-rows check: every non-zero 32-value block with a normal scale
// must peak at the range top (127 for Q8_0, 31 for Q6_0). A subnormal scale
// has too few mantissa bits to force the peak and is skipped (the model's K/V
// rows are O(1)).
void EncodeCheck(const Q8Row& plane, long* blocks, long* saturated) {
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    const auto* q = reinterpret_cast<const std::int8_t*>(plane.bytes.data() +
                                                         i2::kKvQ8QuantOffset);
    int amax = 0;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      amax = std::max(amax, std::abs(static_cast<int>(q[b * 32 + i])));
    if (amax == 0)
      continue;
    const auto* scales =
        reinterpret_cast<const std::uint16_t*>(plane.bytes.data());
    ++(*blocks);
    if (((scales[b] >> 10) & 0x1FU) == 0)
      continue;
    if (amax == 127) {
      ++(*saturated);
      continue;
    }
    throw std::runtime_error("a non-zero Q8_0 block does not peak at 127");
  }
}
void EncodeCheck(const Q6Row& plane, long* blocks, long* saturated) {
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    int amax = 0;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      const std::size_t at = b * i2::kKvQ8Block + i;
      const std::uint8_t low_byte =
          plane.bytes[i2::kKvQ6NibbleOffset + (at >> 1)];
      const std::uint32_t low = (low_byte >> ((at & 1U) * 4U)) & 0x0FU;
      const std::uint8_t high_byte =
          plane.bytes[i2::kKvQ6HighOffset + (at >> 2)];
      const std::uint32_t high = (high_byte >> ((at & 3U) * 2U)) & 0x3U;
      const int code = static_cast<int>(low | (high << 4));
      const int q = code >= 32 ? code - 64 : code;
      amax = std::max(amax, std::abs(q));
    }
    if (amax == 0)
      continue;
    const auto* scales =
        reinterpret_cast<const std::uint16_t*>(plane.bytes.data());
    ++(*blocks);
    if (((scales[b] >> 10) & 0x1FU) == 0)
      continue;
    if (amax == 31) {
      ++(*saturated);
      continue;
    }
    throw std::runtime_error("a non-zero Q6_0 block does not peak at 31");
  }
}

// The key bucket `row_chunk` (fast.hip) derives for a global visit at `p`, i.e.
// the number of keys one split covers.
int Bucket(int p) {
  int b = 2048;
  while (b < p + 1)
    b *= 2;
  const int c = std::min(std::max(b / 32, 128), 2048);
  return std::max(c, (b / 256 + 63) / 64 * 64);
}

// Deterministic cache values with a wide dynamic range, all-zero blocks, a zero
// row, a large row and a tiny row, so every scale shape is covered.
std::vector<float> CacheValues(std::size_t rows, int flavour) {
  std::vector<float> v(rows * kRow);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const std::size_t row = i / kRow, at = i % kRow;
    const float base =
        0.4f * std::sin(static_cast<float>(at + flavour) * 0.011f) +
        0.05f * std::cos(static_cast<float>(at) * 0.37f);
    // A row-dependent factor, and one that is not periodic in 37: the
    // addressing phase reads the same positions out of rings that do not wrap
    // alike, and those rings must not hold the same values.
    float k = 0.7f + 0.3f * std::sin(static_cast<float>(row) * 0.71f +
                                     static_cast<float>(flavour) * 0.13f);
    if (row % 37 == 5)
      k = 0.0f;
    else if (row % 37 == 11)
      k = 40.0f;
    else if (row % 37 == 23)
      k = 1e-2f;
    v[i] = ((at / i2::kKvQ8Block) % 7 == 3) ? 0.0f : base * k;
  }
  return v;
}

// Pseudo-random values in the block's amplitude; the amplitude cycles
// 1.5 / 0.4 / 0 per 32-value block with the block index.
std::vector<float> WriterValues(std::size_t n, std::uint32_t seed) {
  std::vector<float> v(n);
  std::uint32_t s = seed;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t m = (i / i2::kKvQ8Block) % 3;
    const float amp = m == 0 ? 1.5f : (m == 1 ? 0.4f : 0.0f);
    s = s * 1664525u + 1013904223u;
    const float u =
        static_cast<float>((s >> 8) & 0xFFFFu) / 65535.0f;  // [0, 1]
    v[i] = amp * (2.0f * u - 1.0f);
  }
  return v;
}

struct Case {
  int pos = 0;                 // first row's position
  int cap = 0;                 // KV rows (position p lives in row p % cap)
  int nsplit = 1;              // splits of the decode
  std::vector<int> positions;  // one per row (AttnDecodeRows), empty = one row
};

// One plane's row set: the encoded rows and the fp16 shadow cache the
// readers dequantize into.
struct PlaneRows {
  std::vector<std::uint8_t> bytes;
  std::vector<__half> shadow;
};

struct Harness {
  int rows = 0;
  i2::KvDtype storage;
  // The caches as the constructor left them: a launch that writes K/V rows
  // (the prefill phase's AttnPrefill) changes the cells of its own positions,
  // so that phase restores both caches before every case.
  std::vector<__half> k16_host, v16_host;
  std::vector<std::uint8_t> kQ_host, vQ_host;
  Dev<__half> k16, v16;
  Dev<std::uint8_t> kQ, vQ;
  Dev<float> q, r, qscale, rclip;
  Dev<__half> bt;
  Dev<float> sink, out, ws_o, ws_m, ws_l;
  Dev<i2::fast::SlotEntry> slot;
  Dev<int> pos;

  explicit Harness(int cache_rows, i2::KvDtype kv_storage = i2::KvDtype::kQ8_0)
      : rows(cache_rows),
        storage(kv_storage),
        k16(static_cast<std::size_t>(cache_rows) * kRow),
        v16(static_cast<std::size_t>(cache_rows) * kRow),
        kQ(static_cast<std::size_t>(cache_rows) * i2::KvRowBytes(kv_storage)),
        vQ(static_cast<std::size_t>(cache_rows) * i2::KvRowBytes(kv_storage)),
        q(std::size_t{kNh} * kHd * kMaxRows),
        // r shares q's token stride in AttnArgs, so it is padded to it.
        r(std::size_t{kNh} * kHd * kMaxRows),
        qscale(std::size_t{kNh} * kHd),
        rclip(std::size_t{kNh} * 16),
        bt(std::size_t{kWin} * 16),
        sink(std::size_t{kNh} * kMaxRows),
        out(std::size_t{kNh} * kHd * kMaxRows),
        ws_o(std::size_t{kMaxSplit} * kNkv * 12 * kHd * kMaxRows),
        ws_m(std::size_t{kMaxSplit} * kNkv * 12 * kMaxRows),
        ws_l(std::size_t{kMaxSplit} * kNkv * 12 * kMaxRows),
        slot(std::size_t{48} * kMaxRows),
        pos(kMaxRows) {
    const std::vector<float> kvals =
        CacheValues(static_cast<std::size_t>(cache_rows), /*flavour=*/0);
    const std::vector<float> vvals =
        CacheValues(static_cast<std::size_t>(cache_rows), /*flavour=*/5);
    PlaneRows pk, pv;
    const std::size_t row_bytes = i2::KvRowBytes(storage);
    pk.bytes.assign(static_cast<std::size_t>(cache_rows) * row_bytes, 0);
    pv.bytes.assign(static_cast<std::size_t>(cache_rows) * row_bytes, 0);
    pk.shadow.assign(static_cast<std::size_t>(cache_rows) * kRow,
                     __float2half(0.0f));
    pv.shadow.assign(static_cast<std::size_t>(cache_rows) * kRow,
                     __float2half(0.0f));
    long blocks = 0, saturated = 0;
    for (int row = 0; row < cache_rows; ++row) {
      const float* kvals_ = kvals.data() + static_cast<std::size_t>(row) * kRow;
      const float* vvals_ = vvals.data() + static_cast<std::size_t>(row) * kRow;
      PlaneRows* planes[2] = {&pk, &pv};
      const float* values[2] = {kvals_, vvals_};
      for (int plane = 0; plane < 2; ++plane) {
        PlaneRows* pr = planes[plane];
        if (storage == i2::KvDtype::kQ8_0) {
          Q8Row r = EncodeQ8Row(values[plane]);
          std::memcpy(
              pr->bytes.data() + static_cast<std::size_t>(row) * row_bytes,
              r.bytes.data(), row_bytes);
          std::memcpy(pr->shadow.data() + static_cast<std::size_t>(row) * kRow,
                      r.dequantized.data(), kRow * sizeof(__half));
          EncodeCheck(r, &blocks, &saturated);
        } else if (storage == i2::KvDtype::kQ6_0) {
          Q6Row r = EncodeQ6Row(values[plane]);
          std::memcpy(
              pr->bytes.data() + static_cast<std::size_t>(row) * row_bytes,
              r.bytes.data(), row_bytes);
          std::memcpy(pr->shadow.data() + static_cast<std::size_t>(row) * kRow,
                      r.dequantized.data(), kRow * sizeof(__half));
          EncodeCheck(r, &blocks, &saturated);
        } else {
          for (std::size_t i = 0; i < kRow; ++i)
            pr->shadow[static_cast<std::size_t>(row) * kRow + i] =
                __float2half(values[plane][i]);
          std::memcpy(
              pr->bytes.data() + static_cast<std::size_t>(row) * row_bytes,
              pr->shadow.data() + static_cast<std::size_t>(row) * kRow,
              kRow * sizeof(__half));
        }
      }
    }
    std::printf(
        "cache %s: %d rows, %ld non-zero blocks, %ld normal-scale blocks peak "
        "at the range top, %ld subnormal-scale skipped\n",
        Name(storage).c_str(), cache_rows, blocks, saturated,
        blocks - saturated);
    k16_host = pk.shadow;
    v16_host = pv.shadow;
    kQ_host = pk.bytes;
    vQ_host = pv.bytes;
    PutCaches();

    // Query-side inputs: finite, distinguishable and identical for both runs.
    std::vector<float> qv(q.n), rv(r.n), qs(qscale.n), rc(rclip.n);
    for (std::size_t i = 0; i < qv.size(); ++i)
      qv[i] = 0.3f * std::sin(static_cast<float>(i) * 0.073f);
    for (std::size_t i = 0; i < qs.size(); ++i)
      qs[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
    for (std::size_t i = 0; i < rv.size(); ++i)
      rv[i] = 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    // The kernel reads r's first 16 values of each token's stride.
    for (std::size_t tk = 0; tk < kMaxRows; ++tk)
      for (std::size_t h = 0; h < kNh; ++h)
        for (std::size_t d = 16; d < kHd; ++d)
          rv[(tk * kNh + h) * kHd + d] = 0.0f;
    for (std::size_t i = 0; i < rc.size(); ++i)
      rc[i] = 1.0f;
    q.Put(qv);
    r.Put(rv);
    qscale.Put(qs);
    rclip.Put(rc);
    std::vector<float> sv(sink.n);
    for (std::size_t i = 0; i < sv.size(); ++i)
      sv[i] = -0.5f + 0.01f * static_cast<float>(i % 7);
    sink.Put(sv);
    std::vector<__half> btv(bt.n);
    for (std::size_t i = 0; i < btv.size(); ++i)
      btv[i] = __float2half(0.02f * std::sin(static_cast<float>(i) * 0.05f));
    bt.Put(btv);
    Chk("setup");
  }

  // The encoded rows and the fp16 shadow cache back to the constructor's
  // state (they share one `rows` count and one `pos % cap` addressing).
  void PutCaches() {
    k16.Put(k16_host);
    v16.Put(v16_host);
    kQ.Put(kQ_host);
    vQ.Put(vQ_host);
  }

  // The cache of one session, seen from row `row_off` (the two-session phases
  // put one session 256 rows further into the same buffers).
  i2::fast::SlotEntry Slot(std::size_t row_off, int cap, bool quantized) const {
    i2::fast::SlotEntry e{};
    e.k = (quantized && storage != i2::KvDtype::kF16)
              ? static_cast<void*>(kQ.p + row_off * i2::KvRowBytes(storage))
              : static_cast<void*>(k16.p + row_off * kRow);
    e.v = (quantized && storage != i2::KvDtype::kF16)
              ? static_cast<void*>(vQ.p + row_off * i2::KvRowBytes(storage))
              : static_cast<void*>(v16.p + row_off * kRow);
    e.cap = cap;
    return e;
  }

  void UploadSlots(const Case& c, bool quantized) {
    std::vector<i2::fast::SlotEntry> slots(
        slot.n, i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
    for (std::size_t i = 0; i < slots.size(); i += 48)
      slots[i] = Slot(0, c.cap, quantized);
    slot.Put(slots);
  }

  void UploadPos(const Case& c) {
    std::vector<int> pv(pos.n, 0);
    if (c.positions.empty())
      pv[0] = c.pos;
    else
      for (std::size_t i = 0; i < c.positions.size(); ++i)
        pv[i] = c.positions[i];
    pos.Put(pv);
  }

  // Everything but the slot table's contents and the positions, which the
  // launch-specific callers upload into `slot` / `pos` first.
  i2::fast::AttnArgs BaseArgs(const Case& c, bool quantized) const {
    i2::fast::AttnArgs a{};
    a.slot = slot.p;
    a.pos = pos.p;
    a.q = q.p;
    a.r = r.p;
    a.qscale = qscale.p;
    a.rclip = rclip.p;
    a.bt = bt.p;
    a.sink = sink.p;
    a.gate = nullptr;
    a.out = out.p;
    a.ws_o = ws_o.p;
    a.ws_m = ws_m.p;
    a.ws_l = ws_l.p;
    a.ws_tok = kNkv * 12 * c.nsplit;
    a.ldp = kNh * kHd;
    a.swa = 0;
    a.chunk = Bucket(c.pos);
    a.nsplit = c.nsplit;
    a.qk_thr = 30.0f;
    a.r_thr = 30.0f;
    a.tau_floor = 32.0f;
    a.tau_alpha = 0.02f;
    a.kv_dtype = quantized ? static_cast<int>(storage) : 0;
    return a;
  }

  i2::fast::AttnArgs Args(const Case& c, bool quantized) {
    UploadSlots(c, quantized);
    UploadPos(c);
    return BaseArgs(c, quantized);
  }
};

struct Result {
  std::vector<float> out, ws_o, ws_m, ws_l;
};

Result Fetch(Harness& h, int nrows, int nsplit) {
  const std::size_t ws_elems = static_cast<std::size_t>(nsplit) * kNkv * 12 *
                               static_cast<std::size_t>(nrows);
  Result res;
  res.out = h.out.Get(std::size_t{kNh} * kHd * static_cast<std::size_t>(nrows));
  res.ws_o = h.ws_o.Get(ws_elems * kHd);
  res.ws_m = h.ws_m.Get(ws_elems);
  res.ws_l = h.ws_l.Get(ws_elems);
  return res;
}

// AttnDecode (nb rows) over the slot table and positions already uploaded.
Result RunDecode(Harness& h, const i2::fast::AttnArgs& a, int nrows) {
  hipStream_t s = nullptr;
  i2::fast::AttnDecode(s, a, nrows);
  Chk("attn_decode");
  Sync();
  return Fetch(h, nrows, a.nsplit);
}

Result Run(Harness& h, const Case& c, bool quantized, bool rows) {
  const i2::fast::AttnArgs a = h.Args(c, quantized);
  const int nrows = rows ? static_cast<int>(c.positions.size()) : 1;
  hipStream_t s = nullptr;
  if (rows)
    i2::fast::AttnDecodeRows(s, a, nrows);
  else
    i2::fast::AttnDecode(s, a, nrows);
  Chk(rows ? "attn_decode_rows" : "attn_decode");
  Sync();
  return Fetch(h, nrows, c.nsplit);
}

// AttnDecode of one row whose cache starts at `row_off` and whose query side
// (q, r, sink) is token `token`'s of the batch.
Result RunOne(Harness& h, const Case& c, bool quantized, std::size_t row_off,
              int token) {
  std::vector<i2::fast::SlotEntry> slots(
      h.slot.n, i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
  for (std::size_t i = 0; i < slots.size(); i += 48)
    slots[i] = h.Slot(row_off, c.cap, quantized);
  h.slot.Put(slots);
  h.UploadPos(c);
  i2::fast::AttnArgs a = h.BaseArgs(c, quantized);
  const std::size_t qo = static_cast<std::size_t>(token) * kNh * kHd;
  a.q = h.q.p + qo;
  a.r = h.r.p + qo;
  a.sink = h.sink.p + static_cast<std::size_t>(token) * kNh;
  return RunDecode(h, a, 1);
}

// The `row`-th token's slice of a multi-row result.
Result Slice(const Result& r, int row, int nsplit) {
  const std::size_t out_n = std::size_t{kNh} * kHd;
  const std::size_t ws_n = static_cast<std::size_t>(nsplit) * kNkv * 12;
  const std::size_t at = static_cast<std::size_t>(row);
  Result s;
  s.out.assign(r.out.begin() + at * out_n, r.out.begin() + (at + 1) * out_n);
  s.ws_o.assign(r.ws_o.begin() + at * ws_n * kHd,
                r.ws_o.begin() + (at + 1) * ws_n * kHd);
  s.ws_m.assign(r.ws_m.begin() + at * ws_n, r.ws_m.begin() + (at + 1) * ws_n);
  s.ws_l.assign(r.ws_l.begin() + at * ws_n, r.ws_l.begin() + (at + 1) * ws_n);
  return s;
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0;
}

bool Same(const Result& a, const Result& b) {
  return Same(a.out, b.out) && Same(a.ws_m, b.ws_m) && Same(a.ws_l, b.ws_l) &&
         Same(a.ws_o, b.ws_o);
}

bool Compare(const char* label, const std::vector<float>& want,
             const std::vector<float>& got, const char* what) {
  if (want.size() != got.size()) {
    std::printf("FAIL %s: %s size %zu vs %zu\n", label, what, want.size(),
                got.size());
    return false;
  }
  for (std::size_t i = 0; i < want.size(); ++i) {
    const auto a = __builtin_bit_cast(std::uint32_t, want[i]);
    const auto b = __builtin_bit_cast(std::uint32_t, got[i]);
    if (a != b) {
      std::printf("FAIL %s: %s[%zu] fp16 %g != quantized %g\n", label, what, i,
                  want[i], got[i]);
      return false;
    }
  }
  return true;
}

bool CaseEqual(Harness& h, const Case& c, bool rows, const char* label) {
  const Result fp16 = Run(h, c, /*quantized=*/false, rows);
  const Result q = Run(h, c, /*quantized=*/true, rows);
  bool ok = Compare(label, fp16.out, q.out, "out");
  ok = Compare(label, fp16.ws_m, q.ws_m, "ws_m") && ok;
  ok = Compare(label, fp16.ws_l, q.ws_l, "ws_l") && ok;
  ok = Compare(label, fp16.ws_o, q.ws_o, "ws_o") && ok;
  return ok;
}

// ---------------------------------------------------------------------------
// Store-side helpers: what a written row must hold, and which rows a launch
// may write at all.

// The stored quant of value `i`, as a signed value.
int StoredQuant(const std::uint8_t* row, i2::KvDtype st, std::size_t i) {
  if (st == i2::KvDtype::kQ8_0) {
    const auto* q =
        reinterpret_cast<const std::int8_t*>(row + i2::kKvQ8QuantOffset);
    return static_cast<int>(q[i]);
  }
  const std::uint8_t low_byte = row[i2::kKvQ6NibbleOffset + (i >> 1)];
  const std::uint32_t low = (low_byte >> ((i & 1U) * 4U)) & 0x0FU;
  const std::uint8_t high_byte = row[i2::kKvQ6HighOffset + (i >> 2)];
  const std::uint32_t high = (high_byte >> ((i & 3U) * 2U)) & 0x3U;
  const int code = static_cast<int>(low | (high << 4));
  return code >= 32 ? code - 64 : code;
}

// The value `i` of a quantized row, decoded from kv_layout.hpp's prose alone:
// Q8_0 stores q[i] * scale[i / 32]; Q6_0 stores the sign-extended 6-bit code
// (low nibble at byte 64 + i/2, high two bits at byte 576 + i/4) times
// scale[i / 32].
float DecodeValue(const std::uint8_t* row, i2::KvDtype st, std::size_t i) {
  const auto* scales = reinterpret_cast<const __half*>(row);
  const float d = __half2float(scales[i / i2::kKvQ8Block]);
  if (st == i2::KvDtype::kQ8_0) {
    const auto* q =
        reinterpret_cast<const std::int8_t*>(row + i2::kKvQ8QuantOffset);
    return static_cast<float>(q[i]) * d;
  }
  return static_cast<float>(StoredQuant(row, st, i)) * d;
}

// q8_quant / q6_quant of the f32 writer value x: round(clamp(x / d)), and the
// neutral quant (0) for a zero scale.
int WriterQuant(float x, float d, i2::KvDtype st) {
  const float lo = st == i2::KvDtype::kQ8_0 ? -127.0f : -31.0f;
  const float hi = st == i2::KvDtype::kQ8_0 ? 127.0f : 31.0f;
  if (!(d > 0.0f))
    return 0;
  const float r = x / d;
  if (!std::isfinite(r))
    return 0;
  return static_cast<int>(std::round(std::min(hi, std::max(lo, r))));
}

// Half the f16 ulp of `r`, which is the exact f32 value of an f16: the bound on
// |x - r| for the f32 writer value x that the f16 reference was rounded from.
float HalfUlp(float r) {
  const std::uint16_t u = __builtin_bit_cast(std::uint16_t, __float2half(r));
  const int exp = (u >> 10) & 0x1F;
  if (exp == 0)  // zero or subnormal
    return std::ldexp(1.0f, -25);
  return std::ldexp(1.0f, exp - 26);
}

// The store-side oracle: derived from the launch's positions, not from the
// kernel. Exactly the distinct cells {(pos0 + t) % cap} may be non-zero, and
// every other row must be byte-zero.
bool CheckRowSet(const char* label, const std::uint8_t* rows, std::size_t n,
                 std::size_t row_bytes, const std::vector<int>& cells) {
  std::vector<bool> want(n, false);
  for (const int c : cells) {
    if (c < 0 || static_cast<std::size_t>(c) >= n)
      throw std::runtime_error("a written cell is outside the cache");
    want[static_cast<std::size_t>(c)] = true;
  }
  for (std::size_t r = 0; r < n; ++r) {
    const std::uint8_t* p = rows + r * row_bytes;
    bool non_zero = false;
    for (std::size_t i = 0; i < row_bytes && !non_zero; ++i)
      non_zero = p[i] != 0;
    if (non_zero != want[r]) {
      std::printf(
          "FAIL %s: row %zu is %s, but the launch's positions write only the "
          "cells they name\n",
          label, r, non_zero ? "non-zero" : "byte-zero");
      return false;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Addressing: the ring sizes, the fused launch's write-then-read, and the
// segmented launch's per-session rows.

// pos 600 reads rows 600, 24 and 8 with these ring sizes.
bool Addressing(Harness& h, bool verbose, long* launches) {
  const int cap[] = {601, 64, 37};
  const int nsplit = (600 + Bucket(600)) / Bucket(600);
  if ((600 % cap[0]) == (600 % cap[1]) || (600 % cap[0]) == (600 % cap[2]) ||
      (600 % cap[1]) == (600 % cap[2]))
    throw std::runtime_error("the ring sizes do not select distinct rows");
  Case c;
  c.pos = 600;
  c.nsplit = nsplit;
  Result f[3], q[3];
  for (int i = 0; i < 3; ++i) {
    c.cap = cap[i];
    f[i] = Run(h, c, /*quantized=*/false, /*rows=*/false);
    q[i] = Run(h, c, /*quantized=*/true, /*rows=*/false);
    *launches += 2;
    char label[96];
    std::snprintf(label, sizeof(label), "addressing p=600 cap=%d", cap[i]);
    bool ok = Compare(label, f[i].out, q[i].out, "out");
    ok = Compare(label, f[i].ws_m, q[i].ws_m, "ws_m") && ok;
    ok = Compare(label, f[i].ws_l, q[i].ws_l, "ws_l") && ok;
    ok = Compare(label, f[i].ws_o, q[i].ws_o, "ws_o") && ok;
    if (!ok)
      return false;
  }
  bool ok = true;
  for (int i = 0; i < 3; ++i) {
    for (int j = i + 1; j < 3; ++j) {
      // The two ring sizes read different rows, so both paths must return
      // different outputs for them (and the quantized run its own fp16 one).
      const bool fd = !Same(f[i], f[j]), qd = !Same(q[i], q[j]);
      if (!fd || !qd || fd != qd) {
        std::printf(
            "FAIL addressing cap=%d vs cap=%d: fp16 %s, quantized %s (the "
            "ring sizes must read different rows)\n",
            cap[i], cap[j], fd ? "differs" : "is identical",
            qd ? "differs" : "is identical");
        ok = false;
      }
    }
  }
  if (verbose)
    std::printf("%s addressing p=600 caps 601/64/37\n", ok ? "ok  " : "FAIL");
  return ok;
}

// A launch's ws_m / ws_l / ws_o hold 12 slots per (split, KV head) and write
// only the slots of its own rows: AttnDecode fills 3 (the KV head's three query
// heads) in the row's own region, a multi-row launch 3 per row. The other nine
// are memory the launch never touched, so comparing the result of a 1-row
// AttnDecode with one row of a multi-row launch must drop them -- they are
// neither the same cells nor written.
Result WrittenSlots(const Result& r, int nsplit) {
  constexpr std::size_t kSlot = 12, kKeep = 3;  // slots per block, written
  const std::size_t nblk = static_cast<std::size_t>(nsplit) * kNkv;
  Result s;
  s.out = r.out;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t at = b * kSlot;
    s.ws_m.insert(s.ws_m.end(), r.ws_m.begin() + at,
                  r.ws_m.begin() + at + kKeep);
    s.ws_l.insert(s.ws_l.end(), r.ws_l.begin() + at,
                  r.ws_l.begin() + at + kKeep);
    s.ws_o.insert(s.ws_o.end(), r.ws_o.begin() + at * kHd,
                  r.ws_o.begin() + (at + kKeep) * kHd);
  }
  return s;
}

// The segmented launch: four rows of two sessions, `rowj` = {0, 1, 0, 1} (not
// the identity), session 1's cache 256 rows further into the same buffers.
bool SegsPhase(Harness& h, bool verbose, long* launches) {
  constexpr int kN = 4;
  const std::size_t off[kN] = {0, 0, 256, 256};
  const int pv[kN] = {600, 601, 600, 601};
  const int rowj_host[kN] = {0, 1, 0, 1};
  const int nsplit = (pv[0] + Bucket(pv[0])) / Bucket(pv[0]);
  std::vector<i2::fast::SlotEntry> slots(
      h.slot.n, i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
  slots[0] = h.Slot(off[0], h.rows, /*quantized=*/true);
  slots[2 * 48] = h.Slot(off[2], h.rows, /*quantized=*/true);
  h.slot.Put(slots);
  std::vector<int> pos(h.pos.n, 0);
  for (int i = 0; i < kN; ++i)
    pos[static_cast<std::size_t>(i)] = pv[i];
  h.pos.Put(pos);
  Case c;
  c.pos = pv[0];
  c.cap = h.rows;
  c.nsplit = nsplit;
  const i2::fast::AttnArgs a = h.BaseArgs(c, /*quantized=*/true);
  const Dev<int> rowj(std::vector<int>(rowj_host, rowj_host + kN));
  hipStream_t s = nullptr;
  i2::fast::AttnDecodeSegs(s, a, kN, rowj.p);
  Chk("attn_decode_segs");
  Sync();
  *launches += 1;
  const Result segs = Fetch(h, kN, nsplit);
  bool ok = true;
  for (int i = 0; i < kN; ++i) {
    Case one;
    one.pos = pv[i];
    one.cap = h.rows;
    one.nsplit = nsplit;
    const Result want =
        WrittenSlots(RunOne(h, one, /*quantized=*/true, off[i], i), nsplit);
    const Result got = WrittenSlots(Slice(segs, i, nsplit), nsplit);
    *launches += 1;
    char label[96];
    std::snprintf(label, sizeof(label), "segs row=%d pos=%d rowj=%d off=%zu", i,
                  pv[i], rowj_host[i], off[i]);
    ok = Compare(label, want.out, got.out, "out") && ok;
    ok = Compare(label, want.ws_m, got.ws_m, "ws_m") && ok;
    ok = Compare(label, want.ws_l, got.ws_l, "ws_l") && ok;
    ok = Compare(label, want.ws_o, got.ws_o, "ws_o") && ok;
    if (!ok)
      return false;
  }
  // The two sessions hold different values: a launch that ignored the per-row
  // slot (or rowj's grouping) would return two identical pairs.
  if (Same(WrittenSlots(Slice(segs, 0, nsplit), nsplit),
           WrittenSlots(Slice(segs, 2, nsplit), nsplit))) {
    std::printf(
        "FAIL segs: rows 0 and 2 read different sessions and returned the same "
        "values\n");
    ok = false;
  }
  if (verbose)
    std::printf("%s segs 4 rows, 2 sessions, rowj {0,1,0,1}\n",
                ok ? "ok  " : "FAIL");
  return ok;
}

// The fused launch (KvAttnDecode): KvPrep and the attention in one launch, the
// engine's default decode path and the second caller of `kvprep_block`. Two
// tokens of *distinct sessions* -- the launch's contract -- each with its own
// K/V cache, so no block reads a row another block writes in this launch.
bool FusedPhase(Harness& h, i2::KvDtype st, bool verbose, long* launches) {
  constexpr int kN = 2;
  // Position 600 sits five splits deep, so only the last split's blocks write
  // (the launch's write-once rule) and the earlier splits read rows no one
  // writes. The ring must not wrap here: the launch has no cross-block
  // ordering, so it is only defined while a row's cell is a key the other
  // splits cannot read (pos < cap, as in the engine's global visits). Session 1
  // owns the second half of the buffers, out of session 0's reach.
  const int cap[kN] = {1024, 1024};  // the cells are 600 and 607
  const int pv[kN] = {600, 607};
  const std::size_t off[kN] = {0, 1024};  // row offset of session 1's cache
  const std::vector<float> kraw =
      WriterValues(std::size_t{kN} * kRow, 0x2545f491u);
  const std::vector<float> vraw =
      WriterValues(std::size_t{kN} * kRow, 0x7f4a7c15u);
  const Dev<float> kd(kraw), vd(vraw);
  const Dev<float> wk(WriterValues(std::size_t{kRow} * 4, 0xc2b2ae35u));
  const Dev<float> wv(WriterValues(std::size_t{kRow} * 4, 0x27d4eb2fu));
  const Dev<float> kdyn(WriterValues(std::size_t{kN} * 8 * 4, 0x165667b1u));
  const Dev<float> vdyn(WriterValues(std::size_t{kN} * 8 * 4, 0xd3a2646cu));
  // One conv history per session: the kernel updates the session's own.
  std::vector<float> hist(std::size_t{kN} * kRow * 6);
  for (std::size_t i = 0; i < hist.size(); ++i)
    hist[i] = 0.1f * std::sin(static_cast<float>(i) * 0.013f);
  const Dev<float> histd(hist);
  Case c;
  c.pos = pv[kN - 1];
  c.cap = h.rows;
  c.nsplit = (c.pos + Bucket(c.pos)) / Bucket(c.pos);
  bool ok = true;
  // The storage under test, then f16: the same two launches with kv_dtype 0.
  for (const i2::KvDtype s2 : {st, i2::KvDtype::kF16}) {
    const bool quantized = s2 != i2::KvDtype::kF16;
    const std::size_t kstride = i2::KvRowBytes(s2);
    const std::size_t vstride = kstride;
    const std::size_t kn = static_cast<std::size_t>(h.rows) * kstride;
    const std::size_t vn = static_cast<std::size_t>(h.rows) * vstride;
    void* kbase =
        quantized ? static_cast<void*>(h.kQ.p) : static_cast<void*>(h.k16.p);
    void* vbase =
        quantized ? static_cast<void*>(h.vQ.p) : static_cast<void*>(h.v16.p);
    if (hipMemset(kbase, 0, kn) != hipSuccess ||
        hipMemset(vbase, 0, vn) != hipSuccess)
      throw std::runtime_error("hipMemset failed");
    std::vector<i2::fast::SlotEntry> slots(
        h.slot.n, i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
    for (int i = 0; i < kN; ++i) {
      i2::fast::SlotEntry e{};
      e.k = static_cast<std::uint8_t*>(kbase) + off[i] * kstride;
      e.v = static_cast<std::uint8_t*>(vbase) + off[i] * vstride;
      e.conv = histd.p + static_cast<std::size_t>(i) * kRow * 6;
      e.cap = cap[i];
      slots[static_cast<std::size_t>(i) * 48] = e;
    }
    h.slot.Put(slots);
    std::vector<int> pos(h.pos.n, 0);
    for (int i = 0; i < kN; ++i)
      pos[static_cast<std::size_t>(i)] = pv[i];
    h.pos.Put(pos);
    const i2::fast::AttnArgs a = h.BaseArgs(c, quantized);
    i2::fast::KvPrepArgs kv{};
    kv.k = kd.p;
    kv.v = vd.p;
    kv.dk = kdyn.p;
    kv.dv = vdyn.p;
    kv.wk = wk.p;
    kv.wv = wv.p;
    kv.slot = h.slot.p;
    kv.conv_off_k = 0;
    kv.conv_off_v = static_cast<int>(kRow);
    kv.pos = h.pos.p;
    kv.scale = 0.75f;
    kv.qk_thr = 5.0f;
    kv.eps = 1e-5f;
    kv.ld = static_cast<int>(kRow);
    kv.ldd = 32;
    kv.kv_dtype = a.kv_dtype;
    char label[96];
    std::snprintf(label, sizeof(label), "fused %s", Name(s2).c_str());
    // (a) the zeroed cache: the sink-only read.
    const Result before = RunDecode(h, a, kN);
    *launches += 1;
    // (b) KvPrep and the attention in one launch: it writes the rows it reads.
    hipStream_t s = nullptr;
    i2::fast::KvAttnDecode(s, kv, a, kN);
    Chk("kv_attn_decode");
    Sync();
    *launches += 1;
    const Result fused = Fetch(h, kN, c.nsplit);
    // (c) AttnDecode over the cache the fused launch left behind.
    const Result after = RunDecode(h, a, kN);
    *launches += 1;
    if (Same(before, fused)) {
      std::printf(
          "FAIL %s: the output did not change, so the reader did not read the "
          "row the writer wrote at pos %% cap\n",
          label);
      ok = false;
    }
    if (!Compare(label, fused.out, after.out, "out") ||
        !Compare(label, fused.ws_m, after.ws_m, "ws_m") ||
        !Compare(label, fused.ws_l, after.ws_l, "ws_l") ||
        !Compare(label, fused.ws_o, after.ws_o, "ws_o"))
      ok = false;
    if (quantized) {
      std::vector<std::uint8_t> kb(kn), vb(vn);
      if (hipMemcpy(kb.data(), kbase, kn, hipMemcpyDeviceToHost) !=
              hipSuccess ||
          hipMemcpy(vb.data(), vbase, vn, hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("hipMemcpy to host failed");
      for (int i = 0; i < kN; ++i) {
        const std::vector<int> cells{pv[i] % cap[i]};
        char kl[112], vl[112];
        std::snprintf(kl, sizeof(kl), "%s K session %d", label, i);
        std::snprintf(vl, sizeof(vl), "%s V session %d", label, i);
        ok = CheckRowSet(kl, kb.data() + off[i] * kstride,
                         static_cast<std::size_t>(cap[i]), kstride, cells) &&
             ok;
        ok = CheckRowSet(vl, vb.data() + off[i] * vstride,
                         static_cast<std::size_t>(cap[i]), vstride, cells) &&
             ok;
      }
    }
    if (verbose)
      std::printf("%s %s\n", ok ? "ok  " : "FAIL", label);
  }
  return ok;
}

// ---------------------------------------------------------------------------
// Prefill phase: the flash kernel's own reads (attn_prefill_db).
//
// Every other phase either never compares the flash kernel's output (the
// writer phase runs AttnPrefill for its rows) or reaches `q6_load8` only from
// the decode path, where the row arithmetic and the consumption of the staged
// values are someone else's. So: the same launch, twice, with identical
// arguments -- kv_dtype = 0 over the f16 shadow cache and the storage under
// test over the encoded rows -- and `out` must be bit-identical, because
// both caches hold the same logical values and every reader dequantizes into
// the same fp16 registers.
//
// The launch also writes the rows of its own n positions (k_kv_write, or
// k_kv_conv_write in the convolved case) into the cache it reads, and those
// are the last n keys of the visit: an encoded row cannot hold its fp16 row's
// values, so those rows would fail the comparison for a reason that has
// nothing to do with the staging. They are made to agree by construction
// instead -- K/V inputs of {-1, 0, +1} per head (PrefillPlane) that every
// storage represents exactly at f16 precision -- and SameWrittenCells() then
// checks that they do, rather than assuming it.
//
// Cases: one query, 8 queries (several 16-key softmax steps) and 70 queries
// (two 64-query blocks: 64 + 6 rows), at pos0 = 0 and pos0 > 0, with the ring
// both unwrapped and wrapped, plus one 70-query launch written through the
// convolved writer (k_kv_conv_write, exact under the zero taps below). Global
// visits only (swa = 0).

// One plane of the prefill launch's K/V inputs: {-1, 0, +1} per head, varying
// with the token, the head and the lane.
//
// k_kv_write scales K by kf = min(1, qk_thr / (sqrt(ks) + 1e-6)) with ks the
// head's sum of squares <= 128 and qk_thr 30, so kf is exactly 1 and K is
// written as the +-1 / 0 it was handed. Every V head holds 128 values of
// |x| = 1, so vs = 128 exactly and vf = rsqrtf(1 + eps) with eps = 1e-5 (the
// launch's value), i.e. rsqrtf(1.00001) = 0.99999500: V is written as
// +-0.99999500, which f16 stores as +-1.0 (half an ulp below 1 is 2.4e-4, and
// f16's next value down from 1.0 is 1.0 - 2^-11). A block of that f16 row has
// amax 1 and quantizes to 127 stored quants of f16(1/127) (Q8_0) or 31 of
// f16(1/31) (Q6_0); dequantizing those products rounds back to the f16 1.0,
// so the row the launch writes is the same row in all three storages -- which
// SameWrittenCells() checks rather than assumes.
std::vector<float> PrefillPlane(int n, bool keys) {
  std::vector<float> v(static_cast<std::size_t>(n) * kRow);
  for (int t = 0; t < n; ++t)
    for (std::size_t i = 0; i < kRow; ++i) {
      const int h = static_cast<int>(i / i2::kKvDim);
      const int d = static_cast<int>(i % i2::kKvDim);
      const int sign = (t * 3 + h * 7 + d) & 1;
      // K keeps zero values in every 32-value block (so the staging meets a
      // block with a zero sample without meeting an all-zero one); V has none,
      // or a head's vs would drop below 128 and vf would leave 1.
      const bool zero = keys && (t * 7 + h * 5 + d * 3) % 11 == 0;
      v[static_cast<std::size_t>(t) * kRow + i] =
          zero ? 0.0f : (sign ? 1.0f : -1.0f);
    }
  return v;
}

// The cells the launch wrote, decoded from both caches: the row the f16 cache
// holds and the row the encoded cache decodes to (kv_layout.hpp's prose, via
// DecodeValue). The bit-exact comparison of `out` is only meaningful while
// these agree, so a failure here is reported as what it is.
bool SameWrittenCells(const char* label, i2::KvDtype st,
                      const std::uint8_t* rows, const __half* f16rows, int n,
                      int pos0, int cap) {
  const std::size_t row_bytes = i2::KvRowBytes(st);
  for (int t = 0; t < n; ++t) {
    const int cell = (pos0 + t) % cap;
    for (std::size_t i = 0; i < kRow; ++i) {
      const auto at = static_cast<std::size_t>(cell);
      const __half want = f16rows[at * kRow + i];
      const __half got =
          __float2half(DecodeValue(rows + at * row_bytes, st, i));
      if (__builtin_bit_cast(std::uint16_t, want) ==
          __builtin_bit_cast(std::uint16_t, got))
        continue;
      std::printf(
          "FAIL %s cell=%d value=%zu: the launch wrote %g into the fp16 row "
          "and %g into the %s row, so the two caches do not hold the same "
          "row and `out` cannot be compared bit for bit\n",
          label, cell, i, static_cast<double>(__half2float(want)),
          static_cast<double>(__half2float(got)),
          std::string(i2::KvDtypeName(st)).c_str());
      return false;
    }
  }
  return true;
}

bool PrefillPhase(Harness& h, i2::KvDtype st, bool verbose, long* launches) {
  struct PfCase {
    const char* what;
    int n, pos0, cap;
    bool conv;  // raw K/V through k_kv_conv_write instead of k_kv_write
  };
  const PfCase cases[] = {
      {"1 query, first position", 1, 0, h.rows, false},
      {"1 query, 601 keys", 1, 600, h.rows, false},
      {"8 queries, 16-key steps", 8, 608, h.rows, false},
      {"8 queries, wrapped ring", 8, 600, 601, false},
      {"70 queries, two 64-query blocks", 70, 600, h.rows, false},
      {"70 queries, first position", 70, 0, h.rows, false},
      {"70 queries, convolved write", 70, 600, h.rows, true},
  };
  constexpr int kN = 70;           // the largest n above
  constexpr std::size_t kRD = 16;  // RD: r's values per head
  // The query side, at the prefill kernel's sizes and strides: q / out are
  // [n][24][128] as in the decode path, r is [n][24][16] (the decode pads it
  // to the token stride), and qn / rn are the prologue's prepped copies. Only
  // the position-independent tables (qscale, rclip, bt) come from the harness.
  const std::size_t n = kN;
  Dev<float> q(n * kNh * kHd), r(n * kNh * kRD), rn(n * kNh * kRD);
  Dev<__half> qn(n * kNh * kHd);
  Dev<float> sink(n * kNh), out(n * kNh * kHd);
  {
    std::vector<float> qv(q.n), rv(r.n), sv(sink.n);
    for (std::size_t i = 0; i < qv.size(); ++i)
      qv[i] = 0.3f * std::sin(static_cast<float>(i) * 0.073f);
    for (std::size_t i = 0; i < rv.size(); ++i)
      rv[i] = 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < sv.size(); ++i)
      sv[i] = -0.5f + 0.01f * static_cast<float>(i % 7);
    q.Put(qv);
    r.Put(rv);
    sink.Put(sv);
    qn.Put(std::vector<__half>(qn.n, __float2half(0.0f)));
    rn.Put(std::vector<float>(rn.n, 0.0f));
  }
  // The convolved writer's inputs (k_kv_conv_write): all-zero static taps, no
  // dynamic taps and conv_scale = 1 make conv_elem return (xin[3] + 0) * 1,
  // i.e. the token's own raw value — the zero taps are what make the result
  // exact, and the zeroed history keeps xin[i] for idx < 0 well defined and
  // free of inf/NaN (0 * inf would not be 0). So k_kv_conv_write stores exactly
  // what k_kv_write stores for the same PrefillPlane values, and the case stays
  // exact (SameWrittenCells() verifies it like the other cases do).
  const Dev<float> zero_st(std::vector<float>(std::size_t{kRow} * 3, 0.0f));
  const Dev<float> zero_taps(std::vector<float>(std::size_t{kRow} * 4, 0.0f));
  for (const PfCase& c : cases) {
    const Dev<float> k(PrefillPlane(c.n, /*keys=*/true));
    const Dev<float> v(PrefillPlane(c.n, /*keys=*/false));
    // The previous case's launch wrote the rows of its own positions.
    h.PutCaches();
    char label[128];
    std::snprintf(label, sizeof(label), "prefill %s n=%d pos0=%d cap=%d",
                  Name(st).c_str(), c.n, c.pos0, c.cap);
    std::vector<float> res[2];
    for (int run = 0; run < 2; ++run) {
      const bool quantized = run == 1;
      i2::fast::PrefillAttn a{};
      a.n = c.n;
      a.pos0 = c.pos0;
      a.cap = c.cap;
      a.swa = 0;
      if (c.conv) {  // raw K/V: k_kv_conv_write, exact under the zero taps
        a.kraw = k.p;
        a.vraw = v.p;
        a.kst = zero_st.p;
        a.vst = zero_st.p;
        a.kw = zero_taps.p;
        a.vw = zero_taps.p;
        a.kdyn = nullptr;
        a.vdyn = nullptr;
        a.conv_scale = 1.0f;
      } else {  // post-conv K/V: k_kv_write, the engine's prefill write
        a.k = k.p;
        a.v = v.p;
      }
      a.q = q.p;
      a.r = r.p;
      a.qscale = h.qscale.p;
      a.rclip = h.rclip.p;
      a.kc =
          quantized ? static_cast<void*>(h.kQ.p) : static_cast<void*>(h.k16.p);
      a.vc =
          quantized ? static_cast<void*>(h.vQ.p) : static_cast<void*>(h.v16.p);
      a.kv_dtype = quantized ? static_cast<int>(st) : 0;
      a.qn = qn.p;
      a.rn = rn.p;
      a.bt = h.bt.p;
      a.sink = sink.p;
      a.gate = nullptr;
      a.out = out.p;
      a.out16 = nullptr;
      a.qk_thr = 30.0f;
      a.r_thr = 30.0f;
      a.eps = 1e-5f;
      a.tau_floor = 32.0f;
      a.tau_alpha = 0.02f;
      hipStream_t s = nullptr;
      i2::fast::AttnPrefill(s, a);
      Chk("attn_prefill");
      Sync();
      *launches += 1;
      res[run] = out.Get(static_cast<std::size_t>(c.n) * kNh * kHd);
    }
    if (!Compare(label, res[0], res[1], "out"))
      return false;
    // An all-zero output would compare equal whatever the staging reads.
    bool non_zero = false;
    for (const float x : res[0])
      non_zero = non_zero || x != 0.0f;
    if (!non_zero) {
      std::printf(
          "FAIL %s: every output is zero, so the comparison above cannot see "
          "what the staging read\n",
          label);
      return false;
    }
    // The rows the launch wrote must be the same row in both caches, or the
    // comparison above would be comparing two different key sets.
    char kl[144], vl[144];
    std::snprintf(kl, sizeof(kl), "%s K", label);
    std::snprintf(vl, sizeof(vl), "%s V", label);
    // The whole of each cache (the written cells are pos0 + t, mod cap, and
    // `cap <= rows` there).
    const std::vector<__half> k16 = h.k16.Get(h.k16.n);
    const std::vector<__half> v16 = h.v16.Get(h.v16.n);
    const std::vector<std::uint8_t> kq = h.kQ.Get(h.kQ.n);
    const std::vector<std::uint8_t> vq = h.vQ.Get(h.vQ.n);
    if (!SameWrittenCells(kl, st, kq.data(), k16.data(), c.n, c.pos0, c.cap) ||
        !SameWrittenCells(vl, st, vq.data(), v16.data(), c.n, c.pos0, c.cap))
      return false;
    if (verbose)
      std::printf("  ok   %s -- %s\n", label, c.what);
  }
  if (verbose)
    std::printf(
        "ok   prefill: n=1/8/70 at pos0=0 and pos0>0, ring wrapped, "
        "convolved write\n");
  return true;
}

// ---------------------------------------------------------------------------
// Reader phase: one storage, every launch wrapper.
bool ReaderPhase(int rows, i2::KvDtype st, bool verbose) {
  Harness h(rows, st);
  long launches = 0;
  // Decode: positions within the first block, across split boundaries, and
  // past a ring wrap (cap < position), with the split count the engine
  // derives for each position.
  for (const int p : {0, 1, 63, 127, 128, 130, 600, 2047}) {
    for (const int cap : {p + 1, 64}) {
      Case c;
      c.pos = p;
      c.cap = std::min(cap, rows);
      c.nsplit = (p + Bucket(p)) / Bucket(p);
      if (p == 0)
        c.nsplit = 1;
      char label[96];
      std::snprintf(label, sizeof(label), "decode p=%d cap=%d nsplit=%d", p,
                    c.cap, c.nsplit);
      const bool ok = CaseEqual(h, c, /*rows=*/false, label);
      launches += 2;
      if (verbose)
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", label);
      if (!ok)
        return false;
    }
  }
  // Rows: one verification step's rows read the same tiles through
  // q8_load_half -> q8_load8, the prefill reader's dequantize.
  for (const int p : {3, 130, 600}) {
    for (const int nb : {1, 2, 3, 4}) {
      Case c;
      c.pos = p;
      c.cap = std::min(p + nb, rows);
      c.nsplit = (p + Bucket(p)) / Bucket(p);
      for (int i = 0; i < nb; ++i)
        c.positions.push_back(p + i);
      char label[96];
      std::snprintf(label, sizeof(label), "rows p=%d nb=%d nsplit=%d", p, nb,
                    c.nsplit);
      const bool ok = CaseEqual(h, c, /*rows=*/true, label);
      launches += 2;
      if (verbose)
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", label);
      if (!ok)
        return false;
    }
  }
  if (!Addressing(h, verbose, &launches))
    return false;
  if (!SegsPhase(h, verbose, &launches))
    return false;
  if (!FusedPhase(h, st, verbose, &launches))
    return false;
  if (!PrefillPhase(h, st, verbose, &launches))
    return false;
  std::printf(
      "PASS reader %s: fp16 and %s agree bit for bit on %ld launches "
      "(decode, rows, addressing, segs, fused, prefill)\n",
      Name(st).c_str(), Name(st).c_str(), launches);
  return true;
}

// ---------------------------------------------------------------------------
// Writer phase: the kernels that write the rows.
//
// The reader phase encodes its rows on the host, so it cannot check the
// writers: a swapped nibble pair, a quant byte one index off or a scale one
// block off in a writer was invisible (the "every non-zero block peaks at the
// range top" invariant survives a nibble swap). This phase reaches all three
// writers through their public launch wrappers (KvPrep for kvprep_block,
// AttnPrefill for k_kv_write and k_kv_conv_write) without ever reproducing
// their transforms on the host (kf and vf are an rsqrtf and a square root of a
// 128-value sum, not bit-reproducible here):
//
//   1. run the launch with both planes at f16 into a zeroed f16 cache: the
//      written row holds __float2half(x * kf) / __float2half(x * vf), i.e.
//      the post-transform value, and that is the reference;
//   2. run the identical arguments with the storage under test into a zeroed
//      cache of the right row size;
//   3. require the set of non-zero rows of *both* caches to be exactly the
//      distinct cells {(pos0 + t) % cap} of the launch (the store-side oracle:
//      it comes from the launch's arguments, not from the kernel, so a shifted
//      store cell or all tokens landing in one cell fails it);
//   4. decode every written row of both planes with a host decoder written
//      from kv_layout.hpp's prose (not from the device helpers) and require
//      the stored *quant index* to be the f16 reference value's own index
//      (below), the value within tolerance, and the block scale to be the
//      reference block's amax / 127 (Q8_0) or amax / 31 (Q6_0).
//
// Stored index. The writer holds the f32 post-transform value x and stores
// q = round(clamp(x / d)) with d the *stored* fp16 scale; the f16 reference is
// r = f16(x), so |x - r| <= h, the f16 half-ulp of r (round to nearest even).
// x / d is monotone in x and round(clamp()) is monotone, so
//
//   WriterQuant(r - h, d) <= q <= WriterQuant(r + h, d)
//
// is exact and needs no fitted constant. h / d <= 127 * 2^-11 = 0.0621 quant
// units (|r| <= the block amax and d >= amax / 127), so the window spans at
// most two neighbouring quant indices: it is one index unless r sits within
// 0.0621 of a rounding edge, where the writer may legally round either way and
// the f16 reference alone cannot decide (the writer's f32 value is not the
// reference). So a stored quant one index off fails unless the value is inside
// that 6.2 % sliver, and 93.8 % of the row's values must match exactly.
//
// Value tolerance (kept as the second assertion). |q * d - x| <= 0.5 d and
// |r - x| <= 0.5 ulp16(x) <= 2^-11 * 2 |x| <= 9.8e-4 amax (2e-3 allows for a
// second, contracted rounding of the same product), hence
//
//   tol = 0.5 d + 2e-3 amax_ref
//
// i.e. 0.59 % of the block amax for Q8_0 and 2.2 % for Q6_0. On its own that
// is loose for Q8_0 (an off-by-one quant moves a value by d = 0.754 tol), which
// is why the index check above is the primary one.
//
// The scale check allows 1.5e-3 relative: the writer stores d = f16(amax32 /
// 127) (Q8_0) or f16(amax32 / 31) (Q6_0) while the reference only carries
// amax_ref = f16(amax32); the two differ by at most 2^-11 (rounding of the max)
// + 2^-11 (rounding of the quotient) = 9.8e-4 relative, and a block whose
// reference amax is 0 must store scale 0.

// The host inputs of one writer launch: identical for the reference run and
// for the run under test, regenerated from constants on every run (the conv
// histories included).
struct WriterInputs {
  std::vector<float> k, v;        // raw or post-conv projections [n][1024]
  std::vector<float> kst, vst;    // conv histories [1024][3]
  std::vector<float> kw, vw;      // static conv taps [1024][4]
  std::vector<float> kdyn, vdyn;  // dynamic conv taps [n][8][4]
  std::vector<int> pos;           // KvPrep positions, one per token
  int n = 0;

  WriterInputs(int tokens, int pos0) : n(tokens) {
    k = WriterValues(static_cast<std::size_t>(n) * kRow, 0x5bd1e995u);
    v = WriterValues(static_cast<std::size_t>(n) * kRow, 0x1b873593u);
    kst = WriterValues(std::size_t{kRow} * 3, 0x9e3779b9u);
    vst = WriterValues(std::size_t{kRow} * 3, 0x85ebca6bu);
    kw = WriterValues(std::size_t{kRow} * 4, 0xc2b2ae35u);
    vw = WriterValues(std::size_t{kRow} * 4, 0x27d4eb2fu);
    kdyn = WriterValues(static_cast<std::size_t>(n) * 8 * 4, 0x165667b1u);
    vdyn = WriterValues(static_cast<std::size_t>(n) * 8 * 4, 0xd3a2646cu);
    pos.resize(static_cast<std::size_t>(n));
    for (int t = 0; t < n; ++t)
      pos[static_cast<std::size_t>(t)] = pos0 + t;
  }
};

// One writer launch, `n` tokens from `pos0` into `cap` rows.
struct WriterCase {
  const char* what;  // launch, for the failure log
  bool kvprep;       // KvPrep (kvprep_block) instead of AttnPrefill
  bool conv;         // AttnPrefill with raw K/V: k_kv_conv_write
  bool dyn;          // with dynamic conv taps
  bool capture;      // KvPrepArgs::cap (the verification capture)
  bool ri;           // KvPrepArgs::ri (the capture's per-row history index)
  int n, pos0, cap;
};

struct WriterRows {
  std::vector<std::uint8_t> k, v;
  std::vector<float> cap;
  bool ok = true;
};

// The verification capture: the kernel stores the token's own raw K/V value
// (kx[3]) at [tk * 6656 + conv_off + c] and touches nothing else of the row.
bool CheckCapture(const WriterCase& c, const WriterInputs& in,
                  const std::vector<float>& cap) {
  constexpr std::size_t kStride = 6656;
  auto bits = [](float x) { return __builtin_bit_cast(std::uint32_t, x); };
  for (int t = 0; t < c.n; ++t) {
    const float* row = cap.data() + static_cast<std::size_t>(t) * kStride;
    for (std::size_t ch = 0; ch < kRow; ++ch) {
      const std::size_t at = static_cast<std::size_t>(t) * kRow + ch;
      if (bits(row[ch]) != bits(in.k[at]) ||
          bits(row[kRow + ch]) != bits(in.v[at])) {
        std::printf(
            "FAIL kvprep capture token=%d channel=%zu: captured %g/%g, but the "
            "launch's raw K/V is %g/%g\n",
            t, ch, row[ch], row[kRow + ch], in.k[at], in.v[at]);
        return false;
      }
    }
    for (std::size_t ch = 2 * kRow; ch < kStride; ++ch)
      if (bits(row[ch]) != 0) {
        std::printf(
            "FAIL kvprep capture token=%d: the capture wrote channel %zu, "
            "outside the two planes\n",
            t, ch);
        return false;
      }
  }
  return true;
}

WriterRows RunWriter(const WriterCase& c, const WriterInputs& in,
                     i2::KvDtype st) {
  const std::size_t kn = static_cast<std::size_t>(c.cap) * i2::KvRowBytes(st);
  const std::size_t vn = kn;
  Dev<std::uint8_t> kc(kn), vc(vn);
  kc.Put(std::vector<std::uint8_t>(kn, 0));
  vc.Put(std::vector<std::uint8_t>(vn, 0));
  const std::size_t capn = static_cast<std::size_t>(in.n) * 6656;
  Dev<float> capd(c.capture ? capn : 1);
  Dev<int> rid(static_cast<std::size_t>(in.n));
  if (c.capture) {
    capd.Put(std::vector<float>(capn, 0.0f));
    if (c.ri) {
      // j = min(t, 1): a legal per-row index (j <= t) that differs from tk
      // for the tokens past the first.
      std::vector<int> ri(static_cast<std::size_t>(in.n));
      for (int t = 0; t < in.n; ++t)
        ri[static_cast<std::size_t>(t)] = std::min(t, 1);
      rid.Put(ri);
    }
  }
  const Dev<float> k(in.k), v(in.v);
  const int kvd = static_cast<int>(st);
  hipStream_t s = nullptr;
  if (c.kvprep) {
    const Dev<float> kst(in.kst), vst(in.vst), kw(in.kw), vw(in.vw);
    const Dev<float> kdyn(in.kdyn), vdyn(in.vdyn);
    const Dev<int> pos(in.pos);
    // slot->conv holds 3 history values per channel of each plane. Each token
    // gets its own history block: a slot's history is written back per token,
    // so tokens sharing one would race (see the KvPrep note in fast.hpp). One
    // history per token is the shape the engine's batched launches have, where
    // every row is its own slot.
    const Dev<float> conv(WriterValues(
        std::size_t{kRow} * 6 * static_cast<std::size_t>(in.n), 0x7f4a7c15u));
    std::vector<i2::fast::SlotEntry> slots(static_cast<std::size_t>(in.n) * 48);
    for (int t = 0; t < in.n; ++t) {
      i2::fast::SlotEntry e{};
      e.k = kc.p;
      e.v = vc.p;
      e.conv = conv.p + static_cast<std::size_t>(t) * kRow * 6;
      e.cap = c.cap;
      slots[static_cast<std::size_t>(t) * 48] = e;
    }
    const Dev<i2::fast::SlotEntry> slot(slots);
    i2::fast::KvPrepArgs a{};
    a.k = k.p;
    a.v = v.p;
    a.dk = c.dyn ? kdyn.p : nullptr;
    a.dv = c.dyn ? vdyn.p : nullptr;
    a.wk = kw.p;
    a.wv = vw.p;
    a.slot = slot.p;
    a.conv_off_k = 0;
    a.conv_off_v = static_cast<int>(kRow);
    a.pos = pos.p;
    a.scale = 0.75f;
    a.qk_thr = 5.0f;
    a.eps = 1e-5f;
    a.ld = static_cast<int>(kRow);
    a.ldd = 32;
    a.cap = c.capture ? capd.p : nullptr;
    a.ri = c.capture && c.ri ? rid.p : nullptr;
    a.kv_dtype = kvd;
    i2::fast::KvPrep(s, a, in.n);
  } else {
    const Dev<float> kst(in.kst), vst(in.vst), kw(in.kw), vw(in.vw);
    const Dev<float> kdyn(in.kdyn), vdyn(in.vdyn);
    // Query side and the scratch of the flash attention this launch also runs:
    // finite, valid and identical in both runs. Only the K/V rows are checked.
    const std::size_t nq = static_cast<std::size_t>(in.n);
    std::vector<float> q(nq * kNh * kHd), r(nq * kNh * 16), qs(kNh * kHd),
        rc(kNh * 16, 1.0f), rn(nq * kNh * 16), sink(nq * kNh),
        out(nq * kNh * kHd);
    for (std::size_t i = 0; i < q.size(); ++i)
      q[i] = 0.3f * std::sin(static_cast<float>(i) * 0.073f);
    for (std::size_t i = 0; i < r.size(); ++i)
      r[i] = 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < qs.size(); ++i)
      qs[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
    for (std::size_t i = 0; i < sink.size(); ++i)
      sink[i] = -0.5f + 0.01f * static_cast<float>(i % 7);
    const Dev<float> qd(q), rd(r), qsd(qs), rcd(rc), rnd(rn), sinkd(sink),
        outd(out);
    std::vector<__half> qn(nq * kNh * kHd, __float2half(0.0f));
    std::vector<__half> bt(std::size_t{kWin} * 16);
    for (std::size_t i = 0; i < bt.size(); ++i)
      bt[i] = __float2half(0.02f * std::sin(static_cast<float>(i) * 0.05f));
    const Dev<__half> qnd(qn), btd(bt);
    i2::fast::PrefillAttn a{};
    a.n = in.n;
    a.pos0 = c.pos0;
    a.cap = c.cap;
    a.swa = 0;
    if (c.conv) {
      a.kraw = k.p;
      a.vraw = v.p;
      a.kst = kst.p;
      a.vst = vst.p;
      a.kw = kw.p;
      a.vw = vw.p;
      a.kdyn = c.dyn ? kdyn.p : nullptr;
      a.vdyn = c.dyn ? vdyn.p : nullptr;
      a.conv_scale = 0.75f;
    } else {
      a.k = k.p;
      a.v = v.p;
    }
    a.q = qd.p;
    a.r = rd.p;
    a.qscale = qsd.p;
    a.rclip = rcd.p;
    a.kc = kc.p;
    a.vc = vc.p;
    a.kv_dtype = kvd;
    a.qn = qnd.p;
    a.rn = rnd.p;
    a.bt = btd.p;
    a.sink = sinkd.p;
    a.gate = nullptr;
    a.out = outd.p;
    a.out16 = nullptr;
    a.qk_thr = 5.0f;
    a.r_thr = 30.0f;
    a.eps = 1e-5f;
    a.tau_floor = 32.0f;
    a.tau_alpha = 0.02f;
    i2::fast::AttnPrefill(s, a);
  }
  Sync();
  WriterRows rows;
  rows.k = kc.Get(kn);
  rows.v = vc.Get(vn);
  if (c.capture) {
    rows.cap = capd.Get(capn);
    rows.ok = CheckCapture(c, in, rows.cap);
  }
  return rows;
}

constexpr float kWriterScaleTol = 1.5e-3f;  // see the phase comment

struct WriterStats {
  long launches = 0;
  long rows = 0;          // plane rows checked (K and V separately)
  long values = 0;        // values checked
  long index_exact = 0;   // values whose stored index is forced to one value
  long edge = 0;          // values inside the f16 edge band (two may pass)
  long worst_dq = 0;      // |stored index - round(r / d)|, in quants
  float worst_value = 0;  // error / tolerance
  float worst_scale = 0;  // |stored - amax / 127| (Q8_0) or / 31 (Q6_0),
                          // relative
};

bool CheckWritten(const char* label, i2::KvDtype st, const std::uint8_t* row,
                  const __half* ref, WriterStats* acc) {
  const float div = st == i2::KvDtype::kQ8_0 ? 127.0f : 31.0f;
  const auto* scales = reinterpret_cast<const __half*>(row);
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    float amax = 0.0f;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      amax =
          std::fmax(amax, std::fabs(__half2float(ref[b * i2::kKvQ8Block + i])));
    const float d = __half2float(scales[b]);
    const float want = amax / div;
    if (want == 0.0f) {
      if (d != 0.0f) {
        std::printf("FAIL %s block=%zu: nonzero scale %g for zero amax\n",
                    label, b, d);
        return false;
      }
      for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
        if (StoredQuant(row, st, b * i2::kKvQ8Block + i) != 0) {
          std::printf("FAIL %s block=%zu: zero-amax block has a nonzero code\n",
                      label, b);
          return false;
        }
      continue;
    }
    const float drel = std::fabs(d - want) / want;
    if (!(drel <= kWriterScaleTol)) {
      std::printf(
          "FAIL %s block=%zu: stored scale %g, but the fp16 block amax %g / "
          "%g = %g\n",
          label, b, d, amax, div, want);
      return false;
    }
    acc->worst_scale = std::fmax(acc->worst_scale, drel);
    const float tol = 0.5f * d + 2e-3f * amax;
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      const std::size_t at = b * i2::kKvQ8Block + i;
      const float r = __half2float(ref[at]);
      const int q = StoredQuant(row, st, at);
      const int qmid = WriterQuant(r, d, st);
      int qlo = 0, qhi = 0;
      if (d > 0.0f) {
        const float h = HalfUlp(r);
        qlo = WriterQuant(r - h, d, st);
        qhi = WriterQuant(r + h, d, st);
      }
      if (qhi - qlo > 1) {
        std::printf(
            "FAIL %s value %zu: the f16 slack spans %d quants (lo %d, hi %d), "
            "which the derivation above does not allow\n",
            label, at, qhi - qlo, qlo, qhi);
        return false;
      }
      if (q < qlo || q > qhi) {
        std::printf(
            "FAIL %s value %zu: stored quant %d, but the fp16 reference %g / "
            "%g rounds to %d (the writer's f32 value may only move it to "
            "%d..%d)\n",
            label, at, q, r, d, qmid, qlo, qhi);
        return false;
      }
      ++acc->values;
      if (qlo == qhi)
        ++acc->index_exact;
      else
        ++acc->edge;
      acc->worst_dq =
          std::max(acc->worst_dq, static_cast<long>(std::abs(q - qmid)));
      const float got = DecodeValue(row, st, at);
      const float err = std::fabs(got - r);
      if (!(err <= tol)) {
        std::printf(
            "FAIL %s value %zu: decoded %g, fp16 reference %g, "
            "tolerance %g\n",
            label, at, got, r, tol);
        return false;
      }
      if (tol > 0.0f)
        acc->worst_value = std::fmax(acc->worst_value, err / tol);
    }
  }
  return true;
}

// Every writer, both planes, one storage. Returns false on the first row that
// does not match.
bool WriterPhase(i2::KvDtype st, bool verbose) {
  const WriterCase cases[] = {
      // KvPrep: one token, and multi-token launches (each token has its own
      // conv history in RunWriter, so the per-token write-back cannot race),
      // with a ring wrap over cells 7, 0.
      {"kvprep", true, false, false, false, false, 1, 3, 8},
      {"kvprep", true, false, false, false, false, 3, 5, 8},
      {"kvprep", true, false, true, false, false, 2, 7, 8},
      // The verification capture (KvPrepArgs::cap): the same-slot multi-token
      // form, with and without `ri`, wrapping over cells 6, 7, 0, 1.
      {"kvprep capture", true, false, true, true, false, 4, 6, 8},
      {"kvprep capture ri", true, false, true, true, true, 4, 6, 8},
      // AttnPrefill, post-conv K/V: one token and a 4-token wrap (6, 7, 0, 1).
      {"attn_prefill", false, false, false, false, false, 1, 4, 8},
      {"attn_prefill", false, false, false, false, false, 4, 6, 8},
      // AttnPrefill, convolved K/V: with and without dynamic taps, and a wrap.
      {"attn_prefill conv", false, true, false, false, false, 1, 2, 6},
      {"attn_prefill conv", false, true, true, false, false, 3, 4, 6},
  };
  WriterStats acc;
  WriterRows cap0, cap1;
  for (const WriterCase& c : cases) {
    const WriterInputs in(c.n, c.pos0);
    const WriterRows ref = RunWriter(c, in, i2::KvDtype::kF16);
    const WriterRows got = RunWriter(c, in, st);
    acc.launches += 2;
    if (!ref.ok || !got.ok)
      return false;
    // The store-side oracle: from the launch's own positions.
    std::vector<int> cells;
    for (int t = 0; t < c.n; ++t) {
      const int cell = (c.pos0 + t) % c.cap;
      if (std::find(cells.begin(), cells.end(), cell) == cells.end())
        cells.push_back(cell);
    }
    for (int plane = 0; plane < 2; ++plane) {
      char label[128];
      std::snprintf(label, sizeof(label), "%s %s %s %s", Name(st).c_str(),
                    c.what, plane == 0 ? "K" : "V", "fp16 reference");
      // The reference cache is f16 whatever the plane under test is.
      if (!CheckRowSet(label, plane == 0 ? ref.k.data() : ref.v.data(),
                       static_cast<std::size_t>(c.cap), i2::kKvF16RowBytes,
                       cells))
        return false;
      std::snprintf(label, sizeof(label), "%s %s %s %s", Name(st).c_str(),
                    c.what, plane == 0 ? "K" : "V", "quantized");
      if (!CheckRowSet(label, plane == 0 ? got.k.data() : got.v.data(),
                       static_cast<std::size_t>(c.cap), i2::KvRowBytes(st),
                       cells))
        return false;
    }
    for (int t = 0; t < c.n; ++t) {
      const int cell = (c.pos0 + t) % c.cap;
      const auto* from = reinterpret_cast<const __half*>(
          ref.k.data() + static_cast<std::size_t>(cell) * i2::kKvF16RowBytes);
      const auto* fromv = reinterpret_cast<const __half*>(
          ref.v.data() + static_cast<std::size_t>(cell) * i2::kKvF16RowBytes);
      acc.rows += 2;
      char label[128];
      std::snprintf(label, sizeof(label), "%s %s K cell=%d", Name(st).c_str(),
                    c.what, cell);
      if (!CheckWritten(label, st,
                        got.k.data() +
                            static_cast<std::size_t>(cell) * i2::KvRowBytes(st),
                        from, &acc))
        return false;
      std::snprintf(label, sizeof(label), "%s %s V cell=%d", Name(st).c_str(),
                    c.what, cell);
      if (!CheckWritten(label, st,
                        got.v.data() +
                            static_cast<std::size_t>(cell) * i2::KvRowBytes(st),
                        fromv, &acc))
        return false;
    }
    if (c.capture && !c.ri)
      cap0 = ref;
    if (c.capture && c.ri)
      cap1 = ref;
    if (verbose)
      std::printf("  ok   %s %s n=%d pos0=%d cap=%d\n", Name(st).c_str(),
                  c.what, c.n, c.pos0, c.cap);
  }
  // `ri` must be honored: with j = min(t, 1) the taps of the tokens past the
  // first come from the current rows and the history instead of tk-1 .. tk-3,
  // so their rows must differ from the j = tk run.
  if (cap0.k == cap1.k && cap0.v == cap1.v) {
    std::printf(
        "FAIL kvprep capture: ri = min(t, 1) and ri = t wrote the same rows, "
        "so the capture's per-row history index is ignored\n");
    return false;
  }
  std::printf(
      "PASS writer %s: %ld launches, %ld rows (K and V), %ld values, stored "
      "index exact for %.2f%% (%ld in the f16 edge band), worst |dq| %ld, "
      "worst value %.2f of tolerance, worst scale %.1e relative\n",
      Name(st).c_str(), acc.launches, acc.rows, acc.values,
      100.0 * static_cast<double>(acc.index_exact) /
          static_cast<double>(acc.values),
      acc.edge, acc.worst_dq, acc.worst_value, acc.worst_scale);
  return true;
}

// ---------------------------------------------------------------------------
// Row-format phase: non-finite blocks, scale saturation, subnormal and
// underflowing scales, and requantise fixed point.
//
// The reader and writer phases use finite, moderate values, so the block
// edge rules rest on code inspection alone. This phase sends crafted K blocks
// through both production writers -- `k_kv_write` (AttnPrefill) and
// `kvprep_block` (KvPrep) -- with qk_thr = infinity so the K normalisation
// factor kf is exactly 1 (fminf(1, inf / ... or inf / NaN) = 1), and in KvPrep
// a static tap 3 of 1e-30 whose product with finite x rounds out of x + ky
// (x + x * 1e-30 == x for these magnitudes) while 1e-30 * Inf stays Inf and
// 1e-30 * NaN stays NaN. The V inputs are zero. The stored K rows must match
// the host encoder written from kv_layout.hpp's prose (EncodeQ8Row /
// EncodeQ6Row, including the non-finite and scale rules), and the block
// expectations are checked explicitly. Decoding a row with DecodeValue and
// writing it again reproduces the row bit for bit on every crafted row; the
// readers' one-f16-rounding decode does the same on the dedicated
// power-of-two-scale row. Those edge rows go through the host decoder and
// writer; the GPU reader kernels are compared on the normal cache in
// ReaderPhase.

enum : std::size_t {
  kCraftNonFinite = 0,  // row 0: non-finite blocks
  kCraftExtremes = 1,   // row 1: saturation, zero and tiny scales
  kCraftFinite = 2,     // row 2: finite code coverage / fixed point
  kCraftRows = 3,
  kCraftMixedNan = 0,
  kCraftAllNan = 1,
  kCraftMixedInf = 2,
  kCraftAllInf = 3,
  kCraftNanInf = 4,
  kCraftSaturate = 0,
  kCraftBoundary = 1,
  kCraftHuge = 2,
  kCraftZero = 3,
  kCraftUnderflow = 4,
  kCraftSubnormal = 5,
  kCraftNanLane = 5,  // value index inside block kCraftMixedNan
};

std::vector<std::vector<float>> CraftedKRows(i2::KvDtype st) {
  std::vector<std::vector<float>> rows(kCraftRows,
                                       std::vector<float>(kRow, 0.0f));
  auto set_block = [&](std::size_t r, std::size_t b,
                       const std::vector<float>& v) {
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      rows[r][b * i2::kKvQ8Block + i] = v[i];
  };
  // A finite pattern for every block not overridden below, so each row is a
  // complete row and not just edge blocks.
  for (std::size_t r = 0; r < kCraftRows; ++r)
    for (std::size_t i = 0; i < kRow; ++i)
      rows[r][i] = 0.6f * std::sin(static_cast<float>(i + 31 * r) * 0.047f) +
                   0.05f * std::cos(static_cast<float>(i) * 0.19f);
  std::vector<float> v(i2::kKvQ8Block);
  // Row 0: non-finite blocks. A block mixing NaN with finite values has a
  // finite amax, so the NaN lane stores 0 while the finite lanes quantize
  // normally; a block whose amax itself is not finite stores scale 0 and zero
  // codes.
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = 0.25f * static_cast<float>(static_cast<int>(i % 9) - 4);
  v[0] = 4.0f;
  v[kCraftNanLane] = std::numeric_limits<float>::quiet_NaN();
  set_block(kCraftNonFinite, kCraftMixedNan, v);
  std::fill(v.begin(), v.end(), std::numeric_limits<float>::quiet_NaN());
  set_block(kCraftNonFinite, kCraftAllNan, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = 0.5f * static_cast<float>(static_cast<int>(i % 5) - 2);
  v[2] = std::numeric_limits<float>::infinity();
  v[7] = -std::numeric_limits<float>::infinity();
  set_block(kCraftNonFinite, kCraftMixedInf, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = (i & 1) ? -std::numeric_limits<float>::infinity()
                   : std::numeric_limits<float>::infinity();
  set_block(kCraftNonFinite, kCraftAllInf, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = 0.5f * static_cast<float>(static_cast<int>(i % 3) - 1);
  v[1] = std::numeric_limits<float>::quiet_NaN();
  v[2] = std::numeric_limits<float>::infinity();
  set_block(kCraftNonFinite, kCraftNanInf, v);
  // Row 1: extremes and small scales.
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = (i & 1) ? -1e8f : 1e8f;
  v[5] = 2e8f;
  v[6] = -0.0f;
  set_block(kCraftExtremes, kCraftSaturate, v);
  for (std::size_t i = 0; i < v.size(); ++i) {
    const float mag = 65472.0f - static_cast<float>(i) * 2000.0f;
    v[i] = (i & 1) ? -mag : mag;
  }
  v[0] = 65472.0f;
  v[1] = -65472.0f;
  set_block(kCraftExtremes, kCraftBoundary, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = (i & 1) ? -1e30f : 1e30f;
  v[2] = 1e20f;
  v[3] = -1e20f;
  set_block(kCraftExtremes, kCraftHuge, v);
  std::fill(v.begin(), v.end(), 0.0f);
  set_block(kCraftExtremes, kCraftZero, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = ((i & 1) ? -1.0f : 1.0f) * (1e-7f * static_cast<float>(1 + i % 3));
  v[0] = 3e-7f;
  set_block(kCraftExtremes, kCraftUnderflow, v);
  for (std::size_t i = 0; i < v.size(); ++i)
    v[i] = ((i & 1) ? -1.0f : 1.0f) *
           (1e-5f * static_cast<float>(1 + i % 4) / 4.0f);
  v[0] = 1e-5f;
  v[1] = -1e-5f;
  set_block(kCraftExtremes, kCraftSubnormal, v);
  // Row 2: finite blocks covering every code over power-of-two scales, so
  // q * d is exact in f16 and the reader-rounded requantise is a fixed point.
  const int code_max = st == i2::KvDtype::kQ8_0 ? 127 : 31;
  const int exp_base = st == i2::KvDtype::kQ8_0 ? -8 : -5;
  for (std::size_t b = 0; b < i2::kKvQ8Blocks; ++b) {
    const float scale = std::ldexp(1.0f, exp_base + static_cast<int>(b % 8));
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
      int code =
          (static_cast<int>(i * 13 + b * 5) % (2 * code_max + 1)) - code_max;
      if (i == 0)
        code = code_max;
      else if (i == 1)
        code = -code_max;
      rows[kCraftFinite][b * i2::kKvQ8Block + i] =
          static_cast<float>(code) * scale;
    }
  }
  return rows;
}

struct FormatRows {
  std::vector<std::uint8_t> k, v;
};

FormatRows RunFormatPrefill(const std::vector<std::vector<float>>& rows,
                            i2::KvDtype st, long* launches) {
  const int n = static_cast<int>(rows.size());
  const std::size_t row_bytes = i2::KvRowBytes(st);
  std::vector<float> k(static_cast<std::size_t>(n) * kRow);
  for (int r = 0; r < n; ++r)
    std::memcpy(k.data() + static_cast<std::size_t>(r) * kRow,
                rows[static_cast<std::size_t>(r)].data(), kRow * sizeof(float));
  const std::vector<float> v(k.size(), 0.0f);
  Dev<std::uint8_t> kc(static_cast<std::size_t>(n) * row_bytes);
  Dev<std::uint8_t> vc(static_cast<std::size_t>(n) * row_bytes);
  kc.Put(std::vector<std::uint8_t>(kc.n, 0));
  vc.Put(std::vector<std::uint8_t>(vc.n, 0));
  const Dev<float> kd(k), vd(v);
  const std::size_t nq = static_cast<std::size_t>(n);
  Dev<float> q(nq * kNh * kHd), r(nq * kNh * 16), qscale(kNh * kHd),
      rclip(kNh * 16), rn(nq * kNh * 16), sink(nq * kNh), out(nq * kNh * kHd);
  Dev<__half> qn(nq * kNh * kHd), bt(std::size_t{kWin} * 16);
  {
    std::vector<float> qv(q.n), rv(r.n), qs(qscale.n), rc(rclip.n, 1.0f),
        rnv(rn.n, 0.0f), sv(sink.n), ov(out.n, 0.0f);
    for (std::size_t i = 0; i < qv.size(); ++i)
      qv[i] = 0.3f * std::sin(static_cast<float>(i) * 0.073f);
    for (std::size_t i = 0; i < rv.size(); ++i)
      rv[i] = 0.2f * std::cos(static_cast<float>(i) * 0.11f);
    for (std::size_t i = 0; i < qs.size(); ++i)
      qs[i] = 0.9f + 0.1f * std::cos(static_cast<float>(i) * 0.017f);
    for (std::size_t i = 0; i < sv.size(); ++i)
      sv[i] = -0.5f + 0.01f * static_cast<float>(i % 7);
    q.Put(qv);
    r.Put(rv);
    qscale.Put(qs);
    rclip.Put(rc);
    rn.Put(rnv);
    sink.Put(sv);
    out.Put(ov);
    qn.Put(std::vector<__half>(qn.n, __float2half(0.0f)));
    std::vector<__half> btv(bt.n);
    for (std::size_t i = 0; i < btv.size(); ++i)
      btv[i] = __float2half(0.02f * std::sin(static_cast<float>(i) * 0.05f));
    bt.Put(btv);
  }
  i2::fast::PrefillAttn a{};
  a.n = n;
  a.pos0 = 0;
  a.cap = n;
  a.swa = 0;
  a.k = kd.p;
  a.v = vd.p;
  a.q = q.p;
  a.r = r.p;
  a.qscale = qscale.p;
  a.rclip = rclip.p;
  a.kc = kc.p;
  a.vc = vc.p;
  a.kv_dtype = static_cast<int>(st);
  a.qn = qn.p;
  a.rn = rn.p;
  a.bt = bt.p;
  a.sink = sink.p;
  a.gate = nullptr;
  a.out = out.p;
  a.out16 = nullptr;
  a.qk_thr = std::numeric_limits<float>::infinity();
  a.r_thr = 30.0f;
  a.eps = 1e-5f;
  a.tau_floor = 32.0f;
  a.tau_alpha = 0.02f;
  hipStream_t s = nullptr;
  i2::fast::AttnPrefill(s, a);
  Chk("attn_prefill row format");
  Sync();
  *launches += 1;
  FormatRows res;
  res.k = kc.Get(kc.n);
  res.v = vc.Get(vc.n);
  return res;
}

FormatRows RunFormatKvPrep(const std::vector<std::vector<float>>& rows,
                           i2::KvDtype st, long* launches) {
  const int n = static_cast<int>(rows.size());
  const std::size_t row_bytes = i2::KvRowBytes(st);
  std::vector<float> k(static_cast<std::size_t>(n) * kRow);
  for (int r = 0; r < n; ++r)
    std::memcpy(k.data() + static_cast<std::size_t>(r) * kRow,
                rows[static_cast<std::size_t>(r)].data(), kRow * sizeof(float));
  const std::vector<float> v(k.size(), 0.0f);
  Dev<std::uint8_t> kc(static_cast<std::size_t>(n) * row_bytes);
  Dev<std::uint8_t> vc(static_cast<std::size_t>(n) * row_bytes);
  kc.Put(std::vector<std::uint8_t>(kc.n, 0));
  vc.Put(std::vector<std::uint8_t>(vc.n, 0));
  const Dev<float> kd(k), vd(v);
  std::vector<float> wk(std::size_t{kRow} * 4, 0.0f);
  for (std::size_t c = 0; c < kRow; ++c)
    wk[c * 4 + 3] = 1e-30f;
  const Dev<float> wkd(wk);
  const Dev<float> wvd(std::vector<float>(std::size_t{kRow} * 4, 0.0f));
  const Dev<float> conv(std::vector<float>(
      std::size_t{kRow} * 6 * static_cast<std::size_t>(n), 0.0f));
  std::vector<i2::fast::SlotEntry> slots(
      static_cast<std::size_t>(n) * 48,
      i2::fast::SlotEntry{nullptr, nullptr, nullptr, 0, 0});
  for (int t = 0; t < n; ++t) {
    i2::fast::SlotEntry& e = slots[static_cast<std::size_t>(t) * 48];
    e.k = kc.p;
    e.v = vc.p;
    e.conv = conv.p + static_cast<std::size_t>(t) * kRow * 6;
    e.cap = n;
  }
  const Dev<i2::fast::SlotEntry> slotd(slots);
  std::vector<int> pos(static_cast<std::size_t>(n));
  for (int t = 0; t < n; ++t)
    pos[static_cast<std::size_t>(t)] = t;
  const Dev<int> posd(pos);
  i2::fast::KvPrepArgs a{};
  a.k = kd.p;
  a.v = vd.p;
  a.dk = nullptr;
  a.dv = nullptr;
  a.wk = wkd.p;
  a.wv = wvd.p;
  a.slot = slotd.p;
  a.conv_off_k = 0;
  a.conv_off_v = static_cast<int>(kRow);
  a.pos = posd.p;
  a.scale = 1.0f;
  a.qk_thr = std::numeric_limits<float>::infinity();
  a.eps = 1e-5f;
  a.ld = static_cast<int>(kRow);
  a.ldd = 32;
  a.cap = nullptr;
  a.ri = nullptr;
  a.kv_dtype = static_cast<int>(st);
  hipStream_t s = nullptr;
  i2::fast::KvPrep(s, a, n);
  Chk("kvprep row format");
  Sync();
  *launches += 1;
  FormatRows res;
  res.k = kc.Get(kc.n);
  res.v = vc.Get(vc.n);
  return res;
}

std::vector<std::uint8_t> HostEncodedRow(i2::KvDtype st, const float* values) {
  if (st == i2::KvDtype::kQ8_0)
    return EncodeQ8Row(values).bytes;
  if (st == i2::KvDtype::kQ6_0)
    return EncodeQ6Row(values).bytes;
  throw std::runtime_error("no host encoder for this storage");
}

bool RowFormatPhase(i2::KvDtype st, bool verbose, long* launches) {
  const std::vector<std::vector<float>> rows = CraftedKRows(st);
  const std::size_t n = rows.size();
  const std::size_t row_bytes = i2::KvRowBytes(st);
  const int code_max = st == i2::KvDtype::kQ8_0 ? 127 : 31;
  const float max_scale =
      st == i2::KvDtype::kQ8_0 ? i2::kKvQ8MaxScale : i2::kKvQ6MaxScale;
  const FormatRows prefill = RunFormatPrefill(rows, st, launches);
  const FormatRows kvprep = RunFormatKvPrep(rows, st, launches);
  bool ok = true;
  auto row_ptr = [&](const std::vector<std::uint8_t>& bytes, std::size_t r) {
    return bytes.data() + r * row_bytes;
  };
  // Every K row of both writers must equal the host encoder, and the zero V
  // inputs must leave zero rows.
  for (int writer = 0; writer < 2; ++writer) {
    const char* wname = writer == 0 ? "attn_prefill" : "kvprep";
    const FormatRows& out = writer == 0 ? prefill : kvprep;
    for (std::size_t r = 0; r < n; ++r) {
      const std::vector<std::uint8_t> want = HostEncodedRow(st, rows[r].data());
      const std::uint8_t* got = row_ptr(out.k, r);
      if (std::memcmp(got, want.data(), row_bytes) != 0) {
        std::size_t at = 0;
        while (at < row_bytes && got[at] == want[at])
          ++at;
        std::printf(
            "FAIL row-format %s %s row %zu: K row differs from the host "
            "encoder at byte %zu (got 0x%02x, want 0x%02x)\n",
            Name(st).c_str(), wname, r, at, at < row_bytes ? got[at] : 0,
            at < row_bytes ? want[at] : 0);
        ok = false;
      }
      const std::uint8_t* vrow = row_ptr(out.v, r);
      for (std::size_t i = 0; i < row_bytes; ++i) {
        if (vrow[i] != 0) {
          std::printf(
              "FAIL row-format %s %s row %zu: zero V input stored a non-zero "
              "byte %zu\n",
              Name(st).c_str(), wname, r, i);
          ok = false;
          break;
        }
      }
    }
  }
  auto scale_bits = [&](const std::uint8_t* row, std::size_t block) {
    std::uint16_t bits = 0;
    std::memcpy(&bits, row + 2 * block, 2);
    return bits;
  };
  auto scale_value = [&](const std::uint8_t* row, std::size_t block) {
    std::uint16_t bits = scale_bits(row, block);
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
  };
  auto check_zero_block = [&](const char* what, const std::uint8_t* row,
                              std::size_t block) {
    if (scale_bits(row, block) != 0) {
      std::printf("FAIL row-format %s %s: scale is not +0 (bits 0x%04x)\n",
                  Name(st).c_str(), what, scale_bits(row, block));
      ok = false;
    }
    for (std::size_t i = 0; i < i2::kKvQ8Block; ++i)
      if (StoredQuant(row, st, block * i2::kKvQ8Block + i) != 0) {
        std::printf("FAIL row-format %s %s: zero block has a non-zero code\n",
                    Name(st).c_str(), what);
        ok = false;
        break;
      }
  };
  for (int writer = 0; writer < 2; ++writer) {
    const char* wname = writer == 0 ? "attn_prefill" : "kvprep";
    const std::uint8_t* row0 =
        row_ptr(writer == 0 ? prefill.k : kvprep.k, kCraftNonFinite);
    const std::uint8_t* row1 =
        row_ptr(writer == 0 ? prefill.k : kvprep.k, kCraftExtremes);
    // Mixed NaN + finite: finite scale, NaN lane stored as 0, max lane peaks.
    const std::size_t mixed = kCraftMixedNan * i2::kKvQ8Block;
    if (scale_value(row0, kCraftMixedNan) <= 0.0f ||
        StoredQuant(row0, st, mixed + kCraftNanLane) != 0 ||
        std::abs(StoredQuant(row0, st, mixed)) != code_max) {
      std::printf(
          "FAIL row-format %s %s: mixed NaN block scale %g, NaN lane code "
          "%d, max lane code %d\n",
          Name(st).c_str(), wname,
          static_cast<double>(scale_value(row0, kCraftMixedNan)),
          StoredQuant(row0, st, mixed + kCraftNanLane),
          StoredQuant(row0, st, mixed));
      ok = false;
    }
    check_zero_block("all-NaN block", row0, kCraftAllNan);
    check_zero_block("mixed Inf block", row0, kCraftMixedInf);
    check_zero_block("all-Inf block", row0, kCraftAllInf);
    check_zero_block("NaN+Inf block", row0, kCraftNanInf);
    // Saturation: the scale clamps to the storage maximum with the range-top
    // codes. Q8_0 clamps at 515.5 (127 * 515.5 = 65,468.5) and Q6_0 at 2,112
    // (31 * 2,112 = 65,472), so every decoded value stays inside f16.
    for (const std::size_t block :
         {kCraftSaturate, kCraftBoundary, kCraftHuge}) {
      // 65,472 is just above 127 * 515.5 for Q8_0 and exactly 31 * 2,112 for
      // Q6_0, so all three blocks clamp to the storage maximum.
      if (scale_value(row1, block) != max_scale) {
        std::printf(
            "FAIL row-format %s %s: block %zu scale %g, expected the "
            "clamped %g\n",
            Name(st).c_str(), wname, block,
            static_cast<double>(scale_value(row1, block)),
            static_cast<double>(max_scale));
        ok = false;
      }
      int lo = 0, hi = 0;
      for (std::size_t i = 0; i < i2::kKvQ8Block; ++i) {
        const std::size_t at = block * i2::kKvQ8Block + i;
        const int code = StoredQuant(row1, st, at);
        lo = std::min(lo, code);
        hi = std::max(hi, code);
        {
          const float dec = DecodeValue(row1, st, at);
          if (!std::isfinite(dec) || std::fabs(dec) > 65504.0f) {
            std::printf(
                "FAIL row-format %s %s: saturated block %zu decodes to "
                "non-finite or overflowing %g\n",
                Name(st).c_str(), wname, block, static_cast<double>(dec));
            ok = false;
          }
        }
      }
      if (lo != -code_max || hi != code_max) {
        std::printf(
            "FAIL row-format %s %s: saturated block %zu codes span %d..%d, "
            "not +-%d\n",
            Name(st).c_str(), wname, block, lo, hi, code_max);
        ok = false;
      }
    }
    check_zero_block("zero block", row1, kCraftZero);
    check_zero_block("underflow block", row1, kCraftUnderflow);
    const std::uint16_t sub_bits = scale_bits(row1, kCraftSubnormal);
    if (sub_bits == 0 || ((sub_bits >> 10) & 0x1FU) != 0) {
      std::printf(
          "FAIL row-format %s %s: subnormal block scale bits 0x%04x are not "
          "a non-zero subnormal\n",
          Name(st).c_str(), wname, sub_bits);
      ok = false;
    }
  }
  // Requantise fixed point: write -> read -> write must give the same row
  // bytes. First the exact q * d decode on every crafted row (including the
  // edge blocks), then the readers' one-f16-rounding decode on the dedicated
  // power-of-two-scale row; a general block's rounded amax can sit one f16
  // ulp away from q * d and shift its scale by one ulp.
  std::vector<std::vector<float>> decoded;
  for (std::size_t r = 0; r < n; ++r) {
    const std::uint8_t* row = row_ptr(prefill.k, r);
    std::vector<float> values(kRow);
    for (std::size_t i = 0; i < kRow; ++i) {
      values[i] = DecodeValue(row, st, i);
      if (!std::isfinite(values[i])) {
        std::printf(
            "FAIL row-format %s: row %zu value %zu decoded to non-finite %g\n",
            Name(st).c_str(), r, i, static_cast<double>(values[i]));
        return false;
      }
    }
    decoded.push_back(std::move(values));
  }
  const FormatRows exact_again = RunFormatPrefill(decoded, st, launches);
  for (std::size_t r = 0; r < n; ++r) {
    const std::uint8_t* before = row_ptr(prefill.k, r);
    const std::uint8_t* after = row_ptr(exact_again.k, r);
    if (std::memcmp(before, after, row_bytes) != 0) {
      std::size_t at = 0;
      while (at < row_bytes && before[at] == after[at])
        ++at;
      std::printf(
          "FAIL row-format %s: row %zu is not a requantise fixed point "
          "(byte %zu: 0x%02x -> 0x%02x)\n",
          Name(st).c_str(), r, at, before[at], after[at]);
      ok = false;
    }
  }
  {
    const std::uint8_t* row = row_ptr(prefill.k, kCraftFinite);
    std::vector<float> values(kRow);
    for (std::size_t i = 0; i < kRow; ++i)
      values[i] = __half2float(__float2half(DecodeValue(row, st, i)));
    const FormatRows rounded_again = RunFormatPrefill({values}, st, launches);
    const std::uint8_t* after = row_ptr(rounded_again.k, 0);
    if (std::memcmp(row, after, row_bytes) != 0) {
      std::size_t at = 0;
      while (at < row_bytes && row[at] == after[at])
        ++at;
      std::printf(
          "FAIL row-format %s: f16-rounded row %zu is not a requantise fixed "
          "point (byte %zu: 0x%02x -> 0x%02x)\n",
          Name(st).c_str(), kCraftFinite, at, row[at], after[at]);
      ok = false;
    }
  }
  if (verbose)
    std::printf(
        "%s row-format %s: non-finite blocks, scale clamp %.0f, "
        "subnormal/underflow, fixed point %zu rows + f16-rounded\n",
        ok ? "ok  " : "FAIL", Name(st).c_str(), static_cast<double>(max_scale),
        n);
  if (ok)
    std::printf(
        "PASS row-format %s: %zu crafted rows x 2 writers byte-exact, "
        "fixed point %zu rows + f16-rounded\n",
        Name(st).c_str(), n, n);
  return ok;
}

}  // namespace

// ---------------------------------------------------------------------------
// Parse/format and refusal checks, then the mutation phase.
bool ParseChecks() {
  bool ok = true;
  auto expect = [&](bool cond, const char* what) {
    if (!cond) {
      std::printf("FAIL parse: %s\n", what);
      ok = false;
    }
    return cond;
  };
  expect(i2::kKvQ6RowBytes == 832 && i2::kKvQ8RowBytes == 1088 &&
             i2::kKvF16RowBytes == 2048,
         "row byte constants");
  expect(i2::KvRowBytes(i2::KvDtype::kF16) == 2048 &&
             i2::KvRowBytes(i2::KvDtype::kQ8_0) == 1088 &&
             i2::KvRowBytes(i2::KvDtype::kQ6_0) == 832,
         "KvRowBytes of each storage");
  expect(i2::KvDtypeName(i2::KvDtype::kF16) == "f16" &&
             i2::KvDtypeName(i2::KvDtype::kQ8_0) == "q8_0" &&
             i2::KvDtypeName(i2::KvDtype::kQ6_0) == "q6_0",
         "KvDtypeName of each storage");
  expect(i2::KvLayoutVersion(i2::KvDtype::kF16) == 1 &&
             i2::KvLayoutVersion(i2::KvDtype::kQ8_0) == 2 &&
             i2::KvLayoutVersion(i2::KvDtype::kQ6_0) == 3,
         "KvLayoutVersion 1/2/3");
  expect(i2::ParseKvDtype("q6_0") == i2::KvDtype::kQ6_0 &&
             i2::ParseKvDtype("q8_0") == i2::KvDtype::kQ8_0 &&
             i2::ParseKvDtype("f16") == i2::KvDtype::kF16,
         "ParseKvDtype accepted spellings");
  for (const char* bad : {"", "q4_0", "Q6_0", "q6", "bogus"}) {
    bool threw = false;
    try {
      (void)i2::ParseKvDtype(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    expect(threw, "ParseKvDtype refuses an unknown spelling");
  }
  bool threw = false;
  try {
    (void)i2::KvLayoutVersion(static_cast<i2::KvDtype>(7));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "KvLayoutVersion refuses an unknown dtype");
  threw = false;
  try {
    (void)i2::KvRowBytes(static_cast<i2::KvDtype>(7));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "KvRowBytes refuses an unknown dtype");
  threw = false;
  try {
    (void)i2::KvDtypeName(static_cast<i2::KvDtype>(7));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  expect(threw, "KvDtypeName refuses an unknown dtype");
  if (!ok)
    return false;
  std::printf("ok   parse/format: q6_0 832 B, versions 1/2/3, refusals\n");
  return true;
}

bool RefusalChecks() {
  bool ok = true;
  auto refuses = [&](const char* what, const auto& fn) {
    bool threw = false;
    try {
      fn();
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      std::printf("FAIL refusal: %s accepted an invalid dtype\n", what);
      ok = false;
    }
  };
  for (const int bad : {-1, 3, 99}) {
    i2::fast::KvPrepArgs k{};
    k.kv_dtype = bad;
    refuses("KvPrep", [&] { i2::fast::KvPrep(nullptr, k); });
    i2::fast::AttnArgs a{};
    a.kv_dtype = bad;
    refuses("AttnDecode", [&] { i2::fast::AttnDecode(nullptr, a); });
    refuses("AttnDecodeRows", [&] { i2::fast::AttnDecodeRows(nullptr, a, 1); });
    refuses("AttnDecodeSegs",
            [&] { i2::fast::AttnDecodeSegs(nullptr, a, 1, nullptr); });
    i2::fast::PrefillAttn p{};
    p.kv_dtype = bad;
    refuses("AttnPrefill", [&] { i2::fast::AttnPrefill(nullptr, p); });
    refuses("KvAttnDecode", [&] { i2::fast::KvAttnDecode(nullptr, k, a); });
  }
  {
    i2::fast::KvPrepArgs k{};
    k.kv_dtype = static_cast<int>(i2::KvDtype::kQ8_0);
    i2::fast::AttnArgs a{};
    a.kv_dtype = static_cast<int>(i2::KvDtype::kQ6_0);
    refuses("KvAttnDecode mismatch",
            [&] { i2::fast::KvAttnDecode(nullptr, k, a); });
  }
  if (!ok)
    return false;
  std::printf("ok   refusal: unknown kv_dtype rejected by every wrapper\n");
  return true;
}

// Mutate one byte of a cache row and require the quantized reader's output to
// change. A reader that ignores the scales, the low nibbles/quants, the high
// bit plane or reads the wrong head cannot pass. The row is restored after
// each mutation.
bool MutationPhase(i2::KvDtype st, bool verbose) {
  Harness h(2048, st);
  Case c;
  c.pos = 63;
  c.cap = h.rows;
  c.nsplit = 1;
  const Result base = Run(h, c, /*quantized=*/true, /*rows=*/false);
  const std::size_t row_bytes = i2::KvRowBytes(st);
  const int row = 63;
  struct Field {
    const char* what;
    std::size_t offset;
  };
  std::vector<Field> fields;
  fields.reserve(8);
  fields.push_back({"scale h0 b1", 2});
  fields.push_back({"scale h3 b2", 28});
  if (st == i2::KvDtype::kQ8_0) {
    fields.push_back({"quant h1 v0", i2::kKvQ8QuantOffset + 128});
    fields.push_back({"quant h7 v0", i2::kKvQ8QuantOffset + 7 * 128});
  } else {
    fields.push_back({"nibble h1 v0/1", i2::KvQ6HeadNibbleOffset(1)});
    fields.push_back({"nibble h7 v0/1", i2::KvQ6HeadNibbleOffset(7)});
    fields.push_back({"high h1 v0..3", i2::KvQ6HeadHighOffset(1)});
    fields.push_back({"high h7 v0..3", i2::KvQ6HeadHighOffset(7)});
  }
  bool ok = true;
  for (int plane = 0; plane < 2; ++plane) {
    Dev<std::uint8_t>& buf = plane == 0 ? h.kQ : h.vQ;
    std::vector<std::uint8_t> saved(row_bytes);
    const std::size_t at = static_cast<std::size_t>(row) * row_bytes;
    if (hipMemcpy(saved.data(), buf.p + at, row_bytes, hipMemcpyDeviceToHost) !=
        hipSuccess)
      throw std::runtime_error("mutation read failed");
    for (const Field& f : fields) {
      std::vector<std::uint8_t> mut = saved;
      if (std::strncmp(f.what, "scale", 5) == 0) {
        std::uint16_t bits;
        std::memcpy(&bits, &mut[f.offset], 2);
        const int exp = (bits >> 10) & 0x1F;
        const int next = exp > 0 && exp < 30 ? exp + 1 : 29;
        bits = static_cast<std::uint16_t>((bits & 0x83FFU) | (next << 10));
        std::memcpy(&mut[f.offset], &bits, 2);
      } else {
        mut[f.offset] ^= 0xA5;
      }
      if (hipMemcpy(buf.p + at, mut.data(), row_bytes, hipMemcpyHostToDevice) !=
          hipSuccess)
        throw std::runtime_error("mutation write failed");
      const Result got = Run(h, c, /*quantized=*/true, /*rows=*/false);
      if (hipMemcpy(buf.p + at, saved.data(), row_bytes,
                    hipMemcpyHostToDevice) != hipSuccess)
        throw std::runtime_error("mutation restore failed");
      if (Same(base, got)) {
        std::printf(
            "FAIL mutation %s %s %s: output unchanged after mutating byte "
            "%zu\n",
            Name(st).c_str(), plane == 0 ? "K" : "V", f.what, f.offset);
        ok = false;
      }
    }
  }
  if (!ok)
    return false;
  if (verbose)
    std::printf("ok   mutation %s: one byte per field changed the read\n",
                Name(st).c_str());
  return true;
}

int main(int argc, char** argv) {
  int rows = 2048;
  bool verbose = false;
  bool filtered = false;
  std::vector<i2::KvDtype> storages;
  try {
    for (int i = 1; i < argc; ++i) {
      const std::string k = argv[i];
      if (k == "--rows" && i + 1 < argc)
        rows = std::atoi(argv[++i]);
      else if (k == "--verbose")
        verbose = true;
      else if (k == "--kv-dtype" && i + 1 < argc) {
        storages = {i2::ParseKvDtype(argv[++i])};
        filtered = true;
      } else {
        std::fprintf(stderr,
                     "usage: %s [--rows N] [--verbose] "
                     "[--kv-dtype q8_0|q6_0]\n",
                     argv[0]);
        return 2;
      }
    }
    if (!filtered)
      storages = {i2::KvDtype::kQ8_0, i2::KvDtype::kQ6_0};
    for (const i2::KvDtype st : storages) {
      if (st == i2::KvDtype::kF16) {
        std::fprintf(stderr,
                     "%s: --kv-dtype f16 is not testable: an fp16 run compares "
                     "the fp16 path with itself. Use q8_0 or q6_0.\n",
                     argv[0]);
        return 2;
      }
    }
  } catch (const std::exception& e) {
    // An unknown storage is a usage error, not a crash.
    std::fprintf(stderr, "%s: %s\n", argv[0], e.what());
    std::fprintf(stderr,
                 "usage: %s [--rows N] [--verbose] "
                 "[--kv-dtype q8_0|q6_0]\n",
                 argv[0]);
    return 2;
  }
  if (rows < 2048) {
    std::fprintf(stderr, "need --rows >= 2048\n");
    return 2;
  }
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    // 77 keeps a CTest registration honest (SKIP_RETURN_CODE).
    std::printf("SKIP: no HIP device\n");
    return 77;
  }
  try {
    if (!ParseChecks() || !RefusalChecks())
      return 1;
    for (const i2::KvDtype st : storages) {
      if (!ReaderPhase(rows, st, verbose))
        return 1;
      if (!MutationPhase(st, verbose))
        return 1;
      if (!WriterPhase(st, verbose))
        return 1;
      long row_format_launches = 0;
      if (!RowFormatPhase(st, verbose, &row_format_launches))
        return 1;
    }
    std::printf("PASS: %zu storage%s, every phase\n", storages.size(),
                storages.size() == 1 ? "" : "s");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "inkling2 kv contract: %s\n", e.what());
    return 1;
  }
}

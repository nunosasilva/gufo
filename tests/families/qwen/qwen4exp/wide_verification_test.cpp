// A wide copy verification (Executor::ForwardWide) must give every row the
// logits of consecutive verification passes of at most eight rows, and a
// rollback to any kept prefix must continue exactly as those passes cut back
// at the same token. A multi-session decode batch (Executor::ForwardBatch)
// must give every row of every item the logits that session gets alone,
// whatever the cohort's row count, row offsets and peers, and rollback plus
// continuation must match the solo path (`--batch-oracle-only`). The wide
// path is one session's chain of up to 64 rows; a cohort is many sessions of
// at most eight rows each, so the batch oracle does not repeat the wide row
// range, and its oracle is the solo path rather than a copy of the batched
// pass. A small synthetic model keeps the production layer geometry and weight
// formats (Q8_0 projections, Q4_K/Q5_1 experts, BF16 indexer, F16 router, PLE
// and the Q8_0 MTP block) with four trunk layers and a reduced vocabulary and
// expert count, so no model file is loaded.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
// kVecBatch: the batch oracle derives its cohort widths from the executor's
// own switches, as text_lora_test.cpp drives prompt arithmetic.
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/weight_source.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/platform/os/fs.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::qwen4exp::rocm {

using core::GgmlType;

struct DeviceModelTestAccess {
  DeviceModel& model;
  std::uint64_t state;

  std::uint64_t Next() {
    // splitmix64
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Uniform() {  // [-1, 1)
    return static_cast<float>(Next() >> 40) / 8388608.0F - 1.0F;
  }

  void* Upload(const std::vector<std::uint8_t>& bytes) {
    void* p = nullptr;
    constexpr std::size_t kTail = 4096;
    if (hipMalloc(&p, bytes.size() + kTail) != hipSuccess ||
        hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(p) + bytes.size(), 0, kTail) !=
            hipSuccess)
      throw std::runtime_error("synthetic weight upload failed");
    model.allocations_.push_back(p);
    return p;
  }
  static void PutHalf(std::uint8_t* dst, float value) {
    const auto h = static_cast<_Float16>(value);
    std::memcpy(dst, &h, 2);
  }

  DeviceTensor Make(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    std::vector<std::uint8_t> bytes, std::uint32_t experts) {
    DeviceTensor t;
    t.data = Upload(bytes);
    t.type = type;
    t.rows = rows;
    t.cols = cols;
    t.experts = experts;
    if (type == GgmlType::kF16 || type == GgmlType::kBF16)
      model.max_half_cols_ = std::max<std::size_t>(model.max_half_cols_, cols);
    if (type == GgmlType::kQ8_0 && experts == 1)
      model.max_q8_cols_ = std::max<std::size_t>(model.max_q8_cols_, cols);
    return t;
  }
  DeviceTensor F32(std::uint32_t rows, std::uint32_t cols, float center,
                   float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 4);
    for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
      const float v = center + spread * Uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return Make(GgmlType::kF32, rows, cols, std::move(bytes), 1);
  }
  DeviceTensor Half(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 2);
    for (std::size_t i = 0; i < bytes.size() / 2; ++i) {
      const float v = spread * Uniform();
      if (type == GgmlType::kF16) {
        PutHalf(bytes.data() + 2 * i, v);
      } else {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const auto bf = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(bytes.data() + 2 * i, &bf, 2);
      }
    }
    return Make(type, rows, cols, std::move(bytes), 1);
  }
  /// Uniform int8 quants have a standard deviation of about 73.
  DeviceTensor Q8(std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t experts = 1, float spread = 0.0F) {
    if (spread == 0.0F)
      spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      PutHalf(block, spread / 73.0F * (1.0F + 0.25F * Uniform()));
      for (int j = 0; j < 32; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[2 + j + k] = static_cast<std::uint8_t>(
              std::max<std::int8_t>(static_cast<std::int8_t>(bits), -127));
      }
    }
    return Make(GgmlType::kQ8_0, rows, cols, std::move(bytes), experts);
  }
  /// Random 6-bit scales and minimums; dmin = 7.5 d centres the weights.
  DeviceTensor Q4K(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 260.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 144);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 144;
      PutHalf(block, d);
      PutHalf(block + 2, 7.5F * d);
      for (int j = 4; j < 144; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 144; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ4_K, rows, cols, std::move(bytes), experts);
  }
  DeviceTensor Q51(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 9.2F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 24);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 24;
      PutHalf(block, d);
      PutHalf(block + 2, -15.5F * d);
      for (int j = 4; j < 24; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 24; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ5_1, rows, cols, std::move(bytes), experts);
  }

  DeviceMixer Mixer(const Config& c, bool inject, bool q8_inject) {
    DeviceMixer m;
    m.norm = F32(1, c.HcDim(), 1.0F, 0.1F);
    m.down = Q8(c.hc_low_rank, c.HcDim());
    m.up = Q8(c.HcDim(), c.hc_low_rank);
    if (inject)
      m.inject = q8_inject ? Q8(c.hc_count, c.HcDim())
                           : F32(c.hc_count, c.HcDim(), 0.0F, 0.01F);
    return m;
  }
  void Ffn(const Config& c, DeviceLayer& l, bool q8_experts) {
    const auto e = c.num_experts;
    l.router = Half(GgmlType::kF16, e + 1, c.hidden_size, 0.05F);
    if (q8_experts) {
      l.ffn_gate_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q8(c.hidden_size, c.expert_ff, e);
    } else {
      l.ffn_gate_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q51(c.hidden_size, c.expert_ff, e);
    }
    l.shexp_gate = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_up = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_down = Q8(c.hidden_size, c.shared_expert_ff);
  }
  void Attention(const Config& c, DeviceLayer& l) {
    l.attn_qkv =
        Q8(2 * c.AttentionQDim() + 2 * c.AttentionKvDim(), c.hidden_size);
    l.attn_out = Q8(c.hidden_size, c.AttentionQDim());
    l.attn_q_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.attn_k_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.indexer_q = Half(GgmlType::kBF16, c.indexer_heads * c.indexer_head_dim,
                       c.hidden_size, 0.05F);
    l.indexer_k =
        Half(GgmlType::kBF16, c.indexer_head_dim, c.hidden_size, 0.05F);
    l.indexer_q_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
    l.indexer_k_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
  }

  static std::unique_ptr<DeviceModel> Build(const Config& c) {
    std::unique_ptr<DeviceModel> m(new DeviceModel());
    DeviceModelTestAccess b{*m, 0x5EED};
    m->config_ = c;
    const MixerHeads all = MixerHeads::All(c);
    if (all.SsmKeyDim() != c.SsmKeyDim() ||
        all.SsmValueDim() != c.SsmValueDim() ||
        all.SsmConvChannels() != c.SsmConvChannels() ||
        all.AttentionQDim() != c.AttentionQDim() ||
        all.AttentionKvDim() != c.AttentionKvDim()) {
      throw std::runtime_error("MixerHeads::All does not match Config");
    }
    m->trunk_heads_ = all;
    m->token_embd_ = b.Q8(c.vocab_size, c.hidden_size, 1, 0.05F);
    m->output_ = b.Q8(c.vocab_size, c.hidden_size);
    m->output_bytes_ = std::size_t{c.vocab_size} * (c.hidden_size / 32 * 34);
    m->hc_head_ = b.Mixer(c, false, false);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      DeviceLayer l;
      l.linear = c.IsLinearLayer(il);
      l.heads = all;
      l.hc_attn = b.Mixer(c, true, false);
      l.hc_ffn = b.Mixer(c, true, false);
      if (l.linear) {
        l.ssm_in = b.Q8(c.SsmConvChannels() + c.SsmValueDim(), c.hidden_size);
        l.ssm_alpha_beta =
            b.Half(GgmlType::kF16, 2 * c.ssm_num_v_heads, c.hidden_size, 0.05F);
        l.ssm_conv1d =
            b.F32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.5F);
        l.ssm_dt = b.F32(1, c.ssm_num_v_heads, 0.5F, 0.5F);
        l.ssm_a = b.F32(1, c.ssm_num_v_heads, -1.25F, 0.75F);
        l.ssm_norm = b.F32(1, c.ssm_head_dim, 1.0F, 0.1F);
        l.ssm_out = b.Q8(c.hidden_size, c.SsmValueDim());
      } else {
        b.Attention(c, l);
      }
      if (c.IsPleLayer(il)) {
        l.ple_key = b.Q8(c.HcDim(), c.PleEmbeddingDim());
        l.ple_value = b.Q8(c.hidden_size, c.PleEmbeddingDim());
        l.ple_norm_key = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_query = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_conv = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_conv1d = b.F32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.5F);
      }
      b.Ffn(c, l, il == 2);  // one Q8_0 expert layer, as the artifact has
      m->layers_.push_back(l);
    }
    DeviceLayer& mtp = m->mtp_;
    mtp.heads = all;
    mtp.hc_attn = b.Mixer(c, true, true);
    mtp.hc_ffn = b.Mixer(c, true, true);
    b.Attention(c, mtp);
    b.Ffn(c, mtp, true);
    mtp.nextn_enorm = b.F32(1, c.hidden_size, 1.0F, 0.1F);
    mtp.nextn_hnorm = b.F32(1, c.HcDim(), 1.0F, 0.1F);
    mtp.nextn_fc_embedding = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_fc_hidden = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_head = b.Mixer(c, false, false);
    m->has_mtp_ = true;
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error("synthetic model upload failed");
    return m;
  }
};

// Test-only access: production has no switch for disabling graphs or overlap.
struct ExecutorTestAccess {
  static void EagerNext(Session& session) { session.warmed_.clear(); }
  static std::size_t Graphs(const Session& session) {
    return session.graphs_.size();
  }
  static bool Capturing(const Executor& exec) { return exec.capturing_; }
  /// Forces a decode layout; returns the one Create calibrated.
  static bool SetDecodeOverlap(const Executor& exec, bool overlap) {
    return std::exchange(const_cast<Executor&>(exec).decode_overlap_, overlap);
  }
  static void RequireIdle(const Executor& exec) {
    for (const auto stream : {exec.stream_, exec.side_stream_}) {
      hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone)
        throw std::runtime_error("failed pass left a HIP capture active");
    }
    if (exec.capturing_ || exec.side_pending_)
      throw std::runtime_error("failed pass left capture or side work pending");
  }
  static bool HasPendingPle(const Executor& exec) { return exec.ple_pending_; }
  static void PoisonShared(const Executor& exec, std::uint32_t rows) {
    if (hipMemsetAsync(exec.s_.shexp_out, 0xff,
                       std::size_t{rows} * exec.config().hidden_size * 4,
                       exec.stream_) != hipSuccess)
      throw std::runtime_error("shared-expert poison failed");
  }
  static void CheckPartialRoutes(const Executor& exec) {
    constexpr std::uint32_t rows = 128;
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count, 0.0625F);
    input.back() = std::numeric_limits<float>::quiet_NaN();
    if (hipMemcpy(exec.s_.mixed, input.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("partial route fixture upload");
    exec.DropReadyQ8();
    exec.q8t_src_ = nullptr;
    exec.half_src_ = nullptr;
    std::string error;
    const bool ok = exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                             exec.s_.block_out, rows, &error);
    if (hipStreamSynchronize(exec.stream_) != hipSuccess)
      throw std::runtime_error("partial route fixture synchronization");
    if (ok || error.find("non-finite router logits") == std::string::npos)
      throw std::runtime_error("partial expert routing was not rejected: " +
                               error);
    RequireIdle(exec);
  }
  static void CheckMoeCapture(const Executor& exec, std::uint32_t rows,
                              bool throw_in_capture = false) {
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 128, &error);
    if (!session)
      throw std::runtime_error(error);
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count);
    for (std::size_t i = 0; i < count; ++i)
      input[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
    if (hipMemcpy(exec.s_.mixed, input.data(), count * 4,
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("MoE input upload failed");
    bool checked = false;
    const auto body = [&] {
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      if (!exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                    exec.s_.block_out, rows, &error))
        throw std::runtime_error(error);
      if (exec.capturing_) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(exec.side_stream_, &status) != hipSuccess ||
            status != (rows <= 8 && exec.decode_overlap_
                           ? hipStreamCaptureStatusActive
                           : hipStreamCaptureStatusNone))
          throw std::runtime_error("unexpected MoE overlap shape");
        checked = true;
        if (throw_in_capture)
          throw std::runtime_error("injected capture failure");
      }
      return true;
    };
    const auto read = [&](std::vector<float>& out) {
      if (hipStreamSynchronize(exec.stream_) != hipSuccess ||
          hipMemcpy(out.data(), exec.s_.block_out, count * 4,
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("MoE output download failed");
    };
    // The first pass warms the shape eagerly; the second captures and
    // launches; the third replays. Comparing the eager and replayed block
    // output catches a graph that dropped the shared expert, which poisoning
    // its scratch makes visible.
    constexpr std::uint64_t key = std::uint64_t{1} << 63;
    std::vector<float> expected(count), actual(count);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(expected);
    const auto main = exec.stream_;
    bool threw = false;
    try {
      if (!exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error(error);
    } catch (const std::runtime_error& e) {
      if (!throw_in_capture ||
          std::string_view(e.what()) != "injected capture failure")
        throw;
      threw = true;
    }
    if (!checked || threw != throw_in_capture || exec.stream_ != main)
      throw std::runtime_error("capture failure was not exercised or restored");
    RequireIdle(exec);
    if (throw_in_capture) {
      throw_in_capture = false;
      if (Graphs(*session) != 0 ||
          !exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error("capture did not recover after exception");
    }
    if (Graphs(*session) != 1)
      throw std::runtime_error("MoE capture did not install a usable graph");
    PoisonShared(exec, rows);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(actual);
    if (std::memcmp(expected.data(), actual.data(), count * 4) != 0)
      throw std::runtime_error("MoE graph replay changed the block output");
    RequireIdle(exec);
  }
  // The checkpoint gate addresses a session's K cache and indexer pool
  // itself: the row width those calls derive from the storage is the subject,
  // and no public accessor exposes the rows.
  static void* KCache(Session& session, std::uint32_t layer) {
    return session.attention_[layer].k_cache;
  }
  static void* PooledKeys(Session& session, std::uint32_t layer) {
    return session.attention_[layer].block_k;
  }
  static const qwen::vision::DeviceRope* LayerRope(Session& session,
                                                   std::uint32_t layer) {
    return session.attention_[layer].rope;
  }
  static std::uint32_t Blocks(const Session& session) {
    return session.blocks_;
  }
  static hipStream_t Stream(const Executor& exec) { return exec.stream_; }
};

}  // namespace gufo::models::qwen4exp::rocm

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace rocm = qfn::rocm;
using rocm::Executor;
using rocm::Session;

qfn::Config SyntheticConfig() {
  qfn::Config c;
  c.num_layers = 4;  // three DeltaNet layers, then attention
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 2560;
  c.vocab_size = 8192;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_heads = 24;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  c.num_experts = 16;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;  // after layer 0: graphs split into prefix and suffix
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 8191;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = 16 * 1024;
  return c;
}

[[noreturn]] void Throw(const std::string& what, const std::string& error) {
  throw std::runtime_error(what + ": " + error);
}

std::int32_t Argmax(std::span<const float> row) {
  return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                   row.begin());
}

/// A logit's bits, so a one-ulp difference stays visible in the report.
std::string FloatBits(float value) {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  std::string out(8, '0');
  for (int i = 7; i >= 0; --i, bits >>= 4)
    out[static_cast<std::size_t>(i)] = "0123456789abcdef"[bits & 0xfU];
  return out;
}

/// Names the first logit that differs and its bits. `vocab` is one logit row,
/// or zero to report the index of a flat span; `what` carries the session.
/// Empty when every logit is finite and bit-identical.
std::string LogitDifference(std::span<const float> expected,
                            std::span<const float> actual, std::uint32_t vocab,
                            const std::string& what) {
  if (expected.size() != actual.size())
    return what + ": row counts differ";
  for (std::size_t i = 0; i < expected.size(); ++i) {
    if (std::isfinite(expected[i]) && std::isfinite(actual[i]) &&
        std::memcmp(&expected[i], &actual[i], sizeof(float)) == 0)
      continue;
    const auto row = vocab == 0 ? std::size_t{0} : i / vocab;
    const auto col = vocab == 0 ? i : i % vocab;
    return what + " row=" + std::to_string(row) +
           " col=" + std::to_string(col) + ": expected " +
           std::to_string(expected[i]) + " [" + FloatBits(expected[i]) +
           "] got " + std::to_string(actual[i]) + " [" + FloatBits(actual[i]) +
           "]";
  }
  return {};
}

/// Every logit must be finite and bit-identical; the first that is not is
/// named by row, column and bits.
void RequireExact(std::span<const float> expected,
                  std::span<const float> actual, const std::string& what,
                  std::uint32_t vocab = 0) {
  auto difference = LogitDifference(expected, actual, vocab, what);
  if (!difference.empty())
    throw std::runtime_error(difference);
}

/// A speculative session prefilled with `length` tokens; `salt` shifts the
/// prompt, so two sessions of one length still hold different history.
std::unique_ptr<Session> PrefillSession(const Executor& exec,
                                        std::uint32_t length,
                                        std::uint32_t salt) {
  std::string error;
  auto session =
      exec.CreateSession(gufo::core::SessionMode::kSpeculative, 2304, &error);
  if (!session)
    Throw("speculative prefill session", error);
  const auto vocab = exec.config().vocab_size;
  std::vector<std::int32_t> prompt(length);
  for (std::uint32_t t = 0; t < length; ++t)
    prompt[t] = static_cast<std::int32_t>(
        (t * 2246822519U + 7919U * salt + 29U) % (vocab - 2));
  std::vector<float> logits(vocab);
  if (!exec.Forward(*session, prompt, 1, logits.data(),
                    Executor::ForwardMode::kPrefill, &error))
    Throw("speculative prefill", error);
  return session;
}

// Each width warms, captures and replays twice with different token histories.
// Poisoning the shared output prevents an earlier eager/reference pass from
// concealing a graph that omits the shared expert. The oracle is forced eager
// without adding a production dispatch switch.
void DecodeGraphChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto& c = exec.config();
  std::string error;
  // Both decode layouts must replay exactly, whichever one Create picked.
  const bool calibrated = Access::SetDecodeOverlap(exec, false);
  std::cout << "calibrated decode overlap=" << calibrated << '\n';
  for (const bool overlap : {false, true}) {
    Access::SetDecodeOverlap(exec, overlap);
    for (const auto prompt_size : {4U, c.indexer_top_k + 8}) {
      for (std::uint32_t width = 1; width <= 8; ++width) {
        auto eager = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        128, &error);
        auto replay = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                         128, &error);
        if (!eager || !replay)
          Throw("graph sessions", error);
        std::vector<std::int32_t> prompt(prompt_size);
        for (std::uint32_t i = 0; i < prompt_size; ++i)
          prompt[i] = static_cast<std::int32_t>((i * 17 + 3) % c.vocab_size);
        for (auto* session : {eager.get(), replay.get()}) {
          if (!exec.Forward(*session, prompt, 0, nullptr,
                            Executor::ForwardMode::kPrefill, &error))
            Throw("graph prefill", error);
        }
        std::size_t graphs = 0;
        for (std::uint32_t pass = 0; pass < 4; ++pass) {
          std::vector<std::int32_t> tokens(width);
          for (std::uint32_t i = 0; i < width; ++i)
            tokens[i] = static_cast<std::int32_t>(
                (pass * 53 + i * 23 + prompt_size) % c.vocab_size);
          std::vector<float> expected(std::size_t{width} * c.vocab_size);
          std::vector<float> actual(expected.size());
          const auto mode = width == 1 ? Executor::ForwardMode::kDecode
                                       : Executor::ForwardMode::kVerify;
          Access::EagerNext(*eager);
          if (!exec.Forward(*eager, tokens, width, expected.data(), mode,
                            &error))
            Throw("eager graph oracle", error);
          Access::PoisonShared(exec, width);
          if (!exec.Forward(*replay, tokens, width, actual.data(), mode,
                            &error))
            Throw("graph candidate", error);
          RequireExact(
              expected, actual,
              "eager/replay logits differ: width=" + std::to_string(width) +
                  " pass=" + std::to_string(pass),
              c.vocab_size);
          const auto count = Access::Graphs(*replay);
          if ((pass == 0 && count != 0) || (pass == 1 && count == 0) ||
              (pass > 1 && count != graphs))
            throw std::runtime_error("fixture did not warm/capture/replay");
          graphs = count;
        }
        std::cout << "decode graph width=" << width
                  << " sparse=" << (prompt_size > c.indexer_top_k)
                  << " overlap=" << overlap << " eager/replay logits exact\n";
      }
    }
    for (const auto rows : {1U, 8U, 9U, 32U})
      Access::CheckMoeCapture(exec, rows);
    Access::CheckMoeCapture(exec, 1, true);
  }

  // Cancel the suffix capture after at least one layer has recorded MoE side
  // work (the overlapped layout is still forced). Prefix capture and
  // eager-before-capture execution stay enabled.
  auto failed =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  auto peer =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  if (!failed || !peer)
    Throw("capture cancellation sessions", error);
  const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
  std::vector<float> expected(c.vocab_size), actual(c.vocab_size);
  const std::int32_t token = 23;
  if (!exec.Forward(*failed, prompt, 0, nullptr,
                    Executor::ForwardMode::kPrefill, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("capture cancellation warmup", error);
  unsigned captured_checks = 0;
  failed->SetCancellationCheck(
      [&] { return Access::Capturing(exec) && ++captured_checks == 3; });
  if (exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                   Executor::ForwardMode::kDecode, &error) ||
      captured_checks != 3)
    throw std::runtime_error("fixture did not cancel during capture");
  Access::RequireIdle(exec);
  failed->SetCancellationCheck({});
  failed->Reset();
  for (auto* session : {peer.get(), failed.get()}) {
    if (!exec.Forward(*session, prompt, 0, nullptr,
                      Executor::ForwardMode::kPrefill, &error))
      Throw("post-cancellation prefill", error);
  }
  if (!exec.Forward(*peer, std::span(&token, 1), 1, expected.data(),
                    Executor::ForwardMode::kDecode, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("post-cancellation decode", error);
  RequireExact(expected, actual, "cancelled capture changed reused executor");
  Access::RequireIdle(exec);
  Access::SetDecodeOverlap(exec, calibrated);
  std::cout << "capture exception/cancellation recovery exact\n";
}

/// The Q8_0 checkpoint path. `WalkSnapshot` sizes each plane from the
/// payload's own storage, and the header's `kv_dtype` keeps the two storages
/// apart -- none of which any CPU test can reach, and a wrong row width
/// mis-sizes every checkpoint silently. The subject is a real q8_0 executor:
/// its payload must be exactly `2 * attention layers * position *
/// (1024 - 544)` bytes smaller than the f16 one, must carry the storage tag,
/// must restore byte for byte, and must never load across storages. Restoring
/// uploads the payload at the offsets `WalkSnapshot` returns, so this does not
/// reach `CopyNativeKeys`; `KvCheckpointChecks` pins that call, and the same
/// properties at two capture lengths.
void KvSnapshotChecks(const Executor& f16_source,
                      const rocm::DeviceModel& model, qfn::NgramTable* ngram) {
  const auto& c = f16_source.config();
  std::string error;
  constexpr std::uint32_t kContext = 32;
  constexpr std::uint32_t kTokens = 5;
  const auto make = [&](qfn::KvDtype dtype) {
    auto exec = Executor::Create(
        model, ngram,
        {.ops = &qfn::rocm::testing::OpsForHidden(c.hidden_size),
         .max_batch = 128U,
         .max_logit_rows = 8,
         .max_speculative = 8,
         .kv_dtype = dtype},
        &error);
    if (!exec)
      Throw("kv snapshot executor", error);
    return exec;
  };
  const auto prefilled = [&](Executor& exec) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      kContext, &error);
    if (!session)
      Throw("kv snapshot session", error);
    std::vector<std::int32_t> prompt(kTokens);
    for (std::uint32_t t = 0; t < kTokens; ++t)
      prompt[t] =
          static_cast<std::int32_t>((t * 7919U + 11U) % (c.vocab_size - 2));
    std::vector<float> logits(c.vocab_size);
    if (!exec.Forward(*session, prompt, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("kv snapshot prefill", error);
    return session;
  };
  const auto payload_of = [&](Executor& exec, Session& session) {
    std::vector<std::uint8_t> payload(exec.SnapshotBytes(session, 0));
    if (!exec.SaveSnapshot(session, 0, payload, &error))
      Throw("kv snapshot save", error);
    return payload;
  };

  auto q8 = make(qfn::KvDtype::kQ8_0);
  auto f16 = make(qfn::KvDtype::kF16);
  auto q8_session = prefilled(*q8);
  auto f16_session = prefilled(*f16);
  const std::uint32_t attention_layers =
      c.num_layers / c.full_attention_interval;
  const std::uint64_t kv_delta =
      std::uint64_t{2} * attention_layers * kTokens *
      (qfn::KvRowBytes(c.AttentionKvDim(), qfn::KvDtype::kF16) -
       qfn::KvRowBytes(c.AttentionKvDim(), qfn::KvDtype::kQ8_0));
  const std::uint64_t f16_bytes = f16->SnapshotBytes(*f16_session, 0);
  const std::uint64_t q8_bytes = q8->SnapshotBytes(*q8_session, 0);
  if (f16_bytes != q8_bytes + kv_delta) {
    Throw("kv snapshot size",
          std::to_string(f16_bytes) + " f16 vs " + std::to_string(q8_bytes) +
              " q8_0: a delta of " + std::to_string(kv_delta) + " expected");
  }
  auto q8_payload = payload_of(*q8, *q8_session);
  auto f16_payload = payload_of(*f16, *f16_session);

  // SnapshotHeader: `kv_dtype` then `payload_bytes` (offsetof == 104), so the
  // storage tag sits at byte 100 and the size field must agree with the call.
  std::uint32_t tag = 0;
  std::uint64_t declared = 0;
  std::memcpy(&tag, q8_payload.data() + 100, sizeof(tag));
  std::memcpy(&declared, q8_payload.data() + 104, sizeof(declared));
  if (tag != 1)
    Throw("kv snapshot tag",
          "a q8_0 payload must name Q8_0, got " + std::to_string(tag));
  if (declared != q8_bytes)
    Throw("kv snapshot size field", std::to_string(declared) + " declared vs " +
                                        std::to_string(q8_bytes));
  std::memcpy(&tag, f16_payload.data() + 100, sizeof(tag));
  if (tag != 0)
    Throw("kv snapshot tag", "an f16 payload must name f16");

  // A q8_0 capture restores byte for byte: re-save the restored session in a
  // second q8_0 executor and compare the payloads.
  {
    auto target = make(qfn::KvDtype::kQ8_0);
    auto restored = target->CreateSession(
        gufo::core::SessionMode::kAutoregressive, kContext, &error);
    if (!restored)
      Throw("kv snapshot target session", error);
    Executor::SnapshotInfo info;
    if (!target->RestoreSnapshot(*restored, q8_payload, &info, &error))
      Throw("kv snapshot restore", error);
    if (info.position != kTokens)
      Throw("kv snapshot position", std::to_string(info.position));
    const auto again = payload_of(*target, *restored);
    if (again.size() != q8_payload.size() ||
        std::memcmp(again.data(), q8_payload.data(), again.size()) != 0)
      Throw("kv snapshot round trip", "the restored payload differs");
  }

  // Neither storage may load the other's payload into its arena.
  const auto refuses = [&](Executor& exec, std::uint32_t context,
                           const std::vector<std::uint8_t>& payload,
                           const char* what) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!session)
      Throw("kv snapshot refusal session", error);
    Executor::SnapshotInfo info;
    std::string refusal;
    if (exec.RestoreSnapshot(*session, payload, &info, &refusal))
      Throw("kv snapshot cross-storage", std::string{what} + " was accepted");
    if (refusal.empty())
      Throw("kv snapshot cross-storage",
            std::string{what} + " failed silently");
  };
  refuses(*q8, kContext, f16_payload, "an f16 payload into a q8_0 executor");
  refuses(*f16, kContext, q8_payload, "a q8_0 payload into an f16 executor");
  std::cout << "Q8_0 checkpoint: " << q8_bytes << " B vs f16 " << f16_bytes
            << " B (" << kv_delta
            << " B of K/V rows), tag 1, round trip "
               "byte-identical, cross-storage refused\n";
}

// SnapshotHeader (executor_passes.cpp): `kv_dtype` fills the padding that ends
// at 100, `payload_bytes` follows at 104 (the static_assert pins it) and the
// header ends at 112, so a payload written before the tag existed is the same
// size and reads back as f16.
constexpr std::size_t kSnapshotTagOffset = 100;
constexpr std::size_t kSnapshotBytesOffset = 104;
constexpr std::size_t kSnapshotHeaderBytes = 112;
/// Trunk K rows the native-key copy covers, and the factor it adopts: 72 rows
/// pool indexer blocks (they start past `indexer_top_k`) and put
/// `first * row_bytes` past the end of a 544-byte-row cache if an f16 width is
/// used for it.
constexpr std::uint32_t kNativeKeyRows = 72;
constexpr float kNativeKeyFactor = 2.0F;

/// The Q8_0 checkpoint **format**, as the four sites that touch it define it:
/// `SnapshotHeader::kv_dtype` with `StoredKvDtype` and the `SameGeometry`
/// clause that reads it, `WalkSnapshot`'s per-region row width, and
/// `CopyNativeKeys`' dtype-derived row addressing. `StoredKvDtype` maps a
/// header written before the tag existed (four zero padding bytes) to f16, so
/// the two storages' payloads must differ by exactly `position * 480` bytes
/// per K/V plane at every capture length: a wrong row width sizes every Q8
/// checkpoint wrong, which corrupts a stored conversation rather than one
/// pass. The subject is a q8_0 executor beside an f16 one on the same
/// synthetic model -- no GGUF, no model file, and two capture lengths so a
/// fixed constant cannot pass and so the long one's pooled indexer blocks are
/// walked (asserted, not assumed).
///
/// `CopyNativeKeys` is the continuation's read of a session's own rows; it
/// launches a kernel only for a session whose factor is not 1, so this adopts
/// a YaRN factor first (the restore path's `AdoptYarnFactor`).
void KvCheckpointChecks(const rocm::DeviceModel& model,
                        qfn::NgramTable* ngram) {
  using Access = rocm::ExecutorTestAccess;
  const auto& c = model.config();
  std::string error;
  const auto make = [&](qfn::KvDtype dtype) {
    auto exec = Executor::Create(
        model, ngram,
        {.ops = &qfn::rocm::testing::OpsForHidden(c.hidden_size),
         // Not the sibling's 128: the long capture is one 513-token
         // `Forward`, and Forward rejects a batch larger than `max_batch`
         // rather than chunking it. Nothing here batches otherwise.
         .max_batch = 1024U,
         .max_logit_rows = 8,
         .max_speculative = 8,
         .kv_dtype = dtype},
        &error);
    if (!exec)
      Throw("kv checkpoint executor", error);
    return exec;
  };
  const auto session_of = [&](Executor& exec, std::uint32_t context) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      context, &error);
    if (!session)
      Throw("kv checkpoint session", error);
    return session;
  };
  const auto prefill = [&](Executor& exec, Session& session,
                           std::uint32_t positions) {
    std::vector<std::int32_t> prompt(positions);
    for (std::uint32_t t = 0; t < positions; ++t)
      prompt[t] =
          static_cast<std::int32_t>((t * 7919U + 11U) % (c.vocab_size - 2));
    std::vector<float> logits(c.vocab_size);
    if (!exec.Forward(session, prompt, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("kv checkpoint prefill", error);
    if (session.position() != positions)
      Throw("kv checkpoint prefill", "the position did not advance");
  };
  const auto payload_of = [&](Executor& exec, Session& session) {
    std::vector<std::uint8_t> payload(exec.SnapshotBytes(session, 0));
    if (!exec.SaveSnapshot(session, 0, payload, &error))
      Throw("kv checkpoint save", error);
    return payload;
  };
  const auto tag_of = [](std::span<const std::uint8_t> payload) {
    std::uint32_t tag = 0;
    std::memcpy(&tag, payload.data() + kSnapshotTagOffset, sizeof(tag));
    return tag;
  };
  const auto declared_of = [](std::span<const std::uint8_t> payload) {
    std::uint64_t bytes = 0;
    std::memcpy(&bytes, payload.data() + kSnapshotBytesOffset, sizeof(bytes));
    return bytes;
  };
  const auto differs = [](std::span<const std::uint8_t> expected,
                          std::span<const std::uint8_t> actual,
                          std::size_t skip) {
    if (expected.size() != actual.size())
      return std::string{"different lengths "} +
             std::to_string(expected.size()) + " and " +
             std::to_string(actual.size());
    for (std::size_t i = skip; i < expected.size(); ++i) {
      if (expected[i] == actual[i])
        continue;
      return "byte " + std::to_string(i) + " is " + std::to_string(actual[i]) +
             ", not " + std::to_string(expected[i]);
    }
    return std::string{};
  };

  const std::uint32_t planes = 2U * (c.num_layers / c.full_attention_interval);
  const std::uint64_t f16_row =
      qfn::KvRowBytes(c.AttentionKvDim(), qfn::KvDtype::kF16);
  const std::uint64_t q8_row =
      qfn::KvRowBytes(c.AttentionKvDim(), qfn::KvDtype::kQ8_0);
  if (f16_row != 1024 || q8_row != 544)
    throw std::runtime_error("a 512-value K/V row is not 1,024 B and 544 B");

  for (const std::uint32_t positions : {5U, 513U}) {
    // The two lengths must differ structurally, not only in length: the short
    // one pools nothing (5 < indexer_top_k) and the long one completes 128
    // indexer blocks (513 / compress_ratio), which is what puts regions in its
    // walk that the short capture does not have. The two counts are literals
    // on purpose: derived from `indexer_top_k`, a fixture change that raised
    // the budget past 513 would make the long capture structurally identical
    // to the short one and still pass. (payload_of sizes the buffer with
    // SnapshotBytes and SaveSnapshot rejects a mismatched buffer, so the two
    // cannot disagree there.)
    auto q8 = make(qfn::KvDtype::kQ8_0);
    auto f16 = make(qfn::KvDtype::kF16);
    auto q8_session = session_of(*q8, positions + 8);
    auto f16_session = session_of(*f16, positions + 8);
    prefill(*q8, *q8_session, positions);
    prefill(*f16, *f16_session, positions);
    const std::uint32_t want_blocks = positions == 513U ? 128U : 0U;
    const std::uint32_t q8_blocks = Access::Blocks(*q8_session);
    const std::uint32_t f16_blocks = Access::Blocks(*f16_session);
    if (q8_blocks != want_blocks || f16_blocks != want_blocks)
      Throw("kv checkpoint shapes",
            "at " + std::to_string(positions) + " positions (indexer_top_k " +
                std::to_string(c.indexer_top_k) + ") the sessions pool " +
                std::to_string(q8_blocks) + " q8_0 and " +
                std::to_string(f16_blocks) + " f16 indexer blocks, not " +
                std::to_string(want_blocks));
    const auto q8_payload = payload_of(*q8, *q8_session);
    const auto f16_payload = payload_of(*f16, *f16_session);
    const auto q8_bytes = q8->SnapshotBytes(*q8_session, 0);
    const auto f16_bytes = f16->SnapshotBytes(*f16_session, 0);
    // The only difference between the two payloads is the storage of the
    // K/V rows: WalkSnapshot must size each plane at the payload's own row
    // width, so the gap is planes * position * 480.
    const std::uint64_t walked =
        std::uint64_t{planes} * positions * (f16_row - q8_row);
    if (f16_bytes <= q8_bytes || f16_bytes - q8_bytes != walked)
      Throw("kv checkpoint walk",
            "at " + std::to_string(positions) + " positions f16 is " +
                std::to_string(f16_bytes) + " B and q8_0 " +
                std::to_string(q8_bytes) + " B: " + std::to_string(walked) +
                " B of K/V rows expected");
    if (tag_of(q8_payload) != static_cast<std::uint32_t>(qfn::KvDtype::kQ8_0))
      Throw("kv checkpoint tag", "a q8_0 payload must name Q8_0, not " +
                                     std::to_string(tag_of(q8_payload)));
    if (tag_of(f16_payload) != static_cast<std::uint32_t>(qfn::KvDtype::kF16))
      Throw("kv checkpoint tag", "an f16 payload must name f16, not " +
                                     std::to_string(tag_of(f16_payload)));
    if (declared_of(q8_payload) != q8_bytes ||
        declared_of(f16_payload) != f16_bytes)
      Throw("kv checkpoint size field",
            "the header's payload_bytes does not agree with the walk");

    // Each storage's capture restores into a fresh session of the same
    // storage byte for byte -- the whole payload, header included.
    for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kF16}) {
      const auto& saved =
          dtype == qfn::KvDtype::kQ8_0 ? q8_payload : f16_payload;
      auto target = make(dtype);
      auto restored = session_of(*target, positions + 8);
      Executor::SnapshotInfo info;
      if (!target->RestoreSnapshot(*restored, saved, &info, &error))
        Throw("kv checkpoint restore", error);
      if (info.position != positions)
        Throw("kv checkpoint restore",
              "restored position " + std::to_string(info.position));
      const auto again = payload_of(*target, *restored);
      const auto difference = differs(saved, again, 0);
      if (!difference.empty())
        Throw(std::string{"kv checkpoint round trip ("} +
                  std::string{qfn::KvDtypeName(dtype)} + ", " +
                  std::to_string(positions) + " positions)",
              "the restored payload differs: " + difference);
    }

    // A payload written before `kv_dtype` existed carries zeros in that
    // padding, and a payload with any other unknown tag must be read the same
    // way: production maps everything that is not Q8_0 to f16, which is the
    // only storage such a payload can hold. `0xdeadbeef` is the case with
    // content (a zero tag is what the f16 round trip above already restored)
    // and it also pins that the tag is normalised on the way back out.
    // If that leniency is ever tightened to reject unknown tags, this is the
    // assertion to change.
    {
      constexpr std::uint32_t kUnknownTag = 0xdeadbeefU;
      auto payload = f16_payload;
      std::memcpy(payload.data() + kSnapshotTagOffset, &kUnknownTag,
                  sizeof(kUnknownTag));
      auto target = make(qfn::KvDtype::kF16);
      auto restored = session_of(*target, positions + 8);
      Executor::SnapshotInfo info;
      if (!target->RestoreSnapshot(*restored, payload, &info, &error))
        Throw("kv checkpoint legacy payload (tag 0xdeadbeef)",
              "an f16 payload must load as f16: " + error);
      const auto again = payload_of(*target, *restored);
      // It loaded *as* f16 and must round-trip *as* f16.
      if (tag_of(again) != static_cast<std::uint32_t>(qfn::KvDtype::kF16))
        Throw("kv checkpoint legacy payload (tag 0xdeadbeef)",
              "re-saved with tag " + std::to_string(tag_of(again)));
      const auto difference = differs(payload, again, kSnapshotHeaderBytes);
      if (!difference.empty())
        Throw("kv checkpoint legacy payload",
              "the restored body differs: " + difference);
    }

    // Cross-storage restore is refused by the geometry clause, before any
    // copy: `WalkSnapshot` sizes the walk from the *payload's* own tag, so the
    // payload-size check agrees with a header of the other storage and the
    // dtype clause is what keeps a 544-byte payload out of a 1,024-byte arena
    // (and a 1,024-byte payload out of a 544-byte one).
    const auto refuses = [&](Executor& exec,
                             const std::vector<std::uint8_t>& payload,
                             const char* reason, const std::string& what,
                             const std::vector<std::uint8_t>& own) {
      auto session = session_of(exec, positions + 8);
      Executor::SnapshotInfo info;
      std::string refusal;
      if (exec.RestoreSnapshot(*session, payload, &info, &refusal))
        Throw("kv checkpoint refusal", what + " was accepted");
      if (refusal.find(reason) == std::string::npos)
        Throw("kv checkpoint refusal",
              what + " was refused for the wrong reason: " + refusal);
      if (session->position() != 0 || info.position != 0)
        Throw("kv checkpoint refusal", what + " wrote rows first");
      // The refusal must leave the session usable for its own storage, in the
      // strongest sense available: it restores its own payload and saves
      // exactly those bytes back.
      if (!exec.RestoreSnapshot(*session, own, &info, &error))
        Throw("kv checkpoint refusal",
              what + " left the session unusable: " + error);
      const auto again = payload_of(exec, *session);
      const auto difference = differs(own, again, 0);
      if (!difference.empty())
        Throw("kv checkpoint refusal",
              what +
                  " left the session changed: its own payload saved back "
                  "differs: " +
                  difference);
    };
    refuses(*q8, f16_payload, "another model geometry",
            "an f16 payload in a q8_0 executor", q8_payload);
    refuses(*f16, q8_payload, "another model geometry",
            "a q8_0 payload in an f16 executor", f16_payload);
    {
      // The opposite mistake: a q8_0 payload whose tag was lost claims f16
      // rows. The size check must catch it rather than read 1,024-byte rows
      // out of 544-byte ones.
      auto payload = q8_payload;
      const std::uint32_t f16_tag = 0;
      std::memcpy(payload.data() + kSnapshotTagOffset, &f16_tag,
                  sizeof(f16_tag));
      refuses(*f16, payload, "does not match its header",
              "a q8_0 payload tagged f16", f16_payload);
    }
    std::cout << "checkpoint " << positions << " positions: " << q8_bytes
              << " B q8_0 vs " << f16_bytes << " B f16, " << walked
              << " B of K/V rows walked at " << (f16_row - q8_row)
              << " B less per plane, tags 1/0, round trip byte-identical, "
                 "unknown tag read as f16, cross-storage refused\n";
  }

  // `CopyNativeKeys` addresses the source row as `first * row_bytes` with the
  // storage it is told to read, and writes `count` rows at the same width.
  // Copying rows `[first, rows)` must therefore reproduce those rows of a
  // whole-cache copy, for both storages and for the f16 indexer pools: a row
  // width taken from the wrong storage reads another row (or past the cache)
  // and cannot.
  for (const auto dtype : {qfn::KvDtype::kQ8_0, qfn::KvDtype::kF16}) {
    const std::size_t width = qfn::KvRowBytes(c.AttentionKvDim(), dtype);
    const std::size_t pool_width =
        qfn::KvRowBytes(c.indexer_head_dim, qfn::KvDtype::kF16);
    if (width != (dtype == qfn::KvDtype::kQ8_0 ? 544U : 1024U) ||
        pool_width != 256)
      throw std::runtime_error("a K/V row width is not 544 or 1,024 B");
    auto exec = make(dtype);
    auto session = session_of(*exec, kNativeKeyRows + 8);
    prefill(*exec, *session, kNativeKeyRows);
    const std::uint32_t layer = c.full_attention_interval - 1;
    auto* cache = Access::KCache(*session, layer);
    auto* pooled_keys = Access::PooledKeys(*session, layer);
    const auto* rope = Access::LayerRope(*session, layer);
    // A text-only session carries no vision rope; the re-rotation kernel takes
    // a null one, and the continuation read passes whatever the session has.
    if (cache == nullptr)
      Throw("kv native keys", "the fixture has no trunk K cache");
    // A factor-1 session has no rotation to undo, and the copy returns without
    // launching. Adopting one is what a restored extended-context session does
    // (AdoptYarnFactor) and what makes this call do the work the continuation
    // read does.
    if (!exec->SetYarnFactor(*session, kNativeKeyFactor, &error))
      Throw("kv native keys", error);
    if (exec->YarnFactor(*session) == 1.0F)
      Throw("kv native keys", "the fixture did not adopt a YaRN factor");
    const auto copy = [&](const void* source, bool pooled, qfn::KvDtype storage,
                          std::size_t row, std::uint32_t first,
                          std::uint32_t count) {
      std::vector<std::uint8_t> host(std::size_t{count + 1} * row, 0xcd);
      void* device = nullptr;
      if (hipMalloc(&device, host.size()) != hipSuccess)
        throw std::runtime_error("native key staging allocation failed");
      const bool staged =
          hipMemset(device, 0xcd, host.size()) == hipSuccess &&
          hipStreamSynchronize(Access::Stream(*exec)) == hipSuccess;
      if (!staged) {
        (void)hipFree(device);
        throw std::runtime_error("native key staging poison failed");
      }
      exec->CopyNativeKeys(*session, source, first, count, pooled, rope, device,
                           Access::Stream(*exec), storage, false);
      // A launch that failed leaves the poison intact and no error on the
      // stream, so the sync below would read as "the copy ran and changed
      // nothing". hipGetLastError clears the state; production checks it the
      // same way (continuation_adapter).
      const hipError_t launched = hipGetLastError();
      if (launched != hipSuccess) {
        (void)hipFree(device);
        throw std::runtime_error(std::string{"the native key copy launch "
                                             "failed: "} +
                                 hipGetErrorString(launched));
      }
      const bool copied =
          hipStreamSynchronize(Access::Stream(*exec)) == hipSuccess &&
          hipMemcpy(host.data(), device, host.size(), hipMemcpyDeviceToHost) ==
              hipSuccess;
      (void)hipFree(device);
      if (!copied)
        throw std::runtime_error("native key download failed");
      return host;
    };
    const auto reproduces = [&](const char* what, const void* source,
                                bool pooled, qfn::KvDtype storage,
                                std::size_t row, std::uint32_t rows) {
      const auto whole = copy(source, pooled, storage, row, 0, rows);
      // The re-rotation must have done work: the copy of a re-rotated cache is
      // not the cache itself, so a kernel that silently returned would fail
      // here rather than pass every range comparison.
      std::vector<std::uint8_t> raw(std::size_t{rows} * row);
      if (hipMemcpy(raw.data(), source, raw.size(), hipMemcpyDeviceToHost) !=
          hipSuccess)
        throw std::runtime_error("native key cache download failed");
      if (std::memcmp(raw.data(), whole.data(), raw.size()) == 0)
        Throw("kv native keys",
              std::string{what} +
                  ": the copy reproduced the cache as it was, "
                  "so no re-rotation ran");
      for (const std::uint32_t first : {1U, rows - 1}) {
        const std::uint32_t count = rows - first;
        const std::size_t bytes = std::size_t{count} * row;
        const auto part = copy(source, pooled, storage, row, first, count);
        if (std::memcmp(part.data(), whole.data() + std::size_t{first} * row,
                        bytes) != 0)
          Throw("kv native keys",
                std::string{what} + ": rows from " + std::to_string(first) +
                    " differ from the same rows of a whole-cache copy");
        if (!std::all_of(part.begin() + static_cast<std::ptrdiff_t>(bytes),
                         part.end(), [](auto b) { return b == 0xcdU; }))
          Throw("kv native keys",
                std::string{what} + ": the copy wrote past its rows");
      }
      std::cout << "CopyNativeKeys " << what << " " << qfn::KvDtypeName(storage)
                << " row=" << row << " rows=" << rows
                << ": a later range reproduces its rows\n";
    };
    reproduces("trunk", cache, false, dtype, width, session->position());
    const std::uint32_t blocks = Access::Blocks(*session);
    // 72 rows are past `indexer_top_k` and complete 18 four-row blocks, so the
    // pooled shape is the fixture's, not a condition: skipping it silently
    // would drop a third of the copy coverage.
    if (pooled_keys == nullptr || blocks < 2)
      Throw("kv native keys", "the fixture did not pool indexer blocks: " +
                                  std::to_string(blocks) + " blocks" +
                                  (pooled_keys == nullptr ? ", no pool" : ""));
    reproduces("indexer pool", pooled_keys, true, qfn::KvDtype::kF16,
               pool_width, blocks);
  }
}

/// A wide copy verification (ForwardWide) must give every row the logits of
/// consecutive verification passes of at most eight rows, and a rollback to
/// any kept prefix must continue exactly as those passes cut back at the
/// same token. Chains cross segment boundaries, end mid-segment and, from
/// the longer prompt, cross the sparse attention budget.
int WideChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  int failures = 0;
  // Three decode steps after the kept prefix, greedy from its last row.
  const auto continue_from = [&](Session& session, std::int32_t token) {
    std::vector<float> out;
    std::vector<float> logits(vocab);
    for (int step = 0; step < 3; ++step) {
      if (!exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("wide continuation", error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = Argmax(logits);
    }
    return out;
  };
  for (const std::uint32_t prompt : {300U, 2030U}) {
    for (const std::uint32_t n : {64U, 20U, 9U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>((t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {n, 1U, 7U, 8U, 9U, 16U, 17U, 40U, 56U, 57U, n - 1}) {
        if (keep == 0 || keep > n)
          continue;
        auto wide = PrefillSession(exec, prompt, 0);
        std::vector<float> wide_rows(std::size_t{n} * vocab);
        if (!exec.ForwardWide(*wide, chain, &error) ||
            !exec.SelectBatchLogits(0, n, wide_rows.data(), &error))
          Throw("wide verification", error);
        if (keep < n && !exec.Rollback(*wide, keep, &error))
          Throw("wide rollback", error);
        // Consecutive passes of at most eight rows, the one holding the
        // last kept token cut back to it.
        auto reference = PrefillSession(exec, prompt, 0);
        std::vector<float> rows;
        for (std::uint32_t first = 0; first < keep; first += 8) {
          const auto count = std::min(8U, n - first);
          std::vector<float> logits(std::size_t{count} * vocab);
          if (!exec.Forward(
                  *reference,
                  std::span<const std::int32_t>(chain).subspan(first, count),
                  count, logits.data(), Executor::ForwardMode::kVerify,
                  &error) ||
              !exec.Rollback(*reference, std::min(count, keep - first), &error))
            Throw("reference verification", error);
          rows.insert(rows.end(), logits.begin(), logits.end());
        }
        const bool same_rows =
            std::memcmp(
                rows.data(), wide_rows.data(),
                std::min(rows.size(), wide_rows.size()) * sizeof(float)) == 0;
        const auto next = Argmax(std::span<const float>(wide_rows).subspan(
            std::size_t{keep - 1} * vocab, vocab));
        const bool same_state =
            wide->position() == reference->position() &&
            continue_from(*wide, next) == continue_from(*reference, next);
        std::cout << "wide prompt=" << prompt << " rows=" << n
                  << " keep=" << keep << ": logits "
                  << (same_rows ? "exact" : "DIFFER") << ", continuation "
                  << (same_state ? "exact" : "DIFFERS") << '\n';
        failures += !same_rows + !same_state;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

/// A multi-session decode batch must give every row of every item the logits
/// that session gets when it decodes alone: neither a row's offset inside the
/// cohort, nor the cohort's row count (MatrixRows switches at kVecBatch rows,
/// ExpertMatrixRows at 4 * kVecBatch), nor its peers may change a row's
/// arithmetic. After a rollback to a kept prefix, three more batched steps
/// must also continue exactly as the same keep-and-continue does solo.
void BatchChecks(const Executor& exec) {
  const std::uint32_t vocab = exec.config().vocab_size;
  std::string error;
  // The widths come from the executor's own tuning and caps, so a retune that
  // moves a switch cannot silently stop these cohorts straddling it. An item
  // carries at most kDecodeRows = 8 rows and a pass at most
  // kBatchSessions = 8 items; batch.cpp fits that product inside
  // Executor::kHookParkedRows, which the widest cohort must also fit.
  constexpr std::uint32_t vec = rocm::kVecBatch;
  constexpr std::uint32_t kItemRows = 8;  // batch.cpp's kDecodeRows
  constexpr std::uint32_t kSessions = 8;  // batch.cpp's kBatchSessions
  static_assert(vec >= 4U && vec % 2 == 0 && vec <= kItemRows,
                "a cohort item must straddle MatrixRows and fit kDecodeRows");
  static_assert(kSessions * kItemRows <= Executor::kHookParkedRows,
                "a cohort must fit the executor's parked rows");
  // Chain rows per session. Cohort rows vec and vec + 1 straddle MatrixRows,
  // 4 * vec and 4 * vec + 1 straddle ExpertMatrixRows, and the two
  // eight-session cohorts are production's 59-row maximum and the full
  // 8 x 8 = 64-row budget.
  const std::vector<std::vector<std::uint32_t>> cohorts{
      {vec / 2, vec / 2},
      {vec, 1},
      {vec, 1, 5, 3},
      {vec, vec, vec, vec},
      {vec, vec, vec, vec, 1},
      {kItemRows, kItemRows, kItemRows, kItemRows, kItemRows, kItemRows,
       kItemRows, 3},
      {kItemRows, kItemRows, kItemRows, kItemRows, kItemRows, kItemRows,
       kItemRows, kItemRows},
  };
  // Cohorts share a prompt length by position, so the same KV, positions and
  // indexer blocks are compared under different row counts and offsets. The
  // lengths stay inside the focused executor's narrow batch and, against its
  // reduced sparse budget, put the later sessions over indexer_top_k.
  const auto prompt_length = [](std::size_t index) {
    return 24U + 13U * static_cast<std::uint32_t>(index);
  };
  for (const auto& lengths : cohorts) {
    const std::size_t n = lengths.size();
    std::vector<std::unique_ptr<Session>> batched;
    std::vector<std::unique_ptr<Session>> solo;
    std::vector<std::vector<std::int32_t>> chains;
    std::vector<std::uint32_t> keeps;
    std::uint32_t rows = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const auto length = lengths[i];
      const auto index = static_cast<std::uint32_t>(i);
      batched.push_back(PrefillSession(exec, prompt_length(i), index));
      solo.push_back(PrefillSession(exec, prompt_length(i), index));
      auto& chain = chains.emplace_back(length);
      for (std::uint32_t t = 0; t < length; ++t)
        chain[t] = static_cast<std::int32_t>(
            (t * 40503U + prompt_length(i) + 7919U * index) %
            static_cast<std::uint32_t>(vocab - 2));
      // A different kept prefix per session: the anchor, mid-chain rows, a row
      // near the last and, for some sessions, the whole chain (no rollback),
      // so rolled-back sessions always sit beside one that kept everything.
      keeps.push_back(1U + (3U * index) % length);
      rows += length;
    }
    // Every failure below names the cohort that produced it; the lengths and
    // keeps are only obvious from here.
    std::string label =
        "batch oracle rows=" + std::to_string(rows) + " lengths=";
    for (std::size_t i = 0; i < n; ++i)
      label += (i == 0 ? "" : ",") + std::to_string(lengths[i]);
    label += " keeps=";
    for (std::size_t i = 0; i < n; ++i)
      label += (i == 0 ? "" : ",") + std::to_string(keeps[i]);
    // One batched pass for the cohort, its rows selected the way production
    // selects each session's logits.
    std::vector<Executor::BatchItem> items;
    for (std::size_t i = 0; i < n; ++i)
      items.push_back({batched[i].get(), chains[i], chains[i].size() > 1});
    if (!exec.ForwardBatch(items, &error))
      Throw(label + " pass", error);
    std::vector<std::vector<float>> batched_rows(n);
    std::uint32_t offset = 0;
    for (std::size_t i = 0; i < n; ++i) {
      batched_rows[i].assign(std::size_t{lengths[i]} * vocab, 0.0F);
      if (!exec.SelectBatchLogits(offset, lengths[i], batched_rows[i].data(),
                                  &error))
        Throw(label + " logits", error);
      offset += lengths[i];
    }
    // Two peers of one cohort must not produce the same row, or every
    // comparison here would hold vacuously.
    if (n > 1 && std::memcmp(batched_rows[0].data(), batched_rows[1].data(),
                             std::size_t{vocab} * sizeof(float)) == 0)
      throw std::runtime_error(label + ": fixture logits are row-independent");
    // Every session alone: one verification pass of at most eight rows, the
    // only oracle that does not share the pass.
    for (std::size_t i = 0; i < n; ++i) {
      const auto context = label + " session=" + std::to_string(i);
      std::vector<float> solo_rows(std::size_t{lengths[i]} * vocab);
      if (!exec.Forward(*solo[i], chains[i], lengths[i], solo_rows.data(),
                        lengths[i] > 1 ? Executor::ForwardMode::kVerify
                                       : Executor::ForwardMode::kDecode,
                        &error))
        Throw(context + " solo pass", error);
      RequireExact(solo_rows, batched_rows[i], context, vocab);
      if (batched[i]->position() != solo[i]->position())
        Throw(context + " position",
              "batched " + std::to_string(batched[i]->position()) + " solo " +
                  std::to_string(solo[i]->position()));
    }
    // Keep each session's prefix, then continue three steps for the whole
    // cohort in one batched pass per step, so every session's continuation
    // runs beside peers that were cut back elsewhere and a GDN state rebuild
    // that is right only once cannot pass. `next[i]` is the argmax of row
    // keeps[i] - 1, whose logits the pass above already proved equal to the
    // solo ones, so the continuation does not read its own frontier.
    std::vector<std::int32_t> next(n);
    for (std::size_t i = 0; i < n; ++i) {
      const auto frontier = std::size_t{keeps[i] - 1} * vocab;
      next[i] = Argmax(
          std::span<const float>(batched_rows[i].data() + frontier, vocab));
      if (keeps[i] < lengths[i]) {
        if (!exec.Rollback(*batched[i], keeps[i], &error))
          Throw(label + " rollback", error);
        if (!exec.Rollback(*solo[i], keeps[i], &error))
          Throw(label + " solo rollback", error);
      }
    }
    for (std::uint32_t step = 0; step < 3; ++step) {
      std::vector<Executor::BatchItem> progress;
      for (std::size_t i = 0; i < n; ++i)
        progress.push_back({batched[i].get(),
                            std::span<const std::int32_t>(&next[i], 1), false});
      if (!exec.ForwardBatch(progress, &error))
        Throw(label + " continuation", error);
      std::vector<float> continued(std::size_t{n} * vocab);
      for (std::size_t i = 0; i < n; ++i)
        if (!exec.SelectBatchLogits(static_cast<std::uint32_t>(i), 1,
                                    continued.data() + i * vocab, &error))
          Throw(label + " continuation logits", error);
      for (std::size_t i = 0; i < n; ++i) {
        const auto context = label + " session=" + std::to_string(i) +
                             " step=" + std::to_string(step);
        std::vector<float> solo_continued(vocab);
        if (!exec.Forward(*solo[i], std::span<const std::int32_t>(&next[i], 1),
                          1, solo_continued.data(),
                          Executor::ForwardMode::kDecode, &error))
          Throw(context + " solo continuation", error);
        RequireExact(
            solo_continued,
            std::span<const float>(continued.data() + i * vocab, vocab),
            context, vocab);
        if (batched[i]->position() != solo[i]->position())
          Throw(context + " position",
                "batched " + std::to_string(batched[i]->position()) + " solo " +
                    std::to_string(solo[i]->position()));
        // The two sides are bit-identical above, so either row's argmax leads
        // both to the same next token.
        next[i] = Argmax(solo_continued);
      }
    }
    std::cout << label
              << ": logits and three-step rollback continuation exact\n";
  }
}

void InvalidRouterChecks(Executor& exec, const rocm::DeviceModel& model) {
  const auto& config = model.config();
  const auto& router = model.layers().front().router;
  const std::vector<std::int32_t> prompt(128, 7);
  const auto prefill = [&](std::string* error, std::span<float> logits) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      256, error);
    if (!session)
      Throw("router regression session", *error);
    const bool ok = exec.Forward(*session, prompt, 1, logits.data(),
                                 Executor::ForwardMode::kPrefill, error);
    if (rocm::ExecutorTestAccess::HasPendingPle(exec))
      throw std::runtime_error("prefill returned with an n-gram read pending");
    return ok;
  };
  std::string error;
  std::vector<float> expected(config.vocab_size);
  std::vector<float> actual(config.vocab_size);
  if (!prefill(&error, expected) || !prefill(&error, actual))
    Throw("finite router control", error);
  RequireExact(expected, actual, "finite router controls differ");

  // A single non-finite expert logit poisons the token's softmax.
  auto* weight = const_cast<void*>(router.data);
  std::uint16_t original = 0;
  const std::uint16_t nan = 0x7e00;
  if (hipMemcpy(&original, weight, sizeof(original), hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(weight, &nan, sizeof(nan), hipMemcpyHostToDevice) != hipSuccess)
    throw std::runtime_error("router fixture setup");
  error.clear();
  const bool succeeded = prefill(&error, actual);
  if (hipMemcpy(weight, &original, sizeof(original), hipMemcpyHostToDevice) !=
      hipSuccess)
    throw std::runtime_error("router fixture restore");
  if (succeeded || error.find("non-finite router logits") == std::string::npos)
    Throw("non-finite router was not diagnosed before expert GEMM", error);

  error.clear();
  if (!prefill(&error, actual))
    Throw("prefill after router failure", error);
  RequireExact(expected, actual, "routing failure changed subsequent logits");
}

// Regression for #1796 and #1818: upload a synthetic Qwen4-35B-A3B-geometry
// model through DeviceModel::Upload() whose ple_key/ple_value and routed
// ffn_gate_exps/ffn_up_exps/ffn_down_exps are Q6_K, verify that PLE weights
// re-encode to Q8_0 while routed experts stay Q6_K, and run decode (1),
// verify (4), batch (12), and wide prefill (1024) with finite logits.
void CheckQ6KUploadAndExecution() {
  qfn::Config c;
  c.num_layers = 1;
  c.num_layers_all = 1;
  c.nextn_layers = 0;
  c.hidden_size = 2048;
  c.vocab_size = 256;
  c.context_length = 2048;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 256;
  c.full_attention_interval = 4;
  c.num_heads = 16;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 64;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = 4096;
  c.num_experts = 16;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_layer = 0;
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 128;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 255;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = c.ple_heads * 1024;

  struct HostSource final : gufo::ext::qwen::qwen4exp::WeightSource {
    bool Probe(const std::string&) const override { return true; }
    bool Open(const std::string&, const std::string&, std::string*) override {
      return true;
    }
    bool BindTrunk(qfn::ModelWeights*, std::string*) override { return true; }
    bool BindMtp(const qfn::Config&, qfn::MtpWeights*, std::string*) override {
      return true;
    }
    std::unique_ptr<gufo::tokenization::QwenTokenizer> Tokenizer(
        const qfn::Config&, std::string*) override {
      return nullptr;
    }
    std::unique_ptr<qfn::NgramTable> Ngram(const qfn::ModelWeights&,
                                           std::string*) override {
      return nullptr;
    }
    std::span<const gufo::core::GgufMappedRegion> Regions(bool) const override {
      return {};
    }
    std::string ModelName() const override { return "synthetic-q6k"; }
  };

  std::uint64_t rng_state = 0x6C6B1796ULL;
  auto next_u64 = [&] {
    std::uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  };
  auto uniform = [&] {
    return static_cast<float>(next_u64() >> 40) / 8388608.0F - 1.0F;
  };
  auto put_half = [](std::uint8_t* dst, float v) {
    const auto h = static_cast<_Float16>(v);
    std::memcpy(dst, &h, 2);
  };
  std::vector<std::vector<std::uint8_t>> owned;
  auto make_ref = [&](gufo::core::GgmlType type, std::uint64_t rows,
                      std::uint64_t cols, std::uint64_t experts,
                      std::vector<std::uint8_t> bytes, std::string_view name) {
    owned.push_back(std::move(bytes));
    qfn::TensorRef ref;
    ref.data = owned.back().data();
    ref.type = type;
    ref.cols = cols;
    ref.rows = rows;
    ref.experts = experts;
    ref.shard = qfn::kHostShard;
    ref.name = name;
    return ref;
  };
  auto make_f32 = [&](std::uint64_t rows, std::uint64_t cols, float center,
                      float spread, std::string_view name) {
    std::vector<std::uint8_t> bytes(rows * cols * 4);
    for (std::size_t i = 0; i < rows * cols; ++i) {
      const float v = center + spread * uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return make_ref(gufo::core::GgmlType::kF32, rows, cols, 1, std::move(bytes),
                    name);
  };
  auto make_q8 = [&](std::uint64_t rows, std::uint64_t cols,
                     std::string_view name) {
    const float spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      put_half(block, spread / 73.0F * (1.0F + 0.2F * uniform()));
      for (int j = 0; j < 32; ++j)
        block[2 + j] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>((next_u64() % 127) - 63));
    }
    return make_ref(gufo::core::GgmlType::kQ8_0, rows, cols, 1,
                    std::move(bytes), name);
  };
  auto make_q6k = [&](std::uint64_t rows, std::uint64_t cols,
                      std::uint64_t experts, std::string_view name) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 400.0F;
    const std::size_t blocks = experts * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 210);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 210;
      for (int j = 0; j < 192; j += 8) {
        auto bits = next_u64();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
      for (int j = 0; j < 16; ++j)
        block[192 + j] = static_cast<std::uint8_t>(
            static_cast<std::int8_t>((next_u64() % 15) - 7));
      put_half(block + 208, d);
    }
    return make_ref(gufo::core::GgmlType::kQ6_K, rows, cols, experts,
                    std::move(bytes), name);
  };
  auto make_mixer = [&](bool inject, std::string_view tag) {
    qfn::HcMixer m;
    m.norm = make_f32(1, c.HcDim(), 1.0F, 0.05F, tag);
    m.down = make_q8(c.hc_low_rank, c.HcDim(), tag);
    m.up = make_q8(c.HcDim(), c.hc_low_rank, tag);
    if (inject)
      m.inject = make_f32(c.hc_count, c.HcDim(), 0.0F, 0.01F, tag);
    return m;
  };

  qfn::ModelWeights w;
  w.config = c;
  w.token_embd = make_q8(c.vocab_size, c.hidden_size, "token_embd");
  w.output = make_q8(c.vocab_size, c.hidden_size, "output");
  w.hc_head = make_mixer(false, "hc_head");
  qfn::LayerWeights l;
  l.linear = true;
  l.hc_attn = make_mixer(true, "hc_attn");
  l.hc_ffn = make_mixer(true, "hc_ffn");
  l.ssm_qkv = make_q8(c.SsmConvChannels(), c.hidden_size, "ssm_qkv");
  l.ssm_gate = make_q8(c.SsmValueDim(), c.hidden_size, "ssm_gate");
  l.ssm_conv1d =
      make_f32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.2F, "ssm_conv");
  l.ssm_alpha =
      make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.05F, "ssm_alpha");
  l.ssm_beta =
      make_f32(c.ssm_num_v_heads, c.hidden_size, 0.0F, 0.05F, "ssm_beta");
  l.ssm_dt = make_f32(1, c.ssm_num_v_heads, 0.5F, 0.2F, "ssm_dt");
  l.ssm_a = make_f32(1, c.ssm_num_v_heads, -1.25F, 0.2F, "ssm_a");
  l.ssm_norm = make_f32(1, c.ssm_head_dim, 1.0F, 0.05F, "ssm_norm");
  l.ssm_out = make_q8(c.hidden_size, c.SsmValueDim(), "ssm_out");
  l.ple_key = make_q6k(c.HcDim(), c.PleEmbeddingDim(), 1, "ple_key");
  l.ple_value = make_q6k(c.hidden_size, c.PleEmbeddingDim(), 1, "ple_value");
  l.ple_norm_key = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nk");
  l.ple_norm_query = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nq");
  l.ple_norm_conv = make_f32(1, c.HcDim(), 1.0F, 0.05F, "ple_nc");
  l.ple_conv1d = make_f32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.2F, "ple_conv");
  l.router = make_f32(c.num_experts, c.hidden_size, 0.0F, 0.05F, "router");
  l.shexp_gate_inp = make_f32(1, c.hidden_size, 0.0F, 0.05F, "shexp_gate_inp");
  l.ffn_gate_exps =
      make_q6k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_gate_exps");
  l.ffn_up_exps =
      make_q6k(c.expert_ff, c.hidden_size, c.num_experts, "ffn_up_exps");
  l.ffn_down_exps =
      make_q6k(c.hidden_size, c.expert_ff, c.num_experts, "ffn_down_exps");
  l.shexp_gate = make_q8(c.shared_expert_ff, c.hidden_size, "shexp_gate");
  l.shexp_up = make_q8(c.shared_expert_ff, c.hidden_size, "shexp_up");
  l.shexp_down = make_q8(c.hidden_size, c.shared_expert_ff, "shexp_down");
  w.layers.push_back(l);

  HostSource source;
  std::string error;
  auto model = rocm::DeviceModel::Upload(w, nullptr, source, &error);
  if (!model)
    Throw("Q6_K DeviceModel::Upload", error);
  if (model->layers()[0].ple_key.type != gufo::core::GgmlType::kQ8_0 ||
      model->layers()[0].ple_value.type != gufo::core::GgmlType::kQ8_0)
    throw std::runtime_error("Q6_K ple_key/ple_value were not re-encoded Q8_0");
  if (model->layers()[0].ffn_gate_exps.type != gufo::core::GgmlType::kQ6_K ||
      model->layers()[0].ffn_up_exps.type != gufo::core::GgmlType::kQ6_K ||
      model->layers()[0].ffn_down_exps.type != gufo::core::GgmlType::kQ6_K)
    throw std::runtime_error("Q6_K routed experts did not stay Q6_K");

  TemporaryDirectory temp("qfn-q6k-upload");
  const auto path = temp.path() / "ngram.bin";
  {
    std::vector<std::uint16_t> rows(c.ple_rows * c.ple_head_dim);
    for (auto& v : rows) {
      const float f = 0.05F * uniform();
      std::uint32_t bits = 0;
      std::memcpy(&bits, &f, 4);
      v = static_cast<std::uint16_t>(bits >> 16);
    }
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(rows.data()),
              static_cast<std::streamsize>(rows.size() * 2));
  }
  const auto file = gufo::platform::OpenReadFile(path);
  auto ngram = qfn::NgramTable::Open(file, 0, c.ple_rows, c.ple_head_dim,
                                     gufo::core::GgmlType::kBF16, &error);
  gufo::platform::CloseFile(file);
  if (!ngram)
    Throw("Q6_K ngram table", error);

  auto exec = Executor::Create(
      *model, ngram.get(),
      {.ops =
           &gufo::models::qwen4exp::rocm::testing::OpsForHidden(c.hidden_size),
       .max_batch = 1024U,
       .max_logit_rows = 8,
       .max_speculative = 8},
      &error);
  if (!exec)
    Throw("Q6_K executor", error);
  auto session = exec->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                     2048, &error);
  if (!session)
    Throw("Q6_K session", error);

  auto check_finite = [&](std::span<const float> logits, const char* what) {
    for (float v : logits) {
      if (!std::isfinite(v))
        throw std::runtime_error(std::string(what) + " produced non-finite");
    }
  };
  std::vector<float> logits(c.vocab_size);
  // Wide prefill (>= 1024 tokens) exercises DenseF16GEMMKernel on PLE (#1796)
  // and MMQ on Q6_K gate/up/down experts (#1818).
  std::vector<std::int32_t> prompt(1024);
  for (std::size_t i = 0; i < prompt.size(); ++i)
    prompt[i] = static_cast<std::int32_t>((i * 13 + 7) % c.vocab_size);
  if (!exec->Forward(*session, prompt, 1, logits.data(),
                     Executor::ForwardMode::kPrefill, &error))
    Throw("Q6_K 1024-token prefill", error);
  check_finite(logits, "Q6_K 1024-token prefill");
  // Single-token decode hits FusedDownInput (qwen4exp_mmq_moe_gated_down_vec).
  const std::int32_t one = 11;
  if (!exec->Forward(*session, std::span(&one, 1), 1, logits.data(),
                     Executor::ForwardMode::kDecode, &error))
    Throw("Q6_K 1-token decode", error);
  check_finite(logits, "Q6_K 1-token decode");
  // Four-token decode hits grouped Q6_K gated vector (launch_moe_grouped).
  const std::array<std::int32_t, 4> four{12, 13, 14, 15};
  if (!exec->Forward(*session, four, 1, logits.data(),
                     Executor::ForwardMode::kVerify, &error))
    Throw("Q6_K 4-token verify", error);
  check_finite(logits, "Q6_K 4-token verify");
  // Twelve-token forward exercises the paired Q6_K vector path (#1818:
  // MatrixRows && !ExpertMatrixRows -> qwen4exp_mmq_moe_vec with W_b).
  std::vector<std::int32_t> twelve(12);
  for (std::size_t i = 0; i < twelve.size(); ++i)
    twelve[i] = static_cast<std::int32_t>(20 + i);
  if (!exec->Forward(*session, twelve, 1, logits.data(),
                     Executor::ForwardMode::kDecode, &error))
    Throw("Q6_K 12-token forward", error);
  check_finite(logits, "Q6_K 12-token forward");
  // Two 6-token sessions exercise ForwardBatch chunking over Q6_K experts.
  auto session2 = exec->CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      2048, &error);
  if (!session2)
    Throw("Q6_K session2", error);
  const std::array<std::int32_t, 6> six_a{32, 33, 34, 35, 36, 37};
  const std::array<std::int32_t, 6> six_b{40, 41, 42, 43, 44, 45};
  const std::array<Executor::BatchItem, 2> items{
      Executor::BatchItem{session.get(), six_a, false},
      Executor::BatchItem{session2.get(), six_b, false},
  };
  if (!exec->ForwardBatch(items, &error))
    Throw("Q6_K 12-token batch", error);
  if (!exec->SelectBatchLogits(11, 1, logits.data(), &error))
    Throw("Q6_K 12-token batch logits", error);
  check_finite(logits, "Q6_K 12-token batch");
  std::cout << "Q6_K PLE upload and Q6_K gate/up/down execution: ok\n";
}

}  // namespace

int main(int argc, char** argv) {
  const bool graph_only =
      argc == 2 && std::string_view(argv[1]) == "--decode-graph-only";
  const bool router_only =
      argc == 2 && std::string_view(argv[1]) == "--invalid-router-only";
  const bool batch_only =
      argc == 2 && std::string_view(argv[1]) == "--batch-oracle-only";
  const bool checkpoint_only =
      argc == 2 && std::string_view(argv[1]) == "--kv-checkpoint-only";
  const bool focused =
      graph_only || router_only || batch_only || checkpoint_only;
  if (argc != 1 && !focused)
    return 2;
  try {
    auto config = SyntheticConfig();
    if (focused) {
      config.vocab_size = 256;
      config.ple_eos_token = 255;
      config.indexer_top_k = 64;
    }
    if (checkpoint_only) {
      // Dynamic YaRN, so `CopyNativeKeys` has a rotation to undo: it adopts
      // this factor the way a restored extended-context session does.
      config.rope_scaling = {.factor = kNativeKeyFactor,
                             .original_context = config.context_length};
    }
    auto model = rocm::DeviceModelTestAccess::Build(config);
    std::string error;
    if (!focused && !model->SetDraftVocab(2048, {8000, 8001}, {}, &error))
      Throw("draft vocabulary", error);
    // The n-gram rows come from a BF16 table file, as from the artifact.
    TemporaryDirectory temp("qfn-wide-verification");
    const auto path = temp.path() / "ngram.bin";
    {
      rocm::DeviceModelTestAccess rng{*model, 0xB16};
      std::vector<std::uint16_t> rows(config.ple_rows * config.ple_head_dim);
      for (auto& v : rows) {
        const float f = 0.1F * rng.Uniform();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        v = static_cast<std::uint16_t>(bits >> 16);
      }
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(rows.data()),
                static_cast<std::streamsize>(rows.size() * 2));
      if (!out)
        throw std::runtime_error("n-gram table write");
    }
    const auto file = gufo::platform::OpenReadFile(path);
    auto ngram =
        qfn::NgramTable::Open(file, 0, config.ple_rows, config.ple_head_dim,
                              gufo::core::GgmlType::kBF16, &error);
    gufo::platform::CloseFile(file);
    if (!ngram)
      Throw("n-gram table", error);
    // The checkpoint gate builds its own executors per storage.
    if (checkpoint_only) {
      KvCheckpointChecks(*model, ngram.get());
      std::cout << "the Q8_0 checkpoint format matches the arena's storage\n";
      return 0;
    }
    // A whole 2,030-token prompt in one pass needs the wide scratch. The
    // focused graph regression needs only short prompts around a small budget.
    auto exec = Executor::Create(
        *model, ngram.get(),
        {.ops = &gufo::models::qwen4exp::rocm::testing::OpsForHidden(
             config.hidden_size),
         .max_batch = focused ? 128U : 2048U,
         .max_logit_rows = 8,
         .max_speculative = 8},
        &error);
    if (!exec)
      Throw("executor", error);
    if (router_only) {
      InvalidRouterChecks(*exec, *model);
      rocm::ExecutorTestAccess::CheckPartialRoutes(*exec);
      std::cout << "invalid expert routing rejected before GEMM\n";
      return 0;
    }
    if (graph_only) {
      DecodeGraphChecks(*exec);
      return 0;
    }
    if (batch_only) {
      BatchChecks(*exec);
      std::cout << "multi-session batches match solo decoding\n";
      return 0;
    }
    CheckQ6KUploadAndExecution();
    KvSnapshotChecks(*exec, *model, ngram.get());
    if (WideChecks(*exec) != 0)
      return 1;
    std::cout << "wide verification matches eight-row passes\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

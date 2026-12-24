#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

#include <algorithm>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>

namespace qfn = gufo::models::qwen4exp;
namespace cache = gufo::cache;

namespace {
void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

qfn::Config ProductionGeometry() {
  qfn::Config c;
  c.num_layers = 48;
  c.full_attention_interval = 4;
  c.context_length = 262144;
  c.hidden_size = 2560;
  c.hc_count = 4;
  c.vocab_size = 248320;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_conv_kernel = 4;
  return c;
}

template<class F>
void Reject(F&& f) {
  bool rejected = false;
  try {
    f();
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "invalid geometry or frontier accepted");
}

void Check(bool mtp) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, 100000, 8);
  Require(layout.Components().size() == (mtp ? 130 : 124),
          "state inventory omitted a component");
  // Raw indexer keys: at most one incomplete four-token block per attention
  // layer (3 x 128 f32), since every pass pools the blocks it completes.
  Require(layout.PrivateBytes() == (mtp ? 119420576 : 119050400),
          "private byte claim differs from independent geometry");
  Require(layout.RawCapacity() == 3,
          "raw ring reserve exceeds one incomplete block");
  for (const auto target : {32768U, 100000U}) {
    const auto draft = mtp ? target - 1 : 0;
    const auto positions =
        layout.Positions(target, draft, target / 4, draft / 4);
    // Twelve target attention layers, thirteen with the predictor. Two
    // 512-element f16 KV rows each; one 128-element f16 pool per four tokens;
    // host token history has four bytes per target token.
    const auto expected =
        std::size_t{target} * 25348 +
        (mtp ? std::size_t{draft} * 2048 + std::size_t{draft / 4} * 256 : 0);
    Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
            "row byte claim used target position for the draft or pools");
    for (std::size_t i = 0; i < positions.size(); ++i) {
      const auto& component = layout.Components()[i];
      Require(component.descriptor.id.value == i + 1,
              "component IDs are not unique and stable");
      if (component.descriptor.kind == cache::ComponentKind::kPrivateState)
        Require(positions[i].valid_rows == target,
                "private state does not attest the checkpoint boundary");
      if (component.part == qfn::ContinuationPart::kDraftKey)
        Require(positions[i].valid_rows == draft,
                "predictor KV lost its independent frontier");
      if (component.part == qfn::ContinuationPart::kDraftPooledKeys)
        Require(positions[i].valid_rows == draft / 4,
                "predictor pools are counted in tokens");
    }
  }
  // Pools are complete before the budget too: an unpooled backlog is not a
  // valid frontier. A checkpoint can hold an unfinished pool and a lagging
  // predictor together.
  (void)layout.Positions(2048, mtp ? 2047 : 0, 512, mtp ? 511 : 0);
  (void)layout.Positions(1027, mtp ? 1026 : 0, 256, mtp ? 256 : 0);
  (void)layout.Positions(2051, mtp ? 2049 : 0, 512, mtp ? 512 : 0);
  Reject([&] { (void)layout.Positions(2048, mtp ? 2047 : 0, 0, 0); });
  Reject([&] { (void)layout.Positions(8, 0, 1, 0); });
  Reject([&] { (void)layout.Positions(2049, 0, 0, 0); });
  Reject([&] { (void)layout.Positions(100001, 0, 25000, 0); });
  Reject([&] { (void)layout.Positions(10, 11, 2, 2); });
  Reject([&] { (void)layout.Positions(10, 0, 3, 0); });
  Reject([&] { (void)layout.Positions(10, mtp ? 9 : 0, 2, 3); });
  if (!mtp)
    Reject([&] { (void)layout.Positions(10, 1, 2, 0); });
  const qfn::ContinuationLayout short_layout(c, mtp, 1000, 8);
  Require(short_layout.RawCapacity() == 3,
          "short contexts reserve an unreachable raw frontier");
  const qfn::ContinuationLayout tiny_layout(c, mtp, 2, 8);
  Require(tiny_layout.RawCapacity() == 2,
          "tiny contexts reserve an unreachable raw frontier");
  auto no_ple = c;
  no_ple.ple_layer = -1;
  const qfn::ContinuationLayout no_ple_layout(no_ple, mtp, 100000, 8);
  Require(layout.PrivateBytes() - no_ple_layout.PrivateBytes() == 368640,
          "PLE history inventory is incorrect");
}
/// A quantized session stores each of its 512-value K/V rows narrower than
/// 1,024 B (Q8_0: 544 B, version 2; Q6_0: 416 B, version 3), and leaves
/// everything else -- the predictor's rows, the indexer's pools, every private
/// buffer -- exactly as the f16 layout had it.
void CheckKvStorage() {
  const auto c = ProductionGeometry();
  constexpr std::uint32_t kAttention = 48 / 4;  // full_attention_interval
  struct Storage {
    qfn::KvDtype dtype;
    std::size_t row;
    std::size_t saved;
    std::uint32_t version;
  };
  for (const Storage& storage : {Storage{qfn::KvDtype::kQ6_0, 416, 608, 3},
                                 Storage{qfn::KvDtype::kQ8_0, 544, 480, 2}}) {
    for (const auto mtp : {false, true}) {
      const qfn::ContinuationLayout f16(c, mtp, 100000, 8);
      const qfn::ContinuationLayout q(c, mtp, 100000, 8, 0, 1, storage.dtype);
      Require(f16.Components().size() == q.Components().size(),
              "the storage changed the component inventory");
      Require(f16.PrivateBytes() == q.PrivateBytes(),
              "the storage changed the private byte claim");
      const auto f16_rows =
          f16.RowBytes(32768, mtp ? 32767 : 0, 8192, mtp ? 8191 : 0);
      const auto q_rows =
          q.RowBytes(32768, mtp ? 32767 : 0, 8192, mtp ? 8191 : 0);
      const auto expected = std::size_t{32768} * kAttention * 2 * storage.saved;
      Require(f16_rows - q_rows == expected,
              "a quantized token did not save the expected K/V row bytes: "
              "f16=" +
                  std::to_string(f16_rows) + " q=" + std::to_string(q_rows) +
                  " diff=" + std::to_string(f16_rows - q_rows) +
                  " expected=" + std::to_string(expected));
      for (std::size_t i = 0; i < f16.Components().size(); ++i) {
        const auto& a = f16.Components()[i];
        const auto& b = q.Components()[i];
        const bool trunk = a.part == qfn::ContinuationPart::kKey ||
                           a.part == qfn::ContinuationPart::kValue;
        const bool draft = a.part == qfn::ContinuationPart::kDraftKey ||
                           a.part == qfn::ContinuationPart::kDraftValue;
        Require(a.descriptor.kind == b.descriptor.kind,
                "the storage changed a component's kind");
        if (draft) {
          Require(
              a.descriptor.row_bytes == b.descriptor.row_bytes &&
                  a.descriptor.layout_version == b.descriptor.layout_version,
              "the predictor's rows changed with the trunk's storage");
        } else if (trunk) {
          Require(a.descriptor.row_bytes == 1024 &&
                      b.descriptor.row_bytes == storage.row,
                  "a K/V component kept the wrong row width");
          Require(a.descriptor.layout_version == 1 &&
                      b.descriptor.layout_version == storage.version,
                  "K/V layout versions do not separate the storages");
        } else {
          Require(
              a.descriptor.row_bytes == b.descriptor.row_bytes &&
                  a.descriptor.layout_version == b.descriptor.layout_version,
              "the storage changed a component that stores no K/V row");
        }
      }
    }
  }
  Require(qfn::KvRowBytes(512, qfn::KvDtype::kQ8_0) == 544 &&
              qfn::KvRowBytes(512, qfn::KvDtype::kQ6_0) == 416 &&
              qfn::KvRowBytes(512, qfn::KvDtype::kF16) == 1024,
          "the row width of a 512-value plane is wrong");
  Reject([&] {
    qfn::ContinuationLayout bad(c, false, 100000, 8, 0, 1,
                                static_cast<qfn::KvDtype>(3));
  });
  const qfn::ContinuationLayout half_q6(c, true, 100000, 8, 0, 2,
                                        qfn::KvDtype::kQ6_0);
  for (const auto& component : half_q6.Components()) {
    if (component.part == qfn::ContinuationPart::kKey ||
        component.part == qfn::ContinuationPart::kValue) {
      Require(component.descriptor.row_bytes == 208 &&
                  component.descriptor.layout_version == 3,
              "a TP=2 Q6_0 rank kept a whole-row width or wrong version");
      break;
    }
  }
}

void CheckExtendedContext(bool mtp) {
  const auto native = ProductionGeometry();
  Reject([&] {
    qfn::ContinuationLayout layout(native, mtp, native.context_length + 1, 8);
  });
  for (const auto context : {409600U, 655360U}) {
    auto scaled = native;
    scaled.rope_scaling = {.factor = context == 409600 ? 1.5625F : 2.5F,
                           .original_context = 262144};
    const qfn::ContinuationLayout layout(scaled, mtp, context, 8);
    Require(scaled.context_length == 262144,
            "continuation scaling rewrote the native context");
    Require(layout.Components().size() == (mtp ? 130 : 124),
            "extended context changed the state inventory");
    Require(layout.RawCapacity() == 3,
            "extended context inflated the bounded raw ring");
    for (const auto target : {262145U, context}) {
      const auto draft = mtp ? target - 1 : 0;
      // Twelve layers of 2048 KV bytes per token and 256 pooled bytes per
      // complete four-token block, plus four history bytes per token.
      const auto expected =
          std::size_t{target} * 24580 + std::size_t{target / 4} * 3072 +
          (mtp ? std::size_t{draft} * 2048 + std::size_t{draft / 4} * 256 : 0);
      Require(layout.RowBytes(target, draft, target / 4, draft / 4) == expected,
              "extended frontier lost target or predictor rows");
    }
    Reject([&] {
      qfn::ContinuationLayout too_large(scaled, mtp, context + 1, 8);
    });
    Reject([&] { (void)layout.Positions(context + 1, 0, context / 4, 0); });
  }
}
void CheckBacking(bool mtp, std::uint32_t context, std::uint32_t concurrency,
                  std::size_t ram, std::size_t checkpoints,
                  std::size_t independent_rows) {
  const auto c = ProductionGeometry();
  const qfn::ContinuationLayout layout(c, mtp, context, 8);
  std::size_t available = 0, required = 0;
  std::size_t bytes = 0;
  for (const auto& allocation : layout.BackingPlan(ram, concurrency)) {
    Require(allocation.block_bytes % 4096 == 0 && allocation.blocks != 0,
            "invalid physical backing class");
    Require(allocation.metadata_bytes >= 4096 + allocation.blocks * 1024,
            "backing plan omitted allocator headroom");
    Require(allocation.block_bytes == 65536,
            "backing pages cannot serve all components");
    available += allocation.blocks;
    bytes +=
        allocation.block_bytes * allocation.blocks + allocation.metadata_bytes;
  }
  Require(bytes <= (ram - (4ULL << 20)) / 10 * 9,
          "physical backing exceeds the startup budget");
  for (const auto& component : layout.Components()) {
    const auto& d = component.descriptor;
    const auto payload = d.kind == cache::ComponentKind::kPrivateState
                             ? d.state_bytes
                             : d.rows_per_chunk * d.row_bytes;
    const auto pages = (payload + 65535) / 65536;
    if (d.kind == cache::ComponentKind::kPrivateState)
      required += pages * checkpoints;
    else {
      const bool pooled =
          component.part == qfn::ContinuationPart::kPooledKeys ||
          component.part == qfn::ContinuationPart::kDraftPooledKeys;
      const auto rows =
          pooled ? independent_rows / c.compress_ratio : independent_rows;
      required += pages * ((rows + d.rows_per_chunk - 1) / d.rows_per_chunk +
                           checkpoints);
    }
  }
  // Independent physical demands, including shared-class collisions and a
  // partial tail per checkpoint. A row-heavy pool must not strand most of its
  // budget while private state already refuses feasible histories.
  Require(available >= required,
          "feasible capture envelope does not fit committed pages");
  Require(layout.BackingPlan(1 << 20, concurrency).empty(),
          "tiny budgets should leave cache metadata headroom");
  Reject([&] { (void)layout.BackingPlan(ram, 0); });
  Reject([&] { (void)layout.BackingPlan(ram, 9); });
}
}  // namespace

int main() {
  try {
    Check(false);
    Check(true);
    CheckKvStorage();
    for (const auto mtp : {false, true}) {
      CheckExtendedContext(mtp);
      CheckBacking(mtp, 32768, 2, 8ULL << 30, 32, 2 * 32768);
      CheckBacking(mtp, 32768, 2, 2ULL << 30, 8, 2 * 4096);
      CheckBacking(mtp, 4096, 8, 8ULL << 30, 8, 8 * 4096);
      CheckBacking(mtp, 133760, 1, 8ULL << 30, 8, 2 * 100000);
    }
    const auto c = ProductionGeometry();
    // Under TP=2 each rank caches its half of every trunk GDN and attention
    // block, as its device model keeps them; the MTP block stays whole.
    {
      const qfn::ContinuationLayout whole(c, true, 100000, 8);
      const qfn::ContinuationLayout half(c, true, 100000, 8, 0, 2);
      Require(half.Components().size() == whole.Components().size(),
              "a TP rank caches the same components");
      std::size_t halved = 0;
      for (std::size_t i = 0; i < whole.Components().size(); ++i) {
        const auto& a = whole.Components()[i];
        const auto& b = half.Components()[i];
        const bool split = a.part == qfn::ContinuationPart::kConvolution ||
                           a.part == qfn::ContinuationPart::kRecurrent ||
                           a.part == qfn::ContinuationPart::kKey ||
                           a.part == qfn::ContinuationPart::kValue;
        const auto divisor = split ? 2U : 1U;
        Require(
            b.part == a.part &&
                b.descriptor.row_bytes * divisor == a.descriptor.row_bytes &&
                b.descriptor.state_bytes * divisor == a.descriptor.state_bytes,
            "a TP rank caches its share of the split trunk blocks only");
        halved += split;
      }
      Require(halved == 2 * 36 + 2 * 12, "every trunk mixer block is halved");
      Reject(
          [&] { qfn::ContinuationLayout layout(c, false, 100000, 8, 0, 0); });
      Reject(
          [&] { qfn::ContinuationLayout layout(c, false, 100000, 8, 0, 3); });
    }
    Reject([&] { qfn::ContinuationLayout layout(c, false, 0, 8); });
    Reject([&] { qfn::ContinuationLayout layout(c, true, 100000, 0); });
    auto bad = c;
    bad.compress_ratio = 0;
    Reject([&] { qfn::ContinuationLayout layout(bad, false, 100000, 8); });
    std::cout << "Flash-Next continuation geometry: PASS\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

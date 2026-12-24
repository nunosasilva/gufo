#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace mem = gufo::mem;

static_assert(qfn::DecodeConcurrencyForSessions(0) == 1);
static_assert(qfn::DecodeConcurrencyForSessions(1) == 1);
static_assert(qfn::DecodeConcurrencyForSessions(2) == 2);
static_assert(qfn::DecodeConcurrencyForSessions(4) == 4);
static_assert(qfn::DecodeConcurrencyForSessions(8) == 8);
static_assert(qfn::DecodeConcurrencyForSessions(9) == 8);
static_assert(qfn::DecodeConcurrencyForSessions(
                  std::numeric_limits<std::size_t>::max()) == 8);

// The row geometry the kernels are written against (kv_layout.hpp): a row is
// one fp16 scale per 32 values plus codes, so 512 values are 544 B as Q8_0
// and 416 B as Q6_0 against f16's 1,024, and the layout versions keep all
// three apart on disk.
static_assert(qfn::KvRowBytes(512, qfn::KvDtype::kQ8_0) == 544);
static_assert(qfn::KvRowBytes(512, qfn::KvDtype::kQ6_0) == 416);
static_assert(qfn::KvRowBytes(512, qfn::KvDtype::kF16) == 1024);
static_assert(qfn::KvLayoutVersion(qfn::KvDtype::kQ8_0) == 2);
static_assert(qfn::KvLayoutVersion(qfn::KvDtype::kQ6_0) == 3);
static_assert(qfn::KvLayoutVersion(qfn::KvDtype::kF16) == 1);
static_assert(qfn::KvQuantizable(512));
static_assert(!qfn::KvQuantizable(0));
static_assert(!qfn::KvQuantizable(48));
static_assert(qfn::KvQ6Aligned(256) && qfn::KvQ6Aligned(512));
static_assert(!qfn::KvQ6Aligned(96));

// The geometry guards the engines rely on, each at both entry points
// (Model::Load and DeclareSessionState): the supported geometry passes, and a
// head that is not whole blocks, a head wider than the kernels stage, a rotary
// width that is not a positive multiple of a warp of pairs, and a Q6_0 row not
// divisible by 64 are all refused. A regression here is a wrong-scale write or
// a zero-wave launch, so these are compile-time.
static_assert(qfn::KvQuantGeometry(256, 64));
static_assert(!qfn::KvQuantGeometry(200, 64));  // head is not whole 32-blocks
static_assert(!qfn::KvQuantGeometry(512, 64));  // head wider than the staging
static_assert(!qfn::KvQuantGeometry(256, 32));  // fewer pairs than a warp
static_assert(!qfn::KvQuantGeometry(256, 96));  // partial warp in the last wave
static_assert(!qfn::KvQuantGeometry(256, 0));   // no rotation at all
static_assert(qfn::KvStorageGeometryValid(qfn::KvDtype::kF16, 512, 256, 64));
static_assert(qfn::KvStorageGeometryValid(qfn::KvDtype::kQ8_0, 512, 256, 64));
static_assert(qfn::KvStorageGeometryValid(qfn::KvDtype::kQ6_0, 256, 256, 64));
static_assert(!qfn::KvStorageGeometryValid(qfn::KvDtype::kQ6_0, 96, 256, 64));
static_assert(!qfn::KvStorageGeometryValid(qfn::KvDtype::kQ8_0, 512, 200, 64));
static_assert(!qfn::KvStorageGeometryValid(static_cast<qfn::KvDtype>(3), 512,
                                           256, 64));

namespace {

constexpr std::size_t kMiB = 1024ULL * 1024ULL;
constexpr std::size_t kGiB = 1024ULL * kMiB;

void Require(bool ok, const char* msg) {
  if (!ok)
    throw std::runtime_error(msg);
}

int g_failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

// Reference model of upstream's pre-#2057 FitSessions decision.
mem::SessionFit::Kind MainFitKind(std::size_t sessions,
                                  std::size_t session_bytes,
                                  std::size_t demand_bytes,
                                  std::size_t capacity) {
  if (session_bytes == 0 || sessions == 0)
    return mem::SessionFit::Kind::kFits;
  const std::size_t full = capacity / session_bytes;
  if (sessions <= full)
    return mem::SessionFit::Kind::kFits;
  demand_bytes = std::min(demand_bytes, session_bytes);
  const std::size_t fixed = session_bytes - demand_bytes;
  if (demand_bytes == 0 || full == 0 ||
      (fixed != 0 && sessions > capacity / fixed))
    return mem::SessionFit::Kind::kRefused;
  const std::size_t held = full * session_bytes;
  const std::size_t fixed_all = sessions * fixed;
  if (held < fixed_all || held - fixed_all < demand_bytes)
    return mem::SessionFit::Kind::kRefused;
  return mem::SessionFit::Kind::kShared;
}

void CheckOptionsHelp() {
  for (const char* rel : {"src/models/qwen4_35b_a3b/extension.json",
                          "src/models/qwen38_flash_next/extension.json"}) {
    const auto path = std::filesystem::path(QWEN4EXP_SOURCE_DIR) / rel;
    std::ifstream file(path);
    const std::string text((std::istreambuf_iterator<char>(file)),
                           std::istreambuf_iterator<char>());
    Check(!text.empty(), "the model extension manifest must be readable");
    Check(text.find("\"--kv-dtype\"") != std::string::npos,
          "the extension manifest must declare --kv-dtype");
    Check(text.find("q8_0") != std::string::npos &&
              text.find("q6_0") != std::string::npos &&
              text.find("f16") != std::string::npos,
          "the --kv-dtype help must list f16, q8_0 and q6_0");
  }
}

// Pinned logit rows must never cost a session or a wide copy.
void TestSelectSessionRows() {
  // `fixed` bytes per session beside 8 GiB of demand-mapped K/V, 1 MiB per
  // pinned row and 5 MiB per 8 copy rows, sharing from three full contexts.
  const auto select = [](std::size_t sessions, std::size_t fixed,
                         std::size_t capacity) {
    return qfn::SelectSessionRows(
        64, 8, [=](std::uint32_t frontier, std::uint32_t rows) {
          return qfn::FitCopyRowWidth(sessions,
                                      8 * kGiB + fixed + frontier * kMiB +
                                          std::size_t{rows / 8} * 5 * kMiB,
                                      8 * kGiB, capacity);
        });
  };
  const auto expect = [](qfn::SessionRows got, std::uint32_t copy,
                         std::uint32_t frontier, const char* message) {
    Require(got.copy == copy && got.frontier == frontier, message);
  };
  // from_held needs 8 * fixed_total <= 16 GiB + 3 * fixed_total, that is at
  // most 3276.8 MiB of fixed bytes per session.
  const std::size_t limit = 3276 * kMiB;
  const std::size_t room = 36 * kGiB;
  expect(select(2, limit, room), 64, 8, "roomy sessions keep every row");
  expect(select(8, limit - 50 * kMiB, room), 64, 8,
         "slack for eight pinned rows keeps them");
  expect(select(8, limit - 41 * kMiB, room), 64, 1,
         "eight pinned rows must not narrow the copy");
  expect(select(8, limit - 10 * kMiB, room), 16, 0,
         "one pinned row must not narrow the copy");
  // Exactly two full contexts fit without pinned rows: they stay two.
  expect(select(2, kGiB, 18 * kGiB + 80 * kMiB), 64, 0,
         "pinned rows must not turn full contexts into shared ones");
  // Refusal is main's to report, and pinned rows do not change it.
  expect(select(8, limit, kGiB), 8, 8, "refused fit stays refused");
}

void TestSelectCopyRows() {
  // Widest kFits wins immediately over narrower widths.
  const auto widest_fits = qfn::SelectCopyRows(64, [](std::uint32_t rows) {
    const std::size_t deferred =
        std::size_t{(rows / 8) - 1} * 70 * kMiB + 100 * kMiB;
    return qfn::FitCopyRowWidth(2, 10 * kGiB, 8 * kGiB, 21 * kGiB - deferred);
  });
  Require(widest_fits == 64, "widest kFits should return 64");

  // Narrowing from kShared to kFits prefers the widest kFits (24 rows).
  const auto narrow_to_fits = qfn::SelectCopyRows(64, [](std::uint32_t rows) {
    const std::size_t deferred = std::size_t{(rows / 8) - 1} * 100 * kMiB;
    // 2 * 10 GiB fits when deferred <= 200 MiB (rows <= 24).
    return qfn::FitCopyRowWidth(2, 10 * kGiB, 8 * kGiB,
                                20 * kGiB + 200 * kMiB - deferred);
  });
  Require(narrow_to_fits == 24, "narrowing to kFits should return 24");

  // Shared-pool cliff regression: 4 sessions (10 GiB total, 8 GiB demand,
  // 2 GiB fixed) with 20.3 GiB free and 70 MiB per extra 8-row rollback
  // segment. At 48..64 rows free - deferred < 20 GiB so full_sessions == 1
  // (from_held == false, cap_bytes == 8 GiB); at <= 40 rows free - deferred >=
  // 20 GiB so full_sessions == 2 (from_held == true, cap_bytes == 12 GiB).
  // SelectCopyRows must narrow to 40, not stop at 64 and not over-narrow to 8.
  const auto avoid_cliff = qfn::SelectCopyRows(64, [](std::uint32_t rows) {
    const std::size_t deferred = std::size_t{(rows / 8) - 1} * 70 * kMiB;
    const std::size_t free_bytes = 20 * kGiB + 300 * kMiB;
    return qfn::FitCopyRowWidth(4, 10 * kGiB, 8 * kGiB, free_bytes - deferred);
  });
  Require(avoid_cliff == 40,
          "SelectCopyRows must narrow to preserve from_held 2-session pool");

  // Preserve main's width whenever the wider width already shares from
  // full_sessions: 4 sessions (8 GiB demand, 0.5 GiB fixed) with 25.5 GiB free.
  // At 64 rows full_sessions == 2 already shares 15 GiB (from_held == true);
  // even though 8 rows reaches full_sessions == 3 (23.5 GiB), main keeps 64.
  const auto preserve_main_shared =
      qfn::SelectCopyRows(64, [](std::uint32_t rows) {
        const std::size_t deferred = std::size_t{(rows / 8) - 1} * 70 * kMiB;
        const std::size_t session = 8 * kGiB + 512 * kMiB;
        const std::size_t free_bytes = 25 * kGiB + 512 * kMiB;
        return qfn::FitCopyRowWidth(4, session, 8 * kGiB,
                                    free_bytes - deferred);
      });
  Require(preserve_main_shared == 64,
          "when widest width already shares from_held, must keep 64 like main");

  // Exact held - fixed_all == demand boundary (from_held == true) keeps 64
  // even when narrowing would increase full_sessions from 2 to 3.
  const auto exact_held_boundary =
      qfn::SelectCopyRows(64, [](std::uint32_t rows) {
        const std::size_t deferred = std::size_t{(rows / 8) - 1} * 70 * kMiB;
        const std::size_t free_bytes = 36 * kGiB + 100 * kMiB;
        // 4 sessions, 12 GiB total (8 GiB demand, 4 GiB fixed): at 64 rows
        // full_sessions == 2, held - fixed_all == 24 - 16 == 8 GiB == demand.
        return qfn::FitCopyRowWidth(4, 12 * kGiB, 8 * kGiB,
                                    free_bytes - deferred);
      });
  Require(exact_held_boundary == 64,
          "exact held - fixed_all == demand boundary must keep 64");

  // 100% demand-mapped (fixed == 0) always satisfies from_held and keeps 64
  // even when narrowing increases full_sessions from 1 to 2.
  const auto zero_fixed_shared =
      qfn::SelectCopyRows(64, [](std::uint32_t rows) {
        const std::size_t deferred = std::size_t{(rows / 8) - 1} * 70 * kMiB;
        const std::size_t free_bytes = 16 * kGiB + 100 * kMiB;
        return qfn::FitCopyRowWidth(4, 8 * kGiB, 8 * kGiB,
                                    free_bytes - deferred);
      });
  Require(zero_fixed_shared == 64,
          "fixed == 0 shared fit must keep widest 64 like main");

  // All widths only admit via remainder-backed fallback (e.g. #2057 2-session
  // full_sessions == 1): keep the widest newly admitted width (64).
  const auto two_session_shared =
      qfn::SelectCopyRows(64, [](std::uint32_t rows) {
        const std::size_t deferred = std::size_t{(rows / 8) - 1} * 70 * kMiB;
        return qfn::FitCopyRowWidth(2, 10 * kGiB, 8 * kGiB,
                                    14 * kGiB - deferred);
      });
  Require(two_session_shared == 64,
          "2-session newly admitted shared fit keeps widest 64");

  // kRefused at widest -> fallback kShared at 48..32 -> from_held kShared at
  // 24..8 must pick 24 (widest from_held), not 48 and not 8.
  const auto refused_fallback_then_held =
      qfn::SelectCopyRows(64, [](std::uint32_t rows) -> qfn::CopyRowFit {
        if (rows > 48)
          return {.fit = {.kind = mem::SessionFit::Kind::kRefused}};
        if (rows > 24)
          return {.fit = {.kind = mem::SessionFit::Kind::kShared,
                          .full_sessions = 1,
                          .cap_bytes = 8 * kGiB},
                  .from_held = false};
        return {.fit = {.kind = mem::SessionFit::Kind::kShared,
                        .full_sessions = 2,
                        .cap_bytes = 12 * kGiB},
                .from_held = true};
      });
  Require(refused_fallback_then_held == 24,
          "from_held shared width must beat wider remainder-backed fallback");

  // Every width refuses -> fall back to 8.
  const auto all_refused = qfn::SelectCopyRows(64, [](std::uint32_t) {
    return qfn::CopyRowFit{.fit = {.kind = mem::SessionFit::Kind::kRefused}};
  });
  Require(all_refused == 8, "all refused must fall back to 8");

  // Non-multiple-of-8 and < 8 max_rows clamp cleanly without underflow.
  Require(
      qfn::SelectCopyRows(20,
                          [](std::uint32_t) {
                            return qfn::CopyRowFit{
                                .fit = {.kind = mem::SessionFit::Kind::kFits}};
                          }) == 16,
      "non-multiple-of-8 max_rows should round down to 16");
  Require(
      qfn::SelectCopyRows(0,
                          [](std::uint32_t rows) {
                            Require(rows == 8, "max_rows < 8 clamps to 8");
                            return qfn::CopyRowFit{
                                .fit = {.kind = mem::SessionFit::Kind::kFits}};
                          }) == 8,
      "zero max_rows should return 8");
}

void TestSelectCopyRowsMatchesMainExhaustive() {
  for (std::size_t sessions : {1U, 2U, 3U, 4U, 6U}) {
    for (std::size_t demand : {0U, 4U, 8U, 12U}) {
      for (std::size_t fixed : {0U, 1U, 2U, 4U}) {
        const std::size_t base_session = demand + fixed;
        if (base_session == 0)
          continue;
        for (std::size_t free_bytes = 0;
             free_bytes <= sessions * (base_session + 1) + 8; ++free_bytes) {
          const auto eval_deferred = [](std::uint32_t rows) -> std::size_t {
            return (rows / 8) - 1;
          };
          const auto eval_session = [&](std::uint32_t rows) -> std::size_t {
            return base_session + (rows >= 40 ? 1U : 0U);
          };
          std::optional<std::uint32_t> main_fits;
          std::optional<std::uint32_t> main_shared;
          std::optional<std::uint32_t> new_shared;
          for (std::uint32_t rows = 64; rows >= 8; rows -= 8) {
            const std::size_t deferred = eval_deferred(rows);
            if (free_bytes <= deferred)
              continue;
            const std::size_t cap = free_bytes - deferred;
            const std::size_t s = eval_session(rows);
            const auto mk = MainFitKind(sessions, s, demand, cap);
            if (mk == mem::SessionFit::Kind::kFits && !main_fits)
              main_fits = rows;
            if (mk == mem::SessionFit::Kind::kShared && !main_shared)
              main_shared = rows;
            const auto nf = mem::FitSessions(sessions, s, demand, cap);
            if (nf.kind == mem::SessionFit::Kind::kShared && !new_shared)
              new_shared = rows;
          }
          const auto actual = qfn::SelectCopyRows(64, [&](std::uint32_t rows) {
            const std::size_t deferred = eval_deferred(rows);
            if (free_bytes <= deferred)
              return qfn::CopyRowFit{
                  .fit = {.kind = mem::SessionFit::Kind::kRefused}};
            return qfn::FitCopyRowWidth(sessions, eval_session(rows), demand,
                                        free_bytes - deferred);
          });
          if (main_fits) {
            Require(actual == *main_fits, "exhaustive: must match main kFits");
          } else if (main_shared) {
            Require(actual == *main_shared,
                    "exhaustive: must match main kShared");
          } else if (new_shared) {
            Require(actual == *new_shared,
                    "exhaustive: must pick widest newly admitted width");
          } else {
            Require(actual == 8, "exhaustive: all-refused must return 8");
          }
        }
      }
    }
  }
}

void TestKvDtypeOptions() {
  using Options = std::map<std::string, gufo::ext::OptionValue, std::less<>>;
  const Options empty;
  qfn::KvDtype dtype = qfn::KvDtype::kQ8_0;
  std::string error;

  // Absent option: f16, the engine's original layout, and no error.
  dtype = qfn::KvDtype::kF16;
  Check(qfn::ResolveKvDtypeOption(empty, &dtype, &error),
        "an absent --kv-dtype must be accepted");
  Check(dtype == qfn::KvDtype::kF16, "an absent --kv-dtype must keep f16");

  // Every spelling resolves, and an explicit f16 opts out of a quantized
  // default.
  for (const auto& [value, want] :
       {std::pair{std::string{"q8_0"}, qfn::KvDtype::kQ8_0},
        std::pair{std::string{"q6_0"}, qfn::KvDtype::kQ6_0},
        std::pair{std::string{"f16"}, qfn::KvDtype::kF16}}) {
    Options options;
    options["--kv-dtype"] = gufo::ext::OptionValue{value};
    dtype =
        want == qfn::KvDtype::kF16 ? qfn::KvDtype::kQ8_0 : qfn::KvDtype::kF16;
    error.clear();
    Check(qfn::ResolveKvDtypeOption(options, &dtype, &error),
          "--kv-dtype as declared must be accepted");
    Check(dtype == want, "--kv-dtype must set the storage it names");
    Check(error.empty(), "a valid --kv-dtype must not set an error");
  }

  // An unknown value is refused, names what it was given, and leaves `out`
  // untouched so a caller that reports and continues keeps f16.
  {
    Options options;
    options["--kv-dtype"] = gufo::ext::OptionValue{std::string{"q4_0"}};
    dtype = qfn::KvDtype::kF16;
    error.clear();
    Check(!qfn::ResolveKvDtypeOption(options, &dtype, &error),
          "an unknown --kv-dtype must be refused");
    Check(error.find("q4_0") != std::string::npos,
          "the error must name the rejected value");
    Check(error.find("f16") != std::string::npos &&
              error.find("q8_0") != std::string::npos &&
              error.find("q6_0") != std::string::npos,
          "the error must list the accepted values");
    Check(dtype == qfn::KvDtype::kF16,
          "a refused --kv-dtype must not change the storage");
  }

  // The prompt and chat drivers resolve TextPromptOptions::provider_options
  // into the ModelOptions Model::Load receives (LoadQwen4expModel calls this
  // helper). A value there must reach the loader's storage field.
  {
    gufo::ext::TextPromptOptions prompt_options;
    prompt_options.provider_options["--kv-dtype"] =
        gufo::ext::OptionValue{std::string{"q8_0"}};
    qfn::ModelOptions model_options;
    error.clear();
    Check(qfn::ResolveQwen4expPromptModelKvDtype(
              prompt_options.provider_options, &model_options, &error),
          "a prompt --kv-dtype must be accepted");
    Check(model_options.kv_dtype == qfn::KvDtype::kQ8_0 && error.empty(),
          "a prompt --kv-dtype must set the loader's storage to q8_0");

    prompt_options.provider_options["--kv-dtype"] =
        gufo::ext::OptionValue{std::string{"q4_0"}};
    qfn::ModelOptions refused;
    refused.kv_dtype = qfn::KvDtype::kQ8_0;
    error.clear();
    Check(!qfn::ResolveQwen4expPromptModelKvDtype(
              prompt_options.provider_options, &refused, &error),
          "an unknown prompt --kv-dtype must be refused");
    Check(refused.kv_dtype == qfn::KvDtype::kQ8_0,
          "a refused prompt --kv-dtype must leave the storage unchanged");
    Check(!error.empty(),
          "a refused prompt --kv-dtype must set the option error");

    prompt_options.provider_options.clear();
    qfn::ModelOptions absent;
    absent.kv_dtype = qfn::KvDtype::kQ8_0;
    error.clear();
    Check(qfn::ResolveQwen4expPromptModelKvDtype(
              prompt_options.provider_options, &absent, &error),
          "an absent prompt --kv-dtype must be accepted");
    Check(absent.kv_dtype == qfn::KvDtype::kF16 && error.empty(),
          "an absent prompt --kv-dtype must keep f16");
  }

  // ParseKvDtype is the parser behind it: same accept set, same refusal.
  Check(qfn::ParseKvDtype("f16") == qfn::KvDtype::kF16,
        "ParseKvDtype must accept f16");
  Check(qfn::ParseKvDtype("q8_0") == qfn::KvDtype::kQ8_0,
        "ParseKvDtype must accept q8_0");
  Check(qfn::ParseKvDtype("q6_0") == qfn::KvDtype::kQ6_0,
        "ParseKvDtype must accept q6_0");
  for (const std::string_view bad : {"", "F16", "q8", "q8_1", "q6", "q4_0"}) {
    bool threw = false;
    try {
      (void)qfn::ParseKvDtype(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw,
          "ParseKvDtype must refuse every spelling but f16, q8_0 and q6_0");
  }
  CheckOptionsHelp();
}

}  // namespace

int main() {
  TestSelectSessionRows();
  TestSelectCopyRows();
  TestSelectCopyRowsMatchesMainExhaustive();
  TestKvDtypeOptions();
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("kv-dtype options: parser, resolver and the geometry guards\n");
}

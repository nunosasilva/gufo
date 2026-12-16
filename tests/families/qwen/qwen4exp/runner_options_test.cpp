#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <string>

#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"

namespace qfn = gufo::models::qwen4exp;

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

namespace {

int g_failures = 0;

void Check(bool condition, const char* what) {
  if (!condition) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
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

}  // namespace

int main() {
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

  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("kv-dtype options: parser, resolver and the geometry guards\n");
  return 0;
}

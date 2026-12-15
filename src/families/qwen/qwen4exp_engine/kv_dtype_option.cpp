// `--kv-dtype` resolution, in the host library rather than beside the ROCm
// runners: the parser is pure option handling, and keeping it here is what
// lets the CPU test exercise it (tests/families/qwen/qwen4exp/
// runner_options_test.cpp). Every entry point (serve, chat, prompt, bench)
// resolves the option through this one function.

#include <map>
#include <stdexcept>
#include <string>

#include "gufo/ext/options.hpp"
#include "src/families/qwen/qwen4exp_engine/engine.hpp"
#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"
#include "src/families/qwen/qwen4exp_engine/runner.hpp"

namespace gufo::models::qwen4exp {

bool ResolveKvDtypeOption(
    const std::map<std::string, ext::OptionValue, std::less<>>& options,
    KvDtype* out, std::string* error) {
  const auto* value = ext::FindOption<std::string>(options, "--kv-dtype");
  if (value == nullptr)
    return true;
  try {
    *out = ParseKvDtype(*value);
  } catch (const std::invalid_argument& e) {
    if (error != nullptr)
      *error = std::string{"--kv-dtype: "} + e.what();
    return false;
  }
  return true;
}

bool ResolveQwen4expPromptModelKvDtype(
    const ext::ParsedOptions& provider_options, ModelOptions* options,
    std::string* error) {
  KvDtype dtype = KvDtype::kF16;
  if (!ResolveKvDtypeOption(provider_options, &dtype, error))
    return false;
  options->kv_dtype = dtype;
  return true;
}

}  // namespace gufo::models::qwen4exp

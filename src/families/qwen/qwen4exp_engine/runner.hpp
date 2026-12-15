#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>

#include "gufo/ext/continuation.hpp"
#include "gufo/ext/experimental/text_tp.hpp"
#include "gufo/ext/gguf_reader.hpp"
#include "gufo/ext/options.hpp"
#include "gufo/ext/text.hpp"
#include "src/families/qwen/qwen4exp_engine/kv_layout.hpp"

namespace gufo::ext::qwen::qwen4exp {
class Stages;
class WeightSource;
}  // namespace gufo::ext::qwen::qwen4exp

namespace gufo::models::qwen4exp {
class Model;
class ModelTraits;
struct ModelOptions;
namespace rocm {
struct Qwen4expOps;
}  // namespace rocm

inline constexpr std::uint32_t DecodeConcurrencyForSessions(
    std::size_t session_count) {
  return static_cast<std::uint32_t>(
      std::clamp<std::size_t>(session_count, 1, 8));
}

/// Reads the `--kv-dtype` the model extensions declare (extension.json) from
/// a command's explicit options: absent keeps f16, the engine's original
/// layout, and an unknown value is refused with `error` set. Defined in
/// kv_dtype_option.cpp so every entry point (serve, chat, prompt, bench)
/// resolves it the same way.
bool ResolveKvDtypeOption(
    const std::map<std::string, ext::OptionValue, std::less<>>& options,
    KvDtype* out, std::string* error);

/// Resolves the prompt and chat drivers' `--kv-dtype` from the selected
/// provider options into the loader's ModelOptions (`options->kv_dtype`):
/// absent keeps f16, an unknown value sets `error` and leaves it unchanged.
/// LoadQwen4expModel calls this before Model::Load.
[[nodiscard]] bool ResolveQwen4expPromptModelKvDtype(
    const ext::ParsedOptions& provider_options, ModelOptions* options,
    std::string* error);

#if defined(ENGINE_ENABLE_HIP)
/// The serving runner of the model `traits` describes, launching through
/// `ops` (both outlive the runner), over a GGUF artifact.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options, std::string* error);

/// The serving runner of one TP=2 rank over a GGUF artifact: connects an RDMA
/// communicator over `pair`'s bootstrap (serving pairs it), then loads this
/// rank's share of the split weights on the current HIP device.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTpTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    const ext::experimental::TpPair& pair, std::string* error);

/// The serving runner over a non-GGUF artifact: `weights` (required) reads
/// `options.model_path` and `stages` (null: GGUF defaults) runs its tensors.
/// The native context comes from WeightSource::NativeContextLength (checked
/// against the bound Config), the MTP draft from WeightSource::MtpPath, and
/// the disk cache identities, unless the options name them, from Identity /
/// DraftIdentity: a draft block of the artifact itself (MtpPath returned the
/// model path) defaults to sha256(Identity() + ":mtp"), a separate GGUF
/// draft to its GGUF identity.
/// The disk cache identities of a runner and the scheme labelling each.
struct Qwen4expCacheIdentities {
  std::string model;
  std::string draft;
  std::string_view model_scheme{ext::kGgufIdentityScheme};
  std::string_view draft_scheme{ext::kGgufIdentityScheme};
};

/// The non-GGUF runner's identities: fills the empty ones of `ids` from
/// `model`'s weight source (see below; `own_draft` when the MTP path is the
/// model path) and requires both to be SHA-256 hex.
[[nodiscard]] bool ResolveWeightSourceIdentities(const Model& model,
                                                 bool use_mtp, bool own_draft,
                                                 const std::string& mtp_path,
                                                 Qwen4expCacheIdentities* ids,
                                                 std::string* error);

std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextRunnerOptions& options,
    std::unique_ptr<ext::qwen::qwen4exp::Stages> stages,
    std::unique_ptr<ext::qwen::qwen4exp::WeightSource> weights,
    std::string* error);

/// `artifact_scheme` / `draft_scheme` label the fingerprints in the disk
/// cache identity: GGUF identities by default, a weight source's own
/// identities as ext::qwen::qwen4exp::kWeightSourceIdentityScheme.
std::shared_ptr<ext::TextModelRunner> CreateQwen4expTextRunner(
    std::shared_ptr<Model> model, std::uint32_t max_context,
    const ext::TextSpeculativeConfig& speculative_config = {},
    std::string artifact_fingerprint = {},
    std::string draft_artifact_fingerprint = {},
    std::string_view artifact_scheme = ext::kGgufIdentityScheme,
    std::string_view draft_scheme = ext::kGgufIdentityScheme);

/// The `gufo bench`, `gufo prompt` and `gufo chat` drivers of the model
/// `traits` describes; each model's TextProvider wraps them with its own.
int RunQwen4expBenchmark(
    const ModelTraits& traits, const rocm::Qwen4expOps& ops,
    const ext::TextBenchOptions& opt,
    const std::shared_ptr<const core::GgufReader>& reader,
    std::chrono::steady_clock::time_point model_load_start);
int RunQwen4expPrompt(const ModelTraits& traits, const rocm::Qwen4expOps& ops,
                      const ext::TextPromptOptions& opt,
                      const core::GgufReader& reader,
                      std::chrono::steady_clock::time_point model_load_start);
int RunQwen4expChat(const ModelTraits& traits, const rocm::Qwen4expOps& ops,
                    const ext::TextPromptOptions& opt,
                    const core::GgufReader& reader,
                    std::chrono::steady_clock::time_point model_load_start);
#endif

}  // namespace gufo::models::qwen4exp

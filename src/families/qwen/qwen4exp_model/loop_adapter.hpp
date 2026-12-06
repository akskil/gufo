#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_LOOP_ADAPTER_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_LOOP_ADAPTER_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/runtime/loop/gated_workspace.hpp"
#include "src/runtime/loop/loop_hidden.hpp"
#include "src/runtime/loop/loop_schedule.hpp"
#include "src/runtime/loop/low_rank_delta.hpp"

/// Looped-core adapter for qwen4exp ("gated_workspace" mode of the
/// Looped-Qwen3.8-Flash-Next and Looped-Qwen4-35B-A3B checkpoints, both in
/// the "alesha-v3" tensor layout): core layers [core_start, core_end) run
/// `passes` times. Pass 0 is the stock walk; every extra pass enters through
/// a workspace entry, mixes in the previous pass before the core steps that
/// carry a cross-pass mixer, adds per-pass LoRA deltas and keeps its own
/// recurrent and KV state. Coda layers [core_end, core_end + coda) carry
/// pass-independent LoRAs. Host-side FP32 data only; executors upload what
/// they need. This file is the qwen4exp side: checkpoint format, validation
/// against the Config, the 13 LoRA targets and the GDN value-head order.
/// Every number comes from the Config (widths, heads, experts) or from the
/// adapter's loop_config and tensor shapes (core range, coda count, ranks,
/// table rows). The schedule, low-rank deltas and loop operators are
/// model-neutral (src/runtime/loop).
namespace gufo::models::qwen4exp {

/// Projections an adapter LoRA can patch. GDN ones exist on linear-attention
/// layers, attention ones on full-attention layers, the rest on every layer.
enum class LoopTarget : std::uint8_t {
  kGdnQkv,      ///< linear_attn.in_proj_qkv -> ssm_qkv
  kGdnZ,        ///< linear_attn.in_proj_z -> ssm_gate
  kGdnA,        ///< linear_attn.in_proj_a -> ssm_alpha
  kGdnB,        ///< linear_attn.in_proj_b -> ssm_beta
  kGdnOut,      ///< linear_attn.out_proj -> ssm_out
  kAttnQ,       ///< self_attn.q_proj -> attn_q ([q | gate] per head)
  kAttnK,       ///< self_attn.k_proj -> attn_k
  kAttnV,       ///< self_attn.v_proj -> attn_v
  kAttnO,       ///< self_attn.o_proj -> attn_out
  kRouter,      ///< mlp.gate -> router (expert logits only)
  kSharedGate,  ///< mlp.shared_expert.gate_proj -> shexp_gate
  kSharedUp,    ///< mlp.shared_expert.up_proj -> shexp_up
  kSharedDown,  ///< mlp.shared_expert.down_proj -> shexp_down
};
inline constexpr std::size_t kLoopTargetCount = 13;

/// The LoRAs of one layer visit, indexed by LoopTarget. A pair whose B is
/// all zero in the checkpoint is left empty (no hook).
struct LoopLayerLoras {
  std::array<loop::LowRankDelta, kLoopTargetCount> target{};

  [[nodiscard]] const loop::LowRankDelta* Find(LoopTarget t) const noexcept {
    const loop::LowRankDelta& l = target[static_cast<std::size_t>(t)];
    return l.empty() ? nullptr : &l;
  }
  [[nodiscard]] std::uint32_t Count() const noexcept;
};

/// Run-time choices that the checkpoint does not fix.
struct LoopAdapterOptions {
  std::uint32_t passes{2};     ///< T; only 2 and 3 are accepted.
  std::optional<float> omega;  ///< LoopCD omega; default from the JSON.
};

/// A loaded, validated and folded adapter for one Config and one T.
struct LoopAdapter {
  loop::LoopShape shape;         ///< passes == T
  std::uint32_t coda_layers{0};  ///< LoRA layers [core_end, +coda_layers)
  float lora_alpha{0.0F};
  bool per_pass{true};          ///< per_pass_conditioning
  bool delta_rms_match{false};  ///< operator variant of entry and mixers
  std::uint32_t table_rows{0};  ///< rows of the entry's pass/rem tables
  std::optional<int> max_slot;  ///< pass-table clamp, from T_max / t_max
  float eps{1e-6F};             ///< grouped norm / RMS epsilon
  loop::LoopCdSettings cd;      ///< RMS match over the whole row
  /// loop_config.loop_cd_rms_mode as written ("" when absent). The reference
  /// code matches the whole row whatever it says; kept for logs.
  std::string cd_rms_mode;
  loop::WorkspaceEntry entry;
  /// [core_len]; an empty() mixer is a step without one (the identity).
  std::vector<loop::CrossPassMixer> mixers;
  std::vector<std::uint32_t> mixer_steps;  ///< core steps with a mixer
  std::vector<LoopLayerLoras> core_loras;  ///< [(pass-1)*core_len + step]
  std::vector<LoopLayerLoras> coda_loras;  ///< [coda_layers]
  std::uint32_t lora_hooks{0};             ///< non-empty LoRAs in total
  /// LoRAs dropped for an all-zero B, counted per visit like lora_hooks.
  std::uint32_t zero_loras{0};
  std::string sha256;   ///< of the .safetensors file, lowercase hex
  std::string summary;  ///< one line for logs

  /// The mixer of core step `step`, or nullptr when the step has none.
  [[nodiscard]] const loop::CrossPassMixer* Mixer(
      std::uint32_t step) const noexcept {
    return step < mixers.size() && !mixers[step].empty() ? &mixers[step]
                                                         : nullptr;
  }
  /// LoRAs of extra pass `pass` (1..T-1) at core step `step`.
  [[nodiscard]] const LoopLayerLoras& Core(std::uint32_t pass,
                                           std::uint32_t step) const {
    return core_loras[(pass - 1) * shape.CoreLen() + step];
  }
  /// Coda LoRAs of trunk layer `layer`, or nullptr outside the coda.
  [[nodiscard]] const LoopLayerLoras* Coda(std::uint32_t layer) const noexcept {
    return layer >= shape.core_end && layer - shape.core_end < coda_layers
               ? &coda_loras[layer - shape.core_end]
               : nullptr;
  }
};

/// Reads `path` (.safetensors) and its sibling .json (same stem; settings
/// under "loop_config"), validates both against `config` and folds every
/// gate for options.passes. Strict: a loop_config key that changes the math
/// is implemented or rejected, unknown keys are rejected, and every tensor
/// must be consumed with its exact shape (only `dflash_bridges.*` is a
/// known unused group). Returns nullopt with `error_msg` set on failure.
[[nodiscard]] std::optional<LoopAdapter> LoadLoopAdapter(
    const std::filesystem::path& path, const Config& config,
    const LoopAdapterOptions& options, std::string* error_msg = nullptr);

/// GGUF value-head slot of Hugging Face value head `v`: (v % R) * HK + v / R
/// with R = v_heads / k_heads, so slot t pairs with key head t % HK.
[[nodiscard]] constexpr std::uint32_t LoopGgufValueHead(
    std::uint32_t v, std::uint32_t k_heads, std::uint32_t v_heads) noexcept {
  const std::uint32_t r = v_heads / k_heads;
  return (v % r) * k_heads + v / r;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_MODEL_LOOP_ADAPTER_HPP_

#ifndef GUFO_RUNTIME_LOOP_GATED_WORKSPACE_HPP_
#define GUFO_RUNTIME_LOOP_GATED_WORKSPACE_HPP_

#include <cstdint>
#include <span>
#include <vector>

/// The two operators of a "gated_workspace" looped adapter on a hidden row of
/// S streams of width W (n = S * W), for one token, FP32 in the operation
/// order of the Python reference (HCPreFoldedWorkspaceEntry,
/// HCPreFoldedCrossPassMixer). Gates arrive folded per extra pass.
/// Model-independent: weights are plain row-major arrays.
///
/// Two variants, chosen per adapter by `delta_rms_match`:
///  - off: gs = tanh(g_state), every other gate as folded, and the low-rank
///    delta enters as is;
///  - on: g_mix, gamma and delta_kappa also go through tanh when folded, and
///    the low-rank delta is first scaled per stream to the RMS of its target
///    (the anchor in the entry, x in the mixer):
///    delta_s * sqrt(mean(target_s^2) + eps) / sqrt(mean(delta_s^2) + eps).
namespace gufo::loop {

/// Folded gates of the workspace entry for one extra pass, [n] each:
/// gs through tanh, gm through tanh only with delta_rms_match.
struct WorkspaceEntryGates {
  std::vector<float> gs;
  std::vector<float> gm;
};

/// Workspace entry weights and its gates for every extra pass.
struct WorkspaceEntry {
  std::uint32_t rank{0};
  bool delta_rms_match{false};              ///< the "on" variant above
  std::vector<float> norm_s;                ///< [n]
  std::vector<float> norm_a;                ///< [n]
  std::vector<float> entry_a;               ///< [rank][2 n]
  std::vector<float> entry_b;               ///< [n][rank]
  std::vector<WorkspaceEntryGates> passes;  ///< [passes - 1]
};

/// Folded gates of one cross-pass mixer for one extra pass, [n] each,
/// through tanh only with delta_rms_match.
struct CrossPassMixerGates {
  std::vector<float> g;
  std::vector<float> dk;
};

/// Cross-pass mixer weights of one core step and its gates per extra pass.
/// rank == 0 means the step has no mixer (the identity).
struct CrossPassMixer {
  std::uint32_t rank{0};
  bool delta_rms_match{false};              ///< the "on" variant above
  std::vector<float> norm;                  ///< [n]
  std::vector<float> mix_a;                 ///< [rank][n]
  std::vector<float> mix_b;                 ///< [n][rank]
  std::vector<CrossPassMixerGates> passes;  ///< [passes - 1]

  [[nodiscard]] bool empty() const noexcept { return rank == 0; }
};

/// Gates of one extra pass from the summed (base + pass + remaining) rows:
/// gs = tanh(g_state); gm = tanh(g_mix) with delta_rms_match, else g_mix.
[[nodiscard]] WorkspaceEntryGates FoldWorkspaceEntryGates(
    std::vector<float> g_state, std::vector<float> g_mix, bool delta_rms_match);

/// Gates of one extra pass from the summed rows: tanh(gamma) and
/// tanh(delta_kappa) with delta_rms_match, else both as they are.
[[nodiscard]] CrossPassMixerGates FoldCrossPassMixerGates(
    std::vector<float> gamma, std::vector<float> delta_kappa,
    bool delta_rms_match);

/// out = anchor + gs (s_hat - anchor) + gm delta, with
/// delta = entry_b (entry_a [ns ; na]), ns = norm_s(m_prev),
/// na = norm_a(anchor) (grouped RMSNorm) and
/// s_hat = ns * sqrt(mean(anchor_stream^2) + eps); with w.delta_rms_match
/// delta is RMS-matched per stream to the anchor first.
void ApplyWorkspaceEntry(const WorkspaceEntry& w, const WorkspaceEntryGates& g,
                         std::uint32_t streams, float eps,
                         std::span<const float> anchor,
                         std::span<const float> m_prev, std::span<float> out);

/// out = x + dk x + g delta, with delta = mix_b (mix_a norm(m_prev)); with
/// w.delta_rms_match delta is RMS-matched per stream to x first. `w` must
/// not be empty.
void ApplyCrossPassMixer(const CrossPassMixer& w, const CrossPassMixerGates& g,
                         std::uint32_t streams, float eps,
                         std::span<const float> x,
                         std::span<const float> m_prev, std::span<float> out);

}  // namespace gufo::loop

#endif  // GUFO_RUNTIME_LOOP_GATED_WORKSPACE_HPP_

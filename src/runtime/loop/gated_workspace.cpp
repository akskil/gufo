#include "src/runtime/loop/gated_workspace.hpp"

#include <cmath>
#include <cstddef>
#include <utility>

#include "src/runtime/loop/loop_hidden.hpp"
#include "src/runtime/loop/loop_math.hpp"

namespace gufo::loop {

namespace {

void TanhInPlace(std::vector<float>& v) {
  for (float& x : v)
    x = std::tanh(x);
}

/// rms_match_per_stream(delta, target) and the reference's blend
/// delta + flag * (matched - delta) with flag 1, in its float order:
/// matched = delta * (rms(target_s) / rms(delta_s)) per stream s.
void MatchDeltaRms(std::span<float> delta, std::span<const float> target,
                   std::uint32_t streams, float eps) {
  const std::size_t width = delta.size() / streams;
  for (std::uint32_t s = 0; s < streams; ++s) {
    const std::size_t begin = s * width;
    const float r_rms =
        std::sqrt(detail::MeanSquare(target.subspan(begin, width)) + eps);
    const float s_rms =
        std::sqrt(detail::MeanSquare(
                      std::span<const float>(delta).subspan(begin, width)) +
                  eps);
    const float ratio = r_rms / s_rms;
    for (std::size_t i = begin; i < begin + width; ++i) {
      const float matched = delta[i] * ratio;
      delta[i] = delta[i] + (matched - delta[i]);
    }
  }
}

}  // namespace

WorkspaceEntryGates FoldWorkspaceEntryGates(std::vector<float> g_state,
                                            std::vector<float> g_mix,
                                            bool delta_rms_match) {
  TanhInPlace(g_state);
  if (delta_rms_match)
    TanhInPlace(g_mix);
  return {std::move(g_state), std::move(g_mix)};
}

CrossPassMixerGates FoldCrossPassMixerGates(std::vector<float> gamma,
                                            std::vector<float> delta_kappa,
                                            bool delta_rms_match) {
  if (delta_rms_match) {
    TanhInPlace(gamma);
    TanhInPlace(delta_kappa);
  }
  return {std::move(gamma), std::move(delta_kappa)};
}

void ApplyWorkspaceEntry(const WorkspaceEntry& w, const WorkspaceEntryGates& g,
                         std::uint32_t streams, float eps,
                         std::span<const float> anchor,
                         std::span<const float> m_prev, std::span<float> out) {
  const std::size_t n = anchor.size(), width = n / streams;
  std::vector<float> cat(2 * n);
  const std::span<float> ns(cat.data(), n), na(cat.data() + n, n);
  GroupedRmsNorm(m_prev, w.norm_s, streams, eps, ns);
  GroupedRmsNorm(anchor, w.norm_a, streams, eps, na);
  std::vector<float> low(w.rank), delta(n);
  detail::Gemv(w.entry_a, cat, low);
  detail::Gemv(w.entry_b, low, delta);
  if (w.delta_rms_match)
    MatchDeltaRms(delta, anchor, streams, eps);
  for (std::uint32_t s = 0; s < streams; ++s) {
    // rms_per_stream(anchor): sqrt(mean(x^2) + eps).
    const float rms =
        std::sqrt(detail::MeanSquare(anchor.subspan(s * width, width)) + eps);
    for (std::size_t i = s * width; i < (s + 1) * width; ++i) {
      const float s_hat = ns[i] * rms;
      out[i] = (anchor[i] + g.gs[i] * (s_hat - anchor[i])) + g.gm[i] * delta[i];
    }
  }
}

void ApplyCrossPassMixer(const CrossPassMixer& w, const CrossPassMixerGates& g,
                         std::uint32_t streams, float eps,
                         std::span<const float> x,
                         std::span<const float> m_prev, std::span<float> out) {
  const std::size_t n = x.size();
  std::vector<float> u(n), low(w.rank), delta(n);
  GroupedRmsNorm(m_prev, w.norm, streams, eps, u);
  detail::Gemv(w.mix_a, u, low);
  detail::Gemv(w.mix_b, low, delta);
  if (w.delta_rms_match)
    MatchDeltaRms(delta, x, streams, eps);
  for (std::size_t i = 0; i < n; ++i)
    out[i] = (x[i] + g.dk[i] * x[i]) + g.g[i] * delta[i];
}

}  // namespace gufo::loop

#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_COSTS_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_COSTS_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "src/families/qwen/qwen4exp_model/model_traits.hpp"

namespace gufo::models::qwen4exp {

// Seeded sampled policy uses fixed configured capacity for reproducibility;
// greedy batch policy uses these curves to bootstrap each physical occupancy,
// and a greedy or unseeded sampled request uses the row for the requests
// decoding with it (MtpPolicyConcurrency).
// Intermediate capacities use the next measured cohort. Context costs
// interpolate, then extrapolate the measured QSA slope to the native limit.
// `table` is the model's measured costs (ModelTraits::mtp_costs()).
[[nodiscard]] inline std::array<float, 8> MtpCycleCosts(
    const MtpCostTable& table, std::uint32_t context, std::uint32_t concurrency,
    bool sampled_subset = false) noexcept {
  const auto cohort = concurrency <= 1   ? 0
                      : concurrency <= 2 ? 1
                      : concurrency <= 4 ? 2
                      : concurrency <= 6 ? 3
                                         : 4;
  const auto interval = context <= 4096 ? 0 : 1;
  const float fraction =
      interval == 0
          ? static_cast<float>(context) / 4096.0F
          : static_cast<float>(std::min(context, 262144U) - 4096) / 28672.0F;
  const auto* low_row = sampled_subset && cohort == 0
                            ? table.sampled_subset[interval]
                            : table.cycle[interval][cohort];
  const auto* high_row = sampled_subset && cohort == 0
                             ? table.sampled_subset[interval + 1]
                             : table.cycle[interval + 1][cohort];
  std::array<float, 8> costs{};
  for (std::size_t i = 0; i < costs.size(); ++i) {
    const auto low = low_row[i];
    const auto high = high_row[i];
    costs[i] = low + fraction * std::max(high - low, 0.0F);
    if (fraction > 1.0F && i != 0) {
      // Independently extrapolated noisy slopes can cross at long contexts.
      // Preserve at least the last measured marginal cost of another draft.
      const auto marginal = high - high_row[i - 1];
      costs[i] = std::max(costs[i], costs[i - 1] + marginal);
    }
  }
  return costs;
}

/// Provisional costs for a looped trunk, derived from the model's stock
/// table until looped tables are measured (--cost-audit on a looped load).
/// `visit_ratio` is layer visits per token over trunk layers (64/48 for
/// Flash-Next at T = 2). The MTP draft block is not looped, so only the
/// target's share grows: every width pays the looped base decode, priced
/// from width 1 with kLoopBaseFactor, and each further verified row a share
/// kLoopRowShare of the stock marginal cost per extra visit fraction.
/// Factors from the 2026-12-06 Flash-Next T = 2 measurements (AR 31.2 ms
/// stock against 45.7 ms looped: 1.39 x the visit-ratio increase).
inline constexpr const char* kLoopedMtpCostsVersion = "looped-derived-v0";
[[nodiscard]] inline MtpCostTable LoopedMtpCosts(const MtpCostTable& stock,
                                                 float visit_ratio) noexcept {
  constexpr float kLoopBaseFactor = 1.39F;
  constexpr float kLoopRowShare = 0.42F;
  const float extra = std::max(visit_ratio - 1.0F, 0.0F);
  MtpCostTable out = stock;
  const auto derive = [&](const float* in, float* row) {
    const float base = in[0] * extra * kLoopBaseFactor;
    for (std::size_t w = 0; w < 8; ++w)
      row[w] = in[w] + base + (in[w] - in[0]) * extra * kLoopRowShare;
  };
  for (std::size_t i = 0; i < 3; ++i) {
    for (std::size_t c = 0; c < 5; ++c)
      derive(stock.cycle[i][c], out.cycle[i][c]);
    derive(stock.sampled_subset[i], out.sampled_subset[i]);
  }
  return out;
}

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_MTP_COSTS_HPP_

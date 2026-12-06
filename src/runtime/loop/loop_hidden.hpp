#ifndef GUFO_RUNTIME_LOOP_LOOP_HIDDEN_HPP_
#define GUFO_RUNTIME_LOOP_LOOP_HIDDEN_HPP_

#include <cstdint>
#include <span>

/// Model-independent FP32 operators on a looped trunk's hidden row, for one
/// token: grouped RMSNorm over S streams of width W and LoopCD-Hidden
/// (outlier_guarded_loopcd_hidden of the Python looped-model reference).
/// Sums accumulate in double and round to float once.
namespace gufo::loop {

/// out = each of `streams` equal groups of `x` scaled by
/// 1 / sqrt(mean(group^2) + eps), times the full-width `weight`.
void GroupedRmsNorm(std::span<const float> x, std::span<const float> weight,
                    std::uint32_t streams, float eps, std::span<float> out);

/// LoopCD-Hidden settings; every one is the adapter's to choose.
struct LoopCdSettings {
  enum class Reference : std::uint8_t {
    kPrevious,  ///< "prev": m_prev before the last pass (m_penult)
    kFirst,     ///< "first": m_prev after pass 0 (m0)
  };
  float omega{0.0F};  ///< 0 leaves the row untouched.
  Reference reference{Reference::kPrevious};
  bool rms_match{true};        ///< rescale to the input row's RMS
  bool thinking{true};         ///< false forces omega 0
  float outlier_thresh{0.0F};  ///< |h| > thresh * rms(h) is left alone; 0 off
};

/// The reference row LoopCD-Hidden extrapolates away from: `first` (the core
/// output of pass 0) for Reference::kFirst, else `previous` (the core output
/// of the pass before the last). The two coincide at two passes.
[[nodiscard]] inline std::span<const float> LoopCdReference(
    const LoopCdSettings& cd, std::span<const float> first,
    std::span<const float> previous) noexcept {
  return cd.reference == LoopCdSettings::Reference::kFirst ? first : previous;
}

/// Rewrites `row` in place to row + omega (row - ref) (outlier-masked, then
/// RMS-matched as configured) when `thinking` (the token lies inside a
/// thinking span). Returns whether it changed anything (false for omega 0,
/// cd.thinking false or a token outside a thinking span). The outlier limit
/// and the RMS match are over the whole row (every stream at once), as the
/// reference's rms_match_fp32 and masked sums reduce over the last axis.
bool LoopCdHidden(const LoopCdSettings& cd, std::span<float> row,
                  std::span<const float> ref, bool thinking, float eps);

}  // namespace gufo::loop

#endif  // GUFO_RUNTIME_LOOP_LOOP_HIDDEN_HPP_

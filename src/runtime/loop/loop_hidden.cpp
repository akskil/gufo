#include "src/runtime/loop/loop_hidden.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include "src/runtime/loop/loop_math.hpp"

namespace gufo::loop {

using detail::MeanSquare;

void GroupedRmsNorm(std::span<const float> x, std::span<const float> weight,
                    std::uint32_t streams, float eps, std::span<float> out) {
  const std::size_t width = x.size() / streams;
  for (std::uint32_t s = 0; s < streams; ++s) {
    const auto group = x.subspan(s * width, width);
    const float scale = 1.0F / std::sqrt(MeanSquare(group) + eps);
    for (std::size_t i = 0; i < width; ++i) {
      const std::size_t k = s * width + i;
      out[k] = (x[k] * scale) * weight[k];
    }
  }
}

bool LoopCdHidden(const LoopCdSettings& cd, std::span<float> row,
                  std::span<const float> ref, bool thinking, float eps) {
  // The Python forward multiplies omega by loop_cd_thinking; a zero omega
  // or a token outside a thinking span returns the row untouched.
  if (cd.omega == 0.0F || !cd.thinking || !thinking)
    return false;
  const std::size_t n = row.size();
  const std::vector<float> mf(row.begin(), row.end());
  const float thresh = cd.outlier_thresh;
  // detect_outlier_mask_fp32: keep |h| <= thresh * rms(h); all when 0.
  std::vector<bool> keep(n, true);
  if (thresh != 0.0F) {
    const float lim = thresh * std::sqrt(MeanSquare(mf) + eps);
    for (std::size_t i = 0; i < n; ++i)
      keep[i] = std::fabs(mf[i]) <= lim;
  }
  std::vector<float> h(n);
  for (std::size_t i = 0; i < n; ++i)
    h[i] = mf[i] + cd.omega * (keep[i] ? mf[i] - ref[i] : 0.0F);
  if (cd.rms_match) {
    if (thresh == 0.0F) {
      // rms_match_fp32(h, mf): h * (ref_rms / src_rms).
      const float src = std::sqrt(MeanSquare(h) + eps);
      const float dst = std::sqrt(MeanSquare(mf) + eps);
      const float ratio = dst / src;
      for (float& v : h)
        v = v * ratio;
    } else {
      double src_sum = 0.0, dst_sum = 0.0;
      std::size_t count = 0;
      for (std::size_t i = 0; i < n; ++i) {
        if (!keep[i])
          continue;
        ++count;
        src_sum += static_cast<double>(h[i]) * h[i];
        dst_sum += static_cast<double>(mf[i]) * mf[i];
      }
      const float safe = count > 0 ? static_cast<float>(count) : 1.0F;
      const float src_ms = static_cast<float>(src_sum) / safe;
      const float dst_ms = static_cast<float>(dst_sum) / safe;
      const float scale = std::sqrt(dst_ms + eps) / std::sqrt(src_ms + eps);
      for (std::size_t i = 0; i < n; ++i)
        h[i] = keep[i] ? (count > 0 ? h[i] * scale : h[i]) : mf[i];
    }
  }
  std::copy(h.begin(), h.end(), row.begin());
  return true;
}

}  // namespace gufo::loop

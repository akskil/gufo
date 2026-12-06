#ifndef GUFO_RUNTIME_LOOP_LOOP_MATH_HPP_
#define GUFO_RUNTIME_LOOP_LOOP_MATH_HPP_

#include <cstddef>
#include <span>

/// Scalar helpers of the loop operators: sums in double, rounded to float
/// once, as the qwen4exp CPU oracle does. Internal to src/runtime/loop.
namespace gufo::loop::detail {

/// mean(x^2) over `x`.
inline float MeanSquare(std::span<const float> x) {
  double ss = 0.0;
  for (const float v : x)
    ss += static_cast<double>(v) * v;
  return static_cast<float>(ss / static_cast<double>(x.size()));
}

/// out = M x for a row-major [out.size()][x.size()] matrix `m`.
inline void Gemv(std::span<const float> m, std::span<const float> x,
                 std::span<float> out) {
  const std::size_t cols = x.size();
  for (std::size_t r = 0; r < out.size(); ++r) {
    const float* row = m.data() + r * cols;
    double acc = 0.0;
    for (std::size_t j = 0; j < cols; ++j)
      acc += static_cast<double>(row[j]) * x[j];
    out[r] = static_cast<float>(acc);
  }
}

}  // namespace gufo::loop::detail

#endif  // GUFO_RUNTIME_LOOP_LOOP_MATH_HPP_

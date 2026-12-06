#include "src/runtime/loop/low_rank_delta.hpp"

#include <cstring>

#include "src/runtime/loop/loop_math.hpp"

namespace gufo::loop {

void FoldLowRankDelta(LowRankDelta& delta, float alpha,
                      std::span<const float> gate) {
  const std::uint32_t rank = delta.rank;
  const float scale =
      alpha > 0.0F
          ? static_cast<float>(double{alpha} / static_cast<double>(rank))
          : 1.0F;
  for (std::size_t o = 0; o < delta.out; ++o)
    for (std::uint32_t k = 0; k < rank; ++k)
      delta.b[o * rank + k] *= gate[k] * scale;
}

void ApplyLowRankDelta(const LowRankDelta& delta, std::span<const float> x,
                       std::span<float> y) {
  if (delta.empty())
    return;
  std::vector<float> low(delta.rank), add(delta.out);
  detail::Gemv(delta.a, x.first(delta.in), low);
  detail::Gemv(delta.b, low, add);
  for (std::uint32_t r = 0; r < delta.out; ++r)
    y[r] = y[r] + add[r];
}

void PermuteRowBlocks(std::span<float> m, std::size_t cols,
                      std::size_t first_row, std::size_t block_rows,
                      std::span<const std::uint32_t> to) {
  const std::size_t block = block_rows * cols;
  float* base = m.data() + first_row * cols;
  const std::vector<float> src(base, base + to.size() * block);
  for (std::size_t i = 0; i < to.size(); ++i)
    std::memcpy(base + to[i] * block, src.data() + i * block,
                block * sizeof(float));
}

void PermuteColumnBlocks(std::span<float> m, std::size_t cols,
                         std::size_t first_col, std::size_t block_cols,
                         std::span<const std::uint32_t> to) {
  const std::vector<float> src(m.begin(), m.end());
  const std::size_t rows = cols == 0 ? 0 : m.size() / cols;
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t i = 0; i < to.size(); ++i)
      std::memcpy(m.data() + r * cols + first_col + to[i] * block_cols,
                  src.data() + r * cols + first_col + i * block_cols,
                  block_cols * sizeof(float));
}

}  // namespace gufo::loop

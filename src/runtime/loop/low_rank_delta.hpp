#ifndef GUFO_RUNTIME_LOOP_LOW_RANK_DELTA_HPP_
#define GUFO_RUNTIME_LOOP_LOW_RANK_DELTA_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

/// A host-side FP32 low-rank delta y += B (A x) with the adapter's scale and
/// per-rank gate folded into B, plus the block reorders that move a delta's
/// rows or input columns into a runtime's tensor layout. Model-independent:
/// which tensors a delta patches and which permutation applies is the
/// model's business.
namespace gufo::loop {

/// `a` is [rank][in], `b` [out][rank], row-major. rank == 0 means no delta.
struct LowRankDelta {
  std::uint32_t rank{0};
  std::uint32_t in{0};
  std::uint32_t out{0};
  std::vector<float> a;
  std::vector<float> b;

  [[nodiscard]] bool empty() const noexcept { return rank == 0; }
};

/// Folds the scale alpha / rank (1 when alpha <= 0) and `gate` ([rank]) into
/// B: b[o][k] *= gate[k] * scale, with scale rounded to float once.
void FoldLowRankDelta(LowRankDelta& delta, float alpha,
                      std::span<const float> gate);

/// y[0, out) += B (A x[0, in)): the rank-r intermediate and the delta each
/// round to float (double accumulation) before the add. No-op when empty.
void ApplyLowRankDelta(const LowRankDelta& delta, std::span<const float> x,
                       std::span<float> y);

/// In a row-major matrix of `cols` columns, moves block i of `block_rows`
/// rows starting at row `first_row` to block position to[i], for every i.
/// `to` must be a permutation of [0, to.size()).
void PermuteRowBlocks(std::span<float> m, std::size_t cols,
                      std::size_t first_row, std::size_t block_rows,
                      std::span<const std::uint32_t> to);

/// In every row of a row-major matrix of `cols` columns, moves column block
/// i of `block_cols` columns starting at `first_col` to block position to[i].
void PermuteColumnBlocks(std::span<float> m, std::size_t cols,
                         std::size_t first_col, std::size_t block_cols,
                         std::span<const std::uint32_t> to);

}  // namespace gufo::loop

#endif  // GUFO_RUNTIME_LOOP_LOW_RANK_DELTA_HPP_

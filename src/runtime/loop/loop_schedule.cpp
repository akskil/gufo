#include "src/runtime/loop/loop_schedule.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace gufo::loop {

std::vector<LoopVisit> LoopVisits(const LoopShape& shape) {
  std::vector<LoopVisit> visits;
  visits.reserve(shape.VisitCount());
  const auto add = [&](std::uint32_t layer, std::uint32_t pass, int step) {
    visits.push_back({layer, pass, step, shape.Slot(layer, pass)});
  };
  const std::uint32_t core_end = shape.passes > 1 ? shape.core_end : 0;
  for (std::uint32_t il = 0; il < core_end; ++il)
    add(il, 0, -1);
  for (std::uint32_t p = 1; p < shape.passes; ++p)
    for (std::uint32_t il = shape.core_start; il < shape.core_end; ++il)
      add(il, p, static_cast<int>(il - shape.core_start));
  for (std::uint32_t il = core_end; il < shape.num_layers; ++il)
    add(il, 0, -1);
  return visits;
}

std::uint32_t ClampPassRow(std::uint32_t idx, std::uint32_t n_rows,
                           std::optional<int> max_row) noexcept {
  std::int64_t cap = std::int64_t{n_rows} - 1;
  if (max_row.has_value())
    cap = std::min<std::int64_t>(cap, std::max(0, *max_row));
  return static_cast<std::uint32_t>(
      std::max<std::int64_t>(0, std::min<std::int64_t>(idx, cap)));
}

std::vector<float> FoldPassRow(std::span<const float> base,
                               std::span<const float> pass_table,
                               std::span<const float> rem_table,
                               std::uint32_t pass_row, std::uint32_t rem_row) {
  const std::size_t n = base.size();
  std::vector<float> out(base.begin(), base.end());
  for (std::size_t i = 0; i < n; ++i)
    out[i] =
        (out[i] + pass_table[pass_row * n + i]) + rem_table[rem_row * n + i];
  return out;
}

}  // namespace gufo::loop

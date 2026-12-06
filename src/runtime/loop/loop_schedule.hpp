#ifndef GUFO_RUNTIME_LOOP_LOOP_SCHEDULE_HPP_
#define GUFO_RUNTIME_LOOP_LOOP_SCHEDULE_HPP_

#include <cstdint>
#include <optional>
#include <span>
#include <vector>

/// Model-independent schedule of a looped-core trunk: layers
/// [core_start, core_end) run `passes` times per token, every extra pass with
/// its own state slot. The visit list and slot mapping here are the single
/// definition every forward path, state declaration, snapshot and cache
/// layout of a looped model uses. Also the per-pass table helpers shared by
/// looped adapters (pass index clamp, base + pass + remaining fold).
namespace gufo::loop {

/// The walk of one token through a trunk of `num_layers` layers. passes == 1
/// is the stock walk (core range unused).
struct LoopShape {
  std::uint32_t num_layers{0};
  std::uint32_t core_start{0};
  std::uint32_t core_end{0};
  std::uint32_t passes{1};

  [[nodiscard]] std::uint32_t CoreLen() const noexcept {
    return passes > 1 ? core_end - core_start : 0;
  }
  /// State slots: one per layer, then one per extra-pass core visit.
  [[nodiscard]] std::uint32_t SlotCount() const noexcept {
    return num_layers + (passes - 1) * CoreLen();
  }
  /// Layer visits per token; equals SlotCount().
  [[nodiscard]] std::uint32_t VisitCount() const noexcept {
    return SlotCount();
  }
  /// State slot of `layer` on `pass`: the layer itself on pass 0, else
  /// num_layers + (pass - 1) * core_len + (layer - core_start).
  [[nodiscard]] std::uint32_t Slot(std::uint32_t layer,
                                   std::uint32_t pass) const noexcept {
    return pass == 0
               ? layer
               : num_layers + (pass - 1) * CoreLen() + (layer - core_start);
  }
  /// The physical layer (weights, layer kind) a state slot belongs to.
  [[nodiscard]] std::uint32_t LayerOfSlot(std::uint32_t slot) const noexcept {
    return slot < num_layers ? slot
                             : core_start + (slot - num_layers) % CoreLen();
  }
};

/// One layer visit of the walk, in execution order.
struct LoopVisit {
  std::uint32_t layer{0};      ///< Physical layer: weights and layer kind.
  std::uint32_t pass{0};       ///< 0, or 1..passes-1 for extra core visits.
  std::int32_t core_step{-1};  ///< 0..core_len-1 on extra passes, else -1.
  std::uint32_t slot{0};       ///< LoopShape::Slot(layer, pass).
};

/// Layers [0, core_end) on pass 0, [core_start, core_end) on every extra
/// pass, then [core_end, num_layers). The identity walk when passes == 1.
[[nodiscard]] std::vector<LoopVisit> LoopVisits(const LoopShape& shape);

/// Row of a per-pass table of `n_rows` rows for index `idx`: limited to the
/// table and, when set, to max(0, max_row) (the _clamp_slot rule).
[[nodiscard]] std::uint32_t ClampPassRow(std::uint32_t idx,
                                         std::uint32_t n_rows,
                                         std::optional<int> max_row) noexcept;

/// base + pass_table[pass_row] + rem_table[rem_row], elementwise in float32
/// and in that order. Tables are row-major [rows][base.size()].
[[nodiscard]] std::vector<float> FoldPassRow(std::span<const float> base,
                                             std::span<const float> pass_table,
                                             std::span<const float> rem_table,
                                             std::uint32_t pass_row,
                                             std::uint32_t rem_row);

}  // namespace gufo::loop

#endif  // GUFO_RUNTIME_LOOP_LOOP_SCHEDULE_HPP_

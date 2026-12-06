#ifndef GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_VISIT_SCHEDULE_HPP_
#define GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_VISIT_SCHEDULE_HPP_

#include <cstdint>
#include <span>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/runtime/loop/loop_schedule.hpp"

namespace gufo::models::qwen4exp {

/// The executor's walk of one token through the trunk: its layer visits in
/// execution order (loop::LoopVisit: the physical layer selects weights, the
/// slot selects recurrent and KV state), the kind of every state slot, and
/// the boundaries where the combine closing a visit may already produce the
/// next visit's mixer norm. One per executor, immutable after Create. The
/// forward paths, state declaration, rollback, snapshot walk and
/// continuation layout ask it for a slot's kind and the slot count instead
/// of deriving them from the Config, so the mapping cannot drift between
/// them. Only the identity walk exists so far.
class VisitSchedule {
public:
  /// The stock walk of `c`: one visit per layer, slot = layer, pass 0.
  [[nodiscard]] static VisitSchedule Identity(const Config& c);

  /// Trunk layers (geometry, not state).
  [[nodiscard]] std::uint32_t num_layers() const noexcept {
    return shape_.num_layers;
  }
  /// State slots: one per layer, then one per extra-pass core visit.
  [[nodiscard]] std::uint32_t num_slots() const noexcept {
    return static_cast<std::uint32_t>(slot_linear_.size());
  }
  /// Layer visits per token.
  [[nodiscard]] std::uint32_t size() const noexcept {
    return static_cast<std::uint32_t>(visits_.size());
  }
  [[nodiscard]] const loop::LoopVisit& operator[](
      std::uint32_t visit) const noexcept {
    return visits_[visit];
  }
  [[nodiscard]] std::span<const loop::LoopVisit> visits() const noexcept {
    return visits_;
  }
  [[nodiscard]] const loop::LoopShape& shape() const noexcept { return shape_; }
  /// Whether state slot `slot` is a linear-attention (Gated DeltaNet) slot;
  /// otherwise it is a full-attention slot.
  [[nodiscard]] bool SlotLinear(std::uint32_t slot) const noexcept {
    return slot_linear_[slot] != 0;
  }
  [[nodiscard]] std::uint32_t LinearSlots() const noexcept {
    return linear_slots_;
  }
  [[nodiscard]] std::uint32_t AttentionSlots() const noexcept {
    return num_slots() - linear_slots_;
  }
  /// Attention slots below `slot`: the ordinal of an attention slot's K/V
  /// and pooled-key regions, which are declared in ascending slot order.
  [[nodiscard]] std::uint32_t AttentionOrdinal(
      std::uint32_t slot) const noexcept;
  /// Whether the combine closing visit `visit` may produce the next visit's
  /// mixer norm and fuse into that mixer: the next visit is layer + 1 and
  /// the schedule puts no operator at this boundary. False after the last
  /// visit. The PLE layer's own boundary stays the walk's (its mixer reads
  /// the residual after the injection).
  [[nodiscard]] bool FusesNext(std::uint32_t visit) const noexcept {
    return fuse_next_[visit] != 0;
  }
  /// The visit of `layer` on pass 0, or size() when there is none.
  [[nodiscard]] std::uint32_t FirstVisit(std::uint32_t layer) const noexcept;

private:
  loop::LoopShape shape_;
  std::vector<loop::LoopVisit> visits_;
  std::vector<std::uint8_t> slot_linear_;  ///< [num_slots]
  std::vector<std::uint8_t> fuse_next_;    ///< [visits]
  std::uint32_t linear_slots_{0};
};

}  // namespace gufo::models::qwen4exp

#endif  // GUFO_FAMILIES_QWEN_QWEN4EXP_ENGINE_VISIT_SCHEDULE_HPP_

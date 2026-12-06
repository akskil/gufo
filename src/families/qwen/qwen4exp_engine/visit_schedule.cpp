#include "src/families/qwen/qwen4exp_engine/visit_schedule.hpp"

#include <algorithm>
#include <stdexcept>

namespace gufo::models::qwen4exp {

VisitSchedule VisitSchedule::Identity(const Config& c) {
  VisitSchedule s;
  s.shape_ = {c.num_layers, 0, 0, 1};
  s.visits_ = loop::LoopVisits(s.shape_);
  s.slot_linear_.resize(s.shape_.SlotCount());
  for (std::uint32_t slot = 0; slot < s.num_slots(); ++slot) {
    s.slot_linear_[slot] = c.IsLinearLayer(s.shape_.LayerOfSlot(slot)) ? 1 : 0;
    s.linear_slots_ += s.slot_linear_[slot];
  }
  s.fuse_next_.resize(s.visits_.size());
  for (std::size_t v = 0; v + 1 < s.visits_.size(); ++v)
    s.fuse_next_[v] = s.visits_[v + 1].layer == s.visits_[v].layer + 1 ? 1 : 0;
  // The PLE layer keeps one n-gram injection per token: one visit.
  if (c.ple_layer >= 0 &&
      std::ranges::count(s.visits_, static_cast<std::uint32_t>(c.ple_layer),
                         &loop::LoopVisit::layer) != 1)
    throw std::logic_error("the PLE layer must be visited once per token");
  return s;
}

std::uint32_t VisitSchedule::AttentionOrdinal(
    std::uint32_t slot) const noexcept {
  std::uint32_t ordinal = 0;
  for (std::uint32_t s = 0; s < slot && s < num_slots(); ++s)
    ordinal += slot_linear_[s] == 0 ? 1 : 0;
  return ordinal;
}

std::uint32_t VisitSchedule::FirstVisit(std::uint32_t layer) const noexcept {
  for (std::uint32_t v = 0; v < size(); ++v)
    if (visits_[v].layer == layer && visits_[v].pass == 0)
      return v;
  return size();
}

}  // namespace gufo::models::qwen4exp

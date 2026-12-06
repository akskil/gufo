#include "src/families/qwen/qwen4exp_engine/visit_schedule.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace gufo::models::qwen4exp {

void VisitSchedule::Finish(const Config& c) {
  slot_linear_.assign(shape_.SlotCount(), 0);
  linear_slots_ = 0;
  for (std::uint32_t slot = 0; slot < num_slots(); ++slot) {
    slot_linear_[slot] = c.IsLinearLayer(shape_.LayerOfSlot(slot)) ? 1 : 0;
    linear_slots_ += slot_linear_[slot];
  }
  ops_.resize(visits_.size(), 0);
  // A combine fuses into the next visit's mixer only when that visit is the
  // next layer and no loop operator reads or rewrites the residual between.
  fuse_next_.assign(visits_.size(), 0);
  for (std::size_t v = 0; v + 1 < visits_.size(); ++v)
    fuse_next_[v] = visits_[v + 1].layer == visits_[v].layer + 1 &&
                            (ops_[v] & kSaveCore) == 0 &&
                            (ops_[v + 1] & (kSaveAnchor | kEntry | kMixer)) == 0
                        ? 1
                        : 0;
  // The PLE layer keeps one n-gram injection per token: one visit.
  if (c.ple_layer >= 0 &&
      std::ranges::count(visits_, static_cast<std::uint32_t>(c.ple_layer),
                         &loop::LoopVisit::layer) != 1)
    throw std::logic_error("the PLE layer must be visited once per token");
}

VisitSchedule VisitSchedule::Identity(const Config& c) {
  VisitSchedule s;
  s.shape_ = {c.num_layers, 0, 0, 1};
  s.visits_ = loop::LoopVisits(s.shape_);
  s.Finish(c);
  return s;
}

VisitSchedule VisitSchedule::Looped(
    const Config& c, const loop::LoopShape& shape,
    std::span<const std::uint32_t> mixer_steps) {
  if (shape.passes < 2 || shape.num_layers != c.num_layers ||
      shape.core_start >= shape.core_end || shape.core_end > c.num_layers)
    throw std::invalid_argument(
        "looped walk needs at least two passes over a core range inside the "
        "trunk");
  if (c.ple_layer >= 0 &&
      static_cast<std::uint32_t>(c.ple_layer) >= shape.core_start &&
      static_cast<std::uint32_t>(c.ple_layer) < shape.core_end)
    throw std::invalid_argument("the PLE layer " + std::to_string(c.ple_layer) +
                                " lies inside the looped core range");
  for (const std::uint32_t step : mixer_steps)
    if (step >= shape.CoreLen())
      throw std::invalid_argument("cross-pass mixer step past the core");
  VisitSchedule s;
  s.shape_ = shape;
  s.visits_ = loop::LoopVisits(shape);
  s.ops_.assign(s.visits_.size(), 0);
  for (std::size_t v = 0; v < s.visits_.size(); ++v) {
    const loop::LoopVisit& visit = s.visits_[v];
    auto& ops = s.ops_[v];
    if (visit.pass == 0 && visit.layer == shape.core_start)
      ops |= kSaveAnchor;
    if (visit.pass > 0) {
      const auto step = static_cast<std::uint32_t>(visit.core_step);
      if (step == 0)
        ops |= kEntry;
      if (std::ranges::find(mixer_steps, step) != mixer_steps.end())
        ops |= kMixer;
    }
    if (visit.layer + 1 == shape.core_end)
      ops |= kSaveCore;
  }
  s.Finish(c);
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

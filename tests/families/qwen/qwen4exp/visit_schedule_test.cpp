#include "src/families/qwen/qwen4exp_engine/visit_schedule.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/continuation_layout.hpp"

namespace qfn = gufo::models::qwen4exp;

namespace {
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}

/// The fields the schedule and the continuation layout read, for one known
/// geometry.
qfn::Config ConfigOf(const qfn::Geometry& g, std::int32_t ple_layer) {
  qfn::Config c;
  c.num_layers = g.layers;
  c.full_attention_interval = 4;
  c.context_length = 262144;
  c.hidden_size = g.hidden;
  c.hc_count = 4;
  c.vocab_size = 248320;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = g.ssm_v_heads;
  c.ple_layer = ple_layer;
  c.ple_ngram_size = 3;
  c.ple_conv_kernel = 4;
  return c;
}

/// The identity walk: every layer once, in order, on its own slot, with the
/// slot kinds of Config::IsLinearLayer.
void CheckIdentity(const qfn::Config& c) {
  const auto s = qfn::VisitSchedule::Identity(c);
  Require(s.num_layers() == c.num_layers, "schedule layer count");
  Require(s.num_slots() == c.num_layers, "identity slot count");
  Require(s.size() == c.num_layers, "identity visit count");
  Require(s.shape().passes == 1, "identity takes one pass");
  for (std::uint32_t v = 0; v < s.size(); ++v) {
    const auto& visit = s[v];
    Require(visit.layer == v && visit.slot == v && visit.pass == 0 &&
                visit.core_step == -1,
            "identity visit is not its layer");
    Require(s.FusesNext(v) == (v + 1 < s.size()),
            "identity fuses every boundary but the last");
    Require(s.FirstVisit(v) == v, "first visit of a layer");
  }
  Require(s.FirstVisit(c.num_layers) == s.size(), "visit of a missing layer");
  std::uint32_t linear = 0;
  std::uint32_t attention = 0;
  for (std::uint32_t slot = 0; slot < s.num_slots(); ++slot) {
    Require(s.SlotLinear(slot) == c.IsLinearLayer(slot),
            "slot kind differs from Config::IsLinearLayer");
    if (s.SlotLinear(slot)) {
      ++linear;
    } else {
      Require(s.AttentionOrdinal(slot) == attention, "attention ordinal");
      ++attention;
    }
  }
  Require(s.LinearSlots() == linear && s.AttentionSlots() == attention,
          "slot kind counts");
  Require(attention == c.num_layers / c.full_attention_interval,
          "attention slots differ from the count formula");
}

/// The looped walk of a trunk with core [core_start, core_end) and `passes`
/// passes: visit order, slot mapping and kinds, the boundary operators and
/// the fusion decisions at the core entry, the wrap back to core_start and
/// the exit to core_end.
void CheckLooped(const qfn::Config& c, std::uint32_t core_start,
                 std::uint32_t core_end, std::uint32_t passes,
                 const std::vector<std::uint32_t>& mixers) {
  const gufo::loop::LoopShape shape{c.num_layers, core_start, core_end, passes};
  const auto s = qfn::VisitSchedule::Looped(c, shape, mixers);
  const std::uint32_t L = c.num_layers, C = core_end - core_start;
  Require(s.looped() && s.num_layers() == L, "looped schedule shape");
  Require(s.num_slots() == L + (passes - 1) * C, "looped slot count");
  Require(s.size() == s.num_slots(), "one visit per slot");
  // Expected order: [0, core_end) pass 0, the core per extra pass, the rest.
  std::vector<std::pair<std::uint32_t, std::uint32_t>> order;
  for (std::uint32_t il = 0; il < core_end; ++il)
    order.emplace_back(il, 0);
  for (std::uint32_t p = 1; p < passes; ++p)
    for (std::uint32_t il = core_start; il < core_end; ++il)
      order.emplace_back(il, p);
  for (std::uint32_t il = core_end; il < L; ++il)
    order.emplace_back(il, 0);
  Require(order.size() == s.size(), "looped visit count");
  std::vector<int> seen(s.num_slots(), 0);
  for (std::uint32_t v = 0; v < s.size(); ++v) {
    const auto& visit = s[v];
    const auto [layer, pass] = order[v];
    Require(visit.layer == layer && visit.pass == pass, "looped visit order");
    const std::uint32_t slot =
        pass == 0 ? layer : L + (pass - 1) * C + (layer - core_start);
    Require(visit.slot == slot, "looped slot mapping");
    Require(visit.core_step ==
                (pass == 0 ? -1 : static_cast<int>(layer - core_start)),
            "looped core step");
    Require(s.SlotLinear(slot) == c.IsLinearLayer(layer),
            "extra slot kind differs from its layer's");
    Require(s.shape().LayerOfSlot(slot) == layer, "layer of slot");
    ++seen[slot];
    const bool anchor = pass == 0 && layer == core_start;
    const bool entry = pass > 0 && layer == core_start;
    const bool mixer =
        pass > 0 && std::find(mixers.begin(), mixers.end(),
                              layer - core_start) != mixers.end();
    const bool core_out = layer + 1 == core_end;
    Require(s.SavesAnchorBefore(v) == anchor, "anchor boundary");
    Require(s.EntersBefore(v) == entry, "entry boundary");
    Require(s.MixesBefore(v) == mixer, "mixer boundary");
    Require(s.SavesCoreAfter(v) == core_out, "core output boundary");
    if (v + 1 < s.size()) {
      const auto& next = s[v + 1];
      const bool next_ops =
          (next.pass == 0 && next.layer == core_start) ||
          (next.pass > 0 && next.layer == core_start) ||
          (next.pass > 0 && std::find(mixers.begin(), mixers.end(),
                                      next.layer - core_start) != mixers.end());
      const bool fuse = next.layer == layer + 1 && !core_out && !next_ops;
      Require(s.FusesNext(v) == fuse, "looped fusion decision");
      // The wrap and the exit never fuse.
      if (core_out)
        Require(!s.FusesNext(v), "fused across the core output");
    } else {
      Require(!s.FusesNext(v), "last visit fuses");
    }
  }
  for (const int count : seen)
    Require(count == 1, "slot visited more or less than once");
  Require(s.FirstVisit(core_start) == core_start, "first visit of the core");
  Require(s.LinearSlots() + s.AttentionSlots() == s.num_slots(),
          "looped slot kind counts");
}

/// Ranges the looped walk refuses.
void CheckLoopedRefusals(const qfn::Config& c) {
  const auto refused = [&](gufo::loop::LoopShape shape) {
    try {
      (void)qfn::VisitSchedule::Looped(c, shape, {});
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  Require(refused({c.num_layers, 0, 4, 1}), "one pass accepted as looped");
  Require(refused({c.num_layers, 4, 4, 2}), "empty core accepted");
  Require(refused({c.num_layers, 8, c.num_layers + 1, 2}),
          "core past the trunk accepted");
  Require(refused({c.num_layers + 1, 4, 8, 2}), "another trunk accepted");
  if (c.ple_layer >= 0) {
    const auto ple = static_cast<std::uint32_t>(c.ple_layer);
    Require(refused({c.num_layers, ple, ple + 2, 2}),
            "PLE layer accepted inside the core");
  }
}

/// The continuation layout over an explicit identity schedule is the
/// default one, and a schedule of another trunk is refused.
void CheckLayout() {
  const auto c = ConfigOf(qfn::kFlashNextGeometry, 1);
  const auto s = qfn::VisitSchedule::Identity(c);
  for (const bool mtp : {false, true}) {
    const qfn::ContinuationLayout stock(c, mtp, 100000, 8);
    const qfn::ContinuationLayout walked(c, mtp, 100000, 8, 0, &s);
    Require(stock.Components().size() == (mtp ? 130 : 124),
            "stock component count changed");
    Require(walked.Components().size() == stock.Components().size(),
            "scheduled layout component count");
    for (std::size_t i = 0; i < stock.Components().size(); ++i) {
      const auto& a = stock.Components()[i];
      const auto& b = walked.Components()[i];
      Require(a.part == b.part && a.layer == b.layer &&
                  a.descriptor.id == b.descriptor.id &&
                  a.descriptor.row_bytes == b.descriptor.row_bytes &&
                  a.descriptor.state_bytes == b.descriptor.state_bytes,
              "scheduled layout differs from the stock one");
    }
  }
  const auto other =
      qfn::VisitSchedule::Identity(ConfigOf(qfn::kQwen4_35B_A3BGeometry, 1));
  bool rejected = false;
  try {
    const qfn::ContinuationLayout layout(c, false, 100000, 8, 0, &other);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  Require(rejected, "layout accepted another trunk's schedule");
}
}  // namespace

int main() {
  try {
    for (const auto& g : qfn::kKnownGeometries)
      for (const std::int32_t ple : {-1, 1})
        CheckIdentity(ConfigOf(g, ple));
    CheckLayout();
    for (const auto& g : qfn::kKnownGeometries) {
      const auto c = ConfigOf(g, 1);
      // Flash-Next's checkpoint core (a mixer at every step) and a sparse
      // mixer set (Qwen4's), at T = 2 and 3; then edge ranges: the core at
      // the trunk's end (no layers after it) and right after the PLE layer.
      std::vector<std::uint32_t> every(16), sparse{3, 7, 11, 15};
      for (std::uint32_t i = 0; i < 16; ++i)
        every[i] = i;
      for (const std::uint32_t passes : {2U, 3U}) {
        CheckLooped(c, 16, 32, passes, every);
        CheckLooped(c, 16, 32, passes, sparse);
        CheckLooped(c, c.num_layers - 4, c.num_layers, passes, {0, 2});
        CheckLooped(c, 2, 6, passes, {});
      }
      CheckLoopedRefusals(c);
    }
    std::cout << "visit schedule ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

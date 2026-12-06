#include "src/families/qwen/qwen4exp_engine/visit_schedule.hpp"

#include <cstdint>
#include <iostream>
#include <stdexcept>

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
    std::cout << "visit schedule ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

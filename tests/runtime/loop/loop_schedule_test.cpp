// Model-neutral looped-trunk helpers (src/runtime/loop): the visit schedule
// and slot mapping, the pass-table clamp and fold, low-rank delta folding and
// the row / column block reorders. Shapes are plain numbers, not a model.
#include "src/runtime/loop/loop_schedule.hpp"

#include <cstdint>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/loop/low_rank_delta.hpp"

namespace loop = gufo::loop;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

void CheckSchedule() {
  const loop::LoopShape stock{48};
  const auto identity = loop::LoopVisits(stock);
  Require(identity.size() == 48 && stock.SlotCount() == 48, "stock visits");
  for (std::uint32_t i = 0; i < 48; ++i)
    Require(identity[i].layer == i && identity[i].slot == i &&
                identity[i].pass == 0 && identity[i].core_step == -1,
            "stock walk is not the identity");
  // A core range with passes == 1 is still the identity.
  const auto one = loop::LoopVisits({48, 16, 32, 1});
  Require(one.size() == 48 && one[20].layer == 20 && one[20].slot == 20,
          "passes 1 with a core range");
  for (const std::uint32_t passes : {2U, 3U}) {
    const loop::LoopShape s{48, 16, 32, passes};
    const auto visits = loop::LoopVisits(s);
    Require(
        visits.size() == 32 + 16 * passes && s.VisitCount() == visits.size(),
        "visit count");
    std::set<std::uint32_t> slots;
    for (std::size_t i = 0; i < visits.size(); ++i) {
      const auto& v = visits[i];
      slots.insert(v.slot);
      Require(
          s.LayerOfSlot(v.slot) == v.layer && v.slot == s.Slot(v.layer, v.pass),
          "slot mapping");
      const bool extra = i >= 32 && i < 32 + 16 * (passes - 1);
      Require(extra == (v.pass > 0), "pass order");
      Require(v.core_step == (extra ? static_cast<int>(v.layer) - 16 : -1),
              "core step");
    }
    Require(
        slots.size() == visits.size() && *slots.rbegin() + 1 == s.SlotCount(),
        "slots are not a dense permutation");
    Require(visits[31].layer == 31 && visits[32].layer == 16 &&
                visits[32].slot == 48 && visits.back().layer == 47 &&
                s.Slot(31, 2) == 79,
            "visit order");
  }
  // Another geometry: 61 layers, core [3, 43), T = 4.
  const loop::LoopShape other{61, 3, 43, 4};
  const auto v = loop::LoopVisits(other);
  Require(v.size() == 61 + 3 * 40 && other.SlotCount() == v.size() &&
              v[43].layer == 3 && v[43].pass == 1 && v[43].slot == 61 &&
              v[43 + 3 * 40].layer == 43 && v[43 + 3 * 40].slot == 43 &&
              other.LayerOfSlot(61 + 2 * 40 + 39) == 42,
          "61-layer schedule");
  std::cout << "visit schedule: identity at T=1, 48 / 64 / 80 visits, dense "
               "slots, other geometries\n";
}

void CheckPassTables() {
  Require(loop::ClampPassRow(5, 7, std::nullopt) == 5 &&
              loop::ClampPassRow(9, 7, std::nullopt) == 6 &&
              loop::ClampPassRow(1, 7, 0) == 0 &&
              loop::ClampPassRow(2, 7, -3) == 0 &&
              loop::ClampPassRow(3, 7, 1) == 1 &&
              loop::ClampPassRow(1, 1, std::nullopt) == 0,
          "ClampPassRow");
  const std::vector<float> base{1.0F, 2.0F};
  const std::vector<float> pass{0.5F, 0.25F, 10.0F, 20.0F};
  const std::vector<float> rem{0.125F, 1e-8F, -3.0F, -4.0F};
  const auto f = loop::FoldPassRow(base, pass, rem, 1, 0);
  Require(
      f == std::vector<float>{(1.0F + 10.0F) + 0.125F, (2.0F + 20.0F) + 1e-8F},
      "FoldPassRow order");
  std::cout << "pass tables: clamp and float32 fold order\n";
}

void CheckLowRank() {
  loop::LowRankDelta d;
  d.rank = 2;
  d.in = 3;
  d.out = 2;
  d.a = {1, 0, 0, 0, 1, 0};  // picks x0, x1
  d.b = {1, 2, 3, 4};
  loop::FoldLowRankDelta(d, 4.0F, std::vector<float>{0.5F, 1.5F});
  // scale = 4 / 2 = 2; b[o][k] *= gate[k] * 2.
  Require(d.b == std::vector<float>{1, 6, 3, 12}, "fold");
  std::vector<float> y{10, 20};
  loop::ApplyLowRankDelta(d, std::vector<float>{1, 2, 99, 7}, y);
  Require(y == std::vector<float>{10 + 1 + 12, 20 + 3 + 24}, "apply");
  loop::LowRankDelta n = d;
  loop::FoldLowRankDelta(n, 0.0F, std::vector<float>{1, 1});
  Require(n.b == d.b, "alpha 0 keeps scale 1");

  // Rows 1..6 in blocks of 2 rows (3 columns): block i -> to[i].
  std::vector<float> m(7 * 3);
  for (std::size_t i = 0; i < m.size(); ++i)
    m[i] = static_cast<float>(i);
  const std::vector<std::uint32_t> to{2, 0, 1};
  auto rows = m;
  loop::PermuteRowBlocks(rows, 3, 1, 2, to);
  for (std::size_t r = 0; r < 7; ++r) {
    std::size_t src = r;
    if (r >= 1) {
      const std::size_t blk = (r - 1) / 2, off = (r - 1) % 2;
      const std::size_t from = blk == 2 ? 0 : blk == 0 ? 1 : 2;
      src = 1 + from * 2 + off;
    }
    for (std::size_t c = 0; c < 3; ++c)
      Require(rows[r * 3 + c] == m[src * 3 + c], "row blocks");
  }
  // Columns 1..6 of a 2 x 7 matrix in blocks of 2.
  std::vector<float> w(2 * 7);
  for (std::size_t i = 0; i < w.size(); ++i)
    w[i] = static_cast<float>(i);
  auto cols = w;
  loop::PermuteColumnBlocks(cols, 7, 1, 2, to);
  for (std::size_t r = 0; r < 2; ++r)
    for (std::size_t c = 0; c < 7; ++c) {
      std::size_t src = c;
      if (c >= 1) {
        const std::size_t blk = (c - 1) / 2, off = (c - 1) % 2;
        const std::size_t from = blk == 2 ? 0 : blk == 0 ? 1 : 2;
        src = 1 + from * 2 + off;
      }
      Require(cols[r * 7 + c] == w[r * 7 + src], "column blocks");
    }
  std::cout << "low-rank delta: fold, apply, row and column block reorders\n";
}

}  // namespace

int main() {
  try {
    CheckSchedule();
    CheckPassTables();
    CheckLowRank();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "loop schedule: all checks passed\n";
  return 0;
}

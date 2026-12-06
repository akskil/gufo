// The model-neutral FP32 loop operators (src/runtime/loop: grouped RMSNorm,
// gated-workspace entry and cross-pass mixer in both delta_rms_match
// variants, low-rank delta, LoopCD-Hidden and its reference choice)
// against the golden values of loop_ops_golden.py, an independent float64
// numpy port of the Python reference formulas. Inputs are rebuilt from the
// same LCG, exactly.
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/runtime/loop/gated_workspace.hpp"
#include "src/runtime/loop/loop_hidden.hpp"
#include "src/runtime/loop/low_rank_delta.hpp"
#include "tests/runtime/loop/loop_ops_golden.hpp"

namespace loop = gufo::loop;
namespace golden = loop::testing;

namespace {

constexpr float kEps = 1e-6F;

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::vector<float> Lcg(const golden::LoopInput& in) {
  std::uint32_t state = in.seed;
  std::vector<float> out(in.count);
  for (float& v : out) {
    state = state * 1664525U + 1013904223U;
    const double k = static_cast<double>((state >> 16) % 2048) - 1024.0;
    v = static_cast<float>(in.offset + in.scale * (k / 512.0));
  }
  return out;
}

std::map<std::string, std::vector<float>> Inputs() {
  std::map<std::string, std::vector<float>> out;
  for (const auto& in : golden::kLoopInputs)
    out[in.name] = Lcg(in);
  return out;
}

template<std::size_t N>
void Compare(std::span<const float> got, const std::array<double, N>& want,
             const std::string& what) {
  Require(got.size() == N, what + ": size");
  double worst = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    const double err = std::fabs(got[i] - want[i]) / (1.0 + std::fabs(want[i]));
    Require(std::isfinite(got[i]) && err <= 2e-6,
            what + ": element " + std::to_string(i) + " is " +
                std::to_string(got[i]) + ", want " + std::to_string(want[i]));
    worst = std::max(worst, err);
  }
  std::cout << what << ": max scaled error " << worst << '\n';
}

void CheckAll() {
  auto v = Inputs();
  const std::uint32_t streams = golden::kLoopStreams;
  const std::size_t n = streams * golden::kLoopWidth;
  const std::uint32_t rank = golden::kLoopRank;

  std::vector<float> out(n);
  loop::GroupedRmsNorm(v["x"], v["norm_w"], streams, kEps, out);
  Compare(out, golden::kGroupedNorm, "grouped RMSNorm");

  loop::WorkspaceEntry entry;
  entry.rank = rank;
  entry.norm_s = v["norm_s"];
  entry.norm_a = v["norm_a"];
  entry.entry_a = v["entry_a"];
  entry.entry_b = v["entry_b"];
  const loop::WorkspaceEntryGates gates{v["gs"], v["gm"]};
  loop::ApplyWorkspaceEntry(entry, gates, streams, kEps, v["anchor"],
                            v["m_prev"], out);
  Compare(out, golden::kWorkspaceEntry, "workspace entry");

  loop::CrossPassMixer mixer;
  mixer.rank = rank;
  mixer.norm = v["mix_norm"];
  mixer.mix_a = v["mix_a"];
  mixer.mix_b = v["mix_b"];
  const loop::CrossPassMixerGates mix_gates{v["mix_g"], v["mix_dk"]};
  loop::ApplyCrossPassMixer(mixer, mix_gates, streams, kEps, v["mix_x"],
                            v["m_prev"], out);
  Compare(out, golden::kCrossPassMixer, "cross-pass mixer");
  Require(!mixer.empty() && loop::CrossPassMixer{}.empty(), "mixer empty()");

  // Gate folds: gs always through tanh; gm, gamma and delta_kappa only
  // with delta_rms_match.
  const auto tanh_of = [](std::vector<float> x) {
    for (float& f : x)
      f = std::tanh(f);
    return x;
  };
  const auto plain = loop::FoldWorkspaceEntryGates(v["gs"], v["gm"], false);
  Require(plain.gs == tanh_of(v["gs"]) && plain.gm == v["gm"],
          "entry fold without delta_rms_match");
  const auto matched = loop::FoldWorkspaceEntryGates(v["gs"], v["gm"], true);
  Require(matched.gs == tanh_of(v["gs"]) && matched.gm == tanh_of(v["gm"]),
          "entry fold with delta_rms_match");
  const auto mix_plain =
      loop::FoldCrossPassMixerGates(v["mix_g"], v["mix_dk"], false);
  Require(mix_plain.g == v["mix_g"] && mix_plain.dk == v["mix_dk"],
          "mixer fold without delta_rms_match");
  const auto mix_matched =
      loop::FoldCrossPassMixerGates(v["mix_g"], v["mix_dk"], true);
  Require(mix_matched.g == tanh_of(v["mix_g"]) &&
              mix_matched.dk == tanh_of(v["mix_dk"]),
          "mixer fold with delta_rms_match");

  // delta_rms_match variant: folded gates, delta RMS-matched per stream.
  entry.delta_rms_match = true;
  loop::ApplyWorkspaceEntry(entry, matched, streams, kEps, v["anchor"],
                            v["m_prev"], out);
  Compare(out, golden::kWorkspaceEntryRms, "workspace entry, delta_rms_match");
  mixer.delta_rms_match = true;
  loop::ApplyCrossPassMixer(mixer, mix_matched, streams, kEps, v["mix_x"],
                            v["m_prev"], out);
  Compare(out, golden::kCrossPassMixerRms, "cross-pass mixer, delta_rms_match");
  // Zero gates are the identity in both operators and both variants.
  const std::vector<float> zeros(n, 0.0F);
  for (const bool rms : {false, true}) {
    entry.delta_rms_match = rms;
    mixer.delta_rms_match = rms;
    const auto zg = loop::FoldWorkspaceEntryGates(zeros, zeros, rms);
    loop::ApplyWorkspaceEntry(entry, zg, streams, kEps, v["anchor"],
                              v["m_prev"], out);
    Require(out == v["anchor"], "zero-gate entry is not the anchor");
    const auto zm = loop::FoldCrossPassMixerGates(zeros, zeros, rms);
    loop::ApplyCrossPassMixer(mixer, zm, streams, kEps, v["mix_x"], v["m_prev"],
                              out);
    Require(out == v["mix_x"], "zero-gate mixer is not the identity");
  }

  // LoopCD reference choice.
  loop::LoopCdSettings ref_cd;
  const std::vector<float> first(n, 1.0F), previous(n, 2.0F);
  Require(
      loop::LoopCdReference(ref_cd, first, previous).data() == previous.data(),
      "default LoopCD reference is not the previous pass");
  ref_cd.reference = loop::LoopCdSettings::Reference::kFirst;
  Require(loop::LoopCdReference(ref_cd, first, previous).data() == first.data(),
          "LoopCD reference \"first\" not honoured");

  loop::LowRankDelta lora;
  lora.rank = rank;
  lora.in = golden::kLoopLoraIn;
  lora.out = golden::kLoopLoraOut;
  lora.a = v["lora_a"];
  lora.b = v["lora_b"];
  std::vector<float> y = v["lora_y"];
  loop::ApplyLowRankDelta(lora, v["lora_x"], y);
  Compare(y, golden::kLoraAdd, "LoRA add");
  // An empty LoRA leaves y alone.
  std::vector<float> same = v["lora_y"];
  loop::ApplyLowRankDelta(loop::LowRankDelta{}, v["lora_x"], same);
  Require(same == v["lora_y"], "empty LoRA changed its output");

  const std::array<std::span<const double>, 4> cd_golden{
      golden::kLoopCd0, golden::kLoopCd1, golden::kLoopCd2, golden::kLoopCd3};
  for (std::size_t i = 0; i < golden::kLoopCdCases.size(); ++i) {
    const auto& c = golden::kLoopCdCases[i];
    loop::LoopCdSettings cd;
    cd.omega = c.omega;
    cd.rms_match = c.rms_match;
    cd.outlier_thresh = c.outlier_thresh;
    std::vector<float> h = v["m_prev"];
    Require(loop::LoopCdHidden(cd, h, v["cd_ref"], true, kEps),
            "LoopCD did not apply");
    std::array<double, 32> want{};
    std::copy(cd_golden[i].begin(), cd_golden[i].end(), want.begin());
    Compare(h, want, "LoopCD-Hidden case " + std::to_string(i));

    // Untouched: omega 0, token outside thinking, loop_cd_thinking off.
    for (int off = 0; off < 3; ++off) {
      auto quiet = cd;
      bool thinking = true;
      if (off == 0)
        quiet.omega = 0.0F;
      else if (off == 1)
        thinking = false;
      else
        quiet.thinking = false;
      std::vector<float> u = v["m_prev"];
      Require(!loop::LoopCdHidden(quiet, u, v["cd_ref"], thinking, kEps) &&
                  u == v["m_prev"],
              "LoopCD changed a state it must leave untouched");
    }
  }
}

}  // namespace

int main() {
  try {
    CheckAll();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "loop ops: all golden checks passed\n";
  return 0;
}

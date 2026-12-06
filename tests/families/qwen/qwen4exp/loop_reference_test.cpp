// The looped CPU reference (ReferenceModel with a LoopAdapter) on a small
// synthetic model and checkpoints written by loop_fixture.hpp:
//  (a) gates and every LoRA B zero: T = 2 and 3 reproduce the stock logits
//      and final residual bit for bit, and every extra-pass state slot equals
//      its pass-0 slot (each pass restarts from the anchor with a state that
//      saw the same inputs);
//  (b) a random adapter changes the logits, deterministically, also after
//      Reset;
//  (c) every extra pass keeps its own state;
//  (d) LoopCD-Hidden changes the output only for thinking tokens;
//  (e) the same on a Qwen4-35B-A3B-shaped model and adapter (value-head
//      ratio 2, mixers at the attention steps only, zero LoRAs,
//      delta_rms_match, 7-row tables, T_max 3, LoopCD reference "first"):
//      zeroed it is bit-identical to stock at T = 2 and 3; with live gates
//      it changes the output, keeps its own state per pass, and LoopCD
//      "first" and "prev" agree at T = 2 and differ at T = 3.
// Links the model oracle library, so it stays out of the hosted `check-pr`.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_model/loop_adapter.hpp"
#include "src/families/qwen/qwen4exp_model/reference.hpp"
#include "tests/families/qwen/qwen4exp/loop_fixture.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace fx = qfn::testing;
using Storage = qfn::ReferenceModel::Storage;

namespace {

constexpr std::uint32_t kTokens = 20;  // past the 2-block sparse budget

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

bool Same(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

/// Logits then final residual of every token, back to back.
std::vector<float> Run(qfn::ReferenceModel& model, const qfn::Config& c) {
  std::vector<float> out, logits(c.vocab_size), hc(c.HcDim());
  std::string error;
  for (std::uint32_t i = 0; i < kTokens; ++i) {
    const auto token = static_cast<std::int32_t>((i * 7 + 3) % c.vocab_size);
    Require(model.Step(token, logits, hc, &error), "step: " + error);
    for (const float v : logits)
      Require(std::isfinite(v), "non-finite logit");
    out.insert(out.end(), logits.begin(), logits.end());
    out.insert(out.end(), hc.begin(), hc.end());
  }
  return out;
}

qfn::LoopAdapter Load(const fx::LoopTempDir& dir, const qfn::Config& c,
                      const fx::LoopAdapterSpec& spec, std::uint32_t passes,
                      std::optional<float> omega = {},
                      const std::string& json = {}) {
  const auto path =
      fx::WriteLoopAdapter(dir.path(), "ckpt" + std::to_string(spec.seed),
                           fx::LoopAdapterTensors(c, spec),
                           json.empty() ? fx::LoopAdapterJson(spec) : json);
  std::string error;
  auto a = qfn::LoadLoopAdapter(path, c, {passes, omega}, &error);
  Require(a.has_value(), "load: " + error);
  return std::move(*a);
}

double MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double worst = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    worst = std::max(worst, std::fabs(double{a[i]} - b[i]));
  return worst;
}

void CheckAll() {
  const auto c = fx::LoopTinyConfig();
  const fx::LoopTinyModel tiny(c);
  const auto& w = tiny.weights();
  fx::LoopTempDir dir("qwen4exp-loop-reference");

  qfn::ReferenceModel stock_model(w, nullptr, kTokens);
  Require(stock_model.Shape().SlotCount() == c.num_layers, "stock slots");
  const auto stock = Run(stock_model, c);
  qfn::ReferenceModel stock_decode(w, nullptr, kTokens, Storage::kDecode);
  const auto stock_q = Run(stock_decode, c);

  for (const std::uint32_t passes : {2U, 3U}) {
    // (a) Zero adapter: bit-identical to stock, slots equal pass 0's.
    fx::LoopAdapterSpec zero;
    zero.zero = true;
    const auto za = Load(dir, c, zero, passes);
    qfn::ReferenceModel looped(w, nullptr, kTokens, Storage::kFloat32, &za);
    Require(looped.Shape().SlotCount() == c.num_layers + (passes - 1) * 4,
            "looped slots");
    Require(Same(Run(looped, c), stock),
            "zero adapter T=" + std::to_string(passes) + " differs from stock");
    for (std::uint32_t il = za.shape.core_start; il < za.shape.core_end; ++il)
      for (std::uint32_t p = 1; p < passes; ++p)
        Require(
            Same(looped.SlotState(za.shape.Slot(il, p)), looped.SlotState(il)),
            "zero adapter state of layer " + std::to_string(il) + " pass " +
                std::to_string(p) + " differs from pass 0");
    qfn::ReferenceModel looped_q(w, nullptr, kTokens, Storage::kDecode, &za);
    Require(Same(Run(looped_q, c), stock_q),
            "zero adapter differs from stock under decode storage");
    std::cout
        << "T=" << passes << " zero adapter: " << kTokens
        << " tokens of logits and residual bit-identical to stock "
           "(float32 and decode storage); extra-pass slots equal pass 0\n";

    // (b) Random adapter: different, deterministic, Reset-clean.
    fx::LoopAdapterSpec spec;
    spec.seed = 5;
    const auto ra = Load(dir, c, spec, passes);
    qfn::ReferenceModel first(w, nullptr, kTokens, Storage::kFloat32, &ra);
    const auto out = Run(first, c);
    const double diff = MaxDiff(out, stock);
    Require(diff > 1e-3, "random adapter left the output unchanged");
    qfn::ReferenceModel second(w, nullptr, kTokens, Storage::kFloat32, &ra);
    Require(Same(Run(second, c), out), "looped reference not deterministic");

    // (c) Own state per pass.
    for (const std::uint32_t il : {2U, 3U, 5U}) {
      const auto s0 = first.SlotState(il);
      Require(std::any_of(s0.begin(), s0.end(), [](float v) { return v != 0; }),
              "pass-0 state is empty");
      for (std::uint32_t p = 1; p < passes; ++p) {
        const auto sp = first.SlotState(ra.shape.Slot(il, p));
        Require(sp.size() == s0.size() && !Same(sp, s0),
                "layer " + std::to_string(il) + " pass " + std::to_string(p) +
                    " shares the pass-0 state");
        if (p > 1)
          Require(!Same(sp, first.SlotState(ra.shape.Slot(il, p - 1))),
                  "passes 1 and 2 share a state");
      }
    }
    first.Reset();
    for (std::uint32_t slot = 0; slot < first.Shape().SlotCount(); ++slot) {
      const auto s = first.SlotState(slot);
      Require(std::all_of(s.begin(), s.end(), [](float v) { return v == 0; }),
              "Reset left slot " + std::to_string(slot) + " dirty");
    }
    Require(first.Position() == 0 && Same(Run(first, c), out),
            "Reset did not restore the initial state");
    std::cout << "T=" << passes << " random adapter: max |change| " << diff
              << ", deterministic, own state per pass, Reset clears all "
              << first.Shape().SlotCount() << " slots\n";

    // (d) LoopCD-Hidden: thinking tokens only.
    const auto cd = Load(dir, c, spec, passes, 0.5F);
    qfn::ReferenceModel with_cd(w, nullptr, kTokens, Storage::kFloat32, &cd);
    Require(MaxDiff(Run(with_cd, c), out) > 1e-4, "LoopCD changed nothing");
    qfn::ReferenceModel direct(w, nullptr, kTokens, Storage::kFloat32, &cd);
    direct.SetLoopThinking(false);
    Require(Same(Run(direct, c), out),
            "LoopCD touched tokens outside a thinking span");
    std::cout << "T=" << passes
              << " LoopCD omega 0.5: changes thinking tokens only\n";
  }
}

void CheckQwen4() {
  const auto c = fx::LoopTinyQwen4Config();
  const fx::LoopTinyModel tiny(c, 11);
  const auto& w = tiny.weights();
  fx::LoopTempDir dir("qwen4exp-loop-reference-qwen4");
  qfn::ReferenceModel stock_model(w, nullptr, kTokens);
  const auto stock = Run(stock_model, c);

  for (const std::uint32_t passes : {2U, 3U}) {
    // Zeroed: gates and LoRA B zero, every Qwen4 option on.
    auto zero = fx::LoopQwen4Spec(c);
    zero.zero = true;
    const auto za = Load(dir, c, zero, passes);
    Require(
        za.delta_rms_match && za.mixer_steps.size() == 2 &&
            za.lora_hooks == 0 &&
            za.cd.reference == gufo::loop::LoopCdSettings::Reference::kFirst,
        "Qwen4 zero adapter options");
    qfn::ReferenceModel looped(w, nullptr, kTokens, Storage::kFloat32, &za);
    Require(looped.Shape().SlotCount() == 12 + (passes - 1) * 8,
            "Qwen4 looped slots");
    Require(Same(Run(looped, c), stock),
            "Qwen4 zero adapter T=" + std::to_string(passes) +
                " differs from stock");
    for (std::uint32_t il = za.shape.core_start; il < za.shape.core_end; ++il)
      for (std::uint32_t p = 1; p < passes; ++p)
        Require(
            Same(looped.SlotState(za.shape.Slot(il, p)), looped.SlotState(il)),
            "Qwen4 zero adapter state of layer " + std::to_string(il));
    std::cout << "Qwen4-shaped T=" << passes
              << " zero adapter: bit-identical to stock, extra-pass slots "
                 "equal pass 0\n";

    // Live gates, zero LoRAs.
    auto spec = fx::LoopQwen4Spec(c);
    spec.seed = 9;
    const auto ra = Load(dir, c, spec, passes);
    qfn::ReferenceModel first(w, nullptr, kTokens, Storage::kFloat32, &ra);
    const auto out = Run(first, c);
    const double diff = MaxDiff(out, stock);
    Require(diff > 1e-3, "Qwen4 adapter left the output unchanged");
    qfn::ReferenceModel again(w, nullptr, kTokens, Storage::kFloat32, &ra);
    Require(Same(Run(again, c), out),
            "Qwen4 looped reference not deterministic");
    for (const std::uint32_t il : {2U, 3U, 9U})
      for (std::uint32_t p = 1; p < passes; ++p)
        Require(
            !Same(first.SlotState(ra.shape.Slot(il, p)), first.SlotState(il)),
            "Qwen4 layer " + std::to_string(il) + " shares pass-0 state");

    // LoopCD: reference "first" (m0) against "prev" (m_penult).
    const auto cd_first = Load(dir, c, spec, passes, 0.5F);
    std::string json = fx::LoopAdapterJson(spec);
    const std::string ref_first = "\"loop_cd_ref\": \"first\"";
    json.replace(json.find(ref_first), ref_first.size(),
                 "\"loop_cd_ref\": \"prev\"");
    const auto cd_prev = Load(dir, c, spec, passes, 0.5F, json);
    Require(cd_prev.cd.reference ==
                gufo::loop::LoopCdSettings::Reference::kPrevious,
            "prev reference not loaded");
    qfn::ReferenceModel mf(w, nullptr, kTokens, Storage::kFloat32, &cd_first);
    qfn::ReferenceModel mp(w, nullptr, kTokens, Storage::kFloat32, &cd_prev);
    const auto of = Run(mf, c), op = Run(mp, c);
    Require(MaxDiff(of, out) > 1e-4, "Qwen4 LoopCD changed nothing");
    if (passes == 2)
      Require(Same(of, op), "LoopCD first and prev differ at T=2");
    else
      Require(MaxDiff(of, op) > 1e-5, "LoopCD first and prev agree at T=3");
    std::cout << "Qwen4-shaped T=" << passes << " live gates: max |change| "
              << diff << ", own state per pass, LoopCD first vs prev "
              << (passes == 2 ? "equal" : "different") << "\n";
  }
}

}  // namespace

int main() {
  try {
    CheckAll();
    CheckQwen4();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "looped reference: all checks passed\n";
  return 0;
}

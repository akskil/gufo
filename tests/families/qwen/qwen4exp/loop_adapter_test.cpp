// Loader of the looped-core adapter (loop_adapter.hpp) on synthetic
// checkpoints written here, in a Flash-Next-shaped and a Qwen4-35B-A3B-shaped
// geometry: gate folding for T = 2 and 3 (plain and delta_rms_match), the
// T_max slot clamp and table rows, the GDN value-head permutation (ratio 3
// and 2), sparse mixers, zero-LoRA dropping, nested loop_config, strict key
// and tensor checks and every rejection (the neutral schedule and fold
// helpers are tested in tests/runtime/loop/). A full-size synthetic adapter
// with exactly the tensor names and shapes of the real Qwen4 checkpoint's
// header (loop_qwen4_header.hpp) loads against the production Qwen4 Config.
//
// --real FILE loads a real Looped-Qwen3.8-Flash-Next checkpoint against the
// production geometry and prints its summary (manual). --real-env loads the
// real Looped-Qwen4-35B-A3B checkpoint named by QWEN4_35B_A3B_LOOP_ADAPTER
// and checks what it must contain; it exits 77 (skipped) when the variable
// is unset (CTest qwen4exp.loop_adapter_qwen4_real).
#include "src/families/qwen/qwen4exp_model/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <gufo/ext/sha256.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "tests/families/qwen/qwen4exp/loop_fixture.hpp"
#include "tests/families/qwen/qwen4exp/loop_qwen4_header.hpp"

namespace qfn = gufo::models::qwen4exp;
namespace fx = qfn::testing;

namespace {

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

std::string Replace(std::string text, const std::string& from,
                    const std::string& to) {
  const auto at = text.find(from);
  Require(at != std::string::npos, "fixture text lacks " + from);
  return text.replace(at, from.size(), to);
}

struct Case {
  fx::LoopTempDir dir{"qwen4exp-loop-adapter"};
  qfn::Config config = fx::LoopTinyConfig();
  fx::LoopAdapterSpec spec;
  fx::LoopTensors tensors;
  std::string json;

  Case() { Reset(); }
  Case(const qfn::Config& c, const fx::LoopAdapterSpec& s)
      : config(c), spec(s) {
    Reset();
  }
  void Reset() {
    tensors = fx::LoopAdapterTensors(config, spec);
    json = fx::LoopAdapterJson(spec);
  }
  std::filesystem::path Write(const std::string& name = "ckpt") const {
    return fx::WriteLoopAdapter(dir.path(), name, tensors, json);
  }
  qfn::LoopAdapter Load(std::uint32_t passes,
                        std::optional<float> omega = {}) const {
    std::string error;
    auto a = qfn::LoadLoopAdapter(Write(), config, {passes, omega}, &error);
    Require(a.has_value(), "load failed: " + error);
    Require(error.empty(), "load succeeded with an error message");
    return std::move(*a);
  }
  std::string Error(std::uint32_t passes = 2,
                    std::optional<float> omega = {}) const {
    std::string error;
    auto a = qfn::LoadLoopAdapter(Write(), config, {passes, omega}, &error);
    Require(!a.has_value(), "load succeeded, expected a rejection");
    Require(!error.empty(), "rejection without a message");
    return error;
  }
  const std::vector<float>& T(const std::string& name) const {
    return tensors.at(name).data;
  }
};

void RequireError(const std::string& error, std::string_view part) {
  Require(error.find(part) != std::string::npos,
          "error \"" + error + "\" lacks \"" + std::string(part) + "\"");
  std::cout << "  rejected: " << error << '\n';
}

/// Expected folded gate base + pass[pi] + rem[ri], float order of the plugin.
std::vector<float> Folded(const Case& k, const std::string& base,
                          const std::string& pass, const std::string& rem,
                          std::uint32_t pi, std::uint32_t ri) {
  const auto& b = k.T(base);
  std::vector<float> out(b.size());
  for (std::size_t i = 0; i < b.size(); ++i)
    out[i] =
        (b[i] + k.T(pass)[pi * b.size() + i]) + k.T(rem)[ri * b.size() + i];
  return out;
}

/// gate * (alpha / rank) per rank column of a core LoRA.
std::vector<float> LoraGate(const Case& k, const std::string& key,
                            std::uint32_t pi, std::uint32_t ri) {
  const std::uint32_t r = k.spec.lora_rank;
  const float scale = k.spec.lora_alpha / static_cast<float>(r);
  std::vector<float> g(r);
  for (std::uint32_t j = 0; j < r; ++j)
    g[j] = ((1.0F + k.T(key + ".pass_delta")[pi * r + j]) +
            k.T(key + ".rem_delta")[ri * r + j]) *
           scale;
  return g;
}

void CheckFolding() {
  Case k;
  const std::string we = "workspace_entry.";
  for (const std::uint32_t passes : {2U, 3U}) {
    const auto a = k.Load(passes);
    Require(a.shape.passes == passes && a.shape.core_start == 2 &&
                a.shape.core_end == 6 && a.coda_layers == 2,
            "shape");
    Require(!a.max_slot.has_value(), "t_max null set a clamp");
    // Hooks: 3 GDN layers x 9 + 1 attention layer x 8 per extra pass, coda
    // one GDN (9) and one attention layer (8).
    const std::uint32_t hooks = (passes - 1) * 35 + 17;
    Require(a.lora_hooks == hooks,
            "hook count " + std::to_string(a.lora_hooks));
    Require(a.sha256 == gufo::crypto::Sha256FileHex(k.Write()) &&
                a.sha256.size() == 64,
            "sha256");
    Require(
        a.summary.find("T=" + std::to_string(passes)) != std::string::npos &&
            a.summary.find(std::to_string(hooks) + " LoRA hooks") !=
                std::string::npos,
        "summary: " + a.summary);
    std::cout << a.summary << '\n';
    Require(a.entry.passes.size() == passes - 1 && a.mixers.size() == 4 &&
                a.core_loras.size() == (passes - 1) * 4,
            "table sizes");
    for (std::uint32_t p = 1; p < passes; ++p) {
      const std::uint32_t pi = p - 1, ri = passes - 1 - p;
      auto gs = Folded(k, we + "g_state_base", we + "g_state_pass",
                       we + "g_state_rem", pi, ri);
      for (float& v : gs)
        v = std::tanh(v);
      Require(a.entry.passes[p - 1].gs == gs, "entry gs fold");
      Require(a.entry.passes[p - 1].gm == Folded(k, we + "g_mix_base",
                                                 we + "g_mix_pass",
                                                 we + "g_mix_rem", pi, ri),
              "entry gm fold");
      for (const std::uint32_t step : {0U, 3U}) {
        const std::string m = "core_steps." + std::to_string(step) + ".mixer.";
        Require(a.mixers[step].passes[p - 1].g ==
                        Folded(k, m + "gamma", m + "gamma_pass",
                               m + "gamma_rem", pi, ri) &&
                    a.mixers[step].passes[p - 1].dk ==
                        Folded(k, m + "delta_kappa", m + "dkappa_pass",
                               m + "dkappa_rem", pi, ri),
                "mixer fold");
        Require(a.mixers[step].norm == k.T(m + "norm.weight") &&
                    a.mixers[step].mix_a == k.T(m + "mix_a") &&
                    a.mixers[step].mix_b == k.T(m + "mix_b"),
                "mixer weights");
      }
      // Unpermuted targets: router (GDN step 0) and attention q (step 1).
      for (const auto& [step, name, target] :
           {std::tuple{0U, "mlp.gate", qfn::LoopTarget::kRouter},
            std::tuple{1U, "self_attn.q_proj", qfn::LoopTarget::kAttnQ},
            std::tuple{3U, "mlp.shared_expert.down_proj",
                       qfn::LoopTarget::kSharedDown}}) {
        const std::string key =
            "core_steps." + std::to_string(step) + ".layer." + name;
        const auto g = LoraGate(k, key, pi, ri);
        const gufo::loop::LowRankDelta* l = a.Core(p, step).Find(target);
        Require(l != nullptr && l->a == k.T(key + ".lora_a"), "LoRA A " + key);
        const auto& b = k.T(key + ".lora_b");
        for (std::size_t i = 0; i < b.size(); ++i)
          Require(l->b[i] == b[i] * g[i % l->rank], "LoRA B fold " + key);
      }
    }
    // Coda: gate 1, scale alpha / rank only; attention layer 7 has no GDN.
    const std::string key = "coda.1.self_attn.o_proj";
    const gufo::loop::LowRankDelta* l =
        a.Coda(7)->Find(qfn::LoopTarget::kAttnO);
    Require(l != nullptr &&
                a.Coda(7)->Find(qfn::LoopTarget::kGdnQkv) == nullptr &&
                a.Coda(5) == nullptr && a.Coda(8) == nullptr,
            "coda lookup");
    for (std::size_t i = 0; i < l->b.size(); ++i)
      Require(l->b[i] == k.T(key + ".lora_b")[i] * 2.0F, "coda fold");
    Require(a.Core(1, 1).Find(qfn::LoopTarget::kGdnZ) == nullptr &&
                a.Core(1, 1).Count() == 8 && a.Core(1, 0).Count() == 9,
            "per-kind LoRA sets");
  }
  std::cout << "folding T=2/T=3: entry, mixer, core and coda LoRAs exact\n";
}

void CheckClamp() {
  const std::string we = "workspace_entry.";
  Case k;
  // t_max null: T = 3, pass 2 uses pass slot 1 and remaining slot 0.
  const auto free = k.Load(3);
  Require(
      free.entry.passes[1].gm == Folded(k, we + "g_mix_base", we + "g_mix_pass",
                                        we + "g_mix_rem", 1, 0),
      "unclamped pass 2");
  Require(
      free.entry.passes[0].gm == Folded(k, we + "g_mix_base", we + "g_mix_pass",
                                        we + "g_mix_rem", 0, 1),
      "unclamped pass 1");
  // t_max 2: max_slot 0, every index clamps to 0.
  k.spec.t_max = "2";
  k.Reset();
  const auto clamped = k.Load(3);
  Require(clamped.max_slot == 0, "t_max 2 clamp");
  const auto zero =
      Folded(k, we + "g_mix_base", we + "g_mix_pass", we + "g_mix_rem", 0, 0);
  Require(clamped.entry.passes[0].gm == zero &&
              clamped.entry.passes[1].gm == zero &&
              zero != free.entry.passes[1].gm,
          "clamped passes");
  const std::string key = "core_steps.2.layer.mlp.gate";
  const auto g = LoraGate(k, key, 0, 0);
  const auto* l = clamped.Core(2, 2).Find(qfn::LoopTarget::kRouter);
  for (std::size_t i = 0; i < l->b.size(); ++i)
    Require(l->b[i] == k.T(key + ".lora_b")[i] * g[i % l->rank],
            "clamped LoRA gate");
  // t_max 3: max_slot 1, the same as no clamp at T = 3.
  k.spec.t_max = "3";
  k.Reset();
  Require(k.Load(3).entry.passes[1].gm == Folded(k, we + "g_mix_base",
                                                 we + "g_mix_pass",
                                                 we + "g_mix_rem", 1, 0),
          "t_max 3");
  // A one-row table serves T = 2 (row 0) but has no row 1 for T = 3,
  // unless t_max 2 clamps every index to row 0.
  k.spec.t_max = "null";
  k.spec.slots = 1;
  k.Reset();
  Require(k.Load(2).entry.passes[0].gm == Folded(k, we + "g_mix_base",
                                                 we + "g_mix_pass",
                                                 we + "g_mix_rem", 0, 0),
          "one-row table at T=2");
  RequireError(k.Error(3), "g_state_pass has 1 rows; 3 passes need row 1");
  k.json = Replace(k.json, "\"t_max\": null", "\"t_max\": 2");
  Require(k.Load(3).entry.passes[1].gm == Folded(k, we + "g_mix_base",
                                                 we + "g_mix_pass",
                                                 we + "g_mix_rem", 0, 0),
          "one-row table clamped by t_max 2");
  // A short LoRA table alone is refused too.
  k.spec.slots = 7;
  k.Reset();
  auto& pd = k.tensors["core_steps.2.layer.mlp.gate.pass_delta"];
  auto& rd = k.tensors["core_steps.2.layer.mlp.gate.rem_delta"];
  pd.shape[0] = rd.shape[0] = 1;
  pd.data.resize(k.spec.lora_rank);
  rd.data.resize(k.spec.lora_rank);
  RequireError(k.Error(3), "mlp.gate.pass_delta has 1 rows");
  std::cout << "slot clamp: t_max null / 2 / 3 exact, missing rows refused\n";
}

void CheckPermutation(const qfn::Config& config,
                      const fx::LoopAdapterSpec& spec) {
  Case k(config, spec);
  const auto& c = k.config;
  const std::uint32_t hk = c.ssm_num_k_heads, hv = c.ssm_num_v_heads;
  const std::uint32_t r = hv / hk, d = c.ssm_head_dim;
  // From the GGUF side: slot t = q * HK + j holds HF head j * R + q.
  std::vector<std::uint32_t> hf_of(hv);
  for (std::uint32_t t = 0; t < hv; ++t)
    hf_of[t] = (t % hk) * r + t / hk;
  for (std::uint32_t v = 0; v < hv; ++v) {
    const std::uint32_t t = qfn::LoopGgufValueHead(v, hk, hv);
    Require(hf_of[t] == v, "value-head map is not the GGUF tiling");
    Require(t % hk == v / r, "permuted head pairs with another key head");
  }
  const auto a = k.Load(2);
  // `gate(name)`: the folded gate * alpha/rank per rank column of a target.
  const auto check =
      [&](const std::string& prefix, const qfn::LoopLayerLoras& loras,
          const std::function<std::vector<float>(const std::string&)>& gate) {
        const std::uint32_t rank = k.spec.lora_rank;
        // B rows: [first, first + hv * per) in head blocks of `per` rows.
        const auto rows = [&](qfn::LoopTarget target, const char* name,
                              std::uint32_t first, std::uint32_t per) {
          const auto g = gate(name);
          const auto& b = k.T(prefix + name + ".lora_b");
          const auto& got = loras.Find(target)->b;
          for (std::size_t row = 0; row < got.size() / rank; ++row) {
            std::size_t src = row;
            if (row >= first && row < first + std::size_t{hv} * per) {
              const std::size_t t = (row - first) / per,
                                j = (row - first) % per;
              src = first + hf_of[t] * per + j;
            }
            for (std::uint32_t q = 0; q < rank; ++q)
              Require(got[row * rank + q] == b[src * rank + q] * g[q],
                      prefix + name + " row " + std::to_string(row));
          }
        };
        rows(qfn::LoopTarget::kGdnQkv, "linear_attn.in_proj_qkv",
             2 * c.SsmKeyDim(), d);
        rows(qfn::LoopTarget::kGdnZ, "linear_attn.in_proj_z", 0, d);
        rows(qfn::LoopTarget::kGdnA, "linear_attn.in_proj_a", 0, 1);
        rows(qfn::LoopTarget::kGdnB, "linear_attn.in_proj_b", 0, 1);
        // out_proj: A's input columns move, B only folds.
        const auto& src = k.T(prefix + "linear_attn.out_proj.lora_a");
        const auto* out = loras.Find(qfn::LoopTarget::kGdnOut);
        for (std::uint32_t q = 0; q < rank; ++q)
          for (std::uint32_t col = 0; col < c.SsmValueDim(); ++col)
            Require(out->a[q * c.SsmValueDim() + col] ==
                        src[q * c.SsmValueDim() + hf_of[col / d] * d + col % d],
                    "out_proj A column " + std::to_string(col));
        const auto& ob = k.T(prefix + "linear_attn.out_proj.lora_b");
        const auto g = gate("linear_attn.out_proj");
        for (std::size_t i = 0; i < ob.size(); ++i)
          Require(out->b[i] == ob[i] * g[i % rank], "out_proj B");
      };
  const std::string core = "core_steps.0.layer.";
  check(core, a.Core(1, 0), [&](const std::string& name) {
    return LoraGate(k, core + name, 0, 0);
  });
  check("coda.0.", *a.Coda(k.spec.core_end), [&](const std::string&) {
    return std::vector<float>(k.spec.lora_rank, 2.0F);
  });
  std::cout << "value-head permutation (" << hk << " key / " << hv
            << " value heads): exact\n";
}

void CheckNestedConfig() {
  Case k;
  // Root keys are not settings; only loop_config is read.
  k.json = Replace(k.json, "\"version\": 3,",
                   "\"version\": 3, \"core_start\": 0, \"core_end\": 8, "
                   "\"mode\": \"residual_refine\", \"t_max\": 2,");
  const auto a = k.Load(3);
  Require(a.shape.core_start == 2 && a.shape.core_end == 6 &&
              !a.max_slot.has_value(),
          "root keys leaked into the settings");
  // "T_max" at the root does count, as in the plugin.
  k.json = Replace(k.json, "\"version\": 3,", "\"version\": 3, \"T_max\": 2,");
  Require(k.Load(3).max_slot == 0, "root T_max ignored");
  // Settings only at the root are rejected.
  k.Reset();
  k.json =
      "{\"version\": 3, \"arch\": \"qwen4_exp\", \"core_start\": 2, "
      "\"core_end\": 6, \"mode\": \"gated_workspace\"}";
  RequireError(k.Error(), "loop_config");
  std::cout << "settings read from the nested loop_config\n";
}

void CheckOmega() {
  Case k;
  Require(k.Load(3).cd.omega == 0.0F, "JSON omega");
  Require(k.Load(2, 0.5F).cd.omega == 0.5F, "omega override");
  k.json = Replace(k.json, ",\n    \"loop_cd_omega\": 0.0", "");
  Require(k.Load(3).cd.omega == 0.15F && k.Load(2).cd.omega == 0.0F,
          "plugin omega defaults");
  RequireError(k.Error(2, std::numeric_limits<float>::infinity()), "finite");
  k.Reset();
  k.json = Replace(k.json, "\"loop_cd_omega\": 0.0",
                   "\"loop_cd_omega\": 0.25, \"loop_cd_ref\": \"first\", "
                   "\"loop_cd_rms_match\": false, \"loop_cd_thinking\": false, "
                   "\"loop_cd_outlier_thresh\": 8.0");
  const auto a = k.Load(2);
  Require(a.cd.omega == 0.25F && !a.cd.rms_match && !a.cd.thinking &&
              a.cd.outlier_thresh == 8.0F &&
              a.cd.reference == gufo::loop::LoopCdSettings::Reference::kFirst,
          "LoopCD settings");
  std::cout << "LoopCD omega and settings\n";
}

void CheckErrors() {
  std::cout << "rejections:\n";
  {
    Case k;
    RequireError(k.Error(1), "passes must be 2 or 3, got 1");
    RequireError(k.Error(4), "passes must be 2 or 3, got 4");
  }
  {
    Case k;
    k.tensors.erase("core_steps.1.mixer.gamma");
    RequireError(k.Error(), "missing tensor core_steps.1.mixer.gamma");
  }
  {
    Case k;
    auto& t = k.tensors["workspace_entry.entry_b"];
    t.shape = {k.config.HcDim(), 4};
    t.data.resize(k.config.HcDim() * 4);
    RequireError(k.Error(), "workspace_entry.entry_b has shape [64, 4]");
  }
  {
    Case k;
    k.tensors["core_steps.0.layer.mlp.gate.lora_a"].dtype = "F16";
    RequireError(k.Error(), "is F16, expected F32");
  }
  {
    Case k;
    k.json = Replace(k.json, "\"gated_workspace\"", "\"residual_refine\"");
    RequireError(k.Error(), "mode \"residual_refine\" is not supported");
  }
  {
    Case k;
    k.json = Replace(k.json, "\"core_end\": 6", "\"core_end\": 9");
    RequireError(k.Error(), "core layers [2, 9) do not fit");
    k.json = Replace(k.json, "\"core_end\": 9", "\"core_end\": 2");
    RequireError(k.Error(), "core layers [2, 2) do not fit");
  }
  {
    Case k;
    k.tensors.erase("core_steps.0.layer.mlp.gate.lora_b");
    RequireError(k.Error(),
                 "missing tensor core_steps.0.layer.mlp.gate.lora_b");
  }
  {
    Case k;
    k.tensors.erase("core_steps.2.layer.linear_attn.in_proj_z.rem_delta");
    RequireError(k.Error(), "in_proj_z.rem_delta");
  }
  {
    Case k;
    k.tensors["core_steps.0.layer.self_attn.q_proj.lora_a"] =
        k.tensors["core_steps.1.layer.self_attn.q_proj.lora_a"];
    RequireError(k.Error(), "targets layer 2, which is a linear-attention");
  }
  {
    Case k;
    k.tensors["core_steps.4.mixer.gamma"] =
        k.tensors["core_steps.0.mixer.gamma"];
    RequireError(k.Error(), "unexpected tensor core_steps.4.mixer.gamma");
  }
  {
    Case k;
    k.json =
        Replace(k.json, "\"coda_lora_layers\": 2", "\"coda_lora_layers\": 1");
    RequireError(k.Error(), "unexpected tensor coda.1.");
  }
  {
    Case k;
    k.json = Replace(k.json, "\"qwen4_exp\"", "\"qwen3_5\"");
    RequireError(k.Error(), "arch");
    k.Reset();
    k.json = Replace(k.json, "\"version\": 3", "\"version\": 2");
    RequireError(k.Error(), "version");
    k.Reset();
    k.json = Replace(k.json, "\"t_max\": null", "\"t_max\": 2.5");
    RequireError(k.Error(), "t_max must be an integer or null");
  }
  {
    Case k;
    k.config.ple_layer = 2;
    RequireError(k.Error(), "PLE layer 2 must precede");
  }
  {
    Case k;
    std::string error;
    const auto a = qfn::LoadLoopAdapter(k.dir.path() / "absent.safetensors",
                                        k.config, {2, {}}, &error);
    Require(!a, "missing files accepted");
    RequireError(error, "absent.json");
    fx::WriteText(k.dir.path() / "absent.json", k.json);
    Require(!qfn::LoadLoopAdapter(k.dir.path() / "absent.safetensors", k.config,
                                  {2, {}}, &error),
            "missing safetensors accepted");
    RequireError(error, "absent.safetensors");
  }
}

/// tanh of every element, float as the loader folds it.
std::vector<float> Tanh(std::vector<float> v) {
  for (float& x : v)
    x = std::tanh(x);
  return v;
}

Case Qwen4Case() {
  const auto c = fx::LoopTinyQwen4Config();
  return Case(c, fx::LoopQwen4Spec(c));
}

void CheckQwen4Shape() {
  Case k = Qwen4Case();
  const std::string we = "workspace_entry.";
  for (const std::uint32_t passes : {2U, 3U}) {
    const auto a = k.Load(passes);
    std::cout << a.summary << '\n';
    Require(a.shape.core_start == 2 && a.shape.core_end == 10 &&
                a.coda_layers == 2 &&
                a.shape.SlotCount() == 12 + 8 * (passes - 1),
            "Qwen4 shape");
    // Sparse mixers: steps 1 and 5 (attention layers 3 and 7) only.
    Require(a.mixer_steps == std::vector<std::uint32_t>{1, 5} &&
                a.mixers.size() == 8 && a.Mixer(0) == nullptr &&
                a.Mixer(4) == nullptr && a.Mixer(1) != nullptr &&
                a.Mixer(5) != nullptr && a.Mixer(8) == nullptr,
            "sparse mixers");
    // Every LoRA B is zero: no hook. Per extra pass 6 GDN steps x 9 and 2
    // attention steps x 8 pairs; coda one GDN (8, no router) and one
    // attention layer (7).
    Require(a.lora_hooks == 0, "zero LoRAs left hooks");
    Require(a.zero_loras == (passes - 1) * (6 * 9 + 2 * 8) + 15,
            "dropped pairs " + std::to_string(a.zero_loras));
    for (std::uint32_t p = 1; p < passes; ++p)
      for (std::uint32_t step = 0; step < 8; ++step)
        Require(a.Core(p, step).Count() == 0, "core hook");
    Require(a.Coda(10)->Count() == 0 && a.Coda(11)->Count() == 0, "coda hook");
    // Options.
    Require(a.delta_rms_match && a.entry.delta_rms_match &&
                a.Mixer(1)->delta_rms_match,
            "delta_rms_match flag");
    Require(a.max_slot == 1 && a.table_rows == 7, "T_max 3 / 7 rows");
    Require(a.cd.reference == gufo::loop::LoopCdSettings::Reference::kFirst &&
                a.cd_rms_mode == "per_stream" && a.cd.rms_match,
            "LoopCD settings");
    Require(a.summary.find("mixers before layers 3, 7") != std::string::npos &&
                a.summary.find("delta_rms_match on") != std::string::npos &&
                a.summary.find("ref first") != std::string::npos,
            "summary");
    // Folds: tanh on g_mix, gamma and delta_kappa as well as g_state.
    Require(a.entry.passes.size() == passes - 1, "entry passes");
    for (std::uint32_t p = 1; p < passes; ++p) {
      const std::uint32_t pi = p - 1, ri = passes - 1 - p;
      const auto& g = a.entry.passes[p - 1];
      Require(g.gs == Tanh(Folded(k, we + "g_state_base", we + "g_state_pass",
                                  we + "g_state_rem", pi, ri)) &&
                  g.gm == Tanh(Folded(k, we + "g_mix_base", we + "g_mix_pass",
                                      we + "g_mix_rem", pi, ri)),
              "entry fold with delta_rms_match");
      for (const std::uint32_t step : a.mixer_steps) {
        const std::string m = "core_steps." + std::to_string(step) + ".mixer.";
        const auto& mg = a.Mixer(step)->passes[p - 1];
        Require(
            mg.g == Tanh(Folded(k, m + "gamma", m + "gamma_pass",
                                m + "gamma_rem", pi, ri)) &&
                mg.dk == Tanh(Folded(k, m + "delta_kappa", m + "dkappa_pass",
                                     m + "dkappa_rem", pi, ri)),
            "mixer fold with delta_rms_match");
      }
    }
  }
  // Without delta_rms_match only g_state goes through tanh.
  k.json = Replace(k.json, "\"delta_rms_match\": true",
                   "\"delta_rms_match\": false");
  const auto plain = k.Load(2);
  Require(!plain.delta_rms_match && !plain.entry.delta_rms_match &&
              plain.entry.passes[0].gm == Folded(k, we + "g_mix_base",
                                                 we + "g_mix_pass",
                                                 we + "g_mix_rem", 0, 0) &&
              plain.Mixer(1)->passes[0].g ==
                  Folded(k, "core_steps.1.mixer.gamma",
                         "core_steps.1.mixer.gamma_pass",
                         "core_steps.1.mixer.gamma_rem", 0, 0),
          "plain folds");
  // T_max at the root wins over loop_config.t_max; without it no clamp.
  k.spec.root_json.clear();
  k.Reset();
  Require(!k.Load(3).max_slot.has_value(), "no T_max, no clamp");
  // Flash-Next-shaped adapter, one LoRA B zeroed: just that hook goes.
  Case f;
  const std::string key = "core_steps.0.layer.mlp.gate";
  std::fill(f.tensors[key + ".lora_b"].data.begin(),
            f.tensors[key + ".lora_b"].data.end(), 0.0F);
  const auto fa = f.Load(3);
  Require(fa.lora_hooks == 2 * 35 + 17 - 2 && fa.zero_loras == 2 &&
              fa.Core(1, 0).Find(qfn::LoopTarget::kRouter) == nullptr &&
              fa.Core(2, 0).Find(qfn::LoopTarget::kRouter) == nullptr &&
              fa.Core(1, 0).Count() == 8,
          "one zero LoRA dropped");
  std::cout << "Qwen4-shaped adapter: sparse mixers, zero LoRAs dropped, "
               "delta_rms_match folds, T_max 3, LoopCD first\n";
}

void CheckStrict() {
  std::cout << "strict loading:\n";
  const auto value = [](const std::string& from, const std::string& to,
                        std::string_view part) {
    Case k = Qwen4Case();
    k.json = Replace(k.json, from, to);
    RequireError(k.Error(), part);
  };
  // Unknown values of math keys.
  value("\"s_hat_mode\": \"rms_match\"", "\"s_hat_mode\": \"copy\"",
        "loop_config.s_hat_mode \"copy\" is not supported");
  value("\"mixer_source\": \"core_exit\"", "\"mixer_source\": \"core_entry\"",
        "loop_config.mixer_source \"core_entry\" is not supported");
  value("\"loop_cd_ref\": \"first\"", "\"loop_cd_ref\": \"last\"",
        "loop_config.loop_cd_ref \"last\" is not supported");
  value("\"loop_cd_rms_mode\": \"per_stream\"",
        "\"loop_cd_rms_mode\": \"per_head\"",
        "loop_config.loop_cd_rms_mode \"per_head\" is not supported");
  value("\"delta_rms_match\": true", "\"delta_rms_match\": 1",
        "loop_config.delta_rms_match must be true or false");
  value("\"max_passes\": 8", "\"control_t1\": true", "control_t1 true");
  // Unknown keys are refused, training-only ones accepted.
  value("\"max_passes\": 8", "\"warp_factor\": 8",
        "loop_config.warp_factor is not a setting this loader knows");
  {
    Case k = Qwen4Case();
    k.json = Replace(k.json, "\"max_passes\": 8",
                     "\"max_passes\": 8, \"grad_checkpoint\": true, "
                     "\"anchor_dropout\": 0.1, \"deep_supervision\": true, "
                     "\"fp32_lora_eval\": false, \"enable_dflash_bridges\": "
                     "true, \"dflash_tap_layers\": [5, 15]");
    (void)k.Load(2);
  }
  // mixer_layers must match the mixer tensors.
  value("\"mixer_layers\": [3, 7]", "\"mixer_layers\": [3]",
        "loop_config.mixer_layers [3] disagrees with the checkpoint's mixer "
        "tensors (layers 3, 7)");
  value("\"mixer_layers\": [3, 7]", "\"mixer_layers\": [3, 7, 8]",
        "mixer_layers [3, 7, 8] disagrees");
  // The base model must match.
  value("\"hidden_size\": 16", "\"hidden_size\": 2048",
        "adapter is for hidden_size 2048, the model's is 16");
  value("\"hc_count\": 4", "\"hc_count\": 2", "adapter is for hc_count 2");
  {
    // A Qwen4-shaped adapter on a model with value-head ratio 3.
    auto c = fx::LoopTinyConfig();
    c.num_layers = c.num_layers_all = 12;
    Case k = Qwen4Case();
    k.config = c;
    RequireError(k.Error(), "linear_attn.in_proj_qkv.lora_b has shape");
  }
  value("\"lora_rank\": 2", "\"lora_rank\": 3",
        "lora_a has rank 2, loop_config.lora_rank says 3");
  value("\"core_start\": 2,", "",
        "loop_config must name core_start and core_end");
  // Unconsumed tensors and partial mixers.
  {
    Case k = Qwen4Case();
    k.tensors["workspace_entry.bonus"] =
        k.tensors["workspace_entry.g_mix_base"];
    RequireError(k.Error(), "unexpected tensor workspace_entry.bonus");
  }
  {
    Case k = Qwen4Case();
    k.tensors["core_steps.0.layer.mlp.gate.extra"] =
        k.tensors["core_steps.0.layer.mlp.gate.lora_a"];
    RequireError(k.Error(),
                 "unexpected tensor core_steps.0.layer.mlp.gate.extra");
  }
  {
    Case k = Qwen4Case();
    k.tensors.erase("core_steps.5.mixer.mix_b");
    RequireError(k.Error(), "missing tensor core_steps.5.mixer.mix_b");
  }
  {
    // A mixer at a step mixer_layers does not list, without mixer_layers.
    Case k = Qwen4Case();
    k.spec.mixer_steps = {1, 2, 5};
    k.Reset();
    k.json = Replace(k.json, "\"mixer_layers\": [3, 7], ", "");
    Require(k.Load(2).mixer_steps == std::vector<std::uint32_t>{1, 2, 5},
            "mixers follow the tensors");
  }
  {
    Case k = Qwen4Case();
    auto& t = k.tensors["core_steps.1.mixer.mix_a"];
    t.shape = {4, k.config.HcDim()};
    t.data.resize(4 * k.config.HcDim());
    RequireError(k.Error(),
                 "mixer.mix_a has rank 4, loop_config.mixer_rank says 3");
  }
  {
    Case k = Qwen4Case();
    k.json = Replace(k.json, "\"qwen4_exp\"", "\"llama\"");
    RequireError(k.Error(), "adapter arch is \"llama\"");
  }
}

/// Production Qwen4-35B-A3B Config: the Flash-Next one with the Qwen4
/// numbers (tests/models/qwen38_flash_next/config_test), checked by
/// Config::Validated and its known geometry.
qfn::Config Qwen4Config();

void CheckQwen4Header() {
  const auto c = Qwen4Config();
  // The real adapter's layout: core 12..27, coda 8, ranks 128 / 16, 7-row
  // tables, mixers at steps 3, 7, 11, 15, no coda router, no bridges.
  fx::LoopAdapterSpec spec = fx::LoopQwen4Spec(c);
  spec.core_start = 12;
  spec.core_end = 28;
  spec.coda_layers = 8;
  spec.mixer_rank = 128;
  spec.entry_rank = 128;
  spec.lora_rank = 16;
  spec.lora_alpha = 32.0F;
  spec.mixer_steps = {3, 7, 11, 15};
  spec.zero = true;
  Case k(c, spec);
  k.json = Replace(k.json, "\"mixer_layers\": [3, 7]",
                   "\"mixer_layers\": [15, 19, 23, 27]");
  // Names and shapes equal the real header, tensor for tensor.
  std::map<std::string, std::vector<std::uint64_t>> want;
  for (const auto& row : fx::Qwen4LoopHeader()) {
    const std::string pattern(row.pattern);
    if (row.indices.empty()) {
      want[pattern] = row.shape;
      continue;
    }
    const auto at = pattern.find("{}");
    std::string_view rest = row.indices;
    while (!rest.empty()) {
      const auto comma = rest.find(',');
      const std::string idx(rest.substr(0, comma));
      want[pattern.substr(0, at) + idx + pattern.substr(at + 2)] = row.shape;
      rest = comma == std::string_view::npos ? "" : rest.substr(comma + 1);
    }
  }
  Require(want.size() == fx::kQwen4LoopTensorCount,
          "header table expands to " + std::to_string(want.size()));
  Require(k.tensors.size() == want.size(),
          "fixture has " + std::to_string(k.tensors.size()) +
              " tensors, header " + std::to_string(want.size()));
  for (const auto& [name, shape] : want) {
    const auto it = k.tensors.find(name);
    Require(it != k.tensors.end(), "fixture lacks header tensor " + name);
    Require(it->second.shape == shape, "fixture shape of " + name);
  }
  for (const std::uint32_t passes : {2U, 3U}) {
    const auto a = k.Load(passes);
    std::cout << a.summary << '\n';
    Require(a.lora_hooks == 0 && a.entry.passes.size() == passes - 1 &&
                a.entry.rank == 128 &&
                a.mixer_steps == std::vector<std::uint32_t>{3, 7, 11, 15} &&
                a.Mixer(3)->passes.size() == passes - 1 && a.coda_layers == 8 &&
                a.max_slot == 1 && a.table_rows == 7 &&
                a.shape.VisitCount() == 40 + 16 * (passes - 1),
            "full-size Qwen4 adapter");
  }
  std::cout << "full-size Qwen4 adapter with the real header's " << want.size()
            << " names and shapes loads: 0 LoRA hooks, entry "
            << "and 4 mixers per extra pass\n";
}

/// Production Flash-Next Config (tests/models/qwen38_flash_next/config_test
/// ValidMetadata, plus its PLE layer 1), checked by Config::Validated.
qfn::Config FlashNextConfig() {
  qfn::Config c;
  c.num_layers = 48;
  c.num_layers_all = 48;
  c.hidden_size = 2560;
  c.vocab_size = 248320;
  c.context_length = 262144;
  c.hc_count = 4;
  c.hc_low_rank = 320;
  c.full_attention_interval = 4;
  c.num_heads = 24;
  c.num_kv_heads = 2;
  c.head_dim = 256;
  c.rotary_dim = 64;
  c.rope_theta = 1e7F;
  c.rope_sections = {11, 11, 10, 0};
  c.indexer_heads = 4;
  c.indexer_head_dim = 128;
  c.indexer_top_k = 2048;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 128;
  c.ssm_num_k_heads = 16;
  c.ssm_num_v_heads = 48;
  c.ssm_inner_size = 6144;
  c.num_experts = 512;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = 15 * 1024 + 1021;
  std::string error;
  auto valid = qfn::Config::Validated(c, true, &error);
  Require(valid && valid->MatchGeometry() == qfn::kFlashNextGeometry,
          "production config: " + error);
  return *valid;
}

qfn::Config Qwen4Config() {
  qfn::Config c = FlashNextConfig();
  c.num_layers = 40;
  c.num_layers_all = 40;
  c.hidden_size = 2048;
  c.hc_low_rank = 256;
  c.num_heads = 16;
  c.ssm_num_v_heads = 32;
  c.ssm_inner_size = 32 * c.ssm_head_dim;
  c.num_experts = 256;
  c.num_experts_used = 8;
  c.expert_ff = 512;
  c.shared_expert_ff = 512;
  c.ple_head_dim = 128;
  std::string error;
  auto valid = qfn::Config::Validated(c, true, &error);
  Require(valid && valid->MatchGeometry() == qfn::kQwen4_35B_A3BGeometry,
          "production Qwen4 config: " + error);
  return *valid;
}

/// The real Looped-Qwen4-35B-A3B checkpoint (ckpt_best_alesha_v3) named by
/// QWEN4_35B_A3B_LOOP_ADAPTER; 77 (skipped) when unset.
int RealQwen4FromEnv() {
  const char* path = std::getenv("QWEN4_35B_A3B_LOOP_ADAPTER");
  if (path == nullptr || *path == '\0') {
    std::cout << "QWEN4_35B_A3B_LOOP_ADAPTER is not set; skipped\n";
    return 77;
  }
  const auto c = Qwen4Config();
  for (const std::uint32_t passes : {2U, 3U}) {
    std::string error;
    const auto a = qfn::LoadLoopAdapter(path, c, {passes, {}}, &error);
    Require(a.has_value(), "T=" + std::to_string(passes) + ": " + error);
    std::cout << a->summary << "\n  sha256 " << a->sha256 << '\n';
    Require(a->lora_hooks == 0, "real Qwen4 adapter has LoRA hooks");
    Require(a->mixer_steps == std::vector<std::uint32_t>{3, 7, 11, 15},
            "real Qwen4 mixers");
    Require(a->entry.passes.size() == passes - 1 &&
                a->Mixer(3)->passes.size() == passes - 1,
            "real Qwen4 per-pass operators");
    Require(
        a->shape.core_start == 12 && a->shape.core_end == 28 &&
            a->coda_layers == 8 && a->delta_rms_match && a->max_slot == 1 &&
            a->table_rows == 7 &&
            a->cd.reference == gufo::loop::LoopCdSettings::Reference::kFirst,
        "real Qwen4 settings");
  }
  std::cout << "real Qwen4 adapter: 0 LoRA hooks, entry and 4 mixers per "
               "extra pass\n";
  return 0;
}

int Real(const std::filesystem::path& path) {
  const auto c = FlashNextConfig();
  std::cout << "geometry: " << c.num_layers << " layers, hidden "
            << c.hidden_size << ", " << c.hc_count << " streams, attention "
            << "every " << c.full_attention_interval << ", GDN "
            << c.ssm_num_k_heads << " key / " << c.ssm_num_v_heads
            << " value heads of " << c.ssm_head_dim << "\n";
  for (const std::uint32_t passes : {2U, 3U}) {
    std::string error;
    const auto a = qfn::LoadLoopAdapter(path, c, {passes, {}}, &error);
    if (!a) {
      std::cerr << "T=" << passes << ": " << error << '\n';
      return 1;
    }
    std::cout << a->summary << "\n  sha256 " << a->sha256 << "\n  visits "
              << a->shape.VisitCount() << ", slots " << a->shape.SlotCount()
              << ", max_slot "
              << (a->max_slot ? std::to_string(*a->max_slot) : "none")
              << ", LoopCD ref "
              << (a->cd.reference ==
                          gufo::loop::LoopCdSettings::Reference::kFirst
                      ? "first"
                      : "prev")
              << ", rms_match " << a->cd.rms_match << ", outlier_thresh "
              << a->cd.outlier_thresh << '\n';
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 3 && std::string_view(argv[1]) == "--real")
      return Real(argv[2]);
    if (argc == 2 && std::string_view(argv[1]) == "--real-env")
      return RealQwen4FromEnv();
    if (argc != 1) {
      std::cerr << "usage: " << argv[0]
                << " [--real ADAPTER.safetensors | --real-env]\n";
      return 2;
    }
    CheckFolding();
    CheckClamp();
    CheckPermutation(fx::LoopTinyConfig(), fx::LoopAdapterSpec{});
    {
      const auto c = fx::LoopTinyQwen4Config();
      auto spec = fx::LoopQwen4Spec(c);
      spec.zero_loras = false;
      CheckPermutation(c, spec);
    }
    CheckNestedConfig();
    CheckOmega();
    CheckErrors();
    CheckQwen4Shape();
    CheckStrict();
    CheckQwen4Header();
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
  std::cout << "loop adapter loader: all checks passed\n";
  return 0;
}

#include "src/families/qwen/qwen4exp_model/loop_adapter.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/safetensors.hpp>
#include <gufo/ext/sha256.hpp>
#include <span>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

// The numerical reference is the Python plugin vllm_looped_qwen38
// (alesha-pro/Strata feat/looped-qwen4exp, and its 2026-12-06 revision with
// delta_rms_match: layers.py, modeling_looped_qwen4_exp.py,
// modeling_looped_qwen3_5.py). Folding keeps its float32 operation order.
namespace gufo::models::qwen4exp {

std::uint32_t LoopLayerLoras::Count() const noexcept {
  return static_cast<std::uint32_t>(
      std::count_if(target.begin(), target.end(),
                    [](const loop::LowRankDelta& l) { return !l.empty(); }));
}

namespace {

using Shape = std::vector<std::uint64_t>;

enum class Kind : std::uint8_t { kLinear, kAttention, kAny };

struct TargetSpec {
  LoopTarget target;
  const char* name;
  Kind kind;
};

constexpr std::array<TargetSpec, kLoopTargetCount> kTargets{{
    {LoopTarget::kGdnQkv, "linear_attn.in_proj_qkv", Kind::kLinear},
    {LoopTarget::kGdnZ, "linear_attn.in_proj_z", Kind::kLinear},
    {LoopTarget::kGdnA, "linear_attn.in_proj_a", Kind::kLinear},
    {LoopTarget::kGdnB, "linear_attn.in_proj_b", Kind::kLinear},
    {LoopTarget::kGdnOut, "linear_attn.out_proj", Kind::kLinear},
    {LoopTarget::kAttnQ, "self_attn.q_proj", Kind::kAttention},
    {LoopTarget::kAttnK, "self_attn.k_proj", Kind::kAttention},
    {LoopTarget::kAttnV, "self_attn.v_proj", Kind::kAttention},
    {LoopTarget::kAttnO, "self_attn.o_proj", Kind::kAttention},
    {LoopTarget::kRouter, "mlp.gate", Kind::kAny},
    {LoopTarget::kSharedGate, "mlp.shared_expert.gate_proj", Kind::kAny},
    {LoopTarget::kSharedUp, "mlp.shared_expert.up_proj", Kind::kAny},
    {LoopTarget::kSharedDown, "mlp.shared_expert.down_proj", Kind::kAny},
}};

// loop_config keys, by how the loader treats them. Any other key is
// rejected, so a new math option can never be dropped silently.
//
// Math keys, implemented (or rejected for values that are not):
//   mode (gated_workspace only), core_start, core_end, coda_lora_layers,
//   mixer_rank, entry_rank, lora_rank, router_lora_rank, coda_lora_rank,
//   coda_router_lora_rank, lora_alpha, per_pass_conditioning,
//   delta_rms_match, s_hat_mode (rms_match only), mixer_source (core_exit
//   only), mixer_layers (must match the mixer tensors), t_max / T_max,
//   clamp_pass_idx, loop_cd_omega, loop_cd_ref (prev / first),
//   loop_cd_rms_match, loop_cd_rms_mode (per_stream / global: the
//   reference code matches the whole row either way, see LoopCdHidden),
//   loop_cd_thinking / thinking, loop_cd_outlier_thresh, riccati_rho_guard
//   (acts on passes >= 3 only, so never at T <= 3; must be finite >= 0),
//   control_t1 (true is rejected), hc_count and hidden_size (must match the
//   model).
// Descriptive keys, checked through the tensors that exist instead:
//   lora_targets, lora_moe_router.
// Run-time keys owned by the serving side (it marks thinking spans):
//   think_start_token_id, think_end_token_id.
// Training-only keys, accepted and ignored:
constexpr std::string_view kTrainingOnlyKeys[] = {
    "num_passes",         "max_passes",
    "max_trained_passes", "grad_checkpoint",
    "anchor_dropout",     "deep_supervision",
    "fp32_lora_eval",     "enable_dflash_bridges",
    "dflash_tap_layers",  "force_carry",
    "compute_prelude",    "compute_pass0_from_anchor",
    "freeze_lora_steps",
};
constexpr std::string_view kKnownKeys[] = {
    "mode",
    "core_start",
    "core_end",
    "coda_lora_layers",
    "mixer_rank",
    "entry_rank",
    "lora_rank",
    "router_lora_rank",
    "coda_lora_rank",
    "coda_router_lora_rank",
    "lora_alpha",
    "per_pass_conditioning",
    "delta_rms_match",
    "s_hat_mode",
    "mixer_source",
    "mixer_layers",
    "t_max",
    "T_max",
    "clamp_pass_idx",
    "loop_cd_omega",
    "loop_cd_ref",
    "loop_cd_rms_match",
    "loop_cd_rms_mode",
    "loop_cd_thinking",
    "thinking",
    "loop_cd_outlier_thresh",
    "riccati_rho_guard",
    "control_t1",
    "hc_count",
    "hidden_size",
    "lora_targets",
    "lora_moe_router",
    "think_start_token_id",
    "think_end_token_id",
};

std::string ShapeText(const Shape& s) {
  std::string out = "[";
  for (std::size_t i = 0; i < s.size(); ++i)
    out += (i ? ", " : "") + std::to_string(s[i]);
  return out + "]";
}

std::string ListText(const std::vector<std::uint32_t>& v) {
  std::string out;
  for (std::size_t i = 0; i < v.size(); ++i)
    out += (i ? ", " : "") + std::to_string(v[i]);
  return out.empty() ? "none" : out;
}

/// A rank the JSON states, with the key that stated it.
struct Rank {
  std::optional<std::uint32_t> value;
  const char* key{""};
};

/// Settings from the JSON's "loop_config", with the Python defaults that
/// resolve_loop_config applies where a default does not depend on the
/// model. Ranks, coda count and table rows default to the tensors.
struct Settings {
  std::optional<std::uint32_t> core_start;
  std::optional<std::uint32_t> core_end;
  std::string mode{"gated_workspace"};
  std::optional<std::uint32_t> mixer_rank;
  std::optional<std::uint32_t> entry_rank;
  const char* entry_rank_key{"entry_rank"};  ///< or mixer_rank, its default
  std::optional<std::uint32_t> lora_rank;
  std::optional<std::uint32_t> router_lora_rank;
  std::optional<std::uint32_t> coda_lora_rank;
  std::optional<std::uint32_t> coda_router_lora_rank;
  std::optional<std::uint32_t> coda_lora_layers;
  std::optional<std::uint32_t> hc_count;
  std::optional<std::uint32_t> hidden_size;
  float lora_alpha{32.0F};
  bool per_pass{true};
  bool delta_rms_match{false};
  bool control_t1{false};
  std::optional<std::vector<std::uint32_t>> mixer_layers;
  std::optional<int> t_max;
  std::optional<int> clamp_pass_idx;
  std::optional<double> omega;
  std::string cd_ref{"prev"};
  std::string cd_rms_mode;
  std::string s_hat_mode;
  std::string mixer_source;
  bool cd_rms_match{true};
  bool cd_thinking{true};
  double cd_outlier_thresh{0.0};
  double riccati_rho_guard{0.0};
};

class Loader {
public:
  Loader(const Config& c, std::string* error) : c_(c), error_(error) {}

  std::optional<LoopAdapter> Load(const std::filesystem::path& path,
                                  const LoopAdapterOptions& options);

private:
  bool Fail(const std::string& message) {
    if (error_ != nullptr)
      *error_ = message;
    return false;
  }
  bool ReadFile(const std::filesystem::path& path, std::string& out);
  bool ReadSettings(const std::filesystem::path& json_path, Settings& s);
  bool CheckSettings(const Settings& s);
  bool Uint(const json::Value& lc, const char* key,
            std::optional<std::uint32_t>& out);
  bool OptionalInt(const json::Value* v, const char* key,
                   std::optional<int>& out);
  bool Number(const json::Value& lc, const char* key, double& out);
  bool Flag(const json::Value& lc, const char* key, bool& out);
  bool Text(const json::Value& lc, const char* key, std::string& out);

  const safetensors::Tensor* Find(const std::string& name) {
    const auto it = by_name_.find(name);
    return it == by_name_.end() ? nullptr : it->second;
  }
  bool AnyWithPrefix(const std::string& prefix) const;
  /// Copies the F32 tensor `name` of exactly `shape` into `out`.
  bool Get(const std::string& name, const Shape& shape,
           std::vector<float>& out);
  /// Copies a [rows][cols] table, any rows >= 1, cols fixed.
  bool Table(const std::string& name, std::uint64_t cols,
             std::vector<float>& out, std::uint32_t& rows);
  /// Fails when the folds for T passes read a row the table lacks.
  bool Rows(const std::string& name, std::uint32_t rows, const LoopAdapter& a);
  /// The rank of the [rank][cols] tensor `name`, checked against `want`.
  bool RankOf(const std::string& name, const Rank& want, std::uint32_t& rank);
  bool Entry(const Settings& s, LoopAdapter& a);
  bool Mixer(const Settings& s, std::uint32_t step, LoopAdapter& a);
  bool LayerLoras(const std::string& prefix, std::uint32_t layer,
                  const Rank& rank, const Rank& router_rank, LoopAdapter& a,
                  std::optional<std::uint32_t> pass, LoopLayerLoras& out);
  bool Lora(const std::string& key, const TargetSpec& spec, const Rank& want,
            LoopAdapter& a, std::optional<std::uint32_t> pass,
            loop::LowRankDelta& out);
  void PermuteValueHeads(LoopTarget target, loop::LowRankDelta& l) const;
  std::pair<std::uint64_t, std::uint64_t> Dims(LoopTarget t) const;

  const Config& c_;
  std::string* error_;
  std::string bytes_;
  safetensors::Header header_;
  std::unordered_map<std::string, const safetensors::Tensor*> by_name_;
  std::unordered_set<std::string> used_;
};

bool Loader::ReadFile(const std::filesystem::path& path, std::string& out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return Fail("cannot open " + path.string());
  std::ostringstream buffer;
  buffer << in.rdbuf();
  if (!in.good() && !in.eof())
    return Fail("cannot read " + path.string());
  out = std::move(buffer).str();
  return true;
}

bool Loader::Uint(const json::Value& lc, const char* key,
                  std::optional<std::uint32_t>& out) {
  const json::Value* v = lc.find(key);
  if (v == nullptr)
    return true;
  const double d = v->as_double(-1.0);
  if (!v->is_number() || d < 0 || d > 1e9 || std::floor(d) != d)
    return Fail(std::string("loop_config.") + key +
                " must be a non-negative integer");
  out = static_cast<std::uint32_t>(d);
  return true;
}

bool Loader::OptionalInt(const json::Value* v, const char* key,
                         std::optional<int>& out) {
  if (v == nullptr || v->is_null())
    return true;
  const double d = v->as_double(0.0);
  if (!v->is_number() || std::fabs(d) > 1e9 || std::floor(d) != d)
    return Fail(std::string(key) + " must be an integer or null");
  out = static_cast<int>(d);
  return true;
}

bool Loader::Number(const json::Value& lc, const char* key, double& out) {
  const json::Value* v = lc.find(key);
  if (v == nullptr)
    return true;
  if (!v->is_number() || !std::isfinite(v->as_double()))
    return Fail(std::string("loop_config.") + key + " must be a finite number");
  out = v->as_double();
  return true;
}

bool Loader::Flag(const json::Value& lc, const char* key, bool& out) {
  const json::Value* v = lc.find(key);
  if (v == nullptr)
    return true;
  if (!v->is_bool())
    return Fail(std::string("loop_config.") + key + " must be true or false");
  out = v->as_bool();
  return true;
}

bool Loader::Text(const json::Value& lc, const char* key, std::string& out) {
  const json::Value* v = lc.find(key);
  if (v == nullptr)
    return true;
  if (!v->is_string())
    return Fail(std::string("loop_config.") + key + " must be a string");
  out = v->str();
  return true;
}

bool Loader::ReadSettings(const std::filesystem::path& json_path, Settings& s) {
  std::string text;
  if (!ReadFile(json_path, text))
    return Fail("adapter settings " + json_path.string() +
                " not found or unreadable (it must sit beside the "
                ".safetensors file with the same stem)");
  json::Value meta;
  try {
    meta = json::parse(text);
  } catch (const std::exception& e) {
    return Fail(json_path.string() + ": " + e.what());
  }
  if (!meta.is_object())
    return Fail(json_path.string() + ": not a JSON object");
  const json::Value* version = meta.find("version");
  if (version == nullptr || !version->is_number() ||
      version->as_double() != 3.0)
    return Fail(json_path.string() + ": unsupported adapter version (want 3)");
  // Not every checkpoint names its arch; one that does must be qwen4exp's.
  if (const json::Value* arch = meta.find("arch");
      arch != nullptr && (!arch->is_string() || (arch->str() != "qwen4_exp" &&
                                                 arch->str() != "qwen4_moe")))
    return Fail(json_path.string() + ": adapter arch is \"" +
                meta.member_str("arch") +
                "\", want \"qwen4_exp\" or \"qwen4_moe\"");
  const json::Value* lc = meta.find("loop_config");
  if (lc == nullptr || !lc->is_object())
    return Fail(json_path.string() + ": no \"loop_config\" object");
  for (const auto& [key, value] : lc->members()) {
    const auto known = [&](std::string_view k) { return k == key; };
    if (std::none_of(std::begin(kKnownKeys), std::end(kKnownKeys), known) &&
        std::none_of(std::begin(kTrainingOnlyKeys), std::end(kTrainingOnlyKeys),
                     known))
      return Fail("loop_config." + key +
                  " is not a setting this loader knows; refusing to guess "
                  "whether it changes the math");
  }

  double alpha = s.lora_alpha;
  const bool ok = Uint(*lc, "core_start", s.core_start) &&
                  Uint(*lc, "core_end", s.core_end) &&
                  Text(*lc, "mode", s.mode) &&
                  Uint(*lc, "mixer_rank", s.mixer_rank) &&
                  Uint(*lc, "entry_rank", s.entry_rank) &&
                  Uint(*lc, "lora_rank", s.lora_rank) &&
                  Uint(*lc, "router_lora_rank", s.router_lora_rank) &&
                  Uint(*lc, "coda_lora_rank", s.coda_lora_rank) &&
                  Uint(*lc, "coda_router_lora_rank", s.coda_router_lora_rank) &&
                  Uint(*lc, "coda_lora_layers", s.coda_lora_layers) &&
                  Uint(*lc, "hc_count", s.hc_count) &&
                  Uint(*lc, "hidden_size", s.hidden_size) &&
                  Number(*lc, "lora_alpha", alpha) &&
                  Flag(*lc, "per_pass_conditioning", s.per_pass) &&
                  Flag(*lc, "delta_rms_match", s.delta_rms_match) &&
                  Flag(*lc, "control_t1", s.control_t1) &&
                  Text(*lc, "s_hat_mode", s.s_hat_mode) &&
                  Text(*lc, "mixer_source", s.mixer_source) &&
                  Text(*lc, "loop_cd_ref", s.cd_ref) &&
                  Text(*lc, "loop_cd_rms_mode", s.cd_rms_mode) &&
                  Flag(*lc, "loop_cd_rms_match", s.cd_rms_match) &&
                  Number(*lc, "loop_cd_outlier_thresh", s.cd_outlier_thresh) &&
                  Number(*lc, "riccati_rho_guard", s.riccati_rho_guard);
  if (!ok)
    return false;
  s.lora_alpha = static_cast<float>(alpha);
  // Python: entry_rank defaults to mixer_rank.
  if (!s.entry_rank.has_value()) {
    s.entry_rank = s.mixer_rank;
    s.entry_rank_key = "mixer_rank";
  }
  // Python: lc.get("loop_cd_thinking", lc.get("thinking", True)).
  if (lc->find("loop_cd_thinking") != nullptr) {
    if (!Flag(*lc, "loop_cd_thinking", s.cd_thinking))
      return false;
  } else if (!Flag(*lc, "thinking", s.cd_thinking)) {
    return false;
  }
  if (lc->find("loop_cd_omega") != nullptr) {
    double value = 0;
    if (!Number(*lc, "loop_cd_omega", value))
      return false;
    s.omega = value;
  }
  if (const json::Value* ml = lc->find("mixer_layers"); ml != nullptr) {
    if (!ml->is_array())
      return Fail("loop_config.mixer_layers must be a list of layers");
    std::vector<std::uint32_t> layers;
    for (const json::Value& v : ml->items()) {
      const double d = v.as_double(-1.0);
      if (!v.is_number() || d < 0 || d > 1e6 || std::floor(d) != d)
        return Fail("loop_config.mixer_layers must be a list of layers");
      layers.push_back(static_cast<std::uint32_t>(d));
    }
    std::sort(layers.begin(), layers.end());
    s.mixer_layers = std::move(layers);
  }
  // modeling_looped_qwen3_5.resolve_loop_config:
  // meta.get("T_max", lc.get("T_max", lc.get("t_max"))); the first key
  // present wins, even when its value is null.
  const json::Value* t_max = meta.find("T_max");
  if (t_max == nullptr)
    t_max = lc->find("T_max");
  if (t_max == nullptr)
    t_max = lc->find("t_max");
  if (!OptionalInt(t_max, "t_max", s.t_max) ||
      !OptionalInt(lc->find("clamp_pass_idx"), "loop_config.clamp_pass_idx",
                   s.clamp_pass_idx))
    return false;
  return CheckSettings(s);
}

bool Loader::CheckSettings(const Settings& s) {
  const auto bad = [&](const char* key, const std::string& value,
                       const char* supported) {
    return Fail("loop_config." + std::string(key) + " \"" + value +
                "\" is not supported (" + supported + ")");
  };
  if (s.mode != "gated_workspace")
    return Fail("adapter mode \"" + s.mode +
                "\" is not supported (only \"gated_workspace\")");
  if (!s.s_hat_mode.empty() && s.s_hat_mode != "rms_match")
    return bad("s_hat_mode", s.s_hat_mode, "only \"rms_match\"");
  if (!s.mixer_source.empty() && s.mixer_source != "core_exit")
    return bad("mixer_source", s.mixer_source, "only \"core_exit\"");
  if (s.cd_ref != "prev" && s.cd_ref != "first")
    return bad("loop_cd_ref", s.cd_ref, "\"prev\" or \"first\"");
  if (!s.cd_rms_mode.empty() && s.cd_rms_mode != "per_stream" &&
      s.cd_rms_mode != "global")
    return bad("loop_cd_rms_mode", s.cd_rms_mode,
               "\"per_stream\" or \"global\"");
  if (s.control_t1)
    return Fail(
        "loop_config.control_t1 true (single-pass LoRA control) is not "
        "supported");
  if (s.cd_outlier_thresh < 0)
    return Fail("loop_config.loop_cd_outlier_thresh must be >= 0");
  if (s.riccati_rho_guard < 0)
    return Fail("loop_config.riccati_rho_guard must be >= 0");
  if (!s.core_start.has_value() || !s.core_end.has_value())
    return Fail("loop_config must name core_start and core_end");
  if (s.hc_count.has_value() && *s.hc_count != c_.hc_count)
    return Fail("adapter is for hc_count " + std::to_string(*s.hc_count) +
                ", the model has " + std::to_string(c_.hc_count) + " streams");
  if (s.hidden_size.has_value() && *s.hidden_size != c_.hidden_size)
    return Fail("adapter is for hidden_size " + std::to_string(*s.hidden_size) +
                ", the model's is " + std::to_string(c_.hidden_size) +
                " (wrong base model?)");
  return true;
}

bool Loader::AnyWithPrefix(const std::string& prefix) const {
  return std::any_of(header_.tensors.begin(), header_.tensors.end(),
                     [&](const auto& t) { return t.name.starts_with(prefix); });
}

bool Loader::Get(const std::string& name, const Shape& shape,
                 std::vector<float>& out) {
  const safetensors::Tensor* t = Find(name);
  if (t == nullptr)
    return Fail("adapter is missing tensor " + name);
  if (t->dtype != safetensors::Dtype::kF32)
    return Fail("adapter tensor " + name + " is " +
                std::string(safetensors::Name(t->dtype)) + ", expected F32");
  if (t->shape != shape)
    return Fail("adapter tensor " + name + " has shape " + ShapeText(t->shape) +
                ", expected " + ShapeText(shape));
  std::uint64_t count = 1;
  for (const auto d : shape)
    count *= d;
  out.resize(count);
  if (count != 0)
    std::memcpy(out.data(), bytes_.data() + header_.payload_offset + t->begin,
                count * sizeof(float));
  used_.insert(name);
  return true;
}

bool Loader::Table(const std::string& name, std::uint64_t cols,
                   std::vector<float>& out, std::uint32_t& rows) {
  const safetensors::Tensor* t = Find(name);
  if (t == nullptr)
    return Fail("adapter is missing tensor " + name);
  if (t->shape.size() != 2 || t->shape[0] == 0 || t->shape[1] != cols)
    return Fail("adapter tensor " + name + " has shape " + ShapeText(t->shape) +
                ", expected [N, " + std::to_string(cols) + "] with N >= 1");
  rows = static_cast<std::uint32_t>(t->shape[0]);
  return Get(name, t->shape, out);
}

// Extra pass p reads row p - 1 of a pass table and row T - 1 - p of a
// remaining table, both clamped to max_slot (_clamp_slot); so T passes need
// row min(T - 2, max_slot). The reference would clamp a missing row to the
// table's last one; a pass count the table has no row for is refused here.
bool Loader::Rows(const std::string& name, std::uint32_t rows,
                  const LoopAdapter& a) {
  if (!a.per_pass)
    return true;
  int need = static_cast<int>(a.shape.passes) - 2;
  if (a.max_slot.has_value())
    need = std::min(need, *a.max_slot);
  if (need >= static_cast<int>(rows))
    return Fail("adapter table " + name + " has " + std::to_string(rows) +
                " rows; " + std::to_string(a.shape.passes) +
                " passes need row " + std::to_string(need));
  return true;
}

bool Loader::RankOf(const std::string& name, const Rank& want,
                    std::uint32_t& rank) {
  const safetensors::Tensor* t = Find(name);
  if (t == nullptr)
    return Fail("adapter is missing tensor " + name);
  if (t->shape.size() != 2 || t->shape[0] == 0)
    return Fail("adapter tensor " + name + " has shape " + ShapeText(t->shape) +
                ", expected [rank, N] with rank >= 1");
  rank = static_cast<std::uint32_t>(t->shape[0]);
  if (want.value.has_value() && *want.value != rank)
    return Fail("adapter tensor " + name + " has rank " + std::to_string(rank) +
                ", loop_config." + want.key + " says " +
                std::to_string(*want.value));
  return true;
}

bool Loader::Entry(const Settings& s, LoopAdapter& a) {
  const std::uint64_t hc = c_.HcDim();
  const std::string p = "workspace_entry.";
  loop::WorkspaceEntry& e = a.entry;
  e.delta_rms_match = s.delta_rms_match;
  // Python: eff_rank = min(entry_rank, hc_hidden).
  Rank want{s.entry_rank, s.entry_rank_key};
  if (want.value.has_value())
    want.value =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(*want.value, hc));
  std::vector<float> gs_base, gm_base;
  if (!RankOf(p + "entry_a", want, e.rank) ||
      !Get(p + "norm_s.weight", {hc}, e.norm_s) ||
      !Get(p + "norm_a.weight", {hc}, e.norm_a) ||
      !Get(p + "entry_a", {e.rank, 2 * hc}, e.entry_a) ||
      !Get(p + "entry_b", {hc, e.rank}, e.entry_b) ||
      !Get(p + "g_state_base", {hc}, gs_base) ||
      !Get(p + "g_mix_base", {hc}, gm_base))
    return false;
  // Python: per_pass and "g_state_pass" in tensors, then the other three.
  std::vector<float> tables[4];
  std::uint32_t n = 0;
  const bool has_tables = Find(p + "g_state_pass") != nullptr;
  if (has_tables) {
    const char* names[4] = {"g_state_pass", "g_state_rem", "g_mix_pass",
                            "g_mix_rem"};
    for (int i = 0; i < 4; ++i) {
      std::uint32_t rows = 0;
      if (!Table(p + names[i], hc, tables[i], rows))
        return false;
      if (i > 0 && rows != n)
        return Fail("adapter workspace_entry pass tables differ in length");
      n = rows;
    }
    if (!Rows(p + "g_state_pass", n, a))
      return false;
  } else {
    for (const char* name : {"g_state_rem", "g_mix_pass", "g_mix_rem"})
      if (Find(p + name) != nullptr)
        return Fail("adapter is missing tensor " + p + "g_state_pass");
  }
  a.table_rows = n;
  for (std::uint32_t pass = 1; pass < a.shape.passes; ++pass) {
    std::vector<float> gs = gs_base, gm = gm_base;
    if (s.per_pass && has_tables) {
      const std::uint32_t pi = loop::ClampPassRow(pass - 1, n, a.max_slot);
      const std::uint32_t ri =
          loop::ClampPassRow(a.shape.passes - 1 - pass, n, a.max_slot);
      gs = loop::FoldPassRow(gs_base, tables[0], tables[1], pi, ri);
      gm = loop::FoldPassRow(gm_base, tables[2], tables[3], pi, ri);
    }
    e.passes.push_back(loop::FoldWorkspaceEntryGates(
        std::move(gs), std::move(gm), s.delta_rms_match));
  }
  return true;
}

// stage_from_ckpt: a step whose checkpoint has no `gamma` has no mixer. A
// step with any mixer tensor must carry the whole set.
bool Loader::Mixer(const Settings& s, std::uint32_t step, LoopAdapter& a) {
  const std::uint64_t hc = c_.HcDim();
  const std::string p = "core_steps." + std::to_string(step) + ".mixer.";
  if (!AnyWithPrefix(p))
    return true;
  loop::CrossPassMixer& m = a.mixers[step];
  m.delta_rms_match = s.delta_rms_match;
  Rank want{s.mixer_rank, "mixer_rank"};
  if (want.value.has_value())
    want.value =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(*want.value, hc));
  std::vector<float> gamma, kappa;
  if (!Get(p + "gamma", {hc}, gamma) || !Get(p + "delta_kappa", {hc}, kappa) ||
      !RankOf(p + "mix_a", want, m.rank) ||
      !Get(p + "norm.weight", {hc}, m.norm) ||
      !Get(p + "mix_a", {m.rank, hc}, m.mix_a) ||
      !Get(p + "mix_b", {hc, m.rank}, m.mix_b))
    return false;
  std::vector<float> tables[4];
  std::uint32_t n = 0;
  const bool has_tables = Find(p + "gamma_pass") != nullptr;
  if (has_tables) {
    const char* names[4] = {"gamma_pass", "gamma_rem", "dkappa_pass",
                            "dkappa_rem"};
    for (int i = 0; i < 4; ++i) {
      std::uint32_t rows = 0;
      if (!Table(p + names[i], hc, tables[i], rows))
        return false;
      if (i > 0 && rows != n)
        return Fail("adapter " + p + " pass tables differ in length");
      n = rows;
    }
    if (!Rows(p + "gamma_pass", n, a))
      return false;
  }
  for (std::uint32_t pass = 1; pass < a.shape.passes; ++pass) {
    std::vector<float> g = gamma, dk = kappa;
    if (s.per_pass && has_tables) {
      const std::uint32_t pi = loop::ClampPassRow(pass - 1, n, a.max_slot);
      const std::uint32_t ri =
          loop::ClampPassRow(a.shape.passes - 1 - pass, n, a.max_slot);
      g = loop::FoldPassRow(gamma, tables[0], tables[1], pi, ri);
      dk = loop::FoldPassRow(kappa, tables[2], tables[3], pi, ri);
    }
    m.passes.push_back(loop::FoldCrossPassMixerGates(
        std::move(g), std::move(dk), s.delta_rms_match));
  }
  a.mixer_steps.push_back(step);
  return true;
}

std::pair<std::uint64_t, std::uint64_t> Loader::Dims(LoopTarget t) const {
  const std::uint64_t h = c_.hidden_size;
  switch (t) {
    case LoopTarget::kGdnQkv:
      return {h, c_.SsmConvChannels()};
    case LoopTarget::kGdnZ:
      return {h, c_.SsmValueDim()};
    case LoopTarget::kGdnA:
    case LoopTarget::kGdnB:
      return {h, c_.ssm_num_v_heads};
    case LoopTarget::kGdnOut:
      return {c_.SsmValueDim(), h};
    case LoopTarget::kAttnQ:
      return {h, 2 * std::uint64_t{c_.AttentionQDim()}};
    case LoopTarget::kAttnK:
    case LoopTarget::kAttnV:
      return {h, c_.AttentionKvDim()};
    case LoopTarget::kAttnO:
      return {c_.AttentionQDim(), h};
    case LoopTarget::kRouter:
      return {h, c_.num_experts};
    case LoopTarget::kSharedGate:
    case LoopTarget::kSharedUp:
      return {h, c_.shared_expert_ff};
    case LoopTarget::kSharedDown:
      return {c_.shared_expert_ff, h};
  }
  return {0, 0};
}

// HF value-head order to the GGUF tiling the trunk uses (reference.cpp
// LinearAttention): HF head v moves to slot LoopGgufValueHead(v).
void Loader::PermuteValueHeads(LoopTarget target, loop::LowRankDelta& l) const {
  const std::uint32_t hk = c_.ssm_num_k_heads, hv = c_.ssm_num_v_heads;
  const std::size_t d = c_.ssm_head_dim;
  std::vector<std::uint32_t> to(hv);
  for (std::uint32_t v = 0; v < hv; ++v)
    to[v] = LoopGgufValueHead(v, hk, hv);
  switch (target) {
    case LoopTarget::kGdnQkv:  // value rows after q and k
      loop::PermuteRowBlocks(l.b, l.rank, 2 * std::size_t{c_.SsmKeyDim()}, d,
                             to);
      break;
    case LoopTarget::kGdnZ:
      loop::PermuteRowBlocks(l.b, l.rank, 0, d, to);
      break;
    case LoopTarget::kGdnA:
    case LoopTarget::kGdnB:
      loop::PermuteRowBlocks(l.b, l.rank, 0, 1, to);
      break;
    case LoopTarget::kGdnOut:  // input columns of A, d per head
      loop::PermuteColumnBlocks(l.a, l.in, 0, d, to);
      break;
    default:
      break;
  }
}

bool Loader::Lora(const std::string& key, const TargetSpec& spec,
                  const Rank& want, LoopAdapter& a,
                  std::optional<std::uint32_t> pass, loop::LowRankDelta& out) {
  const bool has_a = Find(key + ".lora_a") != nullptr;
  const bool has_b = Find(key + ".lora_b") != nullptr;
  const bool has_p = Find(key + ".pass_delta") != nullptr;
  const bool has_r = Find(key + ".rem_delta") != nullptr;
  if (!has_a && !has_b && !has_p && !has_r)
    return true;
  if (!has_a || !has_b)
    return Fail("adapter is missing tensor " + key +
                (has_a ? ".lora_b" : ".lora_a"));
  const auto [in, outs] = Dims(spec.target);
  std::uint32_t rank = 0;
  std::vector<float> a_mat, b_mat;
  if (!RankOf(key + ".lora_a", want, rank) ||
      !Get(key + ".lora_a", {rank, in}, a_mat) ||
      !Get(key + ".lora_b", {outs, rank}, b_mat))
    return false;
  // fold_lora_pair: scale = alpha / rank (alpha > 0), gate = 1 + pass + rem.
  std::vector<float> gate(rank, 1.0F);
  if (has_p != has_r)
    return Fail("adapter is missing tensor " + key +
                (has_p ? ".rem_delta" : ".pass_delta"));
  if (has_p) {
    std::vector<float> pd, rd;
    std::uint32_t np = 0, nr = 0;
    if (!Table(key + ".pass_delta", rank, pd, np) ||
        !Table(key + ".rem_delta", rank, rd, nr))
      return false;
    if (np != nr)
      return Fail("adapter " + key + " pass tables differ in length");
    if (pass.has_value() && a.per_pass) {
      if (!Rows(key + ".pass_delta", np, a))
        return false;
      const std::uint32_t pi = loop::ClampPassRow(*pass - 1, np, a.max_slot);
      const std::uint32_t ri =
          loop::ClampPassRow(a.shape.passes - 1 - *pass, np, a.max_slot);
      gate = loop::FoldPassRow(gate, pd, rd, pi, ri);
    }
  }
  // A B of zeros adds nothing: no hook (the tensors still count as read).
  if (std::all_of(b_mat.begin(), b_mat.end(),
                  [](float v) { return v == 0.0F; })) {
    ++a.zero_loras;
    return true;
  }
  out.rank = rank;
  out.in = static_cast<std::uint32_t>(in);
  out.out = static_cast<std::uint32_t>(outs);
  out.a = std::move(a_mat);
  out.b = std::move(b_mat);
  loop::FoldLowRankDelta(out, a.lora_alpha, gate);
  PermuteValueHeads(spec.target, out);
  return true;
}

bool Loader::LayerLoras(const std::string& prefix, std::uint32_t layer,
                        const Rank& rank, const Rank& router_rank,
                        LoopAdapter& a, std::optional<std::uint32_t> pass,
                        LoopLayerLoras& out) {
  const bool linear = c_.IsLinearLayer(layer);
  for (const TargetSpec& spec : kTargets) {
    const std::string key = prefix + spec.name;
    const bool wrong_kind = (spec.kind == Kind::kLinear && !linear) ||
                            (spec.kind == Kind::kAttention && linear);
    if (wrong_kind) {
      for (const char* suffix :
           {".lora_a", ".lora_b", ".pass_delta", ".rem_delta"})
        if (Find(key + suffix) != nullptr)
          return Fail("adapter tensor " + key + suffix + " targets layer " +
                      std::to_string(layer) + ", which is a " +
                      (linear ? "linear-attention" : "full-attention") +
                      " layer");
      continue;
    }
    const Rank& r = spec.target == LoopTarget::kRouter ? router_rank : rank;
    if (!Lora(key, spec, r, a, pass,
              out.target[static_cast<std::size_t>(spec.target)]))
      return false;
  }
  return true;
}

std::optional<LoopAdapter> Loader::Load(const std::filesystem::path& path,
                                        const LoopAdapterOptions& options) {
  if (options.passes != 2 && options.passes != 3) {
    Fail("loop adapter passes must be 2 or 3, got " +
         std::to_string(options.passes));
    return std::nullopt;
  }
  if (options.omega.has_value() && !std::isfinite(*options.omega)) {
    Fail("loop adapter LoopCD omega must be finite");
    return std::nullopt;
  }
  Settings s;
  std::filesystem::path json_path = path;
  json_path.replace_extension(".json");
  if (!ReadSettings(json_path, s))
    return std::nullopt;
  const std::uint32_t core_start = *s.core_start, core_end = *s.core_end;
  if (core_start >= core_end || core_end > c_.num_layers) {
    Fail("adapter core layers [" + std::to_string(core_start) + ", " +
         std::to_string(core_end) + ") do not fit the model's " +
         std::to_string(c_.num_layers) + " layers");
    return std::nullopt;
  }
  if (c_.ple_layer >= 0 &&
      static_cast<std::uint32_t>(c_.ple_layer) >= core_start) {
    Fail("the model's PLE layer " + std::to_string(c_.ple_layer) +
         " must precede the adapter core (core_start " +
         std::to_string(core_start) + ")");
    return std::nullopt;
  }
  if (c_.ssm_num_k_heads == 0 || c_.ssm_num_v_heads % c_.ssm_num_k_heads != 0) {
    Fail("model value heads are not a multiple of its key heads");
    return std::nullopt;
  }
  if (!ReadFile(path, bytes_))
    return std::nullopt;
  const std::span<const std::byte> file(
      reinterpret_cast<const std::byte*>(bytes_.data()), bytes_.size());
  try {
    header_ = safetensors::Parse(file);
  } catch (const std::exception& e) {
    Fail(path.string() + ": " + e.what());
    return std::nullopt;
  }
  for (const auto& t : header_.tensors)
    by_name_[t.name] = &t;

  LoopAdapter a;
  a.shape = {c_.num_layers, core_start, core_end, options.passes};
  // coda_lora_layers, or else as many coda.N groups as the file has.
  std::uint32_t coda = 0;
  if (s.coda_lora_layers.has_value()) {
    coda = *s.coda_lora_layers;
  } else {
    for (const auto& t : header_.tensors) {
      if (!t.name.starts_with("coda."))
        continue;
      const std::size_t dot = t.name.find('.', 5);
      const std::string idx = t.name.substr(5, dot - 5);
      if (!idx.empty() && idx.size() < 6 &&
          std::all_of(idx.begin(), idx.end(),
                      [](char ch) { return ch >= '0' && ch <= '9'; }))
        coda = std::max<std::uint32_t>(coda, std::stoul(idx) + 1);
    }
  }
  a.coda_layers = std::min(coda, c_.num_layers - core_end);
  a.lora_alpha = s.lora_alpha;
  a.per_pass = s.per_pass;
  a.delta_rms_match = s.delta_rms_match;
  // _effective_max_slot (modeling_looped_qwen3_5.py): t_max - 2 when
  // t_max >= 2, else none; then at most max(0, clamp_pass_idx).
  if (s.t_max.has_value() && *s.t_max >= 2)
    a.max_slot = std::max(0, *s.t_max - 2);
  if (s.clamp_pass_idx.has_value()) {
    const int cap = std::max(0, *s.clamp_pass_idx);
    a.max_slot = a.max_slot.has_value() ? std::min(*a.max_slot, cap) : cap;
  }
  a.cd.omega =
      static_cast<float>(options.omega.has_value() ? double{*options.omega}
                         : s.omega.has_value()     ? *s.omega
                         : options.passes >= 3     ? 0.15
                                                   : 0.0);
  a.cd.reference = s.cd_ref == "first"
                       ? loop::LoopCdSettings::Reference::kFirst
                       : loop::LoopCdSettings::Reference::kPrevious;
  a.cd.rms_match = s.cd_rms_match;
  a.cd.thinking = s.cd_thinking;
  a.cd.outlier_thresh = static_cast<float>(s.cd_outlier_thresh);
  a.cd_rms_mode = s.cd_rms_mode;

  const std::uint32_t core_len = a.shape.CoreLen();
  a.mixers.resize(core_len);
  a.core_loras.resize(std::size_t{options.passes - 1} * core_len);
  a.coda_loras.resize(a.coda_layers);
  if (!Entry(s, a))
    return std::nullopt;
  for (std::uint32_t step = 0; step < core_len; ++step)
    if (!Mixer(s, step, a))
      return std::nullopt;
  if (s.mixer_layers.has_value()) {
    std::vector<std::uint32_t> have;
    for (const std::uint32_t step : a.mixer_steps)
      have.push_back(core_start + step);
    if (have != *s.mixer_layers) {
      Fail("loop_config.mixer_layers [" + ListText(*s.mixer_layers) +
           "] disagrees with the checkpoint's mixer tensors (layers " +
           ListText(have) + ")");
      return std::nullopt;
    }
  }
  const Rank core_rank{s.lora_rank, "lora_rank"};
  const Rank router_rank = s.router_lora_rank.has_value()
                               ? Rank{s.router_lora_rank, "router_lora_rank"}
                               : core_rank;
  const Rank coda_rank{s.coda_lora_rank, "coda_lora_rank"};
  const Rank coda_router =
      s.coda_router_lora_rank.has_value()
          ? Rank{s.coda_router_lora_rank, "coda_router_lora_rank"}
          : coda_rank;
  for (std::uint32_t pass = 1; pass < options.passes; ++pass)
    for (std::uint32_t step = 0; step < core_len; ++step)
      if (!LayerLoras("core_steps." + std::to_string(step) + ".layer.",
                      core_start + step, core_rank, router_rank, a, pass,
                      a.core_loras[(pass - 1) * core_len + step]))
        return std::nullopt;
  for (std::uint32_t j = 0; j < a.coda_layers; ++j)
    if (!LayerLoras("coda." + std::to_string(j) + ".", core_end + j, coda_rank,
                    coda_router, a, std::nullopt, a.coda_loras[j]))
      return std::nullopt;
  for (const auto& t : header_.tensors) {
    // DFlash bridges ride along in some checkpoints; no runtime reads them.
    if (used_.count(t.name) == 0 && !t.name.starts_with("dflash_bridges.")) {
      Fail("adapter has unexpected tensor " + t.name +
           " (core range, coda layer count or layer kinds do not match)");
      return std::nullopt;
    }
  }
  for (const auto& l : a.core_loras)
    a.lora_hooks += l.Count();
  for (const auto& l : a.coda_loras)
    a.lora_hooks += l.Count();

  a.sha256 = crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(bytes_.data()), bytes_.size()));
  char omega[32];
  std::snprintf(omega, sizeof(omega), "%.3f", double{a.cd.omega});
  std::vector<std::uint32_t> mixer_layers;
  for (const std::uint32_t step : a.mixer_steps)
    mixer_layers.push_back(core_start + step);
  a.summary =
      "loop adapter " + path.filename().string() +
      ": T=" + std::to_string(options.passes) + ", core layers " +
      std::to_string(core_start) + "-" + std::to_string(core_end - 1) +
      ", mixers before layers " + ListText(mixer_layers) + ", coda layers " +
      (a.coda_layers == 0 ? std::string("none")
                          : std::to_string(core_end) + "-" +
                                std::to_string(core_end + a.coda_layers - 1)) +
      ", " + std::to_string(a.lora_hooks) + " LoRA hooks (" +
      std::to_string(a.zero_loras) + " zero pairs dropped), delta_rms_match " +
      (a.delta_rms_match ? "on" : "off") + ", LoopCD omega " + omega + " ref " +
      s.cd_ref + ", sha256 " + a.sha256.substr(0, 12);
  return a;
}

}  // namespace

std::optional<LoopAdapter> LoadLoopAdapter(const std::filesystem::path& path,
                                           const Config& config,
                                           const LoopAdapterOptions& options,
                                           std::string* error_msg) {
  Loader loader(config, error_msg);
  return loader.Load(path, options);
}

}  // namespace gufo::models::qwen4exp

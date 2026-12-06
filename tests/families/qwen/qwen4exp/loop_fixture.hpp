#ifndef GUFO_TESTS_QWEN4EXP_LOOP_FIXTURE_HPP_
#define GUFO_TESTS_QWEN4EXP_LOOP_FIXTURE_HPP_

// Small synthetic qwen4exp configs, loop-adapter checkpoints written as real
// .safetensors + .json files, and an F32 ModelWeights the CPU reference can
// run. Shared by loop_adapter_test.cpp and loop_reference_test.cpp.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"

namespace gufo::models::qwen4exp::testing {

/// Deterministic uniform values in [-1, 1).
class LoopRng {
public:
  explicit LoopRng(std::uint32_t seed) : state_(seed) {}
  float Next() {
    state_ = state_ * 1664525U + 1013904223U;
    return static_cast<float>(static_cast<int>(state_ >> 8) - (1 << 23)) /
           static_cast<float>(1 << 23);
  }
  std::vector<float> Fill(std::size_t n, float scale, float offset = 0.0F) {
    std::vector<float> out(n);
    for (float& v : out)
      v = offset + scale * Next();
    return out;
  }

private:
  std::uint32_t state_;
};

/// 8 layers (attention at 3 and 7), 4 streams of 16, GDN with 2 key and 6
/// value heads (R = 3), no PLE. Small enough for the scalar reference.
inline Config LoopTinyConfig() {
  Config c;
  c.num_layers = 8;
  c.num_layers_all = 8;
  c.hidden_size = 16;
  c.vocab_size = 32;
  c.context_length = 256;
  c.rms_eps = 1e-6F;
  c.hc_count = 4;
  c.hc_low_rank = 8;
  c.full_attention_interval = 4;
  c.num_heads = 2;
  c.num_kv_heads = 1;
  c.head_dim = 16;
  c.rotary_dim = 8;
  c.rope_theta = 1e4F;
  c.rope_sections = {2, 1, 1, 0};
  c.indexer_heads = 2;
  c.indexer_head_dim = 8;
  c.indexer_top_k = 8;
  c.compress_ratio = 4;
  c.ssm_conv_kernel = 4;
  c.ssm_head_dim = 4;
  c.ssm_num_k_heads = 2;
  c.ssm_num_v_heads = 6;
  c.ssm_inner_size = 24;
  c.num_experts = 4;
  c.num_experts_used = 2;
  c.expert_ff = 8;
  c.shared_expert_ff = 8;
  c.ple_layer = -1;
  return c;
}

/// Qwen4-35B-A3B in small: 12 layers (attention at 3, 7, 11), 4 streams of
/// 16, GDN with 2 key and 4 value heads (R = 2, Qwen4's ratio), no PLE.
inline Config LoopTinyQwen4Config() {
  Config c = LoopTinyConfig();
  c.num_layers = 12;
  c.num_layers_all = 12;
  c.ssm_num_v_heads = 4;
  c.ssm_inner_size = 16;
  c.shared_expert_ff = 6;
  return c;
}

/// How a synthetic checkpoint is filled.
struct LoopAdapterSpec {
  std::uint32_t core_start{2};
  std::uint32_t core_end{6};
  std::uint32_t coda_layers{2};
  std::uint32_t mixer_rank{3};
  std::uint32_t entry_rank{3};
  std::uint32_t lora_rank{2};
  float lora_alpha{4.0F};
  std::uint32_t slots{7};  ///< pass/rem table rows
  bool zero{false};        ///< all gates and every LoRA B zero
  bool zero_loras{false};  ///< every LoRA B zero, gates as usual
  /// Core steps with a cross-pass mixer; empty means every step.
  std::vector<std::uint32_t> mixer_steps;
  bool coda_router{true};     ///< coda LoRAs on mlp.gate
  bool dflash_bridges{true};  ///< the unused dflash_bridges.* group
  std::uint32_t seed{1};
  std::string t_max{"null"};  ///< JSON text
  std::string extra_json;     ///< more ", key: value" pairs in loop_config
  std::string root_json;      ///< more "key: value, " pairs at the root
};

/// The Qwen4 adapter's options in small (ckpt_best_alesha_v3.json): mixers
/// at the attention steps only, every LoRA B zero, delta_rms_match, 7-row
/// tables, T_max 3 at the root, LoopCD reference "first", per-stream RMS
/// mode as written there. Core [2, 10) of LoopTinyQwen4Config, coda 2.
inline LoopAdapterSpec LoopQwen4Spec(const Config& c) {
  LoopAdapterSpec s;
  s.core_start = 2;
  s.core_end = 10;
  s.coda_layers = 2;
  s.slots = 7;
  s.zero_loras = true;
  s.coda_router = false;
  s.dflash_bridges = false;
  s.mixer_steps = {1, 5};
  s.root_json = "\"T_max\": 3, ";
  s.extra_json =
      ",\n    \"delta_rms_match\": true, \"loop_cd_ref\": \"first\", "
      "\"loop_cd_rms_match\": true, \"loop_cd_rms_mode\": \"per_stream\", "
      "\"mixer_layers\": [3, 7], \"mixer_source\": \"core_exit\", "
      "\"s_hat_mode\": \"rms_match\", \"coda_router_lora_rank\": 0, "
      "\"lora_moe_router\": true, \"max_passes\": 8, "
      "\"max_trained_passes\": 3, \"hc_count\": " +
      std::to_string(c.hc_count) +
      ", \"hidden_size\": " + std::to_string(c.hidden_size);
  return s;
}

struct LoopTensor {
  std::vector<std::uint64_t> shape;
  std::vector<float> data;
  std::string dtype{"F32"};
};
using LoopTensors = std::map<std::string, LoopTensor>;

inline const char* const kLoopLinearTargets[] = {
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a",
    "linear_attn.in_proj_b", "linear_attn.out_proj"};
inline const char* const kLoopAttentionTargets[] = {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
    "self_attn.o_proj"};
inline const char* const kLoopSharedTargets[] = {
    "mlp.gate", "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj"};

/// (in, out) of an adapter target name for config `c`.
inline std::pair<std::uint64_t, std::uint64_t> LoopTargetDims(
    const Config& c, const std::string& t) {
  const std::uint64_t h = c.hidden_size;
  if (t == "linear_attn.in_proj_qkv")
    return {h, c.SsmConvChannels()};
  if (t == "linear_attn.in_proj_z")
    return {h, c.SsmValueDim()};
  if (t == "linear_attn.in_proj_a" || t == "linear_attn.in_proj_b")
    return {h, c.ssm_num_v_heads};
  if (t == "linear_attn.out_proj")
    return {c.SsmValueDim(), h};
  if (t == "self_attn.q_proj")
    return {h, 2 * std::uint64_t{c.AttentionQDim()}};
  if (t == "self_attn.k_proj" || t == "self_attn.v_proj")
    return {h, c.AttentionKvDim()};
  if (t == "self_attn.o_proj")
    return {c.AttentionQDim(), h};
  if (t == "mlp.gate")
    return {h, c.num_experts};
  if (t == "mlp.shared_expert.down_proj")
    return {c.shared_expert_ff, h};
  return {h, c.shared_expert_ff};
}

/// Every tensor of a gated_workspace checkpoint for `c` and `spec`.
inline LoopTensors LoopAdapterTensors(const Config& c,
                                      const LoopAdapterSpec& spec) {
  LoopRng rng(spec.seed);
  LoopTensors t;
  const std::uint64_t hc = c.HcDim();
  const float gate = spec.zero ? 0.0F : 0.2F;
  const auto add = [&](const std::string& name,
                       std::vector<std::uint64_t> shape, float scale,
                       float offset = 0.0F) {
    std::uint64_t n = 1;
    for (auto d : shape)
      n *= d;
    t[name] = {std::move(shape), rng.Fill(n, scale, offset)};
  };
  const std::string we = "workspace_entry.";
  add(we + "norm_s.weight", {hc}, 0.1F, 1.0F);
  add(we + "norm_a.weight", {hc}, 0.1F, 1.0F);
  add(we + "entry_a", {spec.entry_rank, 2 * hc}, 0.2F);
  add(we + "entry_b", {hc, spec.entry_rank}, 0.2F);
  for (const char* g : {"g_state", "g_mix"}) {
    add(we + g + "_base", {hc}, gate);
    add(we + g + "_pass", {spec.slots, hc}, gate);
    add(we + g + "_rem", {spec.slots, hc}, gate);
  }
  const std::uint32_t core_len = spec.core_end - spec.core_start;
  for (std::uint32_t i = 0; i < core_len; ++i) {
    if (!spec.mixer_steps.empty() &&
        std::find(spec.mixer_steps.begin(), spec.mixer_steps.end(), i) ==
            spec.mixer_steps.end())
      continue;
    const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
    add(m + "norm.weight", {hc}, 0.1F, 1.0F);
    add(m + "mix_a", {spec.mixer_rank, hc}, 0.2F);
    add(m + "mix_b", {hc, spec.mixer_rank}, 0.2F);
    for (const char* g : {"gamma", "delta_kappa"})
      add(m + g, {hc}, gate);
    for (const char* g :
         {"gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"})
      add(m + g, {spec.slots, hc}, gate);
  }
  const auto layer = [&](const std::string& prefix, std::uint32_t il,
                         bool deltas) {
    std::vector<std::string> targets;
    if (c.IsLinearLayer(il))
      targets.assign(std::begin(kLoopLinearTargets),
                     std::end(kLoopLinearTargets));
    else
      targets.assign(std::begin(kLoopAttentionTargets),
                     std::end(kLoopAttentionTargets));
    targets.insert(targets.end(), std::begin(kLoopSharedTargets),
                   std::end(kLoopSharedTargets));
    for (const auto& name : targets) {
      if (!deltas && !spec.coda_router && name == "mlp.gate")
        continue;
      const auto [in, out] = LoopTargetDims(c, name);
      const std::string k = prefix + name;
      add(k + ".lora_a", {spec.lora_rank, in}, 0.3F);
      add(k + ".lora_b", {out, spec.lora_rank},
          spec.zero || spec.zero_loras ? 0.0F : 0.3F);
      if (deltas) {
        add(k + ".pass_delta", {spec.slots, spec.lora_rank}, 0.3F);
        add(k + ".rem_delta", {spec.slots, spec.lora_rank}, 0.3F);
      }
    }
  };
  for (std::uint32_t i = 0; i < core_len; ++i)
    layer("core_steps." + std::to_string(i) + ".layer.", spec.core_start + i,
          true);
  for (std::uint32_t j = 0; j < spec.coda_layers; ++j)
    layer("coda." + std::to_string(j) + ".", spec.core_end + j, false);
  if (spec.dflash_bridges)
    add("dflash_bridges.layer_1.proj", {2, 3}, 0.5F);
  return t;
}

inline std::string LoopAdapterJson(const LoopAdapterSpec& spec) {
  return "{\n  \"version\": 3,\n  " + spec.root_json +
         "\"arch\": \"qwen4_exp\",\n"
         "  \"loop_config\": {\n"
         "    \"core_start\": " +
         std::to_string(spec.core_start) +
         ",\n    \"core_end\": " + std::to_string(spec.core_end) +
         ",\n    \"num_passes\": 4,\n    \"mode\": \"gated_workspace\",\n"
         "    \"mixer_rank\": " +
         std::to_string(spec.mixer_rank) +
         ",\n    \"entry_rank\": " + std::to_string(spec.entry_rank) +
         ",\n    \"lora_rank\": " + std::to_string(spec.lora_rank) +
         ",\n    \"lora_alpha\": " + std::to_string(spec.lora_alpha) +
         ",\n    \"router_lora_rank\": " + std::to_string(spec.lora_rank) +
         ",\n    \"coda_lora_rank\": " + std::to_string(spec.lora_rank) +
         ",\n    \"coda_lora_layers\": " + std::to_string(spec.coda_layers) +
         ",\n    \"per_pass_conditioning\": true,\n    \"t_max\": " +
         spec.t_max + ",\n    \"loop_cd_omega\": 0.0" + spec.extra_json +
         "\n  },\n  \"step\": 1\n}\n";
}

/// Writes a .safetensors file (header in name order, payload tiled).
inline void WriteSafetensors(const std::filesystem::path& path,
                             const LoopTensors& tensors) {
  std::string header = "{";
  std::uint64_t offset = 0;
  bool first = true;
  for (const auto& [name, t] : tensors) {
    const std::uint64_t bytes =
        t.data.size() * (t.dtype == "F16" ? 2 : sizeof(float));
    header += (first ? "\"" : ",\"") + name + "\":{\"dtype\":\"" + t.dtype +
              "\",\"shape\":[";
    for (std::size_t i = 0; i < t.shape.size(); ++i)
      header += (i ? "," : "") + std::to_string(t.shape[i]);
    header += "],\"data_offsets\":[" + std::to_string(offset) + "," +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
    first = false;
  }
  header += "}";
  while (header.size() % 8 != 0)
    header += ' ';
  std::ofstream out(path, std::ios::binary);
  const std::uint64_t length = header.size();
  out.write(reinterpret_cast<const char*>(&length), 8);
  out.write(header.data(), static_cast<std::streamsize>(header.size()));
  for (const auto& [name, t] : tensors) {
    if (t.dtype == "F16") {
      const std::vector<std::uint16_t> half(t.data.size(), 0x3C00);
      out.write(reinterpret_cast<const char*>(half.data()),
                static_cast<std::streamsize>(half.size() * 2));
    } else {
      out.write(reinterpret_cast<const char*>(t.data.data()),
                static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
  }
  if (!out)
    throw std::runtime_error("cannot write " + path.string());
}

inline void WriteText(const std::filesystem::path& path,
                      const std::string& text) {
  std::ofstream out(path, std::ios::binary);
  out << text;
  if (!out)
    throw std::runtime_error("cannot write " + path.string());
}

/// A private directory under the system temp directory, removed on exit.
class LoopTempDir {
public:
  explicit LoopTempDir(const std::string& tag) {
    LoopRng rng(static_cast<std::uint32_t>(
        std::hash<std::string>{}(tag) ^
        static_cast<std::size_t>(std::filesystem::file_time_type::clock::now()
                                     .time_since_epoch()
                                     .count())));
    path_ = std::filesystem::temp_directory_path() /
            (tag + "-" +
             std::to_string(
                 static_cast<std::uint32_t>((rng.Next() + 1.0F) * 1e9F)));
    std::filesystem::create_directories(path_);
  }
  ~LoopTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  LoopTempDir(const LoopTempDir&) = delete;
  LoopTempDir& operator=(const LoopTempDir&) = delete;
  [[nodiscard]] const std::filesystem::path& path() const { return path_; }

private:
  std::filesystem::path path_;
};

/// Writes `name`.safetensors and `name`.json; returns the .safetensors path.
inline std::filesystem::path WriteLoopAdapter(const std::filesystem::path& dir,
                                              const std::string& name,
                                              const LoopTensors& tensors,
                                              const std::string& json) {
  const auto path = dir / (name + ".safetensors");
  WriteSafetensors(path, tensors);
  WriteText(dir / (name + ".json"), json);
  return path;
}

/// F32 host weights for `c`, every tensor owned here.
class LoopTinyModel {
public:
  explicit LoopTinyModel(const Config& c, std::uint32_t seed = 7) : rng_(seed) {
    w_.config = c;
    const std::uint64_t h = c.hidden_size;
    w_.token_embd = Dense(h, c.vocab_size, 1.0F);
    w_.output = Dense(h, c.vocab_size);
    w_.hc_head = Mixer(c, false);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      LayerWeights l;
      l.linear = c.IsLinearLayer(il);
      l.hc_attn = Mixer(c, true);
      l.hc_ffn = Mixer(c, true);
      if (l.linear) {
        l.ssm_qkv = Dense(h, c.SsmConvChannels());
        l.ssm_gate = Dense(h, c.SsmValueDim());
        l.ssm_conv1d =
            Vec(std::uint64_t{c.SsmConvChannels()} * c.ssm_conv_kernel, 0.4F);
        l.ssm_alpha = Dense(h, c.ssm_num_v_heads);
        l.ssm_beta = Dense(h, c.ssm_num_v_heads);
        l.ssm_dt = Vec(c.ssm_num_v_heads, 0.3F);
        l.ssm_a = Vec(c.ssm_num_v_heads, 0.4F, -0.6F);
        l.ssm_norm = Vec(c.ssm_head_dim, 0.1F, 1.0F);
        l.ssm_out = Dense(c.SsmValueDim(), h);
      } else {
        l.attn_q = Dense(h, 2 * std::uint64_t{c.AttentionQDim()});
        l.attn_k = Dense(h, c.AttentionKvDim());
        l.attn_v = Dense(h, c.AttentionKvDim());
        l.attn_out = Dense(c.AttentionQDim(), h);
        l.attn_q_norm = Vec(c.head_dim, 0.1F, 1.0F);
        l.attn_k_norm = Vec(c.head_dim, 0.1F, 1.0F);
        l.indexer_q =
            Dense(h, std::uint64_t{c.indexer_heads} * c.indexer_head_dim);
        l.indexer_k = Dense(h, c.indexer_head_dim);
        l.indexer_q_norm = Vec(c.indexer_head_dim, 0.1F, 1.0F);
        l.indexer_k_norm = Vec(c.indexer_head_dim, 0.1F, 1.0F);
      }
      l.router = Dense(h, c.num_experts, 1.0F);
      l.ffn_gate_exps = Dense(h, c.expert_ff, 0.0F, c.num_experts);
      l.ffn_up_exps = Dense(h, c.expert_ff, 0.0F, c.num_experts);
      l.ffn_down_exps = Dense(c.expert_ff, h, 0.0F, c.num_experts);
      l.shexp_gate_inp = Dense(h, 1);
      l.shexp_gate = Dense(h, c.shared_expert_ff);
      l.shexp_up = Dense(h, c.shared_expert_ff);
      l.shexp_down = Dense(c.shared_expert_ff, h);
      w_.layers.push_back(l);
    }
  }
  [[nodiscard]] const ModelWeights& weights() const { return w_; }

private:
  TensorRef Own(std::vector<float> data, std::uint64_t cols, std::uint64_t rows,
                std::uint64_t experts) {
    storage_.push_back(std::make_unique<std::vector<float>>(std::move(data)));
    TensorRef t;
    t.data = storage_.back()->data();
    t.type = core::GgmlType::kF32;
    t.cols = cols;
    t.rows = rows;
    t.experts = experts;
    t.shard = kHostShard;
    return t;
  }
  /// [cols -> rows] matrix, values ~ U(-1,1) * scale / sqrt(cols) unless
  /// `scale` is given.
  TensorRef Dense(std::uint64_t cols, std::uint64_t rows, float scale = 0.0F,
                  std::uint64_t experts = 1) {
    const float s =
        scale != 0.0F ? scale : 1.5F / std::sqrt(static_cast<float>(cols));
    return Own(rng_.Fill(cols * rows * experts, s), cols, rows, experts);
  }
  TensorRef Vec(std::uint64_t n, float scale, float offset = 0.0F) {
    return Own(rng_.Fill(n, scale, offset), n, 1, 1);
  }
  HcMixer Mixer(const Config& c, bool inject) {
    HcMixer m;
    m.norm = Vec(c.HcDim(), 0.1F, 1.0F);
    m.down = Dense(c.HcDim(), c.hc_low_rank);
    m.up = Dense(c.hc_low_rank, c.HcDim());
    if (inject)
      m.inject = Dense(c.HcDim(), c.hc_count);
    return m;
  }

  LoopRng rng_;
  ModelWeights w_;
  std::vector<std::unique_ptr<std::vector<float>>> storage_;
};

}  // namespace gufo::models::qwen4exp::testing

#endif  // GUFO_TESTS_QWEN4EXP_LOOP_FIXTURE_HPP_

// A wide copy verification (Executor::ForwardWide) must give every row the
// logits of consecutive verification passes of at most eight rows, and a
// rollback to any kept prefix must continue exactly as those passes cut back
// at the same token. A small synthetic model keeps the production layer
// geometry and weight formats (Q8_0 projections, Q4_K/Q5_1 experts, BF16
// indexer, F16 router, PLE and the Q8_0 MTP block) with four trunk layers
// and a reduced vocabulary and expert count, so no model file is loaded.
// --looped runs the looped-core adapter checks on an eight-layer variant
// with a random adapter (core [2, 6), coda [6, 8)): one-pass against chunked
// prefill, run-to-run determinism of prefill and eager decode, an adapter
// whose gates and LoRAs are all zero against the stock walk, and speculative
// decoding through every pass (LoopedSpeculationChecks): verification
// against one-row decodes, rollback at every keep point, the wide copy
// verification, batched verification above eight rows, and the draft block.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/device_model.hpp"
#include "src/families/qwen/qwen4exp_engine/mtp_sampling.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_model/config.hpp"
#include "src/families/qwen/qwen4exp_model/loop_adapter.hpp"
#include "src/families/qwen/qwen4exp_model/model_traits.hpp"
#include "src/families/qwen/qwen4exp_model/ngram.hpp"
#include "src/families/qwen/qwen4exp_model/rope_scaling.hpp"
#include "src/families/qwen/qwen4exp_model/weights.hpp"
#include "src/platform/os/fs.hpp"
#include "tests/families/qwen/qwen4exp/qwen4exp_test_ops.hpp"
#include "tests/support/temporary_directory.hpp"

namespace gufo::models::qwen4exp::rocm {

using core::GgmlType;

struct DeviceModelTestAccess {
  DeviceModel& model;
  std::uint64_t state;

  std::uint64_t Next() {
    // splitmix64
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  float Uniform() {  // [-1, 1)
    return static_cast<float>(Next() >> 40) / 8388608.0F - 1.0F;
  }

  void* Upload(const std::vector<std::uint8_t>& bytes) {
    void* p = nullptr;
    constexpr std::size_t kTail = 4096;
    if (hipMalloc(&p, bytes.size() + kTail) != hipSuccess ||
        hipMemcpy(p, bytes.data(), bytes.size(), hipMemcpyHostToDevice) !=
            hipSuccess ||
        hipMemset(static_cast<std::uint8_t*>(p) + bytes.size(), 0, kTail) !=
            hipSuccess)
      throw std::runtime_error("synthetic weight upload failed");
    model.allocations_.push_back(p);
    return p;
  }
  static void PutHalf(std::uint8_t* dst, float value) {
    const auto h = static_cast<_Float16>(value);
    std::memcpy(dst, &h, 2);
  }

  DeviceTensor Make(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    std::vector<std::uint8_t> bytes, std::uint32_t experts) {
    DeviceTensor t;
    t.data = Upload(bytes);
    t.type = type;
    t.rows = rows;
    t.cols = cols;
    t.experts = experts;
    if (type == GgmlType::kF16 || type == GgmlType::kBF16)
      model.max_half_cols_ = std::max<std::size_t>(model.max_half_cols_, cols);
    if (type == GgmlType::kQ8_0 && experts == 1)
      model.max_q8_cols_ = std::max<std::size_t>(model.max_q8_cols_, cols);
    return t;
  }
  DeviceTensor F32(std::uint32_t rows, std::uint32_t cols, float center,
                   float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 4);
    for (std::size_t i = 0; i < bytes.size() / 4; ++i) {
      const float v = center + spread * Uniform();
      std::memcpy(bytes.data() + 4 * i, &v, 4);
    }
    return Make(GgmlType::kF32, rows, cols, std::move(bytes), 1);
  }
  DeviceTensor Half(GgmlType type, std::uint32_t rows, std::uint32_t cols,
                    float spread) {
    std::vector<std::uint8_t> bytes(std::size_t{rows} * cols * 2);
    for (std::size_t i = 0; i < bytes.size() / 2; ++i) {
      const float v = spread * Uniform();
      if (type == GgmlType::kF16) {
        PutHalf(bytes.data() + 2 * i, v);
      } else {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        const auto bf = static_cast<std::uint16_t>(bits >> 16);
        std::memcpy(bytes.data() + 2 * i, &bf, 2);
      }
    }
    return Make(type, rows, cols, std::move(bytes), 1);
  }
  /// Uniform int8 quants have a standard deviation of about 73.
  DeviceTensor Q8(std::uint32_t rows, std::uint32_t cols,
                  std::uint32_t experts = 1, float spread = 0.0F) {
    if (spread == 0.0F)
      spread = 1.0F / std::sqrt(static_cast<float>(cols));
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 34);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 34;
      PutHalf(block, spread / 73.0F * (1.0F + 0.25F * Uniform()));
      for (int j = 0; j < 32; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8; ++k, bits >>= 8)
          block[2 + j + k] = static_cast<std::uint8_t>(
              std::max<std::int8_t>(static_cast<std::int8_t>(bits), -127));
      }
    }
    return Make(GgmlType::kQ8_0, rows, cols, std::move(bytes), experts);
  }
  /// Random 6-bit scales and minimums; dmin = 7.5 d centres the weights.
  DeviceTensor Q4K(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 260.0F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 256);
    std::vector<std::uint8_t> bytes(blocks * 144);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 144;
      PutHalf(block, d);
      PutHalf(block + 2, 7.5F * d);
      for (int j = 4; j < 144; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 144; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ4_K, rows, cols, std::move(bytes), experts);
  }
  DeviceTensor Q51(std::uint32_t rows, std::uint32_t cols,
                   std::uint32_t experts) {
    const float d = 1.0F / std::sqrt(static_cast<float>(cols)) / 9.2F;
    const std::size_t blocks = std::size_t{experts} * rows * (cols / 32);
    std::vector<std::uint8_t> bytes(blocks * 24);
    for (std::size_t b = 0; b < blocks; ++b) {
      auto* block = bytes.data() + b * 24;
      PutHalf(block, d);
      PutHalf(block + 2, -15.5F * d);
      for (int j = 4; j < 24; j += 8) {
        auto bits = Next();
        for (int k = 0; k < 8 && j + k < 24; ++k, bits >>= 8)
          block[j + k] = static_cast<std::uint8_t>(bits);
      }
    }
    return Make(GgmlType::kQ5_1, rows, cols, std::move(bytes), experts);
  }

  DeviceMixer Mixer(const Config& c, bool inject, bool q8_inject) {
    DeviceMixer m;
    m.norm = F32(1, c.HcDim(), 1.0F, 0.1F);
    m.down = Q8(c.hc_low_rank, c.HcDim());
    m.up = Q8(c.HcDim(), c.hc_low_rank);
    if (inject)
      m.inject = q8_inject ? Q8(c.hc_count, c.HcDim())
                           : F32(c.hc_count, c.HcDim(), 0.0F, 0.01F);
    return m;
  }
  void Ffn(const Config& c, DeviceLayer& l, bool q8_experts) {
    const auto e = c.num_experts;
    l.router = Half(GgmlType::kF16, e + 1, c.hidden_size, 0.05F);
    if (q8_experts) {
      l.ffn_gate_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q8(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q8(c.hidden_size, c.expert_ff, e);
    } else {
      l.ffn_gate_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_up_exps = Q4K(c.expert_ff, c.hidden_size, e);
      l.ffn_down_exps = Q51(c.hidden_size, c.expert_ff, e);
    }
    l.shexp_gate = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_up = Q8(c.shared_expert_ff, c.hidden_size);
    l.shexp_down = Q8(c.hidden_size, c.shared_expert_ff);
  }
  void Attention(const Config& c, DeviceLayer& l) {
    l.attn_qkv =
        Q8(2 * c.AttentionQDim() + 2 * c.AttentionKvDim(), c.hidden_size);
    l.attn_out = Q8(c.hidden_size, c.AttentionQDim());
    l.attn_q_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.attn_k_norm = F32(1, c.head_dim, 1.0F, 0.1F);
    l.indexer_q = Half(GgmlType::kBF16, c.indexer_heads * c.indexer_head_dim,
                       c.hidden_size, 0.05F);
    l.indexer_k =
        Half(GgmlType::kBF16, c.indexer_head_dim, c.hidden_size, 0.05F);
    l.indexer_q_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
    l.indexer_k_norm = F32(1, c.indexer_head_dim, 1.0F, 0.1F);
  }

  static std::unique_ptr<DeviceModel> Build(const Config& c) {
    std::unique_ptr<DeviceModel> m(new DeviceModel());
    DeviceModelTestAccess b{*m, 0x5EED};
    m->config_ = c;
    m->token_embd_ = b.Q8(c.vocab_size, c.hidden_size, 1, 0.05F);
    m->output_ = b.Q8(c.vocab_size, c.hidden_size);
    m->output_bytes_ = std::size_t{c.vocab_size} * (c.hidden_size / 32 * 34);
    m->hc_head_ = b.Mixer(c, false, false);
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      DeviceLayer l;
      l.linear = c.IsLinearLayer(il);
      l.hc_attn = b.Mixer(c, true, false);
      l.hc_ffn = b.Mixer(c, true, false);
      if (l.linear) {
        l.ssm_in = b.Q8(c.SsmConvChannels() + c.SsmValueDim(), c.hidden_size);
        l.ssm_alpha_beta =
            b.Half(GgmlType::kF16, 2 * c.ssm_num_v_heads, c.hidden_size, 0.05F);
        l.ssm_conv1d =
            b.F32(c.SsmConvChannels(), c.ssm_conv_kernel, 0.0F, 0.5F);
        l.ssm_dt = b.F32(1, c.ssm_num_v_heads, 0.5F, 0.5F);
        l.ssm_a = b.F32(1, c.ssm_num_v_heads, -1.25F, 0.75F);
        l.ssm_norm = b.F32(1, c.ssm_head_dim, 1.0F, 0.1F);
        l.ssm_out = b.Q8(c.hidden_size, c.SsmValueDim());
      } else {
        b.Attention(c, l);
      }
      if (c.IsPleLayer(il)) {
        l.ple_key = b.Q8(c.HcDim(), c.PleEmbeddingDim());
        l.ple_value = b.Q8(c.hidden_size, c.PleEmbeddingDim());
        l.ple_norm_key = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_query = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_norm_conv = b.F32(1, c.HcDim(), 1.0F, 0.1F);
        l.ple_conv1d = b.F32(c.HcDim(), c.ple_conv_kernel, 0.0F, 0.5F);
      }
      b.Ffn(c, l, il == 2);  // one Q8_0 expert layer, as the artifact has
      m->layers_.push_back(l);
    }
    DeviceLayer& mtp = m->mtp_;
    mtp.hc_attn = b.Mixer(c, true, true);
    mtp.hc_ffn = b.Mixer(c, true, true);
    b.Attention(c, mtp);
    b.Ffn(c, mtp, true);
    mtp.nextn_enorm = b.F32(1, c.hidden_size, 1.0F, 0.1F);
    mtp.nextn_hnorm = b.F32(1, c.HcDim(), 1.0F, 0.1F);
    mtp.nextn_fc_embedding = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_fc_hidden = b.Q8(c.hidden_size, c.hidden_size);
    mtp.nextn_head = b.Mixer(c, false, false);
    m->has_mtp_ = true;
    if (hipDeviceSynchronize() != hipSuccess)
      throw std::runtime_error("synthetic model upload failed");
    return m;
  }
};

// Test-only access: production has no switch for disabling graphs or overlap.
struct ExecutorTestAccess {
  static void EagerNext(Session& session) { session.warmed_.clear(); }
  static std::size_t Graphs(const Session& session) {
    return session.graphs_.size();
  }
  static bool Capturing(const Executor& exec) { return exec.capturing_; }
  /// Forces a decode layout; returns the one Create calibrated.
  static bool SetDecodeOverlap(const Executor& exec, bool overlap) {
    return std::exchange(const_cast<Executor&>(exec).decode_overlap_, overlap);
  }
  static void RequireIdle(const Executor& exec) {
    for (const auto stream : {exec.stream_, exec.side_stream_}) {
      hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
      if (hipStreamIsCapturing(stream, &status) != hipSuccess ||
          status != hipStreamCaptureStatusNone)
        throw std::runtime_error("failed pass left a HIP capture active");
    }
    if (exec.capturing_ || exec.side_pending_)
      throw std::runtime_error("failed pass left capture or side work pending");
  }
  static bool HasPendingPle(const Executor& exec) { return exec.ple_pending_; }
  static void PoisonShared(const Executor& exec, std::uint32_t rows) {
    if (hipMemsetAsync(exec.s_.shexp_out, 0xff,
                       std::size_t{rows} * exec.config().hidden_size * 4,
                       exec.stream_) != hipSuccess)
      throw std::runtime_error("shared-expert poison failed");
  }
  static void CheckPartialRoutes(const Executor& exec) {
    constexpr std::uint32_t rows = 128;
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count, 0.0625F);
    input.back() = std::numeric_limits<float>::quiet_NaN();
    if (hipMemcpy(exec.s_.mixed, input.data(), count * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("partial route fixture upload");
    exec.DropReadyQ8();
    exec.q8t_src_ = nullptr;
    exec.half_src_ = nullptr;
    std::string error;
    const bool ok = exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                             exec.s_.block_out, rows, &error);
    if (hipStreamSynchronize(exec.stream_) != hipSuccess)
      throw std::runtime_error("partial route fixture synchronization");
    if (ok || error.find("non-finite router logits") == std::string::npos)
      throw std::runtime_error("partial expert routing was not rejected: " +
                               error);
    RequireIdle(exec);
  }
  static void CheckMoeCapture(const Executor& exec, std::uint32_t rows,
                              bool throw_in_capture = false) {
    std::string error;
    auto session =
        exec.CreateSession(core::SessionMode::kAutoregressive, 128, &error);
    if (!session)
      throw std::runtime_error(error);
    const std::size_t count = std::size_t{rows} * exec.config().hidden_size;
    std::vector<float> input(count);
    for (std::size_t i = 0; i < count; ++i)
      input[i] = 0.1F * std::sin(static_cast<float>(i) * 0.13F);
    if (hipMemcpy(exec.s_.mixed, input.data(), count * 4,
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("MoE input upload failed");
    bool checked = false;
    const auto body = [&] {
      exec.DropReadyQ8();
      exec.q8t_src_ = nullptr;
      exec.half_src_ = nullptr;
      if (!exec.Moe(exec.model_->layers().front(), exec.s_.mixed,
                    exec.s_.block_out, rows, &error))
        throw std::runtime_error(error);
      if (exec.capturing_) {
        hipStreamCaptureStatus status = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(exec.side_stream_, &status) != hipSuccess ||
            status != (rows <= 8 && exec.decode_overlap_
                           ? hipStreamCaptureStatusActive
                           : hipStreamCaptureStatusNone))
          throw std::runtime_error("unexpected MoE overlap shape");
        checked = true;
        if (throw_in_capture)
          throw std::runtime_error("injected capture failure");
      }
      return true;
    };
    const auto read = [&](std::vector<float>& out) {
      if (hipStreamSynchronize(exec.stream_) != hipSuccess ||
          hipMemcpy(out.data(), exec.s_.block_out, count * 4,
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("MoE output download failed");
    };
    // The first pass warms the shape eagerly; the second captures and
    // launches; the third replays. Comparing the eager and replayed block
    // output catches a graph that dropped the shared expert, which poisoning
    // its scratch makes visible.
    constexpr std::uint64_t key = std::uint64_t{1} << 63;
    std::vector<float> expected(count), actual(count);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(expected);
    const auto main = exec.stream_;
    bool threw = false;
    try {
      if (!exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error(error);
    } catch (const std::runtime_error& e) {
      if (!throw_in_capture ||
          std::string_view(e.what()) != "injected capture failure")
        throw;
      threw = true;
    }
    if (!checked || threw != throw_in_capture || exec.stream_ != main)
      throw std::runtime_error("capture failure was not exercised or restored");
    RequireIdle(exec);
    if (throw_in_capture) {
      throw_in_capture = false;
      if (Graphs(*session) != 0 ||
          !exec.Run(*session, key, true, body, &error, false))
        throw std::runtime_error("capture did not recover after exception");
    }
    if (Graphs(*session) != 1)
      throw std::runtime_error("MoE capture did not install a usable graph");
    PoisonShared(exec, rows);
    if (!exec.Run(*session, key, true, body, &error, false))
      throw std::runtime_error(error);
    read(actual);
    if (std::memcmp(expected.data(), actual.data(), count * 4) != 0)
      throw std::runtime_error("MoE graph replay changed the block output");
    RequireIdle(exec);
  }
};

}  // namespace gufo::models::qwen4exp::rocm

namespace {

namespace qfn = gufo::models::qwen4exp;
namespace rocm = qfn::rocm;
using rocm::Executor;
using rocm::Session;

qfn::Config SyntheticConfig() {
  qfn::Config c;
  c.num_layers = 4;  // three DeltaNet layers, then attention
  c.num_layers_all = 5;
  c.nextn_layers = 1;
  c.hidden_size = 2560;
  c.vocab_size = 8192;
  c.context_length = 4096;
  c.rms_eps = 1e-6F;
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
  c.num_experts = 16;
  c.num_experts_used = 10;
  c.expert_ff = 640;
  c.shared_expert_ff = 640;
  c.ple_layer = 1;  // after layer 0: graphs split into prefix and suffix
  c.ple_ngram_size = 3;
  c.ple_heads_per_ngram = 8;
  c.ple_heads = 16;
  c.ple_head_dim = 160;
  c.ple_conv_kernel = 4;
  c.ple_eos_token = 8191;
  c.ple_multipliers = {1000003ULL, 998244353ULL, 1000000007ULL};
  for (std::uint32_t h = 0; h < c.ple_heads; ++h) {
    c.ple_head_offsets[h] = h * 1024;
    c.ple_head_vocab[h] = 1021;
  }
  c.ple_rows = 16 * 1024;
  return c;
}

[[noreturn]] void Throw(const std::string& what, const std::string& error) {
  throw std::runtime_error(what + ": " + error);
}

std::int32_t Argmax(std::span<const float> row) {
  return static_cast<std::int32_t>(std::max_element(row.begin(), row.end()) -
                                   row.begin());
}

void RequireExact(std::span<const float> expected,
                  std::span<const float> actual, const std::string& what) {
  const auto finite = [](float v) { return std::isfinite(v); };
  if (expected.size() != actual.size() ||
      !std::all_of(expected.begin(), expected.end(), finite) ||
      !std::all_of(actual.begin(), actual.end(), finite) ||
      std::memcmp(expected.data(), actual.data(), expected.size_bytes()) != 0)
    throw std::runtime_error(what);
}

// Each width warms, captures and replays twice with different token histories.
// Poisoning the shared output prevents an earlier eager/reference pass from
// concealing a graph that omits the shared expert. The oracle is forced eager
// without adding a production dispatch switch.
void DecodeGraphChecks(const Executor& exec) {
  using Access = rocm::ExecutorTestAccess;
  const auto& c = exec.config();
  std::string error;
  // Both decode layouts must replay exactly, whichever one Create picked.
  const bool calibrated = Access::SetDecodeOverlap(exec, false);
  std::cout << "calibrated decode overlap=" << calibrated << '\n';
  for (const bool overlap : {false, true}) {
    Access::SetDecodeOverlap(exec, overlap);
    for (const auto prompt_size : {4U, c.indexer_top_k + 8}) {
      for (std::uint32_t width = 1; width <= 8; ++width) {
        auto eager = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                        128, &error);
        auto replay = exec.CreateSession(gufo::core::SessionMode::kSpeculative,
                                         128, &error);
        if (!eager || !replay)
          Throw("graph sessions", error);
        std::vector<std::int32_t> prompt(prompt_size);
        for (std::uint32_t i = 0; i < prompt_size; ++i)
          prompt[i] = static_cast<std::int32_t>((i * 17 + 3) % c.vocab_size);
        for (auto* session : {eager.get(), replay.get()}) {
          if (!exec.Forward(*session, prompt, 0, nullptr,
                            Executor::ForwardMode::kPrefill, &error))
            Throw("graph prefill", error);
        }
        std::size_t graphs = 0;
        for (std::uint32_t pass = 0; pass < 4; ++pass) {
          std::vector<std::int32_t> tokens(width);
          for (std::uint32_t i = 0; i < width; ++i)
            tokens[i] = static_cast<std::int32_t>(
                (pass * 53 + i * 23 + prompt_size) % c.vocab_size);
          std::vector<float> expected(std::size_t{width} * c.vocab_size);
          std::vector<float> actual(expected.size());
          const auto mode = width == 1 ? Executor::ForwardMode::kDecode
                                       : Executor::ForwardMode::kVerify;
          Access::EagerNext(*eager);
          if (!exec.Forward(*eager, tokens, width, expected.data(), mode,
                            &error))
            Throw("eager graph oracle", error);
          Access::PoisonShared(exec, width);
          if (!exec.Forward(*replay, tokens, width, actual.data(), mode,
                            &error))
            Throw("graph candidate", error);
          RequireExact(
              expected, actual,
              "eager/replay logits differ: width=" + std::to_string(width) +
                  " pass=" + std::to_string(pass));
          const auto count = Access::Graphs(*replay);
          if ((pass == 0 && count != 0) || (pass == 1 && count == 0) ||
              (pass > 1 && count != graphs))
            throw std::runtime_error("fixture did not warm/capture/replay");
          graphs = count;
        }
        std::cout << "decode graph width=" << width
                  << " sparse=" << (prompt_size > c.indexer_top_k)
                  << " overlap=" << overlap << " eager/replay logits exact\n";
      }
    }
    for (const auto rows : {1U, 8U, 9U, 32U})
      Access::CheckMoeCapture(exec, rows);
    Access::CheckMoeCapture(exec, 1, true);
  }

  // Cancel the suffix capture after at least one layer has recorded MoE side
  // work (the overlapped layout is still forced). Prefix capture and
  // eager-before-capture execution stay enabled.
  auto failed =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  auto peer =
      exec.CreateSession(gufo::core::SessionMode::kAutoregressive, 128, &error);
  if (!failed || !peer)
    Throw("capture cancellation sessions", error);
  const std::array<std::int32_t, 4> prompt{3, 7, 11, 19};
  std::vector<float> expected(c.vocab_size), actual(c.vocab_size);
  const std::int32_t token = 23;
  if (!exec.Forward(*failed, prompt, 0, nullptr,
                    Executor::ForwardMode::kPrefill, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("capture cancellation warmup", error);
  unsigned captured_checks = 0;
  failed->SetCancellationCheck(
      [&] { return Access::Capturing(exec) && ++captured_checks == 3; });
  if (exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                   Executor::ForwardMode::kDecode, &error) ||
      captured_checks != 3)
    throw std::runtime_error("fixture did not cancel during capture");
  Access::RequireIdle(exec);
  failed->SetCancellationCheck({});
  failed->Reset();
  for (auto* session : {peer.get(), failed.get()}) {
    if (!exec.Forward(*session, prompt, 0, nullptr,
                      Executor::ForwardMode::kPrefill, &error))
      Throw("post-cancellation prefill", error);
  }
  if (!exec.Forward(*peer, std::span(&token, 1), 1, expected.data(),
                    Executor::ForwardMode::kDecode, &error) ||
      !exec.Forward(*failed, std::span(&token, 1), 1, actual.data(),
                    Executor::ForwardMode::kDecode, &error))
    Throw("post-cancellation decode", error);
  RequireExact(expected, actual, "cancelled capture changed reused executor");
  Access::RequireIdle(exec);
  Access::SetDecodeOverlap(exec, calibrated);
  std::cout << "capture exception/cancellation recovery exact\n";
}

/// A wide copy verification (ForwardWide) must give every row the logits of
/// consecutive verification passes of at most eight rows, and a rollback to
/// any kept prefix must continue exactly as those passes cut back at the
/// same token. Chains cross segment boundaries, end mid-segment and, from
/// the longer prompt, cross the sparse attention budget.
int WideChecks(const Executor& exec) {
  const auto vocab = exec.config().vocab_size;
  std::string error;
  int failures = 0;
  const auto prefill = [&](std::uint32_t length) {
    auto session =
        exec.CreateSession(gufo::core::SessionMode::kSpeculative, 2304, &error);
    if (!session)
      Throw("wide session", error);
    std::vector<std::int32_t> prompt(length);
    for (std::uint32_t t = 0; t < length; ++t)
      prompt[t] =
          static_cast<std::int32_t>((t * 2246822519U + 29U) % (vocab - 2));
    std::vector<float> logits(vocab);
    if (!exec.Forward(*session, prompt, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("wide prefill", error);
    return session;
  };
  // Three decode steps after the kept prefix, greedy from its last row.
  const auto continue_from = [&](Session& session, std::int32_t token) {
    std::vector<float> out;
    std::vector<float> logits(vocab);
    for (int step = 0; step < 3; ++step) {
      if (!exec.Forward(session, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("wide continuation", error);
      out.insert(out.end(), logits.begin(), logits.end());
      token = Argmax(logits);
    }
    return out;
  };
  for (const std::uint32_t prompt : {300U, 2030U}) {
    for (const std::uint32_t n : {64U, 20U, 9U}) {
      std::vector<std::int32_t> chain(n);
      for (std::uint32_t t = 0; t < n; ++t)
        chain[t] =
            static_cast<std::int32_t>((t * 40503U + prompt) % (vocab - 2));
      for (const std::uint32_t keep :
           {n, 1U, 7U, 8U, 9U, 16U, 17U, 40U, 56U, 57U, n - 1}) {
        if (keep == 0 || keep > n)
          continue;
        auto wide = prefill(prompt);
        std::vector<float> wide_rows(std::size_t{n} * vocab);
        if (!exec.ForwardWide(*wide, chain, &error) ||
            !exec.SelectBatchLogits(0, n, wide_rows.data(), &error))
          Throw("wide verification", error);
        if (keep < n && !exec.Rollback(*wide, keep, &error))
          Throw("wide rollback", error);
        // Consecutive passes of at most eight rows, the one holding the
        // last kept token cut back to it.
        auto reference = prefill(prompt);
        std::vector<float> rows;
        for (std::uint32_t first = 0; first < keep; first += 8) {
          const auto count = std::min(8U, n - first);
          std::vector<float> logits(std::size_t{count} * vocab);
          if (!exec.Forward(
                  *reference,
                  std::span<const std::int32_t>(chain).subspan(first, count),
                  count, logits.data(), Executor::ForwardMode::kVerify,
                  &error) ||
              !exec.Rollback(*reference, std::min(count, keep - first), &error))
            Throw("reference verification", error);
          rows.insert(rows.end(), logits.begin(), logits.end());
        }
        const bool same_rows =
            std::memcmp(
                rows.data(), wide_rows.data(),
                std::min(rows.size(), wide_rows.size()) * sizeof(float)) == 0;
        const auto next = Argmax(std::span<const float>(wide_rows).subspan(
            std::size_t{keep - 1} * vocab, vocab));
        const bool same_state =
            wide->position() == reference->position() &&
            continue_from(*wide, next) == continue_from(*reference, next);
        std::cout << "wide prompt=" << prompt << " rows=" << n
                  << " keep=" << keep << ": logits "
                  << (same_rows ? "exact" : "DIFFER") << ", continuation "
                  << (same_state ? "exact" : "DIFFERS") << '\n';
        failures += !same_rows + !same_state;
      }
    }
  }
  return failures == 0 ? 0 : 1;
}

void InvalidRouterChecks(Executor& exec, const rocm::DeviceModel& model) {
  const auto& config = model.config();
  const auto& router = model.layers().front().router;
  const std::vector<std::int32_t> prompt(128, 7);
  const auto prefill = [&](std::string* error, std::span<float> logits) {
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      256, error);
    if (!session)
      Throw("router regression session", *error);
    const bool ok = exec.Forward(*session, prompt, 1, logits.data(),
                                 Executor::ForwardMode::kPrefill, error);
    if (rocm::ExecutorTestAccess::HasPendingPle(exec))
      throw std::runtime_error("prefill returned with an n-gram read pending");
    return ok;
  };
  std::string error;
  std::vector<float> expected(config.vocab_size);
  std::vector<float> actual(config.vocab_size);
  if (!prefill(&error, expected) || !prefill(&error, actual))
    Throw("finite router control", error);
  RequireExact(expected, actual, "finite router controls differ");

  // A single non-finite expert logit poisons the token's softmax.
  auto* weight = const_cast<void*>(router.data);
  std::uint16_t original = 0;
  const std::uint16_t nan = 0x7e00;
  if (hipMemcpy(&original, weight, sizeof(original), hipMemcpyDeviceToHost) !=
          hipSuccess ||
      hipMemcpy(weight, &nan, sizeof(nan), hipMemcpyHostToDevice) != hipSuccess)
    throw std::runtime_error("router fixture setup");
  error.clear();
  const bool succeeded = prefill(&error, actual);
  if (hipMemcpy(weight, &original, sizeof(original), hipMemcpyHostToDevice) !=
      hipSuccess)
    throw std::runtime_error("router fixture restore");
  if (succeeded || error.find("non-finite router logits") == std::string::npos)
    Throw("non-finite router was not diagnosed before expert GEMM", error);

  error.clear();
  if (!prefill(&error, actual))
    Throw("prefill after router failure", error);
  RequireExact(expected, actual, "routing failure changed subsequent logits");
}

/// A random looped-core adapter for `c` (eight layers): core [2, 6) with
/// cross-pass mixers at steps 0 and 2, coda [6, 8), every LoRA target its
/// layer has. With `zero`, every gate and LoRA is zero: the looped walk then
/// computes what the stock one does.
std::shared_ptr<const qfn::LoopAdapter> SyntheticLoopAdapter(
    const qfn::Config& c, std::uint32_t passes, bool zero) {
  std::uint64_t state = 0x100F + passes;
  const auto uniform = [&] {  // [-1, 1), splitmix64
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= z >> 31;
    return static_cast<float>(z >> 40) / 8388608.0F - 1.0F;
  };
  const auto fill = [&](std::size_t count, float center, float spread) {
    std::vector<float> v(count);
    for (float& x : v)
      x = zero && center == 0.0F ? 0.0F : center + spread * uniform();
    return v;
  };
  auto a = std::make_shared<qfn::LoopAdapter>();
  a->shape = {c.num_layers, 2, 6, passes};
  a->coda_layers = 2;
  a->eps = 1e-6F;
  const std::uint32_t n = c.HcDim();
  const std::uint32_t rank = 32;
  a->entry.rank = rank;
  a->entry.norm_s = fill(n, 1.0F, 0.1F);
  a->entry.norm_a = fill(n, 1.0F, 0.1F);
  a->entry.entry_a =
      fill(std::size_t{rank} * 2 * n, 0.0F, 1.0F / std::sqrt(2.0F * n));
  a->entry.entry_b = fill(std::size_t{n} * rank, 0.0F, 0.05F);
  for (std::uint32_t p = 1; p < passes; ++p)
    a->entry.passes.push_back(gufo::loop::FoldWorkspaceEntryGates(
        fill(n, 0.0F, 1.0F), fill(n, 0.0F, 0.3F), false));
  a->mixer_steps = {0, 2};
  a->mixers.resize(a->shape.CoreLen());
  for (const std::uint32_t step : a->mixer_steps) {
    auto& m = a->mixers[step];
    m.rank = 16;
    m.norm = fill(n, 1.0F, 0.1F);
    m.mix_a = fill(std::size_t{m.rank} * n, 0.0F, 1.0F / std::sqrt(1.0F * n));
    m.mix_b = fill(std::size_t{n} * m.rank, 0.0F, 0.05F);
    for (std::uint32_t p = 1; p < passes; ++p)
      m.passes.push_back(gufo::loop::FoldCrossPassMixerGates(
          fill(n, 0.0F, 0.3F), fill(n, 0.0F, 0.1F), false));
  }
  // (in, out) of each target on layer `il`, or (0, 0) when it has none.
  const auto dims = [&](std::uint32_t il, qfn::LoopTarget t) {
    using T = qfn::LoopTarget;
    const bool linear = c.IsLinearLayer(il);
    const std::uint32_t h = c.hidden_size;
    switch (t) {
      case T::kGdnQkv:
        return linear ? std::pair(h, c.SsmConvChannels()) : std::pair(0U, 0U);
      case T::kGdnZ:
        return linear ? std::pair(h, c.SsmValueDim()) : std::pair(0U, 0U);
      case T::kGdnA:
      case T::kGdnB:
        return linear ? std::pair(h, c.ssm_num_v_heads) : std::pair(0U, 0U);
      case T::kGdnOut:
        return linear ? std::pair(c.SsmValueDim(), h) : std::pair(0U, 0U);
      case T::kAttnQ:
        return linear ? std::pair(0U, 0U) : std::pair(h, 2 * c.AttentionQDim());
      case T::kAttnK:
      case T::kAttnV:
        return linear ? std::pair(0U, 0U) : std::pair(h, c.AttentionKvDim());
      case T::kAttnO:
        return linear ? std::pair(0U, 0U) : std::pair(c.AttentionQDim(), h);
      case T::kRouter:
        return std::pair(h, c.num_experts);
      case T::kSharedGate:
      case T::kSharedUp:
        return std::pair(h, c.shared_expert_ff);
      case T::kSharedDown:
        return std::pair(c.shared_expert_ff, h);
    }
    return std::pair(0U, 0U);
  };
  const auto loras = [&](std::uint32_t il) {
    qfn::LoopLayerLoras set;
    if (zero)
      return set;
    for (std::size_t t = 0; t < qfn::kLoopTargetCount; ++t) {
      const auto [in, out] = dims(il, static_cast<qfn::LoopTarget>(t));
      if (in == 0)
        continue;
      auto& l = set.target[t];
      l.rank = 16;
      l.in = in;
      l.out = out;
      l.a = fill(std::size_t{l.rank} * in, 0.0F,
                 1.0F / std::sqrt(static_cast<float>(in)));
      l.b = fill(std::size_t{out} * l.rank, 0.0F, 0.05F);
    }
    return set;
  };
  for (std::uint32_t p = 1; p < passes; ++p)
    for (std::uint32_t step = 0; step < a->shape.CoreLen(); ++step)
      a->core_loras.push_back(loras(a->shape.core_start + step));
  for (std::uint32_t i = 0; i < a->coda_layers; ++i)
    a->coda_loras.push_back(loras(a->shape.core_end + i));
  return a;
}

/// The looped checks (see the file comment). Returns the failure count.
int LoopedChecks(const rocm::DeviceModel& model, qfn::NgramTable* ngram) {
  const auto& c = model.config();
  const auto vocab = c.vocab_size;
  const auto make = [&](std::shared_ptr<const qfn::LoopAdapter> loop) {
    std::string error;
    auto exec = Executor::Create(
        model, ngram,
        {.ops = &gufo::models::qwen4exp::rocm::testing::OpsForHidden(
             c.hidden_size),
         .max_batch = 512,
         .max_logit_rows = 8,
         .loop = std::move(loop)},
        &error);
    if (!exec)
      Throw("looped executor", error);
    return exec;
  };
  std::vector<std::int32_t> prompt(300);
  for (std::uint32_t t = 0; t < prompt.size(); ++t)
    prompt[t] =
        static_cast<std::int32_t>((t * 2654435761U + 11U) % (vocab - 2));
  // The prompt in `chunk`-token passes (the last row's logits), then six
  // decode steps, greedy or on `forced` tokens; every logit row in order.
  const auto run = [&](const Executor& exec, std::uint32_t chunk,
                       const std::vector<std::int32_t>* forced = nullptr) {
    std::string error;
    auto session = exec.CreateSession(gufo::core::SessionMode::kAutoregressive,
                                      1024, &error);
    if (!session)
      Throw("looped session", error);
    std::vector<float> rows(vocab);
    for (std::size_t first = 0; first < prompt.size(); first += chunk) {
      const auto count = std::min<std::size_t>(chunk, prompt.size() - first);
      const bool last = first + count == prompt.size();
      if (!exec.Forward(
              *session,
              std::span<const std::int32_t>(prompt).subspan(first, count),
              last ? 1 : 0, last ? rows.data() : nullptr,
              Executor::ForwardMode::kPrefill, &error))
        Throw("looped prefill", error);
    }
    std::vector<float> logits(vocab);
    std::int32_t token = forced != nullptr ? (*forced)[0] : Argmax(rows);
    for (std::size_t step = 0; step < 6; ++step) {
      if (!exec.Forward(*session, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("looped decode", error);
      rows.insert(rows.end(), logits.begin(), logits.end());
      token = forced != nullptr && step + 1 < forced->size()
                  ? (*forced)[step + 1]
                  : Argmax(logits);
    }
    return rows;
  };
  // Largest |a - b| and the rows whose argmax differs.
  const auto compare = [&](const std::vector<float>& a,
                           const std::vector<float>& b) {
    float worst = 0.0F;
    int argmax = 0;
    for (std::size_t r = 0; r * vocab < a.size(); ++r) {
      const auto ra = std::span<const float>(a).subspan(r * vocab, vocab);
      const auto rb = std::span<const float>(b).subspan(r * vocab, vocab);
      for (std::size_t i = 0; i < vocab; ++i)
        worst = std::max(worst, std::fabs(ra[i] - rb[i]));
      argmax += Argmax(ra) != Argmax(rb);
    }
    return std::pair(worst, argmax);
  };
  const auto exact = [](const std::vector<float>& a,
                        const std::vector<float>& b) {
    return a.size() == b.size() &&
           std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
  };
  int failures = 0;
  // The stock walk on the same model, for reference.
  auto stock = make(nullptr);
  const auto stock_rows = run(*stock, 300);
  bool stock_chunks_exact = true;
  for (const std::uint32_t chunk : {16U, 100U, 7U}) {
    const bool same = exact(run(*stock, chunk), stock_rows);
    stock_chunks_exact &= same;
    std::cout << "stock prompt in " << chunk
              << "-token passes: " << (same ? "exact" : "differs")
              << " against one pass\n";
  }
  for (const std::uint32_t passes : {2U, 3U}) {
    auto looped = make(SyntheticLoopAdapter(c, passes, false));
    std::string error;
    if (looped->CreateSession(gufo::core::SessionMode::kSpeculative, 256,
                              &error) == nullptr) {
      std::cout << "T=" << passes << " speculative session refused: " << error
                << '\n';
      ++failures;
    }
    const auto one = run(*looped, 300);
    const bool repeat = exact(run(*looped, 300), one);
    std::cout << "T=" << passes << " prefill + eager decode run twice: "
              << (repeat ? "exact" : "DIFFERS") << '\n';
    failures += !repeat;
    const auto [moved, moved_argmax] = compare(one, stock_rows);
    std::cout << "T=" << passes << " looped vs stock walk: max|d| " << moved
              << ", argmax differs in " << moved_argmax << " of 7 rows\n";
    if (moved == 0.0F) {
      std::cout << "T=" << passes << " the adapter changed nothing\n";
      ++failures;
    }
    for (const std::uint32_t chunk : {16U, 100U, 7U}) {
      const auto rows = run(*looped, chunk);
      const auto [worst, argmax] = compare(rows, one);
      const bool same = exact(rows, one);
      std::cout << "T=" << passes << " prompt in " << chunk << "-token passes: "
                << (same ? "exact"
                         : "max|d| " + std::to_string(worst) +
                               ", argmax rows " + std::to_string(argmax))
                << " against one pass\n";
      // As exact as the stock walk is.
      failures += stock_chunks_exact ? !same : argmax != 0;
    }
  }
  // All-zero gates and LoRAs: every extra pass recomputes the core from the
  // anchor, so the result is the stock walk's up to the unfused boundaries.
  // The synthetic logits are nearly flat (near-ties flip the argmax), so the
  // decode steps take the stock walk's greedy tokens on both sides.
  std::vector<std::int32_t> stock_tokens;
  for (std::size_t r = 0; r < 6; ++r)
    stock_tokens.push_back(
        Argmax(std::span<const float>(stock_rows).subspan(r * vocab, vocab)));
  auto zero = make(SyntheticLoopAdapter(c, 2, true));
  for (const std::uint32_t chunk : {300U, 7U}) {
    const auto [worst, argmax] =
        compare(run(*zero, chunk, &stock_tokens), stock_rows);
    std::cout << "zero adapter vs stock walk (prompt in " << chunk
              << "-token passes, stock tokens): max|d| " << worst
              << ", argmax differs in " << argmax << " of 7 rows\n";
    failures += worst > 0.05F;
  }
  // Batched decode: four sessions (prompts of different lengths) decode six
  // fixed tokens together in one ForwardBatch per step, then each alone,
  // once as a one-session ForwardBatch and once as the eager decode pass.
  // Each session's logit rows, in step order, per route.
  enum class Route { kTogether, kBatchOfOne, kDecode };
  const auto decode_rows = [&](const Executor& exec, Route route) {
    constexpr std::size_t kSessions = 4;
    constexpr std::size_t kSteps = 6;
    std::string error;
    std::vector<std::unique_ptr<rocm::Session>> sessions;
    std::vector<std::vector<float>> rows(kSessions);
    std::vector<float> last(vocab);
    for (std::size_t i = 0; i < kSessions; ++i) {
      auto& session = sessions.emplace_back(exec.CreateSession(
          gufo::core::SessionMode::kAutoregressive, 1024, &error));
      if (!session)
        Throw("batch session", error);
      std::vector<std::int32_t> tokens(60 + 25 * i);
      for (std::size_t t = 0; t < tokens.size(); ++t)
        tokens[t] = prompt[(t + 31 * i) % prompt.size()];
      if (!exec.Forward(*session, tokens, 1, last.data(),
                        Executor::ForwardMode::kPrefill, &error))
        Throw("batch prefill", error);
    }
    const auto token = [&](std::size_t i, std::size_t step) {
      return static_cast<std::int32_t>((step * 7919 + i * 104729 + 5) %
                                       (vocab - 2));
    };
    std::vector<float> logits(vocab);
    for (std::size_t step = 0; step < kSteps; ++step) {
      std::array<std::int32_t, kSessions> ids{};
      std::vector<Executor::BatchItem> items;
      for (std::size_t i = 0; i < kSessions; ++i) {
        ids[i] = token(i, step);
        items.push_back({sessions[i].get(), std::span(&ids[i], 1), false});
      }
      if (route == Route::kTogether && !exec.ForwardBatch(items, &error))
        Throw("batched decode", error);
      for (std::size_t i = 0; i < kSessions; ++i) {
        bool ok = true;
        if (route == Route::kTogether) {
          ok = exec.SelectBatchLogits(static_cast<std::uint32_t>(i), 1,
                                      logits.data(), &error);
        } else if (route == Route::kBatchOfOne) {
          ok = exec.ForwardBatch(std::span(&items[i], 1), &error) &&
               exec.SelectBatchLogits(0, 1, logits.data(), &error);
        } else {
          ok = exec.Forward(*sessions[i], std::span(&ids[i], 1), 1,
                            logits.data(), Executor::ForwardMode::kDecode,
                            &error);
        }
        if (!ok)
          Throw("decode step", error);
        rows[i].insert(rows[i].end(), logits.begin(), logits.end());
      }
    }
    return rows;
  };
  const auto batch_check = [&](const Executor& exec, const char* name) {
    const auto together = decode_rows(exec, Route::kTogether);
    const auto one = decode_rows(exec, Route::kBatchOfOne);
    const auto alone = decode_rows(exec, Route::kDecode);
    bool exact_one = true;
    bool exact_alone = true;
    float worst = 0.0F;
    for (std::size_t i = 0; i < together.size(); ++i) {
      exact_one &= exact(together[i], one[i]);
      exact_alone &= exact(together[i], alone[i]);
      worst = std::max(worst, compare(together[i], alone[i]).first);
    }
    std::cout << name << " 4 sessions decoding together vs each alone: "
              << (exact_one ? "exact" : "DIFFERS")
              << " against one-session batches, "
              << (exact_alone ? "exact" : "max|d| " + std::to_string(worst))
              << " against the eager decode pass\n";
    return std::pair(exact_one, exact_alone);
  };
  const auto [stock_one, stock_alone] = batch_check(*stock, "stock");
  auto batched = make(SyntheticLoopAdapter(c, 2, false));
  std::string batch_error;
  {
    auto session = batched->CreateSession(
        gufo::core::SessionMode::kSpeculative, 256, &batch_error);
    const std::int32_t id = 7;
    const Executor::BatchItem wide{session.get(), std::span(&id, 1), true};
    if (session == nullptr ||
        !batched->ForwardBatch(std::span(&wide, 1), &batch_error)) {
      std::cout << "T=2 speculative decode batch refused: " << batch_error
                << '\n';
      ++failures;
    }
  }
  const auto [loop_one, loop_alone] = batch_check(*batched, "T=2");
  // As exact as the stock walk is: by construction the loop operators and
  // LoRAs are row-independent.
  failures += (stock_one && !loop_one) + (stock_alone && !loop_alone);
  return failures;
}

bool SameBits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

/// Rows of `vocab` logits whose argmax differs (-1 for different sizes).
int ArgmaxDiffs(const std::vector<float>& a, const std::vector<float>& b,
                std::uint32_t vocab) {
  if (a.size() != b.size())
    return -1;
  int rows = 0;
  for (std::size_t r = 0; r * vocab < a.size(); ++r)
    rows += Argmax(std::span<const float>(a).subspan(r * vocab, vocab)) !=
            Argmax(std::span<const float>(b).subspan(r * vocab, vocab));
  return rows;
}

float MaxDiff(const std::vector<float>& a, const std::vector<float>& b) {
  float worst = a.size() == b.size() ? 0.0F
                                     : std::numeric_limits<float>::infinity();
  for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
    worst = std::max(worst, std::fabs(a[i] - b[i]));
  return worst;
}

/// Speculative decoding on a looped executor (T=2): MTP drafts verified
/// through every pass. Each comparison holds the looped walk to what the
/// stock walk on the same model gives: exact where the stock walk is exact,
/// the same argmax in every row where it is not. Returns the failure count.
int LoopedSpeculationChecks(const rocm::DeviceModel& model,
                            qfn::NgramTable* ngram) {
  const auto& c = model.config();
  const auto vocab = c.vocab_size;
  const auto make = [&](std::shared_ptr<const qfn::LoopAdapter> loop) {
    std::string error;
    auto exec = Executor::Create(
        model, ngram,
        {.ops = &gufo::models::qwen4exp::rocm::testing::OpsForHidden(
             c.hidden_size),
         .max_batch = 2048,
         .max_logit_rows = 64,
         .max_speculative = 8,
         .loop = std::move(loop)},
        &error);
    if (!exec)
      Throw("speculative executor", error);
    return exec;
  };
  auto stock = make(nullptr);
  auto looped = make(SyntheticLoopAdapter(c, 2, false));
  if (!looped->has_mtp() || looped->max_copy_rows() == 0) {
    std::cout << "looped executor has no speculative route (mtp="
              << looped->has_mtp() << ", copy rows "
              << looped->max_copy_rows() << ")\n";
    return 1;
  }
  int failures = 0;
  // Failure unless the looped pair is as close as the stock pair.
  const auto judge = [&](const std::string& what,
                         const std::vector<float>& stock_a,
                         const std::vector<float>& stock_b,
                         const std::vector<float>& loop_a,
                         const std::vector<float>& loop_b) {
    const bool stock_exact = SameBits(stock_a, stock_b);
    const bool loop_exact = SameBits(loop_a, loop_b);
    const int argmax = ArgmaxDiffs(loop_a, loop_b, vocab);
    const bool ok = stock_exact ? loop_exact : argmax == 0;
    std::cout << what << ": stock "
              << (stock_exact ? "exact"
                              : "max|d| " + std::to_string(MaxDiff(stock_a,
                                                                   stock_b)))
              << ", looped "
              << (loop_exact ? "exact"
                             : "max|d| " +
                                   std::to_string(MaxDiff(loop_a, loop_b)) +
                                   " argmax rows " + std::to_string(argmax))
              << (ok ? "" : "  FAIL") << '\n';
    failures += !ok;
  };

  std::vector<std::int32_t> prompt(300);
  for (std::uint32_t t = 0; t < prompt.size(); ++t)
    prompt[t] =
        static_cast<std::int32_t>((t * 2654435761U + 11U) % (vocab - 2));
  std::vector<std::int32_t> chain(8);
  for (std::uint32_t t = 0; t < chain.size(); ++t)
    chain[t] = static_cast<std::int32_t>((t * 40503U + 977U) % (vocab - 2));
  const auto session = [&](const Executor& exec,
                           std::span<const std::int32_t> tokens) {
    std::string error;
    auto s = exec.CreateSession(gufo::core::SessionMode::kSpeculative, 1024,
                                &error);
    if (!s)
      Throw("speculative session", error);
    std::vector<float> logits(vocab);
    if (!exec.Forward(*s, tokens, 1, logits.data(),
                      Executor::ForwardMode::kPrefill, &error))
      Throw("speculative prefill", error);
    return s;
  };
  // `steps` greedy one-row decodes from `token`; every logit row.
  const auto decode = [&](const Executor& exec, Session& s,
                          std::int32_t token, int steps) {
    std::string error;
    std::vector<float> rows;
    std::vector<float> logits(vocab);
    for (int step = 0; step < steps; ++step) {
      if (!exec.Forward(s, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("speculative decode", error);
      rows.insert(rows.end(), logits.begin(), logits.end());
      token = Argmax(logits);
    }
    return rows;
  };
  // Decodes `tokens` one row at a time; every logit row.
  const auto decode_tokens = [&](const Executor& exec, Session& s,
                                 std::span<const std::int32_t> tokens) {
    std::string error;
    std::vector<float> rows;
    std::vector<float> logits(vocab);
    for (const std::int32_t token : tokens) {
      if (!exec.Forward(s, std::span<const std::int32_t>(&token, 1), 1,
                        logits.data(), Executor::ForwardMode::kDecode, &error))
        Throw("token decode", error);
      rows.insert(rows.end(), logits.begin(), logits.end());
    }
    return rows;
  };
  const auto verify = [&](const Executor& exec, Session& s,
                          std::span<const std::int32_t> tokens) {
    std::string error;
    std::vector<float> rows(tokens.size() * vocab);
    if (!exec.Forward(s, tokens, static_cast<std::uint32_t>(tokens.size()),
                      rows.data(), Executor::ForwardMode::kVerify, &error))
      Throw("verification", error);
    return rows;
  };

  // 1. A k-row verification against k one-row decodes of the same tokens.
  for (const std::uint32_t k : {2U, 5U, 8U}) {
    const auto pair = [&](const Executor& exec) {
      auto a = session(exec, prompt);
      auto b = session(exec, prompt);
      const auto tokens = std::span<const std::int32_t>(chain).first(k);
      return std::pair(verify(exec, *a, tokens),
                       decode_tokens(exec, *b, tokens));
    };
    const auto [sv, sd] = pair(*stock);
    const auto [lv, ld] = pair(*looped);
    judge("verify " + std::to_string(k) + " rows vs " + std::to_string(k) +
              " decodes",
          sv, sd, lv, ld);
  }

  // 2. An eight-row verification cut back to every keep point (a draft
  // rejected there), then three greedy steps: against the kept tokens
  // decoded one row at a time, and against a verification of only the
  // kept tokens, followed by the same steps. Every (layer, pass) slot the
  // rollback restores feeds those steps.
  for (std::uint32_t keep = 1; keep <= 8; ++keep) {
    const auto rows = [&](const Executor& exec) {
      std::string error;
      auto cut = session(exec, prompt);
      const auto all = verify(exec, *cut, chain);
      if (keep < chain.size() && !exec.Rollback(*cut, keep, &error))
        Throw("rollback", error);
      const auto next = Argmax(
          std::span<const float>(all).subspan(std::size_t{keep - 1} * vocab,
                                              vocab));
      auto stepwise = session(exec, prompt);
      decode_tokens(exec, *stepwise,
                    std::span<const std::int32_t>(chain).first(keep));
      auto short_verify = session(exec, prompt);
      verify(exec, *short_verify,
             std::span<const std::int32_t>(chain).first(keep));
      return std::tuple(decode(exec, *cut, next, 3),
                        decode(exec, *stepwise, next, 3),
                        decode(exec, *short_verify, next, 3));
    };
    const auto [s_cut, s_step, s_short] = rows(*stock);
    const auto [l_cut, l_step, l_short] = rows(*looped);
    const auto label = "keep " + std::to_string(keep) + " of 8: rollback vs ";
    judge(label + "one-row decodes", s_cut, s_step, l_cut, l_step);
    judge(label + "verifying only the kept rows", s_cut, s_short, l_cut,
          l_short);
  }

  // 3. The wide copy verification (64 rows in eight-row segments) and its
  // rollback at every segment edge, on the looped executor.
  {
    const int wide = WideChecks(*looped);
    std::cout << "looped wide verification: "
              << (wide == 0 ? "matches eight-row passes" : "FAIL") << '\n';
    failures += wide != 0;
  }

  // 4. Four sessions verify three rows each in one ForwardBatch (twelve
  // rows: the looped walk's LoRAs on the batched route above eight rows),
  // then each is cut back to its own keep point and decodes three greedy
  // steps; against the same done one session at a time.
  {
    constexpr std::size_t kSessions = 4;
    constexpr std::uint32_t kRows = 3;
    const auto run = [&](const Executor& exec, bool together) {
      std::string error;
      std::vector<std::unique_ptr<rocm::Session>> sessions;
      std::array<std::vector<std::int32_t>, kSessions> drafts;
      std::vector<Executor::BatchItem> items;
      for (std::size_t i = 0; i < kSessions; ++i) {
        std::vector<std::int32_t> tokens(60 + 25 * i);
        for (std::size_t t = 0; t < tokens.size(); ++t)
          tokens[t] = prompt[(t + 31 * i) % prompt.size()];
        sessions.push_back(session(exec, tokens));
        for (std::uint32_t r = 0; r < kRows; ++r)
          drafts[i].push_back(static_cast<std::int32_t>(
              (r * 7919 + i * 104729 + 5) % (vocab - 2)));
        items.push_back({sessions[i].get(), drafts[i], true});
      }
      std::vector<std::vector<float>> rows(kSessions);
      for (std::size_t i = 0; i < kSessions; ++i)
        rows[i].resize(std::size_t{kRows} * vocab);
      if (together) {
        if (!exec.ForwardBatch(items, &error))
          Throw("batched verification", error);
        for (std::size_t i = 0; i < kSessions; ++i)
          if (!exec.SelectBatchLogits(static_cast<std::uint32_t>(i * kRows),
                                      kRows, rows[i].data(), &error))
            Throw("batched verification rows", error);
      } else {
        for (std::size_t i = 0; i < kSessions; ++i)
          if (!exec.ForwardBatch(std::span(&items[i], 1), &error) ||
              !exec.SelectBatchLogits(0, kRows, rows[i].data(), &error))
            Throw("one-session verification", error);
      }
      std::vector<float> out;
      for (std::size_t i = 0; i < kSessions; ++i) {
        const auto keep = static_cast<std::uint32_t>(1 + i % kRows);
        if (keep < kRows && !exec.Rollback(*sessions[i], keep, &error))
          Throw("batched rollback", error);
        const auto next =
            Argmax(std::span<const float>(rows[i]).subspan(
                std::size_t{keep - 1} * vocab, vocab));
        out.insert(out.end(), rows[i].begin(), rows[i].end());
        const auto steps = decode(exec, *sessions[i], next, 3);
        out.insert(out.end(), steps.begin(), steps.end());
      }
      return out;
    };
    judge("4 sessions x 3 rows verified together vs one at a time",
          run(*stock, true), run(*stock, false), run(*looped, true),
          run(*looped, false));
  }

  // 5. The draft block reads the looped trunk's final residual and keeps
  // its own weights: (a) given the same hidden row, the looped executor's
  // draft block computes exactly what the stock one does (no loop LoRA leaks
  // into it); (b) drafts after a looped verification repeat exactly;
  // (c) two sessions' drafts through MtpForwardBatch + MtpHeads equal
  // MtpForward one session at a time.
  {
    std::string error;
    std::vector<float> hidden(c.HcDim());
    std::uint64_t state = 0x5EED;
    for (float& v : hidden) {
      std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
      z ^= z >> 31;
      v = static_cast<float>(z >> 40) / 8388608.0F - 1.0F;
    }
    float* device = nullptr;
    if (hipMalloc(&device, hidden.size() * sizeof(float)) != hipSuccess ||
        hipMemcpy(device, hidden.data(), hidden.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      throw std::runtime_error("draft input setup");
    const auto head = [&](const Executor& exec) {
      auto s = exec.CreateSession(gufo::core::SessionMode::kSpeculative, 64,
                                  &error);
      if (!s)
        Throw("draft session", error);
      std::vector<std::int32_t> tokens;
      std::int32_t token = 42;
      for (int step = 0; step < 4; ++step) {
        std::int32_t next = -1;
        if (!exec.MtpForward(*s, std::span<const std::int32_t>(&token, 1),
                             step == 0 ? 0 : -1, {.token = &next}, &error,
                             step == 0 ? device : nullptr))
          Throw("draft step", error);
        tokens.push_back(next);
        token = next;
      }
      return tokens;
    };
    const auto stock_tokens = head(*stock);
    const auto loop_tokens = head(*looped);
    hipFree(device);
    const bool same_block = stock_tokens == loop_tokens;
    std::cout << "draft block on one hidden row, looped vs stock executor: "
              << (same_block ? "same 4 drafts" : "DIFFERENT drafts  FAIL")
              << '\n';
    failures += !same_block;

    const auto drafts = [&](const Executor& exec) {
      auto s = session(exec, prompt);
      const auto rows =
          verify(exec, *s, std::span<const std::int32_t>(chain).first(4));
      if (!exec.Rollback(*s, 4, &error))
        Throw("draft rollback", error);
      std::vector<std::int32_t> in(chain.begin() + 1, chain.begin() + 4);
      in.push_back(Argmax(
          std::span<const float>(rows).subspan(std::size_t{3} * vocab, vocab)));
      std::vector<std::int32_t> out;
      std::int32_t token = -1;
      if (!exec.MtpForward(*s, in, 0, {.token = &token}, &error))
        Throw("draft catch-up", error);
      out.push_back(token);
      for (int step = 0; step < 3; ++step) {
        const std::int32_t previous = token;
        if (!exec.MtpForward(*s, std::span<const std::int32_t>(&previous, 1),
                             -1, {.token = &token}, &error))
          Throw("draft chain", error);
        out.push_back(token);
      }
      return out;
    };
    const auto first = drafts(*looped);
    const bool repeat = drafts(*looped) == first;
    std::cout << "looped drafts after a verification, run twice: "
              << (repeat ? "exact" : "DIFFER  FAIL") << " (looped "
              << (drafts(*stock) == first ? "same as" : "differs from")
              << " stock)\n";
    failures += !repeat;

    std::array<std::unique_ptr<rocm::Session>, 2> batched;
    std::array<std::unique_ptr<rocm::Session>, 2> serial;
    std::array<std::vector<std::int32_t>, 2> tokens;
    std::array<Executor::MtpBatchItem, 2> items;
    std::array<gufo::models::qwen4exp::MtpCandidateLogits, 2> expected;
    std::array<gufo::models::qwen4exp::MtpCandidateLogits, 2> actual;
    std::array<Executor::MtpHeadItem, 2> heads;
    bool same = true;
    // As mtp_audit does: each session keeps its own trunk rows, so the
    // serial drafts run right after their verification and the batched
    // ones after all of them.
    for (std::size_t i = 0; i < 2; ++i) {
      tokens[i].assign(chain.begin() + i, chain.begin() + i + 2 + 3 * i);
      batched[i] = session(*looped, prompt);
      serial[i] = session(*looped, prompt);
      for (auto* s : {batched[i].get(), serial[i].get()}) {
        verify(*looped, *s, tokens[i]);
        if (!looped->Rollback(*s, static_cast<std::uint32_t>(tokens[i].size()),
                              &error))
          Throw("draft batch rollback", error);
      }
      if (!looped->MtpForward(*serial[i], tokens[i], 0,
                              {.candidates = &expected[i]}, &error))
        Throw("serial draft", error);
      items[i] = {batched[i].get(), tokens[i], 0};
      heads[i] = {batched[i].get(), {.candidates = &actual[i]}};
    }
    if (!looped->MtpForwardBatch(items, &error) ||
        !looped->MtpHeads(heads, &error))
      Throw("batched drafts", error);
    for (std::size_t i = 0; i < 2; ++i)
      same &= actual[i].ids == expected[i].ids &&
              actual[i].logits == expected[i].logits;
    std::cout << "looped drafts, MtpForwardBatch + MtpHeads vs MtpForward: "
              << (same ? "exact" : "DIFFER  FAIL") << '\n';
    failures += !same;
  }
  return failures;
}

}  // namespace

int main(int argc, char** argv) {
  const bool graph_only =
      argc == 2 && std::string_view(argv[1]) == "--decode-graph-only";
  const bool router_only =
      argc == 2 && std::string_view(argv[1]) == "--invalid-router-only";
  const bool looped = argc == 2 && std::string_view(argv[1]) == "--looped";
  const bool focused = graph_only || router_only;
  if (argc != 1 && !focused && !looped)
    return 2;
  try {
    auto config = SyntheticConfig();
    if (looped) {
      config.num_layers = 8;  // core [2, 6) after the PLE layer, coda [6, 8)
      config.num_layers_all = 9;
    }
    if (focused) {
      config.vocab_size = 256;
      config.ple_eos_token = 255;
      config.indexer_top_k = 64;
    }
    auto model = rocm::DeviceModelTestAccess::Build(config);
    std::string error;
    if (!focused && !looped &&
        !model->SetDraftVocab(2048, {8000, 8001}, &error))
      Throw("draft vocabulary", error);
    // The n-gram rows come from a BF16 table file, as from the artifact.
    TemporaryDirectory temp("qfn-wide-verification");
    const auto path = temp.path() / "ngram.bin";
    {
      rocm::DeviceModelTestAccess rng{*model, 0xB16};
      std::vector<std::uint16_t> rows(config.ple_rows * config.ple_head_dim);
      for (auto& v : rows) {
        const float f = 0.1F * rng.Uniform();
        std::uint32_t bits = 0;
        std::memcpy(&bits, &f, 4);
        v = static_cast<std::uint16_t>(bits >> 16);
      }
      std::ofstream out(path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(rows.data()),
                static_cast<std::streamsize>(rows.size() * 2));
      if (!out)
        throw std::runtime_error("n-gram table write");
    }
    const auto file = gufo::platform::OpenReadFile(path);
    auto ngram =
        qfn::NgramTable::Open(file, 0, config.ple_rows, config.ple_head_dim,
                              gufo::core::GgmlType::kBF16, &error);
    gufo::platform::CloseFile(file);
    if (!ngram)
      Throw("n-gram table", error);
    if (looped) {
      const int failures = LoopedChecks(*model, ngram.get()) +
                           LoopedSpeculationChecks(*model, ngram.get());
      if (failures != 0) {
        std::cerr << failures << " looped check(s) failed\n";
        return 1;
      }
      std::cout << "looped walk checks passed\n";
      return 0;
    }
    // A whole 2,030-token prompt in one pass needs the wide scratch. The
    // focused graph regression needs only short prompts around a small budget.
    auto exec = Executor::Create(
        *model, ngram.get(),
        {.ops = &gufo::models::qwen4exp::rocm::testing::OpsForHidden(
             config.hidden_size),
         .max_batch = focused ? 128U : 2048U,
         .max_logit_rows = 8,
         .max_speculative = 8},
        &error);
    if (!exec)
      Throw("executor", error);
    if (router_only) {
      InvalidRouterChecks(*exec, *model);
      rocm::ExecutorTestAccess::CheckPartialRoutes(*exec);
      std::cout << "invalid expert routing rejected before GEMM\n";
      return 0;
    }
    if (graph_only) {
      DecodeGraphChecks(*exec);
      return 0;
    }
    if (WideChecks(*exec) != 0)
      return 1;
    std::cout << "wide verification matches eight-row passes\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}

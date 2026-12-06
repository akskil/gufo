#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/executor.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/executor_internal.hpp"
#include "src/families/qwen/qwen4exp_engine/rocm/loop_kernels.hpp"

namespace gufo::models::qwen4exp::rocm {

// Executor's looped-core adapter: the looped walk's boundary operators
// (anchor and core-output rows, workspace entry, cross-pass mixers) on the
// materialized residual, and the per-visit LoRA deltas the layer code adds
// on its unfused routes. Every operator is FP32 and row independent
// (loop_kernels.hpp), so a prompt gives the same rows at any chunk width.

namespace {

/// One LoRA on the device: a [rank][in], b [out][rank] (folded).
struct DeviceLowRank {
  const float* a{nullptr};
  const float* b{nullptr};
  std::uint32_t rank{0};
  std::uint32_t in{0};
  std::uint32_t out{0};
};

/// Host staging of the adapter's tensors in one buffer; pointer fields are
/// filled in once the device copy exists.
class Staging {
public:
  void Add(const std::vector<float>& v, const float** field) {
    // 256-byte aligned blocks.
    offset_ = (offset_ + 63) / 64 * 64;
    fixups_.emplace_back(field, offset_);
    data_.resize(offset_ + v.size());
    std::copy(v.begin(), v.end(), data_.begin() + offset_);
    offset_ += v.size();
  }
  [[nodiscard]] const std::vector<float>& data() const noexcept {
    return data_;
  }
  void Resolve(const float* base) const {
    for (const auto& [field, offset] : fixups_)
      *field = base + offset;
  }

private:
  std::vector<float> data_;
  std::size_t offset_{0};
  std::vector<std::pair<const float**, std::size_t>> fixups_;
};

}  // namespace

struct Executor::LoopVisitLoras {
  std::array<DeviceLowRank, kLoopTargetCount> target{};
};

struct Executor::LoopDevice {
  struct Mixer {
    std::uint32_t rank{0};
    const float* norm{nullptr};
    const float* a{nullptr};
    const float* b{nullptr};
    std::vector<const float*> g;   ///< [passes - 1]
    std::vector<const float*> dk;  ///< [passes - 1]
  };
  std::uint32_t streams{1};
  std::uint32_t width{0};  ///< HcDim
  float eps{0.0F};
  // Workspace entry.
  std::uint32_t entry_rank{0};
  const float* norm_s{nullptr};
  const float* norm_a{nullptr};
  const float* entry_a{nullptr};
  const float* entry_b{nullptr};
  std::vector<const float*> gs;  ///< [passes - 1]
  std::vector<const float*> gm;  ///< [passes - 1]
  std::vector<Mixer> mixers;     ///< [core_len]; rank 0 = none
  /// One per checkpoint LoRA set: core sets in LoopAdapter order, then coda.
  std::vector<LoopVisitLoras> sets;
  /// [visits]: the set of each visit, or null for a visit without LoRAs.
  std::vector<const LoopVisitLoras*> visit;
  // Row scratch ([rows][...]).
  std::uint32_t rows{0};
  float* anchor{nullptr};    ///< [rows][width]
  float* m_prev{nullptr};    ///< [rows][width]
  float* inv_a{nullptr};     ///< [rows][streams]
  float* rms_a{nullptr};     ///< [rows][streams]
  float* inv_m{nullptr};     ///< [rows][streams]
  float* low{nullptr};       ///< [rows][entry / mixer rank]
  float* lora_low{nullptr};  ///< [rows][LoRA rank]
};

bool Executor::LoopRefuses(const char* what, std::string* error_msg) const {
  if (options_.loop == nullptr)
    return false;
  AssignError(error_msg, std::string("a looped-core adapter is loaded: ") +
                             what + " are not supported with it");
  return true;
}

bool Executor::PrepareLoop(std::string* error_msg) {
  const LoopAdapter& a = *options_.loop;
  const Config& c = config();
  if (options_.stages != nullptr) {
    AssignError(error_msg,
                "a looped-core adapter runs only with the GGUF stages");
    return false;
  }
  if (dflash2()) {
    AssignError(error_msg, "a looped-core adapter excludes DFlash2");
    return false;
  }
  if (a.delta_rms_match) {
    AssignError(error_msg,
                "the delta_rms_match loop operators are not implemented on "
                "the GPU");
    return false;
  }
  if (a.cd.omega != 0.0F) {
    AssignError(error_msg, "LoopCD (omega != 0) is not implemented on the GPU");
    return false;
  }
  const std::uint32_t width = c.HcDim();
  const std::uint32_t extra = a.shape.passes - 1;
  if (a.entry.norm_s.size() != width || a.entry.norm_a.size() != width ||
      a.entry.rank == 0 || a.entry.passes.size() != extra ||
      a.mixers.size() != a.shape.CoreLen()) {
    AssignError(error_msg, "loop adapter does not match the model width");
    return false;
  }
  try {
    schedule_ = VisitSchedule::Looped(c, a.shape, a.mixer_steps);
  } catch (const std::exception& error) {
    AssignError(error_msg, std::string("looped walk: ") + error.what());
    return false;
  }
  // No wide scratch arena: the anchor and core-output rows are sized for
  // the widest pass, which kLoopMaxRows bounds.
  options_.max_batch = std::min(options_.max_batch, kLoopMaxRows);
  options_.narrow_batch = 0;
  return true;
}

bool Executor::UploadLoop(std::string* error_msg) {
  const LoopAdapter& a = *options_.loop;
  const Config& c = config();
  auto d = std::make_shared<LoopDevice>();
  d->streams = c.hc_count;
  d->width = c.HcDim();
  d->eps = a.eps;
  const std::uint32_t extra = a.shape.passes - 1;
  Staging staging;
  d->entry_rank = a.entry.rank;
  staging.Add(a.entry.norm_s, &d->norm_s);
  staging.Add(a.entry.norm_a, &d->norm_a);
  staging.Add(a.entry.entry_a, &d->entry_a);
  staging.Add(a.entry.entry_b, &d->entry_b);
  d->gs.resize(extra);
  d->gm.resize(extra);
  for (std::uint32_t p = 0; p < extra; ++p) {
    staging.Add(a.entry.passes[p].gs, &d->gs[p]);
    staging.Add(a.entry.passes[p].gm, &d->gm[p]);
  }
  std::uint32_t low_rank = a.entry.rank;
  d->mixers.resize(a.mixers.size());
  for (std::size_t step = 0; step < a.mixers.size(); ++step) {
    const auto& m = a.mixers[step];
    auto& dm = d->mixers[step];
    if (m.empty())
      continue;
    if (m.norm.size() != d->width || m.passes.size() != extra) {
      AssignError(error_msg, "loop mixer does not match the model width");
      return false;
    }
    dm.rank = m.rank;
    low_rank = std::max(low_rank, m.rank);
    staging.Add(m.norm, &dm.norm);
    staging.Add(m.mix_a, &dm.a);
    staging.Add(m.mix_b, &dm.b);
    dm.g.resize(extra);
    dm.dk.resize(extra);
    for (std::uint32_t p = 0; p < extra; ++p) {
      staging.Add(m.passes[p].g, &dm.g[p]);
      staging.Add(m.passes[p].dk, &dm.dk[p]);
    }
  }
  // LoRA sets: core sets [(pass - 1) * core_len + step], then coda layers.
  const std::size_t core_sets = a.core_loras.size();
  d->sets.resize(core_sets + a.coda_loras.size());
  std::uint32_t lora_rank = 1;
  for (std::size_t i = 0; i < d->sets.size(); ++i) {
    const LoopLayerLoras& host =
        i < core_sets ? a.core_loras[i] : a.coda_loras[i - core_sets];
    for (std::size_t t = 0; t < kLoopTargetCount; ++t) {
      const loop::LowRankDelta& l = host.target[t];
      if (l.empty())
        continue;
      DeviceLowRank& dl = d->sets[i].target[t];
      dl.rank = l.rank;
      dl.in = l.in;
      dl.out = l.out;
      lora_rank = std::max(lora_rank, l.rank);
      staging.Add(l.a, &dl.a);
      staging.Add(l.b, &dl.b);
    }
  }
  const auto& schedule = schedule_;
  d->visit.assign(schedule.size(), nullptr);
  for (std::uint32_t v = 0; v < schedule.size(); ++v) {
    const auto& visit = schedule[v];
    const LoopLayerLoras* host = nullptr;
    std::size_t set = 0;
    if (visit.pass > 0) {
      const auto step = static_cast<std::uint32_t>(visit.core_step);
      host = &a.Core(visit.pass, step);
      set = std::size_t{visit.pass - 1} * a.shape.CoreLen() + step;
    } else if (const LoopLayerLoras* coda = a.Coda(visit.layer)) {
      host = coda;
      set = core_sets + (visit.layer - a.shape.core_end);
    }
    if (host != nullptr && host->Count() != 0)
      d->visit[v] = &d->sets[set];
  }
  auto& allocations = allocations_;
  auto* weights = Alloc<float>(allocations, staging.data().size(), error_msg);
  if (weights == nullptr ||
      !Check(hipMemcpy(weights, staging.data().data(),
                       staging.data().size() * sizeof(float),
                       hipMemcpyHostToDevice),
             "loop adapter upload", error_msg))
    return false;
  staging.Resolve(weights);
  const std::size_t rows = options_.max_batch;
  d->rows = options_.max_batch;
  const std::size_t width = d->width;
  const std::size_t streams = d->streams;
  float* scratch = Alloc<float>(
      allocations, rows * (2 * width + 3 * streams + low_rank + lora_rank),
      error_msg);
  if (scratch == nullptr)
    return false;
  d->anchor = scratch;
  d->m_prev = d->anchor + rows * width;
  d->inv_a = d->m_prev + rows * width;
  d->rms_a = d->inv_a + rows * streams;
  d->inv_m = d->rms_a + rows * streams;
  d->low = d->inv_m + rows * streams;
  d->lora_low = d->low + rows * low_rank;
  loop_dev_ = std::move(d);
  return true;
}

bool Executor::LoopBefore(std::uint32_t visit, std::uint32_t n,
                          std::string* error_msg) const {
  const LoopDevice& d = *loop_dev_;
  const auto& v = schedule_[visit];
  visit_lora_ = d.visit[visit];
  if (n > d.rows) {
    AssignError(error_msg, "looped pass exceeds the loop scratch rows");
    return false;
  }
  const std::uint32_t width = d.width;
  const std::uint32_t streams = d.streams;
  if (schedule_.SavesAnchorBefore(visit)) {
    if (!Check(hipMemcpyAsync(d.anchor, s_.res,
                              std::size_t{n} * width * sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               "loop anchor", error_msg))
      return false;
    LoopStreamRms(d.anchor, width, n, width, streams, d.eps, d.inv_a, d.rms_a,
                  stream_);
  }
  bool rewritten = false;
  if (schedule_.EntersBefore(visit)) {
    const std::uint32_t p = v.pass - 1;
    const LoopDownInput in[2] = {
        {d.m_prev, width, width, d.inv_m, d.norm_s, streams},
        {d.anchor, width, width, d.inv_a, d.norm_a, streams}};
    LoopDown(in, 2, d.entry_a, d.entry_rank, d.low, n, stream_);
    LoopEntryCombine(d.anchor, d.m_prev, d.inv_m, d.rms_a, d.norm_s, d.entry_b,
                     d.low, d.entry_rank, d.gs[p], d.gm[p], s_.res, width, n,
                     width, streams, stream_);
    rewritten = true;
  }
  if (schedule_.MixesBefore(visit)) {
    const auto& m = d.mixers[static_cast<std::size_t>(v.core_step)];
    if (m.rank != 0) {
      const std::uint32_t p = v.pass - 1;
      const LoopDownInput in{d.m_prev, width, width, d.inv_m, m.norm, streams};
      LoopDown(&in, 1, m.a, m.rank, d.low, n, stream_);
      LoopMixerCombine(s_.res, width, m.b, d.low, m.rank, m.g[p], m.dk[p], n,
                       width, stream_);
      rewritten = true;
    }
  }
  if (rewritten) {
    // Nothing staged from the old residual rows may be reused.
    if (q8t_src_ == s_.res)
      q8t_src_ = nullptr;
    if (half_src_ == s_.res)
      half_src_ = nullptr;
    DropReadyQ8();
  }
  return Check(hipGetLastError(), "loop operators", error_msg);
}

bool Executor::LoopAfter(std::uint32_t visit, std::uint32_t n,
                         std::string* error_msg) const {
  visit_lora_ = nullptr;
  if (!schedule_.SavesCoreAfter(visit))
    return true;
  const LoopDevice& d = *loop_dev_;
  if (!Check(hipMemcpyAsync(d.m_prev, s_.res,
                            std::size_t{n} * d.width * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             "loop core output", error_msg))
    return false;
  LoopStreamRms(d.m_prev, d.width, n, d.width, d.streams, d.eps, d.inv_m,
                nullptr, stream_);
  return Check(hipGetLastError(), "loop core output", error_msg);
}

bool Executor::HasLora(LoopTarget t) const noexcept {
  return visit_lora_ != nullptr &&
         visit_lora_->target[static_cast<std::size_t>(t)].rank != 0;
}

void Executor::AddLora(LoopTarget t, const float* x, std::uint32_t ldx,
                       float* y, std::uint32_t ldy, std::uint32_t n) const {
  if (!HasLora(t))
    return;
  const DeviceLowRank& l = visit_lora_->target[static_cast<std::size_t>(t)];
  const LoopDownInput in{x, ldx, l.in};
  LoopDown(&in, 1, l.a, l.rank, loop_dev_->lora_low, n, stream_);
  LoopUpAdd(l.b, loop_dev_->lora_low, l.rank, y, ldy, l.out, n, stream_);
  // Staged copies of y (F16, tiled or decode Q8 rows) are stale now.
  if (q8t_src_ == y)
    q8t_src_ = nullptr;
  if (half_src_ == y)
    half_src_ = nullptr;
  if (xn_q8_ready_.src == y)
    xn_q8_ready_ = {};
  if (mixed_q8_ready_.src == y)
    mixed_q8_ready_ = {};
}

bool Executor::LoopSharedExpertRows(const DeviceLayer& l, const float* x,
                                    std::uint32_t n,
                                    std::string* error_msg) const {
  const Config& c = config();
  const std::uint32_t ff = l.shexp_gate.rows;
  // gate -> shexp_up, up -> shexp_gate, then Swiglu in place in shexp_up
  // (the operand order GatedDense uses), then the down projection.
  if (!Dense(l.shexp_gate, x, s_.shexp_up, n, error_msg))
    return false;
  AddLora(LoopTarget::kSharedGate, x, c.hidden_size, s_.shexp_up, ff, n);
  if (!Dense(l.shexp_up, x, s_.shexp_gate, n, error_msg))
    return false;
  AddLora(LoopTarget::kSharedUp, x, c.hidden_size, s_.shexp_gate, ff, n);
  Swiglu(s_.shexp_up, s_.shexp_gate, std::size_t{n} * ff, stream_);
  if (q8t_src_ == s_.shexp_up)
    q8t_src_ = nullptr;
  if (half_src_ == s_.shexp_up)
    half_src_ = nullptr;
  if (!Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, n, error_msg))
    return false;
  AddLora(LoopTarget::kSharedDown, s_.shexp_up, ff, s_.shexp_out,
          l.shexp_down.rows, n);
  return true;
}

bool Executor::LoopYieldAllowed(std::uint32_t visit) const noexcept {
  if (!schedule_.looped())
    return true;
  std::uint32_t anchor = schedule_.size();
  std::uint32_t last_core = 0;
  for (std::uint32_t v = 0; v < schedule_.size(); ++v) {
    if (schedule_.SavesAnchorBefore(v))
      anchor = std::min(anchor, v);
    if (schedule_.SavesCoreAfter(v))
      last_core = v;
  }
  // Another session's pass would overwrite the anchor and core-output rows
  // between the core's first visit and its last.
  return visit < anchor || visit >= last_core;
}

}  // namespace gufo::models::qwen4exp::rocm

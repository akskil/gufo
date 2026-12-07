// The looped-core adapter kernels (rocm/loop_kernels.hpp) against the scalar
// loop operators of src/runtime/loop: the rank-r LoRA delta, the workspace
// entry and the cross-pass mixer, on padded rows, plus the row independence
// the chunked prefill relies on (a row's result does not depend on how many
// rows the launch holds).
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/families/qwen/qwen4exp_engine/rocm/loop_kernels.hpp"
#include "src/runtime/loop/gated_workspace.hpp"
#include "src/runtime/loop/low_rank_delta.hpp"

namespace q = gufo::models::qwen4exp::rocm;
namespace loop = gufo::loop;

namespace {

void CheckHip(hipError_t error, const char* operation) {
  if (error != hipSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             hipGetErrorString(error));
}

struct DeviceDelete {
  void operator()(void* pointer) const { (void)hipFree(pointer); }
};
using DeviceFloats = std::unique_ptr<float, DeviceDelete>;

DeviceFloats Upload(const std::vector<float>& host) {
  float* pointer = nullptr;
  CheckHip(hipMalloc(&pointer,
                     std::max<std::size_t>(1, host.size()) * sizeof(float)),
           "allocate");
  CheckHip(hipMemcpy(pointer, host.data(), host.size() * sizeof(float),
                     hipMemcpyHostToDevice),
           "upload");
  return DeviceFloats(pointer);
}

DeviceFloats Zeros(std::size_t count) {
  return Upload(std::vector<float>(count, 0.0F));
}

std::vector<float> Download(const DeviceFloats& device, std::size_t count) {
  CheckHip(hipDeviceSynchronize(), "kernels");
  std::vector<float> host(count);
  CheckHip(hipMemcpy(host.data(), device.get(), count * sizeof(float),
                     hipMemcpyDeviceToHost),
           "download");
  return host;
}

std::vector<float> Random(std::mt19937& rng, std::size_t count, float lo,
                          float hi) {
  std::uniform_real_distribution<float> dist(lo, hi);
  std::vector<float> v(count);
  for (float& x : v)
    x = dist(rng);
  return v;
}

/// Max |a - b| / (1 + |b|) over the first `count` values of rows `ld`
/// apart (`width` compared per row).
double Error(const std::vector<float>& gpu, const std::vector<float>& cpu,
             std::size_t rows, std::size_t width, std::size_t ld_gpu,
             std::size_t ld_cpu) {
  double worst = 0.0;
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t i = 0; i < width; ++i) {
      const double g = gpu[r * ld_gpu + i];
      const double c = cpu[r * ld_cpu + i];
      if (!std::isfinite(g))
        return INFINITY;
      worst = std::max(worst, std::fabs(g - c) / (1.0 + std::fabs(c)));
    }
  return worst;
}

void Require(bool condition, const std::string& message) {
  if (!condition)
    throw std::runtime_error(message);
}

/// y += B (A x) on `rows` padded rows, against ApplyLowRankDelta.
void CheckLora(std::uint32_t rows, std::uint32_t in, std::uint32_t out,
               std::uint32_t rank) {
  std::mt19937 rng(1234 + rows * 7 + in);
  loop::LowRankDelta delta;
  delta.rank = rank;
  delta.in = in;
  delta.out = out;
  delta.a = Random(rng, std::size_t{rank} * in, -0.2F, 0.2F);
  delta.b = Random(rng, std::size_t{out} * rank, -0.2F, 0.2F);
  const std::uint32_t ldx = in + 5;
  const std::uint32_t ldy = out + 3;
  const auto x = Random(rng, std::size_t{rows} * ldx, -2.0F, 2.0F);
  const auto y0 = Random(rng, std::size_t{rows} * ldy, -1.0F, 1.0F);
  auto cpu = y0;
  for (std::uint32_t t = 0; t < rows; ++t)
    loop::ApplyLowRankDelta(
        delta, std::span<const float>(x.data() + std::size_t{t} * ldx, in),
        std::span<float>(cpu.data() + std::size_t{t} * ldy, out));
  const auto a = Upload(delta.a);
  const auto b = Upload(delta.b);
  const auto dx = Upload(x);
  const auto low = Zeros(std::size_t{rows} * rank);
  std::vector<float> gpu;
  for (const std::uint32_t launch_rows : {rows, std::min(rows, 3U)}) {
    const auto dy = Upload(y0);
    const q::LoopDownInput input{dx.get(), ldx, in};
    q::LoopDown(&input, 1, a.get(), rank, low.get(), launch_rows, nullptr);
    q::LoopUpAdd(b.get(), low.get(), rank, dy.get(), ldy, out, launch_rows,
                 nullptr);
    CheckHip(hipGetLastError(), "lora launch");
    const auto result = Download(dy, y0.size());
    if (launch_rows == rows) {
      gpu = result;
      const double error = Error(gpu, cpu, rows, out, ldy, ldy);
      Require(error < 2e-5, "LoRA delta differs from ApplyLowRankDelta: " +
                                std::to_string(error));
      // Padding columns stay untouched.
      for (std::uint32_t t = 0; t < rows; ++t)
        for (std::uint32_t o = out; o < ldy; ++o)
          Require(gpu[t * ldy + o] == y0[t * ldy + o],
                  "LoRA delta wrote past its rows");
    } else {
      // Fewer rows: those rows come out bit for bit the same.
      Require(std::memcmp(result.data(), gpu.data(),
                          std::size_t{launch_rows} * ldy * sizeof(float)) == 0,
              "LoRA delta depends on the launch row count");
    }
  }
}

/// Random entry and mixer weights for S streams of width W.
struct Operators {
  loop::WorkspaceEntry entry;
  loop::CrossPassMixer mixer;
};

Operators MakeOperators(std::mt19937& rng, std::uint32_t n,
                        std::uint32_t rank) {
  Operators o;
  o.entry.rank = rank;
  o.entry.norm_s = Random(rng, n, 0.5F, 1.5F);
  o.entry.norm_a = Random(rng, n, 0.5F, 1.5F);
  o.entry.entry_a = Random(rng, std::size_t{rank} * 2 * n, -0.05F, 0.05F);
  o.entry.entry_b = Random(rng, std::size_t{n} * rank, -0.1F, 0.1F);
  o.entry.passes.push_back(loop::FoldWorkspaceEntryGates(
      Random(rng, n, -2.0F, 2.0F), Random(rng, n, -0.5F, 0.5F), false));
  o.mixer.rank = rank;
  o.mixer.norm = Random(rng, n, 0.5F, 1.5F);
  o.mixer.mix_a = Random(rng, std::size_t{rank} * n, -0.05F, 0.05F);
  o.mixer.mix_b = Random(rng, std::size_t{n} * rank, -0.1F, 0.1F);
  o.mixer.passes.push_back(loop::FoldCrossPassMixerGates(
      Random(rng, n, -0.5F, 0.5F), Random(rng, n, -0.3F, 0.3F), false));
  return o;
}

/// Workspace entry and cross-pass mixer on `rows` rows of S x W values,
/// against ApplyWorkspaceEntry / ApplyCrossPassMixer.
void CheckEntryAndMixer(std::uint32_t rows, std::uint32_t streams,
                        std::uint32_t width, std::uint32_t rank) {
  std::mt19937 rng(99 + rows + width);
  const std::uint32_t n = streams * width;
  const float eps = 1e-6F;
  const Operators o = MakeOperators(rng, n, rank);
  // Rows of a wide residual, with per-stream scales so the stream RMS
  // differ.
  auto anchor = Random(rng, std::size_t{rows} * n, -1.0F, 1.0F);
  auto m_prev = Random(rng, std::size_t{rows} * n, -1.0F, 1.0F);
  for (std::size_t i = 0; i < anchor.size(); ++i) {
    anchor[i] *= 1.0F + static_cast<float>((i % n) / width);
    m_prev[i] *= 0.5F + static_cast<float>((i % n) / width);
  }
  std::vector<float> cpu_entry(anchor.size());
  std::vector<float> cpu_mixed(anchor.size());
  for (std::uint32_t t = 0; t < rows; ++t) {
    const std::size_t at = std::size_t{t} * n;
    loop::ApplyWorkspaceEntry(o.entry, o.entry.passes[0], streams, eps,
                              std::span<const float>(anchor.data() + at, n),
                              std::span<const float>(m_prev.data() + at, n),
                              std::span<float>(cpu_entry.data() + at, n));
    loop::ApplyCrossPassMixer(o.mixer, o.mixer.passes[0], streams, eps,
                              std::span<const float>(cpu_entry.data() + at, n),
                              std::span<const float>(m_prev.data() + at, n),
                              std::span<float>(cpu_mixed.data() + at, n));
  }
  const auto d_anchor = Upload(anchor);
  const auto d_prev = Upload(m_prev);
  const auto d_res = Zeros(anchor.size());
  const auto inv_a = Zeros(std::size_t{rows} * streams);
  const auto rms_a = Zeros(std::size_t{rows} * streams);
  const auto inv_m = Zeros(std::size_t{rows} * streams);
  const auto low = Zeros(std::size_t{rows} * rank);
  const auto norm_s = Upload(o.entry.norm_s);
  const auto norm_a = Upload(o.entry.norm_a);
  const auto entry_a = Upload(o.entry.entry_a);
  const auto entry_b = Upload(o.entry.entry_b);
  const auto gs = Upload(o.entry.passes[0].gs);
  const auto gm = Upload(o.entry.passes[0].gm);
  const auto mix_norm = Upload(o.mixer.norm);
  const auto mix_a = Upload(o.mixer.mix_a);
  const auto mix_b = Upload(o.mixer.mix_b);
  const auto g = Upload(o.mixer.passes[0].g);
  const auto dk = Upload(o.mixer.passes[0].dk);
  q::LoopStreamRms(d_anchor.get(), n, rows, n, streams, eps, inv_a.get(),
                   rms_a.get(), nullptr);
  q::LoopStreamRms(d_prev.get(), n, rows, n, streams, eps, inv_m.get(), nullptr,
                   nullptr);
  const q::LoopDownInput inputs[2] = {
      {d_prev.get(), n, n, inv_m.get(), norm_s.get(), streams},
      {d_anchor.get(), n, n, inv_a.get(), norm_a.get(), streams}};
  q::LoopDown(inputs, 2, entry_a.get(), rank, low.get(), rows, nullptr);
  q::LoopEntryCombine(d_anchor.get(), d_prev.get(), inv_m.get(), rms_a.get(),
                      norm_s.get(), entry_b.get(), low.get(), rank, gs.get(),
                      gm.get(), d_res.get(), n, rows, n, streams, nullptr);
  CheckHip(hipGetLastError(), "entry launch");
  const auto gpu_entry = Download(d_res, anchor.size());
  const double entry_error = Error(gpu_entry, cpu_entry, rows, n, n, n);
  Require(entry_error < 5e-5,
          "workspace entry differs from ApplyWorkspaceEntry: " +
              std::to_string(entry_error));
  // The tiled entry equals the per-element form bit for bit.
  {
    const auto per_row = Zeros(anchor.size());
    q::LoopEntryCombineRows(d_anchor.get(), d_prev.get(), inv_m.get(),
                            rms_a.get(), norm_s.get(), entry_b.get(), low.get(),
                            rank, gs.get(), gm.get(), per_row.get(), n, rows, n,
                            streams, nullptr);
    CheckHip(hipGetLastError(), "per-row entry launch");
    const auto reference = Download(per_row, anchor.size());
    Require(std::memcmp(reference.data(), gpu_entry.data(),
                        reference.size() * sizeof(float)) == 0,
            "tiled workspace entry differs from the per-element form");
  }
  const q::LoopDownInput mix_input{d_prev.get(),   n,      n, inv_m.get(),
                                   mix_norm.get(), streams};
  q::LoopDown(&mix_input, 1, mix_a.get(), rank, low.get(), rows, nullptr);
  const auto per_row_mixed = Upload(gpu_entry);
  q::LoopMixerCombine(d_res.get(), n, mix_b.get(), low.get(), rank, g.get(),
                      dk.get(), rows, n, nullptr);
  q::LoopMixerCombineRows(per_row_mixed.get(), n, mix_b.get(), low.get(), rank,
                          g.get(), dk.get(), rows, n, nullptr);
  CheckHip(hipGetLastError(), "mixer launch");
  const auto gpu_mixed = Download(d_res, anchor.size());
  const double mixer_error = Error(gpu_mixed, cpu_mixed, rows, n, n, n);
  Require(mixer_error < 5e-5,
          "cross-pass mixer differs from ApplyCrossPassMixer: " +
              std::to_string(mixer_error));
  const auto reference_mixed = Download(per_row_mixed, anchor.size());
  Require(std::memcmp(reference_mixed.data(), gpu_mixed.data(),
                      gpu_mixed.size() * sizeof(float)) == 0,
          "tiled cross-pass mixer differs from the per-element form");
}

}  // namespace

int main() {
  try {
    // Ranks below, at and above the 8-rank tile; widths with tails.
    CheckLora(1, 2560, 4096, 16);
    CheckLora(7, 300, 200, 16);
    CheckLora(37, 4096, 2560, 16);
    CheckLora(9, 1000, 33, 5);
    CheckLora(5, 64, 130, 12);
    // Flash-Next's residual (4 x 2560, rank 128) and a small odd one.
    CheckEntryAndMixer(5, 4, 2560, 128);
    CheckEntryAndMixer(3, 4, 96, 8);
    CheckEntryAndMixer(1, 2, 300, 13);
    // Row counts around the 8-row tile of the tiled combines, at
    // Flash-Next's shape, and ranks that end mid-slice.
    for (const std::uint32_t rows : {1U, 8U, 9U, 32U, 37U})
      CheckEntryAndMixer(rows, 4, 2560, 128);
    CheckEntryAndMixer(17, 4, 2560, 40);
    CheckEntryAndMixer(6, 3, 333, 33);
    std::cout << "loop ops ok\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

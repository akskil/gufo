#!/usr/bin/env python3
"""Golden values for the model-neutral loop operators (loop_ops_test.cpp).

An independent float64 numpy port of the Python reference formulas, written
from vllm_looped_qwen38 (alesha-pro/Strata, branch feat/looped-qwen4exp,
aebf1cfa), not from Gufo's C++:

  * layers.py GroupedStandardRMSNorm.forward, rms_per_stream,
    HCPreFoldedWorkspaceEntry.forward, HCPreFoldedCrossPassMixer.forward,
    SlicedLoRALinear.forward (`out + (x @ a_t) @ b_t`);
  * loop_guards.py rms_match_fp32, detect_outlier_mask_fp32 and
    outlier_guarded_loopcd_hidden with a scalar `thinking=True`;
  * the delta_rms_match variant of both operators from the 2026-12-06
    vllm_looped_qwen38 layers.py (sliderforthewin, e70db3bc):
    stage_from_ckpt's tanh on g_mix / gamma / delta_kappa and
    rms_match_per_stream of the low-rank delta to the anchor / x.

Inputs come from a 32-bit LCG whose values (k / 512, scaled by powers of two)
are exact in float32, so the C++ test rebuilds them bit for bit. Regenerate:

  python3 tests/runtime/loop/loop_ops_golden.py \
      > tests/runtime/loop/loop_ops_golden.hpp
"""

from __future__ import annotations

import numpy as np

STREAMS = 4
WIDTH = 8
N = STREAMS * WIDTH
RANK = 3
LORA_IN = 10
LORA_OUT = 7
EPS = 1e-6


def lcg(seed: int, count: int, scale: float = 1.0, offset: float = 0.0) -> np.ndarray:
    state = seed & 0xFFFFFFFF
    out = []
    for _ in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        out.append(offset + scale * ((((state >> 16) % 2048) - 1024) / 512.0))
    return np.asarray(out, dtype=np.float64)


# name: (seed, count, scale, offset); mirrored by loop_ops_test.cpp.
INPUTS = {
    "x": (11, N, 1.0, 0.0),
    "norm_w": (12, N, 0.125, 1.0),
    "anchor": (13, N, 1.0, 0.0),
    "m_prev": (14, N, 1.0, 0.0),
    "norm_s": (15, N, 0.125, 1.0),
    "norm_a": (16, N, 0.125, 1.0),
    "entry_a": (17, RANK * 2 * N, 0.125, 0.0),
    "entry_b": (18, N * RANK, 0.125, 0.0),
    "gs": (19, N, 0.25, 0.0),
    "gm": (20, N, 0.25, 0.0),
    "mix_x": (21, N, 1.0, 0.0),
    "mix_norm": (22, N, 0.125, 1.0),
    "mix_a": (23, RANK * N, 0.125, 0.0),
    "mix_b": (24, N * RANK, 0.125, 0.0),
    "mix_g": (25, N, 0.25, 0.0),
    "mix_dk": (26, N, 0.25, 0.0),
    "lora_x": (27, LORA_IN, 1.0, 0.0),
    "lora_y": (28, LORA_OUT, 1.0, 0.0),
    "lora_a": (29, RANK * LORA_IN, 0.25, 0.0),
    "lora_b": (30, LORA_OUT * RANK, 0.25, 0.0),
    "cd_ref": (31, N, 1.0, 0.0),
}

# LoopCD cases: (omega, rms_match, outlier_thresh), on m_prev against cd_ref.
CD_CASES = [(0.125, True, 0.0), (0.375, False, 0.0), (0.25, True, 1.5),
            (0.25, False, 1.5)]


def grouped_rms_norm(x: np.ndarray, weight: np.ndarray) -> np.ndarray:
    grouped = x.reshape(STREAMS, WIDTH)
    normed = grouped * (1.0 / np.sqrt(np.mean(grouped * grouped, axis=-1, keepdims=True) + EPS))
    return normed.reshape(-1) * weight


def rms_per_stream(x: np.ndarray) -> np.ndarray:
    grouped = x.reshape(STREAMS, WIDTH)
    rms = np.sqrt(np.mean(grouped * grouped, axis=-1, keepdims=True) + EPS)
    return np.broadcast_to(rms, grouped.shape).reshape(-1)


def rms_match_per_stream(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    sg = src.reshape(STREAMS, WIDTH)
    rg = ref.reshape(STREAMS, WIDTH)
    s_rms = np.sqrt(np.mean(sg * sg, axis=-1, keepdims=True) + EPS)
    r_rms = np.sqrt(np.mean(rg * rg, axis=-1, keepdims=True) + EPS)
    return (sg * (r_rms / s_rms)).reshape(-1)


def workspace_entry(v: dict, delta_rms_match: bool = False) -> np.ndarray:
    af, sf = v["anchor"], v["m_prev"]
    ns = grouped_rms_norm(sf, v["norm_s"])
    na = grouped_rms_norm(af, v["norm_a"])
    s_hat = ns * rms_per_stream(af)
    cat = np.concatenate([ns, na])
    entry_a_t = v["entry_a"].reshape(RANK, 2 * N).T
    entry_b_t = v["entry_b"].reshape(N, RANK).T
    delta = (cat @ entry_a_t) @ entry_b_t
    if not delta_rms_match:
        return af + v["gs"] * (s_hat - af) + v["gm"] * delta
    # Gates folded through tanh, delta matched to the anchor per stream.
    delta = rms_match_per_stream(delta, af)
    return af + np.tanh(v["gs"]) * (s_hat - af) + np.tanh(v["gm"]) * delta


def cross_pass_mixer(v: dict, delta_rms_match: bool = False) -> np.ndarray:
    u = grouped_rms_norm(v["m_prev"], v["mix_norm"])
    mix_a_t = v["mix_a"].reshape(RANK, N).T
    mix_b_t = v["mix_b"].reshape(N, RANK).T
    delta = (u @ mix_a_t) @ mix_b_t
    xf = v["mix_x"]
    if not delta_rms_match:
        return xf + v["mix_dk"] * xf + v["mix_g"] * delta
    delta = rms_match_per_stream(delta, xf)
    return xf + np.tanh(v["mix_dk"]) * xf + np.tanh(v["mix_g"]) * delta


def lora_add(v: dict) -> np.ndarray:
    a_t = v["lora_a"].reshape(RANK, LORA_IN).T
    b_t = v["lora_b"].reshape(LORA_OUT, RANK).T
    return v["lora_y"] + (v["lora_x"] @ a_t) @ b_t


def rms_match(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    src_rms = np.sqrt(np.mean(src * src) + EPS)
    ref_rms = np.sqrt(np.mean(ref * ref) + EPS)
    return src * (ref_rms / src_rms)


def loopcd(mf: np.ndarray, rf: np.ndarray, omega: float, rms_on: bool,
           thresh: float) -> np.ndarray:
    rms = np.sqrt(np.mean(mf * mf) + EPS)
    if thresh == 0.0:
        keep = np.ones_like(mf, dtype=bool)
    else:
        lim = thresh * rms
        # The mask is discrete; keep the fixture away from its edge.
        assert np.min(np.abs(np.abs(mf) - lim)) > 1e-3
        keep = np.abs(mf) <= lim
        assert 0 < keep.sum() < mf.size
    delta = np.where(keep, mf - rf, 0.0)
    h = mf + omega * delta
    if rms_on:
        if thresh == 0.0:
            h = rms_match(h, mf)
        else:
            km = keep.astype(np.float64)
            cnt = km.sum()
            safe = max(cnt, 1.0)
            src_ms = np.sum((h * km) ** 2) / safe
            ref_ms = np.sum((mf * km) ** 2) / safe
            scale = np.sqrt(ref_ms + EPS) / np.sqrt(src_ms + EPS)
            h_scaled = h * scale if cnt > 0 else h
            h = np.where(keep, h_scaled, mf)
    return h


def emit(name: str, values: np.ndarray) -> str:
    body = ",\n".join(
        "    " + ", ".join(f"{float(x):.17g}" for x in values[i:i + 4])
        for i in range(0, len(values), 4))
    return (f"inline constexpr std::array<double, {len(values)}> {name}{{{{\n"
            f"{body}}}}};\n")


def main() -> None:
    v = {k: lcg(*spec) for k, spec in INPUTS.items()}
    print("// Generated by loop_ops_golden.py; do not edit.")
    print("#ifndef GUFO_TESTS_RUNTIME_LOOP_LOOP_OPS_GOLDEN_HPP_")
    print("#define GUFO_TESTS_RUNTIME_LOOP_LOOP_OPS_GOLDEN_HPP_\n")
    print("#include <array>\n#include <cstdint>\n")
    print("namespace gufo::loop::testing {\n")
    print(f"inline constexpr std::uint32_t kLoopStreams = {STREAMS};")
    print(f"inline constexpr std::uint32_t kLoopWidth = {WIDTH};")
    print(f"inline constexpr std::uint32_t kLoopRank = {RANK};")
    print(f"inline constexpr std::uint32_t kLoopLoraIn = {LORA_IN};")
    print(f"inline constexpr std::uint32_t kLoopLoraOut = {LORA_OUT};\n")
    print("struct LoopInput {\n  const char* name;\n  std::uint32_t seed;\n"
          "  std::uint32_t count;\n  double scale;\n  double offset;\n};")
    print(f"inline constexpr std::array<LoopInput, {len(INPUTS)}> kLoopInputs{{{{")
    for name, (seed, count, scale, offset) in INPUTS.items():
        print(f"    {{\"{name}\", {seed}, {count}, {scale!r}, {offset!r}}},")
    print("}};\n")
    print("struct LoopCdCase {\n  float omega;\n  bool rms_match;\n"
          "  float outlier_thresh;\n};")
    print(f"inline constexpr std::array<LoopCdCase, {len(CD_CASES)}> kLoopCdCases{{{{")
    for omega, rms_on, thresh in CD_CASES:
        print(f"    {{{omega!r}F, {'true' if rms_on else 'false'}, {thresh!r}F}},")
    print("}};\n")
    print(emit("kGroupedNorm", grouped_rms_norm(v["x"], v["norm_w"])))
    print(emit("kWorkspaceEntry", workspace_entry(v)))
    print(emit("kCrossPassMixer", cross_pass_mixer(v)))
    print(emit("kLoraAdd", lora_add(v)))
    for i, (omega, rms_on, thresh) in enumerate(CD_CASES):
        print(emit(f"kLoopCd{i}", loopcd(v["m_prev"], v["cd_ref"], omega, rms_on, thresh)))
    print(emit("kWorkspaceEntryRms", workspace_entry(v, True)))
    print(emit("kCrossPassMixerRms", cross_pass_mixer(v, True)))
    print("}  // namespace gufo::loop::testing\n")
    print("#endif  // GUFO_TESTS_RUNTIME_LOOP_LOOP_OPS_GOLDEN_HPP_")


if __name__ == "__main__":
    main()

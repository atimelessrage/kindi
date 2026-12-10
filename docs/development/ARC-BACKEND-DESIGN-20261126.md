# Intel Arc A770 Backend — Detailed Design Proposal

**Status:** Design proposal for M2/M3 milestones (SYCL backend + engine integration), plus the
measured OpenCL resident path in section 0.4.
Reconciled 2026-11-27 against the tree: kernel numbers now match the measured
K1–K11 sequence, and every file reference is tagged
`[TRACKED]`, `[UNTRACKED-SCRATCH]` or `[PROPOSED]` so nobody tries to execute a
path that does not exist.
**Based on:** AGENTS.md 2026-11-26, INTEL-ARC.md, completed K1–K6 probes
**Target:** Linux A770 16 GB, oneAPI 2026.2+, Level Zero 1.17+
**Milestones:** M2 (probe measured on Linux) → M3 (engine path, `kindi verify` passes)

## 0. Reconciliation record (2026-11-27 — read this first)

### 0.1 Canonical kernel numbers

The tree numbers Arc decode kernels K1–K11 cheapest-first. The 2026-11-26 draft
of this document mislabeled them (its "K5" was the tree's K7, its "K8" the
tree's K8–K10 block, and its K5/K6 GDN-gate specs were missing entirely).
Canonical, with status:

| Kernel | What | Status 2026-11-27 |
|---|---|---|
| K1 | `rms_sum` + `fold_sign` (residual add, RMS, signed FWHT) | landed, OpenCL (`kindi/intel_ternary.py` shares the GEMV path; norm/fold run in the K1–K6 probes) |
| K2 | `embed_row` (token embedding + fold) | landed, OpenCL |
| K3 | `pack_gemv4` ternary GEMV, 4 rows/WI | landed, OpenCL (`kindi/intel_ternary.py`, `kindi/intel_pack.py`, `kindi/intel_gemm.py` [TRACKED]) |
| K4a | `concat3` GEMV group read reduction | landed (73 reads/step) |
| K4b | `silu_mul` + fold (FFN gate activation) | landed-measured (−4.9% step time); kernel source in `kindi/intel_step.py` [TRACKED since `ddbfa0c`] |
| K5 | `ssm_gates` (beta/alpha f32 matvecs + sigmoid/softplus on the resident folded input) | measured 2026-11-26 (`docs/benchmarks/2026-11-26-i7-8086k-arc-a770-bonsai25-27b-k5k6/`); source in `kindi/intel_step.py` [TRACKED since `ddbfa0c`] |
| K6 | `conv1d_silu` (depthwise 4-tap conv + silu, device state buffer, rotated in place) | measured 2026-11-26 (same page); source in `kindi/intel_step.py` [TRACKED since `ddbfa0c`] |
| K7 | GDN delta rule (M, conv state) on device | landed 2026-11-27 (`l2norm_heads` + `gdn_delta`; 27B 802.8 → 586.7 ms/step, −26.9%; 2B oracle 2/2; `KINDI_INTEL_DELTA=0` keeps the host path) |
| K8–K10 | attention per layer on device (Q/K norm, RoPE, KV write, scores, softmax, gated V, O proj) | landed 2026-11-27 as ARC-1 (`qk_norm_rope` + `attn_decode`, fp16 KV on device; exact but no win: 27B 587.7 → 591.2/595.5 ms/step, so `KINDI_INTEL_ATTN` defaults to 0; optimization open); fused 2026-11-27 as ARC-1f (`attn_fused`: single WG, no `qr`/`kro` traffic, bit-identical with 2B fused-vs-split max\|dlogit\| 0.0; 27B 582.4 → 593.4 ms/step wash, so the split form stays the ATTN=1 default and `KINDI_INTEL_ATTN_FUSED=1` opts in; half8 2026-11-28 (`vload_half8` lanes left-to-right, scalar fallback, `FP_CONTRACT OFF`, token-identical): 27B n~=1050 K7 1088.319 vs split 1181.031 vs fused 1013.924 ms/step, fused now -6.8% vs K7 (was +66.0%); short n~=15 medians K7 592.6 / split 568.6 / fused 575.4 (wash, +-4%); pages `benchmarks/2026-11-28-i7-8086k-arc-a770-bonsai25-27b-attn-half8/`, `-attn-short/`, `-attn-4k/` (K7 4k baseline 0.69 tok/s prefill, 0.420 tok/s decode; fused/split 4k queued); defaults unchanged) |
| K11 | device argmax (993 KiB logits → token id) | landed 2026-11-27 (`argmax_row`, one 256-lane WG, strict `>`; 2B 16/16 token-exact, 27B 586.314 → 583.914/583.310 ms/step, default on; P5 still ~2.9x away) |

The K5/K6 evidence is real numbers (27B: 876.271 → 833.134 ms/step, −43.1 ms,
+96 enqueues = +2 per GDN layer; 2B oracle 2/2 match, max |Δlogit| 9.42e-05)
and the code that produced them **is committed** since 2026-11-27
(`ddbfa0c`: `kindi/intel_step.py` + `kindi/intel_layer.py` tracked,
`intel-step`/`intel-run`/`intel-norm` wired, CPU-oracle tests, re-measured
from the staged code). K7 landed the same way on 2026-11-27 (see K7 row).
`kindi plan` can still only *point at* `kindi intel-step`
(`kindi/plan.py:364`, `kindi/plan.py:885`) — the plan path does not run it yet.

### 0.2 Measured inputs since the draft

- **XPU DPAS pilot (2026-11-27, ROADMAP row I1):** the third-party ESIMD
`s8×s2` sketch (`kindi_xpu.cpp` / `kindi_xpu.py` / `xpu_pack.py`) was compiled
with this host's oneAPI 2026.2 after 3 minimal fixes (all in the sketch's own
flagged version-sensitive spots: `rndne` → `rnde<float, GS>`, materialize the
`simd_view` before `convert<float>`, `__declspec(dllexport)` for the C ABI).
Device selftest on the A770: **5/5 shapes match the fp32 reference to ~1e-7**
(G2 passes — the sketch's bit-order and src1 assumptions are correct on this
driver). Bench at N=K=5120: **78.1 GB/s at M=1 (~14% of 560 GB/s)** — the
sketch's own ≥60% gate (G4) is missed ~4.3×, so I1 stays a pilot, not a path.
The sketch is not staged in the tree (no license header, German comments, its
own tile layout = a second packer, i.e. ROADMAP row I2).
- **Windows is a valid kernel-bring-up host:** oneAPI 2026.2 under `KINDI_ONEAPI_ROOT`,
MSVC vcvars found with vswhere, Level
Zero enumerates the A770 (`kindi intel-info`), and `kindi intel-sycl` passes on
Level Zero. Linux remains the M2 *integration* target, but K7–K11 and the I1
follow-ups do not wait on it.
- **What exists today:** OpenCL probes (`intel-smoke/cl/sycl/caps/tier/gemm/
ternary/pack`), `kindi plan --device intel` (Arc capacity estimate, A6), the
SYCL vector-add smoke, and since `ddbfa0c` (2026-11-27) the tracked `kindi intel-step` /
`intel-run` / `intel-norm` runner with K1–K8 on the device. What does not exist:
`kindi verify --device`, any `kindi/backends/arc.py`, any `kindi/sycl/` tree.

### 0.3 How to read the rest

`[PROPOSED]` = does not exist; design intent only. Sections that described
proposal as fact have been retagged; §2.2, §4–§7 and §9–§10 were rewritten
accordingly. The execution order (one kernel at a time, exactness first,
claims-gated) is unchanged.

### 0.4 Current resident flow (2026-12-09 — supersedes the launch model below)

The measured path is OpenCL C, not the proposed SYCL C ABI in §1.3. `ArcStep` keeps the residual,
GDN `M`/conv and K/V state on the card; `norm_fold` stages every Hadamard block in one
work-group's local memory, the grouped ternary GEMV keeps a 28-part phase split with a local
reduction, `gdn_delta` keeps `M` in a device buffer, and device attention plus argmax complete the
layer. The server uses the same loop by default (`KINDI_INTEL_SERVER_RESIDENT=1`) with a lazy host
f16 K/V mirror: it reads each attention layer's prefix only at a checkpoint, saved opening or turn,
and writes the restored prefix back. The 5-trit 27B resident step is **49.69 ms, 20.08 tok/s,
645 enqueues** at ctx 2048; the 4-trit control is **56.77 ms, 17.63 tok/s**. The queue profile
splits **35.7 ms GPU + about 13.9 ms unaccounted overhead** (host and launch, not split); GEMV is 24.85 ms
at about 220 GB/s.

Section 1.1's "one kernel per logical op" and the `libksycl` component diagram describe the
original proposal, not this path: the measured design fuses small pairs and the GEMV group. An
eight-row grouped GEMV and 1/12/16 phase parts were measured and rejected, so the four-row/28-part
group stays. Evidence: [2026-12-09 page](../benchmarks/2026-12-09-i7-8086k-arc-a770-27b-norm-delta/README.md).

---

## 1. Overall Architecture

### 1.1 Design Principles

| Principle | Rationale |
|-----------|-----------|
| **SYCL/oneAPI + Level Zero** | Vendor-supported, portable to future Intel GPUs, matches llama.cpp SYCL path |
| **C ABI + ctypes** | Same pattern as CPU engine (`kcpu.c` → `libkcpu.so`); Python owns pack/layout/server. On Windows the loader needs `os.add_dll_directory()` on the oneAPI bin dirs (as `kindi/cpu.py` does for its own DLL) |
| **Exactness first** | Every kernel validated against CPU oracle (the 2B-oracle pattern: greedy-token identity plus max |Δlogit|) |
| **USM everywhere** | Device USM for weights/KV/state; host USM for staging; no hidden copies |
| **Kernel-per-operation** | One kernel launch per logical op; concat kernels reduce read round-trips |
| **Claims-gated** | Every milestone has a `docs/claims/*.json` + benchmark page |

### 1.2 Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      Python Layer (kindi/)                    │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐              │
│  │  Backend    │  │   Engine    │  │   Server    │              │
│  │  Registry   │──│  make_engine│──│  /v1/chat   │              │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘              │
└─────────┼────────────────┼────────────────┼─────────────────────┘
          │                │                │
          ▼                ▼                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   C ABI Boundary (ctypes)  [PROPOSED]           │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │  libksycl.so  (SYCL/oneAPI, built for DG2, Level Zero)  │   │
│  │  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────────┐  │   │
│  │  │ Context  │ │  USM     │ │ Kernels  │ │  Pipeline  │  │   │
│  │  │  Mgmt    │ │  Alloc   │ │  Launch  │ │  Orchestrat│  │   │
│  │  └──────────┘ └──────────┘ └──────────┘ └────────────┘  │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Intel Arc A770 (DG2)                         │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────────────┐   │
│  │  Xe      │  │  L3      │  │  SLM     │ │  Level Zero      │   │
│  │  Cores   │  │  Cache   │  │ (64 KB)  │ │  Driver          │   │
│  └──────────┘ └──────────┘ └──────────┘ └──────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### 1.3 C ABI Surface (libksycl — [PROPOSED])

```c
// kindi/sycl/ksycl.h — stable C ABI  [PROPOSED: no kindi/sycl/ tree exists]

// Opaque handles
typedef struct KSyclContext* ksycl_ctx_t;
typedef struct KSyclPack* ksycl_pack_t;
typedef struct KSyclModel* ksycl_model_t;

// Context lifecycle
ksycl_ctx_t ksycl_create(const char* device_name);  // "Arc" → Level Zero GPU
void ksycl_destroy(ksycl_ctx_t ctx);

// Pack upload (one-time, at load)
ksycl_pack_t ksycl_pack_upload(ksycl_ctx_t ctx, const char* pack_dir);

// Model instantiation (per-context, per-ctx-size)
ksycl_model_t ksycl_model_create(ksycl_ctx_t ctx, ksycl_pack_t pack, int ctx_size);
void ksycl_model_destroy(ksycl_model_t model);

// Decode step (single token, teacher-forced or generative)
int ksycl_step(ksycl_model_t model, int token, int pos, int* out_token);

// Batch step (for MTP/verify) — optional, later
int ksycl_step_batch(ksycl_model_t model, const int* tokens, int nt, int pos0, int* out_tokens);

// Logits access (for verification/sampling)
const float* ksycl_logits(ksycl_model_t model);

// KV cache management
void ksycl_kv_reset(ksycl_model_t model);
void ksycl_kv_snapshot(ksycl_model_t model);  // for rollback
void ksycl_kv_rollback(ksycl_model_t model, int keep);

// Device info
void ksycl_device_info(ksycl_ctx_t ctx, char* name, int* vram_mb, int* xe_cores);
```

---

## 2. Kernel Designs (K1–K11, canonical numbers)

### 2.1 Kernel Inventory

| Kernel | Tree status | Purpose | Input → Output | Launch config |
|--------|-------------|---------|----------------|---------------|
| **K1: rms_sum + fold_sign** | landed (OpenCL) | Residual add + RMS norm + signed FWHT (also post-attention reuse) | `(h, y) → h'`, `h' → xp` | 1D, 256 WI, 1 WG per row |
| **K2: embed_row** | landed (OpenCL) | Token embedding + fold | `tok → h → xp` | 1D, 256 WI, 1 WG |
| **K3: pack_gemv4** | landed (OpenCL, `kindi/intel_ternary.py` [TRACKED]) | Ternary GEMV, 4 rows/WI | `xp (packed) → y = W·xp` | 2D, (rows/4)×parts WI |
| **K4a: concat3** | landed (73 reads/step) | GEMV group read reduction | `[xn\|qkv\|gate] → xp` | 1D, max(na,nb,nc) WI |
| **K4b: silu_mul** | landed-measured [TRACKED] | FFN gate activation | `g, u → silu(g) * u` | 1D, NFF WI |
| **K5: ssm_gates** | measured 2026-11-26 [TRACKED] | GDN beta/alpha matvecs + sigmoid/softplus on resident folded input | `xp → gb, gg` | 1D over NV; rides one `concat4` group read `[cs\|gb\|gg\|zv]` |
| **K6: conv1d_silu** | measured 2026-11-26 [TRACKED] | Depthwise 4-tap conv + silu, device state buffer rotated in place | `qkv → zv` | 1D over CC |
| **K7: delta_rule** | **landed 2026-11-27** (`l2norm_heads` in-place L2 + `gdn_delta`, one work-group per v head, M in a device buffer; 27B 802.8 → 586.7 ms/step, −26.9%, same tokens; 2B oracle 2/2, max |Δlogit| 7.63e-05; `KINDI_INTEL_DELTA=0` keeps the host path) | GDN L2 + delta rule (M on device) | `cs → outn` | l2norm 1D over 2NK; delta 2D (NV, HK), local (1, HK) |
| **K8–K10: attention** | **landed 2026-11-27 as ARC-1** (`qk_norm_rope`: Kahan RMS + partial RoPE + f16 KV append via `vstore_half`; `attn_decode`: one WG per head, plain-order loops like kcpu.c, scores recomputed 3x, private acc with HD <= 256 guard; 2B oracle 16/16 token-exact; 27B no win so default off) | Full attention per layer | `q,k,v → y` | K9 1D over NH+NKV; K10 1D over NH |
| **K11: argmax** | **landed 2026-11-27** (`argmax_row` in `kindi/intel_step.py`; strict `>` ties-first like np.argmax; 8 B back; `KINDI_INTEL_ARGMAX=0` keeps the host path with dlogit comparison) | Device token selection | `logits → token_id` | 1D, 256 WI, 1 WG |

The draft's "K9: rms_fold_post" and "K10: ffn" were not new kernels: the
post-attention norm+fold is K1 reused, and the FFN is K3 + K4b + K3. They are
folded back into the pipeline in §4.1 rather than listed here.

### 2.2 Kernel Specifications

#### K1–K4a (landed — behavior, not code)

K1–K4a run in the tracked OpenCL probes. Their reference implementations are
`kindi/intel_ternary.py` (K3 `pack_gemv4`, K4a concat), `kindi/intel_pack.py`
(K3 at 27B geometry), and `kindi/intel_gemm.py` (q8 GEMM bit-exact baseline).
No new spec is needed; per-kernel changes re-validate against these.

```cpp
// K4a: concat3 (read reduction) — as measured
__kernel void concat3_kernel(
    const float* a, const float* b, const float* c,
    float* out, int na, int nb, int nc
) {
    int i = get_global_id(0);
    if (i < na) out[i] = b[i];
    if (i < nb) out[na + i] = b[i];
    if (i < nc) out[na + nb + i] = c[i];
}
```

#### K4b: silu_mul (landed-measured; stage before reusing)

FFN gate activation on device, then fold (K1 reuse). Measured −4.9% step time
in the K4 phase. The kernel source lived in untracked `kindi/intel_step.py` until 2026-11-27;
`ddbfa0c` staged it (wired `intel-step` CLI, CPU-oracle tests, re-measured),
so K7 work cites the tracked code.

#### K5: ssm_gates (measured 2026-11-26; stage before reusing)

Beta/alpha f32 matvecs plus sigmoid/softplus over the resident folded input;
outputs ride one `concat4` group read as `[cs | gb | gg | zv]` — same read
count as the old `[xn|qkv|gate]` group, fewer bytes (16,480 vs 21,504 floats
at 27B). Measured: +2 enqueues per GDN layer (48 × 2 = +96 at 27B),
876.271 → 833.134 ms/step with identical 16-token greedy output.
Device exp/log1p may differ from numpy by 1 ulp; the 2B-oracle bound absorbs
it (2/2 match, max |Δlogit| 9.42e-05 — the pre-change level).

#### K6: conv1d_silu (measured 2026-11-26; stage before reusing)

Depthwise 4-tap convolution plus silu with the state in a device buffer,
rotated in place. Staged with K4b/K5 in `ddbfa0c`.

#### K7: delta_rule (landed 2026-11-27)

Two kernels in `kindi/intel_step.py` [TRACKED], not the one-launch sketch below
(the L2 norm is its own launch; gates/conv stay K5/K6 launches): `l2norm_heads`
normalizes the q/k rows of `cs` in place (Kahan-compensated float sum, no fp64
on this driver), and `gdn_delta` runs one work-group per v head over M in a
global device buffer (2.5 KB of LDS per group: ks/qs/v/dd/go scratch, so the
feared 64 KB tiling was unnecessary). Measured 2026-11-27: 27B 802.804 →
586.733 ms/step (−26.9%, identical 16 tokens, +96 enqueues to 1,558), 2B oracle
2/2 token-exact at max |Δlogit| 7.63e-05. `KINDI_INTEL_DELTA=0` keeps the host
L2 + delta path for A/B. Evidence:
`docs/benchmarks/2026-11-27-i7-8086k-arc-a770-bonsai25-27b-k7/README.md`.

#### K8–K10: attention per layer (landed 2026-11-27 as ARC-1 — exact, no win, default off)

Q/K norm + RoPE, KV write at this position, scores over `0..pos`, softmax,
weighted V + gate, O projection (K3 reuse). Removes the last per-token host reads on
the 2.5 path (the KV cache is device-resident `[nA, ctx, NKV, HD]` fp16); but the 1:1
transcription buys no token time (27B 587.7 → 591.2/595.5 ms/step, page
`docs/benchmarks/2026-11-27-i7-8086k-arc-a770-bonsai25-27b-k9k10/`), so
`KINDI_INTEL_ATTN` defaults to 0. The KV layout decision is fp16 (page states it).
What remains is optimization, not coverage: fuse K9+K10, online softmax, widen to 32k,
until `KINDI_INTEL_ATTN=1` measures strictly faster than the K7 path.

#### K11: argmax (landed 2026-11-27 — default on)

Single work-group max-reduction over the vocab on device; removes the final
logit download (993 KiB at 27B vocab). Gate was token identity with the host
argmax over the validation prompts: met (2B oracle 16/16, 27B greedy identical
sequence), with a nominal speedup (27B 586.314 → 583.914/583.310 ms/step), so
`KINDI_INTEL_ARGMAX` defaults to 1. Page
`docs/benchmarks/2026-11-27-i7-8086k-arc-a770-bonsai25-27b-argmax/`.

---

## 3. Memory Management [PROPOSED — sizing only; nothing is allocated yet]

### 3.1 USM Allocation Strategy

| Buffer | USM type | Size (27B) | Lifetime |
|--------|----------|------------|----------|
| Pack codes (bcodes) | Device | 6.75 GB | Pack lifetime |
| Pack scales (dpm) | Device | 0.39 GB | Pack lifetime |
| Pack index/metadata | Host | ~10 MB | Pack lifetime |
| KV cache | Device | estimate only (layout decision is K8–K10 work) | Model lifetime |
| GDN state (M, conv) | Device | estimate only | Model lifetime |
| Residual stream (h) | Device | 20 KiB × 2 | Per-step |
| GEMV partials | Device | 4 MB | Per-step |
| Logits | Device | ~1 MB | Per-step |
| Host staging | Host/shared | 20 MB | Per-step |

The draft's "2.1 GB @ 8K ctx" KV figure assumed an fp16 layout the tree has
not chosen; keep it an estimate until the K8–K10 page fixes the layout.

### 3.2 Pack Upload (One-Time) [PROPOSED]

Chunk any single allocation at the driver cap (the 4095 MiB boundary the A770
driver enforces — the draft's 2 GiB chunking is unnecessarily conservative;
confirm against the cap in the first upload probe).

### 3.3 Per-Pass Buffers [PROPOSED]

Per-pass GEMV partials, concat outputs, GEMV input `xp`, logits, and GDN
snapshots for rollback — sized by the K7–K11 pages when they land, not here.

---

## 4. Execution Pipeline [PROPOSED]

### 4.1 Single Token Step (ksycl_step)

Per-layer: K1 → (attention layers: K3 q/k/v/o, K8–K10, K1 reuse, K3+K4b+K3
FFN) or (GDN layers: K3 qkv+gate, K5, K6, K7 when landed, K3 ssm_out,
K3+K4b+K3 FFN) → output head (K1 reuse, K3 head, K11 when landed). Sampling
stays on the host (logits download) until K11 lands.

Today's actually-running per-token loop is the host-orchestrated
`kindi/intel_step.py` [TRACKED since `ddbfa0c`]; the device-side `ksycl_step`
above replaces it kernel by kernel, it does not already exist.

### 4.2 Batch Step (ksycl_step_batch) — For MTP/Verify [PROPOSED]

Same step with per-token residual streams and GDN snapshot/rollback for
rejected drafts. Requires nt ≤ 8, nt ≥ 2. This is the device counterpart of
the untracked `kindi/.tmp_batch.c` CPU sketch (roadmap CP1); neither is
committed, and neither gates the other.

---

## 5. Backend Integration [PROPOSED]

### 5.1 Backend Registration

`kindi/backends/arc.py` does not exist. When written, it registers through
`kindi/backends/registry.py` beside `bonsai.py`, `lightning.py`, `gemma4.py`
et al (all [TRACKED]), declaring `qwen35` architecture and `bonsai2.5-27b`
model id. `supports_speculation` stays false until MTP-on-Arc is measured
(roadmap CP1/CP2 gate Arc-side work, not a flag flip).

### 5.2 Engine Selection

**Superseded 2026-12-04:** `make_engine` now routes `KINDI_DEVICE=intel` to
`kindi.intel_engine.ArcEngine` for the measured Bonsai 2.5 27B pack; the text below is the
2026-11-26 design state and is kept for the M3 record. The current gate is `kindi/intel_gate.py`;
it admits the 27B in the 4-trit layout or the measured base-source 5-trit layout, and the 2B
only in 4-trit. `kindi plan --device intel` now points at the server command, not a no-backend probe.

**Saved-cache identity (2026-12-08):** `intel_gate.pack_identity()` owns the manifest
identity (model, dimensions, `trit_pack`, source format and source SHA), and
`ArcEngine.cache_fingerprint()` includes it. `cache.Runner` feeds that into
`engine_fingerprint`, so saved openings and turns made by one Arc pack are ignored by
another pack even when both use the same `state_dir`; this closes the 4-trit/5-trit and
source-SHA collision. The decision is pinned by literal-fingerprint
unit tests, the `engine_fingerprint` integration test and a Hypothesis property over
distinct manifest identities. Changing the pack identity is a cache miss, never a
resume with the wrong weights.

`make_engine` has no Intel path today. What exists is `kindi plan --device
intel` (Arc capacity estimate against caps-probed memory, A6 [TRACKED]) and
the explicit pointer in `kindi/plan.py:885` (`verify: n/a on Arc (no backend:
kindi intel-step ...)`). An engine path (`KINDI_DEVICE=intel` or a
`--device` on `verify`/`bench` — neither flag exists) is M3 work, gated on
K7–K11 plus ARC-6 below.

---

## 6. Validation & Claims Gates

### 6.1 Per-Kernel Validation

The draft's `tools/arc_kernel_val.py` [PROPOSED] does not exist. Existing
validators, in order of closeness to the K7 work:

1. `kindi/intel_pack.py`, `intel-ternary`, `intel-gemm` [TRACKED] — OpenCL
   device-vs-host checks at 27B geometry.
2. `kindi/intel_step.py` teacher-forced 2B-oracle pattern [TRACKED] — staged
   in `ddbfa0c` (wire + CPU-oracle tests); it is the K7–K11 harness, and the
   `KINDI_INTEL_GATES=0` / `KINDI_INTEL_DELTA=0` flags isolate each landing.
3. The XPU DPAS pilot's `device_selftest` pattern (exact int32 group sums,
   fp32 reference, negative control) for any I1 follow-up.

### 6.2 Milestone Claims

| Milestone | Claim file | Gate (all currently unregistered) |
|-----------|------------|-----------------------------------|
| K1–K4a exact | — | already covered by tracked probe pages; no new claim needed |
| K4b stage | `arc-k4b-2026xxxx.json` | wire + CPU-oracle test; −4.9% step-time row re-measured from committed code |
| K5–K6 stage | `arc-k5k6-2026xxxx.json` | wire + tests; re-measure the 876.271 → 833.134 ms/step row from committed code (today's page cites untracked source and greedy-token identity, not 8/8 — do not overstate it) |
| ARC-1 (K7–K10) | `arc-k7k10-2026xxxx.json` | still unregistered: the ARC-1 pages exist (`benchmarks/2026-11-27-...-2b-k9k10/`, `...-27b-k9k10/`) but the milestone claim file was never written; gate as stated (blocking reads → ~73/step, i.e. 16 fewer queue ops at 27B, tokens exact) is met on reads/exactness but NOT on speed (587.7 → 591.2/595.5) |
| K11 | `arc-k11-2026xxxx.json` | still unregistered: the K11 pages exist (`benchmarks/2026-11-27-...-2b-argmax/`, `...-27b-argmax/`) but the milestone claim file was never written; gate as stated (argmax on device, tokens exact) is met, plus a nominal speedup |
| ARC-6 (2.5 27B verify) | `arc-verify-25-27b-2026xxxx.json` | 4/4 exact — requires the §5 engine path first; `verify` has no `--device` flag today |
| P5 gate | `arc-p5-2026xxxx.json` | ≥5 tok/s on 2.5 27B |

### 6.3 Benchmark Pages

Each claim gets a `docs/benchmarks/2026-11-xx-i7-8086k-arc-a770-<milestone>/`
with `README.md`, machine-readable JSON, and the claim entry — the same shape
as the K5/K6 page, except with committed code behind the numbers.

---

## 7. Build System [PROPOSED]

No CMake precedent exists in the tree. The working precedent is
`kindi/intel_sycl.py` [TRACKED]: resolve the compiler under `KINDI_ONEAPI_ROOT`
(default `C:\Program Files (x86)\Intel\oneAPI`, overridden on this host),
take MSVC from `KINDI_VCVARS` (found with vswhere on this host),
drive `icpx -fsycl` from a generated `.bat`, and record compiler + oneAPI root
in the report. The 2026-11-27 XPU pilot built this way (vcvars + icpx
`-fsycl -O2 -shared`); note its two Windows-specific findings for any
`libksycl` attempt: `os.add_dll_directory()` is required before `ctypes.CDLL`
(Python ≥3.8 ignores PATH), and exported C functions need
`__declspec(dllexport)` (Linux default visibility does not apply).

---

## 8. Risk Mitigation

| Risk | Likelihood | Mitigation |
|------|------------|------------|
| Level Zero driver bugs | Medium | Test on multiple driver versions; the repo probe (`kindi intel-info`) already records loader + driver per run |
| USM allocation failures (4 GB cap) | High | Chunk pack upload at the 4095 MiB driver cap; use shared USM for staging |
| Kernel compile time | Low | AOT build; cache SPIR-V binaries |
| SYCL kernel divergence from OpenCL | Medium | Line-by-line port from verified OpenCL; same 2B-oracle validation |
| P5 gate (5 tok/s) unreachable | Medium | Phase B target −100 ms/step; if miss, document honestly |
| Linux A770 unavailable | Medium, not blocking | Kernel bring-up (K7–K11, I1 follow-ups) proceeds on Windows — oneAPI 2026.2 + Level Zero already enumerate and run here. Linux is the M2 *integration* target only |
| DPAS slower than vector path (I1/G3) | Measured-open | XPU pilot 2026-11-27: correct (~1e-7) but 78 GB/s at M=1 vs the 336 GB/s gate. Prefetch / 2D block loads / DP4A-for-M1 are the named follow-ups; vector path stays default until one wins ≥1.5× |

---

## 9. File Manifest

### New files

```text
[PROPOSED] kindi/sycl/
  CMakeLists.txt (or follow the intel_sycl.py vcvars+icpx precedent — no CMake in tree)
  include/ksycl.h
  src/abi.cpp, context.cpp, usm.cpp, pack.cpp, model.cpp
  src/kernels/: rms_norm, pack_gemv, concat, silu_mul, ssm_gates, conv1d_silu,
    delta_rule, attention, argmax, embed  (names follow K1–K11, not the draft's)
[PROPOSED] kindi/backends/arc.py
[PROPOSED] tools/arc_kernel_val.py  (or extend the tracked intel-* probes)
[PROPOSED] docs/claims/arc-*.json (per milestone)
```

### Staged since (scratch that blocked citations, now tracked)

```text
[TRACKED since ddbfa0c] kindi/intel_step.py  (K1–K6 + teacher-forced oracle)
[TRACKED — lands with this doc update] kindi/intel_step.py  (K7 l2norm_heads + gdn_delta)
[UNTRACKED-SCRATCH] kindi/mmproj.py     (vision-projector tier, unrelated to Arc decode)
[UNTRACKED-SCRATCH] kindi/.tmp_batch.c  (CP1 CPU batch sketch)
```

### Modified files (all [PROPOSED], none implemented)

```text
kindi/engine.py          # make_engine → ArcBackend (no Intel path today)
kindi/__main__.py        # CLI integration (intel-step/intel-run/intel-norm landed; no --device on verify)
kindi/verify.py          # Arc verify path (plan.py currently reports n/a on Arc)
kindi/bench.py           # Arc bench path
docs/INTEL-ARC.md        # Status update
docs/ROADMAP.md          # Phase B milestones
docs/MANUAL-HELP-NEEDED.md # Linux A770 status (M2 integration target)
```

---

## 10. Timeline & Dependencies (re-grounded)

| Week | Deliverable | Depends on |
|------|-------------|------------|
| 1 | Stage K4b/K5/K6: wire `intel-step`, add oracle tests, re-measure from committed code | untracked scratch review |
| 2 | K7 delta rule on device; 2B-oracle match | staged K5/K6 |
| 3 | K8–K10 attention on device; blocking reads → ~73/step | K7 (done 2026-11-27 as ARC-1: reads/exactness met, speed gate missed, default off) |
| 4 | K11 device argmax; P5 re-measure | ARC-1 (done 2026-11-27: K11 exact + nominal win, default on; P5 re-measured at 583.310 ms/step, ~2.9x away) |
| 5 | I1 follow-ups (prefetch / 2D loads / DP4A-for-M1) or park I1 with measured no-go | XPU pilot |
| 6 | ArcBackend + `make_engine` path; SYCL lib build by the §7 precedent | K7–K11 |
| 7 | ARC-6 verify on 2.5 27B (needs a `verify` device path); claims recorded | engine path |
| 8 | Docs + claims + benchmark pages | all above |

**Critical path:** staging the untracked K4b/K5/K6 code (Week 1) — everything
else is sequential kernel bring-up with exactness gates. Linux A770 is needed
for Week 7 only; Weeks 1–6 run on this Windows host.

---

**Design Owner:** Agent (execution) + Owner (Linux A770 for M2 integration;
Windows kernel work needs no owner action)
**Review Date:** 2026-12-03 (Week 1 checkpoint: K4b/K5/K6 staged?)

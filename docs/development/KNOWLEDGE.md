# Engineering knowledge

Durable operational facts that do not belong in a single decision, requirement or user
guide. Keep commands copy-pasteable and avoid local machine paths and credentials.

## Model and card facts worth not re-deriving (2026-11-25)

- **Bonsai 2.5 27B is `qwen35` with `full_attention_interval = 4`**: 64 blocks, 16 full-attention
  (3, 7, ... 63) and 48 Gated-DeltaNet, width 5120, ffn 17408, 24 Q / 4 KV heads at 256 dims, partial
  RoPE 64, mRoPE sections `[11,11,10,0]` (text-degenerate), base 1e7, eps 1e-6
  (`qwen35.attention.layer_norm_rms_epsilon`), vocabulary 248320, context 262144. Block tensor counts
  are 11 (full) and 14 (GDN), counted from the files on 2026-11-25; `docs/BONSAI-2-SUPPORT.md`
  section 1a has the table, the file sizes and the CPU run.
- **The `-mtp` file's `blk.64` is a full-attention block with 15 tensors, eight of them Q4_0, priced
  from the file's own table at 238,983,168 B (239.0 MB)**, borrowing `token_embd` and the folded
  `output.weight`; it needs a K/V ring and no GDN state. The base file has 851 tensors, the `-mtp`
  file 866 (the difference is `blk.64`) plus `qwen35.nextn_predict_layers = 1`. `docs/MTP.md` has the
  details, and the note that a CPU speedup or 83-88% acceptance figure circulating for it is not ours.
- **A vision projector is a separate `mmproj-*.gguf` of about 600-930 MB**; `kindi mmproj` prices one
  and holds it in host RAM (`mmproj_place = ram`, the default) so it never takes VRAM from the
  language model, and `kindi plan`/`/health` report that decision once a pack records a size
  (`kindi mmproj FILE --record PACK`). No build implements the encoder yet, so image requests are
  still refused with a 400; `docs/ROADMAP.md` has the V0-V4 ladder.
- **The Arc A770 reads at 385 GB/s in practice (69% of the 560 GB/s spec) and its launches cost
  about 8.8 us**; the shipped per-matrix GEMV pattern loses 48% of a token to ramp and drain between
  401 small matrices, and one persistent launch at `parts=1` is 1.76x. `docs/INTEL-ARC.md` has the
  table; zero-filled weights are up to 2.4x faster than random ones (memory compression), so never
  measure bandwidth on zeros.
- **Bonsai 2.5 has a verify reference:** `kindi verify` resolves to
  `kindi/reference-2.5-27b.json` and passes **4/4 prompts** on the CPU engine
  (`40/40, 3/3, 40/40, 40/40`; every greedy token matches). The A770 server check is
  token-exact for its teacher-forced tokens. The `-mtp` head is recorded in
  `kindi_pack.json`, not wired for drafting.
- **The pack is 7,242 MB from a 6 GB GGUF** (codes 6.717 GB, scales 0.42 GB, f32 0.105 GB), and the
  CPU engine loads it in about 340 s here at 4.02 tok/s (the 2026-11-25 CPU page, not this header).

## Ternary zero structure (2026-12-05)

- **Individual zeros are not tile sparsity.** The local 2B, 4B, 9B and 2.5 27B
  packs are 31.7-32.8% zero trits, but every 8x8 and 16x16 tile has a non-zero
  trit; the only 1x128 groups found are 224 in the 2B's `blk.0.attn_qkv.weight`
  (0.228% of that tensor), and the same tensor holds all 224 zero fp16 scales
  (4B/9B/27B have none). The roadmap's 15% structured-skip gate is a measured
  no-go, not an unmeasured premise. `tools/zero_tile_audit.py` is the read-only
  scanner; the decision and test contract are in
  [ZERO-TILE-AUDIT.md](ZERO-TILE-AUDIT.md). Re-measure any new pack family
  before proposing a skip.

## Packaging and installed entry point (2026-12-08)

- `kindi.VERSION` is the display/installer identity (`0.9.6-fork`); `kindi.PACKAGE_VERSION`
  derives the PEP 440 local version (`0.9.6+fork`) for distribution metadata. `pyproject.toml`
  declares the version dynamically from that attribute, so a release bump changes one literal.
- `python -m pip install -e .` is the developer install; it exposes `kindi` as a console
  script and keeps `python -m kindi` working. Core dependencies are NumPy only; install
  `.[server]` for the modern FastAPI/Pydantic/uvicorn stack, including Jinja2 for the Gemma 4,
  Inkling 2 Mini and Lightning chat renderers. The legacy CUDA 10.2 / Python 3.10 pins in
  `requirements-runtime.txt` are still separate and are not implied by the core install.
- `kindi.__version__` is the runtime/display identity used by pack manifests, `/health` and
  `kindi --version`; a checkout may append the commit. It deliberately keeps the `-fork`
  display suffix and is **not** PEP 440. Only `kindi.PACKAGE_VERSION` is package metadata, so
  never pass `__version__` to a packaging tool.
- Package data includes `*.c`, `*.cu`, `*.cuh`, `*.h`, `*.json`, `*.jsonl` and `COMMIT` under
  `kindi/`. The wheel has no model weights; those remain downloads/`kindi convert` output.
  `tests/test_packaging.py` pins this boundary, builds a real wheel from a temporary source
  copy, and installs that copy editable into a temporary venv to run the console script. Build
  a wheel by hand with `python -m pip wheel . --no-deps --no-build-isolation`; the filename is
  `kindi-0.9.6+fork-py3-none-any.whl`.

## Runtime-pin lane (2026-12-08)

- `requirements-runtime.txt` keeps the full legacy CUDA 10.2 / Python 3.10 install.
  `tests/requirements-runtime-server.txt` is its CPU-only server subset for the `runtime-compat`
  CI job; it is deliberately not the modern `tests/requirements-test.txt` stack.
- Starlette 0.19's TestClient uses `requests` and the pre-4 anyio portal. Pin `anyio==3.7.1` as
  well as `requests`; newer anyio removes `start_blocking_portal` and the pinned TestClient fails
  before touching Kindi. Jinja2 is in the runtime server subset because the Gemma 4, Inkling 2
  Mini and Lightning chat renderers import it.
- Run the lane's actual command with a Python 3.10 interpreter, for example via `uv venv
  --python 3.10`; a modern Python run cannot prove the old FastAPI/Pydantic stack.

## Coverage floors (2026-12-08)

- `tests/coverage_floors.json` now pins **62** CPU-reachable modules. The 2026-12-08 additions are
  `sessions.py`, `dsv41_server.py`, and the CPU-reachable `qwen4exp_arc/cli/gen/meta/quant`
  modules. The seven 2026-12-08 additions are each ten points below their measured full-suite
  coverage value, not a target; older floors have their own recorded margins. The clean run was
  **2,852 passed / 66 skipped / 5 warnings at 44.77% total**, and all 62 floors pass.
- Qwen4exp cache/reference/MTP/GPU files stay out when the CPU run does not import them; a missing
  module fails the gate, but a fake 0% floor would not protect anything.
- `tests/test_check_coverage.py` protects the required set. `tools/check_coverage.py --coverage
  <report>` is the gate; it reports missing modules and every module below its floor.

## Upstream comparison snapshots (2026-12-08)

- The live gap is [`UPSTREAM-COMPARISON.md`](../../UPSTREAM-COMPARISON.md) §0. Its table belongs to
  one **snapshot base** commit, not to the moving tip. The header names that commit and says that
  the refresh's edits are docs-only on top; do not re-measure a row from the working tree or from
  the tip after a docs commit.
- Re-derive a row at the base commit:

  ```sh
  git rev-list --count v0.9.6..<base>          # commits ahead
  git rev-list --count <base>..v0.9.6          # commits behind (0)
  git diff --shortstat v0.9.6 <base>           # changed files, insertions, deletions
  git ls-tree -r --name-only <base> | wc -l    # tracked files
  git ls-tree -r --name-only <base> -- tests | grep -c '/test_.*\.py$'
  git ls-tree -r --name-only <base> -- docs/benchmarks | grep -c 'README\.md$'
  git ls-tree -r --name-only <base> -- docs/development/requirements | grep -c 'REQ-'
  ```

  `ls-tree` counts tracked files only, so untracked evidence and scratch are excluded by design.
  The CI job count is the 10 jobs in `.github/workflows/ci.yml` at `<base>`; the five manual GPU
  jobs are separate in `gpu-smoke.yml` and `blackwell-fp8.yml`. Claims are
  `python tools/check_claims.py`.
- [`UPSTREAM-COMPARISON.md`](../../UPSTREAM-COMPARISON.md) §0 is the canonical table.
  [`UPSTREAM-CONTRIBUTION-PLAN.md`](../../UPSTREAM-CONTRIBUTION-PLAN.md) §2/§9 repeats its
  headline counts, and the `AGENTS.md` worktree table repeats the tip hashes. Update the plan and
  handoff from the comparison; a count or hash that is only in one place is drift.

## Main handoff (2026-12-08)

- `main` is checked out in the **primary worktree**, not this worktree. Check it is clean, then
  fast-forward:

  ```sh
  git worktree list
  git -C <primary-worktree> status --short
  git -C <primary-worktree> merge --ff-only <tip>
  ```

  `git branch -f main <tip>` fails while `main` is checked out there. Do not push unless asked;
  `origin/main` and `myfork/main` stay behind until a push.

## Benchmark evidence logs (2026-12-08)

- `.gitignore` ignores `*.log`, but benchmark evidence logs can be tracked (the 2026-11 pages
  are). Add one with `git add -f` only after scanning it for credentials and local paths.
- A log with a local path or other machine data stays untracked. Mark it as a local probe log in
  the evidence README and keep the measured fields in the tracked README/JSON. The 2026-12-08
  presence `identity.log` (it names local user directories) is that case.
- The 2026-12-08 served presence-sampler A/B on the Arc A770 is
  [`docs/benchmarks/2026-12-08-i7-8086k-arc-a770-presence-ab/`](../benchmarks/2026-12-08-i7-8086k-arc-a770-presence-ab/README.md).
  It is the current evidence set that pairs tracked README/JSON files with the local `identity.log`.
- Every file named in an evidence page's file list must be tracked or labelled local. A reader
  should not have to guess whether a named log exists in the record.

## Verification layers

| layer | command | what it proves |
|---|---|---|
| Parse and unit gate | `python -m compileall -q kindi && python -m pytest tests/ -q` | Python modules parse; CPU-only behavior and guards hold. |
| CPU build/smoke | `KINDI_CPU_SMOKE=1 KINDI_CPU_CACHE=<cache> python -m pytest tests/test_cpu_build.py tests/test_cpu_threads.py tests/test_cpu_smoke.py -q` | The native CPU library builds and loads (a compiler is required). |
| CPU exactness | `KINDI_CPU_PACK=<pack> python -m pytest tests/test_cpu_layers.py -q` | Per-layer CPU execution matches the reference. |
| GPU exactness | `python -m kindi --pack <pack> --ctx 1024 verify` | Greedy output matches the reference for the selected engine. |
| Generated docs | `python -m kindi.config_reference --check`, `python -m kindi.support_matrix --check`, `python docs/benchmarks/build_cross_mode.py --check` | Generated references match source. |
| Packaging | `python -m pytest tests/test_packaging.py tests/test_version_consistency.py -q` | Distribution metadata, PEP 440 version, console script, package data and display-version consistency. |
| Runtime pins | `python -m pytest tests/test_runtime_server_compat.py tests/test_server_sessions.py -q` on Python 3.10 with `tests/requirements-runtime-server.txt` | The documented FastAPI/Pydantic/TestClient stack still passes the shared server boundary. |
| Coverage floors | `python tools/check_coverage.py --coverage <coverage-json>` | Every floored CPU-reachable module is present and at or above its measured floor. |
| Project memory | `python tools/project_memory.py --check` | Requirement history is current. |
| Docs links | `python -m pytest tests/test_docs_links.py -q` | Local Markdown links resolve. |

## Configuration and generated files

- Precedence is built-in defaults < config file < environment < command-line flags.
- `docs/CONFIGURATION-REFERENCE.md` is generated from `kindi/config.py` and the
  `KINDI_*` environment reads. Regenerate it after adding or moving a key.
- `docs/SUPPORT-MATRIX.md` is generated from the model catalog, conversion formats, K/V
  modes and CPU ISA checks. Regenerate it after a support change.
- `docs/benchmarks/CROSS-MODE.md`/`.csv` are generated from measured benchmark files.
- Generated files are checked by tests; a green unit suite does not excuse a stale
  generated reference if you have not run the generator.

## Support boundaries worth remembering

- The exact head and `kindi verify` are the exactness reference; benchmark throughput does
  not replace correctness.
- The 9B's Hadamard block is 4096. A **single card** folds it in 512-point chunks with the
  high-precision activations (`kindi/tp.py`, `KINDI_TC_HP=1` selected automatically; measured
  4/4 exact on the 4060 Ti, 2026-11-18). A **two-card tensor-parallel split** still refuses
  anything but Hadamard 1024 (`tp.py::build_plans`), so 4096 stays single-card (or plain-engine)
  only. The older "the 9B plan is refused" note was the pre-`KINDI_TC_HP` behaviour.
- The 4B tensor-core path uses the standard decode attention because split flash-decode
  diverges on its 2560-wide plan. This is a conditional pass, not a claim about split
  decode on that geometry.
- The 27B plain engine refuses grouped head dimensions it does not support. A refusal is a
  known boundary, not a benchmark failure.
- `k8v4` is experimental, opt-in and quarantined; it is not token-exact (2B verify 2/4 against
  the fp16 reference). See the requirement and decision records before touching it. It keys on
  the head size, not the model name (`spec.py::kv_plan`; the value kernels cover head_dim 256),
  and the plain engine refuses it outright (`KINDI_KV=k8v4` needs the plan engine).
- The 27B GGUF published as `Ternary-Bonsai-2-27B-PTQ1_0.gguf` carries `general.name = "Hf"` and
  `general.basename = "folded"`, so `kindi info`/`kindi plan` print **Hf** as the model name - it is
  faithful metadata, not a conversion defect. `verify` still finds its reference, because
  `reference_for` reads the size from `source_file` (`-27B-` -> `reference-27b.json`). The pack is
  64 layers, width 5120, head_dim 256, Hadamard block **1024** (the tensor-core-friendly case),
  ~7,242 MB, and a full convert takes ~6 minutes on an i7-8086K.
- CPU support requires AVX and chooses one of five explicit ISA tiers (AVX2/FMA/F16C,
  AVX2/F16C, AVX2/FMA, AVX2, AVX-only). Forced-tier exactness on an AVX2 host is not a
  native Sandy Bridge/no-FMA hardware claim.
- The dense Bonsai CPU+GPU tandem runtime is implemented for the 2B/9B in `cpu-first`
  and `gpu-first` placements, with 27B also gated after generic GQA support; the
  Nanbeige host-layer path and MoE/Gemma tandem remain separate.

## Compilers and static analysis on a Windows host

Exact install locations are machine data, so they are not written here (see the note
at the top of this file); the local record with the paths and the versions this host
was verified against is the gitignored host-tools sheet under `bench-logs/`.

- **clang builds the CPU engine.** `kindi/cpu.py:_find_cc` resolves `KINDI_CC`, then
  `PATH`, then a standard LLVM install, so a clang under `Program Files` is used without
  any setup; `kindi caps` prints the compiler it found. The build needs `-mavx2 -mfma
  -mf16c` (the source refuses to compile without AVX).
- **`clang --analyze` is the cheap bug finder for `kindi/kcpu.c`.** Run it with the same
  ISA flags, or the file's own `#error` and `__m256` errors hide the real findings. It
  currently reports two warnings and both are understood: an "assigned value is garbage"
  at the attention rotation that is a false positive (`rms_rows(..., 1, HD)` writes exactly
  `HD` elements; the analyzer does not follow the store through the callee's loop-bound
  parameter), and one dead store of `R` that is left in place on purpose so the engine's
  source hash, and therefore its 4/4 CPU verify evidence, stays valid. Re-run it after any
  change to the C engine and treat a third finding with the same care.
- **Cppcheck 2.22.0 covers the C engine too**, in C mode:
  `--enable=warning,performance,portability --std=c11 --language=c
  --suppress=missingIncludeSystem`. It is clean on `kindi/kcpu.c` today. It cannot see the
  OpenCL kernels, which live in Python string literals (`kindi/intel_gemm.py`, `intel_ternary.py`,
  `intel_cl.py`); those are checked by running the probes against the host reference instead.
- **Intel oneAPI (SYCL/DPC++) is the REQ-0020 M2 toolchain.** `sycl-ls` enumerates the
  backends. It finds the Arc A770 **through Level Zero** only when the oneAPI `bin` directories
  are on `PATH`: the Unified Runtime adapter is loaded from there, so running the installed
  `sycl-ls.exe` by absolute path with a bare `PATH` lists OpenCL devices and no Level Zero
  device. `kindi/intel.py` therefore locates the install (`KINDI_ONEAPI_ROOT`, then
  `ONEAPI_ROOT`, then the default root) and runs the installed `sycl-ls` with those directories
  prepended; `KINDI_ONEAPI_ROOT=<root> python -m kindi intel-info` then prints the L0 device.
  Current `sycl-ls` prints `[backend:kind][backend:index]` per device while older builds printed
  `[backend:kind:index]`; the parser accepts both. `icx-cl` drives MSVC and needs its environment
  (`vcvars64.bat` or a Developer PowerShell); `icpx`/`dpcpp` do not, and `icpx -fsycl` builds the
  smoke after `vcvars64.bat`. `python -m kindi intel-sycl` runs the exact vector-add smoke on
  Level Zero; the engine still has no SYCL backend, so no backend or support claim exists.
- **A CUDA toolkit installer for the NVIDIA route is kept on the host but not installed**, and
  no CUDA device is visible (see `docs/MANUAL-HELP-NEEDED.md` §4), so nothing NVIDIA-side can
  be measured from here.

- **The generic fallback backend is a llama.cpp proxy (REQ-0019 T4.4).**
  `kindi/backends/llamacpp.py` (registered `llamacpp`) is the registry wildcard:
  it declares no model ids or architectures, so it is chosen only for models
  nothing more specific serves. It forwards generation to a running
  `llama-server`'s `/completion` with `stream: true` and consumes the SSE
  incrementally; point it with `KINDI_LLAMACPP_BASE_URL`
  (default `http://127.0.0.1:8080`) and `KINDI_LLAMACPP_API_KEY`. `load()`
  probes `/health` and `/props`, recording reachability and the slot context in
  `info()`; the missing-server error is raised by `generate()` with the
  `llama-server -m <model.gguf>` remedy. It renders ChatML itself (llama.cpp's
  own chat template is bypassed) and cannot do constrained decoding (a
  `token_filter` raises). `tests/backends/test_llamacpp.py` and
  `tests/backends/test_llamacpp_stream.py` cover it with injectable openers
  and a streamer; a live server is the one unrun gate.
- **A registered backend is not a servable one, and the gap is now the app
  boundary.** `kindi serve` builds `server.Kindi`, which is an engine face
  (ctx, tokenizer, `Runner` prompt cache, sampler), not the Backend contract.
  A probe (2026-11-25) mounted a proxy-shaped object on `create_app` and got
  200 from `/health`, `/v1/models`, `/metrics`, chat and SSE with the existing
  400 for structured output - so routing is not what blocks a gateway. The
  backend side landed 2026-12-07: `llamacpp` consumes llama-server's SSE
  incrementally (`stream: true`; per-chunk tokens, held-back stop strings,
  upstream close on cancel), probes `/props`
  `default_generation_settings.n_ctx` into `info()['context_length']`, and
  reports upstream `timings` counts and rates in the done event. What still
  blocks a gateway is the app's `eng.ctx`/`check_prompt` contract, the
  prompt-cache gauges (`Kindi.runner`), and the live `llama-server` gate; the
  serving decision stays deferred. Do not fake a `Runner`.
- **llama-server's streaming `/completion` wire shape:** one JSON object per
  `data:` line; each chunk carries `content` and `stop`; the final chunk
  carries `stop_type` (`eos`/`limit`/`word`/`none`), `truncated`,
  `tokens_evaluated`, `tokens_predicted`, `tokens_cached`, and `timings`
  (`prompt_n`, `prompt_ms`, `prompt_per_second`, `predicted_n`, `predicted_ms`,
  `predicted_per_second`, optional `cache_n`). `GET /props` carries
  `default_generation_settings.n_ctx` (some builds also accept a top-level
  `n_ctx`). The backend decoder reassembles lines across arbitrary chunks, so
  a chunk boundary inside an event is not a lost token. llama-server marks its
  final chunk with `stop: true` or a terminal `stop_type` (`eos`/`limit`/`word`);
  `stop_type: none` means still generating. A stream that ends without a
  terminal marker is a dropped connection, not a normal stop, and the proxy
  raises rather than fabricate a completed reply.
- **`Backend.capabilities` is declared, not `None`.** The base contract carries
  `capabilities: "BackendCapabilities"` as an annotation only, so a subclass
  assigns its own object without a mypy override error and
  `registry._capabilities_for` still gives an unannotated backend a default
  (it uses `getattr`). Initializing it to `None` was what produced the same
  `assignment` finding in six adapters.
- **`tools/grammar_cost.py` reads the mask cache's miss counter.** The grammar
  caches moved from dicts to the bounded `StateMaskCache` LRU, so `state in
  cache` no longer works; `walk()` marks a step as a hit when
  `cache.misses` did not change. `tests/test_grammar_cost.py` pins it with a
  tiny vocabulary and the real cache class.

- **A constrained mask miss is three costs, not one.** `TokenClassTable.allowed` first asks the
  grammar for safe character sets (`_token_safe_sets`), then either takes the broad-safe slice or
  walks the token trie (`_trie_allowed`). Until 2026-11-24 the broad path also paid two
  whole-vocabulary `np.unique` sorts (`_outside_ids_for` via `np.setdiff1d`) and a 248,320-element
  Python scan (`_safe_ids_for`); both were waste, and both are now linear or slice-based.
- **Inside the trie walk the cost is the automaton, not the trie.** Profiled 2026-11-25: a schema
  mask miss makes ~8,300 `jsongrammar._step` calls, ~8,200 of them one per distinct token-start
  character (91% rejected), with only two distinct states per miss and 761 nodes for the
  end-of-document `trail` state; the id sort and `_chars_under` are rounding error. So the cost
  model is "one Python transition per distinct first character", and the useful lever is to skip the
  characters that state cannot accept: `JsonGrammar._accepted_chars` returns a *superset* of them
  from the fields `_step` reads (schema stack for a key, surviving terminals for a keyword, target
  node for a value slot, fixed sets for the structural modes), and the walk then looks up only those
  characters in a node's children — 8,303 -> 38 steps, median miss 4.923 -> 0.119 ms (41.37x), with
  every mask equal to the full-vocabulary sweep (2026-11-25). Sharing one `character -> next state`
  memo across states is what the first attempt did, and it was withdrawn: the cached states embed the
  schema stack, so a warm table answered with another state's stack and returned wrong masks, and a
  first-visit-only oracle cannot see it — compare *after* warming. A superset hook is safe because an
  extra character only costs a step; a shared cache of states is not, because a wrong state changes
  the answer.
- **The server's constrained overhead is mask + pick, and they are comparable.** An instrumented
  CPU server (2026-11-24) attributed a 24-token structured reply to `allowed` at 8.8 ms/call and
  `Sampler._logits` at 4.4 ms/call before the refactor; after it, 6.3 and 3.0. `_logits` is only
  wasteful when `ylog_map` is None: it then builds `arange(vocab)` for ids that are the array
  positions, which `_masked_logits` avoids. A request with a frequency/presence penalty needs the
  ids back, so it still takes `_logits`.
- **Measure the arms at the same reply length.** Comparing a 24-token structured reply with an
  8-token unconstrained one overstates the constrained overhead (the per-token cost is not linear
  at the start of a reply). `docs/benchmarks/2026-11-24-i7-8086k-cpu-mask-fast/measure.py` posts
  both shapes with `max_tokens=8` and interleaves the runs; the unconstrained arm doubles as the
  host-noise control.

## Upstream PRs against 0.9.6 (2026-12-07)

- **Queue snapshot (2026-12-07):** 14 open upstream PRs by `atimelessrage`, checked
  against `v0.9.6` (`93ac6b0`). The two Intel starting points are #87 (Arc engine) and
  #53 (read-only Intel probe); #98/#99 are Dory follow-ups that merge cleanly from 0.9.0;
  #55 is held; #66–#71 and #77–#79 are one held adapter/tandem stack. The canonical
  per-head ledger is
  [`UPSTREAM-CONTRIBUTION-PLAN.md`](../../UPSTREAM-CONTRIBUTION-PLAN.md); do not copy live
  heads or conflict counts here. The copy-ready maintainer summary is
  [`UPSTREAM-PR-OVERVIEW-20261207.md`](UPSTREAM-PR-OVERVIEW-20261207.md).
- **#87 backend-choice evidence:** the earlier synthetic packed-ternary GEMV A/B at
  4096x8192 measured `rows4` 0.0690 ms vs scalar 0.0936 ms (1.357x), 129.88 GB/s
  effective and 972.80 GFLOP/s, bit-exact. This is a kernel A/B, not steady-state
  bandwidth; no int8 matrix-throughput result exists and no fresh A770 run was made on
  the updated head. The maintainer's 2026-12-01 review comment asks for GEMV bandwidth
  plus int8 matrix throughput.
- **Do not add speedups to #87:** resident decode/fusion and the 5-trit
  pack/speedup are follow-ups behind the Arc engine review, not part of #87; no new
  PR was opened for them. The measured 5-trit result is 27B **119.012 -> 55.025
  ms/token (8.40 -> 18.17 tok/s, 2.16x)** with **1,286 -> 645 enqueues**
  ([evidence](../benchmarks/2026-12-07-i7-8086k-arc-a770-5trit-speedup/README.md)).
  The 2B Arc server `verify` passes **4/4 prompts (40/40 each) at 21.9-23.4 tok/s**
  ([RESULTS.md](../benchmarks/2026-12-07-i7-8086k-arc-a770-2b-server/RESULTS.md)).
  Neither is a support claim.
- **PR text:** the live PR body is the source of truth; do not keep a second body copy
  in the plan. See L-0015.

## Git archaeology

```sh
git log --follow --oneline -- docs/development/requirements/REQ-0001.md
git show <commit>:docs/development/requirements/REQ-0001.md
git log -S'REQ-0001' --all -- docs/development/requirements
git show <deletion-commit>^:docs/development/requirements/REQ-0001.md
```

The generated history records 12-character abbreviations. Use the full hash from
`git log` when a command needs it. Never rewrite a requirement ID to hide a reversal; add
a new decision or mark the old one superseded.

## External documentation

- User-facing behavior: `README.md`, `docs/*.md`, `examples/`.
- Agent-facing API usage: `docs/AGENTS.md`.
- Installation and release: `docs/INSTALL.md`, `docs/RELEASE-CHECKLIST.md`.
- Support claims: `docs/SUPPORT-MATRIX.md` and the per-card pages.
- Internal process: this directory.
- The fork README is the official 0.9.6 body plus a top fork-delta table. The checked-in
  CUDA Dockerfile is the legacy Python 3.6/CUDA 10.2 image and cannot run this tree; do
  not restore upstream Docker run/build examples until its base is upgraded. The ROCm
  Dockerfiles remain the AMD build path.

A user-visible behavior change is incomplete until the external page and examples are
updated. Run the docs-link test after moving or renaming a page.

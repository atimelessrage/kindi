# AGENTS.md - working on Kindi

Kindi is a custom inference engine for ternary Bonsai models (plus Gemma 4 and Nanbeige), with a
CUDA/CuPy backend, a CPU backend, an OpenAI-compatible server and a one-command installer.
`docs/AGENTS.md` is the guide for agents that *use* the API; this file is for agents that
*change the repository*.
Keep this file current: it is the handoff document. Tick a step when it is done and add one line of evidence (command + result). A task must be resumable from this file alone.

## Current state (live — read this first)
### Handoff
- **2026-12-04 Arc model readiness + 27B server check:** `kindi intel-support PACK|GGUF` (new `kindi/intel_support.py`) reports, from metadata only, each family's actual Arc path and fit: Bonsai 2.5 27B `server` (the shared `kindi/intel_gate.py` model-tag + width-5120/64-layer gate, codes/dpm/f32 bytes, chunking and f16/q8_0/k8v4 host K/V); a same-shaped Bonsai 2 27B is refused until its own pack is run, smaller Bonsai packs `probe` (`intel-step`), Dory `reference` (Q5_K + Q6_K `ffn_down` device bytes, host-wide/Q6-V bytes, loop KV envelope), and Inkling `none` with the CUDA/NVRTC-only reason and CPU command. `kindi cards` and `kindi models` now list the A770 (they printed no GPU on this host before); Arc is deliberately not counted in the CUDA `fits` arithmetic. `ArcStep` allocates its two f16 device K/V vectors only on the opt-in device-attention path, so the default host-attention server path no longer reserves 128 MiB at 2K / 1.5 GiB at 24K. Live: `tests/test_intel_server.py` **2 passed in 151.99 s** (token-exact CPU comparison, saved-opening resume, branch/checkpoint restore), the real `kindi serve` route answered `/v1/models` plus a one-token completion, and `intel-step` on the 27B **240.569 ms, `match: true`, `kv.device_bytes: 0`**. `Q5KMatVec.matmul` now reuses its output buffer (input stays a fresh `CL_MEM_COPY_HOST_PTR` upload); synthetic 100-call 2048x2048 Q5_K 0.457-0.493 ms vs 0.501 pre-change (recorded as an allocation reduction, not a speed claim), Q5_K/Q6_K 22 passed, real Dory file still first token 6993/top-5 `[6993, 2549, 1957, 1603, 1605]`. Evidence `docs/benchmarks/2026-12-04-i7-8086k-arc-a770-bonsai27b-server/`; docs `INTEL-ARC.md`, `CARDS.md`, `CARD-SUPPORT.md`, `DORY.md`, `ROADMAP.md`. No Inkling Arc backend exists and none is claimed; M3/2B server/installer/`kindi verify` remain open. Focused `test_intel_support.py`, `test_intel_step.py`, `test_intel_q5k.py`, `test_intel_q6k.py` 65 passed / 4 skipped; **post-audit fixes (2026-12-04):** the Arc gate now requires the measured 2.5 27B model tag as well as its shape (`kindi/intel_gate.py`, shared by engine/plan/report; a same-shaped Bonsai 2 27B is refused and that refusal is pinned), generated commands use the valid global order with host-aware quoting and an absolute Dory tool path (any cwd), `kindi plan --help` no longer says "no backend", non-Arc Intel is `not supported` with no Arc models label and only A770 hardware gets the 2.5 rows, the Dory KV line is the whole-model average (98.0 KiB/token at ctx 4096) rather than one layer, and `Q5KMatVec._scratch` creates before releasing (failure leaves the old handle intact, growth releases it) with both paths tested. Live re-run `tests/test_intel_server.py` **2 passed in 158.18 s** after the gate. Final audit corrections: Dory now rejects `--loops` above its 1..4 contract, warns when `--ctx` exceeds the file's declared 262,144 and labels the fit device-only (host K/V separate), the `-mtp` pack is labeled with the same 2.5 server rows, `_human_bytes` formats MiB, and the Dory cwd test proves an absolute tool path. Final full CPU gate **2,363 passed / 57 skipped / 0 failed in 416.71 s**; focused support/plan/engine/catalog/Q5K 87 passed, docs/handoff/config/support 37 passed, quality 185/53/798/243. Logs `bench-logs/full-gate-final3.log`, `bench-logs/quality-final3.log`; committed as `2eeabb7` with handoff/cleanup follow-ups, and local main fast-forwarded to the tip (not pushed).
- **2026-12-04 Dory p2 trace + Q6 V:** `tools/dory_reference.py` now has `--trace-compare` (host-vs-device per-layer trace) and opt-in `--device-q6v`. On the released file at k=1 the p2 12-token prefix first separates at `l_out-0` (3.35e-07, first non-zero) and first amplifies at `l_out-2` (2.56e-04), the same boundary as the p4 trace. Q6 V on the device narrows p2's gap from 0.1082 to 0.0128 but breaks p3 at token 8 (`return` vs `else`, 0.3389), so the gate is **2/4 vs the default host-V 3/4**; host V remains the default. Evidence `docs/benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/`; focused Dory/Q5/Q6 tests 86 passed; p2 k=2 moves from 0 to 1 matched token under device V but still misses (host 0/32 at token 0, device 1/32 at token 1); no p2 binary node dump (the available `llama-eval-callback.exe` rejects Dory).
- **2026-12-03 upstream v0.9.0:** merged `c71b77a` (tag `v0.9.0`) at `282a7f1`, then wired KQ (MiniCPM5/LFM3) and qwen4exp (Qwen3.6 A3B/Qwen3.8) serving, `kindi plan FILE` fingerprint + verify recording, `serve --lora`, and 0.9.0-fork; the fork wins all 45 overlapping files, and the SSE2 CPU tier is deferred because its kernel rewrite conflicts with the fork's batched CPU engine.
- **2026-11-30 CPU q8_0 K/V:** the CPU engine now accepts `KINDI_KV=q8_0` (one row per position and K/V head: `HD` int8 values, then `HD/32` fp16 scales).  `f16` is still the default; single-token, per-layer and batched decode read both layouts.  The 27B cache is 34,816 B/token against 65,536 B f16 (68/272/1,088/2,176 MiB at 2K/8K/32K/64K); f16-vs-q8 greedy ids are identical on the 27B (8/8) and 2B (6/6), and an 8-row 27B q8 batch measured 3.088 s vs 3.464 s single-token (1.12x, equal tokens).  The batch arena now zeroes its scratch and short Q/GDN gate tails, removing a process-dependent disagreement with plain decode.  Evidence `docs/benchmarks/2026-11-30-i7-8086k-27b-cpu-q8-kv/`; tests `tests/test_cpu_kv.py` 10 passed / 1 skipped plus the synthetic batch suite, ABI/arena/config/no-secrets focused runs green.
- **2026-12-04 Arc server path:** `KINDI_DEVICE=intel` now builds `kindi.intel_engine.ArcEngine` for dense Bonsai packs; `make_engine`/`BonsaiBackend` route it and `ArcEngine` gives `Runner`/`Openings`/`Turns` the CPU contract (`M`/`conv`/`Kc`/`Vc`, `feed`/`step`/`reset`, a NumPy `ylog`). Full logits (K11 off) keep sampling and grammars working; f16 K/V and host attention only (q8_0/k8v4 and device attention stay `intel-step` probes); device `M`/conv are read at checkpoints and uploaded after `state_restored`. New fake-device `tests/test_intel_engine.py` (14 passed: the real `Kindi.generate`/grammar path, both host fallbacks, the 27B gate, the `make_engine`/`BonsaiBackend.load` gateway, a failed upload refusing decode until reset, a missing vocabulary closing the step, and the backend close) and hardware-gated `tests/test_intel_server.py` (token-exact CPU + saved-opening/branch cache; skipped here). Full CPU gate 2,309 passed / 57 skipped / 0 failed in 370.05 s; focused 303 passed / 5 skipped, quality 184/53/798/243; no Arc hardware or 27B server run. Parent `dbbfd55`. Responses SDK conformance (2026-12-04): `tests/api/test_responses_sdk_conformance.py` drives non-stream, stream, streaming/non-streaming function calls and the `previous_response_id` 400 through the official `openai` client; `openai_client` reads `KINDI_API_KEY` for a protected `KINDI_API_URL`, and tool rows skip externally. Focused 11 passed; keyed external 3 passed / 2 skipped; full CPU gate 2,319 passed / 57 skipped / 0 failed; no production change, real external pack harness open.
- **2026-11-30 review round:** `Buffy_ReviewAudit_202611300018.txt` is resolved in `docs/development/AUDIT-TRIAGE-20261128.md`; quality 189/53/815/245, Q5_K cleanup/edge tests/81% floor, no full suite or model-scale Dory run. The 07:49 external report is triaged in the same document; it repeats the 11/29 ArcSlow premise because a historical handoff line still carried it, now corrected. The 09:39 `Buffy_ReviewAudit_202611300939.txt` is triaged there too: session-store traversal/corrupt-JSON/Markdown role fixes, fail-closed keyless network bind with the explicit override, generic logged 500s with request ids, bounded off-loop tokenizers, and the relay submit-failure release; focused convert/catalog/server/session/relay/cache/installer/docs tests 286 passed / 1 POSIX skip, config-reference 16 passed, `bash -n install.sh` clean, no full suite or GPU run. The 18:56 `nemotron-3-ultra_ReviewAudit_202611301856.txt` is present but gitignored, so its full content (including the ten Nits the pasted backlog omitted) is triaged in the same document: all four blockers, twelve should-fix rows and ten nits have a verdict; the 22:19 re-report is the same list plus an N-9 note, and its one still-open blocker (the keepalive maximum) is now fixed at 3600 s, while S-9/BW-1/BW-6/BW-10, GPU CI and coverage remain deferred/open; N-9 is fixed (`_regular_size` gives `_dir_bytes` and both block scans the regular-file rule, pinned by two tests), N-7 is deferred with the Python 3.6 CUDA image, and the rest are duplicates or false premises. The edits are the `_turn_state` docstring, a real-`_State` purity test, three contract docstrings and the `_regular_size` guard; the focused five-file run is 62 passed (the N-9 symlink half runs only where link creation is permitted). **2026-12-01:** `nemotron-3-ultra_ReviewAudit_202612010635.txt` is resolved in the same document: all 10 QW, 12 HIF and 15 SU items have a verdict; HIF-9 was the one real new defect and is fixed - `_build` registers any non-null OpenCL program before the create check and `clBuildProgram`, so a failed create or build is released by `_Device.release()` (new fake-device test; `tests/test_intel_step.py` 33 passed / 4 skipped); HIF-6's unreadable-manifest fallback now reads the manifest once and refuses a missing/corrupt/non-object file by name (`tests/test_engine_gateway.py` 14 passed); the rest are already fixed, deliberate contracts, false premises, or deferred structural/device work; the seven Intel/MTP modules that had no coverage floor now have measured ones (55 floors).
- **2026-12-04 review/security pass:** the 2026-12-03 20:12 review, the 2026-12-04 08:06 re-report and the 2026-12-04 08:34 security audit are triaged in `docs/development/AUDIT-TRIAGE-20261128.md`; prompt strings in `messages`, `tools` and `chat_template_kwargs` are capped at 1,000,000 characters (image payloads are exempt only inside message content), grammars/schemas at 100,000 before compilation, and responses carry nosniff/DENY/no-referrer/CSP; full CPU gate 2,293 passed / 55 skipped / 0 failed, quality 184/53/798/243, claims 76 gates/804 numbers; no Arc/CUDA/0.9-engine run. Also 2026-12-04: `docs/FAILURE-MODES.md` records five agent/API failures; the thinking-budget entry exposed and fixed a dense-server leak where `max_tokens` or EOS inside an unclosed thought put it in `content` (now `reasoning` with empty `content`, `finish: length`/`stop`), the generator test was red before the fix and the HTTP contract tests were added after it; focused server/docs/handoff/config 140 passed; full CPU gate 2325 passed / 57 skipped / 0 failed in 370.62 s.
- **HEAD:** `87dce81` "Polish the Arc handoff and clean the committed test" on `merge/upstream-0.8.0` (this handoff-bump commit is one above it, and `main` is fast-forwarded to it); `merge/upstream-0.9.0` remains at the earlier parent `dbbfd55` (2026-12-01: the 06:35 review report is triaged in `docs/development/AUDIT-TRIAGE-20261128.md`; its one new defect, HIF-9, is fixed - `_build` registers an OpenCL program before the build so a failed build is released, pinned by a fake-device test; 2026-11-30: **Dory's Q6_K `ffn_down` runs on the A770: 270 Q5_K/Q6_K tensors (2,176.5 MiB), 2.0 s vs 61.6 s at k=1 and 4.6 s vs 163.1 s at k=4, with the same first token/top-5 and the 3/4 k=1 gate; Q6_K attention-V stays host-side. The CPU q8 batch path works and the arena zeroes short Q/GDN tails; 27B 8-row q8 is 1.12x single-token and token-identical (the synthetic batch test compares full logits). Before it, `a0d9416`: MTP k=1 is measured directly on CPU and Arc: 3/45 (6.7%), 3/3 token-exact, CPU 0.27x with a 2.24-row 2-row verifier, Arc 64.8 ms/draft and 240.0 ms/token, no Arc batch kernel; P5 remains 4.3 tok/s and open. Before it, `3cedac5`: the 09:39 audit fixes were committed, `main` was fast-forwarded to that tip, and pack installation is atomic for both the CLI and `kindi catalog use`, with crash recovery and a per-output lock. Dory's k=1 reference is exact on the third golden and the remaining gap is localized to BF16 head, Q8_K activations and F16 K/V; the four goldens moved 0/4 -> 1/4, p3 32/32, p1/p2/p4 miss at tokens 5/4/5 with 0.1419/0.0719/0.0107-nat gaps. Before it, `5981b7c` resolved the 2026-11-30 review findings and hardened the Q5_K reference. `99b766a`: Dory's Q5_K projections now run on the A770 behind a CPU-reference test.** `kindi/intel_q5k.py` keeps the file's 176-byte Q5_K blocks and runs one dequantizing OpenCL GEMV per projection: one 256-lane work-group per `(row, token)`, the lane's 5th bit from `qh` and its scale/min group from the 12 scale bytes, then a local-memory reduction. `tools/dory_reference.py --device Arc` uploads the 252 Q5_K tensors (1,918.1 MiB, 7.2 s) and leaves the 36 Q6_K matrices, BF16 embeddings/head and nGPT arithmetic on the host; `--eager` refuses the combination. `tests/test_intel_q5k.py` checks the kernel against `reference_gemv` at three shapes plus a row-sum, with device tests skipping when no Arc is visible; a fake-device test pins the Dory dispatch. Live, five-id prompt + one new token: **18.6 s device vs 163.0 s host** at loops=4 (**8.6 vs 60.6 s** at loops=1), same first token 1395 and top-5 `[1395, 1278, 5498, 8689, 1317]` (k=1 full logits max |delta| 3.48e-05, mean 5.92e-06); peak RSS 4,615 vs 4,544 MiB; page `docs/benchmarks/2026-11-29-i7-8086k-arc-a770-dory-q5k/`. This is a device-backend measurement, not a D1 fix - the reference still disagrees with the pinned binary at token 0 (0/4 goldens). Before it, `1904fb7`: **Dory's reference is not exact at k=1: the four tracked goldens compare token-for-token now (`--goldens`), 0/4 match, and every prompt differs at token 0 - "The capital of France is" gives 1395 `' is'` against the golden's 6993 `' Paris'` (page `docs/benchmarks/2026-11-29-i7-8086k-dory-reference-k1-goldens/`). The recurrent blocks are applied once at k=1, so this is a forward-pass error, not a loop-count effect. Before it, D1's first divergence was priced, and the token-for-token comparison was then blocked on the reference side: the last-position logits put our top-1 `1395 ' is'` at 14.5688 while the binary's `The` (1784) is rank 548 at 3.7862 - a 10.78 gap, not a near-tie - and greedy repeats `' is'`. The pinned llama.cpp build was a removed throwaway worktree, llama-cli has no `--logits-file`, and the toolchain is off PATH (MSVC 14.51 and LLVM 23.1.6; roots and versions in `docs/WINDOWS-TOOLCHAIN.md`), so a patched id-dumping build is the next step; the PR ref still resolves to `8481bd0fd`. The gate stays open on the forward pass, not the loader (streaming == eager is pinned). Before it, `20c316c` made the comparison textual: `--text`/`--expect` read the file's gpt2 vocabulary and 8 greedy tokens are `[1395]*8` = `' is is is is is is is is'` against the captured `'The user is asking a simple factual question'` - MISMATCH at char 0, 8 re-prefills in 3,093 s, 1,536 block loads, 4,543 MiB peak RSS. Before it, `a3e8f09`: the launch-count item is closed with a measured negative: grouping each layer phase's same-input GEMVs (qkv+gate, FFN gate+up, q/k/v) into one `pack_gemv_persist` launch keeps both packs token-exact but takes the 27B from 241.70 to 330.63 ms/step (+36.8%) and the 2B from 65.82 to 75.96 (+15.4%), for only 429 fewer of 1,959 enqueues (~6 ms at the measured 0.0147 ms submit). The persistent kernel is `parts=1`, so a group gets `rows/8` work-items that each walk all 40 phases, against the phase split's `(rows/4) x 40` grid - the shape the 2026-11-26 ternary run measured 5x slower - and a decode step cannot form the whole-pack list behind the 221 GB/s pack number because every layer folds its own input. `intel_pack.work_lists` also built `soffs` in bytes where the kernel indexes its float scales by element (single-tensor validation hid it; fixed, test updated). The step wiring is reverted; evidence page `docs/benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/` + claim `arc-a770-step-persist-gemv-20261129`. The remaining walls in the exclusive profile are `_norm_fold` **9.0 ms**, `_gdn_delta` **5.2 ms** and `_attn` **22.5 ms**; the 58.5/61.5/46.4 phase rows are inclusive and overlap, not a sum (not enqueue count).** Before it, `b9efe1b`: **the 27B Arc step's 224.6 ms is priced instead of assumed: 22.4 ms in kernel submits, 19.7 ms in GEMV argument setup, 23.1 ms in host uploads and 96.9 ms blocked in reads that carry the device work, so the external audits' ~200 ms launch-overhead premise is off by ~5x and `pack_gemv_persist` cannot merge a whole step (each layer's GEMV has its own folded input). The device-attention path now allocates its K/V cache READ_WRITE (reading the WRITE_ONLY object aborted the Intel driver at a 400-token fused run), and the re-tested A/B keeps host attention the default: fused wins 9% at pos 5 but loses 19% at pos 400 (391.117 vs 328.501 ms/step). The 18:01 LOW-only audit is triaged: the array-without-`items` 400 already names the schema path and `response_format` (pinned), `Turns.load`'s `p > 0` bound is load-bearing and now says so with a p=0 refusal test, and the body-cap and writer-`Exception` nits are deliberate.** Before it, **Dory's published sampler is pinned, and the earlier "first token 1091" target is retracted - it was a llama-cli UI marker, not a token.** `tools/dory_reference.py` gained `sample_token` and `--temp/--top-p/--top-k/--min-p/--repeat-penalty/--seed` plus `--card-sampling`: NVIDIA publishes one sampler for thinking and fast (temp 1.0, top_p 0.95, top_k 0, min_p 0, repeat 1) and recommends 2 loops over the file's 4, and the modes differ only in the template's generation prompt (` thinking
` vs ` thinking</think>`). The pinned build's own defaults are not those (0.80/40/0.05), so they must be passed. Re-measured with the card's settings on the rendered thinking prompt (20 ids, 2 loops, greedy), the reference still disagrees: `I` (1073) first against the binary's `The` (1784), in 503.1 s at 4,542 MiB with 112 block loads - so the gap is the forward pass. Next: compare `llama-eval-callback`'s node dump (built in the pinned tree) with a traced forward and name the first differing layer. Details: `docs/DORY.md`, `docs/benchmarks/dory-d1-reference/README.md`. Previously, `7dfd418`: the 12:44 report's four findings were reproduced first: under `KINDI_CKPT_VRAM=1` a saved turn dropped the slot's checkpoint (an iterable `_State`, not a tuple) and saved the reply end instead of the boundary; a failed save left `turns/<key>.tmp/` that a restart did not remove; `_gc` deleted turn directories under the condition lock; and `repeat_stop`'s scan stopped at the first period that did not fit (`P * reps` is not monotone: P=59 needs 295, P=60 needs 240), missing a 60-token block repeated four times at the minimum span.
  Fixes: shared `_iter_state`/`_turn_state`, a failure path around the write plus a startup `.tmp` purge, eviction deletes after the lock is released, `continue`; 9 tests in `tests/test_turn_durability.py`, 4 in the new `tests/test_gen_common.py`. N3 (the 12:41 LOW, deferred four times) is closed: `Head._init_state` sets the state both `intel_mtp` constructors share, and a test derives the required fields from `mtp_cpu.Head`'s reads and fails on both mutations. `tools/secret_patterns.py` gained ten families (Hugging Face/Stripe/npm/GitLab/SendGrid tokens, Discord/Slack webhooks, a credential URL, a bearer header, a private address) pinned by `tests/test_no_secrets.py` in `65005a1`. Gate **2,126 passed / 53 skipped / 0 failed in 350.49 s** (the run before this bump was 2,124 / 53 / 2, both reds these pins). The first push exposed 18 commits built by a script with no git identity: a commit object without `author`/`committer` headers passes `git fsck` here but fails the receiving `index-pack --strict` (`missingAuthor`, reported by GitHub as HTTP 500), so the range from `cb07a43` to the tip was rebuilt with the canonical `Kindi Maintainers <noreply@kindi.invalid>` identity, identical trees and messages, the pre-repair tip is `c4f8e0e` (identical trees); the stale `refs/cline/checkpoints/*` refs keep its objects reachable, so 17 legacy path rows in `tools/secret_history_baseline.json` count twice and were re-recorded with that reason, and `tests/test_git_metadata.py` now fails on any reachable commit without an identity and on an unset `user.name`/`user.email`. ; the code files and their tests, `CHANGELOG.md`, `docs/CONFIGURATION.md`, the regenerated reference and round 19's triage row land in this commit. Before it, `cdb30d1` (2026-11-29: **the 11:55 audit's durable findings are fixed, and the
two behavioural ones were reproduced first.** Every finished turn is now written: `Turns` had a single job slot, so a
capture in flight replaced the previous turn (reproduced end to end - two unrelated captures left one directory), and
`Turns.wait()` - documented "tests, shutdown" - had no caller, so a Ctrl-C killed the daemon writer. The queue is a
bounded deque (`MAX_QUEUED=4`: oldest dropped, its blocks merged forward) and `Kindi.close()` waits 5 s and logs a
queue that did not drain; `serve()` already called `close()` in a `finally` (that part of the report was wrong -
uvicorn owns the signals, which is why `dsv41_server` needs its own and this one does not). `kindi/gen_common.py`
owns `THINK_CLOSE`, `ContextOverflow`, the loop detector and the `response_format` grammar builder, so
`lightning_gen`/`nanbeige_gen`/`inkling2_gen` no longer import `kindi/server.py` (six lazy imports, a real cycle);
the server re-exports them and `tests/test_import_layers.py` fails if the edge returns. The streaming mask path now
uses `grammar_texts()` like the other one (`TokenClassTable(None, ...)` raises). `kindi/apierr.py` and
`kindi/anthropic.py` are deleted - no importer, and stale copies of the tested `kindi/api/*`. `kindi/__init__.py`
closes the COMMIT file it reads and imports `subprocess` lazily, with no measured win on a dev checkout
(`kindi/COMMIT` is the `$Format$` placeholder, so the git fallback still runs - recorded, not claimed). Gate
**2,115 passed / 53 skipped / 0 failed in 336.28 s**, quality 189/53/822/245, config reference regenerated (line
shifts only); round 18 in `docs/development/AUDIT-TRIAGE-20261128.md`.** Before it, `9f11360` was **a property harness now checks the public contracts with independent reference models, and its first run found one: a root-level `{"type": "number"}` schema could never finish.** `done()` only recognised the trail state, which a root scalar never reaches, and the server adds EOS only when `done(state)` - so that reply could only stop at `max_tokens`; a complete number buffer at the root is now a finished document (nested numbers unchanged). `tests/property_models.py` (imports nothing from `kindi`) + four Hypothesis suites, 28 tests, derandomized with no example database: schema soundness and completeness, prefix liveness, the `advance` monoid law, mask==advance, GBNF acceptance against an enumerated language, GBNF character-stream model, lookup draft/prefix/incrementality/monotonicity, and the sampler distribution, mask, `EngineFault`, speculative shape and fixed-seed exactness laws. `hypothesis>=6,<7` is pinned in `tests/requirements-test.txt`; full gate **2,105 passed / 53 skipped / 0 failed in 336.28 s**; round 17 in `docs/development/AUDIT-TRIAGE-20261128.md`.** Before it, `49ffcbb` was **the suite now covers the last open defects instead of describing them: both `jsongrammar` defects the Gemini 17:28 report found are fixed and pinned - an enum whose literals prefix each other (`enum [1, 12]`) completes at the shorter one, and `type: ["integer", "number"]` accepts `1.5` (every JSON integer is a number, so that union is the number branch) - with 49 new requirement tests across grammar, sampling, prompt-lookup, chat template, config and GBNF, including `tests/test_lookup.py`, the module that had no test file and sat below its coverage floor. Full covered gate **2,076 passed / 53 skipped / 0 failed in 385.50 s**, 42.99% line+branch (18,781 lines and 5,855 branches covered, 106 fewer missing lines and 19 fewer partial branches than the pre-round run), all 46 per-module floors green (`lookup.py` 62 -> 98, `sampling.py` 61 -> 80, `chat.py` 79 -> 89, `jsongrammar.py` 88 -> 92, `gbnf.py` 92 -> 95); quality 189/53/822/245; round 16 in `docs/development/AUDIT-TRIAGE-20261128.md`.** Before it, `49ffcbb` was **the fp16 probe never read the device, so the half8 K/V path was dead - found while re-triaging the 23:55 audit at the user's request, fixed and verified on the A770.** `intel_cl._device_report` now queries `CL_DEVICE_EXTENSIONS` (0x1030); without it `report["fp16"]` was False on every device, so `GATES_SOURCE` always compiled with `HAVE_HALF8 0` and neither 2026-11-28 "half8" page ran the vector loads (both now carry a correction, numbers kept). The six scalar K/V reads cast the `ushort` cache to `(const __global half *)` as the half8 loads did, the comments that promised fp16-less operation are corrected, and one guard written against that false premise was tested on the card and removed. Device: `intel-step` 2B -> `fp16: true`, `attn_half8: true`, token-exact 4/4, 62.58 ms/step, 739 enqueues (host attention, so build/probe/writers only; the 27B pages need `intel-run` re-run). Round 15 in `docs/development/AUDIT-TRIAGE-20261128.md` re-verifies the report's other rows (A-Q1/A-Q3/B-S3 already fixed, N3/B-S1/B-S2/C-S* deferred, B4 a false positive); `test_intel_step` 27 pass + 4 skip, claims 69/757, quality 189/53/822/245.** Prior HEAD `3148c6b` on `merge/upstream-0.8.0` (2026-11-29: **the F3 acceptance sweep is tracked and the per-position acceptance it reads is real code, then the branches upstream absorbed are retired.** `score_drafts` counts every offer by token position and draft depth (`stats["pos"]`, the field the 2026-11-26 rows already carry), `assemble.py` takes each setting's ctx from `out-<ctx>.jsonl` instead of a row field the probe never wrote, and `docs/benchmarks/2026-11-26-i7-8086k-mtp-acceptance-sweep/` now has its Result section: **k=2 misses the 25% bar at 6.9% (family A) / 8.6% (B), and depth 1 carries the whole rate (5/60, 7/60)** - 16 settings, all `exact: true`, no speed claim. Claim `mtp-acceptance-sweep-20261126` re-derives eight numbers (`check_claims` 69 gates / 757 numbers). Eleven branches retired: seven PR branches (#47/#51/#63/#64/#75 by the release, #76 now that #75's kernels are in, #66 already), `arc-a770-0.7.2`, `bonsai-2.5-support`, `merge/upstream-0.7.0`, `wip/main-pre-sync-backup` - tips under `pr/<name>-merged` and `archive/*`, five worktrees removed.** Prior HEAD `22269f1` on `merge/upstream-0.8.0` (2026-11-29: **the half8 K/V offset is pinned on the host: `tests/test_intel_step.py` mirrors `base = moff + (t*NKV + kv)*HD` and `vload_half8((base+j)>>3)` in numpy and shows, at HD=12, that every lane whose index is not 8-aligned reads an earlier half of the same block (7 of 8 per block), that the score loop then disagrees with the scalar path, and that at HD=128 every base is 8-aligned and the two agree bit for bit - so `-DKINDI_NO_HALF8` has a reason without the Arc. No product change. Half8 run: tests/test_intel_step.py 25 pass + 4 skip.** Prior HEAD `3f0d38c` (2026-11-29: **the comparison baseline is v0.8.0, merged not ported: 0 behind, 1,149 ahead, 1,324 files (+222,777/-3,184), 1,460 tracked vs 251, one upstream path absent by name (`kindi/reference-bonsai25-27b.json`). `UPSTREAM-COMPARISON.md` retitled with a new 0a merge table and a 4.0 'what 0.8.0 carries that we do not' row set (upstream's vram bus-id Monitor, its tc_turing.py, its tp.py edits); the release is 5 fork PRs (#47/#51/#63/#64/#75) + the tag commit, all ancestors, so ten PRs are closeable as included. 13 v080-* claims added, `check_claims` 68 gates / 748 numbers. CPU-only; preview rendered to bench-logs/preview/.** Prior HEAD `0601b8c` (2026-11-29: **second-pass nits closed (`docs/development/AUDIT-TRIAGE-20261128.md` rows 71/73/74/75): a dead slot thread's leftover pass result is dropped before a reused slot waits and by `done()`, so it can no longer hand its token to the next request on that index; `spec._env_int` names a bad `KINDI_SPEC_K`/`KINDI_DSPINE_K` (`kindi: ... must be an integer (got 'abc')`) instead of a bare int() ValueError, and `config_reference` recognises the helper so both knobs stay in the generated table; the g5 tuner warms the timed `Wt` set at all four arms, and its `k_g5a*` A/B arm now times `run_ab()` (it timed the previous arm's `run()` closure - another kernel, another grid); the context-reduced log names the reserve it already subtracted. Gate 2023 passed / 53 skipped / 0 failed in 342.42 s, quality 189/53/822/245, new tests/test_slots_batcher.py 3 and tests/test_spec_env.py 4. The HIP tuner arms and the engine log line are unrun here (no HIP device; Engine.__init__ is GPU-only).** Prior HEAD `56b73a7` (2026-11-29: **principal-architect audit (report `Buffy_ReviewAudit_202611290402.txt`): five quick wins landed, all in the pack/step path. A pack whose ternary columns were not whole 128-weight phases, or whose code index was unordered or truncated, loaded fine and produced plausible wrong logits, so `_validate_codes` refuses it at load naming the tensor; `max|dlogit| nan` became `skipped (argmax: no logits row)` (a healthy argmax run read exactly like NaN logits); the gate-row `assert` is a ValueError (it vanished under -O); `head_mode` reads the state file in a `with`. Gate 2016 passed / 53 skipped / 0 failed in 371.01 s, quality 189/53/822/245; 2B intel-step token-exact and 27B intel-run 224.27 ms/step after the change. Prior HEAD `1546bf6` (2026-11-29: **the Arc decode step takes the GEMV's phase split, measured on the A770. Every ternary GEMV was launched with `parts=1` (one work-item per four rows walking all 40 phases itself); at one work-group per 128-weight phase plus a `pack_gemv_reduce` the same kernel and shape is 2.307 -> 0.475 ms (0 mismatches both), so the stream now runs at 41.6 ms against this card's 49.88 ms weight floor: **27B 579.90 -> 233.70 ms/step (4.3 tok/s), 2B 62.97 ms/step**, and the teacher-forced steps stay token-exact against `cpu.Engine` (27B 3/3 at 239.86, 2B 4/4 at 68.22). `ArcStep._gemv_queue` sizes one partial buffer for the pack's largest rows x parts pair (39.7 MB on the 27B head) and skips the reduce at `parts == 1`; enqueues went 1558 -> 1959/step and it still got 2.48x faster. Evidence page `docs/benchmarks/2026-11-29-i7-8086k-arc-a770-step-phase-split/` + claim `arc-a770-step-phase-split-20261129` (`check_claims` 68 gates / 735 numbers); full CPU gate **2014 passed / 53 skipped / 0 failed in 405.34 s** in the tree carrying it (the earlier runs' four reds were my own pins mid-edit: config reference regenerated, claim added, handoff bump, and the evidence logs' home paths - sanitized, 5 reviewed rows in the history baseline); tests `test_intel_step` 21 pass + the new phase-split pin; quality ratchet 189/53/822/245. **Next, in order: (1) the launch-count item is closed with a measured negative - a submit is 0.0147 ms, the step spends 22.4 ms in submits, and grouping same-input GEMVs behind `pack_gemv_persist` measured 241.70 -> 330.63 ms/step (+36.8%, reverted, `docs/benchmarks/2026-11-29-i7-8086k-arc-a770-step-persist-gemv/`); the exclusive remaining costs are `_norm_fold` 9.0 ms, `_gdn_delta` 5.2 ms and `_attn` 22.5 ms. Do not re-open the 0.1 ms/enqueue premise without a new A/B; (2) MTP k=4 verify loop on top of that (acceptance 8.0%, no speed claim yet); (3) Inkling 2 Mini is a separate milestone - no Arc path exists at all (`inkling2_gpu.cu` is NVRTC/CUDA, Q4_K_M is 16.6 GB against 16 GB VRAM), so it needs a MoE expert-dispatch kernel plus the host-RAM expert lane before the Arc can be its accelerator. Neither M3 (`KINDI_DEVICE=intel`, `libksycl.so`, Linux) nor a support claim is touched by this work.** Prior HEAD `cb3ac59` on `merge/upstream-0.8.0` (2026-11-29: **full verification with CPU and the Arc awake. Full CPU gate **2013 passed / 53 skipped / 0 failed in 355.34 s**; the first run was 2012/53/1 - `tests/test_config_reference.py` caught the reference stale because the atomic `Openings.save` moved `cache.py`'s env-read sites (regenerated, `--check` green). `.secrets.baseline` had six drifted rows (catalog sha pins, the 27B reference hash, 2026-11-26 benchmark metrics, the history baseline's own hashes, the windows doc and `catalog.py` line shifts) - reviewed as hashes/false positives, re-recorded (230 findings in 74 tracked files), and the dsv41 `_HealthEngine` fixture's committed key placeholder renamed `"test-key"` (the literal it used before matched the scanner's secret-keyword rule). Device: `intel-smoke` pass; `intel-gemm` 128x128x512 0 mismatches, 4.312 GFLOP/s; `intel-ternary` 64x1024 0 mismatches, 2.208 GFLOP/s; `intel-step` on the 2B token-exact 4/4 at 118.79 ms/step (588 enqueues; the `max|dlogit|` nan is the documented skip when no full logits row comes back); `intel-run` on the 2B greedy-decodes "The capital of France is" -> " Paris.
The capital of France is Paris.
The" at 118.04 ms/step; both MTP arms reproduce the tracked 2026-11-28 page exactly from the same artifact (q40 45/45 identical, rowvec gap 2.098e-05, k=1 3/45, k=2 5/87, k=4 13/162, `gate` PASS; i8 16/45, gap 3.020e+00) and `rescore` prints 8.0% / 0.213x; `KINDI_DEVICE=cpu kindi selftest` PASS in 83.6 s on the 27B (both dialects agree, 2 token(s) each). Gates green: `check_claims` 67/726, `check_perf_baseline` 12 cells within 15%, `check_warp_masks` 400 intrinsics / 7 reviewed, `support_matrix --check`, `project_memory --check`, `check_secret_history`, `bash -n install.sh`, `git diff --check`, quality ratchet 189/53/822/245. Not run: `kindi verify` (no llama.cpp reference on this host) and any CUDA path (no driver). The two `jsongrammar` defects the Gemini 17:28 report found (a numeric enum whose literals prefix each other rejected the shorter value, and `type: ["integer","number"]` rejected `1.5` because the union took the first branch) were fixed on 2026-11-29 in the coverage round and are pinned in `tests/test_jsongrammar.py`.** Prior HEAD `61b4912` on `merge/upstream-0.8.0` (2026-11-29: **round 14 of the review grind (report 23:55) changed behaviour once: `cache.Openings.save` builds `<key>.tmp` and renames, and `meta.json` goes through a temp-file+fsync+rename helper, so a crash mid-save can no longer leave an entry the scan skips and nothing deletes (startup reclaims it; four tests, three mutations - no rename, no reclaim, non-atomic JSON - each failing only its own); the `EngineFault`->500 contract now covers `/v1/messages` buffered and streamed with `_after_engine_error` counted on all four paths; `admission.py` stays upstream's reference, now saying "superseded" so the grep finds it; and the nine findings this branch had left over the quality ratchet (merge-era tests/tools/spec, pyright `backend.load_module` behind a TYPE_CHECKING stub) are cleared - 189/53/822/245 against 189/53/829/245; 167 focused tests green, no full gate.** Both merge sides are selectable now, not just parked: `kindi/alternatives.py` registers each decision (env, options, default, consumer, measured), D3 has a real adapter (`KINDI_TURING_BACKEND=ours|upstream` - fork `tc_turing.cu` pair vs upstream `tc.cu`/`tca.cu` + `KINDI_TURING`, ported as `tc_turing_upstream.py`, `spec.py` reads source/define/B2 declarations instead of module identity; off by default, contract-tested not executed - no sm_75 here), and `tools/alternatives_ab.py` measures D2 (Gate vs `admission.Admission`: 3/5 admitted at queue_max=2, 2/4 allowed at per_min=2 on both; retry hint 58 s vs 60 s fixed-vs-sliding, production stays Gate because two layers would count a request twice); the relay's pump-owned slot now has the tests it lacked (`relay_sse` module-level, 5 CPU tests: cancel mid-pump releases once and only after the pump stops; the 30 s await simulated at 50 ms keeps the slot held - both fail against the pre-fix async-finally release); the CPU-testable audit blockers the `c0d1407` audit fixes left are pinned the same way (arena probes `kc_batch_pair_rows` / `kc_batch_replay_slots` / `kc_omp_threads`: pair stride from max(D, NFF, NV*HK, NH*HD), one replay slot per omp thread, `kc_step_batch`/`kc_step` token-position bounds, the 4-bit code clamp, the FFN-down split's two extra refusals, and a local `--source` tarball hashed before extraction; each test fails when its guard is reverted); the dsv41 server answers 411 on its warm and detokenize routes too (chat and tokenize already did; its platform-name and /health-inventory guards are pinned as well, 43 focused tests); full CPU gate **2006 passed / 53 skipped / 2 failed mid-bump** (both are the AGENTS handoff pins, green after this bump); record `docs/development/MERGE-ALTERNATIVES.md`.** Prior HEAD `7f109a1` (2026-11-29: **merge plan phase 4 (D1) is done, CPU only: both MTP head homes stay but share one checkpoint guard (`mtp_heads.check_base`, called by `mtp.MTPDraft` and `intel_mtp.I8Head.from_upstream`, naming file + both shas), the 2.5 27B in-pack default can now actually load (`_bonsai25_mtp` also sets `KINDI_MTP_HEAD_ALLOW_UNREGISTERED=1` - the registry refused the head Kindi generates itself), `bonsai25_mtp.convert` stamps the sha of the GGUF it read instead of the catalog's base sha (so a `-mtp`-sourced head loads into a `-mtp` pack), and the 2.5 reference is one file (upstream's second copy was token-identical on 4/4 prompts and is removed); `tests/test_bonsai25_mtp.py` 6 pass, `test_mtp_head`+`test_intel_mtp` 26 pass/1 skip, full CPU gate **1985 passed / 53 skipped / 0 failed in 351.04 s** on `79605dd`, sidecar + `KINDI_MTP_MODE` q40 untouched.** Prior HEAD `aa7e7f7` (2026-11-29: **the q40 replay's 3.4 row gap is the replay's K/V ring, not the head: `tools/mtp_gap_probe.py` shows the GGUF `blk.64` and sidecar heads bit-identical on the embedding row, `_hin`, `rms(hin)*h_norm`, all 7 norms and all 8 matrices (0.000e+00), both rows within 1.3e-05 of the recorded vector, and the same rows through one head without a per-prompt reset at 1.969 (prompt 1 round 0) / 3.398 worst (prompt 1 round 2) against 2.098e-05 with the reset `score_drafts` uses; the probe also re-scores the 2026-11-27 page's stored rows at 69/162 (its third prompt's lists are verbatim future tokens) and finds no CPU drafts, so that page's 45/45 is not reproducible from it - the tracked 2026-11-28 gate is; record `docs/development/MTP-Q40-GAP-DIAGNOSIS-20261129.md`, default still `q40`.** Prior HEAD `dfafdde` (2026-11-28: **the MTP gate is tracked evidence now: `docs/benchmarks/2026-11-28-i7-8086k-arc-a770-mtp-gate/` holds both replayed artifacts (2.8 MB each, with `arc_row0` per round so the gap is recomputable), the three logs and the page, and `docs/claims/arc-a770-mtp-gate-20261128.json` re-derives q40 45/45 / 2.1e-05 / 13/162 and i8 16/45 / 3.0 / 11/162 through a new `npz` check kind, so `check_claims` prints 67 gates / 726 numbers.** Prior HEAD `b3a9f97` (2026-11-28: **the int8 MTP gate is derived from its own requant error, not an opened f32 band: per-weight bound 3.94e-03 of the row max hit exactly, 11.7-21.8% of weights zeroed, `fc` 12.9% Frobenius while the other seven stay under 1.4%, head row within 0.117 of its own max over 45 rounds; `I8_ROW_RTOL` 0.20 and `I8_ACCEPT_SHARE` 0.75 live in `intel_mtp`, `replay --mode i8` now exits 0 at 3.020e+00 / 16/45 / 11/162, `q40` unchanged at 45/45 / 2.098e-05, default still `q40`.** Prior HEAD `c552044` (2026-11-28: **review/audit grind: the MTP gate's 3.4 rowvec gap was the harness, not the head - `replay` never reset the head per prompt and `rescore` scored the CPU arm; with both fixed `q40` is 45/45 identical at 2.1e-05 on the Arc A770 and `i8` is 16/45, so the default stays `q40`. Five defects the rewritten behaviour tests found are fixed (`serve --turbo` inert, CPU batch arena answering rows from a larger previous batch, a failed arena allocation looking like a cache hit, `tp` leaving the caller's CUDA context switched, MTP head cache trusting `k` alone); full CPU gate **1975 passed / 53 skipped / 0 failed** in 360.60 s, plus the one Arc gate, otherwise device-idle.** Prior HEAD `3fc2b2b` (2026-11-28: **best-of audit of the v0.8.0 merge: the symbol check found `kindi turbo`/`serve --turbo` and the 2.5 27B MTP default merged but referenced nowhere - both wired, the post-0.8.0 README ported, `admission.py` marked superseded; CPU-only** Prior HEAD `acafadd` (2026-11-28: **third review pass (MiniMax-M3.1-Flash) triaged:** B2/B3, S1-S7 and 8 nits fixed (engine pack+HB, doc caveats, chunked GEMV, head cache, hash-first sidecar, `HD % 8` -> scalar K/V build, `EngineFault` -> 500, `_Eng.man`, nine claim docs); B1/N4 already fixed, N3 open with its reason; CPU-only, nothing measured. Prior HEAD `cb8f779` on `merge/upstream-0.8.0` (2026-11-28: **upstream v0.8.0 merged, CPU-only, device untouched** — 36 conflicted files + 4 add/add resolved per `docs/development/MERGE-PLAN-v0.8.0.md`; `engine.py` keeps the fork's `__init__`/`_upload`/LoRA guards and gains 0.8.0's KERNELS names + `k_att_pro` with the fork's split norm/rope path as the `else`; `kindi.cu` keeps 0.8.0's fused kernels **and** our `k_padd`/`k_store_fp8`/`k_store_k8v4`, which taking their file had dropped; `server.py` keeps `Gate`/`api_errors` and adds `/v1/messages/count_tokens`; `qwen4exp_gpu.py` takes their coalesced ring, `tp.py`/`convert.py` ours; catalog gains the `bonsai25-27b` alias row; 22 env rows only upstream code reads dropped from `CONFIGURATION.md`. The 514-test touched-surface run plus version/installer/docs/handoff pins pass; no GPU run.) Prior HEAD `d43b02d` on `merge/upstream-0.7.0` (2026-11-28: **main fast-forwarded to the session tip (3e03030), CPU-MTP WIP preserved untouched; same-rows replay script ready for the next Arc window (record/replay/rescore, offline scorer proven equal to score_drafts); Cline audit triaged (10 fixed incl. auth digest-compare, gate pre-reject, NaN guards, sidecar sha, Windows affinity, LoRA guard; 10 closed as false positives with reasons; rest deferred with reasons); attn harnesses all tracked (ruff clean, compile ok); mtp-accept integrity note (stored rows don't reproduce 13/162, no rescore off them); int8 head seam landed (`requant_int8` mirrors upstream, `I8Head` resident int8 + OpenCL text, 5 new CPU tests green); attn3 three-way reproducible from the repo alone (tracked loop script, README points at it); main fast-forwarded to the session tip, WIP preserved; evidence-contract harness committed; round-8 re-check: no new review file (1348 is the worked round 8); remaining ruff drift fixed and committed, gate back at baseline 189; pyright slice already zero on intel_step/intel_mtp.**
  Table and HEAD line name the merge's first parent per rule 5a.)
  **2026-11-28 (review audits, `c0d1407` + `88a9ebc` + `d43b02d`):** allowed-id sampling, pump-owned relay slot, arena pair stride from B.MW/2 + thread-sized scratch + owner-checked release, router auth-before-body, `KINDI_MTP_MODE` + `open_head`, `mtp_same_rows` gate/report/rescore; then one verify-before-extract `src_fetch` for both install paths (no `curl | tar`) + a quote-safe copy, dsv41 411 for a missing Content-Length and EAGAIN/EINTR not read as gone, FFN-down split bounds, `_Device.release()`/`close()` + per-chunk pack frees, GGUF length bounds.
  **2026-11-24:** the llama.cpp proxy backend landed (wildcard; 12 CPU tests, live gate open, no
  arbitrary-GGUF claim) with REQ-0030's native-CPU 2B profile, and `Backend.capabilities` was declared
  instead of `None` (six adapters' mypy `assignment` finding gone, 59 -> 53). Suite: 1,633 / 47 / 0.
  **2026-11-27: the 3 secret-guard failures are fixed, not caused by the sync merge**
  (`0f48c87` committed unsanitized `pack.dir` lines; sanitized, history rows re-recorded, 15 passed).
  **2026-11-27: the 27B MTP head's forward runs on the Arc, token-identical.** blk.64 extracts to
  `mtp_blk64.npz` (239.0 MB) and `intel_mtp.Head` runs it over the trunk's own device fold + ternary
  head GEMV; the live gate picks the CPU head's token on a real row. No verify loop: T-token verify
  measured at ~= T single steps, so no speed claim (`docs/MTP.md`).
  **2026-11-27: the Arc head has an acceptance number.** Same-rows replay on 3 prompts x 16 tokens:
  Arc drafts bit-identical to `mtp_cpu.Head` on 45/45 rounds, acceptance 13/162 (8.0%) at k=4,
  reproducing the ladder's `eh` 9/108 on the shared prompts
  (`docs/benchmarks/2026-11-27-i7-8086k-arc-a770-mtp-accept/`).
  **2026-11-27: the fused attention pass loses at long context.** Same 16 prime tokens, prompt x70
  (1050 tokens), 16 decode steps: K7 1056.374 vs fused 1753.291 ms/step (+66.0%; +2.2% at n~=15),
  slopes +0.48 vs +0.95 ms/pos -- 24 scalar lanes cannot hide the global-load latency, so the fusion
  stays opt-in and K7 stays the default
  (`docs/benchmarks/2026-11-27-i7-8086k-arc-a770-bonsai25-27b-attn-longctx/`).
  **2026-11-25 (round-5 audits, MiniMax round 5 + GLM-5.3-Flash):** `intel-pack` fails cleanly on a
  pack without `bcodes.bin` and reports `mean_ms` (both findings real); the 2.5 template accepts `high`
  as the `xhigh` alias and the 400 names `param: reasoning_effort` (DEC-0013 amended); the matrix says
  `PTQ1_0 only` for the 2.5 rows; the docs record once that no 2.5 7B exists. **Open:** the CPU-MTP work is
  uncommitted in this worktree (`kindi/mtp_cpu.py`, its test and tool, `kindi/cpu.py`, `kindi/kcpu.c`,
  `  docs/MTP.md`, `docs/ROADMAP.md`); its measured acceptance is low, so CP1/CP2 gate any speedup claim.
- **Arc + Dory (2026-11-29):** Bonsai 2.5 27B runs on the A770 (greedy 214.76 ms/step; MTP q40 45/45 at 2.098e-05, k=4 acceptance 13/162 = 8.0%; the acceptance-derived `E[1+a]/(k+1)` model is 0.213x, not a wall-clock speedup - there is no verify loop; i8 16/45 at 3.020), and the released Dory Q5_K_M file (sha256 verified) now loads through `tools/dory_reference.py`: the tensor map matched with 0 misses and a 4-token forward returned finite logits (load 67.0 s, forward 253.1 s) - L2 eps and RoPE mode are resolved (NeoX split-half, `build_gdn_l2_norm`) and the reference now matches **3/4** k=1 and **3/4** k=2 goldens token-for-token on the Arc (k=1: p1/p3/p4 32/32, p2 stops at token 4 with a 0.0247 gap; k=2: p1/p3/p4 32/32, p2 stops at token 0 with a 0.0839 gap) with Q8_K, BF16-head, F16-K/V and flash-attention emulation (Dory commits `08946a4`, `7823c81`); the pinned-binary exactness gate (p2 at both loop counts, and CPU-host exactness) stays open. Its Q5_K + Q6_K `ffn_down` projections now have a device path: `--device Arc` uploads 270 tensors (2,176.5 MiB, 7.6 s) and runs dequantizing OpenCL GEMVs with compensated Q6 sums, giving 2.0 s vs 61.6 s at k=1 and 4.6 s vs 163.1 s at loops=4 (30.8x/35.5x) with the same first token/top-5 and a 3/4 k=1 gate; Q6_K attention-V and nGPT stay host by default (`docs/benchmarks/2026-11-30-i7-8086k-arc-a770-dory-q6/`); the 2026-12-04 opt-in `--device-q6v` experiment is **2/4** because p3 breaks, so it is not the default (`docs/benchmarks/2026-12-04-i7-8086k-arc-a770-dory-p2-q6v/`). The Arc step's host-attention K/V cache now takes `KINDI_KV=q8_0` (int8 + one fp16 scale per 32 values): 27B 272 vs 512 MiB at 8,192 context, same 16 tokens, ~3% more ms/step, and `KINDI_INTEL_ATTN=1` refuses it because the device kernels read f16 (`docs/benchmarks/2026-11-29-i7-8086k-arc-a770-q8-kv/`); it also takes `KINDI_KV=k8v4` (q8_0 K, symmetric 4-bit V, gated by `KINDI_KV_EXPERIMENTAL=1`): 208 vs 272 vs 512 MiB at 8,192 context, the same 16 tokens, 228.123 vs 229.532 (q8_0) vs 222.747 (f16) ms/step (`docs/benchmarks/2026-11-29-i7-8086k-arc-a770-k8v4-kv/`). The v0.8.0 merge had dropped CUDA's `q4_block` while keeping `k_store_k8v4`; restored and pinned by a source test (CUDA not compiled here). The exclusive host profile of the 27B step is 224.6 ms (96.9 read carrying device work, 23.1 write, 22.5 attention, 22.4 submit, 19.7 GEMV setup, 39.4 other); the 58.5/61.5/46.4 phase rows are inclusive and overlap, so the 2026-11-29 ArcSlow audit's ~200 ms launch premise and its 407 ms sum are superseded (triage in `docs/development/AUDIT-TRIAGE-20261128.md`). Inkling still cannot run here: 16.6 GB against 15.93 GiB VRAM and 8.5 GB free disk, and 35 CUDA kernels with no OpenCL path. Roadmap: ik_llama.cpp was checked feature by feature; the new items are declarative per-tensor quant profiles + imatrix metadata, a Hadamard-rotated `k8v4` V cache, and MLA/FlashMLA fusion behind the first MLA backend; trellis, fused DeltaNet, expert prefetch/cache and graph guards are recorded as already present or not worth porting (`docs/EXTERNAL-ENGINES.md`, `docs/ROADMAP.md`).
- **Coverage floors (2026-11-29):** `kindi/gen_common.py` (helpers extracted from `server.py` and the four `*_gen` modules) is now in `tests/coverage_floors.json`, and the two lines that were uncovered (56, the json_schema payload that is the schema; 72, `type: json_object`) and their two branch edges are now covered by `tests/test_gen_common.py`, so its floor is raised 92 -> 100 at a measured 100.00% line+branch; the covered suite is 2135 passed / 53 skipped at 43.76%.
- **Prompt-cache state machine (2026-11-29):** `tests/test_property_cache.py` drives `Openings` and `Turns` against token-space models in `tests/property_models.py` (save/capture, load, best, drop, restart over real files and a NumPy stand-in engine), and its first run found a real asymmetry: `Openings.load` wrote its recency stamp to `meta.json` while `Turns.load` kept it in memory, so a restart evicted the turn it had just resumed. Fixed in `kindi/cache.py` and pinned by `test_a_restart_keeps_the_recency_of_a_loaded_turn`; five reintroduced bugs (extra eviction, older turn kept, K/V not restored, drop keeping the entry, restart ignoring turns) each turn the machines red, and 15 focused tests pass.
- **Upstream v0.8.1 (2026-11-29):** merged into the fork; `VERSION` is `0.8.1-fork`. The release is a version bump, two README edits and one starlette-0.19 middleware constructor fix (`cls(app=app, ...)` for upstream issue #88) - inapplicable here, because this tree replaced `Admission` with `Gate`, so `server.py` took the fork side whole. Nine files conflicted on version strings only; the fork tag, the image tags (`docs/CARDS.md`, `docs/DOCKER.md`, `docs/CONTAINERS.md`, the three Dockerfiles), `WHY.md`, `docs/AMD.md`, `docs/WINDOWS.md`, both installers and `bridge/kindi_release.py` now say 0.8.1-fork, the install checksum points at the release page instead of quoting 0.8.0-fork's hash, and `docs/CONFIGURATION-REFERENCE.md` was regenerated (line shifts only). The release tag is verified: `v0.8.1` -> `888ef75` (annotated `769e309`) and `origin/main` `2e23132` are both ancestors of `main`, and a per-file audit of the ten files the release touched found nine at `0.8.1-fork` (the README's manual link and banner alt text included) and `server.py` inapplicable - this tree has no `add_middleware` call at all, `Gate` takes the slot.
- **`kindi convert` lets the file decide (2026-11-29):** `cmd_convert` checked the destination first, so a Dory GGUF pointed at a directory that already held a pack answered "already holds a pack" and never reached `kindi/dory.py`'s refusal - the released file's own metadata had no say. `kindi/convert.py` now exposes `file_refusal(path)` (the looped then Dory refusals, the same messages `convert()` already raised) and `cmd_convert` runs it before the pack guard; `convert()` uses the same helper so the order exists once. Pinned by two tests in `tests/test_dory.py`: a Dory file in a pack directory gets the refusal (it fails when the early check is removed), and a convertible file still meets the destination guard. Live: the released file now answers with the 192-application refusal.
- **2026-11-29 review rounds (17:05 + 17:22 reports):** every finding is resolved or dismissed. Round 1: `Turns.load` stamped `used` under the lock before the disk read, so a resume that raised left memory and `meta.json` disagreeing - the stamp now lands after the state is in place, in both. Round 2: `Turns.load` had no validation where `Openings.load` has it, and `_to_dev` copies `src[:p]`, so a turn claiming more rows than its blocks hold made the engine believe `p` tokens were restored over stale K/V; `_check_turn` now refuses a turn whose length is outside the context, whose `meta.json` names another engine, another length or another block set, or whose state/block/tail key sets, shapes, dtypes or row arithmetic do not fit (3 tests, one of which fails when the check is neutered).
- Nits: `Turns._writer` counts a skipped save (`save_failures`, `kindi_turn_save_failures_total`, ending the asymmetry with `Openings`), the i8 GEMV host local size is parsed out of the kernel text (`I8GEMV_LOCAL`, so a launch cannot disagree with `part[]`), and the malformed-`json_schema` nit is a false positive: every shape I could construct raises `ValueError`, which the server already answers with a 400 naming `response_format` (`{"type": "array"}` without `items` and a non-array `required` were accepted leniently - a validation gap, not the late error reported - and both are closed now: `jsongrammar` refuses an array with no `items` and a `required` that is not an array of names before dispatch, so the server answers 400 on `response_format`; pinned in `test_jsongrammar` (both tests fail against the previous file) and in the server's 400 table).
- The round-2 personal-data finding was real and was mine: the Dory bullet below had committed a home directory and two drive paths, which `test_no_secrets` flags (its "local home path"/"local drive path" rules); the bullet is layout-neutral now. Reports: `Buffy_ReviewAudit_202611291730.txt` and `Buffy_ReviewAudit_202611291810.txt`.
- The 17:36 report's four CRITICALs were verified and dismissed: the pinned default is a measured choice (WDDM 1.52 -> 0.98 s to the first token, issue #4) whose allocation already falls back, the side stream is event-ordered before each copy and never runs on the Arc path (`intel_step`/`intel_run` do not import `cache.py`), `_turn_state` is a pure predicate while `_iter_state` is the documented action that completes the slot's copy, and `_to_dev` restoring the prefix is the contract of a resume, not a missed delta. Two real gaps it named are fixed: the fallback is counted (`kindi_ckpt_pinned_fallback_total`), and `KINDI_KEEPALIVE_S` goes through `config.env_seconds`, which names itself on a bad value and refuses zero, in both servers; report `Buffy_ReviewAudit_202611291910.txt`.
- **Dory runs on the pinned reference (2026-11-29):** a checkout of upstream `b10488` is not enough - no `dory` architecture and no binaries (its `build/` is a stale CUDA configure naming a CUDA install that is gone). PR 30306 was fetched (`refs/pull/30306/head` -> `8481bd0fd`) into a throwaway worktree `.pr30306` and built CPU-only (LLVM 23.1.6 + MSVC 14.51 + Ninja + CMake 4.4, `-DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_SYCL=OFF -DLLAMA_CURL=OFF`; the compilers must be passed as quoted `-DCMAKE_*_COMPILER=`, because unquoted the paths split at their spaces and CMake answers "No CMAKE_C_COMPILER"). It loads the released file, but the file's 262,144-token default is a 25,769,803,776-byte KV allocation that fails; `-c 512` generates `[Start thinking]` then "The user is asking" at 12.1 t/s prompt and 3.1 t/s generation on 12 threads. `llama-tokenize` supplies the D1 gate's input ids: "The capital of France is" -> [1784, 8961, 1307, 5498, 1395]. A scripted run must pass `-n` and close stdin: without `-no-cnv` (which this build does not accept) `llama-cli` enters interactive chat and blocks. Still open: the Arc (no Vulkan SDK; oneAPI 2026.2 at its install root has icpx and libircmt.lib, but `setvars.bat` leaves LIB empty and CMake 4.4 hands MSVC flags to icpx - the next try is a hand-set PATH/LIB plus `-DCMAKE_CXX_COMPILER_FRONTEND_VARIANT=GNU`), and the exactness gate (`tools/dory_reference.py` materializes ~16 GiB of f32 weights and OOMs at 15.3 GiB free; streaming dequant is the fix). Its reference output is captured headlessly now - command, prompt ids, the 8-token continuation and timings in `docs/benchmarks/dory-d1-reference/` (text, not sampled ids: this build prints no logits).
### Python quality ratchet

Audit F9's Python quality ratchet is `tools/check_python_quality.py`: Ruff 0.16.0 (`F`, `E9`, `B`, `I`)
over the Python tree, mypy 2.4.0 over first-party production
code, Pyright 1.1.414 (`basic`, all platforms) and Pylint 4.1.3 (`E`, `F`, import-error
disabled) at Python 3.10 over the same production targets, recorded as **189 Ruff findings / 53 mypy
errors / 829 Pyright errors / 245 Pylint findings** in
`tools/python_quality_baseline.json`. CI runs it; a new or increased file/rule count fails, while
existing debt is tolerated and `--update --reason "..."` lowers the baseline after review; it refuses growth and records the reason and delta, so it cannot launder a new finding. Pyright and Pylint skip `UPSTREAM_UNVERIFIED` (qwen4exp/qx, Inkling 2 and the 0.9 A3B/KQ/LFM3/LoRA/fn_cpu engines: merged and wired where compatible, but never run here; Loop9B is reference-only with no serve path); `kindi/server.py` stays in scope. The README, NOTICE, changelog and version pins now say those engines are experimental rather than claiming they work.
`tests/test_python_quality.py` + `tests/test_ci_config.py` **15 passed**; no GPU run. Dependency scanning is report-only in CI (`tools/check_dependencies.py`, `requirements-runtime.txt`); the gate waits for a reviewed baseline. The prior test task is below.

### Full CPU gate

The 2026-11-25 proxy-boundary gate is **1,658 passed, 47 skipped, 0 failed** in 247.63 s; the trie-walk gate is 1,644 / 47 / 0 in 247.32 s, the Bonsai 2.5 gate 1,640 / 47 / 0 in 242.39 s (the 2026-11-24
mask/pick gate was 1,635 / 47 / 0 in 238.23 s; 1,633 before that). The 27B-CPU gate at `32075c4` is **1,598 passed, 47 skipped, 0 failed** in 226.48 s (the CPU build checks now compile and load every tier here instead of skipping); the 2026-11-24 grammar-mask gate at `ebf871f` is 1,513 passed, 58 skipped, 0 failed in 180.66 s (plain CPU suite, no coverage rerun); the 2026-11-22 prewarm gate at `4bab483` was 1,423 / 58 / 0 in 138.50 s and the 2026-11-20 integration gate at `82a72bf` 1,412 / 28 / 0 in 250.33 s. The last coverage-measured run remains `539a504`: **1,241 passed, 28 skipped, 0 failed at 46.36%** line+branch (23,504 statements, 8,394 branches; plain 1,241 / 28 / 0 in 227.62 s), and the consolidated 2026-11-19 commits (`f75253b` + `84b6686`) 1,357 / 28 / 0 in 229.53 s. Every skip is inventoried by node ID and reason in `tests/README.md`.

### Upstream v0.7.0 and comparison

**2026-11-23:** upstream `v0.7.0` (`8298a0f`) was merged into this branch; the comparison report is
`UPSTREAM-COMPARISON.md` (at that date it read 2026-11-24 vs `v0.7.1`: 0 behind, 778 ahead, 1,027 files, 1,159 tracked vs 232;
PRs and the no-PR gap in §3a). PRs rechecked then: **33 fork PRs (#47-#79) open, 0 merged, 7 drafts**, external #37 open and dirty; #48, #49, #72 and #76 are in v0.7.0 by
content and can be closed as included. The paragraphs below are the 0.6.1-era record that produced this tree.

Stock moved to upstream `v0.6.1` (`7fececb`, fetched 2026-11-17) and one of its fixes was a bug this fork had: `kindi/mtp.py` never passed `k_rmsfold_qT`'s
`hp`, so the MTP head's CUDA graph did not build and mode A speculation was dead on the tensor-core layout (fixed in `f934a55`, with
`tests/test_kernel_arity.py`); measured after the fix, mode A at the old default `KINDI_SPEC_K=4` costs 0.66x on the 2B; at
`KINDI_SPEC_K=1` it is 1.12-1.13x at 512 and 24K tokens of context and a wash at 8K (4-run medians, 2026-11-17, `docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-mtp-context/RESULTS.md`), so mode A now
defaults to k=1 (`docs/MTP.md`), and `UPSTREAM-COMPARISON.md` records that v0.6.1 comparison (664-commit / 827-file
delta at `53198e5`; the 2026-11-19 round adds request-shape validation, Windows secret-scan batching, MTP k=1, the Q2 expert lane, the controlled pairs and the chunk sweep; upstream `main` now points at the release commit `7fececb` (no post-release commit to port); round history in
`detailed-fork-changelog.md`); §4.6 closes the same-settings A/B with stock `v0.6.1` (tag source, loader shim) and this
tree at `a79137f` on the same 2B/9B packs at ctx 8192, plain engine and exact head, five passes each: every decode median is within 2.6% and the ranges overlap,
while the 9B prompt-reading gap (83.9 vs 72.4) was rechecked at 20 passes and closed as noise (70.7 vs 75.7; paired -1.4, p=0.648); a separate stock harness
adds literal position-512 medians (190.3 on the 2B, 84.5 on the 9B) outside the bench sweep, after a 2026-11-18 paired run showed its position-100 anchor
matching the immediately preceding bench (+1.2%/0.0%) and replaced the earlier cold-clock-heavy 171.2/80.7 values, and the four sweep cells now carry three-pass
medians with ranges (the pages note that the 9B prompt-reading ranges overlap, so no reading shape is claimed). §4 is re-based at `0184bb8` into separate worse
/ missing / unverified tables with a closure condition per row; it distinguishes the 16-file `v0.6.0..v0.6.1` range from the 15-file 0.6.1 commit (the compose
surface is present from `dce89df`) and records the MoE backend's status (exercised on GPU through Lightning). Upstream `v0.6.0` (`179710c`) + `origin/main` head
(`dce89df`, v0.6.1's parent) both contained, while `v0.6.1` itself is one commit past `dce89df`; vs `v0.6.0` the tree is a strict superset; comparison report in
`UPSTREAM-COMPARISON.md`.

Dated notes (MTP smoke guard, bench split, audit follow-up, commit-history redaction, Ollama links) moved to
[docs/development/AGENTS-HISTORY.md](docs/development/AGENTS-HISTORY.md) on 2026-11-23.

### Engine-liveness roadmap

The general lessons from that bug are on the roadmap, not started: `docs/ROADMAP.md` "Engine-liveness follow-ups (2026-11-17)" ranks eleven follow-ups and takes
four with their gates first — a launch-shape contract for every kernel call site (REQ-0023 — A1+A3 done 2026-11-17: 105 launches measured across
`spec.py`/`dspine.py`/`mtp.py`/`tp.py`, 37 unresolvable sites pinned with reasons, every measured site proven by mutation; the dspine `kf`/`self.k`/`self.k8`
tables are resolved from their literals and only two dspine sites remain pinned; the grid/block half stays open), report the effective speculation state plus a
`mtp_heads.json` digest check (REQ-0024 - A1+A2+A3+A4 done 2026-11-17: one mode resolver behind `/health`, the startup log and `kindi info`, the head's sha256
and size checked before `np.load`, and `/metrics`' `kindi_spec_mode_effective` naming the effective mode), `kindi verify --spec` as an exactness gate (REQ-0025
- A1/A2/A4 done and A3 four of five, 2026-11-17: the mode is printed first, a missing drafter exits 2, and the 2B is token-exact 4/4 in plain, `ngram`, `mtp`,
`draft2b` and `both`; `dspine` waits on weights, `docs/MANUAL-HELP-NEEDED.md` row 7) and `kindi bench --spec` (REQ-0026; REQ-0025 A6 now also runs the four
modes as `tc-<spec>` cells in `tools/verify_matrix.py`, scoring requested/effective and drafts and skipping absent files so a baseline gates them); the seven
parked ones name the measurement that would reopen them.

### I/O and cold tier

`kindi io` now measures this host's memory tiers (RAM copy, unbuffered disk read, pinned PCIe both ways) so a cache or streaming budget is an input, not an
assumption; the mixed-precision tiers stay parked, while the CPU-compute lane has an exact expert-level gate for the Lightning Q2_0 format and is still off by default (the copy lane won on this host, and the model row needs the absent pack) in `docs/ROADMAP.md` "Memory-tier follow-ups (2026-11-17)"; I/O-aware slot sizing now
consumes those rates in `kindi plan`/`kindi autotune`; the plan's follow-up bench carries the planned context and count with the global `--ctx` and portable
`--dcache` flags and a test pins both, the printed `bench` and `verify` commands quote spaced interpreter and pack paths, `kindi autotune` adds an `expert-cache-<MiB>` cold-tier candidate that sets `KINDI_LT_COLD=1` + `KINDI_LT_HOST_MB` from
the same rate-sized working set and caps it by the host experts, and `kindi io --json FILE` reports can be reused by either command through
`--io-report`/`KINDI_IO_REPORT` (a missing or unusable report names itself and falls back to one probe), with the arithmetic unit-tested and its Lightning-pack
comparison still open; the NVMe cold-expert tier is **started 2026-11-17** behind `KINDI_LT_COLD=1` (`kindi/cold_experts.py`: the hottest host experts stay
pinned under `KINDI_LT_HOST_MB` (default available RAM less 10%/1 GiB), only the overflow is file-backed, unbuffered aligned reads, coalesced gaps, a bounded
lookahead prefetch queue (a daemon thread fills it while the current layer's kernels run; the next cold layer joins before its demand read), Q2_0 de-interleave,
requested/transferred and exact pinned/disk byte accounting; prompts stage the host block with each pinned expert at its host-tier slot, `cold_stats()` counts
each pinned expert once while its byte totals stay per matrix, decode keeps a per-layer pinned slot cache (`cold_slot_plan`: a routed expert's slot is never
evicted and a repeated expert takes no read; `cold_stats()` reports `slot_hits`), the decode graph is disabled on this opt-in path, and the per-layer stream
sync plus blocking current-layer read stay open (C9; no tok/s claimed), unit-tested only with **no larger-than-RAM pack, verify, GPU run or tok/s claimed**, and
the Strata/KTransformers/BigMoeOnEdge triage is in `docs/EXTERNAL-ENGINES.md`.

### Suite and recent additions

The coverage-measured full suite at `539a504` is **1,241 passed, 28 skipped, 0 failed** in 277.17 s at
**46.36%** (23,504 statements, 8,394 branches; the plain run is 1,241 / 28 / 0 in 227.62 s). The per-round
list of new tests (kernel-arity resolvers, CLI comma values, saved I/O reports, autotune/cold-expert checks,
effective-mode metrics, speculation cells, I/O probes, MTP registry, secret-history guards) moved verbatim to
[docs/development/AGENTS-HISTORY.md](docs/development/AGENTS-HISTORY.md) on 2026-11-24.

### Secret guards

The secret guards are now three: entropy baseline over tracked files, pattern scan over tracked+untracked files, and a history gate against
`tools/secret_history_baseline.json` (163 rows / 3,319 legacy hits from an old benchmark dump, old AGENTS/log revisions, the 27B median transcripts and one commit message that names a
cloud storage folder, recorded not endorsed; the gate scans commit messages - subject and body - with the same rules as file content, so a path in a message is
caught instead of invisible).

### Plan slot arithmetic

Thirteen tests pinning `kindi plan`'s decode-slot arithmetic (the fit subtracts the slots before dividing over `n_moe - 2` layers, so 10 slots cost 20 experts
per layer on the 256-expert test pack; the line used to claim one per slot, `kindi/ltfit.py` is now the one implementation both `plan._lt_fit` and
`lightning._plan` call, and the weighted branch prices the slots against the same room with `dcache=0` - 9 of 128 card experts and 5.8 points of served share on
the test pack's tight card - in the line and in `slots_cost`).

### Coverage gate

The coverage gate `python tools/check_coverage.py` passes on 46 modules from a measured run (`coverage run --branch --source=kindi -m pytest` -> `coverage
json`, since `pytest-cov` hangs on this host; the 2026-11-18 historical run 1,196 passed / 28 skipped / 45.4% total is superseded by the 2026-11-29 measured run
at `49ffcbb`: **2,076 passed, 53 skipped, 0 failed at 42.99%** line+branch, 42,598 statements (18,781 covered) and 14,712 branches (5,855 covered, 1,359 partial)), and `tests/test_no_secrets.py` now scans untracked files too (pinned by
`test_untracked_files_are_scanned`), with `project_memory --check`, `config_reference --check` and `support_matrix --check` all clean.
All 46 per-module floors pass in that run; the only one below its floor at the start of the round was `kindi/lookup.py` (61.7% < 85), closed by
`tests/test_lookup.py`. The older `tests/README.md` rows and the 539a504 counts stay as history; its tracked revision, command and counts are in
[docs/benchmarks/2026-11-18-i7-8086k-windows-cpu/full-suite.json](docs/benchmarks/2026-11-18-i7-8086k-windows-cpu/full-suite.json).

### Grammar and claims

[REQ-0027](docs/development/requirements/REQ-0027.md) passed its 10x gate on 2026-11-22 (token-class table + startup prewarm) and again on 2026-11-24 (edge-derived
safe sets, mask unions); its A4/A5 GPU rows stay open. The CPU set-equality guard against the pre-token-class `vocab_allowed` sweep is what keeps the accepted
language fixed. GPU grammar/JSON-schema gate closed on the 2B (§39); recursive GBNF is opt-in (`KINDI_GBNF_MAX_DEPTH`, bounded unroll cross-checked against an
independent matcher - see the newest rows in `docs/development/AGENTS-HISTORY.md`) and measured as a diagnostic only: it once cost 2,720 ms/token against 231 for
`json_schema` and *fell* to 463 at 200 tokens (cache hits; a whitespace-permitting constraint lets the greedy 2B spend the budget on 9 characters) (`docs/API.md`,
`docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-grammar-cost/RESULTS.md`). The harnesses are tracked as `tools/grammar_cost.py` and
`tools/grammar_cost_serve.py`; every quoted number is re-derived, not prose:
`python tools/check_claims.py` re-derives every one of them from the tracked artifact of its run (67 gates, 726 numbers across `docs/claims/*.json`, nine
claimed docs and 15 citations listed as debt, each with its reason), and refuses a benchmark citation no claim accounts for - schema and procedure in `docs/claims/README.md`.

### Dated evidence

The 27B A/B, fail-closed gate, startup-warning, MTP-server and cold-expert bullets
(`Latest` through `Older still`) were moved verbatim to
[docs/development/AGENTS-HISTORY.md](docs/development/AGENTS-HISTORY.md) under
"Current-state bullets moved from AGENTS.md (2026-11-18)".

- **Shipped on main:** dense tandem runtime (2B/4B/9B/27B rate, peak and exactness at
  512/4K/8K; 2B CPU-layer sweep; joint checkpoint 149.6 MiB on the 27B at 54.5-61.5 ms
  save), owned-slice CPU load, `kindi bench --sample-vram` sampled-peak VRAM, multi-ISA CPU
  dispatch, FP8 `mma.sync` kernels (no real model), MoE expert-cache prototype (no backend),
  rate limiting, JSON access log, coverage floor (per-module, including `engine.py` at its
  CPU-reachable coverage and every `kindi/backends/*` module), perf-baseline gate, CI static analysis.
- **Open gates:** installer pin/version (release owner), tandem-beats-GPU (tuning), a
  device where full-GPU cannot run yet a split can (on the 4060 Ti the loader reduces the 27B to
  ~37K full-GPU / ~30K tandem tokens, so the split buys headroom, not context; the 9B never
  reduces — measured 2026-11-17 up to 131,072 tokens on both placements, so a split there is
  2.8-4.6x cost for <0.9 GiB), GPU CI runner registration (steps in `docs/CI.md`), mixed-card/P106/Arc
  hardware runs, whether the tandem helps pre-tensor-core cards (Pascal, M4000 — measured cells
  defined in `docs/ROADMAP.md` Cards), the remaining eight prior-art items in
  `docs/EXTERNAL-ENGINES.md` (the first - the measured CPU/PCIe ratio and the `rate` planner - is
  done; its beat clause measured 8.0 vs 7.9 tok/s, not met),
  real FP8/BF16 models, Dory D1, Raon/Gemma 26B backends, AVX-512. See
  `docs/ROADMAP.md`. 27B boundary: 24K needs >=12 CPU layers here with the plan owner (the `rate`
  pick); 24-32 layers buy memory at a 35-50% rate cost.

### Owner actions

Owner actions pending: Nanbeige 33B GGUF replacement, Gemma 4 E4B pack, DeepSeek V4.1 shards/gate data, PQ2_0/Q2_0 quant downloads, a pinned llama-server, a Linux A770 host for the M2 target, other-hardware test rigs, push/installer/CI publications, T4.4/T4.5 + D3/D5 decisions — `docs/MANUAL-HELP-NEEDED.md`.
**A770 (2026-11-24, no claim):** `kindi intel-ternary` splits the packed GEMV over the weight phases (0 mismatches
at six shapes, 5.75x-14.14x) and `kindi intel-gemm` runs the engine's q8 GEMM bit-exact; pinning its work-group to `(256,1)` bought 1.71x (555->323 ms at 512x512x4096, and it was wrong across tiles before), `--staging local` another 1.02-1.05x, and all three OpenCL probes now take `--device-name Arc` because the driver's device order is not stable
(the iGPU has come back first). **`kindi intel-sycl` now passes on Level Zero**: oneAPI 2026.2 `icpx`, backend `ext_oneapi_level_zero`, driver `1.17.39894+6`, 0 mismatches at 1,048,576/1/1,000,003 elements, and `--selector opencl:gpu` exits 1 instead of falling back (`docs/benchmarks/2026-11-24-i7-8086k-arc-a770-sycl/`). The earlier "no L0" was PATH: the adapter loads only from oneAPI's `bin` dirs, `intel-info` finds the install via `KINDI_ONEAPI_ROOT`, and the `sycl-ls` parser now accepts both bracket layouts. M2 still needs the Linux target; no SYCL backend or support claim.
- **Shared-file owners:** the newest lease row in the table below owns its files until
  marked done; `T:/kindi/AGENTS.md` is the main worktree's bridge note, not this file.

## Project memory (permanent)

Requirements, architecture, design decisions, lessons and operational knowledge live in
`docs/development/`; start at `docs/development/README.md`. The project-local workflow is
`.agents/skills/project-memory/SKILL.md`. Each requirement is one stable
`docs/development/requirements/REQ-NNNN.md` file. The external local-AI knowledge base at
The external knowledge base (its path comes only from `$KINDI_AI_INVENTORY`, because a synced-folder
path is personal data) is read-only inspiration (`.agents/skills/ai-inventory/SKILL.md`):
its numbers are hypotheses about someone else's engine, so an idea from there becomes roadmap work
only with a gate, and is a win only once measured here; what was read is recorded in
`docs/development/AI-INVENTORY-SCAN.md`; `python tools/project_memory.py` records
its added, last-modified and deleted commit hashes in
`docs/development/REQUIREMENTS-HISTORY.md`.

Update the internal record and the relevant user-facing docs/examples when behavior changes.
For roadmap work, reconcile `docs/ROADMAP.md` against requirement status and
`REQUIREMENTS-HISTORY.md`: an item is not done until its requirement evidence and commit
hashes are recorded; keep deleted/retired history instead of rewriting it. After a context
reset, start at `docs/development/README.md`, read `REQUIREMENTS-HISTORY.md`, inspect old
requirement states with `git show <hash>:docs/development/requirements/REQ-NNNN.md`, and run
`python tools/project_memory.py --check` before making new claims. Before handoff run
`python tools/project_memory.py --check`,
`python -m pytest tests/test_project_memory.py tests/test_docs_links.py -q`, the normal
CPU gate, and `git diff --check`. Do not leave durable knowledge only in chat.

## Worktree and shared-file protocol (2026-11-08)

This session runs in a **linked worktree**, not the main checkout, and its `.worktrees/pr-*` and `wip/*` entries are archival PR branches, never a merge source for this branch. The two working trees share the Git object database, not the index or the files on disk:

| worktree | branch | HEAD | role |
|---|---|---|---|
| `T:/kindi` | `main` | `87dce81` | local main follows this branch's fast-forward (the handoff-bump commit is one above the named tip); `myfork/main` is behind and was not pushed; tracked tree is clean (one untracked benchmark file remains) |
| `<worktree>` | `merge/upstream-0.8.0` | `87dce81` | session branch; `merge/upstream-0.9.0` remains at the earlier parent `dbbfd55`; hash names the commit this handoff bumps from per rule 5a |

Read its copy only while that worktree has uncommitted changes; otherwise this file is the source of truth.

**Shared files:** `AGENTS.md`, `README.md`, `WHY.md`, `CHANGELOG.md`, `install.sh`,
`kindi.conf.example`, `docs/**`, `.github/**` and every file named in the lease table below.
`AGENTS.md` is per-worktree until it is committed; the main agent cannot see an untracked copy here.

**Rules**

1. Before editing a shared file, run `git worktree list --porcelain`, `git status --short -- <file>`
   and `git -C <other-worktree> status --short -- <file>`. Read the other copy if it differs.
2. A task owns the shared files in its row. Only the owner edits them; other tasks read only. Add a
   row before the first edit of a new task.
3. If the other worktree has uncommitted changes to a shared file, do not overwrite it, copy over
   it or merge it. Wait for the owner to commit or hand off. When both worktrees are clean,
   synchronize with `git merge` or `git rebase` on the owning branch; never copy working files
   between worktrees.
4. Do not run `git reset --hard`, `git clean`, `git checkout --`, `git stash` or a rebase in a
   worktree you do not own. Do not use `git add -A`; commit only the task's files.
5. Re-read the file immediately before writing and after another agent's commit. Git is the source
   of truth; a chat message is not a lock.
5a. Every commit that touches `AGENTS.md` refreshes the worktree table hashes (to HEAD after the
   commit, i.e. the commit's own parent) in the same commit. A bump commit cannot name itself, so the
   parent is the value; a content commit must not leave the table older than its parent.
   `tests/test_agents_handoff.py` enforces both the table value and the bump in the diff.
6. At handoff: commit the task, record its branch, HEAD and remaining files here, and leave the
   worktree clean or explicitly listed. Do not delete another worktree's files.

### Reconciliation (2026-11-09)

The main worktree was interrupted mid-edit: `install.sh` was empty, `kindi/tandem.py` did not parse,
and `tandem_new.py`/`hostram.py` were placeholders. Its full tracked and untracked state is preserved
in `bench-logs/main-backup-20261109-045352/` and on the branches
`wip/main-interrupted-snapshot-20261109-045352` and `wip/main-interrupted-backup-20261109-045352`.
The main worktree is clean now; `main` was fast-forwarded to this branch after its three Turing
commits were merged. The corrupt tandem WIP was not merged into `main`; restart it from
`docs/CPU_GPU_TANDEM_DESIGN.md` and the WIP branch if it is resumed.

### Consolidation audit (2026-11-17)

`main` and this worktree are the same commit and both clean, the local untracked comparison render is
now gitignored, and every remote ref is already contained: `origin/main` (`dce89df`), `myfork/main`
(`fd54148`) and `myfork/freebuff/tandem-cpu-recovery` (`437891e`) are ancestors of `main` (0 ahead,
358-415 behind). Two branches stay outside `main` on purpose, audited rather than merged because
merging either would import superseded or corrupt code:

- `wip/main-interrupted-snapshot-20261109-045352` — and the stash-format
  `wip/main-interrupted-backup-20261109-045352`, whose files are a subset of it — holds 38 paths that
  exist nowhere else: a doorbell/async-copy `tandem_kernels.cu` plus a `tandem_new.py` placeholder, an
  AVX-512/VNNI/AMX `cpuid` detection draft, the 2026-11-07/08 planning set (`GOALS.md`,
  `IMPLEMENTATION_PLAN.md`, `docs/GPU_PROFILE_ANALYSIS.md`, `docs/PAIR-SETUPS.md`,
  `researchAndComparisons.md`, `docs/dev/spec-measurement-plan-2026-11-08.md`) and one-off
  `fix_*.py`, `update_*.py`, `test_brace*.sh`, `test_pair_ok.sh` scripts. The async design it
  implements was measured unnecessary on 2026-11-15 (no dispatch gap; see
  `docs/TANDEM-OVERLAP-DESIGN.md`), the ISA draft has no AVX-512 kernels behind it and AVX-512 is
  already a named gate in `docs/ROADMAP.md`, the `pair_ok` bugs its analysis targets were fixed by
  `pair_fits` on 2026-11-14, and the planning docs are 0.4.0-era drafts superseded by
  `docs/ROADMAP.md`, `docs/GOALS.md`, `docs/CARDS.md`, `docs/MIXED-CARD-ROADMAP.md`,
  `docs/OLD-CARD-RIG.md` and `docs/EXTERNAL-ENGINES.md`. Nothing was merged; both stay archival.
- `clean/kindi-0.5` (1 commit, 633 behind) is the 0.5 comparison baseline, not a candidate. A
  2026-11-18 re-check at `f6e73ae` found 38 snapshot-only paths, 13 in the backup (a subset), and
  none in `clean/kindi-0.5`; the candidates are the same broken/unbuilt drafts, so nothing was
  extracted and no new test was added.

There is no TODO/FIXME or unfinished code path in `kindi/` or `tools/`; the open work is the
owner/hardware-bound gate list above. **2026-11-26 recheck:** `bonsai-2.5-support` (`72538e3`) is not
contained in `main` (4 ahead by merge-base, still carrying `kindi/lora.py`/`kindi.cu`/server work on a
0.7.2 fork point) - delete as superseded or move to `pr/*`; it is not a merge source.
**2026-11-29 closed out:** it is deleted, tip at `archive/bonsai-2.5-support`; its 2.5 intake, the
convert-marker fix and the verification reference are in `main` through the 0.8.0 merge and the phase-4
MTP head work. Retired the same day: `arc-a770-0.7.2` (`archive/arc-a770-0.7.2`, its K5/K6/K7/K11
defaults are in `main`), `merge/upstream-0.7.0` and `wip/main-pre-sync-backup` (both contained), and
the seven PR branches whose proposals upstream absorbed (#47/#51/#63/#64/#75 in v0.8.0, #76 now that
#75's kernels are in, #66 earlier) with their five worktrees. Still archival: `wip/main-interrupted-*`,
`clean/kindi-0.5`, `work-in-progress`, `wip/{tc-scratch,wave3-integration,wave5-scratch}`,
`tmp/wave5-final`, `wip/local-round-2026-11-20`.

## Layout

| path | what |
|---|---|
| `kindi/` | Python package: `engine.py`, `server.py`, `cache.py`, `spec.py`, `cpu.py`, `convert.py`, `config.py`; CLI in `__main__.py` |
| `kindi/*.cu` | CUDA kernels, compiled at runtime; `kcpu.c` is the AVX2 CPU engine |
| `install.sh` | the installer: machine check, Docker, models, `kindi verify`, services |
| `docs/` | user docs; `docs/CONFIGURATION.md` is the key reference |
| `docs/SUPPORT-MATRIX.md` | generated by `python -m kindi.support_matrix`; models, formats, K/V modes and CPU ISA from the code |
| `docs/ROADMAP.md` | the single index of archived no-go work, its gates and the live work |
| `tests/` | CPU-only unit tests (config, chat, tools, tokenizer, sampling, cache), the installer GRUB fixture test and the plan-engine contract test (`test_plan_engine.py`, stand-in `cupy`) |
| `docker/` | `Dockerfile` (CUDA 10.2) and `Dockerfile.rocm` |

## Setup

Native, on Linux with the driver and the CUDA 10.2 toolkit:

```sh
pip install "numpy==1.19.5" "fastrlock==0.8.3" "cupy-cuda102==9.6.0" \
            "fastapi==0.79.1" "uvicorn==0.16.0" "pydantic==1.9.2"
```

Docker, the recommended path for the old cards:

```sh
docker build -t kindi:0.5.0 -f docker/Dockerfile .
docker run --rm --gpus all -u $(id -u):$(id -g) -v ~/.kindi:/data kindi:0.5.0 info
```

The image tag follows `kindi/__init__.py:VERSION`; `docs/DOCKER.md` and the Dockerfiles are
 authoritative when they disagree.

Models and packs live in `~/.kindi` (`pack`, `state_dir`). See `docs/INSTALL.md` for the pinned
GGUF files and hashes.

## Build and run

There is no compile step for the engine. "Build" means: convert a model once, optionally build
the fast head, and start the server.

```sh
python3 -m kindi convert ~/.kindi/Ternary-Bonsai-2-2B-PTQ1_0.gguf   # once, ~1 minute
python3 -m kindi fast-head                                        # optional, ~2 minutes
python3 -m kindi serve --host 127.0.0.1 --port 8093
curl -s localhost:8093/health
```

Docker build/run commands are in `README.md` and `docs/DOCKER.md`; the installer wraps all of
this (`bash install.sh --dry-run` prints every step without changing anything, Linux only).

## Test

Run from the repository root. The no-GPU gate is cheap and must pass before any handoff.

| command | needs | proves |
|---|---|---|
| `bash -n install.sh` | bash | the installer parses |
| `python -m compileall -q kindi` | python | every module parses |
| `python -m pytest -q` | `pip install -r tests/requirements-test.txt` | the whole CPU suite (`pytest.ini` sets `testpaths = tests`, so bare `pytest` is safe) |
| `python -m pytest -q tests/test_property_*.py` | python, `hypothesis>=6,<7` | the property harness: schema/GBNF soundness and completeness, prefix liveness, lookup drafting, sampler and speculative-sampling laws (derandomized, so a failure reproduces) |
| `python tools/check_python_quality.py` | python, `ruff==0.16.0`, `mypy==2.4.0`, `pyright==1.1.414`, `pylint==4.1.3` | no new or increased Ruff, mypy, Pyright or Pylint findings against the measured baseline |
| `python -m pytest -q tests/test_installer_grub.py` | python, `sed` | the installer's GRUB sed keeps existing kernel parameters |
| `python -m kindi.support_matrix --check` | python | the generated support matrix matches the code |
| `python -m kindi.config_reference --check` | python | the generated configuration reference matches the code |
| `python tools/project_memory.py --check` | python | the requirement history matches git |
| `python tools/check_perf_baseline.py` | python | the committed CROSS-MODE rows are within 15% of the perf baseline |
| `python tools/check_claims.py` | python, git | every number the six claimed docs quote is re-derived from its tracked run, and every benchmark citation has a claim |
| `python tools/check_warp_masks.py` | python | no new unmasked warp shuffle/barrier in `kindi/*.cu` (7 reviewed sub-warp masks in `tools/warp_mask_baseline.json`) |
| `python tools/check_secret_history.py` | python, git | no new credential or personal-data row in git history (tracked-file scans cannot see a deleted line) |
| `python tools/check_secret_baseline.py` | python, `detect-secrets==1.5.0` | `.secrets.baseline` still matches the tracked tree |
| `git diff --check` | git | no whitespace damage |
| `python -m kindi --help` / `python -m kindi info` | python | the CLI imports without a GPU; config, pack and GPU report |

The GRUB test extracts the real `sed` script out of `install.sh` and runs it against
`tests/fixtures/grub.default`; it never touches `/etc`. If you change the edit, reintroduce the
old bug on a copy and confirm the test fails, so the test is not vacuous.

## Verify (GPU, model pack and reference)

```sh
python3 -m kindi convert MODEL.gguf     # once; the pack must match the reference file
python3 -m kindi verify                 # greedy output vs llama.cpp, token for token; must PASS
python3 -m kindi bench                  # tokens/s at several positions, prompt read, memory
KINDI_DEVICE=cpu python3 -m kindi bench # CPU engine only, no GPU
curl -s localhost:8093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"bonsai2-2b","messages":[{"role":"user","content":"Say hello."}]}'
```

Without a GPU you can run the no-GPU gate only. Say so in your report; never present a compile
or a syntax check as a runtime verification.

## Definition of done

- The no-GPU gate passes: `bash -n install.sh`, `compileall`, `pytest -q` and the GRUB fixture test
  (the rows above that need no GPU).
- If the server or cache changed: an invalid request returns 400 (not 500) and does not clear
  the prompt cache; a valid request right after it still hits the cache.
- If `install.sh` changed: `bash -n`, the fixture test, and `--dry-run` on Linux. Kernel edits
  are never tested against the real `/etc/default/grub`.
- Docs updated when a config key or environment variable is added (`docs/CONFIGURATION.md`,
  `kindi.conf.example`, and the regenerated `docs/CONFIGURATION-REFERENCE.md`).
- `python tools/project_memory.py --check` passes, and any new requirement or decision is recorded in
  `docs/development/` rather than only in chat.
- The AGENTS.md worktree table names the current HEAD (guarded by `tests/test_agents_handoff.py`).
- The report names what was not verified.

## History

The dated Snapshot, Handoff, lease history, Current plan and Resume protocol that used to live here were
moved verbatim to [docs/development/AGENTS-HISTORY.md](docs/development/AGENTS-HISTORY.md) on 2026-11-14
(this file had grown to 1,057 lines and the audit flagged it). Read them when you need the reasoning behind
an older decision; `docs/development/` is the durable record and this file is the live handoff. The
finished lease rows were moved there again on 2026-11-17 (its last section), leaving the live table with
no open lease and this file well under the 450-line guard.
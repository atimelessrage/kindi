# Lessons learned

Append-only notes from verified work. A lesson should name the surprising observation,
the evidence, and the guard or practice that prevents a repeat. Do not turn an untested
hypothesis into a lesson.

## L-0001: A narrow kernel guard is better than a broad performance claim

**Observation:** The 4B tensor-core plan with `KINDI_FD=1` was 2/4 against llama.cpp, while
the same plan with the split-decode fallback was 3 exact + 1 accepted tie.

**Evidence:** `kindi verify` on the RTX 4060 Ti; the forced-FD failure first appeared at
prompt 2 token 6 and prompt 3 token 37. The fallback is covered by
`tests/test_plan_engine.py::test_split_flash_decode_is_disabled_for_the_padded_4b`.

**Practice:** When a geometry-specific optimization diverges, guard the geometry explicitly
and record the measured limitation. Do not generalize the kernel change or describe the
path as fully supported until a new exactness run says so.

## L-0002: Performance caches need the same key set as the live layout

**Observation:** A streamed `g5` cache written before the tied-head alias had
`output.weight` but no `token_embd.weight`. The old load path accepted it and the plan
build failed with `KeyError: 'token_embd.weight'`.

**Evidence:** The cache JSON contained 201 tensors including `output.weight`; the current
slice set required `token_embd.weight`. The repair is covered by
`tests/test_plan_engine.py::test_streamed_g5_cache_is_rejected_when_a_tied_head_key_is_missing`.

**Practice:** A cache is valid only if its key set covers the current slices. Rebuild on a
missing key; never treat cache presence as proof of compatibility.

## L-0003: CPU thread defaults are topology decisions, not "use all cores"

**Observation:** The i7-8086K 2B engine collapsed from about 39 tokens/s at 6 threads to
about 1.3 at 12. The cause was libgomp spinning both hyperthread siblings at the per-row
barriers.

**Evidence:** `docs/CPU-SUPPORT.md` and the thread sweep; the default is one thread per
physical core, with `tests/test_cpu_threads.py` pinning the topology parser.

**Practice:** Do not let OpenMP default to every logical CPU. Measure a thread sweep before
changing the default, and keep the result hardware-specific.

## L-0004: Generated references move when line numbers move

**Observation:** Adding a guard in `kindi/spec.py` shifted source line references in
`docs/CONFIGURATION-REFERENCE.md`; the full suite failed only after the code edit.

**Evidence:** `python -m kindi.config_reference --check` failed with stale source lines
until the file was regenerated.

**Practice:** After any change to the files read by a generator, run the generator, not
just the tests. The generated file's `--check` is part of the handoff gate.

## L-0005: Do not let a documentation edit rewrite line endings

**Observation:** A documentation tool edit produced CRCRLF line endings across a Markdown
file. `git diff --check` then flagged every line as trailing whitespace even though the
content was correct.

**Evidence:** `git diff --check` reported the whole file; byte inspection showed
`\r\r\n` where `HEAD` had `\n`.

**Practice:** After editing an existing Markdown file on Windows, run `git diff --check`
and inspect the byte-level line endings if the diff is unexpectedly large. New files should
use LF; do not normalize unrelated lines.

## L-0006: An audit report describes the commit it was written at, not HEAD

**Observation:** The 2026-11-14 audit (`Buffy_ReviewAudit_202611140044.txt`, taken at `4bf6617`)
reported three findings that were no longer true ten commits later, and one that was true but
already documented. Re-checking each claim at HEAD before acting was what separated the work from
the noise.

**Evidence, checked at `b9a270b`:**

- "Asymmetric TP is still engine-blocked; `tp.py` splits `ffn_down` columns exactly in half" — stale.
  `kindi/tp.py:847 tp_split_mode()` + `vram_share()` + `plan_split()` implement the opt-in
  proportional layout (`KINDI_TP_SPLIT=auto`), and `docs/MIXED-CARD-ROADMAP.md` already says so;
  `equal` is only the default.
- "The version line in the Snapshot still says 0.4.0" — already labelled `(Historical, 2026-11-08)`
  in `AGENTS.md`. The one live stale tag was the `docker build -t kindi:0.4.0` example, now 0.5.0.
- "Verify the published installer hash matches the file on `main`" — the published asset *is*
  correct: it hashes to `43766d8b…` (65,112 B), exactly the value `docs/INSTALL.md` quotes. The
  source-checkout `install.sh` legitimately differs, which that page already said.
- "27 broad `except Exception` sites" — true, and every one carries a `# noqa` rationale
  (`grep "except Exception" kindi/*.py | grep -v noqa` is empty).
- "`AGENTS.md` is ~1050 lines" — true (1,057). This one was fixed by moving the dated history to
  `docs/development/AGENTS-HISTORY.md`; the live handoff is now ~215 lines.

**Practice:** Triage an audit against the tree you are about to change, not against the tree the
report names. For each finding, cite the file and function at HEAD and state the verdict (real,
stale, already documented); only then fix. Record the verdict in project memory so the next agent
does not re-open a settled question — and never "fix" a stale finding by rewriting correct code.

## L-0007: A device-wide VRAM peak is not an engine-bytes measurement

**Observation:** The 2026-11-14 third audit concluded that the tandem `auto` planner's estimate was
wrong by "up to 208 MiB" because the 27B run's `peak_used_mib` (device-wide, from nvidia-smi) was
above the estimate. It was comparing two different quantities: `peak_used_mib` includes the desktop
and every other process on the card (~950 MiB on the benchmark host), while `gpu_estimate` counts the
engine's own bytes. Against `peak_delta_mib` (peak minus the sampled idle baseline) the plan estimate
was ~890 MiB *conservative*, not optimistic.

**Evidence, checked at `36208e5`:** 27B, 24,576 tokens, `gdn:16`, plain owner: estimate 6,208 MiB
vs ~6,240 MiB actually used (34 MiB under, was ~100 MiB under before the per-layer GDN state was
charged explicitly). Plan owner: estimate 6,142 MiB vs ~5,250 MiB used. Both runs recorded in
`docs/benchmarks/2026-11-14-i7-8086k-rtx4060ti-plain-q8/RESULTS.md`.

**Practice:** Compare an estimate with `peak_delta_mib` or with `total - free_after_load`, never with
raw `peak_used_mib`, and say which baseline the number is relative to. The same distinction decides
whether `--sample-vram` is measuring the right card at all: it now selects the engine's device rather
than GPU 0, because on a two-card host a bare first row is another card's number.

## L-0008: A guard that passes may be checking nothing

**Observation:** `tests/test_docs_links.py` skipped any path with a part in
`{".git", ".freebuff", "bench-logs", ...}`. This project is developed in a worktree under
`~/.freebuff/worktrees/`, so *every* file's absolute path contained `.freebuff`: the guard collected
**0 of 92** Markdown files and passed in 0.48 s. It had been green for the whole audit-fix session
while the repository had real broken links.

**Evidence, 2026-11-14:** after comparing `path.relative_to(ROOT).parts` instead of `path.parts`,
the same test failed on six link labels that named `bench-logs/...` while opening `benchmarks/...`,
and on seven broken relative links in two pages promoted out of `bench-logs/` (`dory-d0`: four
evidence files that were never copied; `raon-r0`: `../../docs/...` one directory too deep after the
move). All were fixed, the missing evidence was promoted, and the suite now scans 92 files.

**Practice:** a guard that walks the filesystem and skips directories must (a) compare against the
path *inside* the project, and (b) assert a plausible population (a minimum file count, or a count
that the test derives twice) so that "skipped everything" fails instead of passing. A test whose
only evidence of work is a green line is not evidence.

## L-0009: An audit's "missing evidence" is not always evidence

**Observation:** the 2026-11-14 review reports listed nine citations to absent `bench-logs/` paths
as the project's doc-hygiene defect. Checked one by one, they were three different things: example
*commands* whose `--out` directory the reader creates (`docs/CARDS.md`, `CARD-SUPPORT.md`, `P106.md`,
`FP8-BF16.md`, `RAON-1-MINI-R0.md` reproduction blocks), genuine label/target mismatches left by
the 2026-11-14 promotion, and references to files that only exist on the interrupted WIP branch
(`docs/MIXED-CARD-ROADMAP.md` -> `docs/PAIR-SETUPS.md`, already described as "WIP" in the sentence).

**Evidence:** `grep -n` over the five pages shows the paths inside fenced example commands; the
label test (L-0008) caught the six real mismatches on its first honest run.

**Practice:** before promoting files to satisfy an audit, open the citing line and classify it —
command example, stale label, or WIP-branch reference. Two of the three need an edit to the
sentence, not a new file; the third needs a clarification line saying the file is not in this tree.
## L-0010: A cache-hit check must use the table the cache actually updates

**Observation:** The opt-in cold-expert decode path asked `downer` whether a routed expert was
"already warm", but `downer` is written by `lt_cache_dec`, which skips every cold expert
(`hidx[e] < 0`). The hit set was therefore always empty, and every routed cold expert was read
and re-pointed on every token: a pinned slot cache that never hit.

**Evidence:** `kindi/lightning.cu`'s `lt_cache_dec` skips cold experts before slot selection;
`kindi/lightning.py::_cold_prepare` passed that table to `cold_misses`. The replacement,
`cold_experts.cold_slot_plan`, keeps its own per-layer owner/age table and is pinned by five
tests in `tests/test_cold_experts.py` (hit, free slot, LRU eviction, routed-slot safety, dedupe).

**Practice:** A cache needs its own ownership table, updated by the same code that fills it, and
a test whose second lookup must hit. Do not derive "already cached" from a table another
subsystem owns unless that subsystem stores the same keys.

## L-0011: Level Zero can advertise COPY on a group that silently ignores copy commands

**Observation:** On the Windows A770 driver, a command list on queue group 0 (`flags=0x7`,
compute+copy+cooperative) accepted `zeCommandListAppendMemoryCopy`, closed, executed and
synchronized with every return code 0, but the device-to-host destination stayed all zeros. The
same commands on group 1 (`flags=0x2`, copy-only) produced the expected bytes. `zeMemCopy` is not
exported by loader 1.33.1, and a host-USM destination also stayed zero; shared USM works.

**Evidence:** `kindi/intel_l0.py` and `tests/test_intel_l0.py`; the real 16 MiB run is
`docs/benchmarks/2026-11-22-i7-8086k-arc-a770/l0-smoke.json` (0 mismatches, copy group 1).

**Practice:** Query `zeDeviceGetCommandQueueGroupProperties` and prefer a copy-only group for
copies; verify the destination bytes. A zero return code from a queue API is not proof that a
command ran, and a capability flag is not proof that the engine honors the command.

## L-0012: The Intel graphics driver ships an OpenCL compiler even when oneAPI is absent

**Observation:** This host has no `icpx`/`sycl-ls` and no oneAPI install, but `OpenCL.dll` enumerates
the A770 (`Intel(R) OpenCL Graphics (discrete)`, OpenCL 3.0 NEO) and compiles OpenCL C 1.2 at
runtime. Two exact kernels then run on the card with no CPU fallback, so the missing SYCL toolchain
was not the whole kernel gate. Three API details made the first probe fail or mislabel the device:
`CL_PLATFORM_NAME`/`VENDOR` are `0x0902`/`0x0903` (not `0x0900`/`0x0901`, which are profile/version);
`clCreateBuffer` rejects a non-NULL host pointer without `CL_MEM_COPY_HOST_PTR` (`-37`); and
`CL_DEVICE_MAX_COMPUTE_UNITS` is `0x1002` (`0x1003` is the work-item dimension count, which reads 3).

**Evidence:** `kindi/intel_cl.py` and `tests/test_intel_cl.py`; the real run is
`docs/benchmarks/2026-11-22-i7-8086k-arc-a770/cl-smoke.json` (0 mismatches on both kernels, 512
compute units).

**Practice:** Check the driver's own runtime before declaring a kernel gate blocked on a toolchain:
OpenCL exposes a runtime compiler on this Intel driver. Use the Khronos header's exact constant
values rather than remembered ones, and treat a successful-looking call as unproven until the return
code and the result bytes both check out.

## L-0013: A hand-built pack that is the wrong shape makes a real bug look like an unattributed one

**Observation:** `tests/test_cpu_batch_synth.py` wrote `attn_gate.weight` with `NV` rows (one gate per v
head, 8 on its 128-wide pack) because that reads like "a gate per head". `gdn()`'s gated output indexes
that vector per *channel* (`src < NV*HK`), and a real pack's `attn_gate` is `NV*HK` rows wide
(bonsai-2b: 2048x2048). Plain decode survived the mismatch only because its scratch is calloc'd, so the
tail it read was zero; `kc_step_batch` sized its gate row from `gate.R`, so the same read left the
arena row and returned heap contents -- `batch_hidden(0)` at 1e30, NaN state blocks, and argmax 0 from
logits that overflowed to a zero norm scale. The gap had been written up as "unattributed, maybe
weight-magnitude sensitivity" across two rounds. With the pack's shape corrected the rows are bit-exact
(3 seeds x 4 row counts x 1/2 threads, 0 differing floats, logits included).

**Evidence:** `kindi/kcpu.c` (`batch_gate_rows` now floors the arena's gate width at `NV*HK`),
`tests/test_cpu_batch_synth.py::test_every_batch_row_is_bit_exact_against_plain_decode`.

**Practice:** Before calling a synthetic-pack exactness gap "unattributed", diff the pack's declared
matrix shapes against the widths the block indexes (`gate.R` vs `NV*HK`, `qkv.R` vs `CONV_CH`, `R/8`
blocks). A pack that only one path tolerates - because that path's buffers happen to be zeroed - looks
exactly like a numerical divergence, and the batch path's out-of-bounds read is the real finding.
Also size an arena from what the kernel indexes, not from what the pack declares.

## L-0014: A raw HTTP test does not prove an SDK can parse the response

**Observation:** The Responses endpoint already had app-level tests that sent an OpenAI-shaped body through
`create_app` and checked the JSON, but no test made the official `openai` client parse the reply. The SDK
adds its own model validation, event iterator and error-envelope expectations; a shape that looks right in
JSON can still fail in a client that agent harnesses actually use.

**Evidence:** `tests/api/test_responses_sdk_conformance.py` now drives the live uvicorn harness with the
requirements-bounded `openai` client (`openai>=1.109.1,<2`) and passes non-streaming, streaming,
non-streaming and streaming function-call, and `previous_response_id`
refusal rows. The first run was red only because the shared test stub did not expose its scripted
`tool_calls`; the harness now does, and the SDK parses the same function call the raw route test checks.

**Practice:** Keep one test tier that goes through the official client for every advertised wire dialect.
An app-level JSON assertion is necessary but not sufficient for an SDK compatibility claim.

## L-0015: A second PR body copy is not the PR

**Observation:** The 0.9.6 plan had a correct live-state row for #87 (`8726dd5`, two
commits) and a correctly labelled quote of the stale old body (`a40c79c`, one commit),
but §4 still carried a full duplicate of the intended description. That copy, not the
labelled quote, was the drift risk: editing the plan could look like editing the PR.
`ecd0fb1` replaced it with a link.

**Evidence:** `git show cb34457:UPSTREAM-CONTRIBUTION-PLAN.md` §3.2/§4;
`GET /repos/ahtx/kindi/pulls/87`; `ecd0fb1` removes §4's body.

**Practice:** Link the live PR and store its head SHA; do not keep a second body copy.
Re-fetch before and after a PATCH. Test write scope rather than assuming read-only; never
print or commit the token. A merge-clean PR may stay on its older base when it needs no
newer behavior, but say so.

## L-0016: A cache fingerprint must name the quantization layout, not just the engine

**Observation:** `ArcEngine.cache_fingerprint()` hashed the Arc kernel files and the
gates/delta/attention/resident modes, but not the pack. The same token prefix in a
4-trit and a 5-trit conversion therefore produced the same fingerprint, so an opening
saved by one could be scanned and restored by the other when both used one `state_dir`.
The engine code was identical; the decoded weights were not.

**Evidence:** `tests/test_intel_engine.py::test_the_arc_cache_fingerprint_identifies_the_pack_layout_and_source`
was red before the fix (one fingerprint for 4-trit, 5-trit and a different source SHA)
and green after the pack model, dimensions, trit layout, source format and source SHA
were added; `test_the_cache_engine_fingerprint_separates_arc_pack_layouts` pins the
`cache.Runner` path, and `tests/test_property_intel_cache.py` checks every distinct
manifest identity.

**Practice:** A resumed-state key must cover every input that changes the arithmetic
or the weights, not only the code that runs them. When one engine serves several
pack layouts, fingerprint the layout and source identity too; a mismatch is a safe
cache miss, never a wrong resume.


## L-0017: A generated requirement history is only final after the requirement's first commit

**Observation:** `python tools/project_memory.py --check` was green before the new
`REQ-0032`-`REQ-0034` files were committed and failed immediately after: the generated
`REQUIREMENTS-HISTORY.md` still said `uncommitted` for rows now in `HEAD`. Rerunning the
generator after the commit fixed it; no hand edit was needed.

**Evidence:** Commit `e69126d` adds the three requirement files; the failure was
`tests/test_project_memory.py::test_generated_requirement_history_is_current` with
`uncommitted` versus `e69126db8e8e`; commit `3cacca1` regenerates the file and the check
passes.

**Practice:** Run the generator **after** the requirement commit, then commit the generated
file. A check before the first commit does not cover the committed state.

## L-0018: Snapshot counts are commit-bound, not tree-bound

**Observation:** The upstream comparison's live rows moved from 1,394 to 1,396 ahead, 1,615 to
1,628 changed files and 1,765 to 1,778 tracked files as pending work and its evidence were
committed, and the docs commit that records them sits on top of the measured base. A table that
does not name its base invites a comparison between different trees.

**Evidence:** `UPSTREAM-COMPARISON.md` §0 at `3808e0c`; commits `3cacca1` and `c49759c` are
docs-only on top; `git rev-list --count v0.9.6..3808e0c` and `git diff --shortstat v0.9.6
3808e0c` re-derive the rows. `tests/test_docs_links.py` and `tools/check_claims.py` stay green.

**Practice:** Name the snapshot base commit in the table header, say which commits are docs on
top, and re-measure every row at that base. Do not compute a row from the working tree or from
the tip after a docs commit.

## L-0019: The handoff HEAD line and worktree table move together

**Observation:** At `3808e0c`, `AGENTS.md`'s `HEAD:` line and its `<worktree>` row both still
named `bc16d96`, an older commit, while the `T:/kindi` row named `6ea3c7b`, which was then
`main`. Both handoff checks failed: the HEAD line was stale, and the `<worktree>` row failed
the worktree-table check (`T:/kindi` matched `main` and passed). Commit `3cacca1` set the
`HEAD:` line and both rows to `3808e0c` (its parent), and both checks passed. A later docs
commit can name its parent, but a cell older than that parent fails.

**Evidence:** `git show 3808e0c:AGENTS.md` has `bc16d96` in the HEAD line and the `<worktree>`
row; `git show 3cacca1:AGENTS.md` has `3808e0c` in all three. The tests are
`test_agents_current_state_head_line_names_current_head` and
`test_agents_worktree_table_names_current_head` in `tests/test_agents_handoff.py`.

**Practice:** When `AGENTS.md` changes, bump the `HEAD:` line **and** every worktree table cell
to `HEAD` or its parent in that commit. The `T:/kindi` row follows `main`, so fast-forward
`main` before setting it. Run `tests/test_agents_handoff.py` after the commit, not only before
it.

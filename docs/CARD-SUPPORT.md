# Long-term card support: single and dual GPUs

Where this sits: [CARDS.md](CARDS.md) carries the per-card settings and measured speeds and
[SUPPORT-MATRIX.md](SUPPORT-MATRIX.md) the generated per-card rows; this page is the long-term
support contract behind them, and [README.md](README.md) is the index that names the winner of any
overlap.

Status: **P0 implemented 2026-11-10; heterogeneous pairing added 2026-11-11; not a support claim yet.**
`install.sh` classifies every sm_80 card as `tc` from its compute capability, pairs any two cards from the
pair-supported classes (Maxwell, Pascal, Turing, tensor-core or P100) with at least 2,400 MiB each
(the smallest per-card tensor-parallel requirement; model-specific `pair_fits()` gates the 27B at 3,800 MiB
per card), and gives two sm_80 cards the `tc2` profile; mixed-generation pairs use the plain `k1200x2`
split. A pair of unequal-capacity cards (for example 6 GB + 8 GB) gets `KINDI_TP_SPLIT=auto` in its
profile, while equal-capacity pairs retain the equal split. `tests/test_installer_cards.py` runs the
installer's own card functions against a fake nvidia-smi table. The first GPU verify is recorded on the RTX 4060 Ti: the 2B tc plan is 4/4
token-exact, the 4B tc plan is 3 exact + 1 tie (FD fallback), the 9B tc plan is 4/4 with `KINDI_TC_HP=1`, which HB-4096 packs now select automatically (the default activations flip one token), the 27B tc plan passes
(3 exact + 1 llama.cpp tie at token 14, 38.9 tok/s in the 2026-11-11 one-pass matrix), and the plain 4B/9B paths are 4/4. The P106-100 single-card 2B/4B/9B offer and the two-card 27B offer are now covered by
`tests/test_installer_cards.py`, but no P106 has been measured. The dense Bonsai
CPU+GPU tandem runtime is implemented (see [TANDEM-STATUS.md](TANDEM-STATUS.md); the Nanbeige
host-layer back end is separate). The dual and 5060 Ti rows remain open; the 27B single-card tc path now also has a 24,576-token benchmark and a real server/cache restart cycle, while the 4B's forced-FD limitation and a longer soak remain. P1-P3 are unimplemented.

The RTX 4060 Ti rows were recorded on the i7-8086K / RTX 4060 Ti host, whose native Windows 10
install is named on their benchmark pages (for example the
[plan-owner run](benchmarks/2026-11-14-i7-8086k-rtx4060ti-plan-owner/RESULTS.md)); they are not
Linux numbers. A 2026-11-19 re-validation on that host passed the 2B plain and tensor-core verify
at 4/4 prompts, an 8K bench (212.7-226.1 generation tokens/s) and one server request — see
[WINDOWS.md](WINDOWS.md#native-windows-gpu-validation-2026-11-19). This does not widen the
support contract above: that contract is the `install.sh` path, and the Windows run is a
source-tree result.

## What “supported” means here

A card is supported when all of these hold:

1. The installer detects it and offers the advertised single-card or dual-card setup.
2. The advertised model loads, answers a chat request and `/health` reports the fitted context.
3. `kindi verify` passes with the documented reference (token-exact for Bonsai; the documented agreement
   rule for Nanbeige/Gemma).
4. A dual setup passes the same check with both cards visible and the plan engine using both.
5. The setup is in `docs/CARDS.md` with its settings and a measured result.

This is stricter than “the kernels compile”. A card that runs only after manual environment overrides is
not supported. A card on no rig is not runnable regression hardware, however supported its path is.

## Rigs (owner inventory, 2026-11-27)

Arc A770 16 GB (i7 rig, 32 GB DDR4); RTX 5060 Ti 16 GB Blackwell (i9 rig 1, 64 GB DDR5);
RTX 4060 Ti 8 GB Ada (i9 rig 1); RTX 4000 8 GB Turing (xeon rig 4, 96 GB DDR4);
Quadro P4000 8 GB Pascal (xeon rig 4, paired with a P106); 2x P106-100 6 GB Pascal
(rig 3 i5 for Kindi; xeon rig 4 with the P4000); Quadro M4000 8 GB Maxwell (rig 3 i5);
GeForce 940M 2 GB (laptop, fixed); GT 1030 2 GB Pascal and GT 430 1 GB Fermi (spares).

Consequence: **no Kepler card (K420/K1200/K6000), no GTX 1080/1070, no P100 and no RTX 3080
exists on any rig**, so every gate that names them as run hardware is hardware-blocked until
such a card arrives. Their historical results stay as history; they are not runnable
regression hardware. Measured per-card numbers land in the `## Cards` section of
[SUPPORT-MATRIX.md](SUPPORT-MATRIX.md) without hand-copying: `python -m kindi.support_matrix
--from-verify <results.json>` folds a `tools/verify_matrix.py` run into the tracked registry
`docs/benchmarks/card-results.json` (see [OLD-CARD-RIG.md](OLD-CARD-RIG.md)).

Kindi consumes its own Bonsai PTQ1_0 packs and Nanbeige GGUF. BF16 (GGUF type 30) and FP8 E4M3/E5M2
(types 43/44) are accepted in the Gemma 4 GGUF path and as FP8/BF16 auxiliary tensors in a Bonsai
conversion, but there is no native FP8 tensor-core path and no real-model validation yet; see
[FP8-BF16.md](FP8-BF16.md). The NVFP4/FP8/AWQ/GPTQ/EXL2 boxes in a generic GPU table are hardware
capabilities, not claims that Kindi uses them; the 5060 Ti’s native FP4 is not used by Kindi today.

## Verify matrix

`tools/verify_matrix.py` is the recorded matrix runner. Each selected cell is a fresh
`python -m kindi --pack ... verify` process with a clean `KINDI_*` environment; the runner
writes `results.csv`, `results.json` and raw logs. Use `--save-baseline PATH` to copy a
run's `results.json` as a reference, then `--baseline PATH` on later runs. Saving over an
existing baseline carries each cell's `logs` provenance list forward only when the new row's
`log` is one of those files, and refuses a carried or explicit list that does not name that
`log`; it also refuses to drop a cell or overwrite an unreadable old file. To replace a
baseline with a fresh measurement, save to a new path or add an explicit `logs` list that
names this run's `log`. The comparison
is keyed by `(model, mode)` and writes `comparison.csv`/`comparison.json` with pass/fail
status transitions, exactness transitions, and signed throughput deltas. Both flags can
be combined to compare against the old baseline and replace it in one run. The process
exit status remains the current run's result; the comparison itself is diagnostic.

```sh
python tools/verify_matrix.py --models 2b,4b,9b,27b --modes tc \
  --pack-27b /path/to/bonsai-27b --out bench-logs/verify-matrix \
  --save-baseline bench-logs/verify-matrix/baseline.json

python tools/verify_matrix.py --models 2b,4b,9b,27b --modes tc \
  --pack-27b /path/to/bonsai-27b --out bench-logs/verify-matrix \
  --baseline bench-logs/verify-matrix/baseline.json
```

### 2B speculation baseline

The default speculation axis is `ngram,mtp,draft2b,both` on `--spec-models 2b`, built on
`--spec-base tc`; each row carries `spec_requested -> spec_effective` and accepted/drafted
drafts. Save all four cells with the three 2B engine modes, then run the same selection through
the gate:

```sh
python tools/verify_matrix.py --models 2b \
  --modes plain,tc,tc-hp \
  --spec-models 2b --spec-modes ngram,mtp,draft2b,both \
  --pack-dir ~/.kindi/packs \
  --mtp-head ~/.kindi/models/kindi-mtp-2b-v1.npz \
  --spec-pack ~/.kindi/packs/bonsai-2b \
  --out bench-logs/verify-matrix/2b-spec-baseline-run \
  --no-serve --no-bench \
  --save-baseline bench-logs/verify-matrix/2b-spec-baseline.json

python tools/verify_matrix.py --models 2b \
  --modes plain,tc,tc-hp \
  --spec-models 2b --spec-modes ngram,mtp,draft2b,both \
  --pack-dir ~/.kindi/packs \
  --out bench-logs/verify-matrix/2b-spec-baseline-gate \
  --no-serve --no-bench \
  --baseline bench-logs/verify-matrix/2b-spec-baseline.json \
  --fail-on-regression --max-tps-drop-pct 10
```

The gate run omits `--mtp-head` and `--spec-pack` because their defaults are the same paths.
`--fail-on-regression` also rejects a baseline cell that disappears, so running without the head
or drafter pack does not silently pass the four speculation cells. The baseline is gitignored by
design (see [CI.md](CI.md#performance-baseline)); save it on the runner, not in git.

Verified fail-closed on 2026-11-17: pointing `--mtp-head` and `--spec-pack` at absent paths printed
`2b/tc-mtp`, `2b/tc-draft2b` and `2b/tc-both` as skipped, reported each as a missing baseline
cell, and exited 1. `ngram` needs no optional file and still ran; deselecting it
(`--spec-modes mtp,draft2b,both`) makes the same gate report all four baseline cells missing,
including `2b/tc-ngram`, and exit 1. This is pinned by
`tests/test_verify_matrix.py::test_2b_gate_fails_closed_when_the_optional_head_and_pack_are_absent`,
which runs the gate with both optional paths absent and `ngram` deselected.

Measured 2026-11-17 on the RTX 4060 Ti: seven cells saved, all `pass` (4/4 prompts each);
`tc-ngram`, `tc-mtp`, `tc-draft2b` and `tc-both` reported their requested mode as effective
(45/120, 94/204, 120/120 and 100/189 drafts accepted), and the repeat gate passed with no status,
exactness, coverage or throughput regression.

### 27B drafter speculation baseline

The 27B drafter run is saved as a tracked baseline at
`docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-27b-drafter/verify-baseline.json`
(three cells: `tc-ngram`, `tc-draft2b`, `tc-both`; the no-speculation `27b tc`
cell is not in it). The gate command is the same run that saved it, with the
baseline and the fail flags:

```sh
python tools/verify_matrix.py \
  --models 27b --modes tc \
  --spec-models 27b --spec-modes ngram,draft2b,both \
  --pack-dir ~/.kindi/packs \
  --pack-27b <kindi-model-root>/kindi-27b/packs/bonsai-27b \
  --spec-pack ~/.kindi/packs/bonsai-2b \
  --mtp-head ~/.kindi/models/kindi-mtp-2b-v1.npz \
  --out bench-logs/verify-matrix/27b-spec-gate \
  --no-serve --no-bench \
  --baseline docs/benchmarks/2026-11-17-i7-8086k-rtx4060ti-27b-drafter/verify-baseline.json \
  --fail-on-regression --max-tps-drop-pct 10
```

It fails on a status or exactness loss, a missing baseline cell (including an
absent drafter pack or head), a lost throughput number, or a drop over 10%; the
`27b tc` base cell is new each run and is not throughput-gated, but its own
failure still fails the run. The baseline uses the three-pass medians of
45.7/71.0/62.0 tok/s (ranges 44.5-46.7, 70.7-71.1, 61.3-62.3). The 2026-11-18
gate re-run passed at 49.8/75.7/66.9 tok/s (+9.0/+6.6/+7.9%), with no status,
exactness, coverage or throughput regression. The earlier one-pass baseline run
passed at 48.3/73.3/64.7 against 49.8/75.7/67.1. Using the medians compares a
typical pass with a typical pass instead of against the faster first pass.

Current single-card RTX 4060 Ti result: 2B tc **4/4 at 370.2 tokens/s**; 4B tc **3 exact + 1 tie at
164.6 tokens/s** (FD fallback); 9B tc **4/4 with `KINDI_TC_HP=1` at 119.5 tokens/s** in the
2026-11-20 single-run smoke ([RESULTS](benchmarks/2026-11-20-i7-8086k-rtx4060ti-9b-default-vs-tc/RESULTS.md));
27B tc **3 exact + 1 tie at 38.9 tokens/s** in the one-pass matrix, with a three-run median of **38.1 tokens/s**
(38.2/38.1/36.7; range 1.5, 4.1%); plain 4B/9B **4/4 at 114.9/72.5 tokens/s**. The 24K
benchmark/server result is in [CARDS.md](CARDS.md#rtx-4060-ti-8-gb-ada-sm89); the full
matrix table is in [CARDS.md](CARDS.md#verify-matrix-rtx-4060-ti).

## Current code reality

| gate | current behaviour | consequence for this goal |
|---|---|---|
| install.sh `card_class()` | `tc` for every compute capability 8.0 and later; `turing` for sm_75 with tensor cores; `pascal8` for 61–79 at 7,500 MiB or more; `p100` for sm_60 at 12,000 MiB or more; below 50 is `kepler`; everything else is `maxwell` | **The RTX 4060 Ti 8 GB is now `tc`**, so the tensor-core profile is offered; `profile_of()` picks a 24,576-token context for an 8 GB tc card instead of the 131,072-token 10 GB+ default. |
| install.sh `pair_ok()` | any two cards from maxwell, pascal8, turing, tc or p100 with at least 2,400 MiB each (the smallest per-card tensor-parallel requirement; model-specific `pair_fits()` gates the 27B at 3,800 MiB per card); Kepler, 2 GB and unsupported cards stay out; mixed generations use the plain split | **Dual P106/P4000, M4000/P4000, RTX 4000/4060 Ti and other mixed pairs are now offered.** The 2 GB GT 1030 pair, Kepler pairs and unsupported cards are rejected. No mixed-card GPU run has been recorded. |
| install.sh `profile_of()` dual branch | two sm_80+ cards get `tc2`: `KINDI_CARDS=2`, `KINDI_TC=1`, `KINDI_FD=1`, `KINDI_ATT_TC=1`, `KINDI_TC_TMAX=4`, a 512 MiB exchange reserve, and a context from the smaller card (24,576 below 9.5 GB, 65,536 above); speculative decoding is off. Pairs of unequal capacity additionally get `KINDI_TP_SPLIT=auto`, so the larger card takes the larger aligned share | Two Ada/Blackwell cards now use the tensor-core plan path. Spec remains off until the P1 two-card verify passes. Legacy and mixed pairs keep `k1200x2`; a pre-6.0 + 6.0-or-newer pair adds `KINDI_G5=0` so both cards use 2-bit weights. |
| install.sh `card_models()` | `pascal8` offers 27B; `maxwell` offers 9B/Nemotron/4B/2B; `tc` offers 27B/Nemotron/9B/4B/2B | A 6 GB P106 is offered up to 9B alone and 27B as a pair. A 2 GB GT 1030 is offered 4B/2B and does not pair. |
| `kindi/tc.py` | compiles for compute_75 PTX, raises the PTX header to 7.1/sm_8x, lets the driver JIT; `supported()` accepts major >= 8 or major == 6 | Ada and Blackwell depend on this PTX patch; it is exactly the fragile path that needs a real test on the 4060 Ti and 5060 Ti. |
| `kindi/engine.py` | `_cupy_arch_fix()` caps CuPy 9.6’s NVRTC target to the toolkit maximum | Necessary for Blackwell with the CUDA 10.2 image, but it means the image is not a native sm_89/sm_120 toolchain. |
| `kindi/tp.py` | two-card plan engine; 27B path requires Hadamard blocks of 1024 | The 27B dual target is viable; the 2B tc plan is exact, the 4B tc plan is 3 exact + 1 tie with FD off, and the 9B tc plan is exact with `KINDI_TC_HP=1` (3/4 with the default int8 activations on that path; with `KINDI_TC=1`, `make_engine` selects HP for HB-4096 packs, and `KINDI_TC_HP=0` refuses). |
| docs/CARDS.md | Names the pre-Ampere cards and the CPU as the CUDA 10.2 / CuPy 9.6 image and records that the Ada/Blackwell image path is unverified | A 4060 Ti/5060 Ti support claim still needs a modern-toolkit image and a documented exception, or a verified PTX-JIT path. |

## Target matrix

“Dual” means two cards from a pair-supported class, both visible to one process; mixed generations use the
plain `k1200x2` split, and a pre-6.0 + 6.0-or-newer pair runs with `KINDI_G5=0`. Kepler remains single-card.
It is not SLI. Model entries are targets pending verification, not current claims; no mixed-card execution has
been recorded.

“Triple” means one independent server on each of three cards. The split-model engines (`kindi/tp.py` and
`kindi/gemma4_tp.py`) support at most two cards, and `profile_of()` refuses a three-card split for them.
With `install.sh`, an explicit `--gpu 0,1,2` builds one single-card setup for each selected card, while
`--gpu all` can also run the two-card split plus a single-card server on the remaining card; `--config Nx3`
gives three servers of one card kind. Nanbeige’s separate multi-stage backend is not part of this Bonsai/Gemma
matrix.

| Card | Arch / CC | Current installer class | Single target (unverified) | Dual target (unverified) | Required path |
|---|---|---|---|---|---|
| GT 1030 2 GB | Pascal 6.1 | `maxwell` | 2B; 4B only if the fitted context is acceptable | not useful | plain engine; 2 GB context/memory test |
| P106-100 6 GB | Pascal 6.1 | `maxwell` | 9B/4B/2B | 27B with a P4000 (14 GB total) or another supported card; plain split; unverified | plain plan engine, no TC; P106+P4000 uses the 5-trit path; single/dual installer routing is tested, no P106 run yet; the dense CPU+GPU tandem runtime is implemented (see [TANDEM-STATUS.md](TANDEM-STATUS.md)); see [P106.md](P106.md) |
| Quadro M4000 8 GB ([page](M4000.md), [rig script](OLD-CARD-RIG.md)) | Maxwell 5.2 | `maxwell` | 9B/4B/2B; 27B only if the 8 GB fit is verified | 27B, including with a P4000; plain split, `KINDI_G5=0`; unverified | plain plan engine, no TC; the mixed pair forces 2-bit weights on both cards |
| Quadro M5000 8 GB ([user report in CARDS.md](CARDS.md#quadro-m5000-8-gb-maxwell-sm52-user-report)) | Maxwell 5.2 | `maxwell` | 9B/4B/2B; 27B manual-pack work has a user report at 24K–28K (not yet a matrix row) | 27B, including with a P4000; plain split, `KINDI_G5=0`; unverified | plain plan engine, no TC; the mixed pair forces 2-bit weights on both cards; `sm_52` (pre-0.6 installers reported `sm_50`) |
| Quadro P4000 8 GB ([page](P4000.md), [rig script](OLD-CARD-RIG.md)) | Pascal 6.1 | `pascal8` | 27B/9B/4B/2B | 27B alone or with a P106/M4000; plain split; unverified | plain plan engine, no TC; the dp4a kernels exist but `pascal8` does not enable `KINDI_TC=1` |
| Quadro RTX 4000 8 GB | Turing 7.5 | `turing` | 27B/9B/4B/2B | 27B alone or with a 4060 Ti on the plain split (no TC); unverified | Turing tensor-core backend (`KINDI_TC=1`); CUDA 10.2 supports sm_75 |
| RTX 4060 Ti 8 GB | Ada 8.9 | `tc` | 27B/9B/4B/2B; tc plan verify: 2B 4/4, 4B 3 exact + 1 tie (FD fallback), [9B 4/4 (HP)](benchmarks/2026-11-20-i7-8086k-rtx4060ti-9b-default-vs-tc/RESULTS.md), 27B pass (3 exact + 1 tie; 4B/9B plain 4/4) | 27B with another sm_80+ card via `tc2`; 27B with an RTX 4000 via plain split; no mixed run | `tc` profile, 24,576-token default; PTX patch; 27B also benchmarks and serves at 24,576 tokens; the 9B tc pass now exists with HP, but note the 4B's FD fallback before a full support claim |
| RTX 5060 Ti 16 GB | Blackwell (confirm the driver’s exact CC; table says 10.0/12.8) | `tc` | 27B; 33B if the 16 GB fit is verified | 27B and 33B | `tc2`; Blackwell-capable toolkit or verified PTX JIT; 16 GB memory profile |

Notes:

- **RTX 4060 Ti tc verify (2026-11-11 one-pass matrix):** with `KINDI_TC=1 KINDI_TP=1 KINDI_FD=1 KINDI_ATT_TC=1
  KINDI_TC_TMAX=4 KINDI_SPEC=0`, the 2B is 4/4 token-exact at 370.2 tokens/s; the 4B is 3 exact + 1 tie (FD fallback)
  (prompts 2 and 3); the 9B is 4/4 token-exact with `KINDI_TC_HP=1` at 122.7 tokens/s (with the default activations one prompt flips at token 36, so `make_engine` selects HP for HB-4096 packs since 2026-11-14 - no flag needed; the tc kernels have dispatched the <8> fold instantiations since the 27B work); the 27B passes with 3 exact
  prompts and 1 llama.cpp tie at token 14 (gap 0.0064), 38.9 tokens/s in the one-pass matrix. The 27B tc plan used T=1..4,
  724 nodes per decode token and left 1,128 MiB free after the build. The plain 4B/9B paths are
  4/4 at 114.9/72.5 tokens/s. The 4B tc pass is conditional on the FD fallback; the 9B tc pass needs the high-precision activations, which an HB-4096 pack now gets automatically. The 27B has the 24K
  benchmark and server/cache result below; its 1,024-token verify remains the token-exact reference.
  A three-run repeat measured 38.2/38.1/36.7 tokens/s (median 38.1; range 1.5, 4.1%), all
  with the same 3 exact + 1 tie; the older 40.5 rerun was not reproduced.
- **33B needs about 15.5 GB of weights plus K/V and per-card overhead.** Two 8 GB cards (16 GB total)
  are not enough for the current Nanbeige estimator; a single 16 GB card is marginal and must be measured;
  two 16 GB cards are the safe dual target.
- **27B works on an 8 GB card today** (GTX 1080 is the existing proof, and the 4060 Ti 8 GB tc verify
  now passes). On the 4060 Ti the same tc profile also ran a 24,576-token `kindi bench` (33.9 tokens/s
  at 24,000; 40.5 read; 351 MiB free) and a three-process server/cache cycle (867-token opening saved
  and restored, 867/888 cached, bit-exact replies). The margin is thin (350-398 MiB free), so this is
  not a long-soak or concurrency claim.
- **No tensor-core path on Turing (RTX 4000), Pascal (P4000/P106) or Maxwell (M4000).** They use the plain
  or plan engine. The 4060 Ti and 5060 Ti are the two tensor-core cards in this table. Pascal sm_61 also has
  the bit-identical dp4a kernels in `tcp.cu`, but the installer's `pascal8` profile leaves `KINDI_TC` off.
- **GT 1030 is not “unusable” for Kindi’s 2B**: the 2 GB K420 is the existing 2B proof point. The 2 GB
  card is a legitimate 2B target with a small context; 4B must be measured, and 9B/27B are out of scope.
  The generic LLM table’s “unusable” judgement is not the Kindi contract.

## Work packages

### P0 — make the installer classify and pair correctly

**Status 2026-11-11:** items 1-5 are implemented and covered by `tests/test_installer_cards.py` (19 cases:
4060 Ti 8 GB and 5060 Ti 16 GB are `tc`; 2×P106, 2×RTX 4000, 2×4060 Ti, P106+P4000, M4000+P4000 and
RTX 4000+4060 Ti pair; 2×GT 1030, 2 GB mixes and Kepler+Maxwell do not; `tc2`, `k1200x2` and the
Maxwell/Pascal `KINDI_G5=0` branch are checked). The 27B single-card path now passes verify and has a 24K
server record, but the 4B/9B tc paths and the dual profile still have no passing GPU record, so this stays a
partial result, not a full support claim. Item 4 is satisfied by the existing model lists: the tc branch keeps `27b nemotron 9b 4b 2b`, and
the 2×8 GB pair offers 27B, not 33B.

1. In `card_class()`, separate **compute capability** from **memory profile**:
   - `tc`: CC >= 8.0 (4060 Ti 8 GB included), with a memory sub-profile for 8 GB and 16 GB.
   - `pascal8`: CC 6.1–7.9 at 7,500 MiB or more (smaller cards stay `maxwell`).
   - `p100`: the existing sm_60 exception.
   - `maxwell`: CC 5.0–6.0.
   - `kepler`: below 5.0.
   The 9,500 MiB test must not decide whether tensor cores exist.
2. In `pair_ok()`, allow any two cards from maxwell, pascal8, turing, tc or p100 (at least 4 GB each),
   including sm_61, sm_75, sm_80, sm_86, sm_89 and Blackwell, and mixed generations. Keep Kepler single-card;
   exclude 2 GB and unsupported cards. Use `tc2` only when both are sm_80+; otherwise use the plain split and
   force `KINDI_G5=0` when one card lacks the 5-trit path. Keep a total-memory check for 27B and 33B.
3. Add a `tc2` profile in `profile_of()` for two CC >= 8.0 cards: `KINDI_CARDS=2`, `KINDI_TC=1`, context
   fitted to the smaller card, and a memory reserve that leaves room for the exchange. Keep speculative
   decoding off until the two-card verify test passes; add it in P1.
4. Update `card_models()` only from measured results: add 27B for dual P106/P4000/RTX 4000/4060 Ti, and
   do not offer 33B on a 2×8 GB pair.
5. Add installer routing tests with a fake `nvidia-smi` (the existing GRUB fixture is a good pattern):
   4060 Ti 8 GB → `tc`, 5060 Ti 16 GB → `tc`, 2×P106 → dual, 2×4060 Ti → dual, P106+P4000 → dual,
   M4000+P4000 → dual with `KINDI_G5=0`, 2×GT 1030 and Kepler+Maxwell → no pair.

### P1 — make the Ada/Blackwell path explicit

6. Add a CUDA 12.x / current-CuPy image for sm_80+ cards, while keeping the CUDA 10.2/CuPy 9.6 image for
   Kepler and other legacy cards. The 10.2 PTX patch in `tc.py` can stay as the compatibility path, but it
   must not be the only path for a new 5060 Ti.
7. [~] Test native sm_89 and sm_120 compilation against the same verify prompts. Confirm whether the current
   `tc.py` `ptx_target()` (sm_80 for everything after sm_86) works on Blackwell, or whether a native
   toolkit target is required. The 4060 Ti (sm_89) tc plan is 4/4 on the 2B but 2/4 on the 4B, and the
   9B is 4/4 with `KINDI_TC_HP=1` (automatic for HB-4096 packs); the 27B passes (3 exact + 1 tie) at 1,024 tokens; sm_120 remains untested.
8. Add the two-card `tc2` verify: 27B on 2×8 GB Ada, 27B/33B on 2×16 GB Blackwell, exact output and no
   exchange race. Only then turn on two-card spec.

### P2 — memory and context profiles

9. Measure the fitted context on 2 GB, 6 GB, 8 GB, 12 GB and 16 GB cards; set the installer defaults from
   the measurement, not from the card’s marketing name.
10. Add the 4B-on-2 GB result separately from the 2B result. If it is not stable, remove 4B from the GT 1030
    profile.
11. Update `docs/CARDS.md`, `docs/CONFIGURATION.md` and the support matrix with the measured settings.

### P3 — validation and performance

12. Run single and dual verify/bench for every row that is advertised. Record the commit, driver, CUDA,
    context and tokens/s; add the result to the existing benchmark tables.
13. Keep the runnable cards in the regression set: 4060 Ti, 5060 Ti, RTX 4000, P4000, P106-100,
    M4000 and GT 1030 must not lose their current paths. K420, K1200, K6000, GTX 1080, P100 and
    RTX 3080 are on no rig (2026-11-27 inventory), so their historical results stand as history
    and any gate naming them as run hardware is hardware-blocked, not dropped by code.

## Acceptance matrix

| setup | 2B | 4B | 9B | 27B | 33B |
|---|---:|---:|---:|---:|---:|
| GT 1030 2 GB | single | measure | no | no | no |
| P106-100 6 GB | single | single | single | 2×P106 only | no |
| M4000 8 GB | single | single | single | single or 2× | no |
| M5000 8 GB | single | single | single | single or 2× | no |
| P4000 8 GB | single | single | single | single or 2× | no |
| RTX 4000 8 GB | single | single | single | single or 2× | no |
| 4060 Ti 8 GB | single | single | single | single (tc; 24K + server/cache) | no (2× = 16 GB) |
| 5060 Ti 16 GB | single | single | single | single or 2× | single if fit, 2× preferred |

A checked cell requires an installer option, a passing verify and a measured row in the docs. Empty cells
are not promises. The RTX 4060 Ti's tc results above are 2B 4/4, 4B 2/4, 9B 4/4 with `KINDI_TC_HP=1` and 27B pass
(3 exact + 1 tie); the plain 4B/9B paths are 4/4, so its 4B/9B cells are not tc-checked. The 27B cell is
covered by the fixed 1,024-token verify and by the 24,576-token benchmark/server/cache cycle; it still does not cover a long soak or two cards.

## Open decisions

- Is the 5060 Ti’s actual compute capability `10.0` or `12.0` on the target driver? Use `nvidia-smi
  --query-gpu=compute_cap` and record it; do not infer it from the marketing table.
- Does the current CUDA 10.2 PTX patch reach sm_120 reliably, or should the 5060 Ti require the modern
  image? P1 decides; until then the 5060 Ti is not a release-supported card.
- Is 2×P106 27B fast enough to be useful through PCIe x8/x4 with no display outputs? Measure before
  advertising it. The offer and pairing are tested; the runtime is not ([P106.md](P106.md)).
- Can dense Bonsai tandem run on a P106? A dense `TandemEngine` exists on the measured host, but it has
  not been accepted on a P106; do not offer a P106 tandem configuration until the gates in
  [TANDEM-STATUS.md](TANDEM-STATUS.md) pass.
- Is 27B on a single 8 GB Ada card stable beyond a short 24K cycle? The 4060 Ti tc profile now serves
  at 24,576 tokens, but it leaves only 350-398 MiB free and has not been soaked, run concurrently or
  tested above 24K; the 1,024-token verify remains the token-exact reference.
- Is 2×4060 Ti 27B better as plain plan or TC plan? Start with TC on and spec off; add spec only after the
  two-card verify.

## Intel Arc A770 (planned; separate backend)

Intel Arc is not an NVIDIA `card_class` and cannot be added to `card_class()`/`profile_of()` as another
NVIDIA profile. It needs a separate SYCL/oneAPI backend, a different container and its own device
selection. The target is one or two Arc A770 16 GB cards, with CPU+Arc layer-split tandem as a later
phase. The goal, code audit, acceptance matrix and milestones are in [INTEL-ARC.md](INTEL-ARC.md).

Status: **M0 done; the OpenCL engine, the dense 27B server path and the Bonsai 2 2B M3/M4 gates are
measured on the A770.** `KINDI_DEVICE=intel` builds `ArcEngine`; both 27B server/cache tests pass on
the card (2 passed in 151.99 s), and the 2B passes `kindi verify` 4/4 (40/40 tokens each) plus the
server/cache/HTTP tests (3 passed in 16.46-21.14 s) with identical non-stream/stream replies and a 10-token
cache hit. The installer, the Linux target and the two-card/tandem gates are still open. There is no
installer option and no support claim. `docs/CARDS.md` carries the measured A770 section; do not
present it as installer-supported or as a support claim.

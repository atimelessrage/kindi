# A2: sustained 27B decode on the A770 + the steady-state convention (2026-11-27)

One 96-token greedy run (primes prompt), default flags, with per-step times and a
parallel 1 Hz `typeperf` capture of every `\GPU Engine(*)\Utilization Percentage`
counter. Purpose: separate warmup transient from steady state, bound thermal/boost
drift, and find out what this host can and cannot report about clocks and power.

| | |
|---|---|
| host | i7-8086K, 32 GiB RAM, Windows |
| device | Intel(R) Arc(TM) A770 Graphics, 512 CU, 15932 MiB, driver 32.0.101.9175 |
| pack | `bonsai-2.5-27b`, 64 layers, default flags (`GATES=1 DELTA=1 ATTN=0 ARGMAX=1`) |
| files | `run-steady.json` (96 steps), `gpu-util.csv` (97 one-second samples, raw) |

## What the run shows

96 steps, ok, same token prefix as every 16-token page (first 16 identical):

- mean **591.66** ms/step, median all 591.7, median steps[10:] 592.9, min/max 575.4/609.0
- first 5 steps 575-585 (fastest of the run): **no warmup penalty** -- the load and
  the prefill already fault everything in, so step 1 needs no discount
- linear slope **+0.169 ms per step index (+16.2 ms over the run, +2.7%)**; medians
  steps[10:40] 589.0 vs steps[60:] 594.8 (+5.8 ms)
- the drift is structural as much as thermal: `n` grows 17 -> 112 over the run, so
  the host-side attention (ATTN=0 default) and the K10 path both do more work per
  step; a same-`n` comparison would be needed to isolate clocks

## What the counters show

Nothing usable: every decode-process engine column reads 0.0 for the whole run (only
System(pid_4) Copy/Compute flicker, 6.8/0.1 summed). Either the driver does not
attribute OpenCL queue time to these counters, or 1 Hz sampling misses the bursty
~60%-duty pattern entirely. Per-engine utilization is **not** a signal on this host.

## What this host cannot report

- **No clocks:** `clinfo`, `xpu-smi` and `intel-smi` are not installed; OpenCL has no
  current-frequency query; `kindi intel-info` reports the static device triple only.
- **No power:** no CLI exposes board watts on Windows Arc (Arc Control is GUI-only).
- **No ReBAR from the shell:** `intel-info` already records this gap (`lspci`/GPU-Z only).

So "sustained clock/power" on this host reduces to what the steps say: the drift
slope above is the whole thermal/boost story, and it is small (+2.7% over a minute).

## The steady-state convention for Arc numbers (set by this page)

1. Quote the **median of steps 10+** (or the full-run median when the run has < 32
   steps), plus the min/max range -- never a single best step.
2. Keep the comparison fixed: same prompt, same token count, same flags, same driver;
   a 16-token page and a 96-token run are comparable only through their step-10+
   medians, because per-step cost grows with `n`.
3. Report the **drift slope** (linear fit over the run) with every run longer than 32
   steps; above +5% over the run, stop quoting and investigate cooling/boost first.
4. No warmup cut is needed (step 1 is not slow here); if a future kernel changes that,
   the first-slowest run re-opens this rule.
5. Every Arc number carries: driver version, pack, flags, prompt+tokens, and
   "power: not measured (no Windows Arc CLI); steady state judged by step drift".
6. Per-engine `typeperf` sampling is dropped -- it measures nothing on this path.

The 16-token standing number (583.310) is consistent with this run's band; it stays,
now with the convention behind it: step-10+ medians, drift-checked.

## Commands

    typeperf "\GPU Engine(*)\Utilization Percentage" -si 1 -o gpu-util.csv
    python -m kindi intel-run --pack ~/.kindi/packs/bonsai-2.5-27b --device-name Arc --prompt "The first sixteen prime numbers are 2, 3, 5," --tokens 96 --json > run-steady.json

(`pack.dir` in the JSON is sanitized to `~/` before staging.)

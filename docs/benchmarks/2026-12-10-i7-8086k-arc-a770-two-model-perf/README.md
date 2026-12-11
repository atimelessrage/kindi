# Bonsai 2.5 27B and Qwen4-35B-A3B on one Arc A770: 17.69 and 4.53 tok/s

**Result (2026-12-10):** on the installed Intel Arc A770, the Bonsai 2.5 27B resident path
(the 4-trit `bonsai-2.5-27b` pack) decodes at **17.69 tok/s** (56.5 ms/token) at ctx 2,048,
and a 4,096-token prompt prefills in **319.34 s**.  The same pack, at 2,100 tokens, measures
**1,277.5 -> 77.6 ms/token** after position 2,048 when the attention cap moves from 2,048 to
4,096 (**16.45x**), and its 2,100-token prefill falls 200.25 -> 139.53 s.

The Qwen4-35B-A3B native path (C host, routed experts and output head on the card) decodes at
**4.53 tok/s** on the same card.  The external llama.cpp b13065 Vulkan path with the 1.5625 bpw
IQ1_S file measures **49.34 ± 0.05 tok/s** generation.  The external IQ4_NL path with 12 expert layers on the CPU measured **9.82** and **8.36 tok/s** on
2026-12-10.  A controlled re-run on 2026-12-11 points to host-memory pressure: the mapped
expert pages are evicted, and `-lm mmap+mlock` restores **27.69 tok/s** (see below).

## Hardware and models

| Part | Value |
|---|---|
| CPU | Intel Core i7-8086K (6 cores / 12 threads) |
| Host RAM | 32 GB |
| Card | Intel Arc A770 16 GB, driver `32.0.101.9175`, OpenCL C 1.2 |
| Runtime | Windows, Python 3.13.6, NumPy 2.5.1 |
| Bonsai pack | `~/.kindi/packs/bonsai-2.5-27b`, 4-trit, 64 layers, D 5120, FFN 17408 |
| Qwen4 file | `T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + shard 2, 40 main layers |
| External runtime | llama.cpp b13065 (`5bc3f57a4`), Windows x64 Vulkan build |

The 27B rows below use the 4-trit pack, which is the control.  The 5-trit pack is not in
`~/.kindi/packs`; it is rebuilt on 2026-12-11 at `T:/kindi-packs/bonsai-2.5-27b-trit5` and
measures **20.10 tok/s** and **291.28 s** for 4,096 tokens, with the same ids
([page](../2026-12-11-i7-8086k-arc-a770-27b-5trit/README.md)).

## Bonsai 2.5 27B

### Short context: 17.69 tok/s

Three runs of `intel-run --resident`, 8 greedy tokens at ctx 2,048, prompt
`The capital of France is`:

| Run | Decode tok/s | ms/token (1000/decode) | First step | TTFT | Tokens |
|---|---:|---:|---:|---:|---|
| r1 | 17.66 | 56.6 | 56.592 ms | 0.335 s | `[11751, 13, 248046]` |
| r2 | 17.69 | 56.5 | 56.413 ms | 0.335 s | same |
| r3 | 17.75 | 56.3 | 56.310 ms | 0.334 s | same |
| **median** | **17.69** | **56.5** | **56.4 ms** | **0.335 s** | ` Paris.<|im_end|>` |

All three runs used 645 enqueues per step and stopped on EOS (`248046`).  This matches the
recorded 4-trit row (17.63 tok/s, 56.77 ms) within run noise, so the 4,096 cap costs nothing
at short context.

### 2,100 tokens: 1,277.5 -> 77.6 ms/token

One paired probe per arm, same pack, same ids (`[128, 2562, 2027, 31823]` repeated), ctx 4,096,
argmax on (the default).  The cap is patched in the probe: 2,048 is the old value, 4,096 the
new one.

| Arm | Fast bucket (0-2,047) | Post-2,048 bucket | 2,100-token prefill | Last step |
|---|---:|---:|---:|---:|
| cap 2,048 (old) | 66.079 ms/token | **1,277.504 ms/token** (52 tokens, 66.423 s) | 200.253 s | 1.294 s |
| cap 4,096 (new) | 66.220 ms/token | **77.633 ms/token** (52 tokens, 4.042 s) | 139.527 s | 0.080 s |
| change | +0.2% (noise) | **16.45x faster** | **1.44x shorter** | 16.2x |

The 27B fallback costs **2.7x** the 2B one (467 ms/token) per token.  This page does not split
that difference between the 24 heads, the 64 layers and the wider rows; the work-group kernel
keeps one work-group per head and the same j-ascending arithmetic in both packs.

### 4,096 tokens: 319.34 s prefill

One probe at ctx 8,192, 4,096 ids, argmax on: **prefill 319.344 s** (4,095 steps), fast bucket
66.505 ms/token, post-2,048 bucket **89.153 ms/token**, last step 0.102 s.  The slow bucket is
higher than at 2,100 (77.6) because each step scans 2,048 more keys.  Before the cap, the same
52-token stretch at 2,100 cost 1.3 s/token, so an unchanged 4K run would have spent **at least
43 minutes** in the fallback; this page does not claim a measured before number for 4K.

## Qwen4-35B-A3B

### Native Kindi path: 4.53 tok/s

`tools/qwen4_arc_c_host.py`, one read per expert phase and the output head on the card, 6 host
threads, 5-id prompt, 8 greedy tokens, one warm-up then three runs:

| Run | Decode tok/s | End-to-end tok/s | Prompt | Ids |
|---|---:|---:|---:|---|
| r1 | 4.240 | 3.776 | 0.463 s | `[11751, 13, 561, 6511, 314, 17163, 369, 23327]` |
| r2 | 4.529 | 3.901 | 0.500 s | same |
| r3 | 4.687 | 4.054 | 0.476 s | same |
| **median** | **4.53** | **3.90** | **0.476 s** | same |

**2K prompt (2026-12-11):** with the default host head, the same path reads 2,048 tokens at
**4.93 prompt tok/s** (415.42 s) and decodes 8 tokens at **1.06 tok/s**
([page](../2026-12-11-i7-8086k-arc-a770-qwen4-native-2k/README.md)); the head-on 5-id row above
is 4.53 tok/s.

The hot set held 1,528 experts (2.53 GiB on 10 GiB budget), 0 evictions; the Q6_K head
(248,320 x 2,048) measured 10.2 ms per call.  The four runs' phase counters sum to 1.966 s:
experts 1.192 s, GDN 0.373 s, mixers 0.141 s, attention 0.104 s, head 0.074 s.  The expert
callback is **60.6%** of that profile.

### External llama.cpp Vulkan: 49.34 tok/s (IQ1_S)

The 1.5625 bpw `UD-IQ1_S` file, all 40 main layers' experts on the card, PLE on the host
(`-ncmoe 0 -ot per_layer_token_embd=CPU`), 64-token generation, three repetitions:
**49.34 ± 0.05 tok/s**.  Recorded 2026-12-09 value: 50.34 ± 0.12.

### External IQ4_NL: the 8-10 rows track host-memory pressure

The same 30.82 GiB IQ4_NL file with 12 expert layers on the CPU (`-ncmoe 12`) measured
**9.82 ± 3.57** and then **8.36 ± 2.77 tok/s** on 2026-12-10, against the recorded 25.43 and
26.18 tok/s from 2026-12-08.  The card and build were not the cause.  On 2026-12-11 the same
command reaches the recorded rate again as soon as the mapped expert pages stay in host
memory:

| Test (2026-12-11) | Host state | Samples (tok/s) | Mean |
|---|---|---:|---:|
| `-lm mmap`, 3 runs, first process after a gap | 21.6 GB free | mean ± sd: 11.96 ± 4.89 (not kept) | **11.96** |
| `-lm mmap`, 5 runs | 21.6 GB free | 25.33 / 27.15 / 27.23 / 21.28 / 21.14 | **24.43** |
| `-lm mmap`, 10 runs | 21.6 GB free | 25.25 / 27.04 / 27.34 / 27.88 / 27.78 / 24.80 / 25.02 / 26.12 / 26.63 / 26.43 | **26.43** |
| `-lm mmap+mlock`, 5 runs | 21.6 GB free | 26.80 / 27.61 / 27.81 / 28.12 / 28.10 | **27.69** |
| `-lm mmap`, 3 runs, 8 GB held | 13.4 GB free | 6.27 / 13.52 / 15.29 | **11.70** |
| `-lm mmap`, 3 runs, 14 GB held | 7.1 GB free | load failed: `ErrorOutOfDeviceMemory` | - |

The 11.96 row is the first process after a long gap, with the same 21.6 GB free; the next two
processes on the same command were fast.  Free RAM alone is therefore not a threshold, but the
controls below show it is the variable that moves the rate.  The 8 GB hold in a Python process
takes free host RAM from 21.6 to 13.4 GB: the model still loads, but the first 64-token run
measures **6.27 tok/s** and the run climbs to **15.29** as pages warm: **11.70** mean, inside
the observed 8-12 slow range.  A 14 GB hold (7.1 GB free) makes the load fail on a
**1,071,681,280-byte Vulkan allocation** (`vk::Device::allocateMemory:
ErrorOutOfDeviceMemory`).  The card and build are not the cause.

Why: the 30.8 GiB file maps **15.9 GiB of host tensors** (10,986.57 MiB for the 12 CPU expert
layers plus 5.14 GiB of other buffers) and copies **14,740.29 MiB** to the A770.  With plain
`mmap` the OS may evict those expert pages under pressure; the routed experts are then likely
read back from the SATA SSD instead of RAM.  No disk counter or memory-type log was taken, so
this read path is inferred, not traced.  `mmap+mlock` pins the mapped pages: 26.80-28.10 tok/s,
no warm-up, and above the recorded 25-26.  The card, driver and build are unchanged.

**What to do:** use `-lm mmap+mlock` for this file when about 16 GB of host RAM is free.
Plain `mmap` is fine only when the pages stay resident; expect a slow first run after another
large model has used the RAM.

## Commands

```text
python -m kindi intel-run --resident --pack ~/.kindi/packs/bonsai-2.5-27b \
  --prompt "The capital of France is" --tokens 8 --ctx 2048 --device-name Arc --json

python tools/qwen4_arc_c_host.py \
  --model "T:/qwen4-models/Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf" \
  --ids 760,6511,314,9338,369 --n-new 8 --runs 3 --warmup 1 --batch on --head on --json

"T:/qwen4-models/llama-b13065/llama-bench.exe" -m <IQ1_S shard 1> -dev Vulkan0 -ngl 99 \
  -ncmoe 0 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -p 0 -n 64 -r 3 -t 1 --poll 75

"T:/qwen4-models/llama-b13065/llama-bench.exe" -m <IQ4_NL shard 1> -dev Vulkan0 -ngl 99 \
  -ncmoe 12 -ot per_layer_token_embd=CPU -lm mmap -lzm on -fa on -p 0 -n 64 -r 3

# stable host pages for the 30.8 GiB file (needs about 16 GB free RAM)
"T:/qwen4-models/llama-b13065/llama-bench.exe" -m <IQ4_NL shard 1> -dev Vulkan0 -ngl 99 \
  -ncmoe 12 -ot per_layer_token_embd=CPU -lm mmap+mlock -lzm on -fa on -p 0 -n 64 -r 5
```

The 27B bucket probes are temporary scripts (not tracked): they build `ArcStep(pack, ctx,
device_name="Arc", resident=True)`, feed ids with `head=False`, then one `head=True` step.
The 2,100 pair patches `kindi.intel_step.ATTN_WG_MAX` before construction.

## What this shows and does not show

- **Shows:** both models run on one A770 through Kindi; the 27B decodes at 17.69 tok/s at
  short context and prefills 4,096 tokens in 319.34 s; the 4,096 cap removes the 27B's
  1.28 s/token fallback (16.45x on the post-2,048 bucket); Qwen4's native path is 4.53 tok/s
  and the external IQ1_S path is 49.34 tok/s.  The recreated 5-trit pack reaches **20.10**
  tok/s and **291.28 s** with the same ids.
- **Does not show:** a 27B server or long-reply rate, a Qwen4 4K/8K prompt, Qwen4 token-exact
  agreement beyond five ids, a quality claim, or a measured 4K **before** time for the 27B.
  The IQ4_NL drop is consistent with host-memory pressure: 8-12 tok/s with free RAM at 13 GB,
  24-28 with 21 GB free or `mmap+mlock`, and a load failure at 7 GB free; the read path was
  not traced, and the 11.96 run kept no per-sample data.  One host, one driver, one prompt.
- The 27B rows here use the 4-trit pack; the recreated 5-trit pack is measured on the
  2026-12-11 page (20.10 tok/s, 291.28 s, same ids).

## Raw evidence

- [`27b-short-r1.json`](27b-short-r1.json) ... [`r3`](27b-short-r3.json): the three 2K decode runs.
- [`27b-2100-cap2048.json`](27b-2100-cap2048.json), [`27b-2100-cap4096.json`](27b-2100-cap4096.json):
  the paired 2,100-token bucket probes.
- [`27b-4k.json`](27b-4k.json): the 4,096-token probe at ctx 8,192.
- [`qwen4-native.json`](qwen4-native.json): the three native C host runs and their counters.
- [`qwen4-vulkan-iq1s.txt`](qwen4-vulkan-iq1s.txt): the IQ1_S `llama-bench` output.
- [`qwen4-vulkan-iq4nl.txt`](qwen4-vulkan-iq4nl.txt), [`qwen4-vulkan-iq4nl-2.txt`](qwen4-vulkan-iq4nl-2.txt):
  the two low IQ4_NL rows.
- [`qwen4-vulkan-iq4nl-rerun.log`](qwen4-vulkan-iq4nl-rerun.log): the 2026-12-11 verbose rerun
  (load sizes, 11.96 ± 4.89 row).
- [`iq4nl-r5.json`](iq4nl-r5.json), [`iq4nl-r10.json`](iq4nl-r10.json): unlocked samples.
- [`iq4nl-mlock.json`](iq4nl-mlock.json): the `mmap+mlock` samples.
- [`iq4nl-ramhold8.json`](iq4nl-ramhold8.json), [`iq4nl-ramhold14.err`](iq4nl-ramhold14.err):
  the two memory-pressure controls.

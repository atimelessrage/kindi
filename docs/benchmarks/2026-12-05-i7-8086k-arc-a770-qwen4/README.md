# Qwen4-35B-A3B (Unsloth 2-part IQ4_NL) on the Arc A770: reference experts

Date: 2026-12-05. Host: i7-8086K, 32 GB RAM, Windows, Python 3.13.6, `torch 2.15.0+cpu`,
Intel Arc A770 16 GB (driver 32.0.101.9175). This is a **reference forward**, not a
serving-engine measurement: there is no server, prompt cache, batched prefill or tok/s
claim here.

## File

`Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf` + `...-00002-of-00002.gguf`
(Unsloth, 30.83 GiB). The file has 41 blocks and `qwen4exp.nextn_predict_layers=1`, so
`blk.40` is the MTP head's block and the model is the first 40 blocks. The per-layer
embedding table is in shard 2 (10.73 GiB); the main-layer routed experts are 17.00 GiB
and use Q4_K, IQ4_XS and Q5_K, and the MTP block adds 0.55 GiB. The dense path is 2.54 GiB,
not 2.57 GiB (the earlier figure included the MTP block). The dense path is 2.57 GiB of Q8_0/Q4_K and is decoded to fp32 by the
reference.

## What ran where

- Host, `kindi.qwen4exp_ref` (fp32): embeddings, Gated DeltaNet / sparse attention, the
  dense matrices, the shared expert, routing and sampling.
- A770, `kindi.qwen4exp_arc.ArcExperts`: every routed expert's gate/up/down in its GGUF
  blocks, through the new Q4_K and IQ4_XS dequantizing GEMVs next to the existing Q5_K
  kernel. Routed sums combine in slot order and are added to the reference's shared-expert
  output. The hot set is an LRU over whole experts; a cold expert is uploaded before use.

The CPU engine and the reference both take `main_layer_count` from
`kindi/qwen4exp_meta.py` (41 - 1 = 40); the official 40-block Q4_K_M file is unchanged.

## Command and result

```bash
KINDI_ROWS_PREFETCH=0 python tools/qwen4_arc_reference.py \
  --model .../Qwen4-35B-A3B-UD-IQ4_NL-00001-of-00002.gguf \
  --device Arc --hot-gb 10 --prompt "The capital of France is" --n-new 2 --json
```

- prompt ids: `[760, 6511, 314, 9338, 369]`
- generated ids: `[11751, 13]`
- decoded: `" Paris."` (a capital-of-France answer, not a token-exactness gate)
- model load (mmap + metadata): **6.38 s**
- prompt (5 tokens, fp32 host dense + 40 layers of Arc experts): **91.243 s**
- one decode step: **2.393 s**
- expert hot set: **1,093 experts / 1,953,234,944 bytes**, **231 hits**, **1,093 misses**,
  **3,279 uploads**, **0 evictions**, 10 GB (9.31 GiB) ceiling
- layers: 40 (MTP block excluded)
- a second run after the code's default became 10 GiB: load 6.546 s, prompt 60.096 s,
  decode 3.031 s, the same ids `[11751, 13]`, and valid JSON on stdout (the hot-set log
  goes to stderr)

The 10 GB hot set held every selected expert after this short prompt (no eviction); the
whole main-layer expert set is 17.0 GiB, so a longer run streams cold experts and evicts
the least recently used one. (The code's default is now 10 GiB; this run used the earlier
10 GB budget, and 1.95 GB was resident.) The 91 s prompt is dominated by the host fp32 dense path and is not a
device-speed claim.

## Checks

- `tests/test_intel_q4k.py`, `tests/test_intel_iq4xs.py`, `tests/test_qwen4exp_arc.py`,
  `tests/test_qwen4exp_layers.py`, and the Qwen4 `intel-support` row: **49 passed /
  2 skipped** (51 collected) on this host, including the device kernels against
  `kindi.qwen4exp_quant.decode`, the synthetic expert combinations and Q6_K dispatch. The
  two real-file tests pass with `KINDI_QWEN4_TEST_FILE` set; under the torch venv all six
  layer tests passed, including `Model.L == 40` on the actual shard.
- `kindi convert ... --out ...` recognized the file (2 shards) and wrote
  `kindi_pack.json`: 21,581,766,752 + 11,520,258,240 bytes, `qwen4-35b-a3b`.
- `kindi intel-support ... --device-name Arc` reports 40 main layers + 1 MTP block,
  17.00 GiB main experts (+0.55 GiB MTP), 10.73 GiB PLE, 2.54 GiB dense, and the command
  above.

## Limits

- Not a `kindi serve` path: no OpenAI API, KV-cached server, prefill batching, speculative
  decode or architecture gate for Qwen4 on Arc.
- No token-exact comparison with llama.cpp on this file is claimed. The output is a
  plausibility check, not a golden gate.
- The 16 GB card cannot hold the 30.8 GiB file; only the expert hot set is resident.
- The reference's dense matrices are fp32 on the host, so host RAM and speed are the
  current limits (32 GB here, 10.73 GiB PLE + about 9.7 GiB fp32 dense at peak).
- The MTP block (`blk.40`) is identified and skipped; it is not run.

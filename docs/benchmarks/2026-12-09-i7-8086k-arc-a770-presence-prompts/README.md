# Presence 1.5 prompt sweep on the Arc A770 (2026-12-09)

The 2026-12-08 served A/B found that `presence_penalty=1.5` changed the forest
prompt at token 3, while a repeat-the-sentence and a count-to-100 prompt kept
the same 96 ids. This page measures how often that happens on a small prompt
set.

Ten prompts ran with three seeds each. Each prompt/seed pair sent the same body
twice: `presence_penalty=0.0` and `1.5`. The publisher profile supplied
`temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0.0` and
`repeat_penalty=1.0`. Only the presence field changed.

## Result

| prompt | completion tokens | changed seed pairs | first differing token |
|---|---:|---:|---|
| forest | 96 | **3/3** | 3, 4, 5 |
| repeat | 96 | 0/3 | - |
| count | 96 | 0/3 | - |
| words | 96 | **2/3** | 44, 92 |
| capital | 7 | 0/3 | - |
| code | 17 | 0/3 | - |
| math | 96 | **3/3** | 16, 22, 19 |
| recipe | 96 | **3/3** | 13, 4, 13 |
| story | 96 | **3/3** | 8, 26, 11 |
| translate | 7-8 | 0/3 | - |

Overall, **14 of 30 prompt/seed pairs changed at least one id (46.7%; approximate
95% Wilson interval 30.2-63.9%)**, and **5 of 10 prompts changed at least once
(50.0%; prompt-level Wilson 23.7-76.3%)**. The other 16 pairs had identical ids.
All 14 changed pairs also changed the reply text; the 16 identical pairs had
identical text. The pair-level interval is approximate because the three seeds
share each prompt and are not fully independent.

The completion length matters for the denominator. All 21 pairs that ran to the
96-token cap in both arms changed **14 times (66.7%; 45.4-82.8%)**. This is a
conditional post-hoc rate: it answers what happens when both arms have the same
96-token exposure, while **14/30 remains the primary set-level estimate**. All 9
pairs where either arm stopped early changed **0 times (0-29.9%)**; three of
those prompts are short factual or code replies (capital 7 tokens, code 17,
translate 7-8). Length is not the only factor: repeat and count both ran to 96
tokens and stayed identical in all three seeds.

The first difference is at token **3-92** (median **13**). A changed pair differs
in **2-91 tokens** (median **75**). By first-difference bucket: 1 pair at 0-3,
7 at 4-15, 5 at 16-47 and 1 at 48 or later.

The four prompts from the 2026-12-08 page reproduce its result at seed
`20261208`: forest first differs at 3, words at 44, and repeat and count stay
identical for all 96 ids.

## Prompts

- `forest` - Write a detailed description of a walk through a forest. Keep writing for at least 150 words; do not end with a closing sentence.
- `repeat` - Write the same sentence ten times: The quick brown fox jumps over the lazy dog.
- `count` - Count from 1 to 100 in words, separated by commas. Continue until one hundred.
- `words` - Write a long list of common English words, one per line. Start with: the, of, and, to, in, a, is, that, for, it, as, with, his, they, I,
- `capital` - What is the capital of France? Answer in one sentence.
- `code` - Write a Python function that reverses a list. Return only the code.
- `math` - What is 17 times 23? Show your work.
- `recipe` - Give a short recipe for pancakes.
- `story` - Write a short story about a lighthouse keeper.
- `translate` - Translate 'The cat sleeps on the mat.' into French.

## Method

- One A770, one Windows host, the installed base **Bonsai 2.5 27B** 4-trit pack
  (`bonsai-2.5-27b`, `trit_pack: null`, source SHA-256
  `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`), context
  2048, exact head.
- `KINDI_DEVICE=intel`, `KINDI_INTEL_DEVICE_NAME=Arc`,
  `KINDI_INTEL_SERVER_RESIDENT=1`, `KINDI_PROMPT_CACHE=0`. The real
  `kindi.server` app ran over `TestClient`, not a stub or a listening socket.
  The loaded engine reported `ArcEngine` on `Intel(R) Arc(TM) A770 Graphics`.
- Seeds `20261208`, `7` and `42`, `max_tokens=96`, thinking disabled with
  `chat_template_kwargs.enable_thinking=false`. The request did not set the
  sampler knobs; the publisher profile supplied them, and every request recorded
  `0.7 / 0.8 / 20 / 0.0`.
- Each pair used the same prompt and seed. The arm order alternated by pair. A
  repeat control reran the first pair at the end and gave the same ids in both
  arms.
- All requests returned HTTP 200. Every zero arm used the host top-k path once
  per token; every 1.5 arm used the presence path once per token. The harness
  fails if those counts, the id count, the profile values or the repeat control
  do not match.

## Limits

This is a prompt-dependence measurement, not a speed, quality or model-support
claim. The ten prompts were chosen by hand, the model is one 4-trit 27B pack,
and three seeds do not cover the sampling distribution. The overall rate is
therefore a small-sample estimate; the interval is wide. The length-matched
rate is a conditional view of prompts that run to the cap, not a replacement
for the primary 14/30 rate, and it does not make the short factual answers
wrong.

## Reproduce

```text
python tools/presence_prompt_sweep.py \
  --pack "$HOME/.kindi/packs/bonsai-2.5-27b" \
  --out docs/benchmarks/2026-12-09-i7-8086k-arc-a770-presence-prompts/sweep.json \
  --seeds 20261208,7,42 --max-tokens 96
```

The harness writes every id, first difference, differing-token count, sampler
arguments, path counts and the summary. `sweep.json` is the full evidence for
this page.

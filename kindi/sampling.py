"""Sampling with the logits left on the GPU.

Only candidate tokens are copied to the host: for top-k sampling, a single-block kernel binary-searches the largest
threshold that keeps at least k tokens (k_topk); without top-k, every token within 30 * temperature of the best
(k_band - anything further has relative probability < e^-30). The candidates then go through the usual
temperature / top-k / top-p steps on the host. The chosen token is the same as sampling from the full logits.
With a presence penalty alone, the raw top-k plus every token within the band widened by |presence| is enough;
the additive penalty then runs on that small set.  With a repeat penalty (llama.cpp's repeat_penalty over the last
repeat_last_n tokens), the full logits go to the host, because the multiplicative penalty can move the best token
and the band."""
import os

import numpy as np

try:
    import cupy as cp
except ImportError:               # the CPU engine
    cp = None

BAND_T = 30.0
CAP = 8192
SAMPLER_ORDER = os.environ.get("KINDI_SAMPLER_ORDER", "llama").lower()     # llama | hf


class Sampler(object):
    def __init__(self, eng):
        self.eng = eng
        self.gpu = cp is not None and hasattr(eng, "k") and hasattr(eng, "aout")
        if not self.gpu:                 # the CPU engine: the logits are a NumPy array
            return
        assert cp is not None
        self.ci = cp.zeros(CAP, dtype=cp.int32)
        self.cv = cp.zeros(CAP, dtype=cp.float32)
        self.cn = cp.zeros(1, dtype=cp.int32)
        self.dev = int(cp.cuda.runtime.getDevice())         # K3: the card these buffers are on

    def __call__(self, greedy_tok, temperature, top_p, top_k, rng, min_p=0.0, penalty=None, presence=None,
                 allowed=None):
        """penalty: None, or (repeat_penalty, the recent tokens). presence: None, or (presence_penalty, a bool
        mask over the vocabulary of the tokens already in the prompt and the reply). allowed: None, or an
        array of token ids only the constraint accepts (JSON grammar); constrains the pick through the full
        logits, always."""
        if allowed is not None:
            return self._constrained(allowed, temperature, top_p, top_k, rng, min_p, penalty, presence)
        pp = presence[0] if presence is not None else 0.0
        if not pp and penalty is not None and penalty[0] > 1.0 and temperature <= 0 and greedy_tok not in penalty[1]:
            return greedy_tok                # the penalty only lowers the recent tokens: the best token stays
        if penalty is not None or pp:
            return self._penalized(temperature, top_p, top_k, rng, min_p, penalty, presence)
        if temperature <= 0:
            return greedy_tok
        e = self.eng
        yl, nl, ymap = e.ylog, int(e.ylog_n), e.ylog_map
        kk = int(top_k or 0)
        if not self.gpu:
            if ymap is None and 0 < kk < nl:
                cand, z = self._host_topk(kk)
                return self._pick(cand, z, temperature, top_p, 0, rng, min_p)
            return self._pick(np.asarray(ymap[:nl]).astype(np.int64) if ymap is not None else np.arange(nl),
                              np.asarray(yl[:nl]).astype(np.float64), temperature, top_p, kk, rng, min_p)
        assert cp is not None
        with cp.cuda.Device(self.dev):                   # K3: whatever card a chunked read or a restore left current
            return self._gpu_pick(temperature, top_p, kk, rng, min_p)

    def _host_candidates(self, kk, margin, map_ids):
        """Host candidates without a full-vocabulary f64/arange copy.

        ``margin is None`` is the plain top-k path: the same ``argpartition(-z)`` selection
        and order as before, with no band.  Otherwise every raw logit within ``margin`` of
        the maximum is added before the top-k, which is the presence path's superset.  The
        finite check stays over the whole row so a NaN in an unselected tail is still a
        loud engine fault.  ``map_ids`` maps the selected positions through ``ylog_map``;
        without it the positions are the ids (the CPU engine's layout).
        """
        e = self.eng
        nl = int(e.ylog_n)
        raw = np.asarray(e.ylog[:nl])
        if not np.all(np.isfinite(raw)):
            raise EngineFault("sampling distribution: logits contain NaN or Inf")
        ymap = getattr(e, "ylog_map", None) if map_ids else None
        if ymap is None:
            ids, vals = None, raw
        else:
            ids = np.asarray(ymap[:nl]).astype(np.int64)
            ok = ids >= 0
            ids, vals = ids[ok], raw[ok]
        if not vals.size:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)
        if margin is None:
            sel = (np.argpartition(-vals, kk - 1)[:kk] if 0 < kk < vals.size
                   else np.arange(vals.size))
            return (ids[sel] if ids is not None else sel).astype(np.int64, copy=False), \
                vals[sel].astype(np.float64)
        keep = vals >= vals.max() - margin
        if 0 < kk < vals.size:
            keep[np.argpartition(-vals, kk - 1)[:kk]] = True
        pos = np.flatnonzero(keep)
        return (ids[pos] if ids is not None else pos).astype(np.int64, copy=False), \
            vals[pos].astype(np.float64)

    def _host_topk(self, kk):
        """The host top-k candidates without a full-vocabulary f64/arange copy.

        The plain host path used to build ``arange(nl)``, cast the whole logits row to
        float64 and let ``distribution`` select the top k.  The shipped profile has
        ``top_k=20``, so the full copies were pure overhead.  Keep the same
        ``argpartition(-z)`` selection and sort in ``distribution``; only the selected
        rows leave the engine.
        """
        return self._host_candidates(kk, None, False)

    def _gpu_pick(self, temperature, top_p, kk, rng, min_p):
        assert cp is not None
        e = self.eng
        yl, nl, ymap = e.ylog, int(e.ylog_n), e.ylog_map
        self.cn.fill(0)
        band = np.float32(BAND_T * temperature)
        if 0 < kk <= 1024:
            e.k.k_topk((1,), (1024,), (yl, e.aout, np.int32(nl), np.int32(kk), band, self.ci, self.cv, self.cn,
                                       np.int32(CAP)))
        else:
            e.k.k_band((32,), (256,), (yl, e.aout, np.int32(nl), band, self.ci, self.cv, self.cn, np.int32(CAP)))
        nc = int(self.cn.get()[0])
        if 0 < nc <= CAP:
            ci = self.ci[:nc]
            cand = cp.asnumpy(ymap[ci] if ymap is not None else ci).astype(np.int64)
            z = cp.asnumpy(self.cv[:nc]).astype(np.float64)
            o = np.argsort(cand)                         # atomics make the order arbitrary
            cand, z = cand[o], z[o]
        else:
            cand = cp.asnumpy(ymap[:nl]).astype(np.int64) if ymap is not None else np.arange(nl)
            z = cp.asnumpy(yl[:nl]).astype(np.float64)
            ok = cand >= 0
            cand, z = cand[ok], z[ok]
        return self._pick(cand, z, temperature, top_p, kk, rng, min_p)

    def _logits(self):
        """every candidate token and its logit, on the host"""
        e = self.eng
        yl, nl, ymap = e.ylog, int(e.ylog_n), e.ylog_map
        if self.gpu:
            assert cp is not None
            host = cp.asnumpy
        else:
            host = np.asarray
        cand = host(ymap[:nl]).astype(np.int64) if ymap is not None else np.arange(nl)
        z = host(yl[:nl]).astype(np.float64)
        ok = cand >= 0
        return cand[ok], z[ok]

    def _masked_logits(self, ids):
        """the allowed subset of the CPU engine's logits, and its token ids.

        The CPU engine leaves the whole vocabulary in ``ylog`` with no ``ylog_map``, so the
        candidate ids are ``arange(nl)``: one boolean mask over ``nl`` both selects the values and
        *is* the id list (``flatnonzero``). The generic path built that arange, cast it to int64
        and ran ``np.isin`` against the whole vocabulary for the same answer - 4.44 ms of an
        8.63 ms constrained pick in the 2026-11-24 profile.
        """
        e = self.eng
        nl = int(e.ylog_n)
        inside = ids[(ids >= 0) & (ids < nl)]
        keep = np.zeros(nl, dtype=bool)
        keep[inside] = True
        return np.flatnonzero(keep), np.asarray(e.ylog[:nl], dtype=np.float64)[keep]

    def _constrained(self, allowed, temperature, top_p, top_k, rng, min_p, penalty, presence):
        """the next token inside a constrained reply (JSON grammar): the full logits, intersected with the
        ids the grammar accepts at this state; penalties still apply inside the allowed set. An empty
        intersection is a grammar/model mismatch - a loud error, not a silent free choice."""
        ids = np.asarray(allowed, dtype=np.int64)
        unpenalised = penalty is None and (presence is None or not presence[0])
        if unpenalised and getattr(self.eng, "ylog_map", None) is None:
            cand, z = self._masked_logits(ids)
        else:
            cand, z = self._logits()
            if penalty is not None:
                z = penalize(cand, z, penalty[0], penalty[1])
            if presence is not None and presence[0]:
                z = apply_presence(cand, z, presence[0], presence[1])
            keep = np.isin(cand, ids)
            cand, z = cand[keep], z[keep]
        if cand.size == 0:
            raise ValueError("constrained sampling: no allowed token in the model's candidates")
        if temperature <= 0:
            return int(cand[int(np.argmax(z))])
        band = z >= z.max() - BAND_T * temperature
        return self._pick(cand[band], z[band], temperature, top_p, int(top_k or 0), rng, min_p)

    def _presence_candidates(self, temperature, top_k, pp):
        """The ids that can survive a presence penalty, without copying the full row to float64.

        Presence changes a seen logit by exactly ``pp`` and leaves every other logit unchanged.
        A token outside the raw top-k can enter the final ``BAND_T * temperature`` band only if
        the penalty, or the resulting drop of the maximum, moves it by at most ``|pp|``.  The
        penalty is additive in logits, so the raw top-k plus every token within
        ``BAND_T * temperature + |pp|`` of the raw maximum is a superset of the final band; the
        exact penalty is then applied to that small set and the old final-band test runs
        unchanged.  This path is for a presence penalty alone (the publisher profile);
        repeat_penalty still uses the full row because it is multiplicative.
        """
        margin = abs(float(pp)) if temperature <= 0 else BAND_T * float(temperature) + abs(float(pp))
        return self._host_candidates(int(top_k or 0), margin, True)

    def _penalized(self, temperature, top_p, top_k, rng, min_p, penalty=None, presence=None):
        if not self.gpu and penalty is None and presence is not None and presence[0]:
            cand, z = self._presence_candidates(temperature, top_k, presence[0])
        else:
            cand, z = self._logits()
            if penalty is not None:
                z = penalize(cand, z, penalty[0], penalty[1])
        if presence is not None and presence[0]:
            z = apply_presence(cand, z, presence[0], presence[1])
        if temperature <= 0:
            return int(cand[int(np.argmax(z))])
        band = z >= z.max() - BAND_T * temperature        # as k_band: the rest has probability < e^-30
        return self._pick(cand[band], z[band], temperature, top_p, int(top_k or 0), rng, min_p)

    @staticmethod
    def _pick(cand, z, temperature, top_p, kk, rng, min_p=0.0):
        idx, p = distribution(cand, z, temperature, top_p, kk, min_p)
        return int(rng.choice(idx, p=p))


class EngineFault(Exception):
    """The engine produced a state the caller cannot fix (non-finite logits).

    Deliberately not a ValueError: every generating route maps ValueError to a 400
    invalid_request_error, while NaN in the model's logits is a server fault that belongs
    on the 500 path (where _after_engine_error and any 5xx monitor can see it).
    """


def distribution(cand, z, temperature, top_p, kk, min_p=0.0):
    """the sampler's distribution over the candidates: (token ids, best first; probabilities). The one place that
    defines it - plain sampling and speculative sampling (spec._dist) both use it.
    Top-k, then top-p, then min-p, then the temperature: the order of llama.cpp's default sampler chain, where top-p
    and min-p see the probabilities at temperature 1. KINDI_SAMPLER_ORDER=hf applies the temperature first for top-p
    (the Hugging Face and vLLM order); at temperature < 1 that keeps fewer tokens and samples more greedily."""
    if not np.all(np.isfinite(np.asarray(z))):
        raise EngineFault("sampling distribution: logits contain NaN or Inf")
    k = max(1, min(kk or len(cand), len(cand)))
    sel = np.argpartition(-z, k - 1)[:k] if k < len(cand) else np.arange(len(cand))
    idx, zs = cand[sel], z[sel]
    order = np.argsort(-zs)
    idx, zs = idx[order], zs[order]
    if top_p and top_p < 1.0:
        q = zs / temperature if SAMPLER_ORDER == "hf" else zs
        q = np.exp(q - q.max())
        q /= q.sum()
        keep = (np.cumsum(q) - q) < top_p
        idx, zs = idx[keep], zs[keep]
    if min_p and min_p > 0.0:
        # min-p after top-p, on the probabilities at temperature 1 (llama.cpp's order); the best token stays
        keep = zs >= zs.max() + np.log(min_p)
        idx, zs = idx[keep], zs[keep]
    p = np.exp((zs - zs.max()) / temperature)
    p /= p.sum()
    return idx, p


def pick_from_logits(z, temperature, top_p, top_k, rng, min_p=0.0, allowed=None, band=None):
    """The next token from one position's whole logits vector (numpy), for the backend adapters.

    The reduced form of ``Sampler._penalized``: the top-k candidates (or the whole vocabulary
    when ``top_k`` is 0, or everything within ``band`` temperatures of the best when ``band`` is
    given) go through ``distribution``/``Sampler._pick``, so the adapter backends and the server
    share one definition of the sampler chain. ``allowed`` (a set of ids) masks before the
    candidates are chosen, and temperature 0 argmaxes — over the allowed ids alone when masked.
    Returns None only when the mask empties the vocabulary, which leaves the caller's greedy token.
    """
    z = np.asarray(z, dtype=np.float64)
    if not np.all(np.isfinite(z)):
        raise EngineFault("pick_from_logits: logits contain NaN or Inf")
    ids = None
    if allowed is not None:
        # Restrict to the allowed ids instead of masking the logits with -np.inf: the finite check
        # above is on the raw logits, and ``distribution`` refuses a non-finite candidate, so a
        # -inf mask used to raise on every sampled call with a mask (temperature > 0 + allowed).
        keep = np.zeros(z.size, dtype=bool)
        ids = np.fromiter((int(t) for t in allowed), dtype=np.int64, count=len(allowed))
        ids = ids[(ids >= 0) & (ids < z.size)]
        if not ids.size:
            return None
        keep[ids] = True
        ids = np.flatnonzero(keep).astype(np.int64)   # vocabulary order, like the full-vocab path
        view = z[ids]
    else:
        view = z
    if temperature <= 0:
        return int(ids[int(np.argmax(view))] if ids is not None else np.argmax(view))
    k = int(top_k or 0)
    if band is not None:
        pos = np.flatnonzero(view >= view.max() - float(band) * temperature)
    elif 0 < k < view.size:
        pos = np.argpartition(-view, k - 1)[:k]
    else:
        pos = np.arange(view.size)
    cand = ids[pos] if ids is not None else pos.astype(np.int64)
    return Sampler._pick(cand, view[pos], temperature, top_p, k, rng, min_p)


def spec_accept(dists, d, rng, qdists=None):
    """speculative sampling of one verify pass: the tokens it emits are distributed exactly as tokens sampled one by
    one from the target. dists(i) -> (ids, probs): the target (the sampler's distribution, after every transform) after
    token i of the pass; d: the drafted tokens. qdists(i) -> (ids, probs): the draft's distribution of d[i]; None: the
    draft is deterministic (an argmax: q is one-hot on d[i]).
    Draft i is kept with probability min(1, p(d[i]) / q(d[i])); at the first rejection the token is drawn from the
    normalised max(0, p - q) (one-hot q: p without d[i]); when every draft is kept, one more token is drawn from p
    after the last. Returns the emitted tokens: the kept drafts, then one drawn token."""
    out = []
    for i, di in enumerate(d):
        idx, p = dists(i)
        pd = float(p[idx == di].sum())
        if qdists is None:
            qd, q = 1.0, None
        else:
            qi, qp = qdists(i)
            qd = float(qp[qi == di].sum())
            q = np.zeros(len(idx))
            pos = {int(t): j for j, t in enumerate(idx)}
            for t, v in zip(qi, qp, strict=False):
                j = pos.get(int(t))
                if j is not None:
                    q[j] = v
        if qd > 0 and rng.random_sample() < min(1.0, pd / qd):
            out.append(int(di))
            continue
        r = np.where(idx == di, 0.0, p) if q is None else np.maximum(p - q, 0.0)
        rs = r.sum()
        out.append(int(rng.choice(idx, p=r / rs)) if rs > 0 else int(rng.choice(idx, p=p)))
        return out
    idx, p = dists(len(d))
    out.append(int(rng.choice(idx, p=p)))
    return out


def penalize(cand, z, rp, recent):
    """llama.cpp's repeat penalty: the logit of each recent token is divided by rp when it is positive and
    multiplied by rp when it is negative"""
    hit = np.isin(cand, np.asarray(list(recent), dtype=np.int64))
    z = z.copy()
    z[hit] = np.where(z[hit] > 0, z[hit] / rp, z[hit] * rp)
    return z


def apply_presence(cand, z, pp, seen):
    """OpenAI's presence penalty: subtract pp once from the logit of every token that is already in the prompt or
    the reply, however often it appears there. `seen` is a bool mask over the vocabulary. Negative values reward
    those tokens."""
    if not pp or seen is None:
        return z
    z = z.copy()
    z[seen[cand]] -= pp
    return z

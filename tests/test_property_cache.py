# SPDX-License-Identifier: AGPL-3.0-only
"""Model-based (stateful) tests for the prompt cache: `Openings` and `Turns`.

Every other property suite drives one function at a time; the cache is the stateful piece -
`save`/`capture`, `load`, `drop`, `best` and a restart all change what a later call sees.
`tests/property_models.py` holds the reference models: they key entries by their exact
tokens and know only the rules the class docstrings state (least recently saved evicted
first, a new turn replaces the older turns of the same conversation, and the turn cache
holds at most `keep` conversations and `disk_mb` of disk), so a disagreement is the cache
and an independent model disagreeing, not a mirrored implementation.

The rules use real files under a temporary path and a NumPy stand-in engine, so the disk
layout, the block sharing and the restart scan all run. A load is checked by the state it
restores: every rule stamps the engine with the prefix length it saves, the load rule wipes
the engine first, and a load must put that stamp back into `M`, `conv` and the K/V rows.

The load and drop rules draw from the model's entries, not from a random token list, so they
fire on a populated cache instead of waiting for a coincidence (both mutants - a load that
skips the K/V rows and a drop that keeps the entry - survived the random version).
"""
import os
import tempfile

import numpy as np
from hypothesis import HealthCheck, settings
from hypothesis import strategies as st
from hypothesis.stateful import RuleBasedStateMachine, invariant, rule
from property_models import OpeningModel, TurnsModel

from kindi.cache import Openings, Turns

CTX = 64
ROWS = 2
TURN_ROWS = 8192
TURN_KEEP = 20
TURN_DISK_MB = 1
TOKENS = st.lists(st.integers(min_value=0, max_value=3), min_size=1, max_size=8)
INDEX = st.integers(min_value=0, max_value=99)
PROPERTY = dict(derandomize=True, database=None, deadline=None,
                suppress_health_check=[HealthCheck.too_slow],
                max_examples=20, stateful_step_count=20)


def engine(rows=ROWS):
    """A CPU-shaped stand-in: `_host`/`_to_dev`/`_set_host` take plain NumPy arrays."""
    return type("Eng", (), {"ctx": CTX,
                             "Kc": [np.zeros((CTX, rows), np.float32)],
                             "Vc": [np.zeros((CTX, rows), np.float32)],
                             "M": [np.zeros((2, rows), np.float32)],
                             "conv": [np.zeros((2, rows), np.float32)]})()


def quiet(*_a, **_k):
    return None


def stamp(eng, p):
    """Write `p` into everything a save reads, so a load of `p` can be recognised."""
    eng.Kc[0][:p] = p
    eng.Vc[0][:p] = -p
    eng.M[0][:] = p
    eng.conv[0][:] = p + 100


def wipe(eng):
    """A clean engine: a load that restores nothing must leave zeros, not an earlier stamp."""
    for array in list(eng.Kc) + list(eng.Vc) + list(eng.M) + list(eng.conv):
        array[...] = 0


def stored(cache):
    return sorted((tuple(int(x) for x in np.asarray(e["tokens"]).tolist()), e["p"])
                  for e in cache.entries.values())


def expected(model):
    return sorted((t, len(t)) for t in model.tokens())


def pick(model, index):
    """One of the model's entries, chosen by a drawn index: None on an empty cache."""
    tokens = model.tokens()
    return tokens[index % len(tokens)] if tokens else None


def turn_disk_bytes(cache, tokens):
    """A finished turn's own directory bytes, measured outside the cache's accounting."""
    path = os.path.join(cache.root, "turns", Turns.key_of(list(tokens)))
    return sum(os.path.getsize(os.path.join(path, name)) for name in os.listdir(path))


def test_turns_evicts_by_disk_mb_against_the_model(tmp_path):
    """Two full turns exceed the 1 MiB cap while `keep` allows both: the oldest must go."""
    cache = Turns(engine(TURN_ROWS), str(tmp_path), TURN_KEEP, disk_mb=TURN_DISK_MB, log=quiet)
    model = TurnsModel(TURN_KEEP, TURN_DISK_MB)
    first = [0, 1, 2, 3, 4, 5, 6, 7]
    second = [1, 2, 3, 4, 5, 6, 7, 0]
    for tokens in (first, second):
        stamp(cache.eng, len(tokens))
        assert cache.capture(tokens) is True
        assert cache.wait(30.0) is True
        model.capture(tokens, bytes_=turn_disk_bytes(cache, tokens))

    assert stored(cache) == expected(model) == [(tuple(second), len(second))]
    assert model.byte_evictions == 1
    assert model._held() == cache._held() <= cache.limit


class OpeningCache(RuleBasedStateMachine):
    """`Openings`: save/load/best/restart against `OpeningModel`."""

    def __init__(self):
        super().__init__()
        self.tmp = None
        self.keep = 3
        self.eng = engine()
        self.cache = None
        self.model = OpeningModel(self.keep)

    def _open(self, root):
        self.eng = engine()
        return Openings(self.eng, root, self.keep, quiet)

    @rule(tokens=TOKENS)
    def save(self, tokens):
        if self.tmp is None:
            self.tmp = tempfile.mkdtemp(prefix="kindi-openings-")
            self.cache = self._open(self.tmp)
        p = len(tokens)
        stamp(self.eng, p)
        ms = [np.full((2, ROWS), float(p), np.float32)]
        cs = [np.full((2, ROWS), float(p + 100), np.float32)]
        self.cache.save(list(tokens), ms, cs)
        self.model.save(tokens)
        assert stored(self.cache) == expected(self.model)

    @rule(index=INDEX)
    def load(self, index):
        tokens = pick(self.model, index)
        if tokens is None:
            return
        p = len(tokens)
        wipe(self.eng)                           # only the load may fill the engine
        got, _ms, _cs = self.cache.load(Openings.key_of(list(tokens)))
        assert self.model.load(tokens) is True
        assert got == p
        assert float(self.eng.M[0][0, 0]) == p
        assert float(self.eng.conv[0][0, 0]) == p + 100
        assert np.array_equal(self.eng.Kc[0][:p], np.full((p, ROWS), p, np.float32))
        assert np.array_equal(self.eng.Vc[0][:p], np.full((p, ROWS), -p, np.float32))

    @rule(target_prefix=TOKENS, lo=st.integers(min_value=0, max_value=8))
    def best(self, target_prefix, lo):
        if self.cache is None:
            return
        hi = len(target_prefix)
        got = self.cache.best(list(target_prefix), lo, hi)
        want = self.model.best(target_prefix, lo, hi)
        assert (got is None) == (want is None)
        if want is not None:
            assert got[1] == len(want)

    @rule()
    def restart(self):
        if self.tmp is None:
            return
        self.cache = self._open(self.tmp)
        assert stored(self.cache) == expected(self.model)

    @invariant()
    def entries_are_the_model(self):
        if self.cache is not None:
            assert stored(self.cache) == expected(self.model)


class TurnCache(RuleBasedStateMachine):
    """`Turns`: capture/load/best/drop/restart against `TurnsModel`."""

    def __init__(self):
        super().__init__()
        self.tmp = None
        self.keep = TURN_KEEP
        self.eng = engine(TURN_ROWS)
        self.cache = None
        self.model = TurnsModel(self.keep, TURN_DISK_MB)

    def _open(self, root):
        self.eng = engine(TURN_ROWS)
        return Turns(self.eng, root, self.keep, disk_mb=TURN_DISK_MB, log=quiet)

    @rule(tokens=TOKENS)
    def capture(self, tokens):
        if self.tmp is None:
            self.tmp = tempfile.mkdtemp(prefix="kindi-turns-")
            self.cache = self._open(self.tmp)
        p = len(tokens)
        stamp(self.eng, p)
        assert self.cache.capture(list(tokens)) is True
        assert self.cache.wait(30.0) is True
        bytes_ = turn_disk_bytes(self.cache, tokens)
        self.model.capture(tokens, bytes_=bytes_)
        assert stored(self.cache) == expected(self.model)

    @rule(index=INDEX)
    def load(self, index):
        tokens = pick(self.model, index)
        if tokens is None:
            return
        p = len(tokens)
        wipe(self.eng)
        got, _ms, _cs = self.cache.load(Turns.key_of(list(tokens)))
        assert self.model.load(tokens) is True
        assert got == p
        assert float(self.eng.M[0][0, 0]) == p
        assert float(self.eng.conv[0][0, 0]) == p + 100
        assert np.array_equal(self.eng.Kc[0][:p], np.full((p, TURN_ROWS), p, np.float32))
        assert np.array_equal(self.eng.Vc[0][:p], np.full((p, TURN_ROWS), -p, np.float32))

    @rule(target_prefix=TOKENS, lo=st.integers(min_value=0, max_value=8))
    def best(self, target_prefix, lo):
        if self.cache is None:
            return
        hi = len(target_prefix)
        got = self.cache.best(list(target_prefix), lo, hi)
        want = self.model.best(target_prefix, lo, hi)
        assert (got is None) == (want is None)
        if want is not None:
            assert got[1] == len(want)

    @rule(index=INDEX)
    def drop(self, index):
        tokens = pick(self.model, index)
        if tokens is None:
            return
        self.cache.drop(Turns.key_of(list(tokens)))
        self.model.drop(tokens)
        assert stored(self.cache) == expected(self.model)

    @rule()
    def restart(self):
        if self.tmp is None:
            return
        self.cache = self._open(self.tmp)
        assert stored(self.cache) == expected(self.model)

    @invariant()
    def entries_are_the_model(self):
        if self.cache is not None:
            assert stored(self.cache) == expected(self.model)


OpeningCache.TestCase.settings = settings(**PROPERTY)
TurnCache.TestCase.settings = settings(**PROPERTY)

# pytest collects unittest.TestCase subclasses by name: bind the generated cases to
# `Test*` names so the machines run, without a collection warning on the machine class.
TestOpenings = OpeningCache.TestCase
TestTurns = TurnCache.TestCase

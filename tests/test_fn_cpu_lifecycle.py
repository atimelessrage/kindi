# SPDX-License-Identifier: AGPL-3.0-only
"""The fncpu wrapper's close path: idempotent frees, kept tensors and closed guards."""
import pytest

from kindi import fn_cpu


def test_fn_cpu_tensor_close_is_idempotent(monkeypatch):
    freed = []

    class FakeLib(object):
        def fc_free(self, ptr):
            freed.append(ptr)

    monkeypatch.setattr(fn_cpu, "lib", lambda: FakeLib())
    t = object.__new__(fn_cpu.Tensor)
    t._closed = False
    t.h = 55
    with t as same:
        assert same is t
    t.close()
    assert freed == [55] and t.h is None


def test_fn_cpu_model_close_frees_model_and_its_tensors(monkeypatch):
    freed = []

    class FakeLib(object):
        def fm_free(self, ptr):
            freed.append(("model", ptr))

        def fc_free(self, ptr):
            freed.append(("tensor", ptr))

    class ModelLib(object):
        pass

    fake = FakeLib()
    model_lib = ModelLib()
    model_lib.fm_free = fake.fm_free
    monkeypatch.setattr(fn_cpu, "lib", lambda: fake)
    t = object.__new__(fn_cpu.Tensor)
    t._closed = False
    t.h = 99
    model = object.__new__(fn_cpu.Model)
    model._closed = False
    model.L = model_lib
    model.m = 1234
    model._keep = [t]
    model.close()
    model.close()
    assert freed == [("model", 1234), ("tensor", 99)]
    assert model.m is None and t.h is None and model._keep == []
    with pytest.raises(RuntimeError, match="closed"):
        model.reset()

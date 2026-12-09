from types import SimpleNamespace

import pytest
import torch
from salunblo._composition import Composition


def fixture_core(side=8):
    core = Composition.__new__(Composition)
    core.device = "cpu"
    rng = torch.Generator().manual_seed(27)
    assets = [
        dict(
            base=torch.randn(side, side, generator=rng),
            deep=torch.randn(side, side, generator=rng).log_softmax(-1),
            detail=torch.randn(64, side, side, generator=rng),
        )
        for _ in range(6)
    ]
    targets = torch.rand(6, side, side, generator=rng)
    targets /= targets.sum((1, 2), keepdim=True)
    calls = []

    def asset(i):
        calls.append(i)
        return assets[i]

    core.p = SimpleNamespace(
        asset=asset, target=lambda i, side: targets[i], group=lambda i: i
    )
    return core, calls


@pytest.mark.parametrize("kind", ["geometry", "deep", "detail"])
def test_cached_fits_preserve_weights_and_cv_scores(kind):
    core, calls = fixture_core()
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        original = core.fit_cv(list(range(6)), kind, torch.zeros(9))
        original_calls = len(calls)
        calls.clear()
        with core.cached_inputs():
            cached = core.fit_cv(list(range(6)), kind, torch.zeros(9))
        assert torch.equal(original[0], cached[0])
        assert original[1] == cached[1]
        assert len(calls) < original_calls
        assert core._fit_inputs is None
    finally:
        torch.set_num_threads(threads)


def test_cache_cannot_leak_labels_between_profiles_and_cleans_up_on_error():
    core, calls = fixture_core()
    with pytest.raises(RuntimeError, match="interrupted"):
        with core.cached_inputs():
            old = core.tensors([0])[-1].clone()
            core.tensors([0])
            assert calls == [0]
            raise RuntimeError("interrupted")
    assert core._fit_inputs is None
    core.p.target = lambda i, side: torch.ones(8, 8) / 64
    with core.cached_inputs():
        assert not torch.equal(core.tensors([0])[-1], old)


def test_tensor_cache_limit_is_enforced():
    core, calls = fixture_core()
    with core.cached_inputs(limit_bytes=1):
        core.tensors([0])
        core.tensors([0])
        assert calls == [0, 0]
        assert core._fit_inputs["size"] == 0

import torch

from span.evaluation import timing


def test_benchmark_counts_warmup_and_repeats(monkeypatch):
    calls, syncs = [], []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: syncs.append(1))
    result = timing.benchmark(lambda: calls.append(1), "cpu", warmup=3, repeats=5)
    assert len(calls) == 3 + 5
    assert len(result["times"]) == 5
    assert all(t >= 0 for t in result["times"])
    assert result["min"] == min(result["times"])
    assert result["mean"] >= result["min"]
    assert (result["warmup"], result["repeats"]) == (3, 5)
    assert syncs == []


def test_benchmark_warmup_not_timed():
    seen = []

    def fn():
        seen.append(len(seen))

    result = timing.benchmark(fn, "cpu", warmup=2, repeats=1)
    assert seen == [0, 1, 2] and len(result["times"]) == 1


def test_synchronize_cuda_only(monkeypatch):
    calls = []
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda device=None: calls.append(device)
    )
    timing.synchronize(torch.device("cpu"))
    timing.synchronize("cpu")
    assert calls == []
    timing.synchronize(torch.device("cuda"))
    assert calls == [torch.device("cuda")]

    with timing.Timer(torch.device("cuda")) as timer:
        pass
    assert len(calls) == 3  # start and stop
    assert timer.seconds is not None and timer.seconds >= 0

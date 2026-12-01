"""Ordinary autoregressive evaluation (SPAN.md 11.1, 11.4)."""

import json
import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import T as TRAIN_T
from conftest import block_tokens, make_trainer, tiny_config

from span.data import ArrayBlockStream, SplitTokens, eval_windows, full_block_index
from span.data.blocks import window_bytes, write_split_tokens
from span.data.tokenizer import (
    BOS_ID,
    encode_docs,
    token_byte_lengths,
    train_tokenizer,
)
from span.evaluation.language_modeling import (
    bootstrap_ci,
    evaluate_tokens,
    filtered_windows,
    greedy_generate,
    make_eval_hook,
    summarize,
    window_nll,
)
from span.model import Transformer, TransformerConfig

V, T, BOS = 64, 8, 1
DOC_LENGTHS = [1, 2, 5, 8, 13, 17, 3]


def tiny_lm(vocab_size=V, max_context=T, seed=0):
    torch.manual_seed(seed)
    return Transformer(
        TransformerConfig(
            vocab_size=vocab_size,
            n_layers=2,
            d_model=32,
            n_heads=4,
            d_ff=64,
            max_context=max_context,
        )
    )


def split_tokens(tmp_path, lengths=DOC_LENGTHS, seed=0) -> SplitTokens:
    rng = np.random.default_rng(seed)
    seqs = [rng.integers(2, V, size=n).astype(np.uint16) for n in lengths]
    write_split_tokens(tmp_path / "split", seqs, [2 * n for n in lengths])
    return SplitTokens.open(tmp_path / "split")


def manual_window_nll(model, tokens, windows, bos_id):
    out = []
    with torch.no_grad():
        for doc, start, length in windows:
            x = torch.from_numpy(
                np.asarray(tokens.doc(doc)[start : start + length], dtype=np.int64)
            )
            inputs = torch.cat([torch.tensor([bos_id]), x[:-1]])[None]
            logits = model(input_ids=inputs)[0]
            out.append(F.cross_entropy(logits, x, reduction="sum").item())
    return np.array(out)


def test_window_nll_matches_manual_ce(tmp_path):
    tokens = split_tokens(tmp_path)
    windows = eval_windows(tokens.offsets, T)
    assert set(windows[:, 2].tolist()) >= {1, 2, 5, T}
    model = tiny_lm()
    model.train()
    nll, targets = window_nll(
        model, tokens, windows, BOS, batch_size=3, precision="fp32"
    )
    assert model.training  # restored
    assert nll.dtype == np.float64 and targets.dtype == np.int64
    np.testing.assert_array_equal(targets, windows[:, 2])
    np.testing.assert_allclose(
        nll, manual_window_nll(model, tokens, windows, BOS), rtol=0, atol=1e-5
    )
    assert all(p.grad is None for p in model.parameters())


def test_padding_and_batch_size_invariant(tmp_path):
    tokens = split_tokens(tmp_path)
    windows = eval_windows(tokens.offsets, T)
    model = tiny_lm()
    one, targets_one = window_nll(model, tokens, windows, BOS, 1, "fp32")
    four, targets_four = window_nll(model, tokens, windows, BOS, 4, "fp32")
    every, _ = window_nll(model, tokens, windows, BOS, len(windows), "fp32")
    np.testing.assert_allclose(one, four, rtol=0, atol=1e-5)
    np.testing.assert_allclose(one, every, rtol=0, atol=1e-5)
    np.testing.assert_array_equal(targets_one, targets_four)
    # Padded positions contribute exactly 0: the one-token windows (padded to T in a batch)
    # equal their own one-position forward.
    single = windows[:, 2] == 1
    assert single.any()
    np.testing.assert_allclose(
        every[single],
        manual_window_nll(model, tokens, windows[single], BOS),
        rtol=0,
        atol=1e-5,
    )


TEXTS = [
    "plain ascii text, with punctuation!",
    "café naïve résumé façade",
    "日本語のテキストです。漢字とかな",
    "emoji 😀🎉 mixed with text 👍🏽",
    "a",
    "mixed: été 東京 😀 end",
]


def test_bits_per_byte_uses_utf8_bytes(tmp_path):
    tok = train_tokenizer(TEXTS * 3, vocab_size=300)
    seqs = encode_docs(tok, TEXTS)
    nbytes = [len(text.encode("utf-8")) for text in TEXTS]
    write_split_tokens(tmp_path / "s", seqs, nbytes)
    tokens = SplitTokens.open(tmp_path / "s")
    byte_lengths = token_byte_lengths(tok)
    assert byte_lengths[BOS_ID] == 0

    windows = eval_windows(tokens.offsets, T)
    wbytes = window_bytes(tokens, windows, byte_lengths)
    per_doc = np.bincount(windows[:, 0], weights=wbytes, minlength=len(TEXTS))
    np.testing.assert_array_equal(per_doc.astype(np.int64), nbytes)

    model = tiny_lm(vocab_size=tok.get_vocab_size())
    nll, targets = window_nll(model, tokens, windows, BOS_ID, 4, "fp32")
    stats = summarize(nll, targets, wbytes, windows[:, 0])
    assert stats["target_tokens"] == int(tokens.lengths.sum())  # BOS is never a target
    assert stats["utf8_bytes"] == sum(nbytes)
    assert stats["docs"] == len(TEXTS)
    assert stats["windows"] == len(windows)
    assert stats["nll"] == pytest.approx(nll.sum() / targets.sum(), rel=1e-12)
    assert stats["perplexity"] == pytest.approx(math.exp(stats["nll"]), rel=1e-12)
    assert stats["bits_per_byte"] == pytest.approx(
        nll.sum() / (math.log(2) * sum(nbytes)), rel=1e-12
    )


def test_filtered_and_unfiltered_streams(tmp_path):
    tokens = split_tokens(tmp_path)
    filtered = filtered_windows(tokens.offsets, T)
    index, _ = full_block_index(tokens.offsets, T)
    np.testing.assert_array_equal(filtered[:, :2], index)
    assert (filtered[:, 2] == T).all()

    unfiltered = eval_windows(tokens.offsets, T)
    covered = np.zeros(len(tokens.tokens), dtype=np.int64)
    for doc, start, length in unfiltered:
        a = tokens.offsets[doc] + start
        covered[a : a + length] += 1
    assert (covered == 1).all()  # every token once, short docs and tails included
    assert (unfiltered[:, 2] < T).any()
    np.testing.assert_array_equal(unfiltered[unfiltered[:, 2] == T], filtered)

    model = tiny_lm()
    result = evaluate_tokens(
        model,
        tokens,
        np.ones(V, dtype=np.int64),
        T,
        BOS,
        batch_size=4,
        precision="fp32",
        ci=True,
        n_resamples=50,
    )
    assert result["filtered"]["target_tokens"] == len(filtered) * T
    assert result["unfiltered"]["target_tokens"] == int(tokens.lengths.sum())
    for stream in ("filtered", "unfiltered"):
        stats = result[stream]
        low, high = stats["nll_ci"]
        assert low <= stats["nll"] <= high
        low, high = stats["bits_per_byte_ci"]
        assert low <= stats["bits_per_byte"] <= high
        assert stats["bootstrap"]["unit"] == "document"


def test_bootstrap_deterministic():
    rng = np.random.default_rng(0)
    doc_ids = np.repeat(np.arange(30), 3)
    targets = rng.integers(1, 20, size=len(doc_ids))
    nll = targets * rng.uniform(1.0, 4.0, size=len(doc_ids))
    a = bootstrap_ci(nll, targets, doc_ids, n_resamples=200, seed=5)
    b = bootstrap_ci(nll, targets, doc_ids, n_resamples=200, seed=5)
    assert a == b
    low, high = bootstrap_ci(nll, targets, doc_ids, n_resamples=200, seed=6)
    point = nll.sum() / targets.sum()
    assert low < point < high
    wide = bootstrap_ci(nll, targets, doc_ids, n_resamples=200, seed=5, level=0.99)
    assert wide[0] <= a[0] and wide[1] >= a[1]
    with pytest.raises(ValueError):
        bootstrap_ci(nll, targets, doc_ids, level=1.5)


def test_bootstrap_resamples_documents():
    # Doc A: two windows with per-token nll 1.0 and 3.0; doc B: one window with 2.0.
    targets = np.array([4, 4, 4])
    nll = np.array([1.0, 3.0, 2.0]) * targets
    doc_ids = np.array([0, 0, 1])
    assert bootstrap_ci(nll, targets, doc_ids, n_resamples=500, seed=0) == (2.0, 2.0)
    # Bytes as weights give the bits-per-byte interval in nats per byte.
    nbytes = np.array([8, 8, 8])
    assert bootstrap_ci(nll, targets, doc_ids, weights=nbytes, seed=0) == (1.0, 1.0)


def test_eval_does_not_change_training(tmp_path):
    tokens = split_tokens(tmp_path)
    byte_lengths = np.ones(V, dtype=np.int64)
    cfg = tiny_config("tst", training={"eval_compute_fractions": [0.5, 1.0]})
    results = {}
    for name, hook in [
        ("plain", None),
        ("eval", make_eval_hook(tokens, byte_lengths, "dev", batch_size=4)),
    ]:
        trainer = make_trainer(
            cfg,
            tmp_path / name,
            stream=ArrayBlockStream(block_tokens()),
            eval_hook=hook,
        )
        metrics = trainer.train()
        results[name] = (metrics, trainer)
    (plain, a), (evaluated, b) = results["plain"], results["eval"]
    assert [(m.loss, m.lr, m.grad_norm) for m in plain] == [
        (m.loss, m.lr, m.grad_norm) for m in evaluated
    ]
    for p, q in zip(a.model.parameters(), b.model.parameters()):
        assert torch.equal(p, q)
    assert a.stream.state_dict() == b.stream.state_dict()
    assert b.model.training

    records = [
        json.loads(line) for line in (tmp_path / "eval" / "metrics.jsonl").open()
    ]
    train = [r for r in records if r["kind"] == "train"]
    evals = [r for r in records if r["kind"] == "eval"]
    assert all(r["kind"] in ("train", "eval") for r in records)
    expected_steps = [
        next(r["step"] for r in train if r["compute_fraction"] >= f) for f in (0.5, 1.0)
    ]
    assert [r["step"] for r in evals] == expected_steps
    for record in evals:
        assert record["split"] == "dev"
        assert {
            "compute_fraction",
            "compute_flops",
            "source_tokens",
            "wall_time_s",
        } <= set(record)
        assert record["filtered"]["nll"] > 0 and record["unfiltered"]["nll"] > 0
        assert "nll_ci" not in record["filtered"]
    plain_records = (tmp_path / "plain" / "metrics.jsonl").read_text().splitlines()
    assert all(json.loads(line)["kind"] == "train" for line in plain_records)


def test_greedy_generate_matches_full_forward():
    model = tiny_lm(max_context=16)
    prompt = torch.tensor([BOS, 5, 9])
    ids = greedy_generate(model, prompt, max_new_tokens=6)
    assert ids.shape == (9,) and torch.equal(ids[:3], prompt)
    with torch.no_grad():
        for i in range(3, 9):
            logits = model(input_ids=ids[None, :i])
            assert ids[i].item() == logits[0, -1].argmax().item()
    with pytest.raises(ValueError, match="max_context"):
        greedy_generate(model, prompt, max_new_tokens=15)


def _ddp_eval_worker(rank, world_size, init_file, out_dir, split_dir):
    import torch.distributed as dist

    from span.evaluation import language_modeling

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    scored = []
    real_window_nll = language_modeling.window_nll

    def counting_window_nll(model, tokens, windows, *args):
        scored.append(windows.copy())
        return real_window_nll(model, tokens, windows, *args)

    language_modeling.window_nll = counting_window_nll
    try:
        cfg = tiny_config(
            "tst",
            training={
                "ntp_blocks_per_update": 4,
                "ntp_blocks_per_microbatch": 1,
                "eval_compute_fractions": [0.5, 1.0],
            },
        )
        tokens = SplitTokens.open(split_dir)
        byte_lengths = np.ones(V, dtype=np.int64)
        hook = make_eval_hook(tokens, byte_lengths, "dev", batch_size=4)
        trainer = make_trainer(cfg, out_dir, eval_hook=hook)
        trainer.train()
        np.save(f"{out_dir}/rank{rank}_windows.npy", np.concatenate(scored))
        if rank == 0:
            # The final parameters evaluated in one process: equal to the last eval record.
            language_modeling.window_nll = real_window_nll
            expected = evaluate_tokens(
                trainer.model,
                tokens,
                byte_lengths,
                cfg.training.source_block_size,
                cfg.data.bos_id,
                4,
                cfg.training.precision,
                ci=False,
            )
            with open(f"{out_dir}/expected.json", "w") as handle:
                json.dump(expected, handle)
    finally:
        dist.destroy_process_group()


def test_ddp_eval_hook_splits_windows(tmp_path):
    # Every rank scores its share of the windows at the same time and one all_reduce joins
    # them, so no rank waits for a whole evaluation at a barrier (NCCL timeout).
    import torch.multiprocessing as mp

    tokens = split_tokens(tmp_path)
    mp.spawn(
        _ddp_eval_worker,
        args=(
            2,
            str(tmp_path / "init"),
            str(tmp_path / "ddp"),
            str(tmp_path / "split"),
        ),
        nprocs=2,
        join=True,
    )
    out = tmp_path / "ddp"
    records = [json.loads(line) for line in (out / "metrics.jsonl").open()]
    evals = [r for r in records if r["kind"] == "eval"]
    assert len(evals) == 2  # once per crossing, logged by rank 0 only
    assert len({r["step"] for r in records if r["kind"] == "train"}) == len(
        [r for r in records if r["kind"] == "train"]
    )
    windows = eval_windows(tokens.offsets, TRAIN_T)
    shares = [np.load(out / f"rank{r}_windows.npy") for r in (0, 1)]
    for share in shares:  # two evaluations, each about half of the windows
        assert abs(len(share) - len(windows)) <= 2
    per_eval = [np.split(share, 2) for share in shares]
    for k in range(2):
        joined = np.concatenate([per_eval[0][k], per_eval[1][k]])
        assert sorted(map(tuple, joined)) == sorted(map(tuple, windows))
    expected = json.loads((out / "expected.json").read_text())
    for stream in ("filtered", "unfiltered"):
        got, want = evals[-1][stream], expected[stream]
        assert set(got) == set(want)
        for key, value in want.items():
            assert got[key] == pytest.approx(value, rel=1e-6), (stream, key)

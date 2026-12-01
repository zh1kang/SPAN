import pytest
import torch
import torch.nn.functional as F

from span.model import Transformer, TransformerConfig, document_attention_mask

B, P = 2, 12


def tiny_config(**overrides):
    values = {
        "vocab_size": 64,
        "n_layers": 2,
        "d_model": 32,
        "n_heads": 4,
        "d_ff": 64,
        "max_context": 64,
    }
    values.update(overrides)
    return TransformerConfig(**values)


def tiny_model(seed=0, **overrides):
    torch.manual_seed(seed)
    return Transformer(tiny_config(**overrides)).eval()


def random_ids(vocab=64, shape=(B, P), seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, shape, generator=generator)


def test_param_count_default_config():
    with torch.device("meta"):
        model = Transformer(TransformerConfig())
    assert sum(p.numel() for p in model.parameters()) == 35_660_288


def test_tied_embeddings_and_no_bias():
    with torch.device("meta"):
        model = Transformer(TransformerConfig())
    config = model.config
    matrices = [
        n
        for n, p in model.named_parameters()
        if p.shape == (config.vocab_size, config.d_model)
    ]
    assert matrices == ["embed_tokens.weight"]
    assert not [name for name, _ in model.named_parameters() if name.endswith("bias")]
    assert not [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    assert model.config.head_dim == 64


def test_config_validation():
    with pytest.raises(ValueError):
        TransformerConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        TransformerConfig(d_model=36, n_heads=4)


@pytest.mark.parametrize("explicit", [False, True])
def test_embeds_path_equals_ids_path(explicit):
    model = tiny_model()
    x = random_ids()
    kwargs = {}
    if explicit:
        doc_ids = torch.tensor([[0] * 5 + [1] * 7, [0] * 8 + [1] * 4])
        kwargs["attention_mask"] = document_attention_mask(doc_ids)
        kwargs["position_ids"] = torch.tensor(
            [list(range(5)) + list(range(7)), list(range(8)) + list(range(4))]
        )
    with torch.no_grad():
        from_ids = model(input_ids=x, **kwargs)
        from_embeds = model(inputs_embeds=model.embed_tokens(x), **kwargs)
    torch.testing.assert_close(from_ids, from_embeds)


def test_exactly_one_input():
    model = tiny_model()
    x = random_ids()
    embeds = model.embed_tokens(x)
    with pytest.raises(ValueError):
        model()
    with pytest.raises(ValueError):
        model(input_ids=x, inputs_embeds=embeds)
    with pytest.raises(ValueError):
        model(inputs_embeds=embeds[..., :-1])
    with pytest.raises(ValueError):
        model(input_ids=x[0])
    with pytest.raises(ValueError):
        model(input_ids=random_ids(shape=(1, 65)))
    with pytest.raises(ValueError):
        model(input_ids=x, position_ids=torch.arange(P - 1))
    with pytest.raises(ValueError):
        model(input_ids=x, position_ids=torch.arange(P, dtype=torch.float32))
    with pytest.raises(ValueError):
        model(input_ids=x, attention_mask=torch.ones(B, P, P))
    with pytest.raises(ValueError):
        model(input_ids=x, attention_mask=torch.ones(B, P, P - 1, dtype=torch.bool))


@pytest.mark.parametrize("path", ["ids", "embeds"])
def test_causal_prefix_invariance(path):
    model = tiny_model()
    x = random_ids()

    def run(ids):
        if path == "ids":
            return model(input_ids=ids)
        return model(inputs_embeds=model.embed_tokens(ids))

    with torch.no_grad():
        base = run(x)
        for t in range(1, P):
            changed = x.clone()
            changed[:, t:] = (changed[:, t:] + 1 + torch.arange(P - t)) % 64
            torch.testing.assert_close(run(changed)[:, :t], base[:, :t])
            assert not torch.allclose(run(changed)[:, t:], base[:, t:])


def test_default_positions_equal_explicit_arange():
    model = tiny_model()
    x = random_ids()
    with torch.no_grad():
        default = model(input_ids=x)
        flat = model(input_ids=x, position_ids=torch.arange(P))
        batched = model(input_ids=x, position_ids=torch.arange(P).expand(B, P))
    torch.testing.assert_close(default, flat)
    torch.testing.assert_close(default, batched)


def test_custom_position_ids_change_output():
    model = tiny_model()
    x = random_ids()
    with torch.no_grad():
        default = model(input_ids=x)
        spread = model(input_ids=x, position_ids=2 * torch.arange(P))
    assert (default - spread).abs().max() > 1e-4


def test_rope_relative_shift_invariance():
    model = tiny_model()
    x = random_ids()
    positions = torch.tensor([0, 1, 2, 4, 5, 8, 9, 10, 13, 14, 15, 20])
    with torch.no_grad():
        base = model(input_ids=x, position_ids=positions)
        shifted = model(input_ids=x, position_ids=positions + 7)
    torch.testing.assert_close(base, shifted, atol=1e-4, rtol=0)


def test_document_mask_isolation():
    model = tiny_model()
    len_a, len_b = 5, 7
    a = random_ids(shape=(1, len_a), seed=2)
    b = random_ids(shape=(1, len_b), seed=3)
    doc_ids = torch.tensor([[0] * len_a + [1] * len_b])
    mask = document_attention_mask(doc_ids)
    positions = torch.cat([torch.arange(len_a), torch.arange(len_b)])

    assert mask.dtype == torch.bool and mask.shape == (1, len_a + len_b, len_a + len_b)
    assert mask[0].diagonal().all()
    assert torch.equal(mask, mask.transpose(-1, -2))

    with torch.no_grad():
        packed = model(
            input_ids=torch.cat([a, b], dim=1),
            attention_mask=mask,
            position_ids=positions,
        )
        alone = model(input_ids=b, position_ids=torch.arange(len_b))
        changed = model(
            input_ids=torch.cat([(a + 1) % 64, b], dim=1),
            attention_mask=mask,
            position_ids=positions,
        )
    torch.testing.assert_close(packed[:, len_a:], alone, atol=1e-5, rtol=0)
    torch.testing.assert_close(changed[:, len_a:], packed[:, len_a:], atol=1e-5, rtol=0)


@pytest.mark.parametrize("four_dim", [False, True])
def test_all_true_mask_equals_causal_default(four_dim):
    model = tiny_model()
    x = random_ids()
    shape = (B, 1, P, P) if four_dim else (B, P, P)
    with torch.no_grad():
        default = model(input_ids=x)
        masked = model(input_ids=x, attention_mask=torch.ones(shape, dtype=torch.bool))
    torch.testing.assert_close(default, masked, atol=1e-5, rtol=0)


def test_seed_determinism():
    first, second = tiny_model(seed=3), tiny_model(seed=3)
    first_state, second_state = first.state_dict(), second.state_dict()
    assert first_state.keys() == second_state.keys()
    for name in first_state:
        assert torch.equal(first_state[name], second_state[name]), name
    x = random_ids()
    with torch.no_grad():
        assert torch.equal(first(input_ids=x), second(input_ids=x))


def test_bf16_forward():
    model = tiny_model().to(torch.bfloat16)
    with torch.no_grad():
        logits = model(input_ids=random_ids())
    assert logits.dtype == torch.bfloat16
    assert logits.shape == (B, P, 64)
    assert torch.isfinite(logits).all()


def test_overfit_tiny_batch():
    torch.manual_seed(0)
    model = Transformer(tiny_config()).train()
    batch = torch.randint(0, 64, (2, 16))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(50):
        logits = model(input_ids=batch[:, :-1])
        loss = F.cross_entropy(logits.float().reshape(-1, 64), batch[:, 1:].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert all(torch.isfinite(torch.tensor(losses)))
    assert losses[-1] < 0.5 * losses[0]

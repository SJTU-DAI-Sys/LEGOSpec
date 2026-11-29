"""Shared model scoring, block-local proposal preparation, and confirmed state."""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from test_component_boundaries import tiny_model
from test_composable_eagle3 import config, components
from legospec import LegoSpecModel
from legospec.modeling.draft import DraftInputs
from legospec.modeling.draft.contracts import BackboneOutput

PROPOSALS = [
    "parallel",
    "markov",
    "rnn",
    "sequential_rnn",
    "residual_corrector",
    "selector",
]


def make_model(kind):
    model = tiny_model(kind)
    model.mask_token_id = 0
    with torch.no_grad():
        for parameter in model.proposal.parameters():
            parameter.normal_(0, 0.2)
    return model


@pytest.mark.parametrize("kind", PROPOSALS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_prepared_conditionals_match_complete_block_scoring(kind, dtype, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA conditional-scoring check")
    torch.manual_seed(91)
    model = make_model(kind).to(device=device, dtype=dtype)
    shared = components(model.config)
    shared.embed_tokens.to(device=device, dtype=dtype)
    shared.lm_head.to(device=device, dtype=dtype)
    shape = (2, 3)
    features = BackboneOutput(
        torch.randn(2, 3 * model.block_size, 16, dtype=dtype, device=device)
    )
    previous = torch.randint(
        model.config.vocab_size, (*shape, model.block_size - 1), device=device
    )
    inputs = DraftInputs(
        torch.empty(0),
        None,
        torch.zeros(shape, dtype=torch.long),
        torch.ones(shape, dtype=torch.bool),
        previous_token_ids=previous,
        anchor_token_ids=previous[..., 0],
    )
    expected = model.score(features, inputs, shared_ops=shared)
    calls = []
    handle = shared.lm_head.register_forward_hook(lambda *args: calls.append(1))
    try:
        prepared = model.proposal.prepare(
            features, SimpleNamespace(inputs=inputs), shared
        )
        for index in range(model.block_size - 1):
            actual, support = model.proposal.score_step(
                prepared, index, previous[..., index]
            )
            if support is None:
                wanted = expected.draft_logits[..., index, :]
            else:
                wanted = expected.candidate_logits[..., index, :]
                torch.testing.assert_close(
                    support, expected.candidate_ids[..., index, :]
                )
            torch.testing.assert_close(
                actual,
                wanted,
                rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
                atol=2e-3 if dtype == torch.bfloat16 else 1e-6,
            )
    finally:
        handle.remove()
    assert len(calls) == (0 if kind == "sequential_rnn" else 1)


@pytest.mark.parametrize("schedule", ["parallel", "autoregressive"])
def test_forward_features_and_score_share_the_model_entrypoint(schedule):
    torch.manual_seed(13)
    model = (
        LegoSpecModel(config()).eval()
        if schedule == "autoregressive"
        else make_model("rnn")
    )
    shared = components(model.config)
    ids = torch.randint(model.config.vocab_size, (1, 9))
    inputs = DraftInputs(
        torch.randn(1, 9, len(model.target_layer_ids) * model.config.hidden_size),
        None,
        torch.tensor([[2, 4]]),
        torch.ones(1, 2, dtype=torch.bool),
        input_ids=ids,
        context_valid_mask=torch.ones_like(ids, dtype=torch.bool),
        previous_token_ids=torch.randint(model.config.vocab_size, (1, 2, 3)),
    )
    with patch.object(
        shared.lm_head,
        "forward",
        side_effect=AssertionError("features projected vocab"),
    ):
        features = model.forward_features(inputs, shared_ops=shared)
    split = model.score(features, inputs, shared_ops=shared)
    direct = model(inputs, shared_ops=shared)
    torch.testing.assert_close(split.draft_logits, direct.draft_logits, rtol=0, atol=0)
    if schedule == "parallel":
        noise = ids.new_full((1, 2, model.block_size), model.mask_token_id)
        noise[..., 0] = ids.gather(1, inputs.anchor_positions)
        embedded = replace(
            inputs, draft_embeddings=shared.embed_tokens(noise.flatten(1))
        )
        torch.testing.assert_close(
            model.forward_features(embedded, shared_ops=shared).draft_hidden_states,
            features.draft_hidden_states,
            rtol=0,
            atol=0,
        )


def test_selector_lattice_prepared_once_and_missing_predecessor_is_unmodified():
    torch.manual_seed(101)
    model = make_model("residual_corrector")
    shared = components(model.config)
    inputs = DraftInputs(
        torch.empty(0),
        None,
        torch.zeros(1, 1, dtype=torch.long),
        torch.ones(1, 1, dtype=torch.bool),
        anchor_token_ids=torch.tensor([[2]]),
    )
    features = BackboneOutput(torch.randn(1, model.block_size, 16))
    proposal = model.proposal
    with patch.object(
        proposal, "parallel_lattice", wraps=proposal.parallel_lattice
    ) as lattice:
        prepared = proposal.prepare(features, SimpleNamespace(inputs=inputs), shared)
        outside = next(
            i
            for i in range(model.config.vocab_size)
            if i not in prepared.candidate_ids[0, 0, 0].tolist()
        )
        logits, support = proposal.score_step(prepared, 1, torch.tensor([[outside]]))
        torch.testing.assert_close(
            logits, prepared.base_logits[..., 1, :].float(), rtol=0, atol=0
        )
        assert support is None
        proposal.sample_prepared(
            prepared,
            inputs.anchor_token_ids,
            1.0,
            0.8,
            torch.Generator().manual_seed(123),
        )
        assert lattice.call_count == 1


@pytest.mark.parametrize("schedule", ["parallel", "autoregressive"])
@pytest.mark.parametrize("accepted_count", [0, 1, 3])
def test_commit_tracks_confirmed_and_materialized_history(schedule, accepted_count):
    torch.manual_seed(31)
    model = (
        LegoSpecModel(config()).eval()
        if schedule == "autoregressive"
        else make_model("residual_corrector")
    )
    shared = components(model.config)
    prompt = torch.tensor([[1, 2, 3]])
    hidden_width = len(model.target_layer_ids) * model.config.hidden_size
    history = torch.randn(1, 3, hidden_width)
    state = model.prefill(prompt, history, 4, shared_ops=shared)
    assert state.confirmed_length == 3
    assert state.materialized_length == (3 if schedule == "autoregressive" else 0)
    assert (state.pending_target_hidden_states is None) == (
        schedule == "autoregressive"
    )
    tokens, _ = model.propose(state, 0.0, 1.0, torch.Generator(), shared_ops=shared)
    assert state.materialized_length == state.confirmed_length == 3
    assert state.pending_target_hidden_states is None
    verified = torch.randn(1, model.block_size, hidden_width)
    accepted = tokens[:accepted_count]
    model.commit(state, verified, accepted, 5, shared_ops=shared)
    confirmed = 4 + accepted_count
    assert state.confirmed_length == confirmed
    assert state.materialized_length == (
        confirmed if schedule == "autoregressive" else 3
    )
    if schedule == "parallel":
        torch.testing.assert_close(
            state.pending_target_hidden_states, verified[:, : 1 + accepted_count]
        )
        assert state.pending_position_ids.tolist() == [list(range(3, confirmed))]
    actual, q = model.propose(state, 0.0, 1.0, torch.Generator(), shared_ops=shared)
    assert state.materialized_length == state.confirmed_length
    assert state.pending_target_hidden_states is None
    assert state.pending_position_ids is None
    full_prompt = torch.tensor([prompt[0].tolist() + [4] + accepted])
    full_history = torch.cat((history, verified[:, : 1 + accepted_count]), 1)
    full = model.prefill(full_prompt, full_history, 5, shared_ops=shared)
    expected, expected_q = model.propose(
        full, 0.0, 1.0, torch.Generator(), shared_ops=shared
    )
    assert actual == expected
    torch.testing.assert_close(torch.stack(q), torch.stack(expected_q), rtol=0, atol=0)

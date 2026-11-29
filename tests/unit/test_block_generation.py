"""All Proposal heads use the same verifier and generation accounting."""

import pytest
import torch
from test_component_boundaries import tiny_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from legospec.inference.generate import generate


@pytest.mark.parametrize(
    "proposal", ["parallel", "rnn", "sequential_rnn", "residual_corrector"]
)
@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_block_generation_reproducible_and_budgeted(proposal, temperature):
    torch.manual_seed(42)
    draft = tiny_model(proposal)
    draft.mask_token_id = 0
    target = Qwen3ForCausalLM(
        Qwen3Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=4,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            vocab_size=31,
            eos_token_id=None,
            pad_token_id=0,
            _attn_implementation="sdpa",
        )
    ).eval()
    prompt = torch.tensor([[1, 2, 3, 4]])
    first = generate(target, draft, prompt, temperature=temperature, max_new_tokens=11)
    assert first == generate(
        target, draft, prompt, temperature=temperature, max_new_tokens=11
    )
    assert len(first["generated_ids"]) == 11
    assert (
        first["terminal_tokens_outside_cycles"]
        + sum(c["committed_tokens"] for c in first["cycles"])
        == 11
    )
    assert all(0 <= c["accepted_draft_tokens"] <= 3 for c in first["cycles"])
    if temperature == 0:
        expected = target.generate(
            prompt, max_new_tokens=11, do_sample=False, pad_token_id=0
        )
        assert first["generated_ids"] == expected[0, 4:].tolist()
    assert generate(target, draft, prompt, max_new_tokens=0)["generated_ids"] == []


@pytest.mark.parametrize("autoregressive", [False, True])
def test_model_generation_state_is_request_local(autoregressive):
    from transformers import DynamicCache

    from legospec import LegoSpecModel
    from legospec.inference.hf import TargetFeatures
    from legospec.modeling.draft import SharedOps

    if autoregressive:
        from test_composable_eagle3 import config, target_model

        c = config()
        draft, target = LegoSpecModel(c).eval(), target_model(c)
    else:
        draft = tiny_model("rnn")
        draft.mask_token_id = 0
        target = Qwen3ForCausalLM(
            Qwen3Config(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=31,
                eos_token_id=None,
                pad_token_id=0,
                _attn_implementation="sdpa",
            )
        ).eval()
    expected_schedule = "autoregressive" if autoregressive else "parallel"
    assert draft.backbone_schedule == expected_schedule
    assert draft.backbone.backbone_schedule == expected_schedule
    shared = SharedOps(target.get_input_embeddings(), target.get_output_embeddings())
    capture = TargetFeatures(target, draft.target_layer_ids)
    weight_keys = tuple(draft.state_dict())

    def start(ids):
        _, features = capture.forward(ids, DynamicCache())
        return draft.prefill(ids, features, 5, shared_ops=shared)

    def propose(state):
        return draft.propose(
            state,
            1.0,
            0.9,
            torch.Generator().manual_seed(123),
            shared_ops=shared,
        )

    try:
        prompt = torch.tensor([[1, 2, 3]])
        isolated = start(prompt)
        isolated_tokens, isolated_probs = propose(isolated)
        _, verified = capture.forward(
            torch.tensor([[1, 2, 3, 5] + isolated_tokens]),
            DynamicCache(),
        )
        # Target features for the confirmed anchor, with all proposal tokens rejected.
        confirmed = verified[:, 3:4]
        draft.commit(isolated, confirmed, [], 6, shared_ops=shared)
        expected_tokens, expected_probs = propose(isolated)

        first, other = start(prompt), start(torch.tensor([[4, 3, 2, 1]]))
        assert first is not other and first.backbone_state is not other.backbone_state
        tokens, probs = propose(first)
        propose(other)
        assert tokens == isolated_tokens
        torch.testing.assert_close(torch.stack(probs), torch.stack(isolated_probs))
        draft.commit(first, confirmed, [], 6, shared_ops=shared)
        actual_tokens, actual_probs = propose(first)
        assert actual_tokens == expected_tokens
        torch.testing.assert_close(
            torch.stack(actual_probs), torch.stack(expected_probs)
        )
        assert tuple(draft.state_dict()) == weight_keys
    finally:
        capture.close()

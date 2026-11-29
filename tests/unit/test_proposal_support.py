"""Selector and corrector own distinct parameters and probability supports."""

import pytest
import torch
from test_component_boundaries import tiny_model

from legospec import LegoSpecConfig, LegoSpecModel
from legospec.modeling.draft.proposal.corrector import ResidualCorrectorProposal
from legospec.modeling.draft.proposal.selector import SelectorProposal


@pytest.mark.parametrize(
    "kind,cls,prefix,loss",
    [
        ("selector", SelectorProposal, "candidate_selector", "selector_losses"),
        (
            "residual_corrector",
            ResidualCorrectorProposal,
            "residual_corrector",
            "corrector_losses",
        ),
    ],
)
def test_type_owns_support_and_parameter_namespace(kind, cls, prefix, loss, tmp_path):
    model = tiny_model(kind)
    assert type(model.proposal) is cls
    assert not hasattr(model.proposal, "full_vocab_residual")
    assert set(model.proposal._modules) == {prefix}
    assert model.config.composable_config["objective"]["type"] == loss
    assert "selector_mode" not in model.config.composable_config["proposal"]
    keys = {key for key in model.state_dict() if key.startswith("proposal.")}
    assert keys and all(key.startswith(f"proposal.{prefix}.") for key in keys)
    model.save_pretrained(tmp_path)
    restored, info = LegoSpecModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert type(restored.proposal) is cls
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)


def test_candidate_only_vs_full_vocab_and_uncovered_predecessor():
    selector = tiny_model("selector").proposal
    corrector = tiny_model("residual_corrector").proposal
    # Negative correction can make an outside-top-K token win for the corrector.
    base = torch.tensor([[[5.0, 4.0, 3.0, 2.0], [5.0, 4.0, 3.0, 2.0]]])
    candidates = torch.tensor([[[0, 1], [0, 1]]])
    delta = torch.full((1, 2, 2, 2), -10.0)
    from types import SimpleNamespace

    prepared = SimpleNamespace(
        base_logits=base, candidate_ids=candidates, candidate_deltas=delta
    )
    scores, support = selector.score_step(prepared, 0, torch.tensor([3]))
    full, full_support = corrector.score_step(prepared, 0, torch.tensor([3]))
    assert full_support is None
    assert support.tolist() == [[0, 1]]
    assert support.gather(-1, scores.argmax(-1, keepdim=True)).item() == 0
    assert full.argmax(-1).item() == 2
    torch.testing.assert_close(full[..., 2:], base[:, 0, 2:], rtol=0, atol=0)
    # A sampled predecessor outside the prior candidate set removes correction.
    full, _ = corrector.score_step(prepared, 1, torch.tensor([2]))
    torch.testing.assert_close(full, base[:, 1], rtol=0, atol=0)
    assert torch.all(full.softmax(-1) > 0)


@pytest.mark.parametrize("kind", ["selector", "residual_corrector"])
def test_no_mode_switch_or_cross_named_loss(kind):
    config = tiny_model(kind).config.to_dict()
    config["composable_config"]["proposal"]["selector_mode"] = "full_vocab_residual"
    with pytest.raises(ValueError, match="unknown field"):
        LegoSpecConfig(**config)
    config["composable_config"]["proposal"].pop("selector_mode")
    config["composable_config"]["objective"]["type"] = (
        "selector_losses" if kind == "residual_corrector" else "corrector_losses"
    )
    with pytest.raises(ValueError, match="requires objective.type"):
        LegoSpecConfig(**config)


@pytest.mark.parametrize("kind", ["selector", "residual_corrector"])
def test_transition_parameters_remain_on_adamw(kind):
    from legospec.training.optim.optimizer import register_optimizer_parameters

    model = tiny_model(kind)
    _, specs = register_optimizer_parameters(model)
    proposal_specs = [spec for spec in specs if spec.name.startswith("proposal.")]
    assert len(proposal_specs) == 3
    assert all(spec.optimizer == "adamw" for spec in proposal_specs)

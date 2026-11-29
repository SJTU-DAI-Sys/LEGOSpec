"""Held-out validation, distributed counting, and midpoint checkpoint regressions."""

import random
from types import SimpleNamespace

import numpy as np
import torch

from legospec.modeling.draft.objective.outputs import ObjectiveOutput, RatioTerms
from legospec.training.logger.logging import TrainingMetricAccumulator
from legospec.training.runtime.state import Phase, RunState, TrainingSession


def output(value=2.0):
    value = torch.tensor(value)
    return ObjectiveOutput(
        value,
        RatioTerms(value, torch.tensor(1.0)),
        {
            "hard_label/token_accuracy": RatioTerms(
                torch.tensor(3.0), torch.tensor(4.0)
            ),
            "expected_accept_len": RatioTerms(torch.tensor(5.0), torch.tensor(1.0)),
            "hard_label/block_accepted_length": RatioTerms(
                torch.tensor(2.0), torch.tensor(1.0)
            ),
        },
        {"supervised_tokens": torch.tensor(4.0)},
    )


def test_replicated_and_padded_rows_do_not_inflate_metrics():
    metrics = TrainingMetricAccumulator()
    # Four TP=2 replicas: two unique rows; the last row in a partial batch is padding.
    for replica in range(4):
        for rank in range(2):
            metrics.update(output(2.0 + rank), weight=float(replica == 0))
            metrics.update(output(4.0), weight=float(replica == 0 and rank == 0))
    reduced = metrics.reduce()
    assert reduced["supervised_tokens"] == 12
    assert reduced["objective/loss"] == 3
    assert reduced["hard_label/token_accuracy"] == 0.75


def test_validation_restores_modes_rng_and_cursor_and_deduplicates(
    tmp_path, monkeypatch
):
    from legospec.training.runtime import validation

    model = torch.nn.Sequential(torch.nn.Linear(1, 1), torch.nn.Dropout(0.1))
    model[1].eval()
    modes = [m.training for m in model.modules()]
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    model[0].weight.grad = torch.ones_like(model[0].weight)
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)
    expected = (random.random(), np.random.rand(), torch.rand(1))
    random.seed(17)
    np.random.seed(17)
    torch.manual_seed(17)

    class Loader:
        dataset = (0, 1)
        generator = torch.Generator().manual_seed(42)

        def __iter__(self):
            yield {"_anchor_epoch": 0}

    calls, logged = [], []

    def forward(session, batch, **kwargs):
        assert not model.training and not torch.is_grad_enabled()
        assert kwargs == {"collect_detailed_metrics": True, "validation": True}
        random.random()
        np.random.rand()
        torch.rand(5)
        calls.append(batch["_anchor_epoch"])
        return output()

    monkeypatch.setattr(validation, "compute_step", forward)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    session = TrainingSession(
        SimpleNamespace(seed=42, output_dir=str(tmp_path)),
        [Phase("train", 0, 3)],
        fsdp_model=model,
        val_dataloader=Loader(),
        tracker=SimpleNamespace(log=lambda payload, **kw: logged.append(payload)),
    )
    session.planned_window_denominators = {"sentinel": 123}
    validation.validate(session)
    validation.validate(session)
    assert calls == [0] and session.state == RunState()
    assert session.planned_window_denominators == {"sentinel": 123}
    assert [m.training for m in model.modules()] == modes
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, weights[k])
    assert model[0].weight.grad.item() == 1
    assert random.random() == expected[0] and np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(1), expected[2])
    assert logged[0]["val/samples"] == 2
    assert logged[0]["val/teacher_forced_expected_accept_len"] == 5
    assert len((tmp_path / "validation.jsonl").read_text().splitlines()) == 1


def test_midpoint_save_with_accumulation_epoch_validation_and_tail(monkeypatch):
    from legospec.training.execution import step, windows
    from legospec.training.optim import optimizer
    from legospec.training.runtime import runner, validation

    parameter = torch.nn.Parameter(torch.tensor(1.0))

    class Optimizer:
        def step(self):
            parameter.grad = None
            return 0.0

    monkeypatch.setattr(optimizer, "normalize_accumulated_gradients", lambda *a: None)
    monkeypatch.setattr(runner, "enter_phase", lambda *a: None)
    monkeypatch.setattr(windows, "prepare_optimizer_window", lambda *a: None)
    monkeypatch.setattr(
        step,
        "compute_step",
        lambda *a, **kw: ObjectiveOutput(
            parameter, RatioTerms(parameter, torch.tensor(1.0))
        ),
    )
    vals, saves = [], []

    def validate(session):
        value = session.state.optimizer_step
        if not vals or vals[-1] != value:
            vals.append(value)

    monkeypatch.setattr(validation, "validate", validate)
    session = TrainingSession(
        SimpleNamespace(
            accumulation_steps=2,
            log_interval=1000,
            save_strategy="midpoint",
            save_interval=1,
            save_every_epoch=True,
            val_interval=2,
            final_save=True,
        ),
        [Phase("train", 0, 3)],
        optimizer=Optimizer(),
        tracker=SimpleNamespace(log=lambda *a, **kw: None),
        val_dataloader=[0],
        steps_per_epoch=3,
        total_steps=5,
    )
    runner.run_draft(
        session,
        batch_source=lambda s, p: iter(range(p.batch_count(s.steps_per_epoch))),
        save=lambda s, name: saves.append((s.state.optimizer_step, name)),
        log=lambda *a: None,
    )
    assert [value for value, name in saves] == [3, 5]
    assert saves[-1][1] == "final"
    assert vals == [0, 2, 3, 4, 5]
    assert session.state.global_step == 9


def test_validation_loader_keeps_tail_and_masks_duplicate_tp_row(monkeypatch):
    from datasets import Dataset

    from legospec.training.data import loader

    rows = [
        {
            "input_ids": [list(range(24))],
            "loss_mask": [[1] * 24],
            "attention_mask": [[1] * 24],
        }
        for _ in range(3)
    ]
    monkeypatch.setattr(
        loader,
        "_build_processed_dataset",
        lambda *a, **kw: Dataset.from_list(rows).with_format("torch"),
    )
    monkeypatch.setattr(loader.dist, "get_rank", lambda *a: 0)
    monkeypatch.setattr(loader.dist, "barrier", lambda: None)
    monkeypatch.setattr(loader.dist, "get_world_size", lambda *a: 1)
    monkeypatch.setattr(loader, "get_draft_sp_group", lambda: None)
    monkeypatch.setattr(loader, "get_sp_ulysses_group", lambda: None)
    args = SimpleNamespace(
        val_data_path="val",
        block_size=8,
        batch_size=2,
        shard_draft_by_tp=True,
        pad_to_max_length=False,
        seed=42,
    )
    batches = list(loader.build_validation_loader(args, None))
    assert [b["_validation_keep"].tolist() for b in batches] == [
        [True, True],
        [True, False],
    ]
    assert all(b["_anchor_epoch"] == 0 for b in batches)

"""Held-out forwards and additive metrics using the resident training models."""

import json
from pathlib import Path

import torch
import torch.distributed as dist

from legospec.distributed import get_dp_group
from legospec.training.execution.step import compute_step
from legospec.training.logger.logging import TrainingMetricAccumulator
from legospec.training.runtime.checkpoint import capture_rng_state, restore_rng_state


def validate(session):
    """Preserve training RNG/modes and count replicated or padded rows once."""
    loader = session.val_dataloader
    step = session.state.optimizer_step
    if loader is None or session.last_validation_step == step:
        return
    rng = capture_rng_state()
    modes = {module: module.training for module in session.fsdp_model.modules()}
    metrics = TrainingMetricAccumulator()
    try:
        session.fsdp_model.eval()
        loader.generator.manual_seed(session.args.seed)
        with torch.no_grad():
            for batch in loader:
                output = compute_step(
                    session, batch, collect_detailed_metrics=True, validation=True
                )
                if session.tp_draft_rank is None:
                    include = not dist.is_initialized() or dist.get_rank() == 0
                else:
                    include = dist.get_rank(get_dp_group()) == 0 and bool(
                        batch["_validation_keep"][session.tp_draft_rank]
                    )
                metrics.update(output, weight=float(include))
                del output
        reduced = metrics.reduce(session.process_group)
        names = {
            "objective/loss": "loss",
            "hard_label/token_accuracy": "token_accuracy",
            "hard_label/block_accepted_length": "greedy_label_prefix_len",
            "expected_accept_len": "teacher_forced_expected_accept_len",
        }
        payload = {
            f"val/{names.get(name, name)}": float(value)
            for name, value in reduced.items()
        }
        payload.update({"val/samples": len(loader.dataset), "val/optimizer_step": step})
        session.tracker.log(payload, step=step)
        if not dist.is_initialized() or dist.get_rank() == session.coordinator_rank:
            path = Path(session.args.output_dir) / "validation.jsonl"
            with path.open("a") as stream:
                stream.write(json.dumps(payload) + "\n")
            print("validation " + json.dumps(payload), flush=True)
        session.last_validation_step = step
    finally:
        for module, training in modes.items():
            module.training = training
        restore_rng_state(rng)

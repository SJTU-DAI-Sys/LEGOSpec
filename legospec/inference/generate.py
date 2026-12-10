"""Reference LEGOSpec decoding with independent target and draft state."""

import time

import torch
from transformers import DynamicCache

from legospec.inference.hf import TargetFeatures
from legospec.modeling.draft import SharedOps
from legospec.modeling.draft.proposal.sampling import draw, probabilities, request_seed


def timestamp(device):
    """Synchronize GPU work at measurement boundaries only."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def verify(proposal_ids, q_rows, p_rows, temperature, generator):
    """Probabilistic p/q acceptance and positive p-q residual sampling."""
    for j, token in enumerate(proposal_ids):
        p, q = p_rows[j], q_rows[j]
        if temperature == 0:
            accepted = token == int(p.argmax())
        else:
            if q[token] <= 0:
                raise ValueError("Sampled proposal has zero probability")
            accepted = bool(
                torch.rand((), device=p.device, generator=generator)
                < torch.minimum(torch.ones_like(p[token]), p[token] / q[token])
            )
        if not accepted:
            residual = (p - q).clamp_min(0)
            if not torch.isfinite(residual).all() or residual.sum() <= 0:
                raise ArithmeticError("Invalid rejection residual")
            replacement = (
                int(p.argmax())
                if temperature == 0
                else draw(residual / residual.sum(), generator)
            )
            return j, replacement
    bonus = (
        int(p_rows[-1].argmax()) if temperature == 0 else draw(p_rows[-1], generator)
    )
    return len(proposal_ids), bonus


@torch.inference_mode()
def generate(
    target,
    draft,
    input_ids,
    sample_id="request",
    temperature=0.0,
    eos_ids=(),
    max_new_tokens=512,
    top_p=0.95,
    seed=42,
    *,
    measure_time=False,
):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Speculative inference requires one nonempty, unpadded prompt")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling setting")
    eos_ids = set(eos_ids or ())
    device = input_ids.device
    proposal_rng = torch.Generator(device=device).manual_seed(
        request_seed(sample_id, temperature, "proposal", seed)
    )
    verifier_rng = torch.Generator(device=device).manual_seed(
        request_seed(sample_id, temperature, "verifier", seed)
    )
    shared = SharedOps(target.get_input_embeddings(), target.get_output_embeddings())
    capture, cache = TargetFeatures(target, draft.target_layer_ids), DynamicCache()
    generated, cycles = [], []
    started = timestamp(device) if measure_time else 0.0
    prefilled = started
    try:
        if max_new_tokens:
            out, context = capture.forward(input_ids, cache, last_only=True)
            p = probabilities(out.logits[0, -1], temperature, top_p)
            anchor = int(p.argmax()) if temperature == 0 else draw(p, verifier_rng)
            position = input_ids.shape[1]
            if anchor not in eos_ids:
                state = draft.prefill(input_ids, context, anchor, shared_ops=shared)
            prefilled = timestamp(device) if measure_time else 0.0
            while len(generated) < max_new_tokens:
                if anchor in eos_ids:
                    generated.append(anchor)
                    break
                tokens, q_rows = draft.propose(
                    state, temperature, top_p, proposal_rng, shared_ops=shared
                )
                block = torch.tensor([[anchor] + tokens], device=device)
                verified, verified_hidden = capture.forward(block, cache)
                p_rows = [
                    probabilities(row, temperature, top_p) for row in verified.logits[0]
                ]
                accepted, next_anchor = verify(
                    tokens, q_rows, p_rows, temperature, verifier_rng
                )
                committed = [anchor] + tokens[:accepted]
                eos_at = next(
                    (i for i, token in enumerate(committed) if token in eos_ids), None
                )
                budget_left = max_new_tokens - len(generated)
                logical = len(committed)
                actual = committed[
                    : min(budget_left, eos_at + 1 if eos_at is not None else logical)
                ]
                terminal = eos_at is not None or logical > budget_left
                cycles.append(
                    {
                        "accepted_draft_tokens": accepted,
                        "proposed_draft_tokens": len(tokens),
                        "tau": 1 + accepted,
                        "committed_tokens": len(actual),
                        "censored": terminal,
                        "eos": eos_at is not None,
                        "budget_truncated": logical > budget_left,
                    }
                )
                generated.extend(actual)
                if terminal or len(generated) >= max_new_tokens:
                    break
                position += 1 + accepted
                rejected = cache.get_seq_length() - position
                if rejected:
                    cache.crop(-rejected)
                if next_anchor not in eos_ids:
                    draft.commit(
                        state,
                        verified_hidden,
                        tokens[:accepted],
                        next_anchor,
                        shared_ops=shared,
                    )
                anchor = next_anchor
        finished = timestamp(device) if measure_time else 0.0
        full = [cycle for cycle in cycles if not cycle["censored"]]
        result = {
            "generated_ids": generated,
            "cycles": cycles,
            "complete_cycles": len(full),
            "generated_tokens_total": len(generated),
            "terminal_tokens_outside_cycles": len(generated)
            - sum(c["committed_tokens"] for c in cycles),
            "tau": sum(c["tau"] for c in full) / len(full) if full else None,
            "accepted_draft_tokens": sum(c["accepted_draft_tokens"] for c in full)
            / len(full)
            if full
            else None,
            "committed_per_cycle": sum(c["committed_tokens"] for c in cycles)
            / len(cycles)
            if cycles
            else None,
        }
        if measure_time:
            result.update(
                prefill_seconds=prefilled - started,
                decode_seconds=finished - prefilled,
                total_seconds=finished - started,
                decode_generated_tokens=max(0, len(generated) - 1),
            )
        return result
    finally:
        capture.close()


@torch.inference_mode()
def target_generate(
    target,
    input_ids,
    sample_id="request",
    temperature=0.0,
    eos_ids=(),
    max_new_tokens=1024,
    top_p=0.95,
    seed=42,
    *,
    measure_time=False,
):
    """AR baseline with the same probability processing and stop semantics."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Inference requires one nonempty, unpadded prompt")
    if max_new_tokens < 0 or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid generation setting")
    device = input_ids.device
    generator = torch.Generator(device=device).manual_seed(
        request_seed(sample_id, temperature, "verifier", seed)
    )
    cache, generated = DynamicCache(), []
    started = timestamp(device) if measure_time else 0.0
    prefilled = started
    if max_new_tokens:
        output = target(
            input_ids=input_ids,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=False,
            logits_to_keep=1,
        )
        probs = probabilities(output.logits[0, -1], temperature, top_p)
        token = int(probs.argmax()) if temperature == 0 else draw(probs, generator)
        generated.append(token)
        prefilled = timestamp(device) if measure_time else 0.0
        while token not in eos_ids and len(generated) < max_new_tokens:
            output = target(
                input_ids=input_ids.new_tensor([[token]]),
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=False,
                logits_to_keep=1,
            )
            probs = probabilities(output.logits[0, -1], temperature, top_p)
            token = int(probs.argmax()) if temperature == 0 else draw(probs, generator)
            generated.append(token)
    finished = timestamp(device) if measure_time else 0.0
    result = {"generated_ids": generated, "generated_tokens_total": len(generated)}
    if measure_time:
        result.update(
            prefill_seconds=prefilled - started,
            decode_seconds=finished - prefilled,
            total_seconds=finished - started,
            decode_generated_tokens=max(0, len(generated) - 1),
        )
    return result

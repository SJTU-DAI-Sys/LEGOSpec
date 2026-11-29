"""Candidate-only selection: probability mass stays inside the top-K support."""

import torch

from legospec.modeling.draft.contracts import ProposalOutput
from legospec.modeling.draft.proposal.transition import LatticeProposal


class SelectorProposal(LatticeProposal):
    def __init__(self, config):
        super().__init__(config, transition_name="candidate_selector")

    def sample_candidates_parallel(
        self, base_logits, hidden_states, anchor_token_ids, temperature
    ):
        """Candidate-only distribution using a parallel score table."""
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        lattice, candidate_ids = self.parallel_lattice(
            base_logits, hidden_states, anchor_token_ids
        )
        scores = base_logits.gather(-1, candidate_ids)[..., None, :] + lattice
        row = torch.zeros_like(anchor_token_ids)
        tokens, probabilities = [], []
        k = candidate_ids.size(-1)
        for position in range(base_logits.size(-2)):
            selected_scores = (
                scores[:, position]
                .gather(1, row[:, None, None].expand(-1, 1, k))
                .squeeze(1)
            )
            probability = torch.softmax(
                selected_scores.float() / (temperature or 1.0), -1
            )
            row = (
                selected_scores.argmax(-1)
                if temperature == 0
                else torch.multinomial(probability, 1).squeeze(-1)
            )
            tokens.append(candidate_ids[:, position].gather(1, row[:, None]).squeeze(1))
            probabilities.append(probability)
        return torch.stack(tokens, -1), torch.stack(probabilities, -2), candidate_ids

    def forward(self, features, context, shared_ops):
        if context.inputs.mode == "features":
            return super().forward(features, context, shared_ops)
        draft_hidden_states = self.prediction_hidden(features, context)
        base_logits = self.project_rows(
            shared_ops.lm_head, draft_hidden_states, context
        )
        output = ProposalOutput(
            draft_hidden_states,
            base_logits=base_logits,
            draft_state=features.draft_state,
        )
        candidate_logits, candidate_ids = base_logits.topk(
            self.candidate_selector.top_k, dim=-1
        )
        if context.inputs.mode == "sample":
            tokens, draft_probabilities, _ = self.sample_candidates_parallel(
                base_logits=base_logits.flatten(0, 1),
                hidden_states=draft_hidden_states.flatten(0, 1),
                anchor_token_ids=context.inputs.anchor_token_ids.flatten(),
                temperature=context.inputs.temperature,
            )
            output.draft_token_ids = tokens.reshape(draft_hidden_states.shape[:-1])
            draft_probabilities = draft_probabilities.reshape_as(candidate_logits)
            output.draft_probabilities = base_logits.new_zeros(
                base_logits.shape, dtype=torch.float32
            ).scatter(-1, candidate_ids, draft_probabilities)
        else:
            if context.inputs.previous_token_ids is None:
                raise ValueError("Selector scoring requires previous_token_ids")
            delta, candidate_ids = self.candidate_corrections(
                base_logits,
                draft_hidden_states,
                context.inputs.previous_token_ids,
                candidate_ids,
            )
            unary = (
                candidate_logits.detach() if self.stop_gradient else candidate_logits
            )
            output.candidate_logits = unary.float() + delta.float()
        if context.inputs.mode == "sample":
            output.draft_logits = output.draft_probabilities.log() * (
                context.inputs.temperature or 1.0
            )
        output.candidate_ids = candidate_ids
        return output

    def score_step(self, prepared, position, previous_token_ids):
        candidates, delta = self.step_correction(prepared, position, previous_token_ids)
        base = prepared.base_logits[..., position, :]
        return base.gather(-1, candidates).float() + delta.float(), candidates

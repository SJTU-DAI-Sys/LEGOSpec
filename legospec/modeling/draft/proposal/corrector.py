"""Full-vocabulary proposal with sparse predecessor-conditioned residuals."""

import torch

from legospec.modeling.draft.contracts import ProposalOutput
from legospec.modeling.draft.proposal.transition import LatticeProposal


class ResidualCorrectorProposal(LatticeProposal):
    def __init__(self, config):
        super().__init__(config, transition_name="residual_corrector")

    def full_vocab_logits(
        self, base_logits, hidden_states, predecessor_ids, candidate_ids=None
    ):
        delta, candidate_ids = self.candidate_corrections(
            base_logits, hidden_states, predecessor_ids, candidate_ids
        )
        return base_logits.float().scatter_add(
            -1, candidate_ids, delta.float()
        ), candidate_ids

    def sample_full_vocab(
        self,
        base_logits,
        hidden_states,
        anchor_token_ids,
        temperature,
        *,
        return_distributions=True,
    ):
        """Sample actual full-vocabulary conditionals along the generated path."""
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if not return_distributions and temperature != 0:
            raise ValueError(
                "Token-only full-vocabulary sampling requires greedy temperature=0"
            )
        # All transition scores are ready before the first random draw. The
        # remaining loop only gathers rows, normalizes, and selects tokens.
        lattice, candidate_ids = self.parallel_lattice(
            base_logits, hidden_states, anchor_token_ids
        )
        previous = anchor_token_ids
        tokens, logits, probabilities = [], [], []
        k = candidate_ids.size(-1)
        for position in range(base_logits.size(-2)):
            if position == 0:
                delta = lattice[:, position, 0]
            else:
                matches = candidate_ids[:, position - 1] == previous[:, None]
                row_index = matches.long().argmax(-1)
                delta = (
                    lattice[:, position]
                    .gather(1, row_index[:, None, None].expand(-1, 1, k))
                    .squeeze(1)
                )
                delta = torch.where(
                    matches.any(-1)[:, None], delta, torch.zeros_like(delta)
                )
            if not return_distributions:
                # Logging consumes only greedy IDs. Bound the temporary score
                # row and never retain vocabulary logits/probabilities per slot.
                token = torch.cat(
                    [
                        base_logits[start : start + 64, position]
                        .float()
                        .scatter_add(
                            -1,
                            candidate_ids[start : start + 64, position],
                            delta[start : start + 64].float(),
                        )
                        .argmax(-1)
                        for start in range(0, max(1, base_logits.size(0)), 64)
                    ]
                )
                tokens.append(token)
                previous = token
                continue
            row = (
                base_logits[:, position]
                .float()
                .scatter_add(-1, candidate_ids[:, position], delta.float())
            )
            probability = torch.softmax(row / (temperature or 1.0), -1)
            token = (
                row.argmax(-1)
                if temperature == 0
                else torch.multinomial(probability, 1).squeeze(-1)
            )
            tokens.append(token)
            logits.append(row)
            probabilities.append(probability)
            previous = token
        return (
            torch.stack(tokens, -1),
            torch.stack(logits, -2) if return_distributions else None,
            torch.stack(probabilities, -2) if return_distributions else None,
        )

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
        if context.inputs.mode == "sample":
            if context.inputs.anchor_token_ids is None:
                raise ValueError(
                    "Residual corrector sampling requires anchor_token_ids"
                )
            shape = draft_hidden_states.shape[:-1]
            tokens, logits, probabilities = self.sample_full_vocab(
                base_logits.flatten(0, 1),
                draft_hidden_states.flatten(0, 1),
                context.inputs.anchor_token_ids.flatten(),
                context.inputs.temperature,
            )
            output.draft_token_ids = tokens.reshape(shape)
            output.draft_logits = logits.reshape(*shape, -1)
            output.draft_probabilities = probabilities.reshape(*shape, -1)
        else:
            if context.inputs.previous_token_ids is None:
                raise ValueError(
                    "Residual corrector scoring requires previous_token_ids"
                )
            output.draft_logits, output.candidate_ids = self.full_vocab_logits(
                base_logits,
                draft_hidden_states,
                context.inputs.previous_token_ids,
            )
        # candidate_logits deliberately stays None: generic verifier and
        # accuracy code must consume the full-vocabulary draft_logits.
        return output

    def score_step(self, prepared, position, previous_token_ids):
        candidates, delta = self.step_correction(prepared, position, previous_token_ids)
        base = prepared.base_logits[..., position, :]
        return base.float().scatter_add(-1, candidates, delta.float()), None

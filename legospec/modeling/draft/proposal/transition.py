"""Low-rank candidate transitions shared by selection and residual correction."""

from __future__ import annotations

import torch
from torch import nn

from legospec.modeling.draft.proposal.parallel import ParallelProposal


class CandidateTransitions(nn.Module):
    """Low-rank transition scorer used to select a coherent token path."""

    def __init__(
        self,
        *,
        hidden_size: int,
        vocab_size: int,
        state_rank: int,
        top_k: int,
        initializer_range: float,
    ) -> None:
        super().__init__()
        if state_rank < 1:
            raise ValueError("Transition rank must be >= 1")
        if top_k < 1 or top_k > vocab_size:
            raise ValueError(
                "Transition top_k must be in [1, vocab_size], got "
                f"{top_k} for vocab_size={vocab_size}"
            )
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Parameter(
            torch.empty(int(vocab_size), int(state_rank))
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(int(vocab_size), int(state_rank))
        )
        self.hidden_projection = nn.Linear(
            int(hidden_size),
            int(state_rank),
            bias=False,
        )
        nn.init.normal_(self.predecessor_codebook, std=initializer_range)
        # The transition must start as a no-op so a fresh transition scorer is
        # numerically identical to the unary DFlash proposal. The successor
        # factor learns first; the other bilinear factors receive signal once it
        # becomes non-zero.
        nn.init.zeros_(self.successor_codebook)

    def score_candidates(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        predecessor_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Add low-rank predecessor transitions to a candidate set's logits."""

        predecessor = self.predecessor_codebook[predecessor_ids]
        successor = self.successor_codebook[candidate_ids]
        context = predecessor * self.hidden_projection(hidden_states)
        transition = torch.einsum("...r,...kr->...k", context, successor)
        return unary_logits + transition

    def build_lattice(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Build SGLang's K-by-K transition lattice for every proposal slot."""

        predecessor_ids = torch.cat(
            [
                anchor_token_ids[:, None, None].expand(-1, 1, self.top_k),
                candidate_ids[:, :-1],
            ],
            dim=1,
        )
        predecessor = self.predecessor_codebook[predecessor_ids]
        successor = self.successor_codebook[candidate_ids]
        context = predecessor * self.hidden_projection(hidden_states)[:, :, None]
        return unary_logits[:, :, None] + torch.einsum(
            "blpr,blcr->blpc",
            context,
            successor,
        )

    def greedy_path(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Walk the candidate lattice for the local greedy inference helper."""

        path, _ = self.select_path(
            candidate_ids=candidate_ids,
            unary_logits=unary_logits,
            hidden_states=hidden_states,
            anchor_token_ids=anchor_token_ids,
            temperature=0.0,
        )
        return path

    def select_path(
        self,
        *,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        temperature: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Walk greedily or sample from each predecessor-conditioned row.

        For sampling, the returned rows are the sparse proposal distribution
        consumed by lossless speculative rejection sampling.
        """

        if temperature < 0:
            raise ValueError(f"temperature must be non-negative, got {temperature}")

        predecessor_ids = anchor_token_ids
        path = []
        probability_rows = []
        for position in range(candidate_ids.shape[1]):
            scores = self.score_candidates(
                candidate_ids=candidate_ids[:, position],
                unary_logits=unary_logits[:, position],
                hidden_states=hidden_states[:, position],
                predecessor_ids=predecessor_ids,
            )
            if temperature > 0:
                probabilities = torch.softmax(scores.float() / temperature, dim=-1)
                selected = torch.multinomial(probabilities, 1)
                probability_rows.append(probabilities)
            else:
                selected = scores.argmax(dim=-1, keepdim=True)
            predecessor_ids = candidate_ids[:, position].gather(1, selected)[:, 0]
            path.append(predecessor_ids)
        return (
            torch.stack(path, dim=1),
            torch.stack(probability_rows, dim=1) if probability_rows else None,
        )

    def reset_draft_parameters(self):
        nn.init.zeros_(self.successor_codebook)


class LatticeProposal(ParallelProposal):
    """Prepare block-local transition tables for both proposal distributions."""

    def __init__(self, config, *, transition_name):
        super().__init__(config)
        recipe = config.composable_config["proposal"]
        self.add_module(
            transition_name,
            CandidateTransitions(
                hidden_size=config.hidden_size,
                vocab_size=config.vocab_size,
                state_rank=int(recipe.get("rank", 256)),
                top_k=int(recipe.get("top_k", 16)),
                initializer_range=config.initializer_range,
            ),
        )
        self.transition_name = transition_name
        self.stop_gradient = bool(recipe.get("stop_gradient", False))

    @property
    def transitions(self):
        return getattr(self, self.transition_name)

    def parallel_lattice(
        self, base_logits, hidden_states, anchor_token_ids, candidate_ids=None
    ):
        """Compute every slot's K-by-K delta table before any path selection.

        Row p of slot i is conditioned on candidate p of slot i-1. Slot zero
        has a known anchor instead, repeated across rows. No sampled token is
        needed to construct the table, and no vocabulary-sized predecessor
        expansion or predecessor-conditioned rescoring is used.
        """
        if base_logits.ndim < 3 or base_logits.size(-2) < 1:
            raise ValueError(
                "Transition lattice requires a non-empty complete block of slots"
            )
        if candidate_ids is None:
            candidate_ids = base_logits.topk(self.transitions.top_k, dim=-1).indices
        hidden = hidden_states.detach() if self.stop_gradient else hidden_states
        slots, k = candidate_ids.shape[-2:]
        # Zero unary extracts transition deltas without BF16 subtraction or
        # double addition. The shared scorer projects all slots in one call.
        delta = self.transitions.build_lattice(
            candidate_ids=candidate_ids.reshape(-1, slots, k),
            unary_logits=base_logits.new_zeros(candidate_ids.shape).reshape(
                -1, slots, k
            ),
            hidden_states=hidden.reshape(-1, slots, hidden.size(-1)),
            anchor_token_ids=anchor_token_ids.reshape(-1),
        )
        return delta.reshape(*candidate_ids.shape, k), candidate_ids

    @staticmethod
    def predecessor_rows(candidate_ids, predecessor_ids):
        """Locate true predecessors in the *previous* slot's candidate set."""
        k = candidate_ids.size(-1)
        known_anchor = predecessor_ids[..., :1, None].expand(
            *candidate_ids.shape[:-2], 1, k
        )
        previous_candidates = torch.cat(
            (known_anchor, candidate_ids[..., :-1, :]), dim=-2
        )
        matches = previous_candidates == predecessor_ids[..., None]
        return matches.long().argmax(-1), matches.any(-1)

    def candidate_corrections(
        self, base_logits, hidden_states, predecessor_ids, candidate_ids=None
    ):
        """Gather precomputed rows; missing predecessors use zero correction.

        This scoring API consumes complete blocks, matching parallel inference.
        A current gold label outside top-K remains supervised. A predecessor
        outside the previous top-K removes only that slot's transition correction.
        """
        lattice, candidate_ids = self.parallel_lattice(
            base_logits,
            hidden_states,
            predecessor_ids[..., 0],
            candidate_ids,
        )
        rows, covered = self.predecessor_rows(candidate_ids, predecessor_ids)
        k = candidate_ids.size(-1)
        delta = lattice.gather(
            -2, rows[..., None, None].expand(*rows.shape, 1, k)
        ).squeeze(-2)
        delta = torch.where(covered[..., None], delta, torch.zeros_like(delta))
        return delta, candidate_ids

    def prepare(self, features, context, shared_ops):
        prepared = super().prepare(features, context, shared_ops)
        prepared.candidate_deltas, prepared.candidate_ids = self.parallel_lattice(
            prepared.base_logits,
            prepared.hidden_states,
            context.inputs.anchor_token_ids,
        )
        return prepared

    def step_correction(self, prepared, position, previous_token_ids):
        candidates = prepared.candidate_ids[..., position, :]
        lattice = prepared.candidate_deltas[..., position, :, :]
        if position == 0:
            delta = lattice[..., 0, :]
        else:
            matches = (
                prepared.candidate_ids[..., position - 1, :]
                == previous_token_ids[..., None]
            )
            row = matches.long().argmax(-1)
            delta = lattice.gather(
                -2, row[..., None, None].expand(*row.shape, 1, candidates.size(-1))
            ).squeeze(-2)
            delta = torch.where(
                matches.any(-1)[..., None], delta, torch.zeros_like(delta)
            )
        return candidates, delta

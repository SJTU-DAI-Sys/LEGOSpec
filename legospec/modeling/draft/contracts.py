"""Messages exchanged by draft components."""

from dataclasses import dataclass
from typing import Optional

import torch

from .backbone.autoregressive import AutoregressiveState
from .backbone.state import DraftState


@dataclass
class DraftInputs:
    """Raw selected target features [N,S,T*D] or [N,S,T,D], embeddings [N,A*Q,D].

    Training may supply input_ids instead of draft_embeddings. The model builds
    schedule-specific inputs; mask_token_id overrides the model mask for training.

    anchor_positions and context_position_ids are absolute; persistent state
    accepts only newly confirmed context. previous_token_ids has shape [N,A,B].
    """

    target_hidden_states: torch.Tensor
    draft_embeddings: torch.Tensor | None
    anchor_positions: torch.Tensor
    block_keep_mask: torch.Tensor
    context_position_ids: Optional[torch.Tensor] = None
    context_valid_mask: Optional[torch.Tensor] = None
    document_ids: Optional[torch.Tensor] = None
    anchor_document_ids: Optional[torch.Tensor] = None
    previous_token_ids: Optional[torch.Tensor] = None
    anchor_token_ids: Optional[torch.Tensor] = None
    draft_state: Optional[DraftState] = None
    mode: str = "teacher_forcing"
    temperature: float = 0.0
    prediction_mask: Optional[torch.Tensor] = None
    collect_indexer_teacher: bool = False
    selection: Optional["SelectionView"] = None
    # Execution metadata only: does not change the module recipe/weights.
    packed_plan: Optional[object] = None
    projection_rows: Optional[object] = None
    input_ids: torch.Tensor | None = None
    mask_token_id: int | None = None


@dataclass(frozen=True)
class SelectionView:
    indices: torch.Tensor
    selected_positions: torch.Tensor
    selected_valid: torch.Tensor
    scores: torch.Tensor
    context_positions: torch.Tensor
    context_documents: torch.Tensor
    context_valid: torch.Tensor
    anchor_valid: torch.Tensor
    chunk_size: int = 16


@dataclass(frozen=True)
class IndexerAux:
    numerator: torch.Tensor
    denominator: torch.Tensor


@dataclass
class ContextOutput:
    context_hidden_states: list[torch.Tensor]
    inputs: DraftInputs


@dataclass
class BackboneOutput:
    """Backbone features before proposal scoring.

    Autoregressive rollout retains raw feedback hidden [N,A,B-1,D]; parallel
    output has final norm applied and includes anchor slots [N,A*B,D]. The model
    owns these layouts and score applies the schedule's output normalization.
    """

    draft_hidden_states: torch.Tensor
    draft_state: Optional[DraftState] = None
    indexer_aux: Optional[IndexerAux] = None


@dataclass
class ProposalOutput:
    draft_hidden_states: torch.Tensor
    draft_logits: Optional[torch.Tensor] = None
    base_logits: Optional[torch.Tensor] = None
    draft_token_ids: Optional[torch.Tensor] = None
    draft_probabilities: Optional[torch.Tensor] = None
    candidate_ids: Optional[torch.Tensor] = None
    candidate_logits: Optional[torch.Tensor] = None
    backbone_hidden_states: Optional[torch.Tensor] = None
    draft_state: Optional[DraftState] = None
    indexer_aux: Optional[IndexerAux] = None


@dataclass
class SharedOps:
    embed_tokens: torch.nn.Module
    lm_head: torch.nn.Module


@dataclass
class PreparedProposal:
    """Per-block inference work; never shared between requests or blocks."""

    hidden_states: torch.Tensor
    base_logits: torch.Tensor | None = None
    candidate_ids: torch.Tensor | None = None
    candidate_deltas: torch.Tensor | None = None
    recurrent_state: torch.Tensor | None = None


@dataclass
class GenerationState:
    """Logical confirmation and physical draft-cache progress for one request.

    confirmed_length excludes the next anchor. materialized_length counts only
    confirmed history already injected into the draft cache, excluding temporary
    autoregressive proposals. Parallel commit queues confirmed features; propose
    consumes them once. Autoregressive commit materializes them immediately.
    """

    backbone_state: DraftState | AutoregressiveState
    confirmed_length: int
    anchor_token_id: int
    materialized_length: int = 0
    pending_target_hidden_states: torch.Tensor | None = None
    pending_position_ids: torch.Tensor | None = None
    proposal_cache_start: int = 0

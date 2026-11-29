"""Thin deployable orchestration of context, backbone and proposal."""

from dataclasses import replace
from types import SimpleNamespace

import torch
from transformers.models.qwen3.modeling_qwen3 import Qwen3PreTrainedModel

from legospec.modeling.draft.backbone import build_backbone
from legospec.modeling.draft.backbone.autoregressive import (
    AutoregressiveState,
    extend_autoregressive,
    rollout_autoregressive,
)
from legospec.modeling.draft.backbone.state import DraftState
from legospec.modeling.draft.configuration import LegoSpecConfig
from legospec.modeling.draft.context import build_context
from legospec.modeling.draft.contracts import (
    BackboneOutput,
    DraftInputs,
    GenerationState,
    ProposalOutput,
)
from legospec.modeling.draft.proposal import build_proposal
from legospec.modeling.draft.proposal.sampling import draw, probabilities


class LegoSpecModel(Qwen3PreTrainedModel):
    config_class = LegoSpecConfig
    method_config_key = "composable_config"
    _no_split_modules = ["Layer"]
    supports_gradient_checkpointing = True

    def __init__(self, config):
        super().__init__(config)
        recipe = config.composable_config
        self.backbone_schedule = recipe["backbone"].get("schedule", "parallel")
        self.target_layer_ids = recipe["context"]["target_layer_ids"]
        self.block_size = config.block_size
        self.mask_token_id = recipe.get("mask_token_id")
        execution = config.runtime_config()
        self.context = build_context(execution)
        self.backbone = build_backbone(execution)
        self.proposal = build_proposal(execution)
        self.post_init()
        for module in self.modules():
            reset = getattr(module, "reset_draft_parameters", None)
            if reset is not None:
                reset()

    def forward(self, inputs, *, shared_ops=None):
        features = self.forward_features(inputs, shared_ops=shared_ops)
        return self.score(features, inputs, shared_ops=shared_ops)

    def forward_features(self, inputs, *, shared_ops):
        """Compute block features without a vocabulary projection.

        Parallel features include the anchor and final norm. Autoregressive
        rollout features exclude the anchor and retain the raw feedback hidden;
        score applies their final norm, preserving the rollout computation.
        """
        if self.training and inputs.draft_state is not None:
            raise ValueError("Persistent inference state is not accepted in training")
        if inputs.draft_state is not None and inputs.anchor_positions.size(1) != 1:
            raise ValueError("Cached inference expects one current block per sample")
        if self.backbone_schedule == "autoregressive":
            valid = inputs.context_valid_mask
            if valid is None:
                valid = torch.ones_like(inputs.input_ids, dtype=torch.bool)
            hidden = self.forward_autoregressive(
                inputs.target_hidden_states,
                inputs.input_ids,
                valid,
                inputs.anchor_positions,
                shared_ops,
                packed_plan=inputs.packed_plan,
            )
            return BackboneOutput(hidden)
        if inputs.draft_embeddings is None:
            mask_token_id = (
                self.mask_token_id
                if inputs.mask_token_id is None
                else inputs.mask_token_id
            )
            noise = inputs.input_ids.new_full(
                (*inputs.anchor_positions.shape, self.block_size), mask_token_id
            )
            anchors = inputs.anchor_positions
            if inputs.packed_plan is not None:
                plan = inputs.packed_plan
                anchors = anchors + plan.context_offsets[plan.block_sample_ids][None]
            noise[..., 0] = inputs.input_ids.gather(1, anchors).masked_fill(
                ~inputs.block_keep_mask, mask_token_id
            )
            inputs = replace(
                inputs, draft_embeddings=shared_ops.embed_tokens(noise.flatten(1))
            )
        return self.backbone(self.context(inputs))

    def score(self, features, inputs=None, *, shared_ops):
        """Score precomputed features; training owns chunking and supervision."""
        if self.backbone_schedule == "autoregressive":
            if inputs is not None and inputs.mode == "features":
                output = ProposalOutput(features.draft_hidden_states)
            else:
                output = self.logits_from_hidden(
                    features.draft_hidden_states,
                    shared_ops,
                    projection_rows=None if inputs is None else inputs.projection_rows,
                )
        else:
            if inputs.mode not in ("features", "teacher_forcing", "sample"):
                raise ValueError("mode must be features, teacher_forcing, or sample")
            if inputs.temperature < 0:
                raise ValueError("temperature must be >= 0")
            output = self.proposal(features, SimpleNamespace(inputs=inputs), shared_ops)
        output.backbone_hidden_states = features.draft_hidden_states
        output.indexer_aux = features.indexer_aux
        return output

    @property
    def ttt_length(self):
        return self.block_size - 1

    def forward_autoregressive(
        self,
        target_hidden_states,
        input_ids,
        valid,
        anchor_positions,
        shared_ops,
        *,
        packed_plan=None,
    ):
        if self.backbone_schedule != "autoregressive":
            raise ValueError("forward_autoregressive requires EAGLE3")
        hidden = self.context.project(target_hidden_states)
        if packed_plan is not None:
            outputs = []
            for sample in range(packed_plan.num_samples):
                start, end = packed_plan.context_offsets[sample : sample + 2].tolist()
                anchors = anchor_positions[:, packed_plan.block_sample_ids == sample]
                # Every sample retains its own recurrent context and TTT state.
                outputs.append(
                    rollout_autoregressive(
                        self.backbone,
                        hidden[:, start:end],
                        input_ids[:, start:end],
                        valid[:, start:end],
                        shared_ops.embed_tokens,
                        anchors,
                    )
                )
            return torch.cat(outputs, dim=1)
        return rollout_autoregressive(
            self.backbone,
            hidden,
            input_ids,
            valid,
            shared_ops.embed_tokens,
            anchor_positions,
        )

    def logits_from_hidden(self, hidden, shared_ops, *, projection_rows=None):
        """Final-norm backbone hidden states and project them to draft logits."""
        normalized = self.backbone.norm(hidden)
        return self.proposal.logits_from_hidden(
            normalized, shared_ops, projection_rows=projection_rows
        )

    def extend_autoregressive(
        self, hidden, token_ids, state, shared_ops, *, target_features=False
    ):
        if target_features:
            hidden = self.context.project(hidden)
        return extend_autoregressive(
            self.backbone, hidden, shared_ops.embed_tokens(token_ids), state
        )

    @torch.inference_mode()
    def prefill(self, input_ids, target_hidden_states, anchor_token_id, *, shared_ops):
        """Initialize request-local draft state from confirmed target features."""
        if self.backbone_schedule == "autoregressive":
            backbone_state = AutoregressiveState()
            shifted = torch.cat(
                (input_ids[:, 1:], input_ids.new_tensor([[anchor_token_id]])), 1
            )
            self.extend_autoregressive(
                target_hidden_states,
                shifted,
                backbone_state,
                shared_ops,
                target_features=True,
            )
            return GenerationState(
                backbone_state,
                input_ids.shape[1],
                anchor_token_id,
                materialized_length=input_ids.shape[1],
            )
        if self.mask_token_id is None:
            raise ValueError("Block decoding requires a configured mask_token_id")
        return GenerationState(
            DraftState(),
            input_ids.shape[1],
            anchor_token_id,
            pending_target_hidden_states=target_hidden_states,
            pending_position_ids=torch.arange(
                input_ids.shape[1], device=input_ids.device
            )[None],
        )

    @torch.inference_mode()
    def propose(self, state, temperature, top_p, generator, *, shared_ops):
        """Return draft IDs and the actual sampling distributions after the anchor."""
        if self.backbone_schedule == "autoregressive":
            state.proposal_cache_start = state.backbone_state.length
            tokens, rows = [], []
            for step in range(self.ttt_length):
                logits = self.score(
                    BackboneOutput(state.backbone_state.hidden), shared_ops=shared_ops
                ).draft_logits[0, -1]
                q = probabilities(logits, temperature, top_p)
                token = int(q.argmax()) if temperature == 0 else draw(q, generator)
                tokens.append(token)
                rows.append(q)
                if step + 1 < self.ttt_length:
                    ids = torch.tensor([[token]], device=logits.device)
                    self.extend_autoregressive(
                        state.backbone_state.hidden,
                        ids,
                        state.backbone_state,
                        shared_ops,
                    )
            return tokens, rows

        noise = torch.full(
            (1, self.block_size),
            self.mask_token_id,
            device=state.pending_target_hidden_states.device,
            dtype=torch.long,
        )
        noise[0, 0] = state.anchor_token_id
        inputs = DraftInputs(
            state.pending_target_hidden_states,
            shared_ops.embed_tokens(noise),
            torch.tensor([[state.confirmed_length]], device=noise.device),
            torch.ones((1, 1), device=noise.device, dtype=torch.bool),
            context_position_ids=state.pending_position_ids,
            anchor_token_ids=noise[:, :1],
            draft_state=state.backbone_state,
            mode="features",
        )
        features = self.forward_features(inputs, shared_ops=shared_ops)
        state.backbone_state = features.draft_state
        state.materialized_length = state.confirmed_length
        state.pending_target_hidden_states = None
        state.pending_position_ids = None
        prepared = self.proposal.prepare(
            features, SimpleNamespace(inputs=inputs), shared_ops
        )
        return self.proposal.sample_prepared(
            prepared, inputs.anchor_token_ids, temperature, top_p, generator
        )

    @torch.inference_mode()
    def commit(
        self,
        state,
        target_hidden_states,
        accepted_tokens,
        next_anchor_token_id,
        *,
        shared_ops,
    ):
        """Accept anchor + prefix; next_anchor has not run through the target.

        Autoregressive state is rebuilt immediately from target features.
        Parallel state queues those features for the next proposal's single
        backbone pass; no speculative query state is committed to history.
        """
        confirmed = 1 + len(accepted_tokens)
        if self.backbone_schedule == "autoregressive":
            # Replace all speculative entries with confirmed target features.
            state.backbone_state.crop(state.proposal_cache_start)
            ids = torch.tensor(
                [list(accepted_tokens) + [next_anchor_token_id]],
                device=target_hidden_states.device,
            )
            self.extend_autoregressive(
                target_hidden_states[:, :confirmed],
                ids,
                state.backbone_state,
                shared_ops,
                target_features=True,
            )
        else:
            state.pending_target_hidden_states = target_hidden_states[:, :confirmed]
            state.pending_position_ids = torch.arange(
                state.confirmed_length,
                state.confirmed_length + confirmed,
                device=target_hidden_states.device,
            )[None]
        state.confirmed_length += confirmed
        if self.backbone_schedule == "autoregressive":
            state.materialized_length = state.confirmed_length
        state.anchor_token_id = next_anchor_token_id

    def spec_generate(
        self,
        target,
        input_ids,
        max_new_tokens,
        stop_token_ids=(),
        temperature=0.0,
        top_p=1.0,
        *,
        sample_id="request",
        seed=42,
    ):
        from legospec.inference.generate import generate

        self.eval()
        result = generate(
            target,
            self,
            input_ids,
            sample_id,
            temperature,
            stop_token_ids,
            max_new_tokens,
            top_p,
            seed,
        )
        self._last_decode_stats = result
        return torch.cat(
            (input_ids, input_ids.new_tensor([result["generated_ids"]])), 1
        )

    def get_last_decode_stats(self):
        return dict(self._last_decode_stats)

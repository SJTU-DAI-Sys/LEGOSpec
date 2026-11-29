"""HF loading and raw target-layer capture for single-request text inference.

The initial supported target is Qwen3. Hybrid recurrent target caches require
their own verified rollback implementation before being enabled here.
"""

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from legospec.modeling.draft import LegoSpecConfig, LegoSpecModel


def load_hf(
    target_model,
    draft_model=None,
    *,
    device="cuda",
    dtype="bfloat16",
    attention_backend="sdpa",
):
    config = AutoConfig.from_pretrained(target_model)
    if config.model_type != "qwen3":
        raise ValueError(
            "HF inference currently supports Qwen3 targets; other target feature/cache "
            "semantics have not been enabled."
        )
    target = (
        AutoModelForCausalLM.from_pretrained(
            target_model,
            config=config,
            dtype=getattr(torch, dtype),
            attn_implementation=attention_backend,
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    tokenizer = AutoTokenizer.from_pretrained(target_model)
    draft = None
    if draft_model is not None:
        draft_config = LegoSpecConfig.from_pretrained(draft_model)
        if (
            draft_config.hidden_size != config.hidden_size
            or draft_config.vocab_size != config.vocab_size
        ):
            raise ValueError("Draft hidden size/vocabulary do not match the target")
        draft_config.execution_config["attention_backend"] = "sdpa"
        draft = (
            LegoSpecModel.from_pretrained(
                draft_model,
                config=draft_config,
                dtype=getattr(torch, dtype),
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
    return target, draft, tokenizer


def render_messages(tokenizer, messages):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids


def stop_ids(target, tokenizer):
    ids = target.generation_config.eos_token_id
    if ids is None:
        ids = tokenizer.eos_token_id
    return [] if ids is None else ids if isinstance(ids, list) else [ids]


def add_arguments(parser):
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--draft-model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=["float32", "float16", "bfloat16"], default="bfloat16"
    )
    parser.add_argument(
        "--attention-backend",
        choices=["eager", "sdpa", "flash_attention_2"],
        default="sdpa",
    )
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-new-tokens", type=int, default=1024)


class TargetFeatures:
    def __init__(self, target, layer_ids):
        self.target, self.ids, self.values, self.handles = target, layer_ids, {}, []
        layers = target.model.layers
        for i in layer_ids:
            if not 0 <= i < len(layers):
                self.close()
                raise ValueError("Target feature layer is out of range")

            def capture(module, args, output, index=i):
                self.values[index] = output[0] if isinstance(output, tuple) else output

            self.handles.append(layers[i].register_forward_hook(capture))

    def forward(self, ids, cache, last_only=False):
        self.values.clear()
        out = self.target(
            input_ids=ids,
            past_key_values=cache,
            use_cache=True,
            output_hidden_states=False,
            logits_to_keep=1 if last_only else 0,
        )
        return out, torch.cat([self.values[i] for i in self.ids], -1)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

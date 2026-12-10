"""Native Qwen4 capture smoke test; launch with torchrun and a local checkpoint."""
import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist

from legospec.distributed import init_distributed
from legospec.modeling.target.training_target_model import get_training_target_model

parser = argparse.ArgumentParser()
parser.add_argument("--model-path", required=True)
parser.add_argument("--tp-size", type=int, default=1)
parser.add_argument("--layer-ids", default="0,1,3")
parser.add_argument("--output-json", required=True)
parser.add_argument("--mem-fraction-static", type=float, default=0.8)
parser.add_argument("--sequence-length", type=int, default=23)
args = parser.parse_args()
init_distributed(tp_size=args.tp_size)
layers = [int(i) for i in args.layer_ids.split(",")]
target = get_training_target_model(
    args.model_path, backend="sglang", capture_layer_ids=layers,
    torch_dtype=torch.bfloat16, trust_remote_code=True,
    context_length=max(4096, args.sequence_length + 1),
    max_total_tokens=max(8192, args.sequence_length + 1024), max_running_requests=2,
    mem_fraction_static=args.mem_fraction_static, disable_shared_experts_fusion=True,
)
records = [
    dict(source_index=0, input_ids=torch.arange(10, 27)),
    dict(source_index=1, input_ids=torch.arange(args.sequence_length) % 400 + 60),
]
token_count = 17 + args.sequence_length
reference = {}
handles = []
for i in layers:
    layer = target.model_runner.model.model.layers[i]
    attention = layer.linear_attn if hasattr(layer, "linear_attn") else layer.qkv_proj
    # The native layer emits exactly the tensor consumed by attention.
    def capture_prepare(module, inputs, kwargs, layer_id=i):
        hidden = kwargs.get("hidden_states")
        if hidden is None:
            hidden = next(value for value in inputs if isinstance(value, torch.Tensor) and value.ndim == 2)
        reference[layer_id] = hidden.detach().clone()
    handles.append(attention.register_forward_pre_hook(capture_prepare, with_kwargs=True))
captured = target.generate_capture_data(records)
for handle in handles:
    handle.remove()
width = target.adapter.config.hidden_size
for i in layers:
    assert captured.hidden_states[i].shape == (token_count, width)
    torch.testing.assert_close(captured.hidden_states[i], reference[i][:token_count], rtol=0, atol=0)
    assert torch.isfinite(captured.hidden_states[i]).all()
assert captured.final_hidden_state.shape == (token_count, width)
shared = target.build_shared_components(0)
with torch.no_grad():
    logits = shared.lm_head(captured.final_hidden_state[[16, token_count - 1]])
torch.testing.assert_close(logits.float(), captured.last_token_logits.float(), rtol=.03, atol=.03)
ids = torch.zeros((2, args.sequence_length), dtype=torch.long, device="cuda")
mask = torch.zeros_like(ids)
for j, row in enumerate(records):
    n = row["input_ids"].numel()
    ids[j, :n] = row["input_ids"].cuda()
    mask[j, :n] = 1
online = target.generate_training_data(ids, mask, mask, return_logits=False)
similarities = {}
for i in layers:
    actual = torch.cat((online.hidden_states[i][0, :17], online.hidden_states[i][1]))
    assert actual.shape == captured.hidden_states[i].shape
    assert torch.isfinite(actual).all()
    similarities[i] = torch.nn.functional.cosine_similarity(
        actual.float(), captured.hidden_states[i].float(), dim=-1
    ).mean().item()
assert torch.isfinite(online.final_hidden_state).all()
probe = online.final_hidden_state[:, :2].detach().clone().requires_grad_(True)
shared.lm_head(probe).float().square().mean().backward()
assert probe.grad is not None and torch.isfinite(probe.grad).all()
result = dict(
    model=args.model_path, tp_size=args.tp_size, layer_ids=layers,
    context_width=width, teacher_width=width, tokens=token_count,
    actual_attention_input_equal=True, online_offline_shapes_finite=True,
    online_offline_mean_cosine=similarities,
    teacher_logits_match=True, shared_head_backward=True,
)
if dist.get_rank() == 0:
    Path(args.output_json).write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)
dist.barrier()
dist.destroy_process_group()

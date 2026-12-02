"""Public recipe fields, objective settings and expanded execution parameters.

Pure configuration processing shared by training and standalone inference.
"""

import math
from copy import deepcopy

DEFAULT_LOSS_DECAY_GAMMA = 4.0
TOKEN_OBJECTIVES = frozenset(
    ("hard_ce", "soft_ce", "forward_kl", "tv", "l1", "nla", "lk_alpha")
)
BLOCK_OBJECTIVES = frozenset(("dpal_renyi", "dpace", "e2e_tv"))
OBJECTIVES = TOKEN_OBJECTIVES | BLOCK_OBJECTIVES | {"weighted_sum"}
LATTICE_PROPOSAL_TYPES = frozenset(("selector", "residual_corrector"))


def resolve_gamma(recipe):
    gamma = recipe.get("loss_decay_gamma", DEFAULT_LOSS_DECAY_GAMMA)
    if gamma is None:
        return None
    if (
        isinstance(gamma, bool)
        or not isinstance(gamma, (int, float))
        or not math.isfinite(gamma)
        or gamma <= 0
    ):
        raise ValueError(
            "objective.loss_decay_gamma must be a finite positive number or null"
        )
    return float(gamma)


def loss_weight(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Loss weight must be finite and nonnegative")
    return float(value)


def normalize_objective(recipe):
    if not isinstance(recipe, dict) or recipe.get("type") not in OBJECTIVES:
        raise ValueError("Unsupported composable objective: " + str(recipe))
    result = deepcopy(recipe)
    if result["type"] == "e2e_tv":
        result.setdefault("loss_decay_gamma", None)
        if result["loss_decay_gamma"] is not None:
            raise ValueError("E2E-TV requires loss_decay_gamma=null")
    if result["type"] == "dpal_renyi":
        result.setdefault("loss_decay_gamma", None)
        if result["loss_decay_gamma"] is not None:
            raise ValueError(
                "D-PAL requires loss_decay_gamma=null; its position weights are dynamic"
            )
        rho = result.get("rho", 0.3)
        if (
            isinstance(rho, bool)
            or not isinstance(rho, (int, float))
            or not math.isfinite(rho)
            or not 0 <= rho <= 1
        ):
            raise ValueError("D-PAL rho must be finite and in [0,1]")
        result["rho"] = float(rho)
        local_loss = result.get("local_loss", "renyi")
        if local_loss not in ("renyi", "forward_kl", "tv"):
            raise ValueError("D-PAL local_loss must be renyi, forward_kl, or tv")
        if "local_loss" in result:
            result["local_loss"] = local_loss
        reduction = result.get("reduction", "complete_block_mean")
        if reduction not in ("complete_block_mean", "sequence_anchor_mean"):
            raise ValueError(
                "D-PAL reduction must be complete_block_mean or sequence_anchor_mean"
            )
        result["reduction"] = reduction
    result["loss_decay_gamma"] = resolve_gamma(result)
    if result["type"] == "dpace":
        reduction = result.get("reduction", "complete_block_mean")
        if reduction != "complete_block_mean":
            raise ValueError(
                "D-PACE requires reduction=complete_block_mean; set objective.reduction explicitly"
            )
        result["reduction"] = reduction
    if result["type"] == "weighted_sum":
        components = result.get("components")
        if not isinstance(components, list) or not components:
            raise ValueError("weighted_sum requires non-empty components")
        for component in components:
            if (
                not isinstance(component, dict)
                or component.get("type") not in TOKEN_OBJECTIVES
            ):
                raise ValueError("weighted_sum requires token-normalized components")
            if "loss_decay_gamma" in component:
                raise ValueError(
                    "Set loss_decay_gamma only on the outer objective, not components"
                )
            component["weight"] = loss_weight(component.get("weight"))
        if not any(c["weight"] for c in components):
            raise ValueError("At least one component weight must be positive")
    return result


def normalize_training_recipe(recipe):
    result = deepcopy(recipe)
    proposal = result.get("proposal", {})
    if "loss_decay_gamma" in proposal:
        raise ValueError(
            "proposal.loss_decay_gamma was removed; migrate to objective.loss_decay_gamma"
        )
    objective = result["objective"]
    if proposal.get("type") not in LATTICE_PROPOSAL_TYPES:
        result["objective"] = normalize_objective(objective)
        return result
    branch_type = (
        "corrector_losses"
        if proposal["type"] == "residual_corrector"
        else "selector_losses"
    )
    if objective.get("type") != branch_type:
        raise ValueError(
            f"{proposal['type']} training requires objective.type={branch_type} with base and final objectives"
        )
    gamma = resolve_gamma(objective)
    branches = {"type": branch_type, "loss_decay_gamma": gamma}
    for name, default_weight in (("base", 0.1), ("final", 1.0)):
        branch = deepcopy(objective.get(name, {"type": "hard_ce"}))
        if "loss_decay_gamma" in branch:
            raise ValueError(
                "Set loss_decay_gamma only on objective, not its " + name + " branch"
            )
        weight = loss_weight(branch.pop("weight", default_weight))
        branch = normalize_objective({**branch, "loss_decay_gamma": gamma})
        branch.pop("loss_decay_gamma")
        branches[name] = {**branch, "weight": weight}
    if not any(branches[name]["weight"] for name in ("base", "final")):
        raise ValueError("At least one proposal branch weight must be positive")
    if proposal["type"] == "selector" and branches["final"]["type"] != "hard_ce":
        raise ValueError("Selector currently trains final candidate CE only")
    result["objective"] = branches
    return result


ATTENTION_TYPES = ("mha", "gqa", "mqa", "mla", "gdn", "kda")
ACCESS_TYPES = ("dense", "sliding_window", "dsa", "linear")
PROPOSAL_TYPES = (
    "parallel",
    "markov",
    "rnn",
    "sequential_rnn",
    "selector",
    "residual_corrector",
)
MLA_DEFAULTS = dict(
    num_attention_heads=16,
    num_key_value_heads=16,
    q_lora_rank=None,
    kv_lora_rank=512,
    qk_nope_head_dim=128,
    qk_rope_head_dim=64,
    v_head_dim=128,
    rope_interleave=True,
)
GDN_DEFAULTS = dict(
    linear_num_key_heads=16,
    linear_num_value_heads=32,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    query_conv_kernel_size=2,
    context_conv_kernel_size=4,
    query_conv_mode="block",
)
DSA_DEFAULTS = dict(
    num_query_heads=4,
    head_dim=128,
    rope_head_dim=64,
    index_topk=1024,
    anchor_chunk_size=16,
    stage="sparse",
    enabled=True,
    loss_weight=1.0,
)
EXECUTION_DEFAULTS = dict(
    attention_backend="sdpa", flex_attention_backend="TRITON", gdn_backend="auto"
)

# The field manual and coverage tests use these exact sets.
FIELDS = {
    "recipe": {
        "context",
        "backbone",
        "proposal",
        "objective",
        "mask_token_id",
        "attention_configs",
        "access_configs",
    },
    "context": {"type", "target_layer_ids", "fusion", "normalize"},
    "backbone": {"schedule", "input_fusion", "type", "layers", "query_attention"},
    "layer": {
        "attention",
        "access",
        "local_operator",
        "window_size",
        "block_attention",
    },
    "block_attention": {"gate_init"},
    "local_operator": {"type", "kernel_size", "group_size"},
    "mha": {"num_attention_heads", "num_key_value_heads", "head_dim"},
    "gqa": {"num_attention_heads", "num_key_value_heads", "head_dim"},
    "mqa": {"num_attention_heads", "num_key_value_heads", "head_dim"},
    "mla": set(MLA_DEFAULTS),
    "gdn": set(GDN_DEFAULTS),
    "kda": set(GDN_DEFAULTS),
    "dense": set(),
    "linear": set(),
    "sliding_window": {"window_size"},
    "dsa": set(DSA_DEFAULTS) | {"rope_theta"},
    "execution": set(EXECUTION_DEFAULTS),
    "target_attention": {"num_attention_heads", "num_key_value_heads", "head_dim"},
    "parallel": {"type"},
    "markov": {"type", "rank"},
    "rnn": {"type", "rank"},
    "sequential_rnn": {"type", "rank"},
    "selector": {"type", "rank", "top_k", "stop_gradient"},
    "component": {"type", "weight"},
    "branch": {"weight"},
    "objective": {"type", "loss_decay_gamma"},
    "weighted_sum": {"type", "loss_decay_gamma", "components"},
    "dpace": {"type", "loss_decay_gamma", "alpha", "reduction"},
    "dpal_renyi": {"type", "loss_decay_gamma", "rho", "reduction", "local_loss"},
    "selector_losses": {"type", "loss_decay_gamma", "base", "final"},
}
FIELDS["residual_corrector"] = set(FIELDS["selector"])
FIELDS["corrector_losses"] = set(FIELDS["selector_losses"])


def fields(value, allowed, path):
    if not isinstance(value, dict):
        raise ValueError(path + " must be an object")
    unknown = set(value) - set(allowed)
    if unknown:
        raise ValueError(path + ": unknown field(s): " + ", ".join(sorted(unknown)))


def integer(value, path, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(path + " must be an integer >= " + str(minimum))


def number(value, path, minimum=0, strict=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or (value <= minimum if strict else value < minimum)
    ):
        raise ValueError(
            path
            + " must be a finite number "
            + ("> " if strict else ">= ")
            + str(minimum)
        )


def boolean(value, path):
    if not isinstance(value, bool):
        raise ValueError(path + " must be boolean")


def execution_options(value):
    fields(value, FIELDS["execution"], "execution_config")
    result = {**EXECUTION_DEFAULTS, **value}
    for key, options in {
        "attention_backend": ("eager", "sdpa", "flex_attention"),
        "flex_attention_backend": ("TRITON", "FLASH"),
        "gdn_backend": ("auto", "fla", "reference"),
    }.items():
        if result[key] not in options:
            raise ValueError(
                "execution_config." + key + " must be one of " + str(options)
            )
    return result


def check_objective(value, path="objective", branch=False, component=False):
    kind = value.get("type") if isinstance(value, dict) else None
    if not isinstance(kind, str) or kind not in TOKEN_OBJECTIVES | BLOCK_OBJECTIVES | {
        "weighted_sum",
        "selector_losses",
        "corrector_losses",
    }:
        raise ValueError(path + ": unsupported objective")
    allowed = set(FIELDS.get(kind, FIELDS["objective"]))
    if branch or component:
        allowed.discard("loss_decay_gamma")
        allowed.update(FIELDS["branch"])
    if component:
        allowed = FIELDS["component"]
    fields(value, allowed, path)
    if "weight" in value:
        number(value["weight"], path + ".weight")
    if kind in ("selector_losses", "corrector_losses"):
        if branch or component:
            raise ValueError("base/final losses require an outer objective")
        for side in ("base", "final"):
            if side in value:
                check_objective(value[side], path + "." + side, branch=True)
    if kind == "weighted_sum":
        if not isinstance(value.get("components"), list) or not value["components"]:
            raise ValueError(path + ".components must be a nonempty array")
        for index, item in enumerate(value["components"]):
            if not isinstance(item, dict) or item.get("type") not in TOKEN_OBJECTIVES:
                raise ValueError("weighted_sum supports token objectives only")
            check_objective(
                item, path + ".components[" + str(index) + "]", component=True
            )
            if "weight" not in item:
                raise ValueError("weighted_sum component requires weight")
    if kind == "dpace":
        alpha = value.get("alpha", 0.5)
        number(alpha, path + ".alpha")
        if (
            alpha > 1
            or value.get("reduction", "complete_block_mean") != "complete_block_mean"
        ):
            raise ValueError(
                "dpace requires alpha in [0,1] and reduction=complete_block_mean"
            )


FAMILIES = {
    "dense": ("mha", "gqa", "mqa"),
    "latent": ("mla",),
    "linear": ("gdn", "kda"),
}
ACCESS = {"full": "dense", "swa": "sliding_window", "dsa": "dsa"}


def normalize_recipe(config):

    original = config.composable_config
    if (
        original["backbone"].get("schedule") == "autoregressive"
        and len(original["backbone"]["layers"]) != 1
    ):
        raise ValueError("EAGLE3 requires exactly one backbone layer")
    for layer in original["backbone"]["layers"]:
        fields(layer, {"attention", "local_operator"}, "layers[]")
        attn = layer["attention"]
        fields(
            attn, {"family", "variant", "access", "window_size"}, "layers[].attention"
        )
        family, variant = attn.get("family"), attn.get("variant")
        if family not in FAMILIES or variant not in FAMILIES[family]:
            raise ValueError("Invalid attention family/variant")
        if family == "linear":
            if "access" in attn or "window_size" in attn:
                raise ValueError(
                    "Linear attention reads recurrent state; token access does not apply"
                )
        elif attn.get("access", "full") not in ACCESS:
            raise ValueError("Token access must be full, swa or dsa")
    fields(original.get("access_configs", {}), set(ACCESS), "access_configs")
    normalized = _validate_expanded(_execution_recipe(config))
    variants = [
        layer["attention"]["variant"] for layer in original["backbone"]["layers"]
    ]
    for layer, variant in zip(normalized["backbone"]["layers"], variants):
        family = next(f for f, vs in FAMILIES.items() if variant in vs)
        access = layer.pop("access")
        branch = layer.pop("block_attention", None)
        layer["attention"] = {"family": family, "variant": variant}
        if family == "linear":
            normalized["attention_configs"][variant]["gate_init"] = branch["gate_init"]
        else:
            layer["attention"]["access"] = next(
                k for k, v in ACCESS.items() if v == access
            )
            if "window_size" in layer:
                layer["attention"]["window_size"] = layer.pop("window_size")
    normalized["access_configs"] = {
        next(k for k, v in ACCESS.items() if v == key): value
        for key, value in normalized["access_configs"].items()
        if key != "linear"
    }
    return normalized


def _validate_expanded(config):
    r = deepcopy(config.composable_config)
    fields(r, FIELDS["recipe"], "composable_config")
    autoregressive = r["backbone"].get("schedule") == "autoregressive"
    if autoregressive:
        if r["backbone"].get("input_fusion") != "concat_hidden":
            raise ValueError("autoregressive requires concat_hidden input fusion")
        if config.attention_dropout:
            raise ValueError("EAGLE3 currently requires attention_dropout=0")
        r.setdefault("proposal", {"type": "parallel"})
        if r["proposal"] != {"type": "parallel"}:
            raise ValueError(
                "autoregressive currently supports parallel projection only"
            )
        r.setdefault(
            "objective", {"type": "soft_ce", "loss_decay_gamma": -1 / math.log(0.8)}
        )
        r["objective"].setdefault("loss_decay_gamma", -1 / math.log(0.8))
    integer(config.block_size, "block_size", 2)
    integer(config.num_hidden_layers, "num_hidden_layers")
    integer(config.num_target_layers, "num_target_layers")
    fields(r["context"], FIELDS["context"], "context")
    if r["context"].get("type") not in ("concat_projection", "gated_fusion"):
        raise ValueError("context.type must be concat_projection or gated_fusion")
    if "normalize" in r["context"]:
        boolean(r["context"]["normalize"], "context.normalize")
    if r["backbone"].get("schedule", "parallel") not in (
        "parallel",
        "autoregressive",
    ):
        raise ValueError("Unsupported backbone schedule")
    if r["backbone"].get("input_fusion", "identity") not in (
        "identity",
        "concat_hidden",
    ):
        raise ValueError("Unsupported input fusion")
    if (
        not autoregressive
        and r["backbone"].get("input_fusion", "identity") != "identity"
    ):
        raise ValueError("parallel schedule requires identity input fusion")
    if "fusion" in r["context"]:
        if r["context"]["type"] != "gated_fusion" or r["context"]["fusion"] not in (
            "scalar_softmax",
            "channel_softmax_shared_projection",
        ):
            raise ValueError(
                "context.fusion requires dflare with scalar_softmax or channel_softmax_shared_projection"
            )
    ids = r["context"].get("target_layer_ids")
    if ids is not None:
        if not isinstance(ids, list) or not ids:
            raise ValueError("target_layer_ids must be a nonempty array or null")
        for value in ids:
            integer(value, "target_layer_ids[]", 0)
        if ids != sorted(set(ids)) or ids[-1] >= config.num_target_layers:
            raise ValueError(
                "target_layer_ids must be sorted, unique and within the target"
            )
    if "mask_token_id" in r:
        integer(r["mask_token_id"], "mask_token_id", 0)
        if r["mask_token_id"] >= config.vocab_size:
            raise ValueError("mask_token_id is outside vocab_size")
    b = r["backbone"]
    fields(b, FIELDS["backbone"], "backbone")
    if (
        b.get("type") not in ("layer_stack",)
        or not isinstance(b.get("layers"), list)
        or not b["layers"]
    ):
        raise ValueError("backbone.type must be layer_stack with nonempty layers")
    if len(b["layers"]) != config.num_hidden_layers:
        raise ValueError("layers length must equal num_hidden_layers")
    query_attention = b.get("query_attention", "full_parallel")
    if query_attention not in ("full_parallel", "causal_parallel"):
        raise ValueError(
            "backbone.query_attention must be full_parallel or causal_parallel"
        )
    if (
        query_attention == "causal_parallel"
        and r["context"]["type"] != "concat_projection"
    ):
        raise ValueError("causal_parallel requires concat_projection context")
    used, accesses = set(), set()
    for layer in b["layers"]:
        fields(layer, FIELDS["layer"], "layers[]")
        kind, access = layer.get("attention"), layer.get("access")
        if query_attention == "causal_parallel" and (kind, access) != ("gqa", "dense"):
            raise ValueError("causal_parallel requires dense GQA in every layer")
        if "window_size" in layer:
            if access != "sliding_window":
                raise ValueError("layers[].window_size requires sliding_window access")
            integer(layer["window_size"], "layers[].window_size")
        if "block_attention" in layer:
            block_attention = layer["block_attention"]
            fields(block_attention, FIELDS["block_attention"], "block_attention")
            gate_init = block_attention.setdefault("gate_init", 0.1)
            number(gate_init, "block_attention.gate_init", strict=True)
            if gate_init >= 1:
                raise ValueError(
                    "block_attention.gate_init must be strictly between 0 and 1"
                )
        used.add(kind)
        accesses.add(access)
        op = layer.get("local_operator", {"type": "none"})
        fields(op, FIELDS["local_operator"], "local_operator")
        if op.get("type") not in ("none", "grouped_conv"):
            raise ValueError("unsupported local_operator.type")
        if op["type"] == "none" and set(op) != {"type"}:
            raise ValueError("local_operator=none has no parameters")
        if op["type"] == "grouped_conv":
            integer(op.setdefault("kernel_size", 2), "local_operator.kernel_size")
            integer(op.setdefault("group_size", 16), "local_operator.group_size")
            if (
                op["kernel_size"] > config.block_size
                or config.hidden_size % op["group_size"]
            ):
                raise ValueError(
                    "local convolution requires kernel_size <= block_size and group_size dividing hidden_size"
                )
        if "local_operator" in layer:
            layer["local_operator"] = op
        if autoregressive and (
            kind != "gqa" or access != "dense" or op["type"] != "none"
        ):
            raise ValueError(
                "EAGLE3 requires exactly one dense GQA layer without local operators"
            )
    profiles = r["attention_configs"]
    fields(profiles, ATTENTION_TYPES, "attention_configs")
    if set(profiles) != used:
        raise ValueError(
            "attention_configs must contain exactly the attention types used by layers"
        )
    target = config.target_attention
    fields(target, FIELDS["target_attention"], "target_attention")
    for key in FIELDS["target_attention"]:
        integer(target.get(key), "target_attention." + key)
    if target["num_attention_heads"] % target["num_key_value_heads"]:
        raise ValueError("target Q heads must be divisible by target KV heads")
    for kind, profile in profiles.items():
        fields(profile, FIELDS[kind], "attention_configs." + kind)
        if kind in ("mha", "gqa", "mqa"):
            q = target["num_attention_heads"]
            defaults = dict(
                num_attention_heads=q,
                num_key_value_heads=(
                    q
                    if kind == "mha"
                    else 1
                    if kind == "mqa"
                    else target["num_key_value_heads"]
                ),
                head_dim=target["head_dim"],
            )
        else:
            defaults = MLA_DEFAULTS if kind == "mla" else GDN_DEFAULTS
        profile = profiles[kind] = {**defaults, **profile}
        for key, value in profile.items():
            if key == "q_lora_rank" and value is None:
                continue
            if key == "rope_interleave":
                boolean(value, kind + "." + key)
            elif key == "query_conv_mode":
                if value not in ("block", "confirmed_history"):
                    raise ValueError(
                        "query_conv_mode must be block or confirmed_history"
                    )
            else:
                integer(value, kind + "." + key)
        if kind in ("mha", "gqa", "mqa"):
            if (
                profile["num_attention_heads"] % profile["num_key_value_heads"]
                or profile["head_dim"] % 2
            ):
                raise ValueError("MHA/GQA requires KV dividing Q and even head_dim")
            if (
                kind == "mha"
                and profile["num_attention_heads"] != profile["num_key_value_heads"]
            ):
                raise ValueError(
                    "MHA requires equal Q/K/V head counts; use gqa for grouped KV"
                )
        if kind == "mqa" and profile["num_key_value_heads"] != 1:
            raise ValueError("MQA requires exactly one KV head")
        if (
            kind == "kda"
            and profile["linear_key_head_dim"] > 256
            and config.execution_config["gdn_backend"] != "reference"
        ):
            raise ValueError("KDA FLA supports key head dimension <=256")
        if kind == "mla" and (
            profile["num_attention_heads"] != profile["num_key_value_heads"]
            or profile["qk_rope_head_dim"] % 2
        ):
            raise ValueError(
                "expanded MLA requires equal head counts and even RoPE dimension"
            )
        if kind in ("gdn", "kda"):
            if profile["linear_num_value_heads"] % profile["linear_num_key_heads"]:
                raise ValueError("GDN V heads must be a multiple of Q/K heads")
            if (
                profile["query_conv_mode"] == "confirmed_history"
                and profile["query_conv_kernel_size"] != 4
            ):
                raise ValueError("confirmed_history requires Q conv4")
    ac = r.setdefault("access_configs", {})
    fields(ac, ACCESS_TYPES, "access_configs")
    if set(ac) - accesses:
        raise ValueError("access_configs contains an unused access type")
    for access in sorted(accesses):
        profile = ac.setdefault(access, {})
        fields(profile, FIELDS[access], "access_configs." + access)
        if access == "sliding_window":
            integer(profile.setdefault("window_size", 512), "window_size")
        if access == "dsa":
            profile = ac[access] = {**DSA_DEFAULTS, **profile}
            for key in (
                "num_query_heads",
                "head_dim",
                "index_topk",
                "anchor_chunk_size",
            ):
                integer(profile[key], "dsa." + key)
            integer(profile["rope_head_dim"], "dsa.rope_head_dim", 0)
            if (
                profile["rope_head_dim"] % 2
                or profile["rope_head_dim"] > profile["head_dim"]
            ):
                raise ValueError("DSA rope_head_dim must be even and <= head_dim")
            if "rope_theta" in profile:
                number(profile["rope_theta"], "dsa.rope_theta", strict=True)
            number(profile["loss_weight"], "dsa.loss_weight")
            boolean(profile["enabled"], "dsa.enabled")
            if profile["stage"] not in ("warmup", "sparse"):
                raise ValueError("invalid DSA stage")
    p = r.get("proposal", {})
    fields(p, set().union(*(FIELDS[name] for name in PROPOSAL_TYPES)), "proposal")
    if not autoregressive and p.get("type") not in PROPOSAL_TYPES:
        raise ValueError("unsupported proposal.type")
    fields(p, FIELDS.get(p.get("type"), set()), "proposal")
    if p and p["type"] != "parallel":
        integer(p.setdefault("rank", 256), "proposal.rank")
    if p.get("type") in LATTICE_PROPOSAL_TYPES:
        integer(p.setdefault("top_k", 16), "proposal.top_k")
        if p["top_k"] > config.vocab_size:
            raise ValueError("proposal.top_k exceeds vocab_size")
        boolean(p.setdefault("stop_gradient", False), "proposal.stop_gradient")
    if "dsa" in accesses:
        if (
            any(layer["access"] != "dsa" for layer in b["layers"])
            or p["type"] in LATTICE_PROPOSAL_TYPES
        ):
            raise ValueError(
                "DSA requires all layers using dsa and no lattice proposal"
            )
        if config.execution_config["attention_backend"] != "sdpa":
            raise ValueError("DSA currently supports SDPA only")
    if config.execution_config["attention_backend"] == "flex_attention":
        if config.attention_dropout:
            raise ValueError("FlexAttention requires attention_dropout=0")
        for kind, profile in profiles.items():
            if kind not in ("gdn", "kda"):
                qk = (
                    profile["qk_nope_head_dim"] + profile["qk_rope_head_dim"]
                    if kind == "mla"
                    else profile["head_dim"]
                )
                vd = profile["v_head_dim"] if kind == "mla" else profile["head_dim"]
                if min(qk, vd) < 16:
                    raise ValueError("FlexAttention requires QK/V dimensions >=16")
    check_objective(r["objective"])
    if p.get("type") not in LATTICE_PROPOSAL_TYPES and r["objective"].get("type") in (
        "selector_losses",
        "corrector_losses",
    ):
        raise ValueError("base/final losses require selector or residual_corrector")
    r = normalize_training_recipe(r)
    return r


def runtime_recipe(config):
    """Expand only in memory: serialized recipes stay compact and shared."""
    config = _execution_recipe(config)
    r = deepcopy(config.composable_config)
    profiles, accesses = r.pop("attention_configs"), r.pop("access_configs")
    layers = []
    for layer in r["backbone"]["layers"]:
        kind, access = layer["attention"], layer["access"]
        if kind in ("gdn", "kda"):
            layers.append(
                {
                    "attention": {"representation": kind, "access": "linear"},
                    "gdn_config": {
                        **profiles[kind],
                        "variant": kind,
                        "backend": config.execution_config["gdn_backend"],
                    },
                    **(
                        {"local_operator": layer["local_operator"]}
                        if "local_operator" in layer
                        else {}
                    ),
                    **(
                        {"block_attention": layer["block_attention"]}
                        if "block_attention" in layer
                        else {}
                    ),
                }
            )
        else:
            attention = {
                "representation": kind,
                "access": access,
                **profiles[kind],
                "backend": config.execution_config["attention_backend"],
            }
            if attention["backend"] == "flex_attention":
                attention["flex_backend"] = config.execution_config[
                    "flex_attention_backend"
                ]
            if access == "sliding_window":
                attention.update(accesses[access])
                if "window_size" in layer:
                    attention["window_size"] = layer["window_size"]
            layers.append(
                {
                    "attention": attention,
                    **(
                        {"local_operator": layer["local_operator"]}
                        if "local_operator" in layer
                        else {}
                    ),
                }
            )
    for layer in layers:
        if layer["attention"]["representation"] in ("gdn", "kda"):
            branch = layer.pop("block_attention")
            layer["gdn_config"]["gate_init"] = branch["gate_init"]
    r["backbone"]["layers"] = layers
    if "dsa" in accesses:
        r["indexer"] = accesses["dsa"]
    return r


def _execution_recipe(config):
    result = deepcopy(config)
    r = deepcopy(config.composable_config)
    profiles = r["attention_configs"]
    gates = {}
    for variant in ("gdn", "kda"):
        if variant in profiles:
            gate = profiles[variant].pop("gate_init", 0.1)
            gates[variant] = gate
    for layer in r["backbone"]["layers"]:
        attn = layer["attention"]
        family, variant = attn.get("family"), attn.get("variant")
        layer["attention"] = variant
        if family == "linear":
            layer["access"] = "linear"
            layer["block_attention"] = {
                "gate_init": gates.get(variant, 0.1),
            }
        else:
            access = attn.get("access", "full")
            layer["access"] = ACCESS[access]
            if "window_size" in attn:
                layer["window_size"] = attn["window_size"]
    ac = r.setdefault("access_configs", {})
    r["access_configs"] = {ACCESS[k]: v for k, v in ac.items()}
    result.composable_config = r
    return result

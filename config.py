"""Typed training options shared by the CLI, YAML experiments and checkpoints."""

import argparse
import math

import yaml


# Everything else in the CLI is part of the immutable training configuration.
RUNTIME = {"help", "output", "init", "resume", "eval", "use_ema", "max_batches",
           "config", "experiment"}


class _ConfigLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ValueError(f"duplicate YAML key in mapping at line {node.start_mark.line + 1}")
        if not all(isinstance(k, str) for k in mapping):
            raise ValueError("YAML keys must be strings")
        return mapping


def load_config(path, experiment):
    with path.open(encoding="utf8") as stream:
        doc = yaml.load(stream, Loader=_ConfigLoader)
    if not isinstance(doc, dict):
        raise ValueError("expected a YAML mapping")
    if "experiments" not in doc and not experiment:
        return doc  # A saved, fully resolved config.yaml.
    if set(doc) != {"common", "experiments"} or not isinstance(doc["common"], dict):
        raise ValueError("expected common and experiments mappings")
    groups = doc["experiments"]
    if not isinstance(groups, dict) or not all(isinstance(g, dict) for g in groups.values()):
        raise ValueError("each experiment must be a mapping")
    if experiment not in groups:
        raise ValueError(f"select --experiment from {list(groups)}")
    return {**doc["common"], **groups[experiment]}


def _typed_defaults(parser, options):
    # Use the CLI's types and choices. argparse does not check non-string defaults.
    actions = {a.dest: a for a in parser._actions if a.dest not in RUNTIME}
    result = {}
    for key, value in options.items():
        if key not in actions:
            raise ValueError(f"unknown training option {key!r}")
        action = actions[key]
        expected = bool if isinstance(action, argparse.BooleanOptionalAction) else action.type or str
        if expected is float and type(value) is int:
            value = float(value)
        if type(value) is not expected or (expected is float and not math.isfinite(value)):
            raise ValueError(f"{key} expects {expected.__name__}, got {value!r}")
        if action.choices and value not in action.choices:
            raise ValueError(f"{key} must be one of {action.choices}")
        result[key] = value
    return result


def resolve_config(parser, argv, a, state=None):
    """Resolve once, before model construction, and compare every effective setting."""
    if a.experiment and not a.config:
        parser.error("--experiment requires --config")
    if a.eval and a.config:
        parser.error("--config is for training, use --eval with explicit evaluation options")
    saved = state.get("training_config") if a.resume else None
    if a.resume and not saved:
        parser.error("checkpoint lacks a complete training_config, use --init in a new directory")
    try:
        options = load_config(a.config, a.experiment) if a.config else (saved or {})
        defaults = _typed_defaults(parser, options)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    a = parser.parse_args(argv, namespace=argparse.Namespace(**defaults))
    start = state["completed"] if a.resume else 0
    if not a.eval:
        a.mask_loops = bool(a.mask_loops)
        a.mask_detours = bool(a.mask_detours)
    if a.ent_type_final is None:
        a.ent_type_final = a.ent_type
    if a.ent_cond_final is None:
        a.ent_cond_final = a.ent_cond
    if a.critic_lr == 0:
        a.critic_lr = a.lr
    if not a.schedule_batches:
        a.schedule_batches = saved["schedule_batches"] if saved else (a.max_batches or 1)
    if a.max_batches is None:
        a.max_batches = 1 if a.eval else a.schedule_batches - start
    config = {k: v for k, v in vars(a).items() if k not in RUNTIME}
    if saved is not None:
        changes = [
            f"{k}: {saved.get(k)!r} -> {config.get(k)!r}"
            for k in sorted(saved.keys() | config.keys())
            if k not in saved or k not in config or saved[k] != config[k]
        ]
        if changes:
            parser.error("changed training configuration on resume: " + ", ".join(changes))
    if not a.eval and (start >= a.schedule_batches or start + a.max_batches > a.schedule_batches):
        parser.error(f"schedule has {a.schedule_batches - start} batches remaining")
    return a, config

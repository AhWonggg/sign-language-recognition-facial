"""The fixed hyper-parameter budget of the fine-tuned-CNN vs Transformer
comparison (docs/cnn_finetune_protocol.md): one 2x2 grid over learning rate
and weight decay, the same for both model families, and one selection rule
applied to validation results only.

The grid contains the recipe every earlier custom10 run used
(DEFAULT_CONFIG), so "no tuning" is one of the candidates and the rule
prefers it unless another configuration is clearly better on validation.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean

GRID_LRS = (3e-4, 1e-3)
GRID_WEIGHT_DECAYS = (1e-4, 1e-3)
DEFAULT_CONFIG = (1e-3, 1e-3)
SEEDS = (42, 43, 44, 45, 46)
# A configuration replaces the default only if its mean validation macro-F1
# is higher by more than this (about half a validation clip's worth: one of
# 46 clips moves accuracy by 0.022).
TIE_MARGIN = 0.01


def config_name(lr: float, weight_decay: float) -> str:
    return f"lr{lr:g}_wd{weight_decay:g}"


def grid() -> list[tuple[float, float]]:
    return [(lr, wd) for lr in GRID_LRS for wd in GRID_WEIGHT_DECAYS]


@dataclass(frozen=True)
class Selection:
    selected: str
    best_by_mean: str
    mean_val_macro_f1: dict[str, float]
    n_seeds: dict[str, int]
    rule: str


def select(val_macro_f1: dict[str, list[float]], required_seeds: int = len(SEEDS)) -> Selection:
    """val_macro_f1: config_name -> per-seed validation macro-F1 (each run at
    its early-stopping checkpoint). Every grid configuration must be present
    with `required_seeds` values - a partial grid is refused, not ranked."""
    expected = {config_name(*c) for c in grid()}
    if set(val_macro_f1) != expected:
        raise ValueError(f"grid mismatch: missing {sorted(expected - set(val_macro_f1))}, unexpected {sorted(set(val_macro_f1) - expected)}")
    short = {k: len(v) for k, v in val_macro_f1.items() if len(v) != required_seeds}
    if short:
        raise ValueError(f"configurations without exactly {required_seeds} seeds: {short}")
    means = {k: mean(v) for k, v in val_macro_f1.items()}
    best = max(sorted(means), key=lambda k: means[k])
    default = config_name(*DEFAULT_CONFIG)
    selected = best if means[best] - means[default] > TIE_MARGIN else default
    return Selection(
        selected=selected,
        best_by_mean=best,
        mean_val_macro_f1=means,
        n_seeds={k: len(v) for k, v in val_macro_f1.items()},
        rule=f"highest mean validation macro-F1 over seeds; the default {default} is kept unless beaten by more than {TIE_MARGIN}",
    )

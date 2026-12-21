"""Weight averaging: uniform soup (M3a), greedy soup (M3b) and the pairwise barrier table."""
from __future__ import annotations

import itertools

import torch

from .engine import evaluate, update_bn
from .models import build_model


def average_state_dicts(sds):
    """Uniform average; float tensors in float64 then cast back, integer buffers copied from the first."""
    out = {}
    for k, t in sds[0].items():
        if t.is_floating_point():
            acc = torch.zeros_like(t, dtype=torch.float64)
            for sd in sds:
                acc += sd[k].double()
            out[k] = (acc / len(sds)).to(t.dtype)
        else:
            out[k] = t.clone()
    return out


def eval_soup(sds, arch, data, cfg, device):
    """Average the state dicts, re-estimate BatchNorm on the training set, evaluate on validation."""
    model = build_model(arch, pretrained=False)
    model.load_state_dict(average_state_dicts(sds))
    model = model.to(device).to(memory_format=torch.channels_last)
    update_bn(model, data, cfg, device)
    res = evaluate(model, data, cfg, device)
    res["model"] = model
    return res


def greedy_soup(member_f1, evaluate_fn):
    """Greedy selection. member_f1: key -> val macro-F1; evaluate_fn(list_of_keys) -> val macro-F1.

    Members are tried in descending val macro-F1; one is kept if the soup's F1 does not decrease.
    Returns (chosen keys, final F1, decision log).
    """
    order = sorted(member_f1, key=lambda k: -member_f1[k])
    chosen = [order[0]]
    best = evaluate_fn(chosen)
    log = [dict(candidate=order[0], soup=list(chosen), val_macro_f1=best, accepted=True)]
    for k in order[1:]:
        f1 = evaluate_fn(chosen + [k])
        ok = f1 >= best
        log.append(dict(candidate=k, soup=chosen + [k], val_macro_f1=f1, previous_best=best, accepted=ok))
        if ok:
            chosen, best = chosen + [k], f1
    return chosen, best, log


def barrier_table(states, member_val, arch, data, cfg, device):
    """Midpoint of every member pair vs the endpoints. member_val: key -> evaluate() dict."""
    rows = []
    for a, b in itertools.combinations(list(states), 2):
        r = eval_soup([states[a], states[b]], arch, data, cfg, device)
        rows.append(dict(a=a, b=b, val_loss_a=member_val[a]["loss"], val_loss_b=member_val[b]["loss"],
                         val_loss_mid=r["loss"], val_f1_mid=r["macro_f1"]))
        del r
    return rows

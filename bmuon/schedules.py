"""Schedules (budget, learning rate, NuMuon rank) and the rules that time pruning events.

Three ways to prune during training:

* fixed: channels are removed at given epochs (``gradual_budget_schedule``);
* dynamic, first version (``dynamic_decision``): the next event is made when the error has
  caught up with its pre-event trend (T), reaches a plateau (P), or after ``max_gap`` epochs (M);
* dynamic, rules A, B and C (``dynamic_decision_v3``): the learning rate follows the fixed run
  on a clock that pauses while waiting (``virtual_epoch``). An event is made when the run no
  longer gains on a dense reference (A), when its error stops decreasing (B), or when the
  channels to remove are already switched off (C).
"""

from __future__ import annotations

import json

import jax.numpy as jnp
import numpy as np


def budget_schedule(cfg: dict, total_steps: int):
    """Fraction of the total cost available, linear from 1 to ``budget`` over the first
    ``anneal_fraction`` of training, then constant (as in the BMuon paper)."""
    target = float(cfg.get("budget", 1.0))
    n = max(1, int(cfg.get("anneal_fraction", 0.25) * total_steps))

    def frac(step):
        t = jnp.clip(step / n, 0.0, 1.0)
        return 1.0 + (target - 1.0) * t

    return frac


def gradual_budget_schedule(gradual: dict, steps_per_epoch: int):
    """Budget for gradual pruning (BMuon paper, App. E.4): in every phase between two
    pruning events, linear from the current kept fraction to the next one over the first
    half of the phase, then constant; after the last event, the final kept fraction."""
    bounds = [0] + [(e + 1) * steps_per_epoch for e in gradual["prune_after_epochs"]]
    keeps = [1.0] + [1.0 - lv for lv in gradual["levels"]]

    def frac(step):
        res = jnp.asarray(keeps[-1], jnp.float32)
        for i in range(len(bounds) - 1):
            s0, s1, k0, k1 = bounds[i], bounds[i + 1], keeps[i], keeps[i + 1]
            half = s0 + max(1, (s1 - s0) // 2)
            v = jnp.where(step < half, k0 + (k1 - k0) * (step - s0) / (half - s0), k1)
            res = jnp.where((step >= s0) & (step < s1), v, res)
        return res

    return frac


def dynamic_lr_schedule(dyn: dict, warmup_factor: float, steps_per_epoch: int, decay_start):
    """Dynamic pruning: re-warmup over ``rewarm_epochs`` to ``dyn.lr``, constant while pruning,
    cosine to 1e-6 over ``decay_epochs`` from ``decay_start`` (optimizer updates since the
    start of this run; None while pruning events remain)."""
    lr_c = float(dyn["lr"])
    w = max(1, int(float(dyn.get("rewarm_epochs", 0.2)) * steps_per_epoch))
    d = max(1, int(float(dyn.get("decay_epochs", 25)) * steps_per_epoch))

    def lr(count):
        c = jnp.asarray(count, jnp.float32)
        warm = lr_c * (warmup_factor + (1 - warmup_factor) * jnp.clip(c / w, 0.0, 1.0))
        if decay_start is None:
            return warm
        t = jnp.clip((c - decay_start) / d, 0.0, 1.0)
        dec = 1e-6 + (lr_c - 1e-6) * 0.5 * (1 + jnp.cos(jnp.pi * t))
        return jnp.where(c < decay_start, warm, dec)

    return lr


def dynamic_budget_schedule(levels, cut_updates, anneal_updates, start: float = 1.0):
    """Dynamic pruning: after the i-th event (update ``cut_updates[i]``), the budget goes
    linearly from the kept fraction of level i to that of level i+1 over ``anneal_updates``
    (an int, or one per event), then stays there until the next event; after the last level,
    constant; ``start`` before the first event (paused schedule: the kept fraction of the first
    level, as the fixed schedule from the middle of its first phase on)."""
    keeps = [1.0 - float(lv) for lv in levels]
    if isinstance(anneal_updates, int):
        anneal_updates = [anneal_updates] * len(levels)

    def frac(count):
        c = jnp.asarray(count, jnp.float32)
        res = jnp.asarray(start, jnp.float32)
        for i, u in enumerate(cut_updates):
            k0, k1 = keeps[i], keeps[min(i + 1, len(keeps) - 1)]
            v = k0 + (k1 - k0) * jnp.clip((c - u) / anneal_updates[i], 0.0, 1.0)
            res = jnp.where(c >= u, v, res)
        return res

    return frac


def error_trend(hist: dict, epoch: int, window: int):
    """(error, relative decrease per epoch) at ``epoch`` from the validation errors of the last
    ``window`` epochs, or None if one is missing. window 2: raw error and (E[t-2] - E[t]) / 2 / E[t]
    (first version of the rule); window >= 3: least-squares line through the last ``window``
    epochs, its value at ``epoch`` and its slope (less sensitive to the noise of one epoch)."""
    if window <= 2:
        if str(epoch) not in hist or str(epoch - 2) not in hist:
            return None
        et = hist[str(epoch)]
        return et, (hist[str(epoch - 2)] - et) / 2.0 / et
    ys = [hist.get(str(epoch - window + 1 + i)) for i in range(window)]
    if any(y is None for y in ys):
        return None
    xm, ym = (window - 1) / 2.0, sum(ys) / window
    b = sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / sum((i - xm) ** 2 for i in range(window))
    fit = ym + b * (window - 1 - xm)
    return fit, -b / fit


def dynamic_decision(dyn: dict, cuts: list, hist: dict, epoch: int):
    """Rule for the next pruning event at the end of ``epoch`` -> (rule or None, slope).
    ``hist``: epoch (str) -> validation error (half A); ``cuts``: events so far, the last one
    with E_pre (error before it) and slope_pre (relative decrease per epoch before it), used
    when ``hist`` does not cover the epochs before it (first event).

    T compares the error with the pre-event trend: E_t <= E_pre * (1 - catchup * slope_pre * n),
    n epochs after the last pre-event epoch, i.e. the run has caught up ``catchup`` of the
    progress it would have made without the event (catchup 0: back to E_pre, first version)."""
    last = cuts[-1]
    w = int(dyn.get("slope_window", 2))
    n = epoch - last["epoch"] + 1  # epochs trained since the last event
    if n < max(int(dyn.get("min_gap", 4)), w if w > 2 else 3):
        return None, None
    et, slope = error_trend(hist, epoch, w)
    pre = error_trend(hist, last["epoch"] - 1, w) if w > 2 else None
    e_pre, s_pre = pre if pre else (last["E_pre"], last["slope_pre"])
    if e_pre is not None and s_pre is not None and et <= e_pre * (
            1.0 - float(dyn.get("catchup", 0.0)) * max(s_pre, 0.0) * n) and slope <= s_pre:
        return "T", slope
    # plateau: |slope| (window >= 3), so that a noisy rise of the error is not taken for one
    plat = abs(slope) if w > 2 else slope
    if plat < float(dyn.get("plateau", 0.0015)):
        return "P", slope
    if n >= int(dyn.get("max_gap", 16)):
        return "M", slope
    return None, slope


def virtual_epoch(x, cut_epochs, ref_cuts):
    """Dynamic pruning, paused schedule: position on the fixed-schedule run's
    clock of the real position ``x`` (epochs, float or jnp array). ``cut_epochs``: the events
    decided so far (the first one at ``ref_cuts[0]``, as the fixed schedule); ``ref_cuts``: the
    fixed schedule's events. Before the first event the clocks agree; in the phase after event
    k the clock follows the fixed run for its ``ref_cuts[k+1] - ref_cuts[k]`` epochs, then stops
    at ``ref_cuts[k+1]`` until the next event is made (needs min_gap >= that spacing); after the
    last event it runs again, so the run replays the fixed run's final decay."""
    x = jnp.asarray(x, jnp.float32)
    v = x
    for k, c in enumerate(cut_epochs):
        if k + 1 < len(ref_cuts):
            vk = ref_cuts[k] + jnp.minimum(x - c, ref_cuts[k + 1] - ref_cuts[k])
        else:
            vk = ref_cuts[k] + (x - c)
        v = jnp.where(x >= c, vk, v)
    return v


def paused_lr_schedule(fixed_schedule, cut_epochs, ref_cuts, steps_per_epoch: int, offset: int):
    """Learning rate of the fixed-schedule run read on the paused clock (virtual_epoch):
    ``count`` = optimizer updates since the start of this run, ``offset`` = updates before it."""
    def lr(count):
        x = (jnp.asarray(count, jnp.float32) + offset) / steps_per_epoch
        return fixed_schedule(virtual_epoch(x, cut_epochs, ref_cuts) * steps_per_epoch)

    return lr


def dense_log_slopes(log_path: str, metric: str, window: int = 6) -> dict:
    """Reference trend for rule A: per epoch e of a dense (never pruned) run, the slope of
    log(validation error) per epoch, least-squares over ``window`` epochs around e."""
    ref = {}
    with open(log_path) as f:
        for line in f:
            j = json.loads(line)
            if "epoch" in j and f"val/{metric}" in j:
                ref[int(j["epoch"])] = float(np.log(j[f"val/{metric}"]))
    ep = sorted(ref)
    out = {}
    for e in ep:
        lo = max(ep[0], min(e - window // 2, ep[-1] - window + 1))
        xs = [x for x in range(lo, lo + window) if x in ref]
        out[e] = float(np.polyfit(xs, [ref[x] for x in xs], 1)[0])
    return out


def dynamic_decision_v3(dyn: dict, cuts: list, hist: dict, ref_slope, epoch: int):
    """Rules A, B and C, at the end of ``epoch`` -> (rule or None, rate).
    ``rate`` = decrease per epoch of log(error of validation half A) over the last
    ``slope_window`` epochs (least squares), with, for rule "A", the reference trend removed:
    ``ref_slope(t)`` is the per-epoch change of log(error) of the dense run at the point of the
    learning-rate schedule where epoch t trained. The event is made when ``rate`` stays below
    ``threshold`` for ``consecutive`` epochs in a row (all windows after the last event):
      B (plateau)    the error no longer decreases: the run has learned what it can;
      A (dense gap)  the error no longer gains on the dense run: the event is absorbed;
      M              ``max_gap`` epochs since the last event;
    never less than ``min_gap`` epochs after the last event."""
    rule = dyn["rule"]
    last = cuts[-1]
    w = int(dyn.get("slope_window", 6))
    need = int(dyn.get("consecutive", 2))
    n = epoch - last["epoch"] + 1  # epochs trained since the last event
    if rule == "C":
        # C (channels already off): ``hist`` holds, per epoch, [share of the next event's cost
        # carried by channels whose weights are already off, cost-weighted mean relative norm
        # of the channels it would remove] (see channel_readiness). Event when that share
        # reaches ``ready_share``, or the mean norm has stopped decreasing (relative decrease
        # below ``ready_plateau`` over ``ready_lag`` epochs: waiting no longer switches them
        # off), for ``consecutive`` epochs in a row.
        if n < int(dyn.get("min_gap", 9)):
            return None, None
        lag = int(dyn.get("ready_lag", 3))

        def ok(t):
            r, r0 = hist.get(str(t)), hist.get(str(t - lag))
            if r is None or r0 is None or t - lag < last["epoch"]:
                return False
            return (r[0] >= float(dyn.get("ready_share", 0.9))
                    or (r0[1] - r[1]) < float(dyn.get("ready_plateau", 0.05)) * r0[1])

        r = hist.get(str(epoch))
        r = r[0] if r else None
        if all(ok(epoch - i) for i in range(need)):
            return "C", r
        if n >= int(dyn.get("max_gap", 25)):
            return "M", r
        return None, r
    if n < max(int(dyn.get("min_gap", 9)), w + need - 1):
        return None, None

    def rate(t):
        ts = list(range(t - w + 1, t + 1))
        if any(str(s) not in hist for s in ts):
            return None
        ys = np.log([hist[str(s)] for s in ts])
        if rule == "A":
            ys = ys - np.cumsum([ref_slope(s) for s in ts])
        return -float(np.polyfit(np.arange(w), ys, 1)[0])

    rates = [rate(epoch - i) for i in range(need)]
    if all(r is not None and r < float(dyn.get("threshold", 0.001)) for r in rates):
        return rule, rates[0]
    if n >= int(dyn.get("max_gap", 25)):
        return "M", rates[0]
    return None, rates[0]


def numuon_rank_schedule(cfg: dict, total_steps: int):
    """NuMuon cosine rank schedule: full rank for the first ``full_rank_frac`` of training,
    cosine from 1 to ``final_rank`` until ``anneal_end_frac``, then constant."""
    r_end = float(cfg.get("final_rank", 0.25))
    a = float(cfg.get("full_rank_frac", 0.1))
    b = float(cfg.get("anneal_end_frac", 0.8))

    def rank(step):
        t = jnp.clip((step / total_steps - a) / (b - a), 0.0, 1.0)
        return r_end + (1.0 - r_end) * 0.5 * (1.0 + jnp.cos(jnp.pi * t))

    return rank

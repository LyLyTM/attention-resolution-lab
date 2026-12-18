"""Pure-Python simulation of the softmax-scale "resolution" mechanism.

Reference: *Attention Regulates Resolution, Not Sharpness: A Diffraction
Limit for the Softmax Scale* (arXiv:2612.29209).

With gain-free normalized queries/keys, attention logits factor into
``s * cos(q, k)``.  The paper reports a loss-optimal scale ``s = 16`` for
both D=64 and D=128 heads (instead of ``sqrt(D)``), and reads model state
through the *resolution* ``margin / ln N`` where the margin is the top-key
logit advantage and ``ln N`` is the threshold at which one key takes half
the attention mass against N equal competitors.

This module isolates that mechanism with synthetic cosine distributions:

* closed forms for equal competitors (threshold, resolution, required s);
* a Monte-Carlo retrieval task where M relevant keys carry a shared signal
  plus value noise and the remaining keys are distractors, so the output
  MSE has an interior optimum in s (dilution vs. noise averaging);
* sweeps of the optimum against context length N, head dimension D (fixed
  cosine margin vs. random-sphere competitor spread), relevant-set size M,
  and per-channel gain absorption.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass


# --------------------------------------------------------------------------
# Closed forms: one top key against equal competitors
# --------------------------------------------------------------------------

def p_top_equal(s: float, delta: float, n: int) -> float:
    """Attention mass of a top key beating n-1 equal competitors by cosine
    margin ``delta`` at scale ``s``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    if n == 1:
        return 1.0
    return 1.0 / (1.0 + (n - 1) * math.exp(-s * delta))


def p_relevant_equal(s: float, delta: float, n: int, m: int) -> float:
    """Total mass of m relevant keys, each beating n-m equal distractors by
    cosine margin ``delta``."""
    if not 1 <= m <= n:
        raise ValueError("need 1 <= m <= n")
    if m == n:
        return 1.0
    return 1.0 / (1.0 + ((n - m) / m) * math.exp(-s * delta))


def resolution(s: float, delta: float, n: int) -> float:
    """Top-key logit margin divided by ln N (the paper's resolution)."""
    if n < 2:
        raise ValueError("n must be >= 2")
    return s * delta / math.log(n)


def required_scale(delta: float, n: int, target_resolution: float = 1.0) -> float:
    """Scale that puts the resolution at ``target_resolution``."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    return target_resolution * math.log(n) / delta


def half_mass_scale(delta: float, n: int, m: int = 1) -> float:
    """Exact scale where the relevant set takes half the mass (equal
    competitors): s * delta = ln((n-m)/m)."""
    if delta <= 0:
        raise ValueError("delta must be positive")
    if m >= n:
        return 0.0
    return math.log((n - m) / m) / delta


def implied_margin(s: float, n: int, target_resolution: float = 1.0) -> float:
    """Cosine margin that makes scale ``s`` sit at the target resolution."""
    return target_resolution * math.log(n) / s


def grad_signal(p: float) -> float:
    """d p_top / d logit_top = p (1-p): the learning signal through the
    top key's logit, maximal at p = 1/2 (resolution ~ 1)."""
    return p * (1.0 - p)


# --------------------------------------------------------------------------
# Monte-Carlo retrieval task
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Trial:
    """One query: cosines of relevant keys first, then distractors."""

    cosines: tuple[float, ...]
    m: int


def make_trials(
    n: int,
    m: int,
    rho: float,
    mu: float,
    sigma_c: float,
    trials: int,
    seed: int,
) -> list[Trial]:
    """Relevant cosines ~ Normal(rho, sigma_c), distractors ~
    Normal(mu, sigma_c), clipped to [-1, 1]."""
    rng = random.Random(seed)
    out: list[Trial] = []
    for _ in range(trials):
        rel = [min(1.0, max(-1.0, rng.gauss(rho, sigma_c))) for _ in range(m)]
        dis = [min(1.0, max(-1.0, rng.gauss(mu, sigma_c))) for _ in range(n - m)]
        out.append(Trial(tuple(rel + dis), m))
    return out


def softmax_weights(cosines: tuple[float, ...], s: float) -> list[float]:
    top = max(cosines)
    exps = [math.exp(s * (c - top)) for c in cosines]
    total = sum(exps)
    return [e / total for e in exps]


@dataclass(frozen=True)
class Metrics:
    mse: float            # output MSE vs. shared signal (value noise analytic)
    p_relevant: float     # mass on relevant keys
    p_top: float          # mass on the single largest-logit key
    entropy: float        # attention entropy (nats)
    eff_keys: float       # exp(entropy)
    top_is_relevant: float  # fraction of trials whose argmax is relevant


def evaluate(trials: list[Trial], s: float, sigma_v: float = 1.0) -> Metrics:
    """Mean metrics at scale ``s``.

    Values: relevant keys carry signal 1 + noise(0, sigma_v), distractors
    carry noise(0, sigma_v).  Given weights p, output MSE against the
    signal is exactly ``(1 - P_rel)^2 + sigma_v^2 * sum(p^2)`` in
    expectation over value noise, so no value sampling is needed.
    """
    mse = p_rel = p_top = ent = top_rel = 0.0
    for t in trials:
        w = softmax_weights(t.cosines, s)
        pr = sum(w[: t.m])
        mse += (1.0 - pr) ** 2 + sigma_v * sigma_v * sum(x * x for x in w)
        p_rel += pr
        p_top += max(w)
        ent += -sum(x * math.log(x) for x in w if x > 0.0)
        argmax = max(range(len(w)), key=lambda i: w[i])
        top_rel += 1.0 if argmax < t.m else 0.0
    k = len(trials)
    mean_ent = ent / k
    return Metrics(
        mse=mse / k,
        p_relevant=p_rel / k,
        p_top=p_top / k,
        entropy=mean_ent,
        eff_keys=math.exp(mean_ent),
        top_is_relevant=top_rel / k,
    )


def scale_grid(lo: float = 0.5, hi: float = 256.0, points: int = 49) -> list[float]:
    """Geometric grid of scales."""
    ratio = (hi / lo) ** (1.0 / (points - 1))
    return [lo * ratio ** i for i in range(points)]


def optimal_scale(
    trials: list[Trial], sigma_v: float = 1.0, grid: list[float] | None = None
) -> tuple[float, Metrics]:
    """MSE-optimal scale on a geometric grid with parabolic refinement in
    log s.  Returns (s_star, metrics at the best grid point)."""
    grid = grid or scale_grid()
    scored = [(evaluate(trials, s, sigma_v).mse, s) for s in grid]
    best_i = min(range(len(grid)), key=lambda i: scored[i][0])
    s_star = grid[best_i]
    if 0 < best_i < len(grid) - 1:
        x0, x1, x2 = (math.log(grid[best_i + d]) for d in (-1, 0, 1))
        y0, y1, y2 = (scored[best_i + d][0] for d in (-1, 0, 1))
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if denom != 0.0:
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denom
            if a > 0:
                vertex = -b / (2.0 * a)
                if x0 <= vertex <= x2:
                    s_star = math.exp(vertex)
    return s_star, evaluate(trials, s_star, sigma_v)


# --------------------------------------------------------------------------
# Per-channel gains
# --------------------------------------------------------------------------

def unit_vector(dim: int, rng: random.Random) -> list[float]:
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def gained_logits(
    q: list[float], keys: list[list[float]], gains: list[float], s: float
) -> list[float]:
    """Logits s * (gains . q) . k with no renormalization after the gain."""
    gq = [g * x for g, x in zip(gains, q)]
    return [s * sum(a * b for a, b in zip(gq, k)) for k in keys]


def gain_trial(
    dim: int,
    n_keys: int,
    rho: float,
    gain_sigma: float,
    seed: int,
) -> dict[str, float]:
    """One query with a planted target key at cosine ``rho`` and random
    distractor keys; compare cosine margins with/without lognormal
    per-channel gains on the query.

    Returns the target-vs-mean-distractor margin before/after gains and
    the RMS gain (the factor a uniform gain would fold into s).
    """
    rng = random.Random(seed)
    q = unit_vector(dim, rng)
    # target key at exact cosine rho with q
    perp = unit_vector(dim, rng)
    dot = sum(a * b for a, b in zip(perp, q))
    perp = [a - dot * b for a, b in zip(perp, q)]
    norm = math.sqrt(sum(x * x for x in perp))
    perp = [x / norm for x in perp]
    target = [rho * a + math.sqrt(1.0 - rho * rho) * b for a, b in zip(q, perp)]
    keys = [target] + [unit_vector(dim, rng) for _ in range(n_keys - 1)]
    gains = [math.exp(rng.gauss(0.0, gain_sigma)) for _ in range(dim)]

    plain = [sum(a * b for a, b in zip(q, k)) for k in keys]
    gained = gained_logits(q, keys, gains, 1.0)
    rms_gain = math.sqrt(sum(g * g for g in gains) / dim)
    return {
        "margin_plain": plain[0] - sum(plain[1:]) / (n_keys - 1),
        "margin_gained": gained[0] - sum(gained[1:]) / (n_keys - 1),
        "rms_gain": rms_gain,
        "margin_gained_over_rms": (gained[0] - sum(gained[1:]) / (n_keys - 1)) / rms_gain,
    }

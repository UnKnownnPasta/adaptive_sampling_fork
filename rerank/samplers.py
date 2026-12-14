"""Samplers compared in the S5-S7 re-rank. All return (image float32 (H,W,3), rays per pixel int32 (H,W)).

uniform        - avg_spp rays in every pixel.
sigma_over_n   - port of the sigma-over-n-revision branch's adaptive() at its best sweep config
                 (8 spp pilot thrown away, 5x5 shrinkage k=2, 3x3 smoothed sigma, one-shot n ~ sigma, floor 2).
pooled         - new: every ray is kept. Rounds of n ~ sigma (water-filling, the MSE optimum), with
                 sigma estimated from the NEIGHBOURS only (the pixel's own samples are left out, so how
                 many rays a pixel gets never depends on its own values: no adaptive-sampling bias in the
                 one-shot case). The neighbourhood grows until it holds >= pool_target samples, so it
                 starts wide when every pixel only has the pilot and tightens as rays accumulate.
oracle         - n ~ sigma from the 4096 spp reference stats (no pilot cost). An in-sample ceiling, not a method.
Person B's original iterative adaptive (naive / safe / safe_abs) is imported unchanged from sampler/samplers.py.
"""

import numpy as np

from rerank.core import Acc, P, WIDTH, HEIGHT, load_reference

# ------------------------------------------------------------------------- helpers


def box_sum(a, r):
    """(2r+1)^2 window sum, edge-replicated."""
    if r <= 0:
        return a.astype(np.float64).copy()
    h, w = a.shape
    k = 2 * r + 1
    p = np.pad(a.astype(np.float64), r, mode="edge")
    cs = np.zeros((h + k, w + k))
    cs[1:, 1:] = p.cumsum(0).cumsum(1)
    return cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]


def _jitter(n, seed):
    """Deterministic per-pixel tie-breaker in [0, 1)."""
    return np.random.default_rng(int(seed) % (2 ** 63)).random(n)


def round_alloc(exact, total, seed):
    """Integer counts >= floor(exact) summing to `total` (largest remainder, seeded ties)."""
    exact = np.maximum(exact, 0.0)
    base = np.floor(exact).astype(np.int64)
    left = int(total - base.sum())
    if left > 0:
        frac = exact - base + 1e-9 * _jitter(exact.size, seed).reshape(exact.shape)
        idx = np.argpartition(frac.ravel(), -left)[-left:]
        base.ravel()[idx] += 1
    elif left < 0:  # only from float round-off
        frac = exact - base
        idx = np.argpartition(frac.ravel(), -left - 1)[: -left]
        base.ravel()[idx] -= 1
        base = np.maximum(base, 0)
    return base


def waterfill(w, floor, total):
    """Continuous n_i = max(floor_i, lam * w_i) with sum n_i = total (bisection on lam)."""
    w = np.maximum(w, 0.0)
    floor = np.broadcast_to(floor, w.shape).astype(np.float64)
    if total <= floor.sum() or w.sum() <= 0:
        return floor + (total - floor.sum()) / w.size
    lo, hi = 0.0, 1.0
    while np.maximum(floor, hi * w).sum() < total:
        hi *= 2.0
    for _ in range(80):
        lam = 0.5 * (lo + hi)
        if np.maximum(floor, lam * w).sum() > total:
            hi = lam
        else:
            lo = lam
    n = np.maximum(floor, lo * w)
    return n * (total / n.sum()) if n.sum() > 0 else n


def pixel_var(S, S2, N):
    """Unbiased per-pixel variance of one ray, averaged over channels (what RMSE weighs)."""
    n = np.maximum(N, 2)[..., None]
    v = np.maximum(0.0, (S2 - S * S / n) / (n - 1)).mean(axis=2)
    return np.where(N >= 2, v, 0.0)


RADII = (1, 2, 3, 4, 6, 8, 12, 16, 24)


def pooled_sigma(S, S2, N, pool_target, leave_self_out=True):
    """sigma_i from the smallest square neighbourhood holding >= pool_target samples
    (degrees of freedom N_j - 1), weights = dof. Own pixel excluded when leave_self_out."""
    v = pixel_var(S, S2, N)
    dof = np.maximum(N - 1, 0).astype(np.float64)
    wv = dof * v
    out = np.full(N.shape, np.nan)
    for r in RADII:
        A = box_sum(wv, r)
        C = box_sum(dof, r)
        if leave_self_out:
            A = A - wv
            C = C - dof
        take = np.isnan(out) & (C >= pool_target)
        out[take] = A[take] / C[take]
        if not np.isnan(out).any():
            break
    rest = np.isnan(out)
    if rest.any():
        out[rest] = wv.sum() / max(dof.sum(), 1.0)
    return np.sqrt(np.maximum(out, 0.0))


def pooled_display_sigma(S, S2, N, pool_target, avg_spp, leave_self_out=True):
    """Per-pixel weight for the error of the DISPLAYED image (clip, then gamma 1/2.2).
    Delta method per channel: display noise ~ g'(mu_c) * sigma_c, with g' = 0 once mu >= 1 (clipped
    to white: noise there is invisible) and mu kept above its own noise level sigma_c/sqrt(avg_spp)
    so dark pixels do not get an infinite weight. mu and sigma both come from the neighbours only."""
    n = np.maximum(N, 2)[..., None].astype(np.float64)
    v = np.where((N >= 2)[..., None], np.maximum(0.0, (S2 - S * S / n) / (n - 1)), 0.0)
    dof = np.maximum(N - 1, 0).astype(np.float64)
    var = np.full(S.shape, np.nan)
    for r in RADII:
        A = np.stack([box_sum(dof * v[..., c], r) for c in range(3)], -1)
        C = box_sum(dof, r)
        if leave_self_out:
            A = A - (dof[..., None] * v)
            C = C - dof
        take = np.isnan(var[..., 0]) & (C >= pool_target)
        var[take] = A[take] / C[take][:, None]
        if not np.isnan(var[..., 0]).any():
            break
    rest = np.isnan(var[..., 0])
    if rest.any():
        var[rest] = (dof[..., None] * v).sum((0, 1)) / max(dof.sum(), 1.0)
    # mean from the 3x3 ring (edges in colour are sharp; the mean is far less noisy than the variance)
    Ns = box_sum(N.astype(np.float64), 1) - (N if leave_self_out else 0)
    mu = np.stack([box_sum(S[..., c], 1) - (S[..., c] if leave_self_out else 0) for c in range(3)], -1)
    mu = mu / np.maximum(Ns, 1.0)[..., None]
    sig = np.sqrt(np.maximum(var, 0.0))
    mu_eff = np.maximum(mu, 0.0) + sig / np.sqrt(float(avg_spp))
    gp = np.where(mu < 1.0, (1 / 2.2) * np.maximum(mu_eff, 1e-4) ** (1 / 2.2 - 1.0), 0.0)
    return np.sqrt(np.mean((gp * sig) ** 2, axis=2))


# ------------------------------------------------------------------------- samplers


def uniform(scene, avg_spp, seed):
    acc = Acc(scene)
    acc.add(np.full((HEIGHT, WIDTH), avg_spp, dtype=np.int64), seed)
    return acc.image(), acc.N.astype(np.int32)


def pooled(scene, avg_spp, seed, pilot=8, rounds=4, pool_target=1024, leave_self_out=True,
           target="linear", return_acc=False):
    """target='linear' minimises RMSE of the stored (linear) image; target='display' minimises
    RMSE of the gamma-2.2 PNG."""
    acc = Acc(scene)
    total = int(avg_spp) * P
    pilot = int(min(pilot, max(1, avg_spp // 4)))
    acc.add(np.full((HEIGHT, WIDTH), pilot, dtype=np.int64), seed)
    for k in range(rounds):
        remaining = total - int(acc.N.sum())
        if remaining <= 0:
            break
        if target == "display":
            sig = pooled_display_sigma(acc.S, acc.S2, acc.N, pool_target, avg_spp, leave_self_out)
        else:
            sig = pooled_sigma(acc.S, acc.S2, acc.N, pool_target, leave_self_out)
        # best final allocation given what we know now, with what is already spent as the floor
        goal = waterfill(sig, acc.N.astype(np.float64), float(total))
        want = np.maximum(goal - acc.N, 0.0)
        # this round spends an equal share of what is left (last round spends all of it)
        spend = remaining if k == rounds - 1 else remaining // (rounds - k)
        if want.sum() <= 0:
            want = np.ones_like(want)
        inc = round_alloc(want * (spend / want.sum()), spend, seed * 31 + k)
        acc.add(inc, seed)
    assert int(acc.N.sum()) == total, (int(acc.N.sum()), total)
    if return_acc:
        return acc
    return acc.image(), acc.N.astype(np.int32)


# ---- port of the sigma-over-n-revision adaptive() (default = its best sweep config)

def _box_mean(a, r):
    return box_sum(a, r) / float((2 * r + 1) ** 2)


def sigma_over_n(scene, avg_spp, seed, pilot_spp=8, shrink_k=2.0, floor_spp=2):
    n_pilot = min(int(pilot_spp), max(2, int(avg_spp) - 1))
    total = int(avg_spp) * P
    pil = Acc(scene)
    pil.add(np.full((HEIGHT, WIDTH), n_pilot, dtype=np.int64), seed)
    v = pixel_var(pil.S, pil.S2, pil.N)
    vt = ((n_pilot - 1.0) * v + shrink_k * _box_mean(v, 2)) / (n_pilot - 1.0 + shrink_k)
    sig = _box_mean(np.sqrt(np.maximum(vt, 0.0)), 1)
    final_budget = total - n_pilot * P
    rem = final_budget - floor_spp * P
    exact = floor_spp + rem * sig / sig.sum()
    n_final = round_alloc(exact, final_budget, seed)
    fin = Acc(scene)  # independent buffer; the pilot rays are not in the image
    fin.rounds = 1000  # distinct seed stream from the pilot
    fin.add(n_final, seed)
    return fin.image(), (n_final + n_pilot).astype(np.int32)


def oracle(scene, avg_spp, seed, name, floor_spp=2):
    _, var_c, _ = load_reference(name)
    sig = np.sqrt(var_c.mean(2))
    n = round_alloc(waterfill(sig, float(floor_spp), float(avg_spp * P)), avg_spp * P, seed)
    acc = Acc(scene)
    acc.add(n, seed)
    return acc.image(), acc.N.astype(np.int32)

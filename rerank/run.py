"""Re-rank every sampler we have on the enclosed scenes S5-S7 (equal rays, several seeds, paired stats).

    python -m rerank.run                       # all methods, budgets 32,64,128, test seeds
    python -m rerank.run s6 64 uniform,pooled  # subset

Writes results/rerank/runs.csv (one row per scene/budget/method/seed, appended, resumable),
and out/<scene>_<method>_<budget>.npy + _samples.npy for the first seed (contract files).
"""

import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rerank.core import Scene, load_reference, rmse, display_rmse, rel_rmse  # noqa: E402
from rerank import samplers as sm  # noqa: E402
from scenes import s5, s6, s7  # noqa: E402

SCENES = {"s5": s5, "s6": s6, "s7": s7}
BUDGETS = [32, 64, 128]
TEST_SEEDS = [11, 22, 33, 44, 55]  # reference used 1001, tuning used 101/202


def _person_b(variant):
    """Person B's original iterative sampler from sampler/samplers.py, unchanged."""
    from sampler import samplers as pb
    kw = {"naive": dict(safe=False), "safe": dict(safe=True),
          "safe_abs": dict(safe=True, relative=False)}[variant]
    return lambda sc, name, b, s: pb.adaptive(sc.mod, b, s, **kw)


METHODS = {
    "uniform": lambda sc, name, b, s: sm.uniform(sc, b, s),
    "pooled": lambda sc, name, b, s: sm.pooled(sc, b, s),
    "pooled_1shot": lambda sc, name, b, s: sm.pooled(sc, b, s, rounds=1),
    "pooled_display": lambda sc, name, b, s: sm.pooled(sc, b, s, target="display"),
    "sigma_over_n": lambda sc, name, b, s: sm.sigma_over_n(sc, b, s),
    "safe_abs": _person_b("safe_abs"),
    "safe": _person_b("safe"),
    "naive": _person_b("naive"),
    "oracle": lambda sc, name, b, s: sm.oracle(sc, b, s, name),
}

OUT_CSV = "results/rerank/runs.csv"
FIELDS = ["scene", "budget", "method", "seed", "rmse", "display_rmse", "rel_rmse",
          "seconds", "rays", "n_min", "n_max", "mean_signed_err"]


def main(scenes, budgets, methods, seeds):
    os.makedirs("results/rerank", exist_ok=True)
    os.makedirs("out", exist_ok=True)
    done = set()
    if os.path.exists(OUT_CSV):
        with open(OUT_CSV) as f:
            done = {(r["scene"], int(r["budget"]), r["method"], int(r["seed"])) for r in csv.DictReader(f)}
    for name in scenes:
        ref, _, _ = load_reference(name)
        sc = Scene(SCENES[name])
        sm.uniform(sc, 1, 0)  # JIT warm-up outside the timings
        for b in budgets:
            for seed in seeds:  # methods interleaved per seed so machine-load drift hits all alike
                for meth in methods:
                    if (name, b, meth, seed) in done:
                        continue
                    t0 = time.perf_counter()
                    img, n = METHODS[meth](sc, name, b, seed)
                    secs = time.perf_counter() - t0
                    if seed == seeds[0]:
                        np.save(f"out/{name}_{meth}_{b}.npy", img.astype(np.float32))
                        np.save(f"out/{name}_{meth}_{b}_samples.npy", n.astype(np.int32))
                    row = dict(scene=name, budget=b, method=meth, seed=seed,
                               rmse=rmse(img, ref), display_rmse=display_rmse(img, ref),
                               rel_rmse=rel_rmse(img, ref), seconds=secs, rays=int(n.sum()),
                               n_min=int(n.min()), n_max=int(n.max()),
                               mean_signed_err=float(np.mean(img.astype(np.float64) - ref)))
                    new = not os.path.exists(OUT_CSV)
                    with open(OUT_CSV, "a", newline="") as f:
                        w = csv.DictWriter(f, fieldnames=FIELDS)
                        if new:
                            w.writeheader()
                        w.writerow(row)
                    print(f"{name} {b:4d} {meth:13s} seed {seed:3d}  rmse {row['rmse']:.5f}  "
                          f"disp {row['display_rmse']:.5f}  {secs:6.1f}s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0].split(",") if len(a) > 0 else list(SCENES),
         [int(x) for x in a[1].split(",")] if len(a) > 1 else BUDGETS,
         a[2].split(",") if len(a) > 2 else list(METHODS),
         [int(x) for x in a[3].split(",")] if len(a) > 3 else TEST_SEEDS)

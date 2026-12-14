"""Is `pooled` unbiased? Render K independent runs, average them, and compare to the reference
pixel by pixel. For an unbiased sampler, z = (mean_K - ref) / sqrt(var(mean_K) + var(ref)) is ~N(0,1),
so mean(z^2) ~ 1 (a bit above 1 with few runs). Person B's safe_abs is included. Uniform (unbiased by construction) is run the same way as the control.

    python -m rerank.bias_check s7 32 12
Appends to results/rerank/bias_check.csv.
"""

import csv
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rerank.core import Scene, load_reference  # noqa: E402
from rerank import samplers as sm  # noqa: E402
from scenes import s5, s6, s7  # noqa: E402

SCENES = {"s5": s5, "s6": s6, "s7": s7}


def main(name, budget, K):
    ref, var_ref_c, spp_ref = load_reference(name)
    sc = Scene(SCENES[name])
    rows = []
    from sampler import samplers as pb
    fns = {"uniform": lambda k: sm.uniform(sc, budget, 5000 + k),
           "pooled": lambda k: sm.pooled(sc, budget, 5000 + k),
           "safe_abs": lambda k: pb.adaptive(SCENES[name], budget, 5000 + k, safe=True, relative=False)}
    for meth, fn in fns.items():
        imgs = np.stack([fn(k)[0].astype(np.float64) for k in range(K)])
        mean = imgs.mean(0)
        var_mean = imgs.var(0, ddof=1) / K
        z2 = (mean - ref) ** 2 / (var_mean + var_ref_c / spp_ref + 1e-30)
        ok = (var_mean + var_ref_c / spp_ref) > 0
        rows.append(dict(scene=name, budget=budget, runs=K, method=meth,
                         mean_z2=float(z2[ok].mean()), frac_abs_z_gt3=float((z2[ok] > 9).mean()),
                         mean_signed_err=float((mean - ref).mean()),
                         rel_signed_err=float((mean - ref).mean() / ref.mean())))
        print(rows[-1], flush=True)
    path = "results/rerank/bias_check.csv"
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

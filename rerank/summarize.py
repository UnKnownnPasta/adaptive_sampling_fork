"""Summarise results/rerank/runs.csv into the ranking tables (results/rerank/ranking.md, summary.csv).

Per scene/budget/method, against uniform at the same seed:
  ratio      = RMSE_method / RMSE_uniform (equal rays), mean over seeds, with a paired 95% t-interval
  wins       = seeds where the method beat uniform
  eq_time    = RMSE_method / RMSE_uniform-given-the-same-wall-time. Uniform's error is fitted per
               scene as MSE(spp) = a/spp + c (c = the 4096 spp reference's own noise) from its runs at
               all budgets, then read off at spp = budget * t_method / t_uniform.
"""

import csv
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rerank.core import load_reference  # noqa: E402

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan")
    return T95.get(len(x), 1.96) * x.std(ddof=1) / np.sqrt(len(x))


def main(path="results/rerank/runs.csv", metric="rmse"):
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(dict)  # (scene, budget, method) -> {seed: row}
    for r in rows:
        by[(r["scene"], int(r["budget"]), r["method"])][int(r["seed"])] = r
    scenes = sorted({k[0] for k in by})
    budgets = sorted({k[1] for k in by})
    methods = sorted({k[2] for k in by})

    # uniform error model per scene: MSE = a/spp + c
    model = {}
    for s in scenes:
        _, var_c, spp_ref = load_reference(s)
        c = float(var_c.mean()) / spp_ref
        pts = [(b, float(r[metric]) ** 2) for b in budgets for r in by.get((s, b, "uniform"), {}).values()]
        if metric == "rmse" and pts:
            a = np.mean([(m - c) * b for b, m in pts])
            model[s] = (a, c)

    out = []
    for s in scenes:
        for b in budgets:
            uni = by.get((s, b, "uniform"), {})
            t_uni = np.median([float(r["seconds"]) for r in uni.values()]) if uni else np.nan
            for m in methods:
                runs = by.get((s, b, m), {})
                seeds = sorted(set(runs) & set(uni))
                if not seeds:
                    continue
                e = np.array([float(runs[k][metric]) for k in seeds])
                eu = np.array([float(uni[k][metric]) for k in seeds])
                ratio = e / eu
                t_m = np.median([float(runs[k]["seconds"]) for k in seeds])
                eq_time = np.nan
                if s in model:
                    a, c = model[s]
                    eq_time = float(np.mean(e)) / np.sqrt(a / (b * t_m / t_uni) + c)
                out.append(dict(scene=s, budget=b, method=m, seeds=len(seeds),
                                err_mean=e.mean(), err_std=e.std(ddof=1) if len(e) > 1 else 0.0,
                                ratio=ratio.mean(), ratio_ci95=ci95(ratio),
                                gain_pct=100 * (1 - ratio.mean()),
                                wins=f"{int((e < eu).sum())}/{len(seeds)}",
                                time_ratio=t_m / t_uni, eq_time_ratio=eq_time,
                                n_max=max(int(runs[k]["n_max"]) for k in seeds),
                                bias=np.mean([float(runs[k]["mean_signed_err"]) for k in seeds])))
    os.makedirs("results/rerank", exist_ok=True)
    tag = "" if metric == "rmse" else f"_{metric}"
    with open(f"results/rerank/summary{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # ranking: mean equal-ray ratio over all S5-S7 cells (lower is better); oracle shown apart
    agg = defaultdict(list)
    for r in out:
        agg[r["method"]].append(r)
    rank = sorted((m for m in agg if m not in ("uniform", "oracle")),
                  key=lambda m: np.mean([r["ratio"] for r in agg[m]]))
    lines = [f"# Re-rank on S5-S7 ({metric}, lower ratio = better; uniform = 1.000)", "",
             "| Rank | Method | Mean ratio (equal rays) | Mean ratio (equal time) | Cells beating uniform (all seeds) | Seed wins |",
             "| --- | --- | --- | --- | --- | --- |"]
    for i, m in enumerate(rank + [x for x in ("oracle",) if x in agg], 1):
        rs = agg[m]
        allwin = sum(1 for r in rs if r["wins"].split("/")[0] == r["wins"].split("/")[1])
        w = sum(int(r["wins"].split("/")[0]) for r in rs)
        n = sum(int(r["wins"].split("/")[1]) for r in rs)
        lab = "ceiling" if m == "oracle" else str(i)
        lines.append(f"| {lab} | {m} | {np.mean([r['ratio'] for r in rs]):.3f} | "
                     f"{np.nanmean([r['eq_time_ratio'] for r in rs]):.3f} | {allwin}/{len(rs)} | {w}/{n} |")
    lines += ["", "| Scene | Budget | Method | Error (mean +- sd) | Ratio vs uniform [95% CI] | Gain | Wins | Time ratio | Equal-time ratio | Mean signed err |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = ["uniform"] + rank + ["oracle"]
    for r in sorted(out, key=lambda r: (r["scene"], r["budget"], order.index(r["method"]) if r["method"] in order else 99)):
        lines.append(f"| {r['scene'].upper()} | {r['budget']} | {r['method']} | {r['err_mean']:.5f} +- {r['err_std']:.5f} | "
                     f"{r['ratio']:.3f} [{r['ratio'] - r['ratio_ci95']:.3f}, {r['ratio'] + r['ratio_ci95']:.3f}] | "
                     f"{r['gain_pct']:+.1f}% | {r['wins']} | {r['time_ratio']:.2f}x | {r['eq_time_ratio']:.3f} | {r['bias']:+.5f} |")
    open(f"results/rerank/ranking{tag}.md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(metric=sys.argv[1] if len(sys.argv) > 1 else "rmse")

"""Figures for the S5-S7 re-rank, from out/<scene>_<method>_<budget>.npy (first test seed) and
results/rerank/summary.csv.

  results/rerank/fig_<scene>_<budget>.png  reference | uniform | sigma_over_n | pooled, then
                                           their |error| maps and rays-per-pixel maps
  results/rerank/fig_ratio.png             RMSE ratio vs uniform per budget, every method
"""

import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from rerank.core import load_reference, display, rmse  # noqa: E402

D = "results/rerank"
SHOW = ["uniform", "sigma_over_n", "pooled"]


def lum(img):
    return img @ np.array([0.2126, 0.7152, 0.0722])


def panels(scene, budget):
    ref, _, _ = load_reference(scene)
    imgs = {m: np.load(f"out/{scene}_{m}_{budget}.npy") for m in SHOW}
    ns = {m: np.load(f"out/{scene}_{m}_{budget}_samples.npy") for m in SHOW}
    err = {m: np.abs(lum(imgs[m].astype(np.float64)) - lum(ref)) for m in SHOW}
    emax = np.quantile(np.concatenate([e.ravel() for e in err.values()]), 0.99)
    nmax = max(np.quantile(n, 0.995) for n in ns.values())
    fig, ax = plt.subplots(3, 4, figsize=(16, 9.6))
    ax[0, 0].imshow(display(ref)[::-1])
    ax[0, 0].set_title(f"{scene.upper()} reference (4096 spp)")
    for j, m in enumerate(SHOW, 1):
        ax[0, j].imshow(display(imgs[m])[::-1])
        ax[0, j].set_title(f"{m} @ {budget} spp avg   RMSE {rmse(imgs[m], ref):.4f}")
        ax[1, j].imshow(err[m][::-1], cmap="inferno", vmin=0, vmax=emax)
        ax[1, j].set_title(f"|error| (luminance), {m}")
        im = ax[2, j].imshow(ns[m][::-1], cmap="viridis", vmin=0, vmax=nmax)
        ax[2, j].set_title(f"rays per pixel, {m} (max {ns[m].max()})")
    _, var_c, _ = load_reference(scene)
    ax[1, 0].imshow(np.sqrt(var_c.mean(2))[::-1], cmap="magma",
                    vmax=np.quantile(np.sqrt(var_c.mean(2)), 0.99))
    ax[1, 0].set_title("true per-ray sigma (reference)")
    ax[2, 0].axis("off")
    fig.colorbar(im, ax=ax[2, 0], fraction=0.5, label="rays per pixel")
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(f"{D}/fig_{scene}_{budget}.png", dpi=90)
    plt.close(fig)


def ratio_plot():
    rows = list(csv.DictReader(open(f"{D}/summary.csv")))
    scenes = sorted({r["scene"] for r in rows})
    methods = [m for m in ["pooled", "pooled_display", "sigma_over_n", "safe_abs", "safe", "naive", "oracle"]
               if any(r["method"] == m for r in rows)]
    fig, ax = plt.subplots(1, len(scenes), figsize=(5 * len(scenes), 4), sharey=True)
    for a, s in zip(np.atleast_1d(ax), scenes):
        for m in methods:
            rs = sorted((r for r in rows if r["scene"] == s and r["method"] == m), key=lambda r: int(r["budget"]))
            b = [int(r["budget"]) for r in rs]
            y = [float(r["ratio"]) for r in rs]
            e = [float(r["ratio_ci95"]) for r in rs]
            a.errorbar(b, y, yerr=e, marker="o", capsize=3, label=m,
                       linestyle="--" if m == "oracle" else "-")
        a.axhline(1.0, color="k", lw=1)
        a.set_xscale("log", base=2)
        a.set_title(f"{s.upper()}: RMSE / uniform RMSE (equal rays)")
        a.set_xlabel("average rays per pixel")
    np.atleast_1d(ax)[0].set_ylabel("ratio (below 1 = better than uniform)")
    np.atleast_1d(ax)[-1].legend()
    fig.tight_layout()
    fig.savefig(f"{D}/fig_ratio.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    for s in ("s5", "s6", "s7"):
        for b in (64,):
            if os.path.exists(f"out/{s}_pooled_{b}.npy"):
                panels(s, b)
    ratio_plot()

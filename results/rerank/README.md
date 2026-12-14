# Re-rank of adaptive sampling on the enclosed scenes S5-S7

Renderer and scenes: branch `renderer-s5-s7` (unchanged). References: `reference/s{5,6,7}_stats.npz` (4096 spp, seed 1001).
Code: `rerank/` (nothing in `renderer/`, `scenes/` or `sampler/` was modified; Person B's sampler is imported as is).

## Verdict

**Yes, adaptive sampling beats uniform on S5-S7 unmistakably, in the error the renderer stores (linear radiance):**
the new `pooled` sampler (4-round, and its strictly unbiased one-shot version, which we recommend) wins **45 out of 45** paired runs (3 scenes x 3 budgets x 5 test seeds), every 95% interval
is far from 1.0, the image is unbiased, and the win holds at equal wall-clock time.

| Scene | RMSE / uniform RMSE, equal rays (32 / 64 / 128 spp) | Equal time (64 spp) | Best possible (oracle) |
| --- | --- | --- | --- |
| S5 Cornell room, 3 lights | 0.853 / 0.852 / 0.849 | 0.859 | 0.83 |
| S6 corridor, small far light | **0.648 / 0.650 / 0.647** | 0.638 | 0.63 |
| S7 cluttered tabletop + DoF | 0.916 / 0.908 / 0.904 | 0.940 | 0.90 |

In plain terms, uniform needs about **1.38x (S5), 2.4x (S6) and 1.2x (S7) as many rays** to match pooled's error.
pooled captures 88-94% of the oracle's gain at 64 spp (the oracle knows the true per-pixel noise from the 4096 spp reference).

**But not in the displayed PNG (clip + gamma 2.2).** No sampler gives a clear win there on these scenes, and
it is not a tuning problem: even an allocation built from the *true* per-pixel noise can gain at most ~3-5% in
display space here (delta-method bound from the reference stats), because gamma squashes exactly the bright, noisy
pixels where adaptive sampling saves rays. The display-targeted variant `pooled_display` does reach +2-4% on S5 and
S7 (5/5 seeds) but loses 1-4% on S6 at 64/128 spp, costs up to 15% more time (it moves rays into pixels with longer
paths), and makes the linear error much worse. So: a better physical estimate, not a visibly better JPEG/PNG.

## Ranking (linear RMSE, the project's metric)

| Rank | Method | Mean ratio, equal rays | Mean ratio, equal time | Cells won on every seed | Seed wins | Image brightness vs reference |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **pooled** (new, 4 rounds) | **0.803** | **0.816** | 9/9 | 45/45 | whole image within +-0.2%; small local dip in S6 shadows (see bias check) |
| 2 | **pooled_1shot** (new, recommended) | **0.825** | **0.837** | 9/9 | 45/45 | unbiased by construction, checked |
| 3 | safe_abs (Person B) | 0.841 | 0.856 | 7/9 | 41/45 | **2-8% too dark** at 64-128 spp |
| 4 | sigma_over_n (revision branch) | 0.984 | 0.984 | 5/9 | 31/45 | unbiased |
| 5 | naive (Person B) | 1.250 | 1.280 | 0/9 | 6/45 | 11-34% too dark |
| 6 | safe (Person B) | 1.344 | 1.373 | 1/9 | 11/45 | 9-32% too bright |
| 7 | pooled_display (new, PNG-targeted) | 1.452 | 1.494 | 0/9 | 0/45 | unbiased |
| - | oracle (ceiling, not a method) | 0.785 | 0.791 | 9/9 | 45/45 | unbiased |

Full per-cell tables with 95% intervals: [`ranking.md`](ranking.md) (linear) and
[`ranking_display_rmse.md`](ranking_display_rmse.md) (displayed PNG). Raw runs: [`runs.csv`](runs.csv).

### Why safe_abs is not #1 even where its RMSE is lower

On S5/S6 at 64-128 spp safe_abs has a *lower* RMSE than the oracle, which no unbiased allocation can do. It gets
there by being biased: it keeps adding rays to pixels whose own samples looked noisy (usually because they caught a
firefly), and stops early on pixels that did not. Rare bright contributions are diluted where they appeared and
missing where they did not, so the image comes out **2-8% darker than the reference** (S6: -6.7% at 64, -8.0% at 128).
That trades a wrong image for fewer fireflies. See the bias check below. At 32 spp it is identical to uniform (its
first pass already spends 32 rays everywhere), and on S7 it is behind pooled at every budget.

## Why the earlier sigma/n sampler only got ~2% here

Measured directly with the reference noise (`mean(sigma_ref^2 / n)` predicts each allocation's MSE):

1. **It throws away its pilot.** 8 of 32 rays (25%) or 8 of 64 (12.5%) are rendered only to choose the allocation
   and are not in the image. That alone turns S5 at 32 spp into a loss (1.04).
2. **8-sample variance per pixel is mostly noise in enclosed scenes.** The correlation between log sigma from an
   8 spp pilot and the true sigma is 0.21 on S5 and 0.34 on S7; 24% of S6 pixels show *zero* variance in 8 samples
   because most paths miss the small far light. A 5x5 shrink + 3x3 blur is far too local.

## What `pooled` does (rerank/samplers.py)

- 8 spp pilot everywhere, then 4 rounds (`pooled`) or a single round (`pooled_1shot`); **every ray is kept** in the image.
- Per pixel noise sigma is estimated **from the neighbours only** (the pixel's own samples are left out), from the
  smallest square window that holds >= 1024 samples. It starts wide (about 11x11 when each pixel has 8 samples) and
  tightens as rays accumulate. Leaving the pixel out means how many rays it gets does not depend on its own values,
  which is what keeps the image unbiased.
- Each round water-fills toward the MSE-optimal allocation n_i ~ sigma_i (already-spent rays are the floor) and
  spends an equal share of what is left.
- Tuned on seed 101 only ([`tuning_pooled_64spp_seed101.log`](tuning_pooled_64spp_seed101.log), 9 configs); one
  setting for all scenes; evaluated on test seeds 11-55. Its time ratio is 0.97-1.09x uniform; the oracle, which has no
  bookkeeping at all, shows almost the same (0.95-1.06x), so the extra time is rays landing in pixels with longer paths.

## Bias check

Ten extra runs per method at 64 spp (seeds 5000-5009), averaged and compared with the reference
([`bias_check.csv`](bias_check.csv)). Uniform is the control: it is unbiased by construction, so its numbers show how much
10 heavy-tailed runs wobble on their own (mean z^2 is ~1 only for light-tailed noise).

| Scene | Whole-image brightness: uniform / pooled / safe_abs | Per-pixel mean z^2: uniform / pooled / safe_abs |
| --- | --- | --- |
| S5 | +0.00% / -0.05% / **-2.19%** | 2.43 / 2.63 / 2.80 |
| S6 | +0.16% / -0.14% / **-6.79%** | 1.86 / 2.61 / 2.67 |
| S7 | +0.02% / +0.00% / -0.32% | 1.95 / 1.95 / 1.99 |

S6 closer look ([`bias_diag_s6.log`](bias_diag_s6.log), [`bias_diag_s6_1shot.log`](bias_diag_s6_1shot.log),
`rerank/bias_diag_s6.py`): pixels grouped by how many rays pooled gave them; mean signed error of each group in units of
its standard error (|value| <~ 2 is noise).

| Rays received | Share | pooled 4-round | pooled one-shot | uniform 32 spp | uniform 64 spp |
| --- | --- | --- | --- | --- | --- |
| 0-20 | 3% | -1.6 | -0.8 | -1.2 | -1.4 |
| 20-40 | 34% | **-3.4** | -0.6 | +0.4 | +1.6 |
| 40-80 | 50% | **-2.6** | -0.5 | -1.1 | -0.3 |
| 80-200 | 9% | +0.5 | +0.7 | -1.1 | -2.2 |
| 200+ | 4% | +0.6 | +1.8 | +0.6 | +0.4 |

Most of pooled's extra z^2 is the heavy-tail effect of giving those pixels fewer rays (uniform at 32 spp shows the same).
But the 4-round version also has a small real darkening in the pixels it starves: across rounds, a firefly in one pixel
raises its neighbours' sigma estimates, they get more rays, some land back on it and dilute it. The one-shot version
decides each pixel's rays from its neighbours' pilot rays only, so its count is independent of its own samples (up to one
pixel's share in the global normaliser): unbiased by construction, and the check agrees. It costs ~2 points of gain
(0.825 vs 0.803), so **`pooled_1shot` is the recommended default**.

## Figures

- [`report.pdf`](report.pdf): plain-language write-up of everything here, built by `python -m rerank.report`.
- [`fig_ratio.png`](fig_ratio.png): RMSE ratio vs uniform per budget, all methods, 95% intervals.
- [`fig_s5_64.png`](fig_s5_64.png), [`fig_s6_64.png`](fig_s6_64.png), [`fig_s7_64.png`](fig_s7_64.png): reference,
  uniform, sigma_over_n and pooled at 64 spp; their error maps; where the rays went.

## Method notes and caveats

- Equal rays: every method spends exactly budget x 120 000 rays (asserted). Paired by seed against uniform.
- Equal time: uniform's error is modelled per scene as MSE = a/spp + c (c = the reference's own noise) and read at
  the spp uniform could afford in the method's median wall time. 4 threads, methods interleaved per seed.
- Error is measured against a 4096 spp reference whose own noise is included in every RMSE; it makes all gains look
  slightly smaller, not larger.
- The tuning used the same three scenes (different seeds). The setting is one global choice from a 9-point sweep and
  the sweep is flat around it, but a new scene type should be checked rather than assumed.
- Reproduce: `python -m rerank.run`, `python -m rerank.run s5,s6,s7 32,64,128 uniform,pooled_display`,
  `python -m rerank.summarize`, `python -m rerank.summarize display_rmse`, `python -m rerank.figures`,
  `python -m rerank.bias_check <scene> 64 10`. Contract images (first seed) are written to `out/` but not committed
  (about 140 MB, and they regenerate exactly).

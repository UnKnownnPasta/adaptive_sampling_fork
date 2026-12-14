"""S6: is pooled's z^2 excess bias, or heavy tails at low ray counts? K=10 runs each.
Usage: python rerank/bias_diag_s6.py [rounds]  (4 = default pooled, 1 = pooled_1shot)
Control: uniform at 32 spp (close to what pooled gives the dim walls), on the same pixel bins."""
import sys; sys.path.insert(0, "/home/user/adaptive_sampling")
import numpy as np
from rerank.core import Scene, load_reference
from rerank import samplers as sm
from scenes import s6
ref, vr, sr = load_reference("s6"); sc = Scene(s6); K = 10
def stats(imgs):
    m = imgs.mean(0); v = imgs.var(0, ddof=1) / K + vr / sr
    ok = (v > 1e-12).all(2)
    return np.where(ok, ((m - ref) ** 2 / np.maximum(v, 1e-12)).mean(2), np.nan), (m - ref).mean(2), v.mean(2), ok
U = {B: stats(np.stack([sm.uniform(sc, B, 7000 + k)[0].astype(float) for k in range(K)])) for B in (32, 64)}
ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
runs = [sm.pooled(sc, 64, 7000 + k, rounds=ROUNDS) for k in range(K)]
Pz = stats(np.stack([r[0].astype(float) for r in runs])); n = np.mean([r[1] for r in runs], 0)
for lab, (z, d, v, ok) in (("uniform@32", U[32]), ("uniform@64", U[64]), ("pooled@64", Pz)):
    print(f"{lab:11s} all pixels: mean z2 {np.nanmean(z):.3f}  frac z2>9 {np.nanmean(z > 9):.4f}")
print("by pooled's ray count (same pixels for each sampler); signed err in units of its standard error")
for lo, hi in ((0, 20), (20, 40), (40, 80), (80, 200), (200, 10**9)):
    k = (n >= lo) & (n < hi)
    line = f"  {lo:>3}-{hi if hi < 10**9 else 'max':<4} rays ({k.mean():.3f} of image):"
    for lab, (z, d, v, ok) in (("pooled@64", Pz), ("uniform@32", U[32]), ("uniform@64", U[64])):
        se = np.sqrt(v[k].sum()) / k.sum()
        line += f"  {lab} z2 {np.nanmean(z[k]):.2f} err {d[k].mean()/se:+.2f}se"
    print(line, flush=True)

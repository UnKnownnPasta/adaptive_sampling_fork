"""Shared pieces for re-ranking samplers on S5-S7: per-pixel-count renderer, metrics, references.

Uses only the public renderer kernel (render_pixel_batch_nb) and pack_scene; nothing in
renderer/, scenes/ or sampler/ is modified.
"""

import math
import os
import sys

import numpy as np
from numba import njit, prange, set_num_threads

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from renderer.tracer import (WIDTH, HEIGHT, pack_scene, render_pixel_batch_nb,  # noqa: E402
                             load_num_threads)

P = WIDTH * HEIGHT


def _coprime_stride(total):
    for c in (7919, 7907, 1009, 101, 17, 1):
        if math.gcd(c, total) == 1:
            return c
    return 1


STRIDE = _coprime_stride(P)


@njit(parallel=True)
def _render_counts(n_alloc, seed, width, height, aperture, focus, c, r, m, a, f, stride):
    """S, S2 for n_alloc[y, x] fresh rays per pixel. Pixel order is strided so the static
    prange chunks get a mix of cheap and expensive pixels (adaptive counts are clumped)."""
    S = np.zeros((height, width, 3))
    S2 = np.zeros((height, width, 3))
    total = height * width
    for k in prange(total):
        idx = (k * stride) % total
        y = idx // width
        x = idx - y * width
        n = n_alloc[y, x]
        if n > 0:
            s, s2 = render_pixel_batch_nb(x, y, n, seed, width, height, aperture, focus,
                                          c, r, m, a, f)
            for ch in range(3):
                S[y, x, ch] = s[ch]
                S2[y, x, ch] = s2[ch]
    return S, S2


def round_seed(seed, rnd):
    """Distinct, deterministic seed for round `rnd` of a run with base `seed`."""
    return int((int(seed) * 1_000_003 + rnd * 7_919_191 + 17) % (2 ** 62))


class Scene:
    """A packed scene plus running per-pixel sums (float64)."""

    def __init__(self, scene_mod, threads=None):
        set_num_threads(threads or load_num_threads(os.path.join(ROOT, "config.json")))
        self.mod = scene_mod
        self.packed = pack_scene(scene_mod.build_scene())
        self.ap = float(scene_mod.APERTURE)
        self.fd = float(scene_mod.FOCUS_DIST)

    def render(self, n_alloc, seed):
        n_alloc = np.ascontiguousarray(n_alloc, dtype=np.int64)
        return _render_counts(n_alloc, int(seed), WIDTH, HEIGHT, self.ap, self.fd,
                              *self.packed, STRIDE)


class Acc:
    """Running sums; add() renders a round with its own seed."""

    def __init__(self, scene):
        self.scene = scene
        self.S = np.zeros((HEIGHT, WIDTH, 3))
        self.S2 = np.zeros((HEIGHT, WIDTH, 3))
        self.N = np.zeros((HEIGHT, WIDTH), dtype=np.int64)
        self.rounds = 0

    def add(self, n_alloc, seed):
        s, s2 = self.scene.render(n_alloc, round_seed(seed, self.rounds))
        self.S += s
        self.S2 += s2
        self.N += n_alloc
        self.rounds += 1

    def image(self):
        return (self.S / np.maximum(self.N, 1)[..., None]).astype(np.float32)


# ---------------------------------------------------------------- references & metrics

def load_reference(name):
    d = np.load(os.path.join(ROOT, "reference", f"{name}_stats.npz"))
    spp = int(d["spp"])
    ref = d["sum"] / spp
    var_c = np.maximum(0.0, (d["sum2"] - d["sum"] ** 2 / spp) / (spp - 1))
    return ref, var_c, spp


def rmse(img, ref):
    d = img.astype(np.float64) - ref
    return float(np.sqrt(np.mean(d * d)))


def display(img):
    """What the PNG shows: clip to [0,1] then gamma 2.2 (same as the renderer's PNG writer)."""
    return np.power(np.clip(img.astype(np.float64), 0.0, 1.0), 1.0 / 2.2)


def display_rmse(img, ref):
    d = display(img) - display(ref)
    return float(np.sqrt(np.mean(d * d)))


def rel_rmse(img, ref, eps=0.02):
    d = (img.astype(np.float64) - ref) / (ref + eps)
    return float(np.sqrt(np.mean(d * d)))

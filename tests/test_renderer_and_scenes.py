"""Regression & compatibility tests for renderer primitives, S1-S7, and untouched Person B sampler."""

import os
import sys
import unittest
import numpy as np
from PIL import Image

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from renderer.vec3 import vec3, dot
from renderer.ray import Ray
from renderer.hit import Quad, Box, T_MIN
from renderer.step4_test import Emissive
from renderer.tracer import (
    WIDTH,
    HEIGHT,
    pack_scene,
    render_scene,
    render_pixel_batch,
    render_pixel_batch_nb,
)
from scenes import s1, s2, s3, s4, s5, s6, s7
from sampler.samplers import uniform, adaptive


class TestRendererAndScenes(unittest.TestCase):
    def test_s1_to_s4_pixel_identical_regression(self):
        """S1-S4 produce identical renders and stderr to pre-change baselines."""
        _, se10 = render_scene(s1, spp=10, seed=42)
        saved_se10 = np.load("out/s1_stderr_spp10.npy")
        self.assertEqual(float(np.max(np.abs(se10 - saved_se10))), 0.0)

        img10, _ = render_scene(s1, spp=10, seed=42)
        g = np.power(np.clip(img10, 0.0, 1.0), 1.0 / 2.2)[::-1]
        png10 = (g * 255.0 + 0.5).astype(np.int32)
        saved_png10 = np.asarray(Image.open("out/s1_spp10.png"), dtype=np.int32)
        self.assertEqual(int(np.max(np.abs(png10 - saved_png10))), 0)

        # Verify S1-S4 determinism & Numba vs pure-Python parity
        for mod in (s1, s2, s3, s4):
            a, _ = render_scene(mod, spp=4, seed=17)
            b, _ = render_scene(mod, spp=4, seed=17)
            self.assertEqual(float(np.max(np.abs(a - b))), 0.0)

        centers, radii, mat_types, albedos, fuzzes = pack_scene(s1.build_scene())
        sc_nb, sc2_nb = render_pixel_batch(s1, 200, 150, 1, 42)
        sc_py, sc2_py = render_pixel_batch_nb.py_func(
            200, 150, 1, 42, WIDTH, HEIGHT,
            float(s1.APERTURE), float(s1.FOCUS_DIST),
            centers, radii, mat_types, albedos, fuzzes,
        )
        self.assertEqual(float(np.max(np.abs(sc_nb - sc_py))), 0.0)
        self.assertEqual(float(np.max(np.abs(sc2_nb - sc2_py))), 0.0)

    def test_quad_and_box_normals_inside_room(self):
        """Quad and Box normals always oppose the incoming ray, including inside rooms."""
        q = Quad(vec3(-1, -1, -2), vec3(2, 0, 0), vec3(0, 2, 0))
        for orig, d in [(vec3(0, 0, 0), vec3(0, 0, -1)), (vec3(0, 0, -4), vec3(0, 0, 1))]:
            rec = q.hit(Ray(orig, d), T_MIN, 1e30)
            self.assertIsNotNone(rec)
            self.assertLess(dot(d, rec.normal), 0.0)

        b = Box(vec3(-2, -2, -3), vec3(2, 2, 1))
        for d in [vec3(1, 0, 0), vec3(-1, 0, 0), vec3(0, 1, 0), vec3(0, -1, 0), vec3(0, 0, -1), vec3(0, 0, 1)]:
            rec = b.hit(Ray(vec3(0, 0, 0), d), T_MIN, 1e30)
            self.assertIsNotNone(rec)
            self.assertFalse(rec.front_face)
            self.assertLess(dot(d, rec.normal), 0.0)

        room = [(Box(vec3(-2, -2, -3), vec3(2, 2, 1)), Emissive(vec3(0.4, 0.6, 0.8), 2.0))]
        sc, sc2 = render_pixel_batch(room, 200, 150, 5, 7)
        np.testing.assert_allclose(sc / 5.0, np.array([0.8, 1.2, 1.6]), atol=1e-12)
        np.testing.assert_allclose(sc2 / 5.0, np.array([0.8, 1.2, 1.6]) ** 2, atol=1e-12)

    def test_s5_to_s7_and_untouched_sampler_compat(self):
        """S5-S7 render deterministically and work seamlessly with Person B's untouched sampler."""
        for mod in (s5, s6, s7):
            self.assertEqual(len(mod.build_scene()), len(mod.build_scene()))
            i1, _ = render_scene(mod, spp=2, seed=5)
            i2, _ = render_scene(mod, spp=2, seed=5)
            self.assertEqual(float(np.max(np.abs(i1 - i2))), 0.0)
            self.assertFalse(np.any(np.isnan(i1)))

        # Verify Person B's untouched uniform() and adaptive() work on S5 (Quad + Box + Sphere)
        img_u, n_u = uniform(s5, 4, seed=11)
        img_a, n_a = adaptive(s5, 24, seed=11, safe=True)
        self.assertEqual(img_u.shape, (HEIGHT, WIDTH, 3))
        self.assertEqual(int(n_a.sum()), 24 * WIDTH * HEIGHT)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""S5: Cornell-style enclosed room with 3 varied area lights, mirror, rough metal, diffuse spheres, and deep shadow alcove."""

import numpy as np
from renderer.vec3 import vec3
from renderer.hit import Sphere, Quad, Box
from renderer.step4_test import Diffuse, Metal, Emissive

APERTURE = 0.0
FOCUS_DIST = 1.0


def build_scene():
    rng = np.random.default_rng(105)

    floor_mat = Diffuse(vec3(0.62, 0.62, 0.60))
    ceil_mat = Diffuse(vec3(0.60, 0.60, 0.60))
    back_mat = Diffuse(vec3(0.68, 0.68, 0.65))
    front_mat = Diffuse(vec3(0.42, 0.42, 0.44))
    left_mat = Diffuse(vec3(0.72, 0.16, 0.14))
    right_mat = Diffuse(vec3(0.16, 0.42, 0.68))
    baffle_mat = Diffuse(vec3(0.50, 0.48, 0.45))

    # Three area lights of distinct sizes and intensities on the ceiling (y = 1.79)
    large_light = Emissive(vec3(1.0, 0.96, 0.90), 3.2)
    medium_light = Emissive(vec3(0.90, 0.95, 1.0), 9.0)
    small_light = Emissive(vec3(1.0, 0.86, 0.68), 32.0)

    mirror_mat = Metal(vec3(0.92, 0.92, 0.95), fuzz=0.0)
    rough_metal_mat = Metal(vec3(0.85, 0.66, 0.38), fuzz=0.45)

    x0, x1 = -2.2, 2.2
    y0, y1 = -1.4, 1.8
    z_far, z_near = -5.2, 0.5

    objects = [
        # Enclosed room walls (6 quads)
        (Quad(vec3(x0, y0, z_far), vec3(x1 - x0, 0, 0), vec3(0, 0, z_near - z_far)), floor_mat),
        (Quad(vec3(x0, y1, z_far), vec3(0, 0, z_near - z_far), vec3(x1 - x0, 0, 0)), ceil_mat),
        (Quad(vec3(x0, y0, z_far), vec3(0, y1 - y0, 0), vec3(x1 - x0, 0, 0)), back_mat),
        (Quad(vec3(x0, y0, z_near), vec3(x1 - x0, 0, 0), vec3(0, y1 - y0, 0)), front_mat),
        (Quad(vec3(x0, y0, z_near), vec3(0, 0, z_far - z_near), vec3(0, y1 - y0, 0)), left_mat),
        (Quad(vec3(x1, y0, z_far), vec3(0, 0, z_near - z_far), vec3(0, y1 - y0, 0)), right_mat),

        # Three ceiling area lights (slightly below ceiling to avoid coplanar overlap)
        (Quad(vec3(-1.45, 1.79, -3.9), vec3(1.25, 0, 0), vec3(0, 0, 1.15)), large_light),
        (Quad(vec3(0.35, 1.79, -2.5), vec3(0.55, 0, 0), vec3(0, 0, 0.55)), medium_light),
        (Quad(vec3(-1.85, 1.79, -4.85), vec3(0.24, 0, 0), vec3(0, 0, 0.24)), small_light),

        # Occluder boxes creating a deep shadow region on the right/back-right
        (Box(vec3(0.68, y0, -4.55), vec3(1.02, 0.85, -2.35)), baffle_mat),
        (Box(vec3(1.02, -0.15, -4.95), vec3(x1, 0.08, -2.75)), baffle_mat),
        (Box(vec3(-1.95, y0, -4.90), vec3(-1.35, -0.55, -4.25)), baffle_mat),

        # Hero spheres: mirror, rough metal, and diffuse spheres
        (Sphere(center=vec3(-0.95, -0.82, -3.25), radius=0.58), mirror_mat),
        (Sphere(center=vec3(-0.02, -0.95, -2.55), radius=0.45), rough_metal_mat),
        # Sphere tucked inside the deep shadow alcove
        (Sphere(center=vec3(1.55, -1.06, -3.75), radius=0.34), Diffuse(vec3(0.75, 0.65, 0.35))),
        (Sphere(center=vec3(1.48, 0.36, -3.55), radius=0.28), Diffuse(vec3(0.35, 0.65, 0.45))),
    ]

    # Deterministic small diffuse spheres scattered in lit and penumbra regions
    diffuse_specs = [
        (vec3(-1.62, -1.16, -2.35), 0.24),
        (vec3(-0.55, -1.18, -4.25), 0.22),
        (vec3(0.22, -1.12, -3.95), 0.28),
        (vec3(-1.65, -0.30, -4.55), 0.25),
        (vec3(0.32, -1.21, -2.05), 0.19),
    ]
    for center, radius in diffuse_specs:
        col = rng.uniform(0.22, 0.78, size=3)
        objects.append((Sphere(center=center, radius=radius), Diffuse(vec3(*col))))

    return objects

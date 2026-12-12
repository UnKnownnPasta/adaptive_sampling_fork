"""S6: Enclosed corridor/gallery with a distant small bright area light and varied-fuzz glossy floor."""

import numpy as np
from renderer.vec3 import vec3
from renderer.hit import Sphere, Quad, Box
from renderer.step4_test import Diffuse, Metal, Emissive

APERTURE = 0.0
FOCUS_DIST = 1.0


def build_scene():
    rng = np.random.default_rng(106)

    wall_left = Diffuse(vec3(0.58, 0.54, 0.52))
    wall_right = Diffuse(vec3(0.52, 0.56, 0.60))
    ceil_mat = Diffuse(vec3(0.54, 0.54, 0.56))
    back_mat = Diffuse(vec3(0.66, 0.63, 0.58))
    front_mat = Diffuse(vec3(0.35, 0.35, 0.38))
    baffle_mat = Diffuse(vec3(0.46, 0.44, 0.42))

    # Small bright area light far down the corridor (hard-to-reach light)
    far_light = Emissive(vec3(1.0, 0.95, 0.85), 36.0)

    x0, x1 = -1.6, 1.6
    y0, y1 = -1.1, 1.5
    z_far, z_near = -9.5, 0.5

    objects = [
        # Corridor ceiling, back, front, left, right walls
        (Quad(vec3(x0, y1, z_far), vec3(0, 0, z_near - z_far), vec3(x1 - x0, 0, 0)), ceil_mat),
        (Quad(vec3(x0, y0, z_far), vec3(0, y1 - y0, 0), vec3(x1 - x0, 0, 0)), back_mat),
        (Quad(vec3(x0, y0, z_near), vec3(x1 - x0, 0, 0), vec3(0, y1 - y0, 0)), front_mat),
        (Quad(vec3(x0, y0, z_near), vec3(0, 0, z_far - z_near), vec3(0, y1 - y0, 0)), wall_left),
        (Quad(vec3(x1, y0, z_far), vec3(0, 0, z_near - z_far), vec3(0, y1 - y0, 0)), wall_right),

        # Distant small bright ceiling light near far end of corridor
        (Quad(vec3(-0.45, 1.49, -9.05), vec3(0.90, 0, 0), vec3(0, 0, 0.85)), far_light),

        # Gallery baffles / partitions casting sharp & soft penumbrae across corridor
        (Box(vec3(-1.6, y0, -4.35), vec3(-0.65, 0.65, -4.05)), baffle_mat),
        (Box(vec3(0.65, y0, -6.35), vec3(1.6, 0.75, -6.05)), baffle_mat),
        (Box(vec3(-1.6, y0, -7.85), vec3(-0.85, 0.50, -7.60)), baffle_mat),

        # Pedestals and gallery spheres
        (Box(vec3(-0.25, y0, -5.35), vec3(0.25, -0.55, -4.85)), Diffuse(vec3(0.55, 0.55, 0.55))),
        (Sphere(center=vec3(0.0, -0.31, -5.10), radius=0.24), Metal(vec3(0.88, 0.82, 0.72), fuzz=0.05)),
        (Sphere(center=vec3(0.85, -0.78, -3.20), radius=0.32), Diffuse(vec3(0.70, 0.28, 0.25))),
        (Sphere(center=vec3(-0.85, -0.76, -6.80), radius=0.34), Metal(vec3(0.72, 0.78, 0.85), fuzz=0.25)),
    ]

    # Glossy floor tiled in 4 x 10 quads with varied fuzz across X and Z
    nx, nz = 4, 10
    dx = (x1 - x0) / nx
    dz = (z_near - z_far) / nz
    fuzz_table = [0.02, 0.14, 0.34, 0.62]
    for iz in range(nz):
        zf = z_far + iz * dz
        for ix in range(nx):
            xf = x0 + ix * dx
            # Deterministic fuzz varying across tiles (low in center, higher outward / staggered)
            base_fuzz = fuzz_table[(ix + iz) % len(fuzz_table)]
            jitter = float(rng.uniform(-0.015, 0.015))
            fuzz = float(np.clip(base_fuzz + jitter, 0.01, 0.75))
            shade = float(rng.uniform(0.64, 0.82))
            tint = vec3(shade, shade * rng.uniform(0.94, 1.02), shade * rng.uniform(0.94, 1.04))
            objects.append((
                Quad(vec3(xf, y0, zf), vec3(dx, 0, 0), vec3(0, 0, dz)),
                Metal(tint, fuzz=fuzz),
            ))

    return objects

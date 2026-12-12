"""S7: Enclosed cluttered tabletop with 36 mixed-material spheres, one large soft light above, and DoF."""

import numpy as np
from renderer.vec3 import vec3
from renderer.hit import Sphere, Quad, Box
from renderer.step4_test import Diffuse, Metal, Emissive

APERTURE = 0.25
FOCUS_DIST = 2.9


def build_scene():
    rng = np.random.default_rng(107)

    wall_mat = Diffuse(vec3(0.46, 0.46, 0.48))
    back_mat = Diffuse(vec3(0.50, 0.49, 0.47))
    front_mat = Diffuse(vec3(0.32, 0.32, 0.34))
    table_mat = Diffuse(vec3(0.56, 0.43, 0.31))
    block_mat = Diffuse(vec3(0.36, 0.38, 0.42))

    # One large soft overhead area light above the tabletop
    soft_light = Emissive(vec3(1.0, 0.97, 0.92), 3.4)

    x0, x1 = -3.6, 3.6
    y0, y1 = -2.0, 2.5
    z_far, z_near = -6.2, 0.6
    table_top_y = -0.68

    objects = [
        # Enclosed room
        (Quad(vec3(x0, y0, z_far), vec3(x1 - x0, 0, 0), vec3(0, 0, z_near - z_far)), wall_mat),
        (Quad(vec3(x0, y1, z_far), vec3(0, 0, z_near - z_far), vec3(x1 - x0, 0, 0)), wall_mat),
        (Quad(vec3(x0, y0, z_far), vec3(0, y1 - y0, 0), vec3(x1 - x0, 0, 0)), back_mat),
        (Quad(vec3(x0, y0, z_near), vec3(x1 - x0, 0, 0), vec3(0, y1 - y0, 0)), front_mat),
        (Quad(vec3(x0, y0, z_near), vec3(0, 0, z_far - z_near), vec3(0, y1 - y0, 0)), wall_mat),
        (Quad(vec3(x1, y0, z_far), vec3(0, 0, z_near - z_far), vec3(0, y1 - y0, 0)), wall_mat),

        # Large soft overhead light
        (Quad(vec3(-1.55, 2.49, -4.55), vec3(3.10, 0, 0), vec3(0, 0, 2.65)), soft_light),

        # Tabletop box (extends under camera so the table fills the lower frame cleanly)
        (Box(vec3(-2.8, -1.75, -5.2), vec3(2.8, table_top_y, -0.4)), table_mat),

        # A couple of tabletop blocks to cast localized shadows
        (Box(vec3(-1.15, table_top_y, -3.65), vec3(-0.65, -0.15, -3.15)), block_mat),
        (Box(vec3(0.75, table_top_y, -2.55), vec3(1.20, -0.25, -2.10)), block_mat),
    ]

    # Deterministic placement of 36 non-overlapping small spheres on the tabletop
    placed = []
    target_count = 36
    attempts = 0
    while len(placed) < target_count and attempts < 5000:
        attempts += 1
        r = float(rng.uniform(0.11, 0.22))
        sx = float(rng.uniform(-2.05, 2.05))
        sz = float(rng.uniform(-4.75, -1.45))

        # Keep clear of the two small tabletop blocks
        if (-1.20 - r <= sx <= -0.60 + r) and (-3.70 - r <= sz <= -3.10 + r):
            continue
        if (0.70 - r <= sx <= 1.25 + r) and (-2.60 - r <= sz <= -2.05 + r):
            continue

        ok = True
        for px, pz, pr in placed:
            dx = sx - px
            dz = sz - pz
            if dx * dx + dz * dz < (r + pr + 0.03) ** 2:
                ok = False
                break
        if not ok:
            continue

        placed.append((sx, sz, r))
        cy = table_top_y + r
        if rng.random() < 0.55:
            col = rng.uniform(0.20, 0.85, size=3)
            mat = Diffuse(vec3(*col))
        else:
            col = rng.uniform(0.55, 0.94, size=3)
            fuzz = float(rng.choice([0.0, 0.05, 0.15, 0.35, 0.60]))
            mat = Metal(vec3(*col), fuzz=fuzz)
        objects.append((Sphere(center=vec3(sx, cy, sz), radius=r), mat))

    assert len(placed) >= 30, f"Only placed {len(placed)} spheres"
    return objects

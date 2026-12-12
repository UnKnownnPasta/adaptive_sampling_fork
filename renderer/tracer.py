"""Numba-accelerated parallel path tracer and render_pixel_batch interface."""

import json
import os
import numpy as np
from numba import njit, prange, set_num_threads, get_num_threads

from renderer.step4_test import MAX_DEPTH, Diffuse, Metal, Emissive
from renderer.hit import T_MIN, Sphere, Quad, Box

WIDTH = 400
HEIGHT = 300

MAT_DIFFUSE = 0
MAT_METAL = 1
MAT_EMISSIVE = 2


def load_num_threads(config_path: str = "config.json") -> int:
    """Read NUM_THREADS from config.json (falls back to cpu_count)."""
    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if "NUM_THREADS" in data:
            # clamp to this machine's cores (22 on the main box, 12 here)
            return max(1, min(int(data["NUM_THREADS"]), os.cpu_count() or 1))
    return os.cpu_count() or 1


def _pack_material(mat):
    if isinstance(mat, Diffuse):
        return MAT_DIFFUSE, mat.albedo, 0.0
    if isinstance(mat, Metal):
        return MAT_METAL, mat.albedo, float(mat.fuzz)
    if isinstance(mat, Emissive):
        return MAT_EMISSIVE, mat.emitted(), 0.0
    raise TypeError(f"Unsupported material: {type(mat)}")


def pack_scene(objects):
    """Pack Sphere, Quad, and Box objects into flat 5-array NumPy layout for Numba.

    Sphere uses 1 slot (radii[k] > 0); Quad uses 3 slots (radii[k] == -1.0);
    Box uses 2 slots (radii[k] == -2.0). Sphere-only scenes produce the exact
    same 5 arrays as before.
    """
    n_slots = 0
    for obj, _ in objects:
        if isinstance(obj, Sphere):
            n_slots += 1
        elif isinstance(obj, Quad):
            n_slots += 3
        elif isinstance(obj, Box):
            n_slots += 2
        else:
            raise TypeError(f"Unsupported primitive: {type(obj)}")

    centers = np.zeros((n_slots, 3), dtype=np.float64)
    radii = np.full(n_slots, -99.0, dtype=np.float64)
    mat_types = np.zeros(n_slots, dtype=np.int32)
    albedos = np.zeros((n_slots, 3), dtype=np.float64)
    fuzzes = np.zeros(n_slots, dtype=np.float64)

    k = 0
    for obj, mat in objects:
        mtype, alb, fuzz = _pack_material(mat)
        mat_types[k] = mtype
        albedos[k] = alb
        fuzzes[k] = fuzz
        if isinstance(obj, Sphere):
            centers[k] = obj.center
            radii[k] = obj.radius
            k += 1
        elif isinstance(obj, Quad):
            centers[k] = obj.corner
            centers[k + 1] = obj.u
            centers[k + 2] = obj.v
            albedos[k + 1] = obj.normal
            albedos[k + 2] = obj.w
            fuzzes[k + 1] = obj.d
            radii[k] = -1.0
            k += 3
        else:  # Box
            centers[k] = obj.p_min
            centers[k + 1] = obj.p_max
            radii[k] = -2.0
            k += 2

    return centers, radii, mat_types, albedos, fuzzes


# ---------------------------------------------------------------------------
# Fast deterministic per-thread / per-row PRNG (uint64 SplitMix64 + xorshift64*)
# ---------------------------------------------------------------------------

@njit(inline="always")
def _splitmix64(x: np.uint64) -> np.uint64:
    x = np.uint64(x + np.uint64(0x9E3779B97F4A7C15))
    x = np.uint64((x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9))
    x = np.uint64((x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB))
    x = np.uint64(x ^ (x >> np.uint64(31)))
    if x == np.uint64(0):
        x = np.uint64(1)
    return x


@njit(inline="always")
def _rand_f64(state: np.uint64) -> tuple[float, np.uint64]:
    state = np.uint64(state ^ (state >> np.uint64(12)))
    state = np.uint64(state ^ (state << np.uint64(25)))
    state = np.uint64(state ^ (state >> np.uint64(27)))
    val = np.uint64(state * np.uint64(0x2545F4914F6CDD1D))
    # 53-bit mantissa in [0, 1)
    u = float(val >> np.uint64(11)) * (1.0 / 9007199254740992.0)
    return u, state


@njit(inline="always")
def _random_in_unit_sphere(state: np.uint64):
    while True:
        u1, state = _rand_f64(state)
        u2, state = _rand_f64(state)
        u3, state = _rand_f64(state)
        x = 2.0 * u1 - 1.0
        y = 2.0 * u2 - 1.0
        z = 2.0 * u3 - 1.0
        if x * x + y * y + z * z < 1.0:
            return x, y, z, state


@njit(inline="always")
def _random_unit_vector(state: np.uint64):
    x, y, z, state = _random_in_unit_sphere(state)
    inv_len = 1.0 / np.sqrt(x * x + y * y + z * z)
    return x * inv_len, y * inv_len, z * inv_len, state


@njit(inline="always")
def _random_in_unit_disk(state: np.uint64):
    while True:
        u1, state = _rand_f64(state)
        u2, state = _rand_f64(state)
        x = 2.0 * u1 - 1.0
        y = 2.0 * u2 - 1.0
        if x * x + y * y < 1.0:
            return x, y, state


@njit(inline="always")
def _ray_colour_nb(ox: float, oy: float, oz: float,
                   dx: float, dy: float, dz: float,
                   centers: np.ndarray, radii: np.ndarray,
                   mat_types: np.ndarray, albedos: np.ndarray,
                   fuzzes: np.ndarray, state: np.uint64):
    tx = 1.0
    ty = 1.0
    tz = 1.0
    n_objs = centers.shape[0]

    for _depth in range(MAX_DEPTH):
        closest_t = 1e30
        hit_idx = -1
        hit_kind = 0  # 0=sphere, 1=quad, 2=box
        q_denom = 0.0
        hit_b_axis = -1
        hit_b_sign = 0.0
        a = dx * dx + dy * dy + dz * dz

        k = 0
        while k < n_objs:
            r = radii[k]
            if r > 0.0:
                cx = centers[k, 0]
                cy = centers[k, 1]
                cz = centers[k, 2]
                ocx = ox - cx
                ocy = oy - cy
                ocz = oz - cz
                half_b = ocx * dx + ocy * dy + ocz * dz
                c = ocx * ocx + ocy * ocy + ocz * ocz - r * r
                disc = half_b * half_b - a * c
                if disc >= 0.0:
                    sqrtd = np.sqrt(disc)
                    root = (-half_b - sqrtd) / a
                    if root < T_MIN or root > closest_t:
                        root = (-half_b + sqrtd) / a
                        if T_MIN <= root <= closest_t:
                            closest_t = root
                            hit_idx = k
                            hit_kind = 0
                    else:
                        closest_t = root
                        hit_idx = k
                        hit_kind = 0
                k += 1
            elif r == -1.0:
                qnx = albedos[k + 1, 0]
                qny = albedos[k + 1, 1]
                qnz = albedos[k + 1, 2]
                denom = qnx * dx + qny * dy + qnz * dz
                if abs(denom) >= 1e-8:
                    t = (fuzzes[k + 1] - (qnx * ox + qny * oy + qnz * oz)) / denom
                    if T_MIN <= t <= closest_t:
                        hx = ox + t * dx - centers[k, 0]
                        hy = oy + t * dy - centers[k, 1]
                        hz = oz + t * dz - centers[k, 2]
                        vx = centers[k + 2, 0]
                        vy = centers[k + 2, 1]
                        vz = centers[k + 2, 2]
                        crx = hy * vz - hz * vy
                        cry = hz * vx - hx * vz
                        crz = hx * vy - hy * vx
                        alpha = albedos[k + 2, 0] * crx + albedos[k + 2, 1] * cry + albedos[k + 2, 2] * crz
                        if 0.0 <= alpha <= 1.0:
                            ux = centers[k + 1, 0]
                            uy = centers[k + 1, 1]
                            uz = centers[k + 1, 2]
                            cr2x = uy * hz - uz * hy
                            cr2y = uz * hx - ux * hz
                            cr2z = ux * hy - uy * hx
                            beta = albedos[k + 2, 0] * cr2x + albedos[k + 2, 1] * cr2y + albedos[k + 2, 2] * cr2z
                            if 0.0 <= beta <= 1.0:
                                closest_t = t
                                hit_idx = k
                                hit_kind = 1
                                q_denom = denom
                k += 3
            elif r == -2.0:
                t_enter = -1e30
                t_exit = 1e30
                e_axis = -1
                e_sign = 0.0
                x_axis = -1
                x_sign = 0.0
                missed = False
                for axis in range(3):
                    da = dx if axis == 0 else (dy if axis == 1 else dz)
                    oa = ox if axis == 0 else (oy if axis == 1 else oz)
                    bmin = centers[k, axis]
                    bmax = centers[k + 1, axis]
                    if abs(da) < 1e-12:
                        if oa < bmin or oa > bmax:
                            missed = True
                            break
                    else:
                        inv_d = 1.0 / da
                        t0 = (bmin - oa) * inv_d
                        t1 = (bmax - oa) * inv_d
                        s0 = -1.0
                        s1 = 1.0
                        if t0 > t1:
                            t0, t1 = t1, t0
                            s0, s1 = 1.0, -1.0
                        if t0 > t_enter:
                            t_enter = t0
                            e_axis = axis
                            e_sign = s0
                        if t1 < t_exit:
                            t_exit = t1
                            x_axis = axis
                            x_sign = s1
                        if t_enter > t_exit:
                            missed = True
                            break
                if not missed:
                    t_box = -1.0
                    b_axis = -1
                    b_sign = 0.0
                    if T_MIN <= t_enter <= closest_t and e_axis >= 0:
                        t_box = t_enter
                        b_axis = e_axis
                        b_sign = e_sign
                    elif T_MIN <= t_exit <= closest_t and x_axis >= 0:
                        t_box = t_exit
                        b_axis = x_axis
                        b_sign = -x_sign
                    if b_axis >= 0:
                        closest_t = t_box
                        hit_idx = k
                        hit_kind = 2
                        hit_b_axis = b_axis
                        hit_b_sign = b_sign
                k += 2
            else:
                k += 1

        if hit_idx < 0:
            return 0.0, 0.0, 0.0, state

        mtype = mat_types[hit_idx]
        if mtype == MAT_EMISSIVE:
            return (tx * albedos[hit_idx, 0],
                    ty * albedos[hit_idx, 1],
                    tz * albedos[hit_idx, 2],
                    state)

        px = ox + closest_t * dx
        py = oy + closest_t * dy
        pz = oz + closest_t * dz
        if hit_kind == 0:
            inv_r = 1.0 / radii[hit_idx]
            nx = (px - centers[hit_idx, 0]) * inv_r
            ny = (py - centers[hit_idx, 1]) * inv_r
            nz = (pz - centers[hit_idx, 2]) * inv_r
            if dx * nx + dy * ny + dz * nz > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
        elif hit_kind == 1:
            nx = albedos[hit_idx + 1, 0]
            ny = albedos[hit_idx + 1, 1]
            nz = albedos[hit_idx + 1, 2]
            if q_denom > 0.0:
                nx = -nx
                ny = -ny
                nz = -nz
        else:
            nx = hit_b_sign if hit_b_axis == 0 else 0.0
            ny = hit_b_sign if hit_b_axis == 1 else 0.0
            nz = hit_b_sign if hit_b_axis == 2 else 0.0

        if mtype == MAT_DIFFUSE:
            ux, uy, uz, state = _random_unit_vector(state)
            sx = nx + ux
            sy = ny + uy
            sz = nz + uz
            if sx * sx + sy * sy + sz * sz < 1e-8:
                sx, sy, sz = nx, ny, nz
            ox, oy, oz = px, py, pz
            dx, dy, dz = sx, sy, sz
            tx *= albedos[hit_idx, 0]
            ty *= albedos[hit_idx, 1]
            tz *= albedos[hit_idx, 2]
        else:
            inv_d = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            vx, vy, vz = dx * inv_d, dy * inv_d, dz * inv_d
            dot_vn = vx * nx + vy * ny + vz * nz
            rx = vx - 2.0 * dot_vn * nx
            ry = vy - 2.0 * dot_vn * ny
            rz = vz - 2.0 * dot_vn * nz
            fuzz = fuzzes[hit_idx]
            if fuzz > 0.0:
                fx, fy, fz, state = _random_in_unit_sphere(state)
                rx += fuzz * fx
                ry += fuzz * fy
                rz += fuzz * fz
            if rx * nx + ry * ny + rz * nz <= 0.0:
                return 0.0, 0.0, 0.0, state
            ox, oy, oz = px, py, pz
            dx, dy, dz = rx, ry, rz
            tx *= albedos[hit_idx, 0]
            ty *= albedos[hit_idx, 1]
            tz *= albedos[hit_idx, 2]

    return 0.0, 0.0, 0.0, state


@njit(inline="always")
def _sample_pixel_ray(i: int, j: int, width: int, height: int,
                      viewport_w: float, viewport_h: float,
                      lens_radius: float, focus_dist: float,
                      state: np.uint64):
    u1, state = _rand_f64(state)
    u2, state = _rand_f64(state)
    u = (i + u1) / width
    v = (j + u2) / height
    dx = -0.5 * viewport_w + u * viewport_w
    dy = -0.5 * viewport_h + v * viewport_h
    dz = -1.0
    if lens_radius <= 0.0:
        return 0.0, 0.0, 0.0, dx, dy, dz, state

    lx, ly, state = _random_in_unit_disk(state)
    ox = lx * lens_radius
    oy = ly * lens_radius
    return ox, oy, 0.0, focus_dist * dx - ox, focus_dist * dy - oy, -focus_dist, state


@njit(parallel=True)
def render_frame_nb(width: int, height: int, spp: int, seed: int,
                    aperture: float, focus_dist: float,
                    centers: np.ndarray, radii: np.ndarray,
                    mat_types: np.ndarray, albedos: np.ndarray,
                    fuzzes: np.ndarray):
    image = np.zeros((height, width, 3), dtype=np.float64)
    stderr = np.zeros((height, width, 3), dtype=np.float32)
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    base_seed = np.uint64(seed)

    for j in prange(height):
        # Per-row RNG seeded from main seed + row index (independent of thread count)
        state = _splitmix64(base_seed + np.uint64(j) * np.uint64(0x9E3779B97F4A7C15))
        for i in range(width):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            q0 = 0.0
            q1 = 0.0
            q2 = 0.0
            for _s in range(spp):
                ox, oy, oz, dx, dy, dz, state = _sample_pixel_ray(
                    i, j, width, height, viewport_w, viewport_h,
                    lens_radius, focus_dist, state
                )
                r, g, b, state = _ray_colour_nb(
                    ox, oy, oz, dx, dy, dz,
                    centers, radii, mat_types, albedos, fuzzes, state
                )
                s0 += r
                s1 += g
                s2 += b
                q0 += r * r
                q1 += g * g
                q2 += b * b

            image[j, i, 0] = s0 / spp
            image[j, i, 1] = s1 / spp
            image[j, i, 2] = s2 / spp
            if spp > 1:
                v0 = max(0.0, (q0 - (s0 * s0) / spp) / (spp - 1))
                v1 = max(0.0, (q1 - (s1 * s1) / spp) / (spp - 1))
                v2 = max(0.0, (q2 - (s2 * s2) / spp) / (spp - 1))
                stderr[j, i, 0] = np.float32(np.sqrt(v0 / spp))
                stderr[j, i, 1] = np.float32(np.sqrt(v1 / spp))
                stderr[j, i, 2] = np.float32(np.sqrt(v2 / spp))

    return image, stderr


@njit
def render_pixel_batch_nb(x: int, y: int, n: int, seed: int,
                          width: int, height: int,
                          aperture: float, focus_dist: float,
                          centers: np.ndarray, radii: np.ndarray,
                          mat_types: np.ndarray, albedos: np.ndarray,
                          fuzzes: np.ndarray):
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    state = _splitmix64(
        np.uint64(seed)
        + np.uint64(y * width + x) * np.uint64(0x9E3779B97F4A7C15)
    )
    sum_c = np.zeros(3, dtype=np.float64)
    sum_c2 = np.zeros(3, dtype=np.float64)

    for _s in range(n):
        ox, oy, oz, dx, dy, dz, state = _sample_pixel_ray(
            x, y, width, height, viewport_w, viewport_h,
            lens_radius, focus_dist, state
        )
        r, g, b, state = _ray_colour_nb(
            ox, oy, oz, dx, dy, dz,
            centers, radii, mat_types, albedos, fuzzes, state
        )
        sum_c[0] += r
        sum_c[1] += g
        sum_c[2] += b
        sum_c2[0] += r * r
        sum_c2[1] += g * g
        sum_c2[2] += b * b

    return sum_c, sum_c2


def render_pixel_batch(scene, x: int, y: int, n: int, seed: int):
    """Return (sum_of_colours, sum_of_squared_colours) for n rays through (x, y)."""
    if hasattr(scene, "build_scene"):
        aperture = float(getattr(scene, "APERTURE", 0.0))
        focus_dist = float(getattr(scene, "FOCUS_DIST", 1.0))
        packed = pack_scene(scene.build_scene())
    elif isinstance(scene, tuple) and len(scene) == 7:
        # Pre-packed (centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist)
        centers, radii, mat_types, albedos, fuzzes, aperture, focus_dist = scene
        return render_pixel_batch_nb(
            x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
            centers, radii, mat_types, albedos, fuzzes
        )
    else:
        aperture = 0.0
        focus_dist = 1.0
        packed = pack_scene(scene)

    centers, radii, mat_types, albedos, fuzzes = packed
    return render_pixel_batch_nb(
        x, y, n, seed, WIDTH, HEIGHT, aperture, focus_dist,
        centers, radii, mat_types, albedos, fuzzes
    )


def render_scene(scene_mod, spp: int, seed: int = 42,
                 num_threads: int | None = None):
    """Render a scene module using Numba parallel prange."""
    n_threads = load_num_threads() if num_threads is None else max(1, int(num_threads))
    set_num_threads(n_threads)
    centers, radii, mat_types, albedos, fuzzes = pack_scene(scene_mod.build_scene())
    return render_frame_nb(
        WIDTH, HEIGHT, spp, seed,
        float(scene_mod.APERTURE), float(scene_mod.FOCUS_DIST),
        centers, radii, mat_types, albedos, fuzzes
    )


@njit(parallel=True)
def render_frame_stats_nb(width: int, height: int, spp: int, seed: int,
                          aperture: float, focus_dist: float,
                          centers: np.ndarray, radii: np.ndarray,
                          mat_types: np.ndarray, albedos: np.ndarray,
                          fuzzes: np.ndarray):
    sum_img = np.zeros((height, width, 3), dtype=np.float64)
    sum2_img = np.zeros((height, width, 3), dtype=np.float64)
    viewport_h = 2.0
    viewport_w = viewport_h * (width / height)
    lens_radius = 0.5 * aperture
    base_seed = np.uint64(seed)

    for j in prange(height):
        state = _splitmix64(base_seed + np.uint64(j) * np.uint64(0x9E3779B97F4A7C15))
        for i in range(width):
            s0 = 0.0
            s1 = 0.0
            s2 = 0.0
            q0 = 0.0
            q1 = 0.0
            q2 = 0.0
            for _s in range(spp):
                ox, oy, oz, dx, dy, dz, state = _sample_pixel_ray(
                    i, j, width, height, viewport_w, viewport_h,
                    lens_radius, focus_dist, state
                )
                r, g, b, state = _ray_colour_nb(
                    ox, oy, oz, dx, dy, dz,
                    centers, radii, mat_types, albedos, fuzzes, state
                )
                s0 += r
                s1 += g
                s2 += b
                q0 += r * r
                q1 += g * g
                q2 += b * b

            sum_img[j, i, 0] = s0
            sum_img[j, i, 1] = s1
            sum_img[j, i, 2] = s2
            sum2_img[j, i, 0] = q0
            sum2_img[j, i, 1] = q1
            sum2_img[j, i, 2] = q2

    return sum_img, sum2_img


def render_scene_stats(scene_mod, spp: int, seed: int = 42,
                       num_threads: int | None = None):
    """Render a scene module and return (sum_of_colours, sum_of_squares) in float64."""
    n_threads = load_num_threads() if num_threads is None else max(1, int(num_threads))
    set_num_threads(n_threads)
    centers, radii, mat_types, albedos, fuzzes = pack_scene(scene_mod.build_scene())
    return render_frame_stats_nb(
        WIDTH, HEIGHT, spp, seed,
        float(scene_mod.APERTURE), float(scene_mod.FOCUS_DIST),
        centers, radii, mat_types, albedos, fuzzes
    )

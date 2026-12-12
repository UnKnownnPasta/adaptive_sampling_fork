"""Hit record and hittable objects (Sphere, Quad, Box)."""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .vec3 import dot, unit_vector
from .ray import Ray

T_MIN = 0.001  # minimum hit distance to avoid self-intersection


@dataclass
class HitRecord:
    point: np.ndarray
    normal: np.ndarray      # always points against the incident ray
    t: float
    front_face: bool


class Sphere:
    __slots__ = ("center", "radius")

    def __init__(self, center: np.ndarray, radius: float):
        self.center = center
        self.radius = radius

    def hit(self, ray: Ray, t_min: float = T_MIN,
            t_max: float = 1e30) -> Optional[HitRecord]:
        oc = ray.origin - self.center
        a = dot(ray.direction, ray.direction)
        half_b = dot(oc, ray.direction)
        c = dot(oc, oc) - self.radius * self.radius
        discriminant = half_b * half_b - a * c
        if discriminant < 0.0:
            return None

        sqrtd = np.sqrt(discriminant)

        # Find the nearest root in [t_min, t_max].
        root = (-half_b - sqrtd) / a
        if root < t_min or root > t_max:
            root = (-half_b + sqrtd) / a
            if root < t_min or root > t_max:
                return None

        point = ray.at(root)
        outward_normal = (point - self.center) / self.radius
        front_face = dot(ray.direction, outward_normal) < 0.0
        normal = outward_normal if front_face else -outward_normal

        return HitRecord(point=point, normal=normal, t=root,
                         front_face=front_face)


class Quad:
    """Parallelogram/quad defined by corner Q and edge vectors u, v."""
    __slots__ = ("corner", "u", "v", "normal", "d", "w")

    def __init__(self, corner: np.ndarray, u: np.ndarray, v: np.ndarray):
        self.corner = np.asarray(corner, dtype=np.float64)
        self.u = np.asarray(u, dtype=np.float64)
        self.v = np.asarray(v, dtype=np.float64)
        n = np.cross(self.u, self.v)
        self.normal = unit_vector(n)
        self.d = dot(self.normal, self.corner)
        self.w = n / dot(n, n)

    def hit(self, ray: Ray, t_min: float = T_MIN,
            t_max: float = 1e30) -> Optional[HitRecord]:
        denom = dot(self.normal, ray.direction)
        if abs(denom) < 1e-8:
            return None

        t = (self.d - dot(self.normal, ray.origin)) / denom
        if t < t_min or t > t_max:
            return None

        intersection = ray.at(t)
        planar_hitpt = intersection - self.corner
        alpha = dot(self.w, np.cross(planar_hitpt, self.v))
        beta = dot(self.w, np.cross(self.u, planar_hitpt))
        if alpha < 0.0 or alpha > 1.0 or beta < 0.0 or beta > 1.0:
            return None

        front_face = denom < 0.0
        normal = self.normal if front_face else -self.normal
        return HitRecord(point=intersection, normal=normal, t=t,
                         front_face=front_face)


class Box:
    """Axis-aligned bounding box [p_min, p_max] with inward/outward normal support."""
    __slots__ = ("p_min", "p_max")

    def __init__(self, p_min: np.ndarray, p_max: np.ndarray):
        p0 = np.asarray(p_min, dtype=np.float64)
        p1 = np.asarray(p_max, dtype=np.float64)
        self.p_min = np.minimum(p0, p1)
        self.p_max = np.maximum(p0, p1)

    def hit(self, ray: Ray, t_min: float = T_MIN,
            t_max: float = 1e30) -> Optional[HitRecord]:
        t_enter = -1e30
        t_exit = 1e30
        enter_axis = -1
        enter_sign = 0.0
        exit_axis = -1
        exit_sign = 0.0

        for axis in range(3):
            da = float(ray.direction[axis])
            oa = float(ray.origin[axis])
            bmin = float(self.p_min[axis])
            bmax = float(self.p_max[axis])
            if abs(da) < 1e-12:
                if oa < bmin or oa > bmax:
                    return None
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
                    enter_axis = axis
                    enter_sign = s0
                if t1 < t_exit:
                    t_exit = t1
                    exit_axis = axis
                    exit_sign = s1
                if t_enter > t_exit:
                    return None

        if t_min <= t_enter <= t_max and enter_axis >= 0:
            t = t_enter
            normal = np.zeros(3, dtype=np.float64)
            normal[enter_axis] = enter_sign
            front_face = True
        elif t_min <= t_exit <= t_max and exit_axis >= 0:
            t = t_exit
            normal = np.zeros(3, dtype=np.float64)
            normal[exit_axis] = -exit_sign
            front_face = False
        else:
            return None

        point = ray.at(t)
        return HitRecord(point=point, normal=normal, t=t,
                         front_face=front_face)

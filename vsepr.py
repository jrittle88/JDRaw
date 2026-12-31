"""Idealized VSEPR coordination polyhedra used by 3D cleanup."""
from __future__ import annotations

from functools import lru_cache
from itertools import permutations
from math import cos, pi, sin, sqrt

import numpy as np

SHAPES = {
    (1, 0): "terminal", (2, 0): "linear", (3, 0): "trigonal planar",
    (2, 1): "bent", (4, 0): "tetrahedral", (3, 1): "trigonal pyramidal",
    (2, 2): "bent", (5, 0): "trigonal bipyramidal", (4, 1): "seesaw",
    (3, 2): "T-shaped", (2, 3): "linear", (6, 0): "octahedral",
    (5, 1): "square pyramidal", (4, 2): "square planar", (7, 0): "pentagonal bipyramidal",
    (6, 1): "pentagonal pyramidal", (5, 2): "pentagonal planar",
    (8, 0): "square antiprismatic", (9, 0): "tricapped trigonal prismatic",
}


def _ring(count: int, z: float = 0.0, offset: float = 0.0) -> list[tuple[float, float, float]]:
    radius = sqrt(1 - z * z)
    return [(radius * cos(offset + 2 * pi * i / count), radius * sin(offset + 2 * pi * i / count), z)
            for i in range(count)]


def _repulsion_sphere(count: int) -> np.ndarray:
    # Deterministic Fibonacci start relaxed by inverse-square repulsion (Thomson problem).
    golden = pi * (3 - sqrt(5))
    points = np.array([
        (sqrt(1 - z * z) * cos(golden * i), sqrt(1 - z * z) * sin(golden * i), z)
        for i, z in enumerate(1 - (2 * np.arange(count) + 1) / count)
    ])
    for _ in range(3000):
        delta = points[:, None, :] - points[None, :, :]
        distance = np.linalg.norm(delta, axis=2) + np.eye(count)
        force = (delta / distance[..., None] ** 3).sum(axis=1)
        points += 0.01 * force
        points /= np.linalg.norm(points, axis=1)[:, None]
    return points


@lru_cache(maxsize=None)
def ideal_directions(count: int) -> tuple[tuple[float, float, float], ...]:
    """Unit vectors for a steric number, ordered by VSEPR lone-pair preference."""
    if count < 1:
        raise ValueError("A coordination site is required.")
    if count == 1:
        points = [(0, 0, 1)]
    elif count == 2:
        points = [(0, 0, 1), (0, 0, -1)]
    elif count == 3:
        points = _ring(3)
    elif count == 4:
        root = 1 / sqrt(3)
        points = [(root, root, root), (root, -root, -root), (-root, root, -root), (-root, -root, root)]
    elif count == 5:
        # Lone pairs occupy equatorial sites first.
        points = _ring(3) + [(0, 0, 1), (0, 0, -1)]
    elif count == 6:
        # Lone pairs occupy mutually trans sites first.
        points = [(0, 0, 1), (0, 0, -1)] + _ring(4)
    elif count == 7:
        points = [(0, 0, 1), (0, 0, -1)] + _ring(5)
    else:
        points = [tuple(point) for point in _repulsion_sphere(count)]
    return tuple(tuple(float(v) for v in point) for point in points)


def rotation_onto(source: np.ndarray, target: np.ndarray,
                  weights: np.ndarray | None = None) -> np.ndarray:
    """Proper rotation R minimizing sum(w * |R @ source_i - target_i|^2)."""
    weights = np.ones(len(source)) if weights is None else weights
    covariance = (target * weights[:, None]).T @ source
    u, _, vt = np.linalg.svd(covariance)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    return u @ correction @ vt


def assign_sites(drawn: np.ndarray, lone_pairs: int = 0) -> tuple[np.ndarray, list[int], str]:
    """Orient an ideal polyhedron to drawn site vectors.

    Returns the oriented direction for each drawn site, the polyhedron slot used by each
    site (indices into ``ideal_directions``) and the VSEPR shape name.
    """
    count = len(drawn)
    total = count + lone_pairs
    slots = np.array(ideal_directions(total))
    vectors = np.array(drawn, dtype=float)
    lengths = np.linalg.norm(vectors, axis=1)
    vectors = np.where(lengths[:, None] > 1e-9, vectors / np.maximum(lengths, 1e-9)[:, None], 0.0)
    available = list(range(lone_pairs, total))

    def fit(order):
        rotation = rotation_onto(slots[list(order)], vectors)
        residual = float(np.sum((slots[list(order)] @ rotation.T - vectors) ** 2))
        return residual, rotation

    if count <= 6:
        best = min(((fit(order), order) for order in permutations(available, count)),
                   key=lambda item: item[0][0])
        (_, rotation), order = best
    else:
        order = tuple(available)
        rotation = np.eye(3)
        for _ in range(12):
            oriented = slots @ rotation.T
            unused = set(available)
            chosen = []
            for vector in vectors:
                slot = max(unused, key=lambda index: float(oriented[index] @ vector))
                unused.remove(slot)
                chosen.append(slot)
            order = tuple(chosen)
            _, rotation = fit(order)
    shape = SHAPES.get((count, lone_pairs), f"{total}-coordinate")
    return slots[list(order)] @ rotation.T, list(order), shape

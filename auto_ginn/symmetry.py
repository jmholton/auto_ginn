"""
symmetry.py — General crystallographic unit-cell & space-group symmetry utilities.

Supports all 230 crystallographic space groups automatically when `gemmi` is installed,
with a built-in pure-Python fallback covering common macromolecular space groups so core
untangling and water-voting tools run in bare Python 3 stdlib.
"""

from __future__ import annotations

import math


def v_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def v_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v_norm(a: tuple[float, float, float]) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def v_unit(a: tuple[float, float, float]) -> tuple[float, float, float]:
    n = v_norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (1.0, 0.0, 0.0)


def dist3(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def angle_deg(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    u = v_sub(a, b)
    v = v_sub(c, b)
    nu = v_norm(u)
    nv = v_norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    cs = max(-1.0, min(1.0, v_dot(u, v) / (nu * nv)))
    return math.degrees(math.acos(cs))


def dihedral_deg(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    b0 = v_sub(p0, p1)
    b1 = v_sub(p2, p1)
    b2 = v_sub(p3, p2)
    b1n = v_norm(b1)
    if b1n < 1e-9:
        return 180.0
    b1u = (b1[0] / b1n, b1[1] / b1n, b1[2] / b1n)
    d0 = v_dot(b0, b1u)
    d2 = v_dot(b2, b1u)
    v = (b0[0] - b1u[0] * d0, b0[1] - b1u[1] * d0, b0[2] - b1u[2] * d0)
    w = (b2[0] - b1u[0] * d2, b2[1] - b1u[1] * d2, b2[2] - b1u[2] * d2)
    return math.degrees(math.atan2(v_dot(v_cross(b1u, v), w), v_dot(v, w)))


def chiral_vol(
    center: tuple[float, float, float],
    a1: tuple[float, float, float],
    a2: tuple[float, float, float],
    a3: tuple[float, float, float],
) -> float:
    return v_dot(v_sub(a1, center), v_cross(v_sub(a2, center), v_sub(a3, center)))


def out_of_plane_dist(
    center: tuple[float, float, float],
    a1: tuple[float, float, float],
    a2: tuple[float, float, float],
    a3: tuple[float, float, float],
) -> float:
    n = v_cross(v_sub(a2, a1), v_sub(a3, a1))
    nn = v_norm(n)
    if nn < 1e-9:
        return 0.0
    return abs(v_dot(v_sub(center, a1), n)) / nn


def wrap_deg_180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


# Built-in fractional operators for common macromolecular space groups when `gemmi` is absent
SPACEGROUP_FRAC_OPS = {
    "P 1": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
    ],
    "P 1 2 1": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
    ],
    "P 1 21 1": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.5, 0.0)),
    ],
    "P 21": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.5, 0.0)),
    ],
    "C 1 2 1": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.5, 0.5, 0.0)),
    ],
    "C 2": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.5, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.5, 0.5, 0.0)),
    ],
    "P 2 2 2": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
        ((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
    ],
    "P 21 21 2": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.5, 0.5, 0.0)),
        ((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.5, 0.5, 0.0)),
    ],
    "P 21 21 21": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1), (0.5, 0.0, 0.5)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.0, 0.5, 0.5)),
        ((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.5, 0.5, 0.0)),
    ],
    "P 41 21 2": [
        ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.0, 0.0, 0.0)),
        ((-1, 0, 0), (0, -1, 0), (0, 0, 1), (0.0, 0.0, 0.5)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1), (0.5, 0.5, 0.25)),
        ((0, 1, 0), (-1, 0, 0), (0, 0, 1), (0.5, 0.5, 0.75)),
        ((-1, 0, 0), (0, 1, 0), (0, 0, -1), (0.5, 0.5, 0.25)),
        ((1, 0, 0), (0, -1, 0), (0, 0, -1), (0.5, 0.5, 0.75)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1), (0.0, 0.0, 0.0)),
        ((0, -1, 0), (-1, 0, 0), (0, 0, -1), (0.0, 0.0, 0.5)),
    ],
}


class CrystalSymmetry:
    """General 3D periodic crystal symmetry with exact minimum-image Cartesian distance."""

    def __init__(self, cell_params: tuple[float, float, float, float, float, float] | None = None, sg_name: str = "P 1"):
        self.enabled = cell_params is not None
        self.cell_params = cell_params
        self.sg_name = " ".join(sg_name.strip().split()) if sg_name else "P 1"

        if not self.enabled:
            self.ops = [((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0))]
            self.orth = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            self.frac = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
            self.volume = 0.0
            return

        a, b, c, alpha, beta, gamma = cell_params
        ar, br, gr = math.radians(alpha), math.radians(beta), math.radians(gamma)
        ca, cb, cg = math.cos(ar), math.cos(br), math.cos(gr)
        sg = math.sin(gr)
        vol = a * b * c * math.sqrt(max(1e-12, 1.0 - ca * ca - cb * cb - cg * cg + 2.0 * ca * cb * cg))
        self.volume = vol

        o00 = a
        o01 = b * cg
        o02 = c * cb
        o11 = b * sg
        o12 = c * (ca - cb * cg) / sg
        o22 = vol / (a * b * sg)
        self.orth = ((o00, o01, o02), (0.0, o11, o12), (0.0, 0.0, o22))

        f00 = 1.0 / o00
        f11 = 1.0 / o11
        f22 = 1.0 / o22
        f01 = -o01 / (o00 * o11)
        f12 = -o12 / (o11 * o22)
        f02 = (o01 * o12 - o02 * o11) / (o00 * o11 * o22)
        self.frac = ((f00, f01, f02), (0.0, f11, f12), (0.0, 0.0, f22))

        ops = None
        try:
            import gemmi  # type: ignore

            spg = gemmi.find_spacegroup_by_name(self.sg_name)
            if spg is not None:
                ops = []
                for op in spg.operations():
                    rot = op.rot
                    tr = op.tran
                    ops.append((
                        (rot[0][0] / 24.0, rot[0][1] / 24.0, rot[0][2] / 24.0),
                        (rot[1][0] / 24.0, rot[1][1] / 24.0, rot[1][2] / 24.0),
                        (rot[2][0] / 24.0, rot[2][1] / 24.0, rot[2][2] / 24.0),
                        (tr[0] / 24.0, tr[1] / 24.0, tr[2] / 24.0),
                    ))
        except Exception:
            pass

        if ops is None:
            ops = list(SPACEGROUP_FRAC_OPS.get(self.sg_name, SPACEGROUP_FRAC_OPS["P 1"]))

        id_idx = 0
        for idx, (r0, r1, r2, t) in enumerate(ops):
            if (
                abs(r0[0] - 1.0) < 1e-6
                and abs(r1[1] - 1.0) < 1e-6
                and abs(r2[2] - 1.0) < 1e-6
                and abs(t[0]) < 1e-6
                and abs(t[1]) < 1e-6
                and abs(t[2]) < 1e-6
            ):
                id_idx = idx
                break
        if id_idx != 0:
            ops[0], ops[id_idx] = ops[id_idx], ops[0]
        self.ops = ops

    def to_frac(self, xyz: tuple[float, float, float]) -> tuple[float, float, float]:
        f = self.frac
        x, y, z = xyz
        return (
            f[0][0] * x + f[0][1] * y + f[0][2] * z,
            f[1][1] * y + f[1][2] * z,
            f[2][2] * z,
        )

    def to_cart(self, fxyz: tuple[float, float, float]) -> tuple[float, float, float]:
        o = self.orth
        fx, fy, fz = fxyz
        return (
            o[0][0] * fx + o[0][1] * fy + o[0][2] * fz,
            o[1][1] * fy + o[1][2] * fz,
            o[2][2] * fz,
        )

    def min_sym_dist(self, xyz1: tuple[float, float, float], xyz2: tuple[float, float, float], allow_same_asu: bool = True) -> tuple[float, int]:
        """Return `(min_distance_A, op_flag)` where `op_flag == 0` means same ASU and `>= 1` means symmetry/lattice mate."""
        if not self.enabled:
            return (dist3(xyz1, xyz2), 0) if allow_same_asu else (999.0, -1)

        fx1, fy1, fz1 = self.to_frac(xyz1)
        fx2, fy2, fz2 = self.to_frac(xyz2)
        o00, o01, o02 = self.orth[0]
        o11, o12 = self.orth[1][1], self.orth[1][2]
        o22 = self.orth[2][2]

        best_d = 999.0
        best_s = -1
        for s_idx, (r0, r1, r2, t) in enumerate(self.ops):
            gx = r0[0] * fx2 + r0[1] * fy2 + r0[2] * fz2 + t[0]
            gy = r1[0] * fx2 + r1[1] * fy2 + r1[2] * fz2 + t[1]
            gz = r2[0] * fx2 + r2[1] * fy2 + r2[2] * fz2 + t[2]
            dfx = fx1 - gx
            dfy = fy1 - gy
            dfz = fz1 - gz
            shx = round(dfx)
            shy = round(dfy)
            shz = round(dfz)
            if s_idx == 0 and shx == 0 and shy == 0 and shz == 0 and not allow_same_asu:
                continue
            dfx -= shx
            dfy -= shy
            dfz -= shz
            dx = o00 * dfx + o01 * dfy + o02 * dfz
            dy = o11 * dfy + o12 * dfz
            dz = o22 * dfz
            d = math.sqrt(dx * dx + dy * dy + dz * dz)
            if d < best_d:
                best_d = d
                best_s = 0 if (s_idx == 0 and shx == 0 and shy == 0 and shz == 0) else max(1, s_idx)
        return best_d, best_s

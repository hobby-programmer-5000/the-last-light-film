"""film/castle.py — VK: the Velkra Lanternhold, its bridge and the castle lights (BIBLE §4).

Collection CASTLE, prefix VK_. Lights: VK_GateFire_Key, VK_LanternFire_Key, VK_Interior_0..2.

Geometry (all procedural, numpy -> bpy meshes):
  drum (r 180 at the gate centre height, 8 deg batter, 12 m wall, gate cut by a hex boolean), 24
  buttresses, 24 ribs swept on clock.rib_point (the curve is the rib's OUTER face centre line; the seam
  channel lies on it), bronze bands at z 150/240/310, 7 hexagonal needle towers, 4 sky bridges,
  octagonal spire, open hex lantern cage, finial, west gate frame + 16 flame cards, lantern flame
  (12 cards + volume core), VK_Bridge, slits, sentries, chains.
Shaders read the clock's scene props (Attribute VIEW_LAYER wc_*): seams (wc_seam_z / wc_tw), slits,
  S16 cracks (wc_crack_z) and sunband (wc_terminator_h, wc_sun_e).
Lights and flame levels are keyed per frame from clock (gate_fire_level, pulse).

LOD: shot.castle_lod (1 = far: silhouette, slits, seams) plus a per-shot frustum test, so each shot
builds only what its camera can see (and the bridge, whose rails shape the gate-fire shadows).
Env (dev only): VK_CALIB=1 builds the BIBLE §2.5 calibration rig instead (see calib()).
"""
from __future__ import annotations

import math
import os
import time

import bpy
import numpy as np
from mathutils import Euler, Vector

import clock
import core
import shots

VERSION = "vk1"
CX, CY = clock.CASTLE_C
TAN8 = math.tan(math.radians(8.0))
R_GATE = 180.0              # drum outer radius at the gate centre height (z=20)
WALL = 12.0
R_IN = R_GATE - WALL        # inner face of the drum wall
GATE = clock.GATE_FIRE      # (215, 0, 20)
RIB_AZ = [math.radians(7.5 + 15.0 * i) for i in range(24)]
T133 = clock.t_world(clock.m_at(clock.SEAM_END))   # world seconds when the seam reaches the drum top
SEAM_DRUM_SPEED = 98.0      # m/s, the seam keeps running down the buttresses after f133

# Gate fire: P_CAL makes the plaza midpoint (27,0) match the sun's ground light at m=2.6 (S11).
# Calibrated with the white-patch rig (VK_CALIB=1, see calib()); start value 0.80*4*pi^2*189^2.
P_CAL = 1.25e7
P_LANTERN = 6.0e5           # lantern key (light-linked to the castle only)
P_NEAR = 1.0e5              # gate fire near fill for the gate masonry (see build_lights)
GATE_VOLUME = 0.025         # volume scatter factor of the gate key (see build_lights)
FIRE_RGB = "#8A5CFF"        # act IV fire light
SEAM_RGB = "#6A3BD1"        # r3: more saturated than the BIBLE's #7A4BD1 so AgX keeps the hue
# r4: #121517 (darker, greyer than r3's #1E1B22). r5: #0F141E, cool blue-grey: the 2,400 K sun (linear ~1/0.53/0.2)
# times a neutral albedo still gave a saturated red-brown drum (#692F2D in S08); x this albedo the sunlit stone comes out
# a desaturated dark warm grey (ratio ~1/0.71/0.57), and the fire-lit / sky-lit faces go cool. Luminance -20 %.
BASALT = "#0F141E"
BASALT_SB = "#1E1B22"       # S16 sunband reference albedo (keeps the r3 cap gold; the sun there is a shader term)
SEAM_GAIN = {"S01": 11.0, "S03": 3.5, "S07": 2.5, "S16": 1.8}   # x0.5 inside M_Seam (r4: S03 5 -> 3.5, closer r3 camera)
# flame cards: r3 -1 EV against r2 (r2: gate 14/7/1.6/6 default 0.85, lantern 20/12/10 default 3, core 26/18/14 def 3.5)
# (the 12 lantern cards cross at the flame axis and the 6 gate bed cards overlap, so the stacked centre
#  clips first: r3 keeps their sum around the #9B6BFF knee instead of white)
GATE_FLAME_GAIN = {"S01": 2.8, "S03": 3.0, "S07": 0.8, "S16": 0.18}   # r4 S16 0.3 -> 0.18 (base read #C3BAEB); r5 S01 4 -> 2.8 (#E3E0FF)
# r4: S01 / S16 lantern still read near-white (#DED1E9 / #E1CBD8) under the r4 grades
LANTERN_GAIN = {"S01": 1.8, "S03": 2.5, "S16": 0.3}
LANTERN_CORE_GAIN = {"S01": 1.1, "S03": 1.5, "S16": 0.22}
VOUSSOIR = 7.0              # m of rib arc length per voussoir (joint groove 0.3 m)
CRACK_CELL = 24.0           # m, S16 crack Voronoi cell
CAP_GAIN = 12.0             # S16 sunband gain (BIBLE x20; lowered so the crack stays distinct from the cap)
# S16 display chain (+1 EV, CDL slope 1.15 / offset -0.015, AgX MHC; tools/gradesim.py OCIO forward):
# #FFB84D emission 0.25 -> #BE8203, 0.4 -> #D59F4F, 0.6 -> #E3B579, 0.8 -> #EBC291, 1.0 -> #F0CBA0, 2.0 -> #FCE2C5.
# AgX never shows a saturated #FFD27A; the nearest is ~0.6-0.7 (#E3B579-#E7BC85). r5: the r4 head (halo 2.6 x
# gain 0.45 x pop 1.5 = 1.76) displayed #EBCFB5 at f2041, a cream next to the reserved #FFF3D6, so every crack
# level is lower and the result is clamped (CRACK_MAX) - the brightest crack can no longer whiten.
CRACK_GAIN = 0.32           # S16 crack emission at trail level 1 (the head); 0.5 more than ~40 m below it
CRACK_TIP = 1.0             # extra gain on the crack line at the climbing head (exp(dz/9))
CRACK_HALO = 1.8            # soft glow around the main crack at the head (6 m, 14 m at the pop)
CRACK_POP = 0.35            # extra x when the head enters the sun (gaussian, sigma 6 frames ~0.5 s), halo widens
CRACK_MAX = 0.72            # hard cap in the shade (below the terminator): ~#E6BA80
CRACK_AOV = "vk_crack"      # S16 crack mask AOV (registered on the view layer by build())
# Motion fix (S16 f2041-2100): in the sunlit band the crack is x(1 + CRACK_SUN_K * smoothstep(h-1, h+1, z)), h = the
# terminator (wc_terminator_h, sloped like the sunband), so it brightens ~3x at the terminator (BIBLE) instead of
# sinking into the sunlit gold. render.py CAP_LIFT leaves the crack (AOV vk_crack) out, so it keeps its own colour:
# in the band it turns CRACK_SUN_COL, a yellower, less saturated gold than the lifted ribs (#9E7342 median, brightest
# #EBD3BC). Display (OCIO chain, +1 EV, CDL 1.15/-0.015, over the unlifted cap): trail 0.72 -> #EEC78A, 1.0 ->
# #F3D19B, head CRACK_SUN_MAX 2.0 -> #FEE4BD (L 231; the reserved #FFF3D6 is L 243). The old soft knee in the lift
# zone (CRACK_CAP_K / CRACK_CAP_MAX) compressed the head below its shade level and is gone.
CRACK_SUN_K = 2.0
CRACK_SUN_COL = "#FFC000"   # linear (1, 0.53, 0): AgX desaturates it to pale gold (#FFD27A / #FFE2A8 side)
CRACK_SUN_MAX = 2.0
CRACK_SUN_FLOOR = 0.75      # trail level kept in the sun once the head has passed (shade trail 0.5): lines stay lit
CRACK_TOP = 380.0           # stone ends at the spire top (the cage above is bronze): the head parks there
CRACK_HOLD = (24, 16, 0.6)  # after clock.S16_CAGE_HIT: hold the parked head glow 24 frames, then ease to 0.6 in 16
BRONZE_SB = 0.15            # S16 bronze sunband = CAP_GAIN x this (r4 0.35: the lifted cage bars read #EED8C2)

# Needles (theta deg, r, height, radius) BIBLE §4
NEEDLES = [(30, 70, 260, 16), (100, 95, 200, 14), (160, 60, 240, 18), (215, 100, 150, 12),
           (270, 75, 220, 15), (320, 105, 120, 10), (0, 40, 180, 11)]
SKYBRIDGES = [(2, 3, 128.0), (0, 1, 172.0), (4, 5, 110.0), (6, 0, 150.0)]
BANDS = (150.0, 240.0, 310.0)


def _log(*a):
    print("[castle]", *a, flush=True)


# ====================================================================== mesh builder
class MB:
    """Accumulates polygons with per-face material index, UVs (masonry metres) and VKData (edge, shell)."""

    def __init__(self):
        self.V = []
        self.n = 0
        self.P = []      # (idx (k,s), uv (k,s,2), mat (k,), edge (k,), shell (k,))

    def v(self, arr):
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 3)
        s = self.n
        self.V.append(arr)
        self.n += len(arr)
        return s

    def f(self, idx, uv=None, mat=0, edge=0.0, shell=1.0):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.ndim == 1:
            idx = idx[None]
        k, s = idx.shape
        uv = np.zeros((k, s, 2)) if uv is None else np.asarray(uv, dtype=np.float64).reshape(k, s, 2)
        mat = np.broadcast_to(np.asarray(mat, dtype=np.int64), (k,)).copy()
        edge = np.broadcast_to(np.asarray(edge, dtype=np.float64), (k,)).copy()
        shell = np.broadcast_to(np.asarray(shell, dtype=np.float64), (k,)).copy()
        self.P.append((idx, uv, mat, edge, shell))

    def merge(self, other, xf=None):
        """Append another MB (optionally transforming its vertices with xf(V)->V)."""
        if not other.V:
            return
        V = np.concatenate(other.V)
        if xf is not None:
            V = xf(V)
        s = self.v(V)
        for idx, uv, mat, edge, shell in other.P:
            self.P.append((idx + s, uv, mat, edge, shell))

    def build(self, name, col, mats, smooth=None):
        V = np.concatenate(self.V).astype(np.float32)
        loops, uvs, totals, mats_i, edges, shells = [], [], [], [], [], []
        for idx, uv, mat, edge, shell in self.P:
            k, s = idx.shape
            loops.append(idx.ravel())
            uvs.append(uv.reshape(-1, 2))
            totals.append(np.full(k, s, dtype=np.int64))
            mats_i.append(mat)
            edges.append(np.repeat(edge, s))
            shells.append(np.repeat(shell, s))
        L = np.concatenate(loops).astype(np.int32)
        T = np.concatenate(totals)
        starts = np.concatenate([[0], np.cumsum(T)[:-1]]).astype(np.int32)
        me = bpy.data.meshes.new(name)
        me.vertices.add(len(V))
        me.vertices.foreach_set("co", V.ravel())
        me.loops.add(len(L))
        me.loops.foreach_set("vertex_index", L)
        me.polygons.add(len(T))
        me.polygons.foreach_set("loop_start", starts)
        me.update(calc_edges=True)
        uvl = me.uv_layers.new(name="UVMap")
        uvl.data.foreach_set("uv", np.concatenate(uvs).astype(np.float32).ravel())
        dat = me.uv_layers.new(name="VKData")
        dd = np.stack([np.concatenate(edges), np.concatenate(shells)], 1).astype(np.float32)
        dat.data.foreach_set("uv", dd.ravel())
        me.polygons.foreach_set("material_index", np.concatenate(mats_i).astype(np.int32))
        for m in mats:
            me.materials.append(m)
        if smooth is not None:
            me.shade_smooth()
            me.set_sharp_from_angle(angle=math.radians(smooth))
        me.update()
        return core.new_object(name, me, col)


def loft(mb, rings, u=None, v=None, mat=None, edge=None, shell=1.0, closed=True, cap0=False, cap1=False,
         flip=False):
    """Skin consecutive rings (S, P, 3). Segment j joins point j to j+1 (wrapping if closed).
    u: (S,P) or (P,) perimeter coord; v: (S,) along coord. mat/edge: per segment (P or P-1)."""
    rings = np.asarray(rings, dtype=np.float64)
    S, P, _ = rings.shape
    base = mb.v(rings.reshape(-1, 3))
    nseg = P if closed else P - 1
    if u is None:
        d = np.linalg.norm(np.diff(np.concatenate([rings[0], rings[0][:1]]) if closed else rings[0], axis=0), axis=1)
        u = np.concatenate([[0], np.cumsum(d)])
    u = np.asarray(u, dtype=np.float64)
    if u.ndim == 1:
        u = np.broadcast_to(u, (S, len(u)))
    if v is None:
        c = rings.mean(axis=1)
        v = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    v = np.asarray(v, dtype=np.float64)
    mat = np.zeros(nseg, np.int64) if mat is None else np.asarray(mat)
    edge = np.zeros(nseg) if edge is None else np.asarray(edge, dtype=np.float64)
    ii = np.arange(S - 1)[:, None]
    jj = np.arange(nseg)[None, :]
    j1 = (jj + 1) % P
    a = base + ii * P + jj
    b = base + ii * P + j1
    c = base + (ii + 1) * P + j1
    d = base + (ii + 1) * P + jj
    q = np.stack([a, b, c, d], -1).reshape(-1, 4)
    if flip:
        q = q[:, ::-1]
    uj0 = u[:-1, :nseg] if u.shape[1] > nseg else u[:-1]
    ujn = u[:-1, 1:nseg + 1] if u.shape[1] > nseg else np.roll(u[:-1], -1, axis=1)
    U0 = np.broadcast_to(uj0, (S - 1, nseg))
    U1 = np.broadcast_to(ujn, (S - 1, nseg))
    V0 = np.broadcast_to(v[:-1, None], (S - 1, nseg))
    V1 = np.broadcast_to(v[1:, None], (S - 1, nseg))
    uv = np.stack([np.stack([U0, V0], -1), np.stack([U1, V0], -1), np.stack([U1, V1], -1),
                   np.stack([U0, V1], -1)], 2).reshape(-1, 4, 2)
    if flip:
        uv = uv[:, ::-1]
    mb.f(q, uv, np.tile(mat, S - 1), np.tile(edge, S - 1), shell)
    if cap0:
        idx = base + np.arange(P)
        mb.f((idx if flip else idx[::-1])[None], mat=0, edge=0.0, shell=shell)
    if cap1:
        idx = base + (S - 1) * P + np.arange(P)
        mb.f((idx[::-1] if flip else idx)[None], mat=0, edge=0.0, shell=shell)
    return base


def lathe(mb, prof, K, phi0=0.0, cx=CX, cy=CY, uref=R_GATE, mat=None, edge=None, shell=1.0, closed_prof=False,
          phi_span=2 * math.pi):
    """Revolve profile [(r, z)] about the vertical axis at (cx, cy) with K segments.
    A profile running CCW in the (r, z) plane (up the outside) gives outward normals.
    closed_prof wraps the last profile point to the first by index (closed manifold)."""
    prof = np.asarray(prof, dtype=np.float64)
    M = len(prof)
    full = abs(phi_span - 2 * math.pi) < 1e-9
    nphi = K if full else K + 1
    phis = phi0 + np.arange(nphi) * phi_span / K
    rings = np.stack([np.stack([cx + r * np.cos(phis), cy + r * np.sin(phis), np.full(nphi, z)], -1)
                      for r, z in prof])
    seg = np.linalg.norm(np.diff(np.concatenate([prof, prof[:1]]) if closed_prof else prof, axis=0), axis=1)
    v = np.concatenate([[0], np.cumsum(seg)])
    u = phis * uref
    if full:
        u = np.concatenate([u, [u[0] + 2 * math.pi * uref]])
    nseg = len(seg)
    m = np.zeros(nseg, np.int64) if mat is None else np.asarray(mat)
    e = np.zeros(nseg) if edge is None else np.asarray(edge, dtype=np.float64)
    P = nphi
    base = mb.v(rings.reshape(-1, 3))
    nps = P if full else P - 1
    ii = np.arange(nseg)[:, None]
    i1 = (ii + 1) % M
    jj = np.arange(nps)[None, :]
    j1 = (jj + 1) % P
    a = base + ii * P + jj
    b = base + ii * P + j1
    c = base + i1 * P + j1
    d = base + i1 * P + jj
    q = np.stack([a, b, c, d], -1).reshape(-1, 4)
    U0 = np.broadcast_to(u[None, :nps], (nseg, nps))
    U1 = np.broadcast_to(u[None, 1:nps + 1], (nseg, nps))
    V0 = np.broadcast_to(v[:-1, None], (nseg, nps))
    V1 = np.broadcast_to(v[1:, None], (nseg, nps))
    uv = np.stack([np.stack([U0, V0], -1), np.stack([U1, V0], -1), np.stack([U1, V1], -1),
                   np.stack([U0, V1], -1)], 2).reshape(-1, 4, 2)
    mb.f(q, uv, np.repeat(m, nps), np.repeat(e, nps), shell)
    return base


def bone_box(mb, p0, p1, w0, w1, up=(0, 0, 1), mat=0, shell=0.0):
    """Box with square section from p0 (width w0) to p1 (w1)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    ax = p1 - p0
    ax /= np.linalg.norm(ax) + 1e-12
    up = np.asarray(up, float)
    if abs(np.dot(up, ax)) > 0.95:
        up = np.array([1.0, 0, 0])
    s = np.cross(ax, up)
    s /= np.linalg.norm(s)
    t = np.cross(s, ax)
    sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], float) * 0.5
    r0 = p0 + w0 * (sq[:, :1] * s + sq[:, 1:] * t)
    r1 = p1 + w1 * (sq[:, :1] * s + sq[:, 1:] * t)
    loft(mb, [r0, r1], mat=mat, shell=shell, cap0=True, cap1=True, flip=True)


def poly_offset(pts, d, closed=True):
    """Offset a 2D polyline (CCW for outward when d>0) by d."""
    pts = np.asarray(pts, float)
    n = len(pts)
    out = []
    for i in range(n):
        if not closed and i == 0:
            e = pts[1] - pts[0]
            nn = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            out.append(pts[0] + nn * d)
            continue
        if not closed and i == n - 1:
            e = pts[-1] - pts[-2]
            nn = np.array([e[1], -e[0]]) / np.linalg.norm(e)
            out.append(pts[-1] + nn * d)
            continue
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
        e1, e2 = b - a, c - b
        n1 = np.array([e1[1], -e1[0]]) / np.linalg.norm(e1)
        n2 = np.array([e2[1], -e2[0]]) / np.linalg.norm(e2)
        m = n1 + n2
        m /= np.linalg.norm(m)
        out.append(b + m * d / max(0.2, np.dot(m, n1)))
    return np.array(out)


def cyl(r, phi, z, cx=CX, cy=CY):
    r, phi, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(phi, float), np.asarray(z, float))
    return np.stack([cx + r * np.cos(phi), cy + r * np.sin(phi), z], -1)


def rw(z):
    """Drum outer wall radius (8 deg batter, 180 at z=20)."""
    return R_GATE + (20.0 - np.asarray(z, float)) * TAN8


# ====================================================================== rib curve
_RIB_T = np.linspace(0.0, 1.0, 4001)
_RIB_RZ = np.array([clock.rib_point(t) for t in _RIB_T])
_RIB_S = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(_RIB_RZ, axis=0), axis=1))])
RIB_LEN = float(_RIB_S[-1])


def rib_at_s(s):
    """(r, z, tangent_r, tangent_z) on the rib outer-face curve at arc length s (array ok)."""
    s = np.clip(np.asarray(s, float), 0, RIB_LEN)
    r = np.interp(s, _RIB_S, _RIB_RZ[:, 0])
    z = np.interp(s, _RIB_S, _RIB_RZ[:, 1])
    ds = 0.25
    r1 = np.interp(np.clip(s + ds, 0, RIB_LEN), _RIB_S, _RIB_RZ[:, 0])
    z1 = np.interp(np.clip(s + ds, 0, RIB_LEN), _RIB_S, _RIB_RZ[:, 1])
    r0 = np.interp(np.clip(s - ds, 0, RIB_LEN), _RIB_S, _RIB_RZ[:, 0])
    z0 = np.interp(np.clip(s - ds, 0, RIB_LEN), _RIB_S, _RIB_RZ[:, 1])
    tr, tz = r1 - r0, z1 - z0
    ln = np.hypot(tr, tz) + 1e-12
    return r, z, tr / ln, tz / ln


def rib_r_at_z(z):
    """Outer-face radius of the rib at height z (rising part, z 70..350)."""
    i = np.argmax(_RIB_RZ[:, 1])
    return float(np.interp(z, _RIB_RZ[: i + 1, 1], _RIB_RZ[: i + 1, 0]))


def rib_size(s):
    f = np.clip(np.asarray(s) / RIB_LEN, 0, 1) ** 0.85
    return 14.0 + (5.0 - 14.0) * f, 10.0 + (4.0 - 10.0) * f


# ====================================================================== shader helpers
def _attr(n, name, kind="VIEW_LAYER"):
    a = n.new("ShaderNodeAttribute")
    a.attribute_type = kind
    a.attribute_name = name
    return a.outputs["Fac"]


def _sm(n, e0, e1, x):
    """smoothstep(e0, e1, x) via Map Range (works for e0 > e1 too)."""
    m = n.new("ShaderNodeMapRange", props={"interpolation_type": "SMOOTHSTEP", "clamp": True})
    n._feed(m.inputs["Value"], x)
    n._feed(m.inputs["From Min"], e0)
    n._feed(m.inputs["From Max"], e1)
    m.inputs["To Min"].default_value = 0.0
    m.inputs["To Max"].default_value = 1.0
    return m.outputs["Result"]


def _mix(n, fac, a, b):
    m = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MIX", "clamp_factor": True})
    n._feed(m.inputs[0], fac)
    n._feed(m.inputs[6], a)
    n._feed(m.inputs[7], b)
    return m.outputs[2]


def _mulc(n, a, b):
    m = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
    m.inputs[0].default_value = 1.0
    n._feed(m.inputs[6], a)
    n._feed(m.inputs[7], b)
    return m.outputs[2]


def _addc(n, a, b):
    m = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "ADD"})
    m.inputs[0].default_value = 1.0
    n._feed(m.inputs[6], a)
    n._feed(m.inputs[7], b)
    return m.outputs[2]


def _scalec(n, col, s):
    v = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
    n._feed(v.inputs[0], tuple(col[:3]) if isinstance(col, tuple) else col)
    n._feed(v.inputs["Scale"], s)
    return v.outputs["Vector"]


def _vmath(n, op, a, b=None):
    v = n.new("ShaderNodeVectorMath", props={"operation": op})
    n._feed(v.inputs[0], a)
    if b is not None:
        n._feed(v.inputs[1], b)
    return v.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else v.outputs["Vector"]


def _sep(n, vec):
    s = n.new("ShaderNodeSeparateXYZ")
    n._feed(s.inputs[0], vec)
    return s.outputs["X"], s.outputs["Y"], s.outputs["Z"]


def _comb(n, x, y, z):
    c = n.new("ShaderNodeCombineXYZ")
    n._feed(c.inputs["X"], x)
    n._feed(c.inputs["Y"], y)
    n._feed(c.inputs["Z"], z)
    return c.outputs["Vector"]


def _noise(n, vec, scale, detail=3.0, rough=0.55, dist=0.0):
    t = n.new("ShaderNodeTexNoise")
    t.noise_dimensions = "3D"
    n._feed(t.inputs["Vector"], vec)
    t.inputs["Scale"].default_value = scale
    t.inputs["Detail"].default_value = detail
    t.inputs["Roughness"].default_value = rough
    t.inputs["Distortion"].default_value = dist
    return t.outputs["Fac"]


def _voronoi(n, vec, scale, feature="F1", rand=1.0):
    t = n.new("ShaderNodeTexVoronoi")
    t.voronoi_dimensions = "3D"
    t.feature = feature
    n._feed(t.inputs["Vector"], vec)
    t.inputs["Scale"].default_value = scale
    t.inputs["Randomness"].default_value = rand
    return t


def _nr(n, fac, lo=0.32, hi=0.68):
    """Re-range a Blender noise Fac (clustered near 0.5) to -1..1, clamped."""
    m = n.new("ShaderNodeMapRange", props={"clamp": True})
    n._feed(m.inputs["Value"], fac)
    m.inputs["From Min"].default_value = lo
    m.inputs["From Max"].default_value = hi
    m.inputs["To Min"].default_value = -1.0
    m.inputs["To Max"].default_value = 1.0
    return m.outputs["Result"]


def _noise4(n, vec, w, detail=3.0, rough=0.55, dist=0.0):
    t = n.new("ShaderNodeTexNoise")
    t.noise_dimensions = "4D"
    n._feed(t.inputs["Vector"], vec)
    n._feed(t.inputs["W"], w)
    t.inputs["Scale"].default_value = 1.0
    t.inputs["Detail"].default_value = detail
    t.inputs["Roughness"].default_value = rough
    t.inputs["Distortion"].default_value = dist
    return t.outputs["Fac"]


def _uv(n, name):
    u = n.new("ShaderNodeUVMap")
    u.uv_map = name
    return u.outputs["UV"]


def _val(n, name, v):
    node = n.new("ShaderNodeValue", name=name)
    node.outputs[0].default_value = v
    return node


def _lin(h):
    return core.hex_rgba(h)


def _white(n, vec=None, w=None):
    t = n.new("ShaderNodeTexWhiteNoise")
    if w is not None:
        t.noise_dimensions = "1D"
        n._feed(t.inputs["W"], w)
    else:
        t.noise_dimensions = "2D"
        n._feed(t.inputs["Vector"], vec)
    return t.outputs["Value"]


def _ashlar(n, uv, H, W, mortar_w=0.16):
    """Irregular ashlar on a metre UV: courses of height H, blocks ~W wide (per-course width 0.6-1.4 W and
    random offset). Returns (mortar 0..1, per-block random 0..1, pillow height 0..1)."""
    u, v, _ = _sep(n, uv)
    row = n.math("FLOOR", n.math("DIVIDE", v, H))
    fv = n.math("FRACT", n.math("DIVIDE", v, H))
    hj = n.math("MULTIPLY", n.math("MINIMUM", fv, n.math("SUBTRACT", 1.0, fv)), H)
    rr = _white(n, w=row)
    wr = n.math("MULTIPLY", W, n.math("ADD", 0.6, n.math("MULTIPLY", rr, 0.8)))
    u2 = n.math("ADD", u, n.math("MULTIPLY", rr, 17.3))
    colf = n.math("FLOOR", n.math("DIVIDE", u2, wr))
    fu = n.math("FRACT", n.math("DIVIDE", u2, wr))
    vj = n.math("MULTIPLY", n.math("MINIMUM", fu, n.math("SUBTRACT", 1.0, fu)), wr)
    jd = n.math("MINIMUM", hj, n.math("MULTIPLY", vj, 0.9))      # r3: head joints as wide as bed joints
    mortar = _sm(n, mortar_w, 0.0, jd)
    brnd = _white(n, vec=_comb(n, row, colf, 0.0))
    pillow = _sm(n, 0.0, 0.55, jd)
    return mortar, brnd, pillow, hj, rr


# ====================================================================== materials
class Mats:
    def __init__(self, ctx, focal_px):
        self.ctx = ctx
        self.s16 = ctx.shot_id == "S16"
        self.focal = focal_px
        # bright emission must punch through the compositor's distance haze in the far shots
        # (r3: the haze is AOV-masked and height-aware, much thinner on the castle; seams were clipping
        # to lavender-white, so every gain is about half of r2 and the seam itself is x0.5)
        self.seam_gain = SEAM_GAIN.get(ctx.shot_id, 1.0)
        self.slit_gain = {"S01": 2.0, "S03": 1.0, "S07": 0.5, "S16": 0.5}.get(ctx.shot_id, 0.3)
        self.lod = ctx.shot.castle_lod
        # BIBLE #2A2630 -> #1E1B22 (r2 review): sunlit vertical faces get 16-30x the ground's light
        self.basalt = self._stone("M_Basalt", BASALT, brick=(4.2, 2.0), shell_default=True)
        self.rib = self._stone("M_BasaltRib", BASALT, brick=(4.2, 2.0), shell_default=True, rib=True)
        self.bronze = self._bronze()
        self.seam = self._seam()
        self.slit = self._slit("M_Slit", self.slit_gain)
        self.slitframe = core.material("M_SlitFrame", "#0E0C12", rough=0.95)
        self.soot = self._soot()
        self.deck = self._deck()
        self.sentry = self._sentry()
        self.chain = core.material("M_Chain", "#1E1C22", rough=0.55, metal=0.85)

    # -- shared stone graph ------------------------------------------------------------------
    def _stone(self, name, hexcol, brick=(3.2, 1.6), shell_default=True, rib=False):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        geo = n.new("ShaderNodeNewGeometry")
        pos, nrm = geo.outputs["Position"], geo.outputs["Normal"]
        px, py, pz = _sep(n, pos)
        nx, ny, nz = _sep(n, nrm)
        uv = _uv(n, "UVMap")
        dx, dy, _ = _sep(n, _uv(n, "VKData"))
        cam = n.new("ShaderNodeCameraData")
        pxm = n.math("DIVIDE", self.focal, n.math("MAXIMUM", cam.outputs["View Distance"], 1.0))
        fade = _sm(n, 1.4, 4.0, pxm)                    # block tone variation visible at >~1.5 px per metre
        mfade = _sm(n, 3.0, 10.0, pxm)                  # mortar lines only when they get a few pixels
        fine = _sm(n, 6.0, 14.0, pxm)                   # pitting / fine bump
        dark_joint = (0.0025, 0.0021, 0.003, 1)
        if rib:
            # voussoirs: the rib is a chain of wedge stones VOUSSOIR m long (build_rib sets v = s * 2/3.2 and
            # notches the geometry at each joint). Joint groove 0.3 m, widened to ~0.6 px when far so it still
            # reads as a line (with its darkness scaled down by the same factor); per-stone tone from far away.
            _, rv, _ = _sep(n, uv)
            sv = n.math("DIVIDE", n.math("DIVIDE", rv, 2.0 / 3.2), VOUSSOIR)
            jf = n.math("FRACT", sv)
            jdist = n.math("MULTIPLY", n.math("MINIMUM", jf, n.math("SUBTRACT", 1.0, jf)), VOUSSOIR)   # m to the joint
            hw = n.math("MAXIMUM", 0.15, n.math("DIVIDE", 0.6, pxm))
            jline = n.math("MULTIPLY", _sm(n, hw, n.math("MULTIPLY", hw, 0.35), jdist),
                           n.math("MINIMUM", 1.0, n.math("DIVIDE", 0.3, hw)))
            # off below ~1.8 px/m (S01/S16 at 2.5-4.5 km): there the joints bead the ribs like a string of lights
            mortar = n.math("MULTIPLY", jline, n.math("MULTIPLY", _sm(n, 1.8, 3.2, pxm), 0.9))
            pillow = _sm(n, 0.0, 0.6, jdist)
            vrnd = _white(n, w=n.math("FLOOR", sv))
            # r4: stronger per-voussoir tone (r3 0.30) so the rib reads as separate wedge stones, not one stave
            blockvar = n.math("ADD", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", vrnd, 0.5),
                                                 n.math("MULTIPLY", _sm(n, 1.5, 3.5, pxm), 0.55)))
            blockrnd = vrnd
        else:
            # masonry: irregular ashlar (per-course random block width and offset), fades out below ~1.5 px/m.
            # r3: bed joints (horizontal coursing) darker and visible from further away than head joints,
            # plus a per-course tone, so the drum reads as stacked basalt blocks rather than planks.
            mortar, blockrnd, pillow, hj, crnd = _ashlar(n, uv, brick[1], brick[0], mortar_w=0.09)
            hwb = n.math("MAXIMUM", 0.13, n.math("DIVIDE", 0.6, pxm))
            bed = n.math("MULTIPLY", _sm(n, hwb, n.math("MULTIPLY", hwb, 0.3), hj),
                         n.math("MINIMUM", 1.0, n.math("DIVIDE", 0.26, hwb)))
            bed = n.math("MULTIPLY", bed, _sm(n, 1.2, 3.5, pxm))
            mortar = n.math("MAXIMUM", n.math("MULTIPLY", mortar, n.math("MULTIPLY", _sm(n, 2.0, 6.0, pxm), 0.85)),
                            n.math("MULTIPLY", bed, 0.92))
            # r4: wider per-block tone (r3 0.42 / 0.16): basalt blocks differ, planks do not
            blockvar = n.math("ADD", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", blockrnd, 0.5), n.math("MULTIPLY", fade, 0.62)))
            blockvar = n.math("MULTIPLY", blockvar, n.math("ADD", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", crnd, 0.5),
                                                                              n.math("MULTIPLY", fade, 0.22))))
        # weathering. Blender noise sits near 0.5, so every term is re-ranged to -1..1 first (_nr).
        big = _nr(n, _noise(n, pos, 0.008, 3.0, 0.5))                        # ~120 m patches
        mid = _nr(n, _noise(n, pos, 0.06, 4.0, 0.55))                         # ~15 m blotches
        # r3: soot runs much shorter and weaker (the r2 x17 vertical stretch read as wood grain)
        streak_v = _comb(n, n.math("MULTIPLY", px, 0.25), n.math("MULTIPLY", py, 0.25), n.math("MULTIPLY", pz, 0.12))
        streak = _nr(n, _noise(n, streak_v, 1.0, 5.0, 0.62))                  # vertical rain / soot runs
        tone = n.math("ADD", 1.0, n.math("MULTIPLY", big, 0.30))
        tone = n.math("ADD", tone, n.math("MULTIPLY", mid, 0.20))
        tone = n.math("SUBTRACT", tone, n.math("MULTIPLY", _sm(n, 0.0, 0.8, streak), 0.15))
        tone = n.math("ADD", tone, n.math("MULTIPLY", _sm(n, -0.45, -0.85, streak), 0.10))
        tone = n.math("MAXIMUM", tone, 0.25)
        base = _scalec(n, _lin(hexcol), n.math("MULTIPLY", tone, blockvar))
        # hue drift: cooler grey vs slightly iron-stained stone (kept small: the low sun is already orange)
        # r4: both ends cooler (grey-blue basalt; the warm end is near neutral), plus a per-block hue jitter
        hue = _sm(n, -0.5, 0.6, _nr(n, _noise(n, pos, 0.025, 3.0, 0.5)))
        base = _mulc(n, base, _mix(n, hue, (0.86, 0.94, 1.14, 1.0), (1.0, 0.97, 0.96, 1.0)))
        bh = n.math("MULTIPLY", n.math("FRACT", n.math("MULTIPLY", blockrnd, 7.31)), fade)
        base = _mulc(n, base, _mix(n, bh, (1.04, 1.0, 0.95, 1.0), (0.9, 0.95, 1.1, 1.0)))
        grime = _sm(n, 0.1, 0.9, _nr(n, _noise(n, pos, 0.05, 4.0, 0.6)))
        base = _scalec(n, base, n.math("SUBTRACT", 1.0, n.math("MULTIPLY", grime, 0.35)))
        base = _mix(n, mortar, base, dark_joint)
        # edge wear on chamfers
        nm = _noise(n, pos, 0.35, 5.0, 0.6)
        wear = n.math("MULTIPLY", dx, _sm(n, 0.42, 0.62, nm))
        # r4: ribs 0.3 (their long chamfers lit pale stripes along every rib: barrel staves). r5: ribs 0.08 - even 0.3
        # of #4A4352 is ~4x the basalt, a continuous light line down every rib chamfer in S08
        base = _mix(n, n.math("MULTIPLY", wear, 0.08 if rib else 0.6), base, _lin("#4A4352"))
        # salt dust on upward faces (normal.z > 0.7) broken by noise; salt crust at the foot
        salt_n = _noise(n, pos, 0.9, 4.0, 0.65)
        # (soft edge 0.55..0.8 around the BIBLE's 0.7 so the dust also creeps onto the steep upper rib backs,
        # the only up-facing stone the low plaza cameras ever see)
        up = n.math("MULTIPLY", _sm(n, 0.55, 0.8, nz), _sm(n, 0.36, 0.56, salt_n))
        foot = n.math("MULTIPLY", _sm(n, 1.5, 0.1, n.math("SUBTRACT", pz, n.math("MULTIPLY", salt_n, 2.0))),
                      _sm(n, 0.4, 0.62, salt_n))
        # r5: ribs 0.3 -> 0.12: salt is ~100x the basalt albedo, its specks glittered gold along the sunlit rib backs
        salt = n.math("MAXIMUM", n.math("MULTIPLY", up, 0.12 if rib else 0.55), n.math("MULTIPLY", foot, 0.2))
        if rib:
            # no salt on the up-facing facet of each voussoir notch (it beaded every rib like a string of lights)
            salt = n.math("MULTIPLY", salt, _sm(n, 0.2, 0.45, jdist))
        base_stone = base
        base = _mix(n, salt, base, _lin("#D9D2C3"))
        # r4: at albedo ~0.01 a 2 % specular (level 0.25) outshone the diffuse ~2:1 under the low sun behind the
        # plaza cameras, so the drum was an orange sheen (terracotta); now F0 ~0.6 % and rougher, the block tones show
        rough = n.math("ADD", 0.8, n.math("MULTIPLY", salt, 0.15))
        n.link(base, bsdf.inputs["Base Color"])
        n.link(rough, bsdf.inputs["Roughness"])
        # r5: 0.08 -> 0.03. F0 at 0.08 (~0.6 %) still matched the ~0.5 % basalt albedo, and with the sun behind the
        # plaza cameras that sheen carried the orange of the 2,400 K sun whatever the albedo (an albedo change moved
        # the S08 drum by 3 %): the drum stayed terracotta. Now the cool albedo shows.
        bsdf.inputs["Specular IOR Level"].default_value = 0.03
        # bump: mortar recess + voronoi pitting
        vor = _voronoi(n, pos, 0.55)
        h = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", pillow, mfade), 0.2),
                   n.math("MULTIPLY", n.math("MULTIPLY", vor.outputs["Distance"], fine), 0.35))
        h = n.math("ADD", h, n.math("MULTIPLY", n.math("MULTIPLY", nm, fine), 0.25))
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.55
        bump.inputs["Distance"].default_value = 0.12
        n.link(h, bump.inputs["Height"])
        n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
        surf = bsdf.outputs["BSDF"]
        if self.s16:
            # the sunband sees only a trace of the salt: at 2.6 km the salt patches (50x the basalt albedo)
            # speckled the cap into dots of light
            # (the cap keeps the r3 albedo: the darker, cooler r4 basalt would turn the gold cap brown)
            # (x the mean r3/r4 hue-drift ratio 1.09 / 1.04 / 0.94)
            ref = tuple(a / b * h for a, b, h in zip(_lin(BASALT_SB)[:3], _lin(hexcol)[:3], (1.09, 1.04, 0.94))) + (1.0,)
            sb_alb = _mix(n, n.math("MULTIPLY", salt, 0.15), _mulc(n, base_stone, ref), _lin("#D9D2C3"))
            em, crack_v = self._s16_terms(n, pos, nrm, px, py, pz, sb_alb, dy, nz)
            # AOV 'vk_crack' (0..1): where the crack glows, so a compositor grade can leave it alone
            aov = n.new("ShaderNodeOutputAOV")
            aov.aov_name = CRACK_AOV
            n.link(n.math("MINIMUM", n.math("MULTIPLY", crack_v, 4.0), 1.0), aov.inputs["Value"])
            add = n.new("ShaderNodeAddShader")
            emn = n.new("ShaderNodeEmission")
            n.link(em, emn.inputs["Color"])
            emn.inputs["Strength"].default_value = 1.0
            n.link(surf, add.inputs[0])
            n.link(emn.outputs[0], add.inputs[1])
            surf = add.outputs[0]
        n.link(surf, out.inputs["Surface"])
        mat.diffuse_color = _lin(hexcol)
        return mat

    def _s16_terms(self, n, pos, nrm, px, py, pz, albedo, shell, nz):
        """S16: M_Sunband (BIBLE §4 formula) + M_Crack (gold Voronoi-edge cracks below wc_crack_z)."""
        sun_e = n.math("RADIANS", _attr(n, "wc_sun_e"))
        h0 = _attr(n, "wc_terminator_h")
        slope = n.math("TANGENT", n.math("ADD", sun_e, math.radians(clock.SUN_R)))
        h = n.math("SUBTRACT", h0, n.math("MULTIPLY", n.math("SUBTRACT", px, 205.0), slope))
        band = _sm(n, n.math("SUBTRACT", h, 2.0), n.math("ADD", h, 2.0), pz)
        L = _comb(n, n.math("MULTIPLY", n.math("COSINE", sun_e), -1.0), 0.0, n.math("SINE", sun_e))
        ndl = n.math("MAXIMUM", _vmath(n, "DOT_PRODUCT", nrm, L), 0.0)
        capg = _val(n, "CapGain", CAP_GAIN).outputs[0]
        k = n.math("MULTIPLY", n.math("MULTIPLY", ndl, band), n.math("MULTIPLY", capg, n.math("ADD", 0.35, n.math("MULTIPLY", shell, 0.65))))
        sunband = _scalec(n, _mulc(n, albedo, _lin("#F2B35B")), k)
        # ---- cracks (r3). Before S16 f1993 wc_crack_z is -10000: clamp it, and clamp every exponent at 0,
        # or exp(+1100) = inf and 0*inf = NaN wipes the whole emission (the r2 'cap pops on at f1993').
        cz = n.math("MAXIMUM", _attr(n, "wc_crack_z"), -50.0)
        # the head parks at the spire top (CRACK_TOP) once the front reaches the cage (clock.S16_CAGE_HIT); its glow
        # holds there (CrackHold keyed 1 -> CRACK_HOLD[2]) instead of running off the stone onto the bronze cage
        cz_h = n.math("MINIMUM", cz, CRACK_TOP)
        dz = n.math("MINIMUM", n.math("SUBTRACT", pz, cz_h), 0.0)          # <= 0 below the front
        on = _sm(n, cz, n.math("SUBTRACT", cz, 2.5), pz)
        hold = _val(n, "CrackHold", 1.0).outputs[0]
        tip = n.math("MULTIPLY", n.math("MULTIPLY", on, hold), n.math("EXPONENT", n.math("DIVIDE", dz, 9.0)))
        trail = n.math("ADD", 0.5, n.math("MULTIPLY", n.math("EXPONENT", n.math("DIVIDE", dz, 30.0)), 0.5))
        # which stone: drum / ribs / spire (shell 1) full, needles + sky bridges (shell 0.35) x0.2, bridge none
        kind = n.math("ADD", _sm(n, 0.7, 0.9, shell),
                      n.math("MULTIPLY", n.math("SUBTRACT", _sm(n, 0.25, 0.3, shell), _sm(n, 0.4, 0.45, shell)), 0.2))
        # west sector around the gate axis: the drum beside the gate, the 2-3 nearest ribs, the spire's west face
        ang = n.math("ARCTAN2", py, n.math("SUBTRACT", px, CX))
        dphi = n.math("SUBTRACT", math.pi, n.math("ABSOLUTE", ang))
        wdeg = n.math("ADD", n.math("ADD", 13.0, n.math("MULTIPLY", _sm(n, 30.0, 190.0, pz), 9.0)),
                      n.math("MULTIPLY", _sm(n, 260.0, 360.0, pz), -6.0))
        wn = _noise(n, pos, 0.02, 2.0, 0.5)
        wrad = n.math("RADIANS", n.math("ADD", wdeg, n.math("MULTIPLY", n.math("SUBTRACT", wn, 0.5), 10.0)))
        region = n.math("MULTIPLY", _sm(n, wrad, n.math("SUBTRACT", wrad, 0.05), dphi), kind)
        # branch web: one octave of large cells (24 m), thin lines, broken so not every cell edge is lit
        v1 = _voronoi(n, pos, 1.0 / CRACK_CELL, "DISTANCE_TO_EDGE")
        br = n.math("MULTIPLY", _sm(n, 0.032, 0.006, v1.outputs["Distance"]), _sm(n, 0.42, 0.55, _noise(n, pos, 0.035, 2.0)))
        # main crack: one meandering line up each of the two ribs (and their buttresses) beside the gate
        r_xy = _vmath(n, "LENGTH", _comb(n, n.math("SUBTRACT", px, CX), n.math("SUBTRACT", py, CY), 0.0))
        az = n.math("SUBTRACT", ang, math.radians(7.5))
        kk = n.math("FLOOR", n.math("ADD", n.math("DIVIDE", az, math.radians(15.0)), 0.5))
        dd = n.math("SUBTRACT", az, n.math("MULTIPLY", kk, math.radians(15.0)))
        t = n.math("MULTIPLY", r_xy, n.math("SINE", dd))                      # lateral offset from the rib plane
        # it runs on the outer face beside the violet seam groove (|t| < 0.8), on the side facing the gate axis,
        # wandering between the groove and the face edge (0.36 w), so crack gold and seam violet never add to white
        half = n.math("SUBTRACT", n.math("MULTIPLY", n.math("SUBTRACT", 14.0, n.math("MULTIPLY", _sm(n, 70.0, 350.0, pz), 9.0)), 0.36), 0.6)
        mz = _noise(n, _comb(n, n.math("MULTIPLY", pz, 0.035), n.math("MULTIPLY", kk, 3.7), 0.0), 1.0, 2.0, 0.5)
        mz = _sm(n, 0.3, 0.7, mz)
        lane = n.math("ADD", 1.6, n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", half, 1.6), 0.0), mz))
        off = n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MULTIPLY", t, n.math("SIGN", kk)), lane))
        main_reg = n.math("MULTIPLY", _sm(n, 0.27, 0.22, dphi), _sm(n, 0.7, 0.9, shell))   # within ~13 deg: 2 ribs
        main_reg = n.math("MULTIPLY", main_reg, _sm(n, 8.0, 14.0, pz))
        main = n.math("MULTIPLY", _sm(n, 1.1, 0.25, off), main_reg)                          # ~2 m: >1 px at 2.6 km
        lines = n.math("MAXIMUM", n.math("MULTIPLY", br, region), main)
        # bright climbing head: a soft glow a few metres wide around the main crack at the front; during the
        # ~0.5 s pop (CrackPop keyed 1 -> 1+CRACK_POP) it also widens 6 -> 14 m, a flare that is not just whiter
        pop = _val(n, "CrackPop", 1.0).outputs[0]                           # ~0.5 s flare when the head meets the sun
        hr = n.math("ADD", 6.0, n.math("MULTIPLY", n.math("SUBTRACT", pop, 1.0), 8.0 / CRACK_POP))
        halo = n.math("MULTIPLY", n.math("MULTIPLY", _sm(n, hr, 0.5, off), main_reg), tip)
        cg = _val(n, "CrackGain", CRACK_GAIN).outputs[0]
        lvl = n.math("ADD", trail, n.math("MULTIPLY", tip, CRACK_TIP))
        # in the sun (terminator h of the sunband above, +-1 m) the lines keep CRACK_SUN_FLOOR after the head passes
        sb = _sm(n, n.math("SUBTRACT", h, 1.0), n.math("ADD", h, 1.0), pz)
        lvl = n.math("MAXIMUM", lvl, n.math("MULTIPLY", sb, CRACK_SUN_FLOOR))
        crack = n.math("MULTIPLY", n.math("MULTIPLY", lines, on), lvl)
        crack = n.math("MAXIMUM", crack, n.math("MULTIPLY", halo, CRACK_HALO))
        crack = n.math("MULTIPLY", n.math("MULTIPLY", crack, cg), pop)
        crack = n.math("MINIMUM", crack, CRACK_MAX)                         # r5 hard cap (the shade level)
        # motion fix: x3 in the sun, capped below #FFF3D6
        crack = n.math("MINIMUM", n.math("MULTIPLY", crack, n.math("ADD", 1.0, n.math("MULTIPLY", sb, CRACK_SUN_K))),
                       CRACK_SUN_MAX)
        # colour: deep gold trail and whiter gold at the head in the shade; in the sun a hotter, paler gold than the
        # sunlit ribs (CRACK_SUN_COL), so the crack reads against the cap instead of matching it
        hot = n.math("MINIMUM", n.math("ADD", tip, n.math("MULTIPLY", band, 0.4)), 1.0)
        col = _mix(n, sb, _mix(n, hot, _lin("#FFA43C"), _lin("#FFB848")), _lin(CRACK_SUN_COL))
        crack_col = _scalec(n, col, crack)
        return _addc(n, sunband, crack_col), crack

    def _bronze(self):
        mat = bpy.data.materials.new("M_Bronze")
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        geo = n.new("ShaderNodeNewGeometry")
        pos, nrm = geo.outputs["Position"], geo.outputs["Normal"]
        px, py, pz = _sep(n, pos)
        _, _, nz = _sep(n, nrm)
        uv = _uv(n, "UVMap")
        dx, dy, _ = _sep(n, _uv(n, "VKData"))
        br = n.new("ShaderNodeTexBrick", props={"offset": 0.0})
        n.link(uv, br.inputs["Vector"])
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = 4.0
        br.inputs["Row Height"].default_value = 1.6
        br.inputs["Mortar Size"].default_value = 0.04
        br.inputs["Color1"].default_value = (0.85, 0.85, 0.85, 1)
        br.inputs["Color2"].default_value = (1.1, 1.1, 1.1, 1)
        streak_v = _comb(n, n.math("MULTIPLY", px, 0.6), n.math("MULTIPLY", py, 0.6), n.math("MULTIPLY", pz, 0.05))
        drip = _noise(n, streak_v, 1.0, 4.0, 0.6)
        blot = _noise(n, pos, 0.12, 5.0, 0.6)
        pat = n.math("ADD", n.math("MULTIPLY", blot, 0.6), n.math("MULTIPLY", drip, 0.5))
        pat = n.math("ADD", pat, n.math("MULTIPLY", _sm(n, 0.3, 0.9, nz), 0.25))
        pat = n.math("SUBTRACT", pat, n.math("MULTIPLY", dx, 0.35))    # worn edges stay bright
        pmask = _sm(n, 0.52, 0.66, pat)
        metal_col = _mulc(n, _lin("#8C6A3A"), br.outputs["Color"])
        col = _mix(n, pmask, metal_col, _lin("#3F7A6A"))
        col = _mix(n, n.math("MULTIPLY", br.outputs["Fac"], 0.7), col, (0.02, 0.015, 0.01, 1))
        n.link(col, bsdf.inputs["Base Color"])
        n.link(n.math("SUBTRACT", 1.0, n.math("MULTIPLY", pmask, 0.85)), bsdf.inputs["Metallic"])
        n.link(n.math("ADD", 0.36, n.math("MULTIPLY", pmask, 0.4)), bsdf.inputs["Roughness"])
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.4
        bump.inputs["Distance"].default_value = 0.05
        n.link(n.math("SUBTRACT", 1.0, br.outputs["Fac"]), bump.inputs["Height"])
        n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
        surf = bsdf.outputs["BSDF"]
        if self.s16:
            sun_e = n.math("RADIANS", _attr(n, "wc_sun_e"))
            h0 = _attr(n, "wc_terminator_h")
            slope = n.math("TANGENT", n.math("ADD", sun_e, math.radians(clock.SUN_R)))
            h = n.math("SUBTRACT", h0, n.math("MULTIPLY", n.math("SUBTRACT", px, 205.0), slope))
            band = _sm(n, n.math("SUBTRACT", h, 2.0), n.math("ADD", h, 2.0), pz)
            L = _comb(n, n.math("MULTIPLY", n.math("COSINE", sun_e), -1.0), 0.0, n.math("SINE", sun_e))
            ndl = n.math("MAXIMUM", _vmath(n, "DOT_PRODUCT", nrm, L), 0.0)
            k = n.math("MULTIPLY", n.math("MULTIPLY", ndl, band), CAP_GAIN * BRONZE_SB)
            em = n.new("ShaderNodeEmission")
            n.link(_scalec(n, _mulc(n, col, _lin("#F2B35B")), k), em.inputs["Color"])
            add = n.new("ShaderNodeAddShader")
            n.link(surf, add.inputs[0])
            n.link(em.outputs[0], add.inputs[1])
            surf = add.outputs[0]
        n.link(surf, out.inputs["Surface"])
        mat.diffuse_color = _lin("#8C6A3A")
        return mat

    def _seam(self):
        """Violet seam: lit where z > z_eff, z_eff = wc_seam_z - 98 m/s * max(0, wc_tw - T133)."""
        mat = bpy.data.materials.new("M_Seam")
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        geo = n.new("ShaderNodeNewGeometry")
        _, _, pz = _sep(n, geo.outputs["Position"])
        seam_z = _attr(n, "wc_seam_z")
        tw = _attr(n, "wc_tw")
        zeff = n.math("SUBTRACT", seam_z, n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", tw, T133), 0.0),
                                                 SEAM_DRUM_SPEED))
        dz = n.math("SUBTRACT", pz, zeff)
        on = _sm(n, -0.6, 0.6, dz)
        # integrator r3: clamp dz (wc_seam_z = 10000 before ignition gave exp(+1400) = inf and 0*inf = NaN)
        tip = n.math("MULTIPLY", on, n.math("EXPONENT", n.math("DIVIDE", n.math("MAXIMUM", dz, -20.0), -7.0)))
        pxs, pys, _ = _sep(n, geo.outputs["Position"])
        pul = n.math("ADD", 0.8, n.math("MULTIPLY", _attr(n, "wc_pulse_spire"), 0.4))
        flow = _comb(n, n.math("MULTIPLY", pxs, 0.08), n.math("MULTIPLY", pys, 0.08),
                     n.math("ADD", n.math("MULTIPLY", pz, 0.07), n.math("MULTIPLY", tw, 0.6)))
        vein = n.math("ADD", 0.45, n.math("MULTIPLY", _sm(n, 0.3, 0.7, _noise(n, flow, 1.0, 3.0, 0.6)), 0.9))
        pul = n.math("MULTIPLY", pul, vein)
        # r3: soft falloff across the groove (bright core line, dim edges) instead of a flat neon strip.
        # Every seam groove (rib outer/inner, buttress front, spire strip) is centred on a rib azimuth, so the
        # lateral offset from the nearest rib plane is the across-groove coordinate.
        ang = n.math("ARCTAN2", pys, n.math("SUBTRACT", pxs, CX))
        az = n.math("SUBTRACT", ang, math.radians(7.5))
        kk = n.math("FLOOR", n.math("ADD", n.math("DIVIDE", az, math.radians(15.0)), 0.5))
        dd = n.math("SUBTRACT", az, n.math("MULTIPLY", kk, math.radians(15.0)))
        r_xy = _vmath(n, "LENGTH", _comb(n, n.math("SUBTRACT", pxs, CX), n.math("SUBTRACT", pys, CY), 0.0))
        t = n.math("ABSOLUTE", n.math("MULTIPLY", r_xy, n.math("SINE", dd)))
        gw = 0.8 if self.lod == 0 else 1.5
        across = n.math("ADD", 0.22, n.math("MULTIPLY", _sm(n, gw * 1.05, gw * 0.15, t), 0.78))
        k = _val(n, "SeamGain", self.seam_gain).outputs[0]
        # r4: the descending front was the palest thing on the S01 ribs (#C7C1EF): tip 1.5 -> 0.9, less lavender
        strength = n.math("MULTIPLY", n.math("ADD", n.math("MULTIPLY", on, pul), n.math("MULTIPLY", tip, 0.9)), k)
        strength = n.math("MULTIPLY", strength, n.math("MULTIPLY", across, 0.5))
        col = _mix(n, n.math("MULTIPLY", n.math("MINIMUM", tip, 1.0), 0.45), _lin(SEAM_RGB), _lin("#A98BFF"))
        bsdf.inputs["Base Color"].default_value = _lin("#141019")
        bsdf.inputs["Roughness"].default_value = 0.6
        n.link(col, bsdf.inputs["Emission Color"])
        n.link(strength, bsdf.inputs["Emission Strength"])
        n.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat

    def _slit(self, name, strength):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        geo = n.new("ShaderNodeNewGeometry")
        _, _, pz = _sep(n, geo.outputs["Position"])
        uvx, uvy, _ = _sep(n, _uv(n, "UVMap"))
        seam_z = _attr(n, "wc_seam_z")
        tw = _attr(n, "wc_tw")
        zeff = n.math("SUBTRACT", seam_z, n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", tw, T133), 0.0),
                                                 SEAM_DRUM_SPEED))
        on = _sm(n, -1.0, 1.0, n.math("SUBTRACT", pz, zeff))
        # light falls off toward the top of each slit (interior glow from below); per-slit level from VKData.x
        grad = n.math("ADD", 0.45, n.math("MULTIPLY", n.math("SUBTRACT", 1.0, uvy), 0.9))
        rnd, _, _ = _sep(n, _uv(n, "VKData"))
        lvl = n.math("MULTIPLY", _sm(n, 0.10, 0.16, rnd), n.math("ADD", 0.35, n.math("MULTIPLY", rnd, 1.1)))
        grad = n.math("MULTIPLY", grad, lvl)
        em = n.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = _lin(SEAM_RGB)
        k = _val(n, "SlitGain", strength).outputs[0]
        n.link(n.math("MULTIPLY", n.math("MULTIPLY", on, grad), k), em.inputs["Strength"])
        dark = n.new("ShaderNodeBsdfDiffuse")
        dark.inputs["Color"].default_value = _lin("#0A080D")
        add = n.new("ShaderNodeAddShader")
        n.link(dark.outputs[0], add.inputs[0])
        n.link(em.outputs[0], add.inputs[1])
        n.link(add.outputs[0], out.inputs["Surface"])
        return mat

    def _soot(self):
        """Dark plume decal above each slit: alpha fades up and to the sides, broken by noise."""
        mat = bpy.data.materials.new("M_Soot")
        mat.use_nodes = True
        mat.surface_render_method = "BLENDED"
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        u, v, _ = _sep(n, _uv(n, "UVMap"))
        geo = n.new("ShaderNodeNewGeometry")
        side = n.math("SUBTRACT", 1.0, n.math("POWER", n.math("ABSOLUTE", n.math("SUBTRACT", n.math("MULTIPLY", u, 2.0), 1.0)), 2.0))
        nz_ = _noise(n, geo.outputs["Position"], 0.9, 3.0, 0.6)
        a = n.math("MULTIPLY", n.math("POWER", n.math("SUBTRACT", 1.0, v), 1.4), side)
        a = n.math("MULTIPLY", a, _sm(n, 0.25, 0.65, nz_))
        a = n.math("MULTIPLY", a, 0.8, clamp_=True)
        bsdf.inputs["Base Color"].default_value = _lin("#0B090E")
        bsdf.inputs["Roughness"].default_value = 1.0
        bsdf.inputs["Specular IOR Level"].default_value = 0.0     # soot is matte: no sheen of the low sun
        tr = n.new("ShaderNodeBsdfTransparent")
        mix = n.new("ShaderNodeMixShader")
        n.link(a, mix.inputs[0])
        n.link(tr.outputs[0], mix.inputs[1])
        n.link(bsdf.outputs["BSDF"], mix.inputs[2])
        n.link(mix.outputs[0], out.inputs["Surface"])
        return mat

    def _deck(self):
        """Bridge deck: salt-stone slabs; joints glow 0.6*fire_share*pulse (like the plaza) + S09 stream."""
        mat = bpy.data.materials.new("M_BridgeDeck")
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        geo = n.new("ShaderNodeNewGeometry")
        pos = geo.outputs["Position"]
        px, py, pz = _sep(n, pos)
        br = n.new("ShaderNodeTexBrick", props={"offset": 0.5})
        n.link(_comb(n, px, py, 0.0), br.inputs["Vector"])
        br.inputs["Scale"].default_value = 1.0
        br.inputs["Brick Width"].default_value = 1.2
        br.inputs["Row Height"].default_value = 2.4
        br.inputs["Mortar Size"].default_value = 0.035
        br.inputs["Color1"].default_value = (0.82, 0.8, 0.78, 1)
        br.inputs["Color2"].default_value = (1.05, 1.03, 1.0, 1)
        joint = br.outputs["Fac"]
        nn = _noise(n, pos, 0.4, 4.0, 0.6)
        base = _mulc(n, _lin("#B9B2A6"), br.outputs["Color"])
        base = _scalec(n, base, n.math("ADD", 0.8, n.math("MULTIPLY", nn, 0.4)))
        base = _mix(n, n.math("MULTIPLY", joint, 0.8), base, _lin("#2A2238"))
        n.link(base, bsdf.inputs["Base Color"])
        bsdf.inputs["Roughness"].default_value = 0.82
        glow = n.math("MULTIPLY", n.math("MULTIPLY", _attr(n, "wc_fire_share"), _attr(n, "wc_pulse")), 0.6)
        front = _val(n, "StreamX", -1000.0).outputs[0]       # keyed in S09: stream head x
        sg = _val(n, "StreamGain", 0.0).outputs[0]
        behind = n.math("MULTIPLY", _sm(n, n.math("SUBTRACT", front, 1.0), n.math("ADD", front, 1.5), px),
                        _sm(n, n.math("ADD", front, 45.0), n.math("ADD", front, 8.0), px))
        glow = n.math("ADD", glow, n.math("MULTIPLY", behind, sg))
        bsdf.inputs["Emission Color"].default_value = _lin("#5B3A9E")
        n.link(n.math("MULTIPLY", glow, joint), bsdf.inputs["Emission Strength"])
        bump = n.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.3
        bump.inputs["Distance"].default_value = 0.02
        n.link(n.math("SUBTRACT", 1.0, joint), bump.inputs["Height"])
        n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
        n.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
        mat.diffuse_color = _lin("#B9B2A6")
        return mat

    def _sentry(self):
        mat = bpy.data.materials.new("M_Sentry")
        mat.use_nodes = True
        n = core.Nodes(mat.node_tree, clear=True)
        out = n.new("ShaderNodeOutputMaterial")
        bsdf = n.new("ShaderNodeBsdfPrincipled")
        geo = n.new("ShaderNodeNewGeometry")
        vor = _voronoi(n, geo.outputs["Position"], 2.2, "DISTANCE_TO_EDGE")
        crack = _sm(n, 0.05, 0.0, vor.outputs["Distance"])
        bsdf.inputs["Base Color"].default_value = _lin("#1E1C22")
        bsdf.inputs["Roughness"].default_value = 0.8
        bsdf.inputs["Emission Color"].default_value = _lin(SEAM_RGB)
        n.link(n.math("MULTIPLY", crack, 1.2), bsdf.inputs["Emission Strength"])
        n.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
        return mat


def flame_material(name, speed, cool="#2E1670", mid="#8A5CFF", hot="#E6D6FF", gain=30.0):
    """Additive emission card. A flame field (narrowing teardrop minus height, plus two octaves of noise
    scrolling up at `speed` m/s in FlameUV metres) is thresholded into licking tongues with crisp-ish
    edges; heat peaks low and central. Colour: deep violet edges -> #7A4BD1 body -> pale lavender core."""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    u, v, _ = _sep(n, _uv(n, "UVMap"))
    fx, fy, _ = _sep(n, _uv(n, "FlameUV"))
    seed, _, _ = _sep(n, _uv(n, "VKData"))
    tw = _attr(n, "wc_tw")
    scroll = n.math("SUBTRACT", fy, n.math("MULTIPLY", tw, speed))
    scroll2 = n.math("SUBTRACT", fy, n.math("MULTIPLY", tw, speed * 1.45))
    boil = n.math("MULTIPLY", tw, 0.7)            # 4D noise W: the pattern evolves, not only scrolls
    n1 = _nr(n, _noise4(n, _comb(n, n.math("DIVIDE", fx, 4.0), n.math("DIVIDE", scroll, 6.0), n.math("MULTIPLY", seed, 7.3)),
                        boil, 4.0, 0.58, 0.25))
    n2 = _nr(n, _noise4(n, _comb(n, n.math("DIVIDE", fx, 1.1), n.math("DIVIDE", scroll2, 1.7),
                                 n.math("ADD", n.math("MULTIPLY", seed, 3.1), 5.0)), n.math("MULTIPLY", boil, 1.7), 3.0, 0.6))
    hw = n.math("MAXIMUM", n.math("MULTIPLY", 0.5, n.math("SUBTRACT", 1.0, n.math("POWER", v, 1.25))), 0.015)
    prof = n.math("SUBTRACT", 1.0, n.math("DIVIDE", n.math("ABSOLUTE", n.math("SUBTRACT", u, 0.5)), hw))
    field = n.math("SUBTRACT", prof, n.math("MULTIPLY", v, 0.62))
    field = n.math("ADD", field, n.math("MULTIPLY", n1, 0.5))
    field = n.math("ADD", field, n.math("MULTIPLY", n2, 0.26))
    field = n.math("MULTIPLY", field, _sm(n, 0.0, 0.04, v))
    alpha = _sm(n, 0.0, 0.07, field)
    heat = n.math("MULTIPLY", _sm(n, 0.25, 0.95, field), n.math("POWER", n.math("SUBTRACT", 1.0, v), 1.2), clamp_=True)
    # r3: #8A5CFF / #9B6BFF body, only the top ~8% of the heat goes to the small #E6D6FF core
    ramp = n.ramp([(0.0, _lin(cool)), (0.35, _lin(mid)), (0.78, _lin("#9B6BFF")), (0.92, _lin("#A98BFF")),
                   (1.0, _lin(hot))], fac=heat)
    level = _val(n, "Level", 1.0).outputs[0]
    # body stays a saturated violet (AgX whitens bright violet), only the hottest core goes pale
    strength = n.math("MULTIPLY", n.math("MULTIPLY", alpha, n.math("ADD", 0.35, n.math("MULTIPLY", n.math("POWER", heat, 4.0), 1.5))),
                      n.math("MULTIPLY", level, gain))
    em = n.new("ShaderNodeEmission")
    n.link(ramp.outputs["Color"], em.inputs["Color"])
    n.link(strength, em.inputs["Strength"])
    tr = n.new("ShaderNodeBsdfTransparent")
    add = n.new("ShaderNodeAddShader")
    n.link(tr.outputs[0], add.inputs[0])
    n.link(em.outputs[0], add.inputs[1])
    n.link(add.outputs[0], out.inputs["Surface"])
    return mat


# ====================================================================== camera visibility
def _cam_pose(shot, f):
    lf = f - shot.f0
    if shot.orbit:
        o = shot.orbit
        t = lf / max(1, shot.n - 1)
        th = math.radians(o["th0"] + (o["th1"] - o["th0"]) * t)
        c = Vector(o["center"])
        loc = Vector((c.x + o["radius"] * math.cos(th), c.y + o["radius"] * math.sin(th), o["z"]))
        tgt = Vector(o["target"])
    else:
        keys = shot.keys
        loc, tgt = Vector(keys[-1][1]), keys[-1][2]
        if lf <= keys[0][0]:
            loc, tgt = Vector(keys[0][1]), keys[0][2]
        for (fa, la, ta), (fb, lb, tb) in zip(keys, keys[1:]):
            if fa <= lf <= fb:
                t = (lf - fa) / max(1, fb - fa)
                if shot.interp == "smooth":
                    t = t * t * (3 - 2 * t)
                loc = Vector(la).lerp(Vector(lb), t)
                tgt = None if ta is None else Vector(ta).lerp(Vector(tb), t)
                break
        tgt = Vector(tgt) if tgt is not None else loc + Vector((1, 0, 0))
    rot = Euler((0, 0, 0)) if shot.topdown else (tgt - loc).to_track_quat("-Z", "Y").to_euler("XYZ")
    return loc, rot


def _visibility(shot, pts, margin=0.12):
    """(visible, min distance of in-frame points) over the shot (sampled every 6 frames)."""
    pts = np.asarray(pts, float).reshape(-1, 3)
    tx = 18.0 / shot.lens * (1 + margin)
    ty = 18.0 * 804 / 1920 / shot.lens * (1 + margin)
    vis, dmin = False, 1e9
    frames = list(range(shot.f0, shot.f1 + 1, 6)) + [shot.f1]
    for f in frames:
        loc, rot = _cam_pose(shot, f)
        R = np.array(rot.to_matrix())
        d = (pts - np.array(loc)) @ R            # camera-space (x right, y up, -z forward)
        z = -d[:, 2]
        ok = (z > 0.5) & (np.abs(d[:, 0]) < tx * z) & (np.abs(d[:, 1]) < ty * z)
        if ok.any():
            vis = True
            dmin = min(dmin, float(np.linalg.norm(pts[ok] - np.array(loc), axis=1).min()))
    return vis, dmin


def _plan(shot):
    zs = np.array([2.0, 35.0, 68.0])
    ph = np.radians(np.arange(0, 360, 6))
    drum = np.concatenate([cyl(rw(z) + 6, ph, z) for z in zs])
    gate = np.array([[215.0, y, z] for y in (-14, 0, 14) for z in (0, 20, 42)])
    shell = []
    for a in RIB_AZ:
        for s in np.linspace(0, RIB_LEN, 12):
            r, z, _, _ = rib_at_s(s)
            shell.append(cyl(r, a, z))
    shell = np.array(shell)
    top = np.array([[CX + dx, CY + dy, z] for z in (350, 380, 400, 420, 440) for dx, dy in ((0, 0), (14, 0), (-14, 0), (0, 14), (0, -14))])
    core_ = np.array([[CX + r * math.cos(math.radians(t)), CY + r * math.sin(math.radians(t)), z]
                      for t, r, H, R in NEEDLES for z in (H * 0.3, H * 0.7, H)])
    bridge = np.array([[x, y, z] for x in (65, 100, 135) for y in (-9, 9) for z in (-30, 0, 1.2)])
    plan = {}
    for k, p in (("drum", drum), ("gate", gate), ("shell", shell), ("top", top), ("core", core_), ("bridge", bridge)):
        plan[k] = _visibility(shot, p)
    return plan


# ====================================================================== geometry: drum
def build_drum(mb, lod):
    """Drum shell (closed annulus) - the gate is cut later by a boolean."""
    z_sc0, z_sc1 = 36.4, 38.0
    P = [
        (rw(-4) + 1.8, -4.0, 0), (rw(4.0) + 1.8, 4.0, 1), (rw(5.6), 5.6, 0),
        (rw(z_sc0), z_sc0, 1), (rw(z_sc0) + 0.8, z_sc0 + 0.3, 0), (rw(z_sc1 - 0.5) + 0.8, z_sc1 - 0.5, 1),
        (rw(z_sc1), z_sc1, 0),
        (rw(63.8), 63.8, 1), (rw(63.8) + 1.0, 64.2, 0), (rw(65.2) + 1.0, 65.2, 1), (rw(65.6) + 2.2, 65.6, 0),
        (rw(70.0) + 2.2, 70.0, 1), (rw(70.0) + 1.5, 70.7, 0), (R_IN + 1.0, 70.7, 1), (R_IN, 70.0, 0),
        (R_IN, 0.5, 0), (R_IN, -4.0, 0),
    ]
    prof = [(float(r), z) for r, z, _ in P]
    edge = [float(e) for _, _, e in P]
    K = 360 if lod == 0 else 200
    lathe(mb, prof, K, closed_prof=True, edge=edge)
    # courtyard floor
    K2 = 96
    ph = np.linspace(0, 2 * math.pi, K2, endpoint=False)
    ring = cyl(R_IN + 0.5, ph, 0.5)
    c = mb.v(np.concatenate([[[CX, CY, 0.5]], ring]))
    tris = np.stack([np.full(K2, c), c + 1 + np.arange(K2), c + 1 + (np.arange(K2) + 1) % K2], 1)
    uv = np.stack([np.zeros((K2, 2)), ring[:, :2] - [CX, CY], np.roll(ring[:, :2], -1, 0) - [CX, CY]], 1)
    mb.f(tris, uv, 0, 0.0, 0.3)


def gate_outline():
    """Hex arch outline in (y, z), CCW seen from the west (outside)."""
    return np.array([(12.0, 0.15), (12.0, 27.0), (5.0, 40.0), (-5.0, 40.0), (-12.0, 27.0), (-12.0, 0.15)])


def cut_gate(drum, col):
    """Boolean the hex gate tunnel through the drum wall (X 200..244)."""
    cb = MB()
    o = gate_outline()
    rings = [np.stack([np.full(len(o), x), o[:, 0], o[:, 1]], -1) for x in (198.0, 246.0)]
    # outline is CCW about +X?  loft orientation fixed by caps; flip so normals point out of the prism
    loft(cb, rings, cap0=True, cap1=True, flip=False)
    cutter = cb.build("VK_GateCutter", col, [drum.data.materials[0], drum.data.materials[1]])
    cme = cutter.data
    cme.update()
    # make sure the prism normals face outward (centroid test)
    c = np.array([222.0, 0.0, 20.0])
    p0 = cme.polygons[0]
    if np.dot(np.array(p0.normal), np.array(p0.center) - c) < 0:
        cme.flip_normals()
    mod = drum.modifiers.new("gate", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.solver = "EXACT"
    mod.object = cutter
    if hasattr(mod, "material_mode"):
        mod.material_mode = "INDEX"
    dg = bpy.context.evaluated_depsgraph_get()
    ev = drum.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev, preserve_all_data_layers=True, depsgraph=dg)
    old = drum.data
    drum.modifiers.remove(mod)
    drum.data = me
    me.materials.clear()
    for m in old.materials:
        me.materials.append(m)
    bpy.data.meshes.remove(old)
    bpy.data.objects.remove(cutter)
    bpy.data.meshes.remove(cme)


def build_gate_frame(mb):
    """Two stepped hex frames proud of the wall + the gate seam strip (mat 2) around the arch."""
    o = gate_outline()[::-1]           # from bottom-left over the top to bottom-right (y,z)
    o = np.array([(-12.0, 0.0), (-12.0, 27.0), (-5.0, 40.0), (5.0, 40.0), (12.0, 27.0), (12.0, 0.0)])

    def wall_x(z):
        return CX - rw(z)

    def to3(p2, h):
        y, z = p2[:, 0], p2[:, 1]
        return np.stack([wall_x(z) - h, y, z], -1)

    for d0, d1, depth, mat in ((0.0, 3.2, 2.4, 0), (3.2, 5.0, 1.2, 0)):
        a = poly_offset(o, -d0, closed=False) if d0 else o.copy()
        b = poly_offset(o, -d1, closed=False)
        a[:, 1] = np.maximum(a[:, 1], 0.0)
        b[:, 1] = np.maximum(b[:, 1], 0.0)
        fa, fb, ba, bb = to3(a, depth), to3(b, depth), to3(a, -0.5), to3(b, -0.5)
        # front face strip, outer side, inner side (reveal)
        loft(mb, [fa, fb], u=np.cumsum(np.r_[0, np.linalg.norm(np.diff(a, axis=0), axis=1)]), v=[0, d1 - d0],
             closed=False, edge=np.full(5, 0.0), mat=np.full(5, mat))
        loft(mb, [fb, bb], closed=False, v=[0, depth], edge=np.full(5, 1.0 if d0 == 0 else 0.0))
        loft(mb, [ba, fa], closed=False, v=[0, depth])
        # bottom caps of the two legs
        for k in (0, -1):
            q = np.array([fa[k], fb[k], bb[k], ba[k]])
            s = mb.v(q)
            mb.f(np.arange(4)[None] + s if k == -1 else (np.arange(4)[::-1] + s)[None])
    # seam strip between the frames (sits in the step, mat 2 = gate seam)
    a = poly_offset(o, -3.25, closed=False)
    b = poly_offset(o, -4.0, closed=False)
    a[:, 1] = np.maximum(a[:, 1], 0.0)
    b[:, 1] = np.maximum(b[:, 1], 0.0)
    loft(mb, [to3(a, 1.25), to3(b, 1.25)], closed=False, mat=np.full(5, 2), v=[0, 0.75])


def buttress_rings(phi, lod):
    """Horizontal sections (z levels) of one buttress, with the seam channel in the outer face."""
    lv = [(-4.0, 12.0, 7.0), (33.0, 12.0, 7.0), (35.6, 9.6, 6.6), (58.5, 9.6, 6.6), (60.3, 11.2, 7.6),
          (62.4, 13.6, 8.2), (70.4, 13.6, 8.2)]
    er = np.array([math.cos(phi), math.sin(phi), 0.0])
    et = np.array([-math.sin(phi), math.cos(phi), 0.0])
    rings, us = [], []
    for z, proj, hw in lv:
        rin = float(rw(z)) - 2.5
        rout = float(rw(z)) + proj
        c = 0.7
        g, k = (0.65 if lod == 0 else 1.4), 0.55
        sec = [(-hw, rin), (-hw, rout - c), (-hw + c, rout), (-g, rout), (-g, rout - k), (g, rout - k), (g, rout),
               (hw - c, rout), (hw, rout - c), (hw, rin)]
        pts = [np.array([CX, CY, z]) + r * er + t * et for t, r in sec]
        rings.append(np.array(pts))
    zs = np.array([z for z, _, _ in lv])
    mat = [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    edge = [0, 1, 0, 1, 0, 1, 0, 1, 0, 0]
    return np.array(rings), zs, mat, edge


def build_buttresses(mb, lod):
    for i in range(24):
        phi = math.radians(7.5 + 15.0 * i)
        rings, zs, mat, edge = buttress_rings(phi, lod)
        loft(mb, rings, v=zs, mat=mat, edge=edge, cap1=True, flip=False)


def build_slits(mb_slit, mb_frame, lod, mb_soot=None):
    """BIBLE scale anchor: 0.6 x 2 m window slits in 6 rows (z 12..62), one every 8 m of arc (~840).
    Where a slit would fall on a buttress it is set into the buttress front instead (beside the seam
    groove), so the rows run unbroken around the drum; the gate opening is skipped."""
    rows = (12.0, 22.0, 32.0, 42.0, 52.0, 62.0)
    but = np.radians(7.5 + 15.0 * np.arange(24))
    quad_uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    rng = core.rng("slits" + VERSION)
    n = 0
    for ri, z in enumerate(rows):
        r = float(rw(z))
        dphi = 8.0 / r
        phis = np.arange(0, 2 * math.pi - 0.5 * dphi, dphi) + (0.5 * dphi if ri % 2 else 0.0)
        proj, hw = (12.0, 7.0) if z < 33.0 else (9.6, 6.6)
        for phi in phis:
            if abs(((phi - math.pi) + math.pi) % (2 * math.pi) - math.pi) * r < 17.5 and z < 46:
                continue                                   # gate opening and its frame
            dd = (phi - but + math.pi) % (2 * math.pi) - math.pi
            i = int(np.argmin(np.abs(dd)))
            t = float(dd[i]) * r
            if abs(t) < hw + 0.9:                          # on a buttress: use its front face
                if z > 58.0:
                    continue                               # the buttress heads flare there
                t = math.copysign(min(max(abs(t), 1.9), hw - 1.4), t if t != 0 else 1.0)
                pb = float(but[i])
                er = np.array([math.cos(pb), math.sin(pb), 0.0])
                et = np.array([-math.sin(pb), math.cos(pb), 0.0])
                base = np.array([CX, CY, z]) + (r + proj) * er + t * et
            else:
                er = np.array([math.cos(phi), math.sin(phi), 0.0])
                et = np.array([-math.sin(phi), math.cos(phi), 0.0])
                base = np.array([CX, CY, z]) + r * er
            up = -TAN8 * er + np.array([0.0, 0.0, 1.0])
            up /= np.linalg.norm(up)
            nrm = np.cross(et, up)
            rnd = rng.random()
            for (w, h, off, target) in ((1.1, 2.6, 0.03, mb_frame), (0.6, 2.0, 0.06, mb_slit)):
                c = base + nrm * off
                q = np.array([c - et * w / 2 - up * h / 2, c + et * w / 2 - up * h / 2,
                              c + et * w / 2 + up * h / 2, c - et * w / 2 + up * h / 2])
                s_ = target.v(q)
                target.f(np.arange(4)[None] + s_, uv=quad_uv, edge=rnd)
            if mb_soot is not None and rnd > 0.12:
                # soot plume above the slit (the violet fire inside has stained the stone)
                hs = 4.0 + 6.0 * rng.random()
                c = base + nrm * 0.045 + up * 1.3
                w0, w1 = 1.3, 2.2 + 1.2 * rng.random()
                q = np.array([c - et * w0 / 2, c + et * w0 / 2, c + et * w1 / 2 + up * hs, c - et * w1 / 2 + up * hs])
                s_ = mb_soot.v(q)
                mb_soot.f(np.arange(4)[None] + s_, uv=quad_uv, edge=rnd)
            n += 1
    return n


# ====================================================================== geometry: ribs, bands
def rib_stations(lod, notch=True):
    """(arc length, section scale) stations. r3: a V notch at every voussoir joint (every VOUSSOIR m: the
    section shrinks so the outer face steps in ~0.3 m over +-0.15 m), so the rib reads as wedge stones.
    Far shots (notch=False) skip them: below ~2.5 px/m the sun-facing notch facets bead the ribs."""
    step = 2.5 if lod == 0 else 5.0
    st = {round(float(x), 3): 1.0 for x in np.arange(0.0, RIB_LEN, step)}
    st[round(RIB_LEN, 3)] = 1.0
    for sj in (np.arange(VOUSSOIR, RIB_LEN - 2.0, VOUSSOIR) if notch else []):
        for k in list(st):
            if abs(k - sj) < 0.6:
                del st[k]
        _, d = rib_size(sj)
        st[round(sj - 0.15, 3)] = 1.0
        st[round(sj, 3)] = 1.0 - 0.6 / float(d)
        st[round(sj + 0.15, 3)] = 1.0
    return sorted(st.items())


def rib_profile(w, d, lod):
    """Stepped rib section (x across, y along the outward normal; 0 = outer face, -d = inner face).
    Narrow outer face with the seam groove (mat 1), a step ledge on each side (a shadow line that reads
    as masonry, not a tube), full-width body, and a narrow inner seam groove facing the core."""
    w1 = 0.72 * w
    st = 0.26 * d
    c1 = min(0.9, 0.14 * min(w1, d))
    c = min(1.2, 0.12 * min(w, d))
    g = min(0.8 if lod == 0 else 1.7, 0.3 * w1)
    kk = 0.22
    g2 = min(0.45, 0.08 * w)
    pts = [(-w1 / 2, -c1), (-w1 / 2 + c1, 0.0), (-g, 0.0), (-g, -kk), (g, -kk), (g, 0.0), (w1 / 2 - c1, 0.0),
           (w1 / 2, -c1), (w1 / 2, -st), (w / 2, -st), (w / 2, -d + c), (w / 2 - c, -d),
           (g2, -d), (g2, -d + kk), (-g2, -d + kk), (-g2, -d),
           (-w / 2 + c, -d), (-w / 2, -d + c), (-w / 2, -st), (-w1 / 2, -st)]
    mat = [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    edge = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    return np.array(pts), mat, edge


def build_rib(mb, phi, lod, stations):
    er = np.array([math.cos(phi), math.sin(phi), 0.0])
    et = np.array([-math.sin(phi), math.cos(phi), 0.0])
    rings, vs, us = [], [], []
    for s, k in stations:
        r, z, tr, tz = (float(x) for x in rib_at_s(s))
        nr, nz = tz, -tr                      # outward normal in the meridian plane
        w, d = (float(x) for x in rib_size(s))
        prof, mat, edge = rib_profile(w, d, lod)
        if k != 1.0:
            cy_ = -d / 2
            prof = np.stack([prof[:, 0] * k, cy_ + (prof[:, 1] - cy_) * k], -1)
        pts = [np.array([CX, CY, 0.0]) + (r + y * nr) * er + x * et + np.array([0, 0, z + y * nz]) for x, y in prof]
        rings.append(np.array(pts))
        vs.append(s * (2.0 / 3.2))
    per = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([rings[0], rings[0][:1]]), axis=0), axis=1))])
    loft(mb, np.array(rings), u=per * 0.11, v=np.array(vs), mat=mat, edge=edge, cap0=True, cap1=True, flip=False)


def band_profile(zc):
    z0, z1 = zc - 1.5, zc + 1.5
    ra, rb = rib_r_at_z(z0), rib_r_at_z(z1)
    rin = min(ra, rb) - 1.2
    rout = max(ra, rb) + 2.8
    c = 0.35
    return [(rin, z0), (rout - c, z0), (rout, z0 + c), (rout, z1 - c), (rout - c, z1), (rin, z1)], rin, rout


def build_bands(mb, lod):
    out = {}
    for zc in BANDS:
        prof, rin, rout = band_profile(zc)
        K = 288 if lod == 0 else 160
        lathe(mb, prof, K, uref=rout, closed_prof=True, edge=[0, 1, 0, 1, 0, 0])
        out[zc] = (rin, rout, zc + 1.5)
    return out


# ====================================================================== needles, sky bridges, top
def needle_rings(H, R):
    """Hex needle: two string courses, then (r3) no gallery and no pyramid cap but one long taper to a point,
    (0.70H, 0.80) -> (0.92H, 0.20) -> (H, 0), so the seven towers read as needles, not storybook turrets."""
    lv = [(0.5, 1.12), (4.0, 1.12), (5.5, 1.0),
          (0.30 * H, 0.95), (0.30 * H + 0.2, 1.03), (0.30 * H + 2.2, 1.03), (0.30 * H + 2.6, 0.93),
          (0.60 * H, 0.86), (0.60 * H + 0.2, 0.95), (0.60 * H + 2.6, 0.95), (0.60 * H + 3.0, 0.85),
          (0.70 * H, 0.80), (0.92 * H, 0.20), (H, 0.0)]
    return lv


NEEDLE_RING = 0.75          # open 6-bar hex ring (a small lantern cage) at this fraction of the height


def build_needle_rings(mb_bronze, mb_seam):
    """r3 (optional in the review): an open hex ring of 6 bronze bars standing off each needle at 0.75H,
    with a violet seam band on the needle behind it - the lantern cage motif, small."""
    for th, rr, H, R in NEEDLES:
        cx = CX + rr * math.cos(math.radians(th))
        cy = CY + rr * math.sin(math.radians(th))
        lv = needle_rings(H, R)
        zs = [z for z, _ in lv]
        ks = [k for _, k in lv]
        zc = NEEDLE_RING * H
        ph = math.radians(30.0) + np.arange(6) * math.pi / 3
        # seam band: a hex strip just proud of the faces, 0.6% of H tall (1-1.6 m)
        hb = max(0.9, 0.006 * H)
        rings = []
        for z in (zc - hb, zc + hb):
            k = float(np.interp(z, zs, ks)) * R + 0.12
            rings.append(np.stack([cx + k * np.cos(ph), cy + k * np.sin(ph), np.full(6, z)], -1))
        loft(mb_seam, rings, v=[zc - hb, zc + hb], shell=0.35)
        # six bars on the face centres (between the needle's hex corners), joined by a thin top hoop
        rb = float(np.interp(zc, zs, ks)) * R * math.cos(math.pi / 6) + 1.6 + 0.04 * R
        z0, z1 = zc - 0.035 * H, zc + 0.03 * H
        w = max(0.5, 0.045 * R)
        pa = ph + math.pi / 6
        for a in pa:
            p = np.array([cx + rb * math.cos(a), cy + rb * math.sin(a)])
            bone_box(mb_bronze, (p[0], p[1], z0), (p[0], p[1], z1), w, w * 0.8, shell=0.35)
        for z in (z0 + 0.2, z1 - 0.2):
            hoop = np.stack([cx + rb * np.cos(pa), cy + rb * np.sin(pa)], -1)
            for j in range(6):
                a_, b_ = hoop[j], hoop[(j + 1) % 6]
                bone_box(mb_bronze, (a_[0], a_[1], z), (b_[0], b_[1], z), w * 0.55, w * 0.55, shell=0.35)


def build_needles(mb, mb_slit, lod):
    nsl = 0
    for i, (th, rr, H, R) in enumerate(NEEDLES):
        cx = CX + rr * math.cos(math.radians(th))
        cy = CY + rr * math.sin(math.radians(th))
        lv = needle_rings(H, R)
        ph = math.radians(30.0) + np.arange(6) * math.pi / 3
        rings = [np.stack([cx + R * k * np.cos(ph), cy + R * k * np.sin(ph), np.full(6, z)], -1) for z, k in lv]
        rings[-1] = rings[-1] * 0 + np.array([cx, cy, H])
        zs = np.array([z for z, _ in lv])
        loft(mb, rings, v=zs, edge=np.zeros(6), shell=0.35, flip=False)
        # slits: two per face, every 12 m up to the start of the taper
        zz = list(np.arange(16.0, 0.67 * H, 12.0))
        for z in zz:
            kz = np.interp(z, zs, [k for _, k in lv])
            tall = False
            for f in range(6):
                a0, a1 = ph[f], ph[(f + 1) % 6]
                p0 = np.array([cx + R * kz * math.cos(a0), cy + R * kz * math.sin(a0)])
                p1 = np.array([cx + R * kz * math.cos(a1), cy + R * kz * math.sin(a1)])
                e = (p1 - p0) / np.linalg.norm(p1 - p0)
                nn = np.array([e[1], -e[0]])
                if np.dot(nn, (p0 + p1) / 2 - [cx, cy]) < 0:
                    nn = -nn
                for t in ((0.33, 0.67) if not tall else (0.25, 0.5, 0.75)):
                    c2 = p0 + (p1 - p0) * t + nn * 0.06
                    w, h = (0.6, 2.0) if not tall else (0.8, 4.5)
                    q = np.array([[c2[0] - e[0] * w / 2, c2[1] - e[1] * w / 2, z - h / 2],
                                  [c2[0] + e[0] * w / 2, c2[1] + e[1] * w / 2, z - h / 2],
                                  [c2[0] + e[0] * w / 2, c2[1] + e[1] * w / 2, z + h / 2],
                                  [c2[0] - e[0] * w / 2, c2[1] - e[1] * w / 2, z + h / 2]])
                    s = mb_slit.v(q)
                    mb_slit.f(np.arange(4)[None] + s, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float))
                    nsl += 1
    return nsl


def build_skybridges(mb):
    for a, b, zc in SKYBRIDGES:
        ta, ra, Ha, Ra = NEEDLES[a]
        tb, rb, Hb, Rb = NEEDLES[b]
        zc = min(zc, 0.64 * min(Ha, Hb))        # r3: land below both needles' tapers (0.70H)
        pa = np.array([CX + ra * math.cos(math.radians(ta)), CY + ra * math.sin(math.radians(ta))])
        pb = np.array([CX + rb * math.cos(math.radians(tb)), CY + rb * math.sin(math.radians(tb))])
        d = pb - pa
        L = np.linalg.norm(d)
        e = d / L
        nrm = np.array([-e[1], e[0]])
        rings, vs = [], []
        N = 24
        for k in range(N + 1):
            t = k / N
            p = pa + d * t
            belly = 1.5 + 5.0 * (2 * t - 1) ** 2          # arched underside: deep at the ends
            z_top, z_bot = zc + 1.5, zc - belly
            sec = [(-3.0, z_bot), (3.0, z_bot), (3.0, z_top), (2.6, z_top + 0.9), (-2.6, z_top + 0.9), (-3.0, z_top)]
            rings.append(np.array([[p[0] + nrm[0] * w, p[1] + nrm[1] * w, z] for w, z in sec]))
            vs.append(L * t)
        loft(mb, rings, v=np.array(vs), edge=[0, 0, 1, 0, 1, 0], shell=0.35, flip=False)


def octagon(apothem, z, phase=math.radians(22.5)):
    rc = apothem / math.cos(math.pi / 8)
    ph = phase + np.arange(8) * math.pi / 4 - math.pi / 8
    return np.stack([CX + rc * np.cos(ph), CY + rc * np.sin(ph), np.full(8, z)], -1)


def build_top(mb_stone, mb_bronze, mb_seam):
    # collar where the ribs meet the spire
    lathe(mb_stone, [(20.0, 338.0), (28.5, 341.0), (28.5, 349.0), (26.0, 352.5), (20.0, 352.5)], 48,
          closed_prof=True, edge=[1, 0, 1, 0, 0])
    # octagonal spire z 350 -> 380, apothem 24 -> 12 (faces centred on 22.5 + 45k so 3 rib azimuths fall on each)
    lv = [(350.0, 24.0), (366.0, 18.0), (366.6, 18.8), (368.2, 18.8), (368.8, 17.4), (380.0, 12.0)]
    rings = [octagon(a, z) for z, a in lv]
    loft(mb_stone, rings, v=[z for z, _ in lv], edge=[0] * 8, cap0=True, cap1=True)
    # keystone boss hanging under the crown where the 24 ribs meet (stepped, not a flat lit disc)
    lathe(mb_stone, [(0.01, 318.0), (6.0, 324.0), (6.5, 327.0), (13.0, 333.0), (14.0, 336.5), (21.0, 341.0),
                     (22.0, 345.0), (0.01, 345.0)], 24, closed_prof=False, edge=[0, 1, 0, 1, 0, 1, 0])
    # seam strips down the spire on the rib azimuths: cage bottom (r14, z380) -> rib top (r24, z350)
    for a in RIB_AZ:
        rel = (a - math.radians(22.5) + math.pi / 8) % (math.pi / 4) - math.pi / 8
        zs = np.linspace(350.0, 380.0, 9)
        ap = np.interp(zs, [z for z, _ in lv], [ap for _, ap in lv])
        rs = ap / math.cos(rel) + 0.12
        et = np.array([-math.sin(a), math.cos(a), 0.0])
        cen = cyl(rs, a, zs)
        left, right = cen - et * 0.5, cen + et * 0.5
        loft(mb_seam, [left, right], closed=False, flip=True)
    # cage base plate, bars, top ring, spokes (bronze)
    hexa = lambda r, z, ph0=0.0: np.stack([CX + r * np.cos(ph0 + np.arange(6) * math.pi / 3),
                                           CY + r * np.sin(ph0 + np.arange(6) * math.pi / 3), np.full(6, z)], -1)
    loft(mb_bronze, [hexa(13.0, 379.5), hexa(16.5, 380.5), hexa(16.5, 382.5), hexa(14.5, 383.5)], cap0=True, cap1=True,
         edge=[1] * 6)
    for k in range(6):
        a = k * math.pi / 3
        er = np.array([math.cos(a), math.sin(a), 0.0])
        et = np.array([-math.sin(a), math.cos(a), 0.0])
        zs = np.linspace(383.0, 418.5, 14)
        rs = 14.0 + 2.0 * np.sin(math.pi * (zs - 383.0) / 35.5)
        rings = []
        for z, r in zip(zs, rs):
            c = np.array([CX, CY, z]) + r * er
            rings.append(np.array([c - 0.75 * er - 0.75 * et, c + 0.75 * er - 0.75 * et,
                                   c + 0.75 * er + 0.75 * et, c - 0.75 * er + 0.75 * et]))
        loft(mb_bronze, rings, v=zs, edge=[1, 0, 1, 0])
    lathe(mb_bronze, [(12.5, 418.0), (16.0, 418.0), (16.0, 420.5), (12.5, 420.5)], 6, phi0=0.0, closed_prof=True)
    # hexagonal lantern roof (a cap, not radial spokes: from below spokes read as a starburst)
    lathe(mb_bronze, [(16.8, 420.2), (16.8, 421.0), (3.6, 427.0), (2.2, 427.0), (2.2, 425.8), (12.6, 419.2)], 6,
          phi0=0.0, closed_prof=True, edge=[1, 0, 1, 0, 0, 1])
    # finial: needle through the cage to z 440, plus a knop where the spokes meet
    lathe(mb_bronze, [(0.01, 376.0), (1.5, 376.0), (1.5, 384.0), (1.0, 418.5), (2.6, 419.0), (2.6, 421.6),
                      (0.85, 422.2), (0.0, 440.0)], 8, closed_prof=False)


# ====================================================================== bridge
def build_bridge(mb_stone, mb_deck):
    x0, x1, hw = 65.0, 135.0, 9.0
    # deck paving (top) and slab sides
    q = np.array([[x0, -hw, 0.02], [x1 + 0.5, -hw, 0.02], [x1 + 0.5, hw, 0.02], [x0, hw, 0.02]])
    s = mb_deck.v(q)
    mb_deck.f(np.arange(4)[None] + s, uv=q[None, :, :2])
    # arch + spandrel body: loft along x of the cross-section (y, z_bottom .. -0.05)
    xs = np.linspace(x0 - 6.0, x1 + 6.0, 85)
    spring, crown = -30.0, -6.0
    half = 32.0
    Rr = (half ** 2 + (crown - spring) ** 2) / (2 * (crown - spring))
    zc = crown - Rr

    def intrados(x):
        dx = x - 100.0
        if abs(dx) >= half:
            return -70.0
        return zc + math.sqrt(max(0.0, Rr * Rr - dx * dx))

    rings = []
    for x in xs:
        zb = intrados(x)
        sec = [(-hw + 0.4, zb), (hw - 0.4, zb), (hw - 0.4, -1.6), (hw, -1.6), (hw, -0.02), (-hw, -0.02), (-hw, -1.6),
               (-hw + 0.4, -1.6)]
        rings.append(np.array([[x, y, z] for y, z in sec]))
    loft(mb_stone, rings, v=xs, edge=[0, 0, 0, 1, 0, 0, 1, 0], cap0=True, cap1=True, flip=False, shell=0.6)
    # arch ring (voussoirs) proud of the spandrels on both faces
    ang = np.linspace(-math.asin(half / Rr), math.asin(half / Rr), 33)
    for side in (-1, 1):
        rings = []
        for a in ang:
            xi, zi = 100.0 + Rr * math.sin(a), zc + Rr * math.cos(a)
            xo, zo = 100.0 + (Rr + 3.2) * math.sin(a), zc + (Rr + 3.2) * math.cos(a)
            y0, y1 = side * (hw - 0.4), side * (hw + 0.15)
            rings.append(np.array([[xi, y0, zi], [xi, y1, zi], [xo, y1, zo], [xo, y0, zo]]))
        loft(mb_stone, rings, v=np.degrees(ang) * Rr * 0.0175 * 0.53, edge=[0, 1, 0, 0], flip=(side < 0), shell=0.6)
    # abutments into the canyon walls
    for xa, xb in ((x0 - 8.0, x0 + 4.0), (x1 - 4.0, x1 + 8.0)):
        core.bm_box  # noqa (documentation: box below)
        z0, z1 = -75.0, -1.0
        box = np.array([[xa, -hw - 1.5, z0], [xb, -hw - 1.5, z0], [xb, hw + 1.5, z0], [xa, hw + 1.5, z0]])
        top = box.copy()
        top[:, 2] = z1
        loft(mb_stone, [box, top], v=[z0, z1], edge=[0, 0, 0, 0], cap1=True, shell=0.6)
    # parapets 1.2 m with coping, posts every 10 m
    for side in (-1, 1):
        yo, yi = side * hw, side * (hw - 0.6)
        rings = []
        for x in (x0 - 0.5, x1 + 0.5):
            rings.append(np.array([[x, yi, -0.02], [x, yi, 1.05], [x, yi - side * 0.15, 1.2], [x, yo + side * 0.15, 1.2],
                                   [x, yo, 1.05], [x, yo, -0.02]]))
        loft(mb_stone, rings, closed=False, edge=[0, 1, 0, 1, 0], cap0=False, flip=(side > 0), shell=0.6)
        for x in np.arange(x0, x1 + 0.1, 10.0):
            c = np.array([x, side * (hw - 0.3), 0.0])
            hexr = lambda r, z: np.stack([c[0] + r * np.cos(np.arange(6) * math.pi / 3),
                                          c[1] + r * np.sin(np.arange(6) * math.pi / 3), np.full(6, z)], -1)
            loft(mb_stone, [hexr(0.62, 0.0), hexr(0.62, 1.45), hexr(0.8, 1.6), hexr(0.8, 1.75), hexr(0.3, 2.05)],
                 v=[0, 1.45, 1.6, 1.75, 2.05], edge=[1] * 6, cap1=True, shell=0.6)


# ====================================================================== sentries, chains
def sentry_template():
    mb = MB()
    for s in (-1, 1):
        bone_box(mb, (0.0, s * 0.16, 0.9), (0.2, s * 0.17, 0.5), 0.22, 0.17)    # thigh
        bone_box(mb, (0.2, s * 0.17, 0.5), (0.02, s * 0.18, 0.04), 0.16, 0.12)  # shin
        bone_box(mb, (0.42, s * 0.27, 1.48), (0.5, s * 0.31, 0.98), 0.15, 0.12)  # upper arm
        bone_box(mb, (0.5, s * 0.31, 0.98), (0.55, s * 0.3, 0.55), 0.12, 0.1)  # forearm to mid-thigh
    bone_box(mb, (-0.05, 0.0, 0.88), (0.42, 0.0, 1.58), 0.46, 0.52)            # hunched torso
    bone_box(mb, (0.45, 0.0, 1.55), (0.68, 0.0, 1.6), 0.22, 0.2)               # low head
    return np.concatenate(mb.V), mb.P


def build_sentries(mb, bands, lod, rng):
    V0, P0 = sentry_template()
    count = 0
    for zc, (rin, rout, ztop) in bands.items():
        r = rout - 0.5          # at the outer lip: they peer down at the plaza and read from below
        placed = []
        tries = 0
        while len(placed) < 20 and tries < 400:
            tries += 1
            a = rng.uniform(0, 2 * math.pi)
            dd = min(abs((a - b + math.pi) % (2 * math.pi) - math.pi) for b in RIB_AZ) * r
            if dd < 9.0 or any(abs((a - b + math.pi) % (2 * math.pi) - math.pi) * r < 6.0 for b in placed):
                continue
            placed.append(a)
        for a in placed:
            yaw = a + rng.uniform(-0.5, 0.5) if rng.random() < 0.8 else a + math.pi / 2 * rng.choice((-1, 1))
            sc = rng.uniform(0.95, 1.08) * (2.1 / 1.75)
            c, s_ = math.cos(yaw), math.sin(yaw)
            Rm = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
            pos = np.array([CX + r * math.cos(a), CY + r * math.sin(a), ztop])
            V = (V0 * sc) @ Rm.T + pos
            s0 = mb.v(V)
            for idx, uv, mat, edge, shell in P0:
                mb.P.append((idx + s0, uv, mat, edge, np.zeros_like(shell)))
            count += 1
    return count


def _catenary(A, B, L, n_pts=200):
    A, B = np.asarray(A, float), np.asarray(B, float)
    hv = B[:2] - A[:2]
    h = np.linalg.norm(hv)
    v = B[2] - A[2]
    target = math.sqrt(max(L * L - v * v, h * h * 1.0001))
    lo, hi = h / 200.0, 1e5
    for _ in range(80):
        a = math.sqrt(lo * hi)
        if 2 * a * math.sinh(h / (2 * a)) > target:
            lo = a
        else:
            hi = a
    a = math.sqrt(lo * hi)
    x0 = h / 2 - a * math.asinh(v / (2 * a * math.sinh(h / (2 * a))))
    c = A[2] - a * math.cosh(-x0 / a)
    xs = np.linspace(0, h, n_pts)
    zs = a * np.cosh((xs - x0) / a) + c
    e = hv / h
    return np.stack([A[0] + e[0] * xs, A[1] + e[1] * xs, zs], -1)


def build_chains(mb, lod, rng):
    """24 catenaries of 1.2 m rings between neighbouring ribs, z 100-300."""
    # torus template (major 0.48, minor 0.12)
    nu, nv = (10, 5) if lod == 0 else (6, 3)
    uu = np.linspace(0, 2 * math.pi, nu, endpoint=False)
    vv = np.linspace(0, 2 * math.pi, nv, endpoint=False)
    U, Vv = np.meshgrid(uu, vv, indexing="ij")
    R0, r0 = 0.48, 0.12
    # ring lies in the local x-z plane (x = chain direction)
    T = np.stack([(R0 + r0 * np.cos(Vv)) * np.cos(U), r0 * np.sin(Vv), (R0 + r0 * np.cos(Vv)) * np.sin(U)],
                 -1).reshape(-1, 3)
    ii, jj = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    quads = np.stack([ii * nv + jj, ((ii + 1) % nu) * nv + jj, ((ii + 1) % nu) * nv + (jj + 1) % nv,
                      ii * nv + (jj + 1) % nv], -1).reshape(-1, 4)
    links = 0
    pitch = 0.74
    for i in range(24):
        a, b = RIB_AZ[i], RIB_AZ[(i + 1) % 24]
        za = rng.uniform(105, 290)
        zb = float(np.clip(za + rng.uniform(-35, 35), 102, 295))
        def attach(az, z, side):
            r = rib_r_at_z(z)
            w, d = rib_size(np.interp(z, _RIB_RZ[:, 1][:np.argmax(_RIB_RZ[:, 1]) + 1], _RIB_S[:np.argmax(_RIB_RZ[:, 1]) + 1]))
            return cyl(r - d * 0.45, az + side * (w / 2 + 0.2) / r, z)
        A = attach(a, za, +1)
        B = attach(b, zb, -1)
        chord = np.linalg.norm(B - A)
        L = chord * rng.uniform(1.06, 1.22)
        pts = _catenary(A, B, L, 400)
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        S = np.concatenate([[0], np.cumsum(seg)])
        ss = np.arange(pitch * 0.5, S[-1] - pitch * 0.4, pitch)
        P = np.stack([np.interp(ss, S, pts[:, k]) for k in range(3)], -1)
        Tn = np.stack([np.interp(ss + 0.05, S, pts[:, k]) - np.interp(ss - 0.05, S, pts[:, k]) for k in range(3)], -1)
        Tn /= np.linalg.norm(Tn, axis=1, keepdims=True)
        side = np.cross(Tn, [0, 0, 1.0])
        side /= np.linalg.norm(side, axis=1, keepdims=True) + 1e-9
        upv = np.cross(side, Tn)
        Vall, Fall = [], []
        for k in range(len(P)):
            if k % 2 == 0:
                Mx = np.stack([Tn[k], side[k], upv[k]], 1)
            else:
                Mx = np.stack([Tn[k], upv[k], -side[k]], 1)
            Vall.append(T @ Mx.T + P[k])
        if not Vall:
            continue
        Vall = np.concatenate(Vall)
        s0 = mb.v(Vall)
        nl = len(P)
        F = (quads[None] + (np.arange(nl) * len(T))[:, None, None]).reshape(-1, 4) + s0
        mb.f(F, mat=0, edge=0.0, shell=0.0)
        links += nl
    return links


# ====================================================================== flames
def build_flame_cards(name, col, cards, mat, origin):
    """cards: list of (centre xyz, width, height, yaw, seed). UVMap 0..1, FlameUV in metres."""
    mb = MB()
    fl = []
    for (c, w, h, yaw, seed) in cards:
        c = np.asarray(c, float)
        e = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        q = np.array([c - e * w / 2, c + e * w / 2, c + e * w / 2 + [0, 0, h], c - e * w / 2 + [0, 0, h]])
        s = mb.v(q - np.asarray(origin))
        mb.f(np.arange(4)[None] + s, uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float), edge=seed, shell=0.0)
        fl.append(np.array([[-w / 2, 0], [w / 2, 0], [w / 2, h], [-w / 2, h]]) + [seed * 37.0, 0.0])
    ob = mb.build(name, col, [mat])
    fuv = ob.data.uv_layers.new(name="FlameUV")
    fuv.data.foreach_set("uv", np.concatenate(fl).astype(np.float32).ravel())
    ob.location = origin
    ob.visible_shadow = False
    return ob


def gate_cards(rng):
    """16 cards filling the hex arch (24 x 40): 6 wide low base cards (the bright bed of the fire) and
    10 narrow tall tongues, staggered in depth from the gate face into the tunnel."""
    cards = []
    for k in range(6):
        x = 213.8 + 1.6 * k + rng.uniform(-0.4, 0.4)
        cards.append(((x, rng.uniform(-4.0, 4.0), rng.uniform(-0.8, 0.0)), rng.uniform(15.0, 22.0),
                      rng.uniform(13.0, 21.0), math.pi / 2 + rng.uniform(-0.3, 0.3), rng.random()))
    for k in range(10):
        x = 213.6 + rng.uniform(0.0, 9.0)
        y = -9.0 + 18.0 * (k + rng.uniform(0.2, 0.8)) / 10.0
        h = rng.uniform(24.0, 40.0) * (1.0 - 0.35 * (abs(y) / 9.0) ** 2)
        cards.append(((x, y, rng.uniform(-0.5, 1.0)), rng.uniform(5.5, 9.5), h,
                      math.pi / 2 + rng.uniform(-0.35, 0.35), rng.random()))
    return cards


def lantern_cards(rng):
    cards = []
    for k in range(12):
        yaw = k * math.pi / 12 + rng.uniform(-0.08, 0.08)
        w = rng.uniform(9.0, 12.5)
        h = rng.uniform(26.0, 33.0)
        off = rng.uniform(-1.2, 1.2)
        c = (CX + off * math.cos(yaw + math.pi / 2), CY + off * math.sin(yaw + math.pi / 2), 384.5)
        cards.append((c, w, h, yaw, rng.random()))
    return cards


# ====================================================================== lights
def _point(name, col, loc, radius, color, shadow):
    ld = bpy.data.lights.new(name, "POINT")
    ld.shadow_soft_size = radius
    ld.color = _lin(color)[:3]
    ld.use_shadow = shadow
    ob = core.new_object(name, ld, col)
    ob.location = loc
    return ob


def build_lights(ctx, col, plan, link_coll, near_coll=None):
    shot = ctx.shot
    f0, f1 = shot.f0, shot.f1
    gate = _point("VK_GateFire_Key", col, GATE, 1.2, FIRE_RGB, True)
    # The calibrated key is 12.5 MW; at full volume scattering the world haze turns into a glowing violet
    # dome that washes out the whole plaza. A halo is kept, the dome is not.
    gate.data.volume_factor = GATE_VOLUME
    gate_mul = lambda f: clock.gate_fire_level(f) * (0.85 + 0.30 * clock.pulse(f, "gate"))  # noqa: E731
    clock.key_series(gate.data, "energy", f0, f1, lambda f: P_CAL * gate_mul(f))
    out = {"gate": gate}
    if near_coll is not None and len(near_coll.objects):
        # The calibrated 12.5 MW key would flood its own tunnel and buttresses white (inverse square at
        # 5-50 m). Those castle surfaces are excluded from the key (they still cast its shadows) and get
        # the same fire through a shadowless near fill with a short reach.
        ex = bpy.data.collections.new("VK_GateKeyExclude")
        for ob in near_coll.objects:
            ex.objects.link(ob)
        _set_link_state(ex, "EXCLUDE")
        gate.light_linking.receiver_collection = ex
        near = _point("VK_GateFire_Near", col, (217.0, 0.0, 17.0), 4.0, FIRE_RGB, False)
        near.data.use_custom_distance = True
        near.data.cutoff_distance = 140.0
        near.light_linking.receiver_collection = near_coll
        clock.key_series(near.data, "energy", f0, f1, lambda f: P_NEAR * gate_mul(f))
        out["near"] = near
    if plan["shell"][0] or plan["top"][0] or plan["core"][0]:
        lan = _point("VK_LanternFire_Key", col, clock.LANTERN_FIRE, 6.0, FIRE_RGB, shot.id in ("S01", "S16"))
        clock.key_series(lan.data, "energy", f0, f1,
                         lambda f: P_LANTERN * _lantern_level(f) * (0.85 + 0.30 * clock.pulse(f, "spire")))
        lan.light_linking.receiver_collection = link_coll
        out["lantern"] = lan
        specs = [("VK_Interior_0", (CX, CY, 12.0), 220.0, 0.0, 3.0e5),
                 ("VK_Interior_1", (CX, CY, 230.0), 120.0, math.pi, 1.2e5),
                 ("VK_Interior_2", (CX, CY, 312.0), 40.0, math.pi, 3.0e4)]
        for name, loc, size, rx, P in specs:
            ld = bpy.data.lights.new(name, "AREA")
            ld.shape = "DISK"
            ld.size = size
            ld.color = _lin(FIRE_RGB)[:3]
            ld.use_shadow = False
            ob = core.new_object(name, ld, col)
            ob.location = loc
            ob.rotation_euler = (math.pi - rx if rx == 0.0 else 0.0, 0.0, 0.0)   # 0 -> face up, pi -> face down
            clock.key_series(ld, "energy", f0, f1,
                             lambda f, P=P: P * _interior_level(f) * (0.9 + 0.2 * clock.pulse(f, "spire"))
                             * (0.04 + 0.96 * _gate_card_level(f) if shot.id == "S09" else 1.0))   # r4: 0.2 kept a lit tunnel
            ob.light_linking.receiver_collection = link_coll
            out[name] = ob
    return out


def _set_link_state(coll, state):
    """Set the light-linking state of every object entry in a receiver collection."""
    for i, co in enumerate(coll.collection_objects):
        co.light_linking.link_state = state


def _lantern_level(f):
    """Lantern ignition at S01 f40 (clock.SEAM_START): catches over f37-43 with a short flare, then steady."""
    f0 = clock.SEAM_START
    flare = 0.8 * math.exp(-((f - (f0 + 3)) ** 2) / 18.0)
    return core.smoothstep(f0 - 3, f0 + 3, f) * (1.0 + flare)


def _interior_level(f):
    z = clock.seam_z(f)
    return core.clamp((380.0 - z) / 310.0) if z < 9000 else 0.0


# ====================================================================== build
def _focal_px(shot):
    return (1920.0 / 2.0) / (18.0 / shot.lens)


def build(ctx):
    t0 = time.time()
    if os.environ.get("VK_CALIB"):
        return calib(ctx)
    shot = ctx.shot
    lod = shot.castle_lod
    plan = _plan(shot)
    vis = {k: v[0] for k, v in plan.items()}
    dmin = {k: v[1] for k, v in plan.items()}
    _log(f"{shot.id} lod={lod} visible=" + ",".join(f"{k}:{int(v)}@{dmin[k]:.0f}m" for k, v in vis.items()))
    col = core.collection("CASTLE")
    link_coll = bpy.data.collections.new("VK_LightLink")       # receivers of the castle-only lights
    near_coll = bpy.data.collections.new("VK_GateNear")        # gate-adjacent masonry (near fill only)
    rng = core.rng("castle" + VERSION)
    focal = _focal_px(shot)
    M = Mats(ctx, focal)
    if shot.id == "S16":
        fc = _crack_cross_frame(shot)
        for m in (M.basalt, M.rib):
            clock.key_series(m.node_tree, 'nodes["CrackPop"].outputs[0].default_value', shot.f0, shot.f1,
                             lambda f: 1.0 + CRACK_POP * math.exp(-((f - fc) / 6.0) ** 2))
            clock.key_series(m.node_tree, 'nodes["CrackHold"].outputs[0].default_value', shot.f0, shot.f1,
                             _crack_hold)
        _log(f"S16 crack head meets the sunlit band at f{fc:.1f} (pop x{1 + CRACK_POP:.1f}), x{1 + CRACK_SUN_K:.0f} in "
             f"the sun; head parks at z{CRACK_TOP:.0f} f{clock.S16_CAGE_HIT}, holds {CRACK_HOLD[0]} frames")
        vl = bpy.context.view_layer
        if CRACK_AOV not in [a.name for a in vl.aovs]:
            av = vl.aovs.add()
            av.name = CRACK_AOV
            av.type = "VALUE"
        _log(f"S16 crack mask AOV '{CRACK_AOV}' on view layer {vl.name}")
    built = []
    nverts = 0

    def finish(ob):
        nonlocal nverts
        built.append(ob)
        link_coll.objects.link(ob)
        nverts += len(ob.data.vertices)
        return ob

    show_drum = vis["drum"] or vis["gate"]
    if show_drum:
        mb = MB()
        build_drum(mb, lod)
        drum = finish(mb.build("VK_Drum", col, [M.basalt, M.seam], smooth=30.0))
        near_coll.objects.link(drum)
        tg = time.time()
        cut_gate(drum, col)
        _log(f"gate boolean {time.time() - tg:.1f}s")
        mb = MB()
        build_buttresses(mb, lod)
        near_coll.objects.link(finish(mb.build("VK_Buttresses", col, [M.basalt, M.seam])))
        mb = MB()
        build_gate_frame(mb)
        near_coll.objects.link(finish(mb.build("VK_Gate", col, [M.basalt, M.seam, M.seam])))
        ms, mf, mso = MB(), MB(), MB()
        n_sl = build_slits(ms, mf, lod, mso if lod == 0 else None)
        sl = mb_obj = ms.build("VK_Slits", col, [M.slit])
        sl.visible_shadow = False
        fr = mf.build("VK_SlitFrames", col, [M.slitframe])
        fr.visible_shadow = False
        if mso.V:
            so = mso.build("VK_SlitSoot", col, [M.soot])
            so.visible_shadow = False
            _log(f"soot decals {len(so.data.polygons)}")
        _log(f"slits {n_sl}")
    if vis["shell"] or vis["top"] or vis["core"]:
        pxm_shell = focal / max(dmin["shell"], 1.0)
        st = rib_stations(lod, notch=pxm_shell > 2.5)
        mb = MB()
        for a in RIB_AZ:
            build_rib(mb, a, lod, st)
        near_coll.objects.link(finish(mb.build("VK_Ribs", col, [M.rib, M.seam])))
        mb = MB()
        bands = build_bands(mb, lod)
        near_coll.objects.link(finish(mb.build("VK_Bands", col, [M.bronze], smooth=40.0)))
        ms = MB()
        mb = MB()
        n_ns = build_needles(mb, ms, lod)
        build_skybridges(mb)
        finish(mb.build("VK_Needles", col, [M.basalt]))
        ns = ms.build("VK_NeedleSlits", col, [M.slit])
        ns.visible_shadow = False
        mrb, mrs = MB(), MB()
        build_needle_rings(mrb, mrs)
        finish(mrb.build("VK_NeedleRings", col, [M.bronze]))
        nse = mrs.build("VK_NeedleSeams", col, [M.seam])
        nse.visible_shadow = False
        mbs, mbb, mbe = MB(), MB(), MB()
        build_top(mbs, mbb, mbe)
        finish(mbs.build("VK_Spire", col, [M.basalt]))
        finish(mbb.build("VK_LanternCage", col, [M.bronze], smooth=35.0))
        se = mbe.build("VK_SpireSeams", col, [M.seam])
        se.visible_shadow = False
        # scale anchors that need pixels
        pxm_shell = focal / max(dmin["shell"], 1.0)
        if lod == 0 or pxm_shell > 2.0:
            mb = MB()
            n_s = build_sentries(mb, bands, lod, rng)
            finish(mb.build("VK_Sentries", col, [M.sentry]))
            _log(f"sentries {n_s}")
        mb = MB()
        n_l = build_chains(mb, 0 if pxm_shell > 2.5 else 1, rng)
        finish(mb.build("VK_Chains", col, [M.chain], smooth=60.0))
        _log(f"chain links {n_l}, needle slits {n_ns}, px/m at shell {pxm_shell:.1f}")
        # lantern flame
        lm = flame_material("M_LanternFlame", 4.0, gain=LANTERN_GAIN.get(shot.id, 0.7))
        lf = build_flame_cards("VK_LanternFlame", col, lantern_cards(rng), lm, (CX, CY, 384.5))
        clock.key_series(lm.node_tree, 'nodes["Level"].outputs[0].default_value', shot.f0, shot.f1,
                         lambda f: _lantern_level(f) * (0.8 + 0.4 * clock.pulse(f, "spire")))
        core_ = _flame_core(col, shot)
    if vis["gate"]:
        gm = flame_material("M_GateFlame", 3.0, gain=GATE_FLAME_GAIN.get(shot.id, 0.45))
        gf = build_flame_cards("VK_GateFlame", col, gate_cards(rng), gm, (215.0, 0.0, 0.0))
        clock.key_series(gm.node_tree, 'nodes["Level"].outputs[0].default_value', shot.f0, shot.f1,
                         lambda f: _gate_card_level(f) * (0.8 + 0.4 * clock.pulse(f, "gate")))
        _key_gate_suck(gf, shot)
        # gate seam (mat slot 2 on VK_Gate) lights with the gate
        if "VK_Gate" in bpy.data.objects:
            gseam = {"S01": 6.0, "S03": 3.0, "S07": 1.0, "S16": 2.5}.get(shot.id, 0.4)   # r4 S16 4 -> 2.5, r5 S01 8 -> 6
            gs = bpy.data.materials.new("M_SeamGate")
            gs.use_nodes = True
            n = core.Nodes(gs.node_tree, clear=True)
            o = n.new("ShaderNodeOutputMaterial")
            b = n.new("ShaderNodeBsdfPrincipled")
            b.inputs["Base Color"].default_value = _lin("#141019")
            b.inputs["Emission Color"].default_value = _lin(SEAM_RGB)
            g = _val(n, "SeamGain", 0.0).outputs[0]
            n.link(g, b.inputs["Emission Strength"])
            n.link(b.outputs["BSDF"], o.inputs["Surface"])
            bpy.data.objects["VK_Gate"].data.materials[2] = gs
            clock.key_series(gs.node_tree, 'nodes["SeamGain"].outputs[0].default_value', shot.f0, shot.f1,
                             lambda f: gseam * max(_gate_card_level(f), 0.25 if f >= clock.GATE_LIGHT_FRAME else 0.0)
                             * (0.85 + 0.3 * clock.pulse(f, "gate")))
    mbs, mbd = MB(), MB()
    build_bridge(mbs, mbd)
    finish(mbs.build("VK_Bridge", col, [M.basalt]))
    dk = mbd.build("VK_BridgeDeck", col, [M.deck])
    finish(dk)
    if shot.id == "S09":
        clock.key_series(M.deck.node_tree, 'nodes["StreamX"].outputs[0].default_value', shot.f0, shot.f1,
                         lambda f: clock.fire_stream_x(f) if clock.fire_stream_x(f) is not None else -1000.0)
        clock.key_series(M.deck.node_tree, 'nodes["StreamGain"].outputs[0].default_value', shot.f0, shot.f1,
                         lambda f: 2.5 if clock.fire_stream_x(f) is not None else 0.0)
    build_lights(ctx, col, plan, link_coll, near_coll)
    if os.environ.get("VK_SWATCH"):
        _swatches(col, shot)
    _log(f"built {shot.id} objects={len(built)} verts={nverts} in {time.time() - t0:.1f}s")


SWATCH_COLS = ("#FFB84D", "#FFD27A", "#FFDA92", "#FFE3A6", "#6A3BD1", "#9B6BFF")
SWATCH_K = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def _swatches(col, shot):
    """Dev only (VK_SWATCH=1): emission patches 60 m in front of the shot camera, rows SWATCH_COLS (top to
    bottom), columns SWATCH_K (left to right), to read what each emission becomes after the shot's exposure,
    AgX and compositor (glare spreads a little light into the gaps)."""
    loc, rot = _cam_pose(shot, shot.f0)
    R = np.array(rot.to_matrix())
    right, up, fwd = R[:, 0], R[:, 1], -R[:, 2]
    c0 = np.array(loc) + fwd * 60.0
    sz, gap = 1.6, 0.6
    for i, hx in enumerate(SWATCH_COLS):
        for j, k in enumerate(SWATCH_K):
            cx = (j - 3) * (sz + gap)
            cy = (2.5 - i) * (sz + gap)
            c = c0 + right * cx + up * cy
            q = np.array([c - right * sz / 2 - up * sz / 2, c + right * sz / 2 - up * sz / 2,
                          c + right * sz / 2 + up * sz / 2, c - right * sz / 2 + up * sz / 2])
            mb = MB()
            s_ = mb.v(q)
            mb.f(np.arange(4)[None] + s_)
            m = bpy.data.materials.new(f"M_Sw_{i}_{j}")
            m.use_nodes = True
            n = core.Nodes(m.node_tree, clear=True)
            o = n.new("ShaderNodeOutputMaterial")
            e = n.new("ShaderNodeEmission")
            e.inputs["Color"].default_value = _lin(hx)
            e.inputs["Strength"].default_value = k
            n.link(e.outputs[0], o.inputs["Surface"])
            ob = mb.build(f"VK_Sw_{i}_{j}", col, [m])
            ob.visible_shadow = False
    _log(f"swatches: rows {SWATCH_COLS} x strengths {SWATCH_K}")


def _crack_hold(f):
    """S16 CrackHold: 1 until CRACK_HOLD[0] frames after the cage hit, then a smooth ease to CRACK_HOLD[2]."""
    n_hold, n_ease, lo = CRACK_HOLD
    x = min(max((f - clock.S16_CAGE_HIT - n_hold) / n_ease, 0.0), 1.0)
    return 1.0 - (1.0 - lo) * x * x * (3.0 - 2.0 * x)


def _crack_cross_frame(shot):
    """Global frame where the rising crack front (clock.crack_z) meets the terminator h on the west ribs."""
    prev = None
    for f in range(shot.f0, shot.f1 + 1):
        d = clock.crack_z(f) - clock.terminator_h(clock.m_at(f), 230.0)
        if prev is not None and prev < 0 <= d:
            return f - 1 + (-prev) / (d - prev)
        prev = d
    return float(shot.f1)


def _flame_core(col, shot):
    """Hot core of the lantern flame. BIBLE asks for a volume core (r 4); at this film's camera distances
    (>= 350 m) EEVEE's froxel grid smears a 4 m volume into a pale box (and beyond the volume range it
    writes a box into the mist depth), so the core is an emissive soft-edged ovoid instead (§10 fallback:
    emission cards carry the flame)."""
    import bmesh
    me = bpy.data.meshes.new("VK_LanternCore")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=3, radius=4.0)
    bm.to_mesh(me)
    bm.free()
    me.shade_smooth()
    ob = core.new_object("VK_LanternCore", me, col)
    ob.location = (CX, CY, 395.0)
    ob.scale = (1.0, 1.0, 1.9)
    ob.visible_shadow = False
    mat = bpy.data.materials.new("M_LanternCore")
    mat.use_nodes = True
    mat.surface_render_method = "BLENDED"
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    lw = n.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    face = n.math("POWER", n.math("SUBTRACT", 1.0, lw.outputs["Facing"]), 1.6)
    em = n.new("ShaderNodeEmission")
    # r3: violet body, only the very centre goes to the pale #E6D6FF core; -1 EV
    col_ = _mix(n, n.math("POWER", face, 3.0), _lin("#9B6BFF"), _lin("#E6D6FF"))
    n.link(col_, em.inputs["Color"])
    lv = _val(n, "Level", 1.0).outputs[0]
    gain = LANTERN_CORE_GAIN.get(shot.id, 0.6)
    n.link(n.math("MULTIPLY", n.math("MULTIPLY", lv, face), gain), em.inputs["Strength"])
    tr = n.new("ShaderNodeBsdfTransparent")
    add = n.new("ShaderNodeAddShader")
    n.link(tr.outputs[0], add.inputs[0])
    n.link(em.outputs[0], add.inputs[1])
    n.link(add.outputs[0], out.inputs["Surface"])
    me.materials.append(mat)
    clock.key_series(mat.node_tree, 'nodes["Level"].outputs[0].default_value', shot.f0, shot.f1,
                     lambda f: _lantern_level(f) * (0.8 + 0.4 * clock.pulse(f, "spire")))
    return ob


GATE_EMBER = 0.06


def _gate_card_level(f):
    """Visible level of the gate flame cards. Outside S09 this is clock.gate_fire_level. In S09 the fire
    visibly leaves the gate (r2 review: the cards stayed bright while fx's stream crossed the bridge): the
    cards fall from full at local f12 to embers (GATE_EMBER, a dark arch) by local f30, stay embers until
    f120, then relight with clock.gate_fire_level (local f120-144)."""
    lv = clock.gate_fire_level(f)
    s9 = shots.SHOTS["S09"]
    if not (s9.f0 <= f <= s9.f1):
        return lv
    lf = f - s9.f0
    if lf < 12:
        return lv
    ember = GATE_EMBER * (0.75 + 0.5 * (0.5 + 0.5 * math.sin(f * 0.9) * math.sin(f * 0.37 + 1.3)))
    if lf < 30:
        return max(ember, 1.0 - core.smoothstep(12, 30, lf))
    if lf < 120:
        return ember
    return max(ember, lv)


def _key_gate_suck(ob, shot):
    """S09: the gate flame is drawn into the gate (cards slide +X and shrink to a low ember bed), relit at
    local f120-144."""
    if shot.id != "S09":
        return
    for f in range(shot.f0, shot.f1 + 1):
        lv = _gate_card_level(f)
        k = max(lv, 0.02)
        ob.location = (215.0 + (1.0 - lv) * 12.0, 0.0, 0.0)
        ob.scale = (1.0, 0.35 + 0.65 * k, k ** 0.8)
        ob.keyframe_insert("location", frame=f)
        ob.keyframe_insert("scale", frame=f)
    core.set_interp(ob, "LINEAR")


# ====================================================================== calibration (BIBLE §2.5)
CALIB_ALBEDO = (1.0, 0.75, 0.56, 0.42, 0.32, 0.24, 0.18, 0.135, 0.10)
CALIB_Y = tuple(-6.5 + 2.0 * k for k in range(len(CALIB_ALBEDO)))       # fire ladder along Y at X=27
CALIB_SUN = (12.0, 1.5)
CALIB_WORLD = (40.0, 1.5)


def calib(ctx):
    """calib_light (BIBLE §2.5): flat white diffuse patches at the plaza midpoint (27, 0), S11 f1321 (m=2.6).

      VK_CALIB=1 VK_CALIB_P=<W> python tools/blend.py still --shot S11 --only castle --frames 1321 \
          --cam 27,1.5,60:27.01,1.5,0:50 --scale 50 --tag castle_calib
      then read the PNG (system python + PIL): display luminance of each patch centre, Rec.709 on sRGB-decoded.

    Patch S (12, 1.5): sun only (excluded from the gate fire by light linking). Patches F_k (27, -6.5+2k):
    gate fire only (a 2.5 m wall at X=20 holds the sun off them), diffuse albedo CALIB_ALBEDO[k].
    Patch W (40, 1.5): neither (sky ambient). Image right = +X, up = +Y. The display luminance of
    F_k is interpolated (log albedo) to S: P_cal = P * a*. Dev-only rig: it switches the compositor off
    (glare / vignette would bias the patches); a film build never runs it."""
    col = core.collection("CASTLE")
    P = float(os.environ.get("VK_CALIB_P", P_CAL))
    sc = ctx.scene
    if hasattr(sc.render, "use_compositing"):
        sc.render.use_compositing = False
    gate = _point("VK_GateFire_Key", col, GATE, 1.2, FIRE_RGB, True)
    gate.data.energy = P
    ex = bpy.data.collections.new("VK_CalibExclude")
    gate.light_linking.receiver_collection = ex

    def patch(name, x, y, a, size=2.0):
        mb = MB()
        h = size / 2
        q = np.array([[x - h, y - h, 0.3], [x + h, y - h, 0.3], [x + h, y + h, 0.3], [x - h, y + h, 0.3]])
        s = mb.v(q)
        mb.f(np.arange(4)[None] + s)
        m = bpy.data.materials.new("M_" + name)
        m.use_nodes = True
        n = core.Nodes(m.node_tree, clear=True)
        o = n.new("ShaderNodeOutputMaterial")
        d = n.new("ShaderNodeBsdfDiffuse")
        d.inputs["Color"].default_value = (a, a, a, 1.0)
        d.inputs["Roughness"].default_value = 0.0
        n.link(d.outputs[0], o.inputs["Surface"])
        ob = mb.build(name, col, [m])
        ob.visible_shadow = False
        return ob

    ex.objects.link(patch("VK_CalSun", *CALIB_SUN, 1.0, 1.8))
    ex.objects.link(patch("VK_CalWorld", *CALIB_WORLD, 1.0))
    for k, (y, a) in enumerate(zip(CALIB_Y, CALIB_ALBEDO)):
        patch(f"VK_CalFire_{k}", 27.0, y, a, 1.5)
    _set_link_state(ex, "EXCLUDE")
    mb = MB()
    wall = [np.array([[19.75, -10.0, z], [20.25, -10.0, z], [20.25, 14.0, z], [19.75, 14.0, z]]) for z in (0.0, 2.5)]
    loft(mb, wall, cap1=True)
    mb.build("VK_CalBlock", col, [core.material("M_CalBlock", "#202020")])
    m = clock.m_at(ctx.shot.f0)
    _log(f"calib rig P={P:.4g} W  m={m:.3f} sun G={clock.ground_G(m):.3f} energy={clock.sun_energy(m):.3f} "
         f"e={clock.e(m):.3f}deg  fire colour {tuple(round(c, 4) for c in _lin(FIRE_RGB)[:3])}")

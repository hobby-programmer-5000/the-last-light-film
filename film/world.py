"""film/world.py — WORLD / WLD_: the land, the sky, the sun, the haze and the wind (BIBLE §2.2, 2.4, 2.5, 3, 9, 10).

Owned by the world builder. Contract: build(ctx) (CONTRACT.md). Imports only bpy, bmesh, mathutils, numpy,
core, clock, shots. Builds only what the shot camera can see (camera poses re-derived here from shots.py).

Objects (collection WORLD)
  WLD_Terrain     salt plain from clock.ground_z: camera-centred clipmap (1 m near ... 512 m far), cropped to
                  the shot's view frustum, flat-shaded detail in the shader only (bump), never casts shadows
  WLD_Mesa        mesa top + canyon rim apron (salt), no shadow casting
  WLD_Canyon      canyon ring walls (strata ledges, gullies, caves with violet emission) + floor
  WLD_Plaza       semicircle of hex paving (shader pattern, flat, no displacement), joint glow
                  0.6 * wc_fire_share * wc_pulse * gate level, #5B3A9E; S10 only: analytic end of Ria's
                  shadow finger keyed per frame (TIP_SHOT: hides the sun shadow map's stair-step at 165 m)
  WLD_Southspur   plateau + terraced cliffs + ramp (clock.ground_z, cliff detail only on the cliff faces)
  WLD_Stones      scattered stones near the camera (one mesh), off the plaza and the burnt path
  WLD_Ridge       silhouette card X=-12900, crest 338 m near Y=0 (#2A2630), no shadow; WLD_RidgeFar behind it
  WLD_FogBox      height fog volume rho(z) = 0.0012 k exp(-z/90), 1/3 at X > -10, VolumeScatter g=0.6
  WLD_Sun         keyed per frame from clock.sun_state (rotation, energy, temperature), angle 0.53 deg
                  (0.12 deg in S09-S12 so the party's fingers stay black to the King; SUN_ANGLE_SHOT)
  WLD_Wind        wind force field (6,0,0) m/s; WLD_GustField: gate breath 1.5*pulse*(1-r/260) m/s
  W_Sky           world: sun disc (0.265 deg, blackbody sun_T), west glow, Belt of Venus, zenith, pink cirrus;
                  camera rays see the sky, lighting rays see it x light scale (<= 0.05 in plaza shots)
ctx.reg["look"] = {"fog", "k", "mist_max"} for render.py's distance mist.

Debug (env FILM_WORLD_DEBUG=1): grey capsules for the party and the King, and a gate-fire point light.
"""
from __future__ import annotations

import math
import os
import time

import bmesh
import bpy
import numpy as np

import clock
import core
import shots

VERSION = "w3"
DEBUG = os.environ.get("FILM_WORLD_DEBUG", "0") not in ("", "0")
DEBUG_FIRE_K = float(os.environ.get("FILM_WORLD_DEBUG_FIREK", "1.0"))
SEED = (sum(ord(c) * 31 ** i for i, c in enumerate("world")) & 0xFFFFFF) ^ 0x5E1A

SQ3 = math.sqrt(3.0)
CASTLE_C = clock.CASTLE_C
PLAZA_C = clock.PLAZA_C
PLAZA_R = clock.PLAZA_R
R_SNAP = 345.0          # plain vertices closer than this to the castle centre are pushed out onto this circle
R_APRON = 362.0         # the canyon/mesa mesh carries flat plain out to here (same salt shader)
PLAZA_SINK = -0.06      # terrain under the paving
SPUR_RECT = (-212.0, -82.0, -470.0, -255.0)
SPUR_INNER = (-206.0, -88.0, -464.0, -261.0)
CONFRONT = {"S09", "S10", "S11", "S12", "S13", "S14", "S15"}

# world (sky) lighting scale per shot: camera rays always see the full sky
LIGHT_SCALE = {"S01": 0.30, "S02": 0.30, "S03": 0.30, "S04": 0.30, "S05": 0.30, "S06": 0.20,
               "S07": 0.10, "S08": 0.08, "S09": 0.05, "S10": 0.05, "S11": 0.05, "S12": 0.05,
               "S13": 0.05, "S14": 0.05, "S15": 0.05, "S16": 1.0}

# sky palette keyed by world minute m (sRGB hex; interpolated in linear light)
_SKY_KEYS = [
    # east: lowE = horizon haze (light while the sun is high, the blue-grey earth shadow band later),
    # belt = Belt of Venus pink (3-7 deg), upE ~12 deg, zen = zenith
    (24.0, dict(zen="#45457A", upW="#A88898", midW="#E2A474", horW="#EC9E58", upE="#6E6EA4",
                belt="#9C8CB0", lowE="#B49C9A", glow="#FFC890", bright=1.00, cirrus=1.0)),
    (15.0, dict(zen="#444274", upW="#A08094", midW="#DEA070", horW="#E69856", upE="#6C6AA0",
                belt="#A08CAC", lowE="#B09896", glow="#FFBC80", bright=0.95, cirrus=1.0)),
    (8.0, dict(zen="#463E6C", upW="#9A7A88", midW="#DD9C6A", horW="#E28E4C", upE="#78709A",
               belt="#C097AA", lowE="#9C90A8", glow="#FFAE66", bright=0.88, cirrus=0.95)),
    (2.5, dict(zen="#3E3A5C", upW="#8A6A7E", midW="#D29066", horW="#D68052", upE="#726A8E",
               belt="#C99AA8", lowE="#6F6A86", glow="#FFAA5C", bright=0.80, cirrus=0.9)),
    (0.5, dict(zen="#36324F", upW="#7C6074", midW="#C6805C", horW="#C8704A", upE="#6A6284",
               belt="#C292A4", lowE="#5E5E7E", glow="#FF9A50", bright=0.72, cirrus=0.85)),
    (-4.6, dict(zen="#1E1E3E", upW="#5E4A6C", midW="#94584A", horW="#A8542E", upE="#4E4C74",
                belt="#A27A8E", lowE="#3A4262", glow="#E07444", bright=0.85, cirrus=0.6)),
]

# haze scatter tint per act (the mist colour itself comes from shots.ACTS unless overridden in LOOK)
FOG_TINT = {"I": (1.0, 0.90, 0.78), "II": (1.0, 0.88, 0.74), "III": (0.92, 0.82, 0.74),
            "IV": (0.93, 0.86, 0.95), "V": (0.82, 0.82, 0.96)}
LOOK = {"S01": dict(k=0.55)}   # per-shot overrides of render.py's mist: {"S01": dict(fog=..., mist_max=...)}
# sun light's contribution to the haze volume (light.volume_factor): the BIBLE density with g=0.6 turns every
# into-the-sun view white; this keeps the haze glow readable (deviation, see report)
SUN_VOL = {"S02": 0.08, "S06": 0.12, "S13": 0.03}
SKY_GAIN = {"S13": 0.6}      # into-the-sun telephoto: keep only the disc + aureole above the glare threshold
SUN_VOL_DEFAULT = 0.35
SUN_VOL_ACT = {"I": 0.3, "II": 0.3, "III": 0.15, "IV": 0.07, "V": 0.05}
# render.py distance mist: colour = horizon sky colour in the view direction (x tint), strength per shot
MIST_MAX = {"S01": 0.3, "S13": 0.25, "S16": 0.5, "S02": 0.3, "S06": 0.35}
MIST_TINT = {"S01": 0.6, "S13": 0.3, "S02": 0.85, "S06": 0.85}
# haze glow: volume emission = density * HAZE_GLOW * horizon colour (sky light scattered into the haze, which the
# world light alone gives only at LIGHT_SCALE); keeps far views from going grey/black
HAZE_GLOW = 0.45
# r3 (W3): acts I-II far views read milky; their haze glow drops to 0.25 (the scatter term keeps the atmosphere)
HAZE_GLOW_ACT = {"I": 0.25, "II": 0.25}
# aerial perspective in the ground shaders beyond the volume range (height-aware optical depth, fades the far
# plain into the sky's own horizon colour so there is no seam at the horizon)
AP_GAIN = 0.85
# ridge silhouettes: share of the horizon haze mixed into the card colour (far ridge, two foothill rows)
RIDGE_HAZE = {"main": 0.13, "hillA": 0.07, "hillB": 0.03}
# shading normal of the plain is pulled towards +Z (the 0.85 m / 400 m swell of clock.ground_z read as dunes
# under a 2-7 deg sun); geometry heights are untouched
FLATTEN_N = 0.75
# r3 (review r2 W1): WLD_Sun.angle per shot. At 0.53 deg the umbra of a 0.35 m body ends ~38 m out, so the four
# black fingers of the key image faded to penumbra 15-25 m short of the King. In the confrontation (S09-S12) the
# light angle is narrowed so the fingers stay black to their tips (penumbra ~0.10 m at 48 m). The visible disc in
# W_Sky keeps the true 0.265 deg radius; every other shot keeps clock.SUN_ANGLE_DEG (0.53). Deviation from §2.5.
SUN_ANGLE_SHOT = {"S09": 0.12, "S10": 0.12, "S11": 0.12, "S12": 0.12}
SUN_FILTER_KEY = 0.25    # shadow-map PCF radius (texels) in those shots (1.0 elsewhere)
# motion fix (review: S10 finger tips step / flicker). In the S10 top-down view (camera 165 m up) the sun clipmap
# texel is ~6 cm in light space, i.e. ~1.75 m along the ground at e = 2.05 deg. Ria walks along the light ray, so
# her head moves only 1.5 mm/frame across the shadow map: the tip holds for ~40 frames, then jumps 28 px, and her
# 1.8 cm walking bob toggles it back and forth at each transition. No WLD_Sun setting removes that (measured:
# jitter off + filter 1.0 / 2.0 keep the same toggles and trim the tip 20 / 65 px; rolling WLD_Sun 10.5 / 18.4
# deg about its own axis gave pixel-identical tips: EEVEE builds the sun's shadow basis from the direction alone).
# The paving shader therefore carries the last metres of Ria's finger analytically: a black stripe as wide as her cap
# (characters' PTY_RIA_ShadowCap, 0.34 m) from `back` m behind to `black` m past x_RIA + RIA_HEAD / tan(e), keyed per
# frame, fading out by `fade` m (edges wobble +-`edge` m, static in the ground, like the shadow map's own edges),
# so the visible tip creeps continuously and covers the shadow map's stair-step (its longest state ends ~0.25 m
# short of RIA_HEAD / tan(e), its 50 % point at +0). The stripe stays inside the cap's true penumbra (top 1.78 m
# incl. characters' cap lift: geometric tip +1.6 m, +-1.4 m penumbra at 0.12 deg). Measured S10 f1236-1251 at
# 100 % final: tip 1043 -> 1055 px, steps 0..2 px (was 1002/1030 toggling by 28 px). S10 only: S11 (Ria stands,
# her tip already creeps cleanly; the f1512 touch is calibrated on the plain shadow map) and S12 are unchanged.
# Siel's, Ine's and Gorvan's tips are not covered (thin tapering ends; see the motion-fix report).
TIP_SHOT = {"S10": dict(name="RIA", h=clock.RIA_HEAD, y=0.0, half_w=0.155, soft_w=0.045, edge=0.03,
                        back=3.0, ramp_back=0.5, black=0.4, fade=1.8)}
# r3 (W2) plaza paving legibility (shader only, the surface stays flat): cream salt-stone, per-stone value spread,
# dark joint line width / gain, wind-laid salt drift tongues, per-stone shading tilt. The albedo is only ~10 %
# brighter than the BIBLE's #B9B2A6 and leans yellow (less blue): render.py's HUE_LIFT (S10-S12) scales the band
# with its luminance and was tuned on the r2 albedo, so a +30 % albedo washed the band out to pale #DEB47B.
PAVE_WARM = "#C6B797"
PAVE_COOL = "#BEB6A7"
PAVE_VAR = 0.11          # per-stone value factor 1 - v ... 1 + 0.6 v
JW_D = 0.02              # half-width of the dark joint line (m)
JOINT_GAIN = 1.6
SALT_COL = "#E6E0D3"
SALT_DRIFT = 0.8
TILT_RAD = 0.0038        # max per-stone slope (0.22 deg)


def log(msg):
    print(f"[world] {msg}", flush=True)


# ================================================================ numpy noise (deterministic)
def _hash(ix, iy, seed):
    n = (ix * 374761393 + iy * 668265263 + seed * 1442695041) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFF).astype(np.float64) / 32767.5 - 1.0


def vnoise(x, y, seed=0):
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    xf, yf = np.floor(x), np.floor(y)
    fx, fy = x - xf, y - yf
    xi, yi = xf.astype(np.int64), yf.astype(np.int64)
    u = fx * fx * (3 - 2 * fx)
    v = fy * fy * (3 - 2 * fy)
    a, b = _hash(xi, yi, seed), _hash(xi + 1, yi, seed)
    c, d = _hash(xi, yi + 1, seed), _hash(xi + 1, yi + 1, seed)
    return a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v


def fbm(x, y, octaves=4, seed=0, gain=0.5):
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        f = 2.0 ** o
        tot = tot + amp * vnoise(np.asarray(x) * f, np.asarray(y) * f, seed + 17 * o)
        norm += amp
        amp *= gain
    return tot / norm


def _sm(e0, e1, x):
    t = np.clip((np.asarray(x, np.float64) - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


# ================================================================ geometry helpers
def _plain_z(x, y):
    """clock.ground_z without the canyon cut and the Southspur lift (the plain itself).
    Identical to clock.ground_z wherever neither feature is present (checked in build)."""
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.float64)
    k = 2 * math.pi / 400.0
    r = np.hypot(x, y)
    A = np.clip((r - 150.0) / 450.0, 0.0, 1.0)
    n = (0.5 * np.sin(k * (0.83 * x + 0.56 * y) + 1.3) * np.sin(0.9 * k * (-0.56 * x + 0.83 * y) + 0.4)
         + 0.3 * np.sin(1.13 * k * (0.31 * x - 0.95 * y) + 2.1)
         + 0.2 * np.sin(0.87 * k * (0.97 * x + 0.24 * y) + 4.0))
    rc = np.hypot(x - CASTLE_C[0], y - CASTLE_C[1])
    A = A * np.clip((rc - clock.CANYON["r_out"]) / 60.0, 0.0, 1.0)
    return 0.85 * A * n


def _in_plaza(x, y, pad=0.0):
    return (np.asarray(x) <= PLAZA_C[0] + pad) & (np.hypot(np.asarray(x) - PLAZA_C[0], np.asarray(y) - PLAZA_C[1]) < PLAZA_R + pad)


def _mesh(name, verts, faces, col, mats=(), mat_idx=None, smooth=True, attrs=None):
    """Mesh from numpy arrays. faces: (F, k) int array (all faces the same size)."""
    verts = np.ascontiguousarray(verts, np.float32)
    faces = np.ascontiguousarray(faces, np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    k = faces.shape[1]
    me.loops.add(faces.size)
    me.loops.foreach_set("vertex_index", faces.ravel())
    me.polygons.add(len(faces))
    me.polygons.foreach_set("loop_start", np.arange(0, faces.size, k, dtype=np.int32))
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.ascontiguousarray(mat_idx, np.int32))
    me.update(calc_edges=True)
    for nm, arr in (attrs or {}).items():
        at = me.attributes.new(nm, "FLOAT", "POINT")
        at.data.foreach_set("value", np.ascontiguousarray(arr, np.float32))
    if smooth:
        me.shade_smooth()
    for m in mats:
        me.materials.append(m)
    return core.new_object(name, me, col)


def _no_shadow(ob):
    for attr in ("visible_shadow",):
        if hasattr(ob, attr):
            setattr(ob, attr, False)


# ================================================================ cameras (re-derived from shots.py)
def _interp_keys(keys, lf, mode):
    def V(t):
        return None if t is None else np.array(t, np.float64)
    if lf <= keys[0][0]:
        return V(keys[0][1]), V(keys[0][2])
    for (fa, la, ta), (fb, lb, tb) in zip(keys, keys[1:]):
        if fa <= lf <= fb:
            t = (lf - fa) / max(1, fb - fa)
            if mode == "smooth":
                t = t * t * (3 - 2 * t)
            loc = V(la) + (V(lb) - V(la)) * t
            tgt = None if ta is None else V(ta) + (V(tb) - V(ta)) * t
            return loc, tgt
    return V(keys[-1][1]), V(keys[-1][2])


def _cam_pose(s, f):
    lf = f - s.f0
    if s.orbit:
        o = s.orbit
        t = lf / max(1, s.n - 1)
        th = math.radians(o["th0"] + (o["th1"] - o["th0"]) * t)
        c = o["center"]
        loc = np.array([c[0] + o["radius"] * math.cos(th), c[1] + o["radius"] * math.sin(th), o["z"]], np.float64)
        tgt = np.array(o["target"], np.float64)
    else:
        loc, tgt = _interp_keys(s.keys, lf, s.interp)
        if tgt is None and s.extra.get("target") == "party_center":
            pts = [clock.party_xy(n, f) for n in clock.PARTY_OFFSETS]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            tgt = np.array([cx, cy, clock.ground_z(cx, cy) + s.extra.get("target_z", 1.2)])
    if s.topdown:
        right, up, fwd = np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, -1.0])
    else:
        fwd = tgt - loc
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
    tx = 18.0 / s.lens
    return dict(loc=loc, right=right, up=up, fwd=fwd, tx=tx, ty=tx * 804.0 / 1920.0, f=f)


def _cams(s, n=5):
    fr = {s.f0, s.f1} | {int(round(s.f0 + (s.f1 - s.f0) * i / (n - 1))) for i in range(n)}
    fr |= {s.f0 + k[0] for k in s.keys if s.f0 + k[0] <= s.f1}
    return [_cam_pose(s, f) for f in sorted(fr)]


def _vis(P, cams, margin=0.2, pad=1.0):
    P = np.asarray(P, np.float64)
    m = np.zeros(len(P), bool)
    for c in cams:
        d = P - c["loc"]
        z = d @ c["fwd"]
        x = d @ c["right"]
        y = d @ c["up"]
        m |= (z > 0.05) & (np.abs(x) <= c["tx"] * (1 + margin) * z + pad) & (np.abs(y) <= c["ty"] * (1 + margin) * z + pad)
    return m


# ================================================================ shader node helper
class NB:
    """Small node-graph builder on top of core.Nodes with typed math helpers."""

    def __init__(self, tree):
        self.t = tree
        self.n = core.Nodes(tree, clear=True)

    def node(self, kind, **kw):
        return self.n.new(kind, **kw)

    def _in(self, sock, val):
        if isinstance(val, bpy.types.NodeSocket):
            self.t.links.new(val, sock)
            return
        if sock.type == "RGBA":
            val = tuple(val) if hasattr(val, "__len__") else (val, val, val)
            if len(val) == 3:
                val = (*val, 1.0)
        elif sock.type == "VECTOR":
            val = tuple(val) if hasattr(val, "__len__") else (val, val, val)
        sock.default_value = val

    def m(self, op, a, b=None, c=None, clamp=False):
        nd = self.t.nodes.new("ShaderNodeMath")
        nd.operation = op
        nd.use_clamp = clamp
        self._in(nd.inputs[0], a)
        if b is not None:
            self._in(nd.inputs[1], b)
        if c is not None:
            self._in(nd.inputs[2], c)
        return nd.outputs[0]

    def v(self, op, a, b=None, c=None, out=0, scale=None):
        nd = self.t.nodes.new("ShaderNodeVectorMath")
        nd.operation = op
        self._in(nd.inputs[0], a)
        if b is not None:
            self._in(nd.inputs[1], b)
        if c is not None:
            self._in(nd.inputs[2], c)
        if scale is not None:
            self._in(nd.inputs["Scale"], scale)
        return nd.outputs[out]

    def sstep(self, e0, e1, x):
        nd = self.t.nodes.new("ShaderNodeMapRange")
        nd.interpolation_type = "SMOOTHSTEP"
        nd.clamp = True
        self._in(nd.inputs["Value"], x)
        self._in(nd.inputs["From Min"], e0)
        self._in(nd.inputs["From Max"], e1)
        nd.inputs["To Min"].default_value = 0.0
        nd.inputs["To Max"].default_value = 1.0
        return nd.outputs["Result"]

    def lin(self, e0, e1, x, a=0.0, b=1.0):
        nd = self.t.nodes.new("ShaderNodeMapRange")
        nd.clamp = True
        self._in(nd.inputs["Value"], x)
        self._in(nd.inputs["From Min"], e0)
        self._in(nd.inputs["From Max"], e1)
        self._in(nd.inputs["To Min"], a)
        self._in(nd.inputs["To Max"], b)
        return nd.outputs["Result"]

    def mixf(self, fac, a, b):
        nd = self.t.nodes.new("ShaderNodeMix")
        nd.data_type = "FLOAT"
        self._in(nd.inputs[0], fac)
        self._in(nd.inputs[2], a)
        self._in(nd.inputs[3], b)
        return nd.outputs[0]

    def mixc(self, fac, a, b, blend="MIX"):
        nd = self.t.nodes.new("ShaderNodeMix")
        nd.data_type = "RGBA"
        nd.blend_type = blend
        self._in(nd.inputs[0], fac)
        self._in(nd.inputs[6], a)
        self._in(nd.inputs[7], b)
        return nd.outputs[2]

    def mixv(self, fac, a, b):
        nd = self.t.nodes.new("ShaderNodeMix")
        nd.data_type = "VECTOR"
        self._in(nd.inputs[0], fac)
        self._in(nd.inputs[4], a)
        self._in(nd.inputs[5], b)
        return nd.outputs[1]

    def xyz(self, vec):
        nd = self.t.nodes.new("ShaderNodeSeparateXYZ")
        self._in(nd.inputs[0], vec)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def comb(self, x, y, z):
        nd = self.t.nodes.new("ShaderNodeCombineXYZ")
        for i, val in enumerate((x, y, z)):
            self._in(nd.inputs[i], val)
        return nd.outputs[0]

    def val(self, x, name=None):
        nd = self.t.nodes.new("ShaderNodeValue")
        nd.outputs[0].default_value = x
        if name:
            nd.name = nd.label = name
        return nd.outputs[0]

    def rgb(self, col):
        nd = self.t.nodes.new("ShaderNodeRGB")
        nd.outputs[0].default_value = col if len(col) == 4 else (*col, 1.0)
        return nd.outputs[0]

    def cmul(self, col, s):
        """colour * scalar"""
        return self.v("SCALE", col, scale=s)

    def cadd(self, a, b):
        return self.v("ADD", a, b)

    def attr(self, name, kind="VIEW_LAYER", out="Fac"):
        nd = self.t.nodes.new("ShaderNodeAttribute")
        nd.attribute_type = kind
        nd.attribute_name = name
        return nd.outputs[out]

    def noise(self, vec, scale=1.0, detail=2.0, rough=0.5, dist=0.0, out="Fac", dims="3D"):
        nd = self.t.nodes.new("ShaderNodeTexNoise")
        nd.noise_dimensions = dims
        self._in(nd.inputs["Vector"], vec)
        self._in(nd.inputs["Scale"], scale)
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        nd.inputs["Distortion"].default_value = dist
        return nd.outputs[out]

    def voronoi(self, vec, scale=1.0, feature="F1", rand=1.0, out="Distance"):
        nd = self.t.nodes.new("ShaderNodeTexVoronoi")
        nd.feature = feature
        self._in(nd.inputs["Vector"], vec)
        self._in(nd.inputs["Scale"], scale)
        nd.inputs["Randomness"].default_value = rand
        return nd.outputs[out]

    def white(self, vec, out="Value"):
        nd = self.t.nodes.new("ShaderNodeTexWhiteNoise")
        nd.noise_dimensions = "3D"
        self._in(nd.inputs["Vector"], vec)
        return nd.outputs[out]

    def ramp(self, stops, fac, interp="LINEAR"):
        nd = self.t.nodes.new("ShaderNodeValToRGB")
        cr = nd.color_ramp
        cr.interpolation = interp
        stops = sorted(stops, key=lambda t: t[0])

        def c4(c):
            return tuple(c) if len(c) == 4 else (*c, 1.0)
        cr.elements[0].position = stops[0][0]
        cr.elements[0].color = c4(stops[0][1])
        cr.elements[1].position = stops[-1][0]
        cr.elements[1].color = c4(stops[-1][1])
        for pos, col in stops[1:-1]:
            el = cr.elements.new(pos)
            el.color = c4(col)
        self._in(nd.inputs["Fac"], fac)
        return nd.outputs["Color"]

    def footprint(self, px_rad):
        """metres covered by one pixel at the shading point (distance and grazing angle)."""
        cam = self.node("ShaderNodeCameraData")
        geo = self.node("ShaderNodeNewGeometry")
        cos = self.m("ABSOLUTE", self.v("DOT_PRODUCT", geo.outputs["Incoming"], geo.outputs["Normal"], out=1))
        cos = self.m("MAXIMUM", cos, 0.04)
        return self.m("DIVIDE", self.m("MULTIPLY", cam.outputs["View Distance"], px_rad), cos)


def _lin(hexcol):
    return core.hex_rgba(hexcol)[:3]


# ================================================================ shared sky function + aerial perspective
def _sky_brightness(s):
    pal = _palette(clock.m_at(s.mid))
    return pal, pal["bright"] * 2.0 ** (-_exposure(s)) * SKY_GAIN.get(s.id, 1.0)


def _sky_group(s):
    """Shader node group WLD_SkyFn: Dir -> sky colour (gradient + sun glow, no disc, no cirrus), scene-linear,
    already compensated for the shot's exposure. Used by the world AND by the ground/ridge shaders for aerial
    perspective, so the far plain fades into exactly the sky colour above it."""
    pal, br = _sky_brightness(s)
    g = bpy.data.node_groups.new("WLD_SkyFn", "ShaderNodeTree")
    g.interface.new_socket("Dir", in_out="INPUT", socket_type="NodeSocketVector")
    g.interface.new_socket("Color", in_out="OUTPUT", socket_type="NodeSocketColor")
    nb = NB(g)
    gi = nb.node("NodeGroupInput")
    go = nb.node("NodeGroupOutput")
    D = nb.v("NORMALIZE", gi.outputs["Dir"])
    dx, dy, dz = nb.xyz(D)
    dzc = nb.m("MINIMUM", nb.m("MAXIMUM", dz, -1.0), 1.0)
    el = nb.m("DEGREES", nb.m("ARCSINE", dzc))
    elp = nb.m("MAXIMUM", el, 0.0)
    er = math.radians(clock.e(clock.m_at(s.mid)))
    S = (-math.cos(er), 0.0, math.sin(er))
    dist = nb.v("DISTANCE", D, S, out=1)
    gdeg = nb.m("DEGREES", nb.m("MULTIPLY", nb.m("ARCSINE", nb.m("MINIMUM", nb.m("MULTIPLY", dist, 0.5), 1.0)), 2.0))
    hl = nb.m("SQRT", nb.m("ADD", nb.m("MULTIPLY", dx, dx), nb.m("ADD", nb.m("MULTIPLY", dy, dy), 1e-6)))
    wst = nb.m("DIVIDE", nb.m("MULTIPLY", dx, -1.0), hl)
    tW = nb.sstep(-0.45, 0.95, wst)
    f = nb.m("SQRT", nb.m("MINIMUM", nb.m("DIVIDE", elp, 60.0), 1.0))

    def fpos(deg):
        return math.sqrt(deg / 60.0)

    rE = nb.ramp([(0.0, (*pal["lowE"], 1)), (fpos(1.2), (*pal["lowE"], 1)), (fpos(3.5), (*pal["belt"], 1)),
                  (fpos(6.5), (*pal["belt"], 1)), (fpos(13.0), (*pal["upE"], 1)), (fpos(42.0), (*pal["zen"], 1)),
                  (1.0, (*pal["zen"], 1))], f)
    rW = nb.ramp([(0.0, (*pal["horW"], 1)), (fpos(2.5), (*pal["horW"], 1)), (fpos(7.0), (*pal["midW"], 1)),
                  (fpos(20.0), (*pal["upW"], 1)), (fpos(50.0), (*pal["zen"], 1)), (1.0, (*pal["zen"], 1))], f)
    base = nb.mixc(tW, rE, rW)
    # bright haze layer hugging the horizon all round (aerosol), strongest towards the sun
    hz = nb.m("MULTIPLY", nb.m("EXPONENT", nb.m("DIVIDE", elp, -1.3)), nb.m("ADD", 0.10, nb.m("MULTIPLY", tW, 0.12)))
    hzc = nb.mixc(tW, tuple(min(1.0, 1.3 * c) for c in pal["lowE"]), pal["horW"])
    base = nb.cadd(base, nb.cmul(hzc, hz))
    base = nb.cmul(base, br)
    g1 = nb.m("EXPONENT", nb.m("DIVIDE", gdeg, -2.2))
    g2 = nb.m("EXPONENT", nb.m("DIVIDE", gdeg, -11.0))
    g3 = nb.m("MULTIPLY", nb.m("EXPONENT", nb.m("DIVIDE", gdeg, -40.0)), nb.m("EXPONENT", nb.m("DIVIDE", elp, -5.0)))
    gl = nb.m("ADD", nb.m("MULTIPLY", g1, 0.95), nb.m("ADD", nb.m("MULTIPLY", g2, 0.38), nb.m("MULTIPLY", g3, 0.3)))
    sky = nb.cadd(base, nb.cmul(pal["glow"], nb.m("MULTIPLY", gl, br)))
    nb._in(go.inputs["Color"], sky)
    return g


def _group_node(nb, group):
    nd = nb.t.nodes.new("ShaderNodeGroup")
    nd.node_tree = group
    return nd


def _ap(nb, ap):
    """Aerial perspective for an opaque ground shader beyond the volume range.
    Returns (T, haze): shade with albedo*T and add emission haze*(1-T)."""
    cam = nb.node("ShaderNodeCameraData")
    geo = nb.node("ShaderNodeNewGeometry")
    ix, iy, iz = nb.xyz(geo.outputs["Incoming"])
    D = nb.comb(nb.m("MULTIPLY", ix, -1.0), nb.m("MULTIPLY", iy, -1.0),
                nb.m("MAXIMUM", nb.m("MULTIPLY", iz, -1.0), ap.get("el_min", 0.012)))
    gn = _group_node(nb, ap["group"])
    nb._in(gn.inputs["Dir"], D)
    d = nb.m("MAXIMUM", nb.m("SUBTRACT", cam.outputs["View Distance"], ap["d0"]), 0.0)
    T = nb.m("EXPONENT", nb.m("MULTIPLY", d, -ap["k_eff"]))
    haze = nb.cmul(gn.outputs["Color"], ap.get("gain", AP_GAIN))
    return T, haze


def _ap_params(s, cams, group):
    """k_eff = 0.0012 k * mean density factor of a straight path from the camera height down to the ground."""
    k = shots.ACTS[s.act]["k"]
    h = float(np.mean([max(c["loc"][2] - float(_plain_z(c["loc"][0], c["loc"][1])), 0.5) for c in cams]))
    g = (90.0 / h) * (1.0 - math.exp(-h / 90.0))
    return dict(group=group, k_eff=0.0012 * k * g, d0=float(min(1500.0, s.vol_end)), h=h)


# ================================================================ materials
def _mat_salt(px_rad, ap, name="M_WLD_Salt"):
    """Salt crust of the plain (BIBLE 2.2: detail by bump only).
    Pale crust with very low-contrast macro tone, sparse moist patches, the polygon pressure-ridge network
    (2-3 m cells) and hairline cracks faded by pixel footprint, faint wind streaks, grain. Shading normal pulled
    towards +Z (FLATTEN_N). Aerial perspective beyond the volume range fades it into the sky's horizon colour."""
    mat = bpy.data.materials.new(name)
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    bsdf = nb.node("ShaderNodeBsdfPrincipled")
    geo = nb.node("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    px, py, pz = nb.xyz(P)
    fp = nb.footprint(px_rad)

    def fade(lam):
        return nb.m("SUBTRACT", 1.0, nb.sstep(0.08 * lam, 0.4 * lam, fp))

    wob = nb.v("ADD", P, nb.v("SCALE", nb.noise(P, scale=1 / 7.0, detail=2.0, out="Color"), scale=1.6))
    macro = nb.noise(P, scale=1 / 650.0, detail=3.0, rough=0.5)
    zone = nb.noise(P, scale=1 / 2200.0, detail=2.0, rough=0.5)
    moist = nb.noise(P, scale=1 / 140.0, detail=4.0, rough=0.62)
    streak = nb.noise(nb.comb(nb.m("MULTIPLY", px, 1 / 380.0), nb.m("MULTIPLY", py, 1 / 9.0), 0.0),
                      scale=1.0, detail=5.0, rough=0.6)
    poly = nb.voronoi(wob, scale=1 / 2.6, feature="DISTANCE_TO_EDGE", rand=0.9)
    cell = nb.voronoi(wob, scale=1 / 2.6, feature="F1", rand=0.9, out="Color")
    crk = nb.voronoi(P, scale=1 / 0.8, feature="DISTANCE_TO_EDGE", rand=1.0)
    grain = nb.noise(P, scale=7.0, detail=3.0, rough=0.6)
    ridge = nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 0.075, poly))        # pressure ridges ~0.25 m wide
    crack = nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 0.03, crk))
    c1, c2, c3 = nb.xyz(cell)
    # --- colour
    c_salt = _lin("#D6CFC2")
    c_warm = _lin("#CFC5B4")
    c_moist = _lin("#A99E8F")
    c_fresh = _lin("#E2DCD0")
    base = nb.mixc(nb.sstep(0.3, 0.7, macro), c_warm, c_salt)
    base = nb.mixc(nb.m("MULTIPLY", nb.sstep(0.45, 0.62, zone), 0.35), base, c_fresh)
    mo = nb.m("MULTIPLY", nb.sstep(0.58, 0.72, moist), 0.6)
    base = nb.mixc(mo, base, c_moist)
    dwob = nb.v("ADD", P, nb.v("SCALE", nb.noise(P, scale=1 / 90.0, detail=3.0, out="Color"), scale=70.0))
    chan = nb.voronoi(dwob, scale=1 / 260.0, feature="DISTANCE_TO_EDGE", rand=1.0)
    chan = nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 0.011, chan))
    chan = nb.m("MULTIPLY", chan, nb.sstep(0.45, 0.62, nb.noise(P, scale=1 / 500.0, detail=2.0)))
    base = nb.mixc(nb.m("MULTIPLY", chan, 0.3), base, _lin("#A4998A"))
    base = nb.mixc(nb.m("MULTIPLY", nb.sstep(0.56, 0.78, streak), 0.35), base, c_fresh)
    # per-cell tone (visible only where the cells resolve)
    ct = nb.m("ADD", 1.0, nb.m("MULTIPLY", nb.m("SUBTRACT", c1, 0.5), nb.m("MULTIPLY", fade(2.6), 0.07)))
    base = nb.cmul(base, ct)
    base = nb.mixc(nb.m("MULTIPLY", ridge, nb.m("MULTIPLY", fade(2.6), 0.55)), base, c_fresh)
    base = nb.mixc(nb.m("MULTIPLY", crack, nb.m("MULTIPLY", fade(0.8), 0.3)), base, _lin("#8F8577"))
    base = nb.cmul(base, nb.m("ADD", 0.95, nb.m("MULTIPLY", grain, 0.1)))
    # --- bump (heights in m, tiny: the low sun must not break up the long shadows)
    h = nb.m("MULTIPLY", ridge, nb.m("MULTIPLY", fade(2.6), 0.0012))
    h = nb.m("SUBTRACT", h, nb.m("MULTIPLY", crack, nb.m("MULTIPLY", fade(0.8), 0.0006)))
    h = nb.m("ADD", h, nb.m("MULTIPLY", grain, nb.m("MULTIPLY", fade(0.15), 0.0004)))
    nflat = nb.v("NORMALIZE", nb.mixv(FLATTEN_N, geo.outputs["Normal"], (0.0, 0.0, 1.0)))
    bump = nb.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 1.0
    nb._in(bump.inputs["Height"], h)
    nb._in(bump.inputs["Normal"], nflat)
    # --- aerial perspective
    T, haze = _ap(nb, ap)
    nb._in(bsdf.inputs["Base Color"], nb.cmul(base, T))
    nb._in(bsdf.inputs["Roughness"], nb.m("ADD", 0.86, nb.m("MULTIPLY", mo, 0.06)))
    nb._in(bsdf.inputs["Specular IOR Level"], nb.m("MULTIPLY", T, 0.25))
    nb._in(bsdf.inputs["Normal"], bump.outputs["Normal"])
    nb._in(bsdf.inputs["Emission Color"], nb.cmul(haze, nb.m("SUBTRACT", 1.0, T)))
    bsdf.inputs["Emission Strength"].default_value = 1.0
    nb._in(out.inputs["Surface"], bsdf.outputs["BSDF"])
    return mat


def _tip_x(tip, f):
    """Analytic shadow tip X of tip['name'] at global frame f (the sun elevation WLD_Sun is keyed with)."""
    x = clock.party_xy(tip["name"], f)[0]
    return x + tip["h"] / math.tan(math.radians(clock.sun_state(clock.m_at(f)).e_deg))


def _mat_paving(px_rad, gate_lvl0, tip=None):
    """Hex paving (1.2 m across flats) as a pure shader pattern on a flat surface: joints 2.8 cm with violet
    glow, per-stone colour/roughness and a per-stone shading tilt (analytic normal, no geometry), 1 cm bevel
    (bump), salt drifts at the west edge, kerb ring r 68.8-70.
    r3 (W2): cream salt-stone albedo (PAVE_WARM/COOL, ~10 % brighter, yellow-leaning so the sun-only band reads gold),
    stronger per-stone value spread with a few darker old and salt-crusted stones, a wider dark joint line for
    legibility from 50-165 m (the glow keeps the physical joint width), wind-laid salt drift tongues over the paving,
    per-stone tilt +-TILT_RAD. Still flat: the long low-sun shadows stay clean."""
    mat = bpy.data.materials.new("M_WLD_Paving")
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    bsdf = nb.node("ShaderNodeBsdfPrincipled")
    geo = nb.node("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    px, py, pz = nb.xyz(P)
    fp = nb.footprint(px_rad)
    TILE = 1.2
    JW = 0.014                    # joint half-width (m)
    # --- hex lattice (flat sides facing +-X), positive coordinates for fmod
    hx = nb.m("ADD", nb.m("DIVIDE", px, TILE), 1000.0)
    hy = nb.m("ADD", nb.m("DIVIDE", py, TILE), 1000.0 * SQ3)
    p = nb.comb(hx, hy, 0.0)
    rr = (1.0, SQ3, 1.0)
    hh = (0.5, SQ3 / 2.0, 0.0)
    a = nb.v("SUBTRACT", nb.v("MODULO", p, rr), hh)
    b = nb.v("SUBTRACT", nb.v("MODULO", nb.v("SUBTRACT", p, hh), rr), hh)
    da = nb.v("DOT_PRODUCT", a, a, out=1)
    db = nb.v("DOT_PRODUCT", b, b, out=1)
    sel = nb.m("LESS_THAN", da, db)
    gv = nb.mixv(sel, b, a)
    cid = nb.v("SUBTRACT", p, gv)
    cid = nb.v("SNAP", nb.v("ADD", cid, (0.25, SQ3 / 4.0, 0.0)), (0.5, SQ3 / 2.0, 1.0))
    gx, gy, _ = nb.xyz(gv)
    ax, ay = nb.m("ABSOLUTE", gx), nb.m("ABSOLUTE", gy)
    hd = nb.m("MAXIMUM", ax, nb.m("ADD", nb.m("MULTIPLY", ax, 0.5), nb.m("MULTIPLY", ay, SQ3 / 2.0)))
    de_hex = nb.m("MULTIPLY", nb.m("SUBTRACT", 0.5, hd), TILE)
    # --- kerb ring along the arc (2.0 m curved stones, 1.2 m deep)
    rx = nb.m("SUBTRACT", px, PLAZA_C[0])
    rlen = nb.v("LENGTH", nb.comb(rx, py, 0.0), out=1)
    d_arc = nb.m("SUBTRACT", PLAZA_R, rlen)
    kerb = nb.m("LESS_THAN", d_arc, 1.2)
    th = nb.m("ARCTAN2", py, nb.m("MULTIPLY", rx, -1.0))
    s_k = nb.m("ADD", nb.m("MULTIPLY", th, (PLAZA_R - 0.6) / 2.0), 0.5)
    fr = nb.m("FRACT", s_k)
    dj = nb.m("MULTIPLY", nb.m("SUBTRACT", 0.5, nb.m("ABSOLUTE", nb.m("SUBTRACT", fr, 0.5))), 2.0)
    de_k = nb.m("MINIMUM", dj, nb.m("SUBTRACT", 1.2, d_arc))
    de_t = nb.m("MINIMUM", de_hex, nb.m("ABSOLUTE", nb.m("SUBTRACT", d_arc, 1.2)))
    de = nb.mixf(kerb, de_t, de_k)
    kid = nb.comb(nb.m("FLOOR", s_k), 777.0, 0.0)
    sid = nb.mixv(kerb, cid, kid)
    rnd = nb.white(sid, out="Value")
    rc = nb.white(nb.v("ADD", sid, (13.7, 5.1, 2.3)), out="Color")
    r1, r2, r3 = nb.xyz(rc)
    rc2 = nb.white(nb.v("ADD", sid, (-7.9, 31.3, 4.4)), out="Color")
    q1, q2, q3 = nb.xyz(rc2)
    # --- joints (energy-preserving filter so they neither alias nor bloat at distance); jm drives the violet
    # glow (physical joint area, so the black fingers stay black)
    aa = nb.m("MAXIMUM", nb.m("MULTIPLY", fp, 0.6), 0.0012)
    jm = nb.m("SUBTRACT", 1.0, nb.sstep(nb.m("SUBTRACT", JW, aa), nb.m("ADD", JW, aa), de))
    wfac = nb.m("DIVIDE", 2 * JW, nb.m("ADD", 2 * JW, nb.m("MULTIPLY", fp, 1.2)))
    jm = nb.m("MULTIPLY", jm, nb.m("MINIMUM", 1.0, nb.m("MULTIPLY", wfac, 1.0)))
    # r3 (W2): legibility mask for the dark joint line: grime-filled joint + the shaded lip of the stone, wider
    # than the open joint and only partly energy-filtered, so the hex pattern still reads from 50-165 m
    jd = nb.m("SUBTRACT", 1.0, nb.sstep(nb.m("SUBTRACT", JW_D, aa), nb.m("ADD", JW_D, aa), de))
    wfd = nb.m("DIVIDE", 2 * JW_D, nb.m("ADD", 2 * JW_D, nb.m("MULTIPLY", fp, 1.2)))
    jd = nb.m("MULTIPLY", jd, nb.m("MINIMUM", 1.0, nb.m("MULTIPLY", wfd, JOINT_GAIN)))
    # --- salt: drifts blown in from the plain at the west edge + wind-laid drift tongues (+X) over the paving,
    # clustered (some areas swept clean); drifts fill the joints
    dn = nb.noise(P, scale=0.55, detail=4.0, rough=0.6)
    drift = nb.m("MULTIPLY", nb.m("SUBTRACT", 1.0, nb.sstep(0.3, 6.5, d_arc)),
                 nb.sstep(0.32, 0.62, nb.m("ADD", dn, nb.m("MULTIPLY", nb.m("SUBTRACT", 6.5, d_arc), 0.04))))
    st = nb.noise(nb.comb(nb.m("MULTIPLY", px, 1 / 7.0), nb.m("MULTIPLY", py, 1 / 2.4), 0.0), scale=1.0, detail=4.0,
                  rough=0.58)
    clus = nb.noise(P, scale=1 / 38.0, detail=2.0)
    tongue = nb.sstep(0.55, 0.7, nb.m("ADD", st, nb.m("MULTIPLY", nb.m("SUBTRACT", clus, 0.5), 0.5)))
    edge = nb.noise(P, scale=1.7, detail=3.0)                    # ragged drift edges
    tongue = nb.m("MULTIPLY", tongue, nb.sstep(0.25, 0.55, nb.m("ADD", edge, nb.m("MULTIPLY", tongue, 0.4))))
    drift = nb.m("MAXIMUM", drift, nb.m("MULTIPLY", tongue, SALT_DRIFT))
    # --- stone colour: cream salt-stone (yellow-leaning so the 2100-2300 K sun gives gold, not mud), strong
    # per-stone value / hue variation, darker old stones, salt-crusted stones
    warm = _lin(PAVE_WARM)
    cool = _lin(PAVE_COOL)
    base = nb.mixc(r1, warm, cool)
    base = nb.cmul(base, nb.m("ADD", 1.0 - PAVE_VAR, nb.m("MULTIPLY", rnd, 1.6 * PAVE_VAR)))
    dark = nb.m("SUBTRACT", 1.0, nb.sstep(0.05, 0.06, q1))                                # ~5% older, darker stones
    base = nb.mixc(nb.m("MULTIPLY", dark, 0.45), base, nb.cmul(_lin("#A89A82"), nb.m("ADD", 0.85, nb.m("MULTIPLY", q2, 0.3))))
    crust = nb.sstep(0.93, 0.94, q1)                                                       # ~6% salt-crusted
    base = nb.mixc(nb.m("MULTIPLY", crust, 0.45), base, _lin("#E4DED2"))
    base = nb.mixc(nb.m("MULTIPLY", nb.sstep(0.994, 0.996, r2), 0.6), base, _lin("#A9A195"))   # rare replaced stones
    base = nb.mixc(kerb, base, nb.cmul(_lin("#A39B90"), nb.m("ADD", 0.9, nb.m("MULTIPLY", rnd, 0.15))))
    grain = nb.noise(P, scale=9.0, detail=4.0, rough=0.65)
    stain = nb.noise(P, scale=0.11, detail=3.0, rough=0.55)
    base = nb.cmul(base, nb.m("ADD", 0.86, nb.m("ADD", nb.m("MULTIPLY", grain, 0.1), nb.m("MULTIPLY", stain, 0.16))))
    bloom = nb.m("MULTIPLY", nb.m("SUBTRACT", 1.0, nb.sstep(JW_D, JW_D + 0.05, de)), 0.10)   # salt at stone edges
    base = nb.mixc(bloom, base, _lin("#E2DCD0"))
    base = nb.mixc(nb.m("MULTIPLY", drift, 0.9), base, _lin(SALT_COL))
    mortar = nb.mixc(nb.sstep(0.3, 0.7, grain), _lin("#3E3934"), _lin("#55504A"))
    jvis = nb.m("MULTIPLY", nb.m("MULTIPLY", jd, 0.85), nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", drift, 0.9)))
    base = nb.mixc(jvis, base, mortar)
    # --- shading normal: per-stone planar tilt (analytic, so no bump spikes at the joints); under a 1.5-2.3 deg
    # sun +-TILT_RAD changes the irradiance stone by stone by roughly +-12 % (raking light on old paving).
    # Shading only: the surface stays flat, the long shadows stay clean.
    tsx = nb.m("MULTIPLY", nb.m("SUBTRACT", q2, 0.5), -2.0 * TILT_RAD)
    tsy = nb.m("MULTIPLY", nb.m("SUBTRACT", q3, 0.5), -2.0 * TILT_RAD)
    tn = nb.v("NORMALIZE", nb.comb(nb.mixf(kerb, tsx, 0.0), nb.mixf(kerb, tsy, 0.0), 1.0))
    # bump: 1 cm bevel into the joint, fine grain
    bev = nb.m("MULTIPLY", nb.sstep(JW, JW + 0.010, de), 0.0004)
    hgt = nb.m("ADD", bev, nb.m("MULTIPLY", grain, 0.0005))
    bump = nb.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 1.0
    bump.inputs["Distance"].default_value = 1.0
    nb._in(bump.inputs["Height"], hgt)
    nb._in(bump.inputs["Normal"], tn)
    # --- joint glow: 0.6 * fire_share * pulse * gate level, #5B3A9E
    fs = nb.attr("wc_fire_share")
    pu = nb.attr("wc_pulse")
    lvl = nb.val(gate_lvl0, name="GateLvl")
    glow = nb.m("MULTIPLY", nb.m("MULTIPLY", nb.m("MULTIPLY", fs, pu), 0.6), lvl)
    glow = nb.m("MULTIPLY", glow, nb.m("MULTIPLY", jm, nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", drift, 0.8))))
    # not a neon grid: the glow pools unevenly along the joints (salt-choked stretches stay dark)
    gmod = nb.m("ADD", 0.35, nb.m("MULTIPLY", nb.sstep(0.3, 0.7, nb.noise(P, scale=0.35, detail=3.0)), 0.9))
    glow = nb.m("MULTIPLY", glow, gmod)
    spec = 0.15
    if tip:
        # analytic finger tip (TIP_SHOT): black albedo + no specular inside the stripe, like the umbra beside it
        tx = nb.val(0.0, name="TipX")
        dx = nb.m("SUBTRACT", px, tx)
        along = nb.m("MULTIPLY", nb.sstep(-tip["back"], -tip["back"] + tip["ramp_back"], dx),
                     nb.m("SUBTRACT", 1.0, nb.sstep(tip["black"], tip["fade"], dx)))
        # the edges wander +-edge m (static in the ground, ~0.3 m wavelength) like the shadow map's own edges
        dy = nb.m("ABSOLUTE", nb.m("SUBTRACT", py, tip["y"]))
        en = nb.noise(nb.comb(px, nb.m("SIGN", nb.m("SUBTRACT", py, tip["y"])), 0.0), scale=3.3, detail=1.0)
        dy = nb.m("ADD", dy, nb.m("MULTIPLY", nb.m("SUBTRACT", en, 0.5), 4.0 * tip["edge"]))
        lat = nb.m("SUBTRACT", 1.0, nb.sstep(tip["half_w"] - tip["soft_w"], tip["half_w"] + tip["soft_w"], dy))
        keep = nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", along, lat))
        base = nb.cmul(base, keep)
        spec = nb.m("MULTIPLY", keep, 0.15)
    nb._in(bsdf.inputs["Base Color"], base)
    rough = nb.m("ADD", 0.7, nb.m("MULTIPLY", r3, 0.18))
    rough = nb.mixf(nb.m("MAXIMUM", jm, drift), rough, 0.95)
    nb._in(bsdf.inputs["Roughness"], rough)
    nb._in(bsdf.inputs["Specular IOR Level"], spec)
    nb._in(bsdf.inputs["Normal"], bump.outputs["Normal"])
    bsdf.inputs["Emission Color"].default_value = core.hex_rgba("#5B3A9E")
    nb._in(bsdf.inputs["Emission Strength"], glow)
    nb._in(out.inputs["Surface"], bsdf.outputs["BSDF"])
    return mat


def _mat_rock(px_rad, ap):
    """Canyon / Southspur rock: strata colours from the 'stratum' attribute (geometry layers), fractures,
    vertical varnish streaks, salt dust on up-facing ledges, caves (attribute 'cave') glowing violet."""
    mat = bpy.data.materials.new("M_WLD_Rock")
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    bsdf = nb.node("ShaderNodeBsdfPrincipled")
    geo = nb.node("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    N = geo.outputs["Normal"]
    px, py, pz = nb.xyz(P)
    nx, ny, nz = nb.xyz(N)
    warp = nb.m("ADD", nb.m("MULTIPLY", nb.noise(P, scale=1 / 45.0, detail=2.0), 3.0),
                nb.m("MULTIPLY", nb.noise(P, scale=1 / 6.0, detail=2.0), 0.5))
    strat = nb.attr("stratum", "GEOMETRY")
    zb0 = nb.m("ADD", pz, warp)
    zb = nb.m("DIVIDE", nb.m("ADD", zb0, nb.m("MULTIPLY", nb.m("SINE", nb.m("MULTIPLY", zb0, 0.21)), 1.3)), 2.3)
    lay = nb.m("ADD", nb.m("FLOOR", zb), nb.m("MULTIPLY", nb.m("FLOOR", nb.m("ADD", strat, 0.5)), 7.0))
    lr = nb.white(nb.comb(lay, 3.3, 1.7), out="Value")
    scol = nb.ramp([(0.0, core.hex_rgba("#544A4C")), (0.2, core.hex_rgba("#5C504C")),
                    (0.42, core.hex_rgba("#645650")), (0.6, core.hex_rgba("#5A4E4E")),
                    (0.8, core.hex_rgba("#6A5C54")), (1.0, core.hex_rgba("#706459"))], lr, interp="CONSTANT")
    # thin darker partings between beds
    part = nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 0.07, nb.m("FRACT", zb)))
    frac = nb.voronoi(P, scale=1 / 2.2, feature="F1", out="Color")
    fr1, fr2, _ = nb.xyz(frac)
    base = nb.cmul(scol, nb.m("ADD", 0.94, nb.m("MULTIPLY", fr1, 0.12)))
    base = nb.cmul(base, nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", part, 0.35)))
    streak = nb.noise(nb.comb(nb.m("MULTIPLY", px, 0.8), nb.m("MULTIPLY", py, 0.8), nb.m("MULTIPLY", pz, 0.04)),
                      scale=1.0, detail=4.0, rough=0.6)
    base = nb.cmul(base, nb.m("ADD", 0.78, nb.m("MULTIPLY", nb.sstep(0.35, 0.7, streak), 0.3)))
    grain = nb.noise(P, scale=2.5, detail=5.0, rough=0.65)
    base = nb.cmul(base, nb.m("ADD", 0.88, nb.m("MULTIPLY", grain, 0.24)))
    dust = nb.m("MULTIPLY", nb.sstep(0.7, 0.92, nz), nb.sstep(0.35, 0.6, nb.noise(P, scale=0.7, detail=3.0)))
    flat_top = nb.sstep(0.95, 0.995, nz)
    # mesa tops: salt crust with rock showing through in patches and along polygon cracks
    outc = nb.sstep(0.55, 0.7, nb.noise(P, scale=1 / 7.0, detail=4.0, rough=0.6))
    tcrk = nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 0.06, nb.voronoi(P, scale=1 / 3.2, feature="DISTANCE_TO_EDGE")))
    dust = nb.m("MAXIMUM", nb.m("MULTIPLY", dust, 0.8),
                nb.m("MULTIPLY", flat_top, nb.m("SUBTRACT", 1.0, nb.m("MAXIMUM", nb.m("MULTIPLY", outc, 0.8),
                                                                    nb.m("MULTIPLY", tcrk, 0.5)))))
    # dark desert varnish on the top few metres of the canyon walls (the west-facing far wall is the only rock the
    # low sun hits squarely; bare it would read as a white-hot line behind the King)
    varn = nb.m("MULTIPLY", nb.m("MULTIPLY", nb.sstep(-7.0, -1.5, pz), nb.m("SUBTRACT", 1.0, nb.sstep(0.0, 1.0, pz))),
                nb.m("SUBTRACT", 1.0, nb.sstep(0.45, 0.7, nz)))
    base = nb.cmul(base, nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", varn, 0.72)))
    dcol = nb.cmul(_lin("#C3BBAD"), nb.m("ADD", 0.9, nb.m("MULTIPLY", grain, 0.15)))
    base = nb.mixc(nb.m("MULTIPLY", dust, 0.9), base, dcol)
    cave = nb.attr("cave", "GEOMETRY")
    cv = nb.m("POWER", nb.m("MAXIMUM", cave, 0.0), 1.5)
    base = nb.mixc(nb.sstep(0.05, 0.5, cave), base, _lin("#0C0A12"))
    flick = nb.noise(P, scale=0.18, detail=2.0)
    pu = nb.attr("wc_pulse")
    glow = nb.m("MULTIPLY", cv, nb.m("ADD", 0.6, nb.m("ADD", nb.m("MULTIPLY", flick, 0.6), nb.m("MULTIPLY", pu, 0.25))))
    h = nb.m("ADD", nb.m("MULTIPLY", grain, 0.02), nb.m("MULTIPLY", nb.voronoi(P, scale=1 / 2.2, feature="DISTANCE_TO_EDGE"), 0.035))
    h = nb.m("MULTIPLY", h, nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", dust, 0.85)))
    bump = nb.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.8
    bump.inputs["Distance"].default_value = 1.0
    nb._in(bump.inputs["Height"], h)
    T, haze = _ap(nb, ap)
    nb._in(bsdf.inputs["Base Color"], nb.cmul(base, T))
    bsdf.inputs["Roughness"].default_value = 0.86
    nb._in(bsdf.inputs["Specular IOR Level"], nb.m("MULTIPLY", T, 0.35))
    nb._in(bsdf.inputs["Normal"], bump.outputs["Normal"])
    cave_e = nb.cmul(_lin("#7A4BD1"), nb.m("MULTIPLY", nb.m("MULTIPLY", glow, 3.0), T))
    nb._in(bsdf.inputs["Emission Color"], nb.cadd(cave_e, nb.cmul(haze, nb.m("SUBTRACT", 1.0, T))))
    bsdf.inputs["Emission Strength"].default_value = 1.0
    nb._in(out.inputs["Surface"], bsdf.outputs["BSDF"])
    return mat


def _mat_stone():
    mat = bpy.data.materials.new("M_WLD_Stone")
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    bsdf = nb.node("ShaderNodeBsdfPrincipled")
    geo = nb.node("ShaderNodeNewGeometry")
    P = geo.outputs["Position"]
    _, _, nz = nb.xyz(geo.outputs["Normal"])
    sr = nb.attr("srand", "GEOMETRY")
    base = nb.ramp([(0.0, core.hex_rgba("#3E3840")), (0.35, core.hex_rgba("#5C534C")),
                    (0.7, core.hex_rgba("#7A6E62")), (1.0, core.hex_rgba("#9A9184"))], sr)
    gr = nb.noise(P, scale=14.0, detail=4.0, rough=0.6)
    base = nb.cmul(base, nb.m("ADD", 0.8, nb.m("MULTIPLY", gr, 0.4)))
    crust = nb.m("MULTIPLY", nb.sstep(0.45, 0.85, nz), nb.sstep(0.35, 0.6, nb.noise(P, scale=6.0, detail=3.0)))
    base = nb.mixc(nb.m("MULTIPLY", crust, 0.8), base, _lin("#C9C2B5"))
    bump = nb.node("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.02
    nb._in(bump.inputs["Height"], gr)
    nb._in(bsdf.inputs["Base Color"], base)
    bsdf.inputs["Roughness"].default_value = 0.8
    nb._in(bsdf.inputs["Normal"], bump.outputs["Normal"])
    nb._in(out.inputs["Surface"], bsdf.outputs["BSDF"])
    return mat


def _mat_ridge(name, col_hex, rim_k, ap, haze_amt):
    """Emission-only silhouette (its east face never sees the sun): base colour mixed with the sky's own
    horizon colour behind it (aerial perspective, more towards the foot), a thin warm rim right under the
    crest when the sun sits just behind it (rim_k from the shot's sun elevation, strongest near Y=0)."""
    mat = bpy.data.materials.new(name)
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    em = nb.node("ShaderNodeEmission")
    below = nb.attr("below", "GEOMETRY")
    geo = nb.node("ShaderNodeNewGeometry")
    px, py, pz = nb.xyz(geo.outputs["Position"])
    gn = _group_node(nb, ap["group"])
    ix, iy, iz = nb.xyz(geo.outputs["Incoming"])
    nb._in(gn.inputs["Dir"], nb.comb(nb.m("MULTIPLY", ix, -1.0), nb.m("MULTIPLY", iy, -1.0), 0.02))
    hz0 = gn.outputs["Color"]
    lum = nb.node("ShaderNodeRGBToBW")
    nb._in(lum.inputs[0], hz0)
    haze = nb.cmul(hz0, nb.m("DIVIDE", 1.0, nb.m("ADD", 1.0, nb.m("MULTIPLY", lum.outputs[0], 0.8))))
    haze = nb.mixc(0.5, haze, nb.cmul((0.75, 0.68, 1.0), nb.m("DIVIDE", lum.outputs[0], nb.m("ADD", 1.0, nb.m("MULTIPLY", lum.outputs[0], 0.8)))))
    foot = nb.sstep(0.0, 1.0, nb.m("DIVIDE", below, nb.m("ADD", pz, nb.m("ADD", below, 1.0))))
    amt = nb.m("MINIMUM", nb.m("ADD", haze_amt, nb.m("MULTIPLY", foot, 0.12)), 0.95)
    # faint vertical gullies so the face is not a flat fill
    gul = nb.noise(nb.comb(nb.m("MULTIPLY", py, 1 / 160.0), nb.m("MULTIPLY", pz, 1 / 900.0), 0.0), scale=1.0, detail=4.0)
    base = nb.cmul(_lin(col_hex), nb.m("ADD", 0.85, nb.m("MULTIPLY", gul, 0.3)))
    c = nb.mixc(amt, base, haze)
    rim = nb.m("MULTIPLY", nb.m("EXPONENT", nb.m("MULTIPLY", below, -1.0 / 1.6)),
               nb.m("EXPONENT", nb.m("MULTIPLY", nb.m("ABSOLUTE", py), -1.0 / 700.0)))
    rim = nb.m("MULTIPLY", rim, rim_k)
    c = nb.cadd(c, nb.cmul(_lin("#FFB070"), rim))
    nb._in(em.inputs["Color"], c)
    em.inputs["Strength"].default_value = 1.0
    nb._in(out.inputs["Surface"], em.outputs[0])
    return mat


def _mat_fog(k, tint, glow_col, absorb=0.0, glow=HAZE_GLOW):
    """Height fog rho(z) = 0.0012 k exp(-z/90) (1/3 inside the plaza X > -10), VolumeScatter g=0.6, plus a
    volume emission rho * HAZE_GLOW * horizon colour standing in for the skylight the haze scatters (keeps
    far views luminous instead of grey; converges to the sky's horizon colour like real aerial perspective)."""
    mat = bpy.data.materials.new("M_WLD_Fog")
    nb = NB(mat.node_tree)
    out = nb.node("ShaderNodeOutputMaterial")
    geo = nb.node("ShaderNodeNewGeometry")
    px, _, pz = nb.xyz(geo.outputs["Position"])
    zc = nb.m("MAXIMUM", pz, -200.0)
    dens = nb.m("MULTIPLY", nb.m("EXPONENT", nb.m("MULTIPLY", zc, -1.0 / 90.0)), 0.0012 * k)
    plaza = nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", nb.sstep(-12.0, -8.0, px), 2.0 / 3.0))
    dens = nb.m("MULTIPLY", dens, plaza)
    sc = nb.node("ShaderNodeVolumeScatter")
    nb._in(sc.inputs["Color"], tint)
    nb._in(sc.inputs["Density"], dens)
    sc.inputs["Anisotropy"].default_value = 0.6
    em = nb.node("ShaderNodeEmission")
    nb._in(em.inputs["Color"], tuple(float(c) for c in glow_col))
    nb._in(em.inputs["Strength"], nb.m("MULTIPLY", dens, glow))
    add = nb.node("ShaderNodeAddShader")
    nb._in(add.inputs[0], sc.outputs[0])
    nb._in(add.inputs[1], em.outputs[0])
    vol = add.outputs[0]
    if absorb > 0:
        ab = nb.node("ShaderNodeVolumeAbsorption")
        nb._in(ab.inputs["Color"], (0.55, 0.45, 0.38))
        nb._in(ab.inputs["Density"], nb.m("MULTIPLY", dens, absorb))
        add2 = nb.node("ShaderNodeAddShader")
        nb._in(add2.inputs[0], vol)
        nb._in(add2.inputs[1], ab.outputs[0])
        vol = add2.outputs[0]
    nb._in(out.inputs["Volume"], vol)
    return mat


# ================================================================ terrain (salt plain clipmap)
def _terrain(cams, col, mat):
    t0 = time.time()
    cxy = np.mean([c["loc"][:2] for c in cams], axis=0)
    V, Q = [], []
    nv = 0
    prev = None
    L = 10
    for i in range(L):
        s = float(2 ** i)
        R = 64.0 * 2 ** i
        cx = math.floor(cxy[0] / (2 * s) + 0.5) * 2 * s
        cy = math.floor(cxy[1] / (2 * s) + 0.5) * 2 * s
        xs = np.arange(cx - R, cx + R + 0.5 * s, s)
        ys = np.arange(cy - R, cy + R + 0.5 * s, s)
        nx, ny = len(xs), len(ys)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        X0, Y0 = gx.ravel(), gy.ravel()
        dx, dy = X0 - CASTLE_C[0], Y0 - CASTLE_C[1]
        rc = np.hypot(dx, dy)
        sn = rc < R_SNAP
        kk = np.where(sn, R_SNAP / np.maximum(rc, 1e-6), 1.0)
        X, Y = CASTLE_C[0] + dx * kk, CASTLE_C[1] + dy * kk
        Z = _plain_z(X, Y)
        inp = _in_plaza(X, Y)
        Z = np.where(inp, PLAZA_SINK, Z)
        if i < L - 1:                       # T-junctions: odd boundary vertices on the coarse edge
            Zg = Z.reshape(nx, ny)
            Zg[1:-1:2, 0] = 0.5 * (Zg[0:-2:2, 0] + Zg[2::2, 0])
            Zg[1:-1:2, -1] = 0.5 * (Zg[0:-2:2, -1] + Zg[2::2, -1])
            Zg[0, 1:-1:2] = 0.5 * (Zg[0, 0:-2:2] + Zg[0, 2::2])
            Zg[-1, 1:-1:2] = 0.5 * (Zg[-1, 0:-2:2] + Zg[-1, 2::2])
            Z = Zg.ravel()
        idx = np.arange(nx * ny).reshape(nx, ny)
        q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
        qx = (gx[:-1, :-1] + 0.5 * s).ravel()
        qy = (gy[:-1, :-1] + 0.5 * s).ravel()
        keep = np.ones(len(q), bool)
        if prev is not None:
            keep &= ~((qx > prev[0]) & (qx < prev[1]) & (qy > prev[2]) & (qy < prev[3]))
        keep &= ~sn[q].all(1)
        keep &= ~inp[q].all(1)
        ins = (X0 > SPUR_INNER[0]) & (X0 < SPUR_INNER[1]) & (Y0 > SPUR_INNER[2]) & (Y0 < SPUR_INNER[3])
        keep &= ~ins[q].all(1)
        P = np.stack([X, Y, Z], 1)
        vv = _vis(P, cams)
        qc = np.stack([qx, qy, _plain_z(qx, qy)], 1)
        keep &= vv[q].any(1) | _vis(qc, cams)
        q = q[keep]
        if len(q):
            used = np.unique(q)
            remap = np.full(nx * ny, -1, np.int64)
            remap[used] = np.arange(len(used))
            V.append(P[used])
            Q.append(remap[q] + nv)
            nv += len(used)
        prev = (cx - R, cx + R, cy - R, cy + R)
    V = np.concatenate(V)
    Q = np.concatenate(Q)
    ob = _mesh("WLD_Terrain", V, Q, col, mats=(mat,))
    _no_shadow(ob)
    log(f"terrain {len(V)} verts {len(Q)} quads {time.time() - t0:.1f}s")
    return ob


# ================================================================ canyon ring + mesa
def _strata_table(rng, z_top=0.0, z_bot=-200.0):
    b = [z_top]
    while b[-1] > z_bot:
        b.append(b[-1] - rng.uniform(4.0, 13.0))
    b = np.array(b)
    off = rng.uniform(-1.7, 1.7, len(b))
    slope = rng.uniform(-0.9, 0.9, len(b))
    return b, off, slope


def _strata(z, table):
    b, off, slope = table
    i = np.clip(np.searchsorted(-b, -z, side="right") - 1, 0, len(b) - 2)
    u = (b[i] - z) / (b[i] - b[i + 1])
    return off[i] + slope[i] * (u - 0.5), i + u * 0.0


def _caves(rng):
    """(theta_deg, z_c, half_w, half_h, depth, wall) — a few placed where S10/S11 look."""
    fixed = [(176.0, -128.0, 6.0, 6.5, 6.0, "in"), (183.5, -152.0, 4.5, 5.0, 5.0, "in"),
             (171.0, -96.0, 3.5, 4.0, 4.0, "in"), (188.0, -70.0, 5.0, 4.5, 5.0, "in"),
             (186.0, -140.0, 5.0, 6.0, 5.0, "out"), (174.0, -110.0, 4.0, 4.5, 4.0, "out"),
             (158.0, -45.0, 5.0, 5.5, 5.0, "in"), (150.0, -32.0, 3.5, 4.0, 4.0, "in"),
             (165.0, -60.0, 6.0, 5.0, 6.0, "in"), (196.0, -36.0, 4.0, 3.5, 4.0, "in")]
    out = list(fixed)
    for _ in range(34):
        out.append((rng.uniform(0, 360), rng.uniform(-168, -24), rng.uniform(2.5, 8.0), rng.uniform(2.5, 6.5),
                    rng.uniform(3.0, 8.0), "in" if rng.random() < 0.5 else "out"))
    return out


def _canyon(col, m_rock, m_salt):
    t0 = time.time()
    rng = np.random.default_rng(SEED + 11)
    C = clock.CANYON
    rin, rout, fl, wall = C["r_in"], C["r_out"], C["floor"], C["wall"]
    NT = 960
    th = np.linspace(0.0, 2 * math.pi, NT, endpoint=False)
    rows = []                                   # (r_base, z_base, kind)
    for r in (165.0, 180.0, 195.0, 210.0, 225.0, 238.0, 248.0, 254.0, 258.0):
        rows.append((r, 0.0, "top"))
    zw = np.concatenate([[0.0, -0.7, -2.0], np.arange(-4.5, -166.0, -2.6), [-166.0]])
    for z in zw:
        rows.append((rin + wall * (-z) / (-fl), z, "in"))
    for r in (271.0, 274.0, 277.5, 281.0, 284.0, 289.0, 295.0, 301.0, 306.0, 309.0, 312.5, 316.0, 319.0):
        if r < 284:
            z = fl + 13.0 * ((284.0 - r) / 13.0) ** 1.6
        elif r > 306:
            z = fl + 13.0 * ((r - 306.0) / 13.0) ** 1.6
        else:
            z = fl
        rows.append((r, z, "floor"))
    for z in zw[::-1]:
        rows.append((rout - wall * (-z) / (-fl), z, "out"))
    for r in (331.5, 334.0, 338.0, 344.0, 352.0, R_APRON):
        rows.append((r, 0.0, "apron"))
    K = len(rows)
    rb = np.array([r for r, _, _ in rows])[:, None] * np.ones((1, NT))
    zb = np.array([z for _, z, _ in rows])[:, None] * np.ones((1, NT))
    kind = [k for _, _, k in rows]
    TH = np.ones((K, 1)) * th[None, :]
    R = rb.copy()
    Z = zb.copy()
    cave = np.zeros((K, NT))
    stratum = np.zeros((K, NT))
    caves = _caves(rng)
    tabs = {"in": _strata_table(rng), "out": _strata_table(rng)}
    for side in ("in", "out"):
        ks = np.array([i for i, k in enumerate(kind) if k == side])
        z = zb[ks]
        r0 = rb[ks]
        s = TH[ks] * r0
        d, lay = _strata(z, tabs[side])
        b = tabs[side][0]
        stratum[ks] = np.clip(np.searchsorted(-b, -z, side="right") - 1, 0, len(b) - 2)
        d = d + 2.2 * fbm(s / 22.0, z / 26.0, 3, SEED + (1 if side == "in" else 2)) \
            + 0.6 * fbm(s / 6.0, z / 7.0, 2, SEED + (3 if side == "in" else 4))
        d = d * _sm(0.0, 5.0, -z)
        cv = np.zeros_like(d)
        for (tc, zc, hw, hh, dep, w) in caves:
            if w != side:
                continue
            dth = (TH[ks] - math.radians(tc) + math.pi) % (2 * math.pi) - math.pi
            q = (dth * r0 / hw) ** 2 + ((z - zc) / hh) ** 2
            mask = np.clip(1.0 - q, 0.0, 1.0)
            d = d - dep * np.sqrt(mask)
            cv = np.maximum(cv, _sm(0.0, 0.55, 1.0 - q))
        cave[ks] = cv
        R[ks] = r0 + d if side == "in" else r0 - d
    kf = np.array([i for i, k in enumerate(kind) if k == "floor"])
    Z[kf] += 1.3 * fbm(TH[kf] * rb[kf] / 7.0, rb[kf] / 7.0, 3, SEED + 5) + 0.8
    X = CASTLE_C[0] + R * np.cos(TH)
    Y = CASTLE_C[1] + R * np.sin(TH)
    ka = np.array([i for i, k in enumerate(kind) if k == "apron"])
    Z[ka] = _plain_z(X[ka], Y[ka])
    Zs = np.where(_in_plaza(X, Y), PLAZA_SINK, Z)
    Z = np.where(np.array([k in ("apron", "top") for k in kind])[:, None], Zs, Z)
    P = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = np.arange(K * NT).reshape(K, NT)
    jn = np.roll(np.arange(NT), -1)
    quads = np.stack([idx[:-1, :], idx[1:, :], idx[1:, jn], idx[:-1, jn]], -1)     # (K-1, NT, 4)
    seg_kind = []
    for k in range(K - 1):
        a, b = kind[k], kind[k + 1]
        seg_kind.append("flat" if (a in ("top", "apron") and b in ("top", "apron")) or
                        (a == "top" and b == "in" and rows[k + 1][1] == 0.0) or
                        (a == "out" and b == "apron") else "rock")
    flat_rows = [k for k in range(K - 1) if seg_kind[k] == "flat"]
    rock_rows = [k for k in range(K - 1) if seg_kind[k] == "rock"]
    attrs = {"cave": cave.ravel(), "stratum": stratum.ravel()}

    def sub(name, krows, mats, shadow):
        q = quads[krows].reshape(-1, 4)
        used = np.unique(q)
        remap = np.full(K * NT, -1, np.int64)
        remap[used] = np.arange(len(used))
        ob = _mesh(name, P[used], remap[q], col, mats=mats,
                   attrs={k: v[used] for k, v in attrs.items()})
        if not shadow:
            _no_shadow(ob)
        return ob

    mesa = sub("WLD_Mesa", flat_rows, (m_salt,), False)
    can = sub("WLD_Canyon", rock_rows, (m_rock,), True)
    core.smooth_by_angle(can, 55.0)
    log(f"canyon {len(can.data.vertices)} + mesa {len(mesa.data.vertices)} verts, {len(caves)} caves "
        f"{time.time() - t0:.1f}s")
    return can, mesa


# ================================================================ Southspur
_TERR = np.array([0.0, 3.2, 6.8, 10.1, 14.3, 17.6, 21.4, 24.9, 27.6, 30.0])


def _terrace(z):
    i = np.clip(np.searchsorted(_TERR, z, side="right") - 1, 0, len(_TERR) - 2)
    b0, b1 = _TERR[i], _TERR[i + 1]
    u = (z - b0) / (b1 - b0)
    u2 = np.clip((u - 0.22) / 0.78, 0.0, 1.0) ** 0.85
    return b0 + u2 * (b1 - b0), i


def _spur(col, m_rock, m_salt):
    t0 = time.time()
    sp = clock.SOUTHSPUR
    cx, cy, hx, hy, top, cl = sp["cx"], sp["cy"], sp["hx"], sp["hy"], sp["top"], sp["cliff"]
    rw, rl = sp["ramp_half_w"], sp["ramp_len"]
    x0, x1, y0, y1 = SPUR_RECT

    def axis(a0, a1, fine):
        parts = [np.arange(a0, a1 + 1e-6, 1.0)] + [np.arange(lo, hi, st) for lo, hi, st in fine]
        return np.unique(np.round(np.concatenate(parts), 3))

    xs = axis(x0, x1, [(cx - hx - cl - 5.0, cx - hx + 2.0, 0.3), (cx + hx - 2.0, cx + hx + cl + 5.0, 0.3),
                       (cx - rw - 12.0, cx + rw + 12.0, 0.4)])
    ys = axis(y0, y1, [(cy - hy - cl - 5.0, cy - hy + 2.0, 0.3), (cy + hy - 2.0, cy + hy + cl + 5.0, 0.3)])
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    nx, ny = gx.shape
    base = _plain_z(gx, gy)
    ax, ay = np.abs(gx - cx) - hx, np.abs(gy - cy) - hy
    out_d = np.hypot(np.maximum(ax, 0), np.maximum(ay, 0))
    in_d = np.minimum(np.maximum(ax, ay), 0.0)
    sd = out_d + in_d                                   # signed distance to the plateau rectangle
    # plan-view irregularity, biased outward so nothing placed on clock.ground_z's cliff floats in front of it:
    # buttresses + gullies (14 m), blocky joint facets (5.5 m cells), small roughness
    big = fbm(gx / 14.0, gy / 14.0, 3, SEED + 24)
    blk = _hash(np.floor(gx / 5.5).astype(np.int64), np.floor(gy / 5.5).astype(np.int64), SEED + 26)
    g = -2.3 - 4.0 * big - 0.9 * blk + 0.7 * fbm(gx / 3.0, gy / 3.0, 3, SEED + 21)         + 0.3 * fbm(gx / 1.1, gy / 1.1, 2, SEED + 22)
    g = np.clip(g, -5.5, 0.4) * _sm(-3.0, 0.0, sd)      # only at the edge
    teff = sd + g
    zlin = top * np.clip(1.0 - teff / cl, 0.0, 1.0)
    talus = 1.4 * np.clip(1.0 - (teff - cl) / 5.0, 0.0, 1.0) ** 2 * (teff > cl)         * (0.7 + 0.6 * fbm(gx / 2.0, gy / 2.0, 2, SEED + 27))
    zt, lay = _terrace(zlin)
    cliff = (zlin > 0.0) & (zlin < top)
    zt = zt + np.where(cliff, 0.25 * fbm(gx / 1.3 + gy / 1.7, gy / 1.3 - gx / 2.1, 2, SEED + 23), 0.0)
    zt = np.where(zlin >= top, top, np.clip(zt, 0.0, top))
    zt = np.maximum(zt, talus)
    ramp_y0 = cy - hy
    rz = top * np.clip((gy - (ramp_y0 - rl)) / rl, 0.0, 1.0) * np.clip((ramp_y0 + 1.0 - gy) * 1e3, 0.0, 1.0)
    side = np.maximum(np.abs(gx - cx) - rw, 0.0)                     # rubble embankment, ~70 deg
    ramp = np.maximum(rz - side * 2.75 + 0.3 * fbm(gx / 1.2, gy / 1.2, 2, SEED + 25) * (side > 0), 0.0)
    lift = np.maximum(zt, ramp)
    Z = np.where(lift > 0.0, np.maximum(base, lift), base)
    # sanity: away from the cliffs this equals clock.ground_z
    ref = clock.ground_z(gx, gy)
    flat = (~cliff) & ((sd < -3.0) | (sd > cl + 5.0)) & (np.abs(gx - cx) > rw + 12.0)
    err = float(np.max(np.abs(ref[flat] - Z[flat]))) if flat.any() else 0.0
    P = np.stack([gx.ravel(), gy.ravel(), Z.ravel()], 1)
    idx = np.arange(nx * ny).reshape(nx, ny)
    q = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], -1).reshape(-1, 4)
    hgt = (Z - base).ravel()
    mi = np.where(hgt[q].max(1) > 0.35, 0, 1)          # slot 0 rock, 1 salt apron
    ob = _mesh("WLD_Southspur", P, q, col, mats=(m_rock, m_salt), mat_idx=mi,
               attrs={"stratum": np.where(cliff, lay + 40, 0).ravel().astype(np.float32),
                      "cave": np.zeros(nx * ny, np.float32)})
    core.smooth_by_angle(ob, 40.0)
    if err > 0.01:
        d = np.where(flat, np.abs(ref - Z), 0.0)
        i = np.unravel_index(np.argmax(d), d.shape)
        log(f"southspur diff at x={gx[i]:.2f} y={gy[i]:.2f} ref={ref[i]:.2f} mine={Z[i]:.2f} sd={sd[i]:.2f}")
    log(f"southspur {nx * ny} verts (max diff to ground_z off-cliff {err:.3f} m) {time.time() - t0:.1f}s")
    return ob


# ================================================================ plaza
def _plaza(col, mat):
    """WLD_Plaza: one flat polygon at z=+4 mm (the semicircle open to the west of BIBLE 2.2 is the half x<=65 of
    the circle around (65,0) r 70); paving is pure shader, no displacement, no side faces (a lit 25 cm edge read
    as a white line from the low cameras)."""
    cx, cy = PLAZA_C
    R = PLAZA_R
    NA = 480
    ang = np.linspace(math.pi / 2, 3 * math.pi / 2, NA + 1)
    arc = np.stack([cx + R * np.cos(ang), cy + R * np.sin(ang)], 1)
    ey = np.linspace(-R, R, 71)[1:-1]
    ring = np.concatenate([arc, np.stack([np.full_like(ey, cx), ey], 1)])
    V = np.concatenate([ring, np.full((len(ring), 1), 0.004)], 1)
    me = bpy.data.meshes.new("WLD_Plaza")
    me.from_pydata([tuple(v) for v in V], [], [list(range(len(ring)))])
    me.update()
    ob = core.new_object("WLD_Plaza", me, col)
    me.materials.append(mat)
    _no_shadow(ob)
    return ob


# ================================================================ stones
def _rock_templates(rng, n, subdiv):
    out = []
    for k in range(n):
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=subdiv, radius=1.0)
        V = np.array([v.co[:] for v in bm.verts])
        F = np.array([[v.index for v in f.verts] for f in bm.faces])
        bm.free()
        sd = SEED + 101 + k * 7
        d = 1.0 + 0.28 * fbm(V[:, 0] * 1.3 + V[:, 2] * 0.7 + k, V[:, 1] * 1.3 - V[:, 2] * 0.5, 2, sd) \
            + 0.1 * fbm(V[:, 0] * 4 + 3, V[:, 1] * 4 + V[:, 2] * 3, 2, sd + 1)
        V = V * d[:, None]
        V[:, 2] = np.where(V[:, 2] < -0.2, -0.2 - (V[:, 2] + 0.2) * 0.3, V[:, 2])     # flatter base
        V = V * np.array([1.0, rng.uniform(0.65, 1.0), rng.uniform(0.45, 0.7)])
        V[:, 2] -= V[:, 2].min()
        V /= np.abs(V[:, :2]).max()
        out.append((V, F))
    return out


def _stones(ctx, cams, col, mat):
    t0 = time.time()
    s = ctx.shot
    rng = np.random.default_rng(SEED + int(s.id[1:]) * 1009)
    pxr = (36.0 / s.lens) / 1920.0
    classes = [  # size range (m, longest side), density per m2, distance limit
        (0.04, 0.09, 0.30, min(0.06 / (1.5 * pxr), 80.0), 1),
        (0.09, 0.28, 0.035, min(0.16 / (1.5 * pxr), 220.0), 2),
        (0.28, 0.85, 0.0025, min(0.5 / (1.5 * pxr), 450.0), 2),
    ]
    tmpl = {1: _rock_templates(rng, 4, 1), 2: _rock_templates(rng, 6, 2)}
    # party positions to keep clear (every 12 frames of the shot)
    party = []
    for f in range(s.f0, s.f1 + 1, 12):
        for nm in clock.PARTY_OFFSETS:
            try:
                party.append(clock.party_xy(nm, f))
            except Exception:
                pass
    party = np.array(party) if party else np.zeros((0, 2))
    allV, allF, allR = [], [], []
    nv = 0
    total = 0
    for (smin, smax, dens, dmax, sub) in classes:
        box = None
        for c in cams:
            cx, cy = c["loc"][:2]
            h = max(c["loc"][2] - clock.ground_z(cx, cy), 0.0)
            if h >= dmax:
                continue
            rr = math.sqrt(dmax * dmax - h * h)
            b = (cx - rr, cx + rr, cy - rr, cy + rr)
            box = b if box is None else (min(box[0], b[0]), max(box[1], b[1]), min(box[2], b[2]), max(box[3], b[3]))
        if box is None:
            continue
        n = int(min((box[1] - box[0]) * (box[3] - box[2]) * dens, 120000))
        x = rng.uniform(box[0], box[1], n)
        y = rng.uniform(box[2], box[3], n)
        z = clock.ground_z(x, y)
        P = np.stack([x, y, z], 1)
        ok = _vis(P, cams, margin=0.05, pad=0.3)
        dmin = np.min([np.linalg.norm(P - c["loc"], axis=1) for c in cams], axis=0)
        ok &= dmin < dmax
        ok &= ~_in_plaza(x, y, pad=0.6)
        bp = clock.BURNT_PATH
        ok &= ~((np.abs(y) < bp["half_w"] + 1.0) & (x > bp["x0"] - 1.0) & (x < bp["x1"] + 1.0))
        ok &= np.hypot(x - CASTLE_C[0], y - CASTLE_C[1]) > R_SNAP
        gd = clock.GOLEM_DEBRIS
        ok &= np.hypot(x - gd["x"], y - gd["y"]) > gd["r"] + 1.0
        gz = np.hypot(clock.ground_z(x + 0.5, y) - clock.ground_z(x - 0.5, y),
                      clock.ground_z(x, y + 0.5) - clock.ground_z(x, y - 0.5))
        ok &= gz < 0.25
        if len(party):
            dpm = np.min(np.hypot(x[:, None] - party[None, :, 0], y[:, None] - party[None, :, 1]), axis=1)
            ok &= dpm > 1.6
        P = P[ok]
        m = len(P)
        if m == 0:
            continue
        total += m
        size = smin * (smax / smin) ** (rng.random(m) ** 1.6)
        var = rng.integers(0, len(tmpl[sub]), m)
        yaw = rng.uniform(0, 2 * math.pi, m)
        tilt = rng.normal(0, 0.12, (m, 2))
        rnd = rng.random(m)
        for k, (TV, TF) in enumerate(tmpl[sub]):
            sel = np.where(var == k)[0]
            if len(sel) == 0:
                continue
            cyw, syw = np.cos(yaw[sel]), np.sin(yaw[sel])
            ca, sa = np.cos(tilt[sel, 0]), np.sin(tilt[sel, 0])
            cb, sb = np.cos(tilt[sel, 1]), np.sin(tilt[sel, 1])
            Rz = np.zeros((len(sel), 3, 3))
            Rz[:, 0, 0], Rz[:, 0, 1], Rz[:, 1, 0], Rz[:, 1, 1], Rz[:, 2, 2] = cyw, -syw, syw, cyw, 1
            Rx = np.zeros_like(Rz)
            Rx[:, 0, 0], Rx[:, 1, 1], Rx[:, 1, 2], Rx[:, 2, 1], Rx[:, 2, 2] = 1, ca, -sa, sa, ca
            Ry = np.zeros_like(Rz)
            Ry[:, 0, 0], Ry[:, 0, 2], Ry[:, 1, 1], Ry[:, 2, 0], Ry[:, 2, 2] = cb, sb, 1, -sb, cb
            Rm = Rz @ Rx @ Ry
            sc = size[sel] * 0.5
            W = np.einsum("nij,vj->nvi", Rm, TV) * sc[:, None, None]
            hgt = TV[:, 2].max() * sc
            W = W + (P[sel] - np.stack([np.zeros_like(hgt), np.zeros_like(hgt), hgt * 0.3], 1))[:, None, :]
            allV.append(W.reshape(-1, 3))
            allF.append((TF[None, :, :] + (np.arange(len(sel)) * len(TV))[:, None, None]).reshape(-1, 3) + nv)
            allR.append(np.repeat(rnd[sel], len(TV)))
            nv += len(sel) * len(TV)
    if not allV:
        log("stones: none in view")
        return None
    ob = _mesh("WLD_Stones", np.concatenate(allV), np.concatenate(allF), col, mats=(mat,),
               attrs={"srand": np.concatenate(allR)})
    log(f"stones {total} ({nv} verts) {time.time() - t0:.1f}s")
    return ob


# ================================================================ ridge cards
def _ridge(col, rim_k, ap):
    """WLD_Ridge (X=-12900, crest 338 m where the sun sets, BIBLE 2.2) + two foothill rows in front of it
    (always below the main crest's elevation from anywhere in the battlefield) for depth in the westward shots."""
    t0 = time.time()
    ys = np.unique(np.concatenate([np.arange(-2600.0, 2600.0, 2.0), np.arange(-22000.0, 22001.0, 20.0),
                                   np.arange(-90000.0, 90001.0, 250.0)]))
    a = np.abs(ys)
    h = (338.0 + 1.0 * fbm(ys / 7.0, 0.3, 3, SEED + 31)
         + 9.0 * fbm(ys / 110.0, 1.7, 3, SEED + 32) * _sm(40.0, 320.0, a)
         + 34.0 * fbm(ys / 520.0, 2.9, 3, SEED + 33) * _sm(220.0, 1500.0, a)
         + 170.0 * np.maximum(fbm(ys / 2600.0, 4.1, 3, SEED + 34) + 0.15, 0.0) * _sm(2500.0, 9000.0, a))
    n = len(ys)
    i = np.arange(n - 1)
    F = np.stack([i, n + i, n + i + 1, i + 1], 1)           # normal faces +X (towards the cameras)
    obs = []
    rows = [("WLD_Ridge", clock.RIDGE_X, h, "#2A2630", RIDGE_HAZE["main"], rim_k)]
    # foothills: crest elevation from the origin kept < 0.8 x the main ridge's (1.5 deg)
    for nm, X, amp, base, lam, sd, colh, key in (("WLD_RidgeHillA", -9300.0, 120.0, 45.0, 900.0, 41, "#262230", "hillA"),
                                                  ("WLD_RidgeHillB", -6600.0, 48.0, 14.0, 420.0, 47, "#221E2A", "hillB")):
        hh = base + amp * np.clip(fbm(ys / lam, 0.7, 4, SEED + sd) + 0.35, 0.0, None) \
            + 0.12 * amp * fbm(ys / (lam / 6.0), 3.3, 3, SEED + sd + 1)
        cap = 0.8 * clock.RIDGE_H * (-X) / (-clock.RIDGE_X)
        hh = np.minimum(np.maximum(hh, 2.0), cap)
        rows.append((nm, X, hh, colh, RIDGE_HAZE[key], rim_k * 0.15))
    for nm, X, hh, colh, hz, rk in rows:
        top = np.stack([np.full(n, X), ys, hh], 1)
        bot = np.stack([np.full(n, X), ys, np.full(n, -300.0)], 1)
        ob = _mesh(nm, np.concatenate([top, bot]), F, col,
                   mats=(_mat_ridge("M_" + nm, colh, rk, ap, hz),),
                   attrs={"below": np.concatenate([np.zeros(n), hh + 300.0])}, smooth=False)
        _no_shadow(ob)
        obs.append(ob)
    log(f"ridge {n} columns, crest at Y=0: {float(np.interp(0.0, ys, h)):.2f} m + 2 foothill rows {time.time() - t0:.1f}s")
    return obs


# ================================================================ sky
def _exposure(s):
    return s.exposure if s.exposure is not None else shots.ACTS[s.act]["exposure"]


def _chroma(c, k=1.05):
    c = np.array(c)
    y = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    return tuple(np.clip(y + (c - y) * k, 0.0, None))


def _palette(m):
    keys = _SKY_KEYS
    if m >= keys[0][0]:
        a = b = keys[0][1]
        t = 0.0
    elif m <= keys[-1][0]:
        a = b = keys[-1][1]
        t = 0.0
    else:
        for (ma, pa), (mb, pb) in zip(keys, keys[1:]):
            if mb <= m <= ma:
                a, b = pa, pb
                t = (ma - m) / (ma - mb)
                break
    out = {}
    for k in a:
        if k in ("bright", "cirrus"):
            out[k] = a[k] + (b[k] - a[k]) * t
        else:
            ca, cb = np.array(_lin(a[k])), np.array(_lin(b[k]))
            out[k] = _chroma(tuple(ca + (cb - ca) * t))
    return out


def _sky_rgb(s, d):
    """Python mirror of WLD_SkyFn for one unit direction d (scene-linear, exposure-compensated)."""
    pal, br = _sky_brightness(s)
    d = np.asarray(d, np.float64)
    d = d / np.linalg.norm(d)
    el = math.degrees(math.asin(max(-1.0, min(1.0, d[2]))))
    elp = max(el, 0.0)
    hl = math.sqrt(d[0] ** 2 + d[1] ** 2 + 1e-6)
    tW = float(_sm(-0.45, 0.95, -d[0] / hl))
    f = math.sqrt(min(elp / 60.0, 1.0))

    def ramp(stops):
        xs = [p for p, _ in stops]
        return np.array([np.interp(f, xs, [c[i] for _, c in stops]) for i in range(3)])

    def fpos(deg):
        return math.sqrt(deg / 60.0)
    rE = ramp([(0.0, pal["lowE"]), (fpos(1.2), pal["lowE"]), (fpos(3.5), pal["belt"]), (fpos(6.5), pal["belt"]),
               (fpos(13.0), pal["upE"]), (fpos(42.0), pal["zen"]), (1.0, pal["zen"])])
    rW = ramp([(0.0, pal["horW"]), (fpos(2.5), pal["horW"]), (fpos(7.0), pal["midW"]), (fpos(20.0), pal["upW"]),
               (fpos(50.0), pal["zen"]), (1.0, pal["zen"])])
    base = rE * (1 - tW) + rW * tW
    hzc = np.minimum(1.0, 1.3 * np.array(pal["lowE"])) * (1 - tW) + np.array(pal["horW"]) * tW
    base = base + hzc * math.exp(-elp / 1.3) * (0.10 + 0.12 * tW)
    e = math.radians(clock.e(clock.m_at(s.mid)))
    sd = np.array([-math.cos(e), 0.0, math.sin(e)])
    g = math.degrees(2 * math.asin(min(1.0, np.linalg.norm(d - sd) / 2)))
    gl = 0.95 * math.exp(-g / 2.2) + 0.38 * math.exp(-g / 11.0) + 0.3 * math.exp(-g / 40.0) * math.exp(-elp / 5.0)
    return (base + np.array(pal["glow"]) * gl) * br


def _horizon_rgb(s, cams, el_deg=1.0):
    """Sky colour just above the horizon averaged over the shot's view directions (frame centre and both
    edges): the colour distant things fade to (scene-linear, unclipped)."""
    acc = []
    el = math.radians(el_deg)
    for c in cams:
        for sx in (-0.8, 0.0, 0.8):
            v = c["fwd"] + c["right"] * sx * c["tx"]
            hlen = math.hypot(v[0], v[1])
            if hlen < 1e-3:
                v = np.array([0.0, 1.0, 0.0])
                hlen = 1.0
            acc.append(_sky_rgb(s, (v[0] / hlen * math.cos(el), v[1] / hlen * math.cos(el), math.sin(el))))
    return np.mean(acc, axis=0)


def _to_hex(rgb):
    out = []
    for c in rgb:
        c = float(np.clip(c, 0.0, 1.0))
        c = c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
        out.append(int(round(c * 255)))
    return "#%02X%02X%02X" % tuple(out)


def _sky(ctx, f0, f1, group):
    """World W_Sky: camera rays see WLD_SkyFn + pink cirrus band (8-14 deg) + the sun disc (0.265 deg, limb
    darkening, blackbody sun_T keyed per frame); every other ray sees WLD_SkyFn x LIGHT_SCALE (BIBLE 2.5:
    <= 0.05 in the plaza shots)."""
    sc = ctx.scene
    s = ctx.shot
    pal, br = _sky_brightness(s)
    w = bpy.data.worlds.new("W_Sky")
    sc.world = w
    try:
        w.use_nodes = True
    except Exception:
        pass
    for attr, val in (("sun_threshold", 1.0e6), ("use_sun_shadow", False)):
        if hasattr(w, attr):
            setattr(w, attr, val)
    nb = NB(w.node_tree)
    tc = nb.node("ShaderNodeTexCoord")
    D = nb.v("NORMALIZE", tc.outputs["Generated"])
    dx, dy, dz = nb.xyz(D)
    dzc = nb.m("MINIMUM", nb.m("MAXIMUM", dz, -1.0), 1.0)
    el = nb.m("DEGREES", nb.m("ARCSINE", dzc))
    gsky = _group_node(nb, group)
    nb._in(gsky.inputs["Dir"], D)
    sky0 = gsky.outputs["Color"]
    # below the horizon (only seen past the far terrain edge): horizon colour, a bit darker
    below = nb.sstep(-0.06, 0.0, dz)
    sky = nb.cmul(sky0, nb.m("ADD", 0.6, nb.m("MULTIPLY", below, 0.4)))
    # exact sun direction (keyed) for the disc and the cirrus lighting
    sunE = nb.val(clock.e(clock.m_at(f0)), name="SunE")
    er = nb.m("RADIANS", sunE)
    S = nb.comb(nb.m("MULTIPLY", nb.m("COSINE", er), -1.0), 0.0, nb.m("SINE", er))
    dist = nb.v("DISTANCE", D, S, out=1)
    gdeg = nb.m("DEGREES", nb.m("MULTIPLY", nb.m("ARCSINE", nb.m("MINIMUM", nb.m("MULTIPLY", dist, 0.5), 1.0)), 2.0))
    hl = nb.m("SQRT", nb.m("ADD", nb.m("MULTIPLY", dx, dx), nb.m("ADD", nb.m("MULTIPLY", dy, dy), 1e-6)))
    tW = nb.sstep(-0.45, 0.95, nb.m("DIVIDE", nb.m("MULTIPLY", dx, -1.0), hl))
    # cirrus: thin streaky band 8-14 deg, lit pink from below by the low sun, brighter near the sun
    zc = nb.m("MAXIMUM", dz, 0.03)
    u = nb.m("DIVIDE", dx, zc)
    vv = nb.m("DIVIDE", dy, zc)
    cc = nb.comb(nb.m("MULTIPLY", u, 2.4), nb.m("MULTIPLY", vv, 0.3), 0.0)
    n1 = nb.noise(cc, scale=1.1, detail=8.0, rough=0.62, dist=0.4)
    n2 = nb.noise(nb.v("SCALE", cc, scale=3.1), scale=1.0, detail=4.0, rough=0.5)
    cov = nb.noise(nb.v("SCALE", cc, scale=0.2), scale=1.0, detail=2.0)
    band = nb.m("MULTIPLY", nb.sstep(7.0, 9.5, el), nb.m("SUBTRACT", 1.0, nb.sstep(12.5, 15.5, el)))
    dens = nb.m("MULTIPLY", nb.sstep(0.46, 0.74, nb.m("ADD", n1, nb.m("MULTIPLY", nb.m("SUBTRACT", n2, 0.5), 0.25))), band)
    dens = nb.m("MULTIPLY", dens, nb.sstep(0.36, 0.6, cov))
    ccol = nb.mixc(tW, _lin("#E6A3B6"), _lin("#F6BE88"))
    lit = nb.m("ADD", 0.5, nb.m("MULTIPLY", nb.m("EXPONENT", nb.m("DIVIDE", gdeg, -22.0)), 2.4))
    ccol = nb.cmul(ccol, nb.m("MULTIPLY", lit, br * pal["cirrus"]))
    sky = nb.mixc(nb.m("MULTIPLY", dens, 0.75), sky, ccol)
    # sun disc
    Rd = clock.SUN_R
    disc = nb.lin(Rd + 0.006, Rd - 0.006, gdeg)
    rr = nb.m("MINIMUM", nb.m("DIVIDE", gdeg, Rd), 1.0)
    limb = nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", nb.m("SUBTRACT", 1.0, nb.m("SQRT", nb.m("SUBTRACT", 1.0, nb.m("MULTIPLY", rr, rr)))), 0.45))
    sunT = nb.val(clock.sun_temp(clock.m_at(f0)), name="SunT")
    bb = nb.node("ShaderNodeBlackbody")
    nb._in(bb.inputs["Temperature"], sunT)
    dcol = nb.v("MULTIPLY", bb.outputs["Color"], (1.0, 0.7, 0.42))
    dcol = nb.cmul(dcol, nb.m("MULTIPLY", nb.m("MULTIPLY", disc, limb), 6.0 * SKY_GAIN.get(s.id, 1.0) ** 0.5))
    cam = nb.cadd(sky, dcol)
    bg_cam = nb.node("ShaderNodeBackground")
    nb._in(bg_cam.inputs["Color"], cam)
    bg_cam.inputs["Strength"].default_value = 1.0
    bg_l = nb.node("ShaderNodeBackground")
    nb._in(bg_l.inputs["Color"], sky0)
    bg_l.inputs["Strength"].default_value = LIGHT_SCALE.get(s.id, 0.05)
    lp = nb.node("ShaderNodeLightPath")
    mix = nb.node("ShaderNodeMixShader")
    nb._in(mix.inputs[0], lp.outputs["Is Camera Ray"])
    nb._in(mix.inputs[1], bg_l.outputs[0])
    nb._in(mix.inputs[2], bg_cam.outputs[0])
    out = nb.node("ShaderNodeOutputWorld")
    nb._in(out.inputs["Surface"], mix.outputs[0])
    clock.key_series(w.node_tree, 'nodes["SunE"].outputs[0].default_value', f0, f1,
                     lambda fr: clock.e(clock.m_at(fr)))
    clock.key_series(w.node_tree, 'nodes["SunT"].outputs[0].default_value', f0, f1,
                     lambda fr: clock.sun_temp(clock.m_at(fr)))
    return w


# ================================================================ sun, fog, wind, debug
def _sun_angle_deg(sid):
    """Light angle (shadow softness) of WLD_Sun. The visible disc stays 0.265 deg radius in W_Sky everywhere."""
    if os.environ.get("FILM_WORLD_SUNANGLE"):         # test override (degrees), e.g. to compare with 0.53
        return float(os.environ["FILM_WORLD_SUNANGLE"])
    return SUN_ANGLE_SHOT.get(sid, clock.SUN_ANGLE_DEG)


def _sun(ctx, col):
    s = ctx.shot
    ld = bpy.data.lights.new("WLD_Sun", "SUN")
    ld.angle = math.radians(_sun_angle_deg(s.id))
    ld.use_temperature = True
    ld.color = (1.0, 1.0, 1.0)
    # narrow key-light shots: less PCF / overblur so the finger tips keep their umbra
    key = s.id in SUN_ANGLE_SHOT and not os.environ.get("FILM_WORLD_SUNANGLE")
    for attr, val in (("shadow_maximum_resolution", 0.01 if s.id in CONFRONT else 0.02),
                      ("use_shadow_jitter", s.id in CONFRONT), ("shadow_jitter_overblur", 2.0 if key else 10.0),
                      ("shadow_filter_radius", SUN_FILTER_KEY if key else 1.0)):
        if hasattr(ld, attr):
            try:
                setattr(ld, attr, val)
            except Exception as ex:   # noqa: BLE001
                log(f"sun: cannot set {attr}: {ex}")
    if os.environ.get("FILM_WORLD_SUNOPT"):            # test override: JSON {light attribute: value}
        import json
        for attr, val in json.loads(os.environ["FILM_WORLD_SUNOPT"]).items():
            try:
                setattr(ld, attr, val)
                log(f"sun test override {attr}={val!r}")
            except Exception as ex:   # noqa: BLE001
                log(f"sun test override {attr} failed: {ex}")
    if hasattr(ld, "volume_factor"):
        ld.volume_factor = SUN_VOL.get(s.id, SUN_VOL_ACT.get(s.act, SUN_VOL_DEFAULT))
    sun = core.new_object("WLD_Sun", ld, col)
    f0, f1 = s.f0, s.f1
    clock.key_series(sun, "rotation_euler", f0, f1, lambda f: clock.sun_state(clock.m_at(f)).euler[1], index=1)
    clock.key_series(ld, "energy", f0, f1, lambda f: clock.sun_state(clock.m_at(f)).energy)
    clock.key_series(ld, "temperature", f0, f1, lambda f: clock.sun_state(clock.m_at(f)).temp_K)
    ang = math.radians(_sun_angle_deg(s.id))
    clock.key_series(ld, "angle", f0, f1, lambda f: ang)
    if os.environ.get("FILM_WORLD_SUNATTR"):
        log("sun attrs: " + ", ".join(f"{a}={getattr(ld, a)!r}" for a in dir(ld)
                                      if "shadow" in a or "jitter" in a or "angle" in a or "resolution" in a))
    if s.id in SUN_ANGLE_SHOT:
        L = clock.shadow_length(clock.RIA_HEAD, clock.m_at(f1))
        log(f"sun angle {_sun_angle_deg(s.id):.3f} deg (shot key; penumbra {L * ang:.2f} m at {L:.1f} m, "
            f"umbra of a 0.35 m body to {0.35 / ang:.0f} m)")
    return sun


def _fogbox(ctx, cams, col, glow_col):
    s = ctx.shot
    act = shots.ACTS[s.act]
    L = np.array([c["loc"] for c in cams])
    ve = float(min(1500.0, s.vol_end)) + 30.0
    x0, y0 = L[:, 0].min() - ve, L[:, 1].min() - ve
    x1, y1 = L[:, 0].max() + ve, L[:, 1].max() + ve
    z0, z1 = -200.0, 900.0
    bm = bmesh.new()
    core.bm_box(bm, ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0))
    glow = float(os.environ.get("FILM_WORLD_HAZEGLOW", HAZE_GLOW_ACT.get(s.act, HAZE_GLOW)))
    mat = _mat_fog(act["k"], FOG_TINT[s.act], glow_col, absorb=0.35 if s.act == "III" else 0.0, glow=glow)
    log(f"fog box: k {act['k']}, haze glow {glow:.2f} x horizon {_to_hex(glow_col)} (act {s.act})")
    ob = core.bmesh_object("WLD_FogBox", bm, col, mat)
    _no_shadow(ob)
    ob.display_type = "WIRE"
    return ob


WIND_PER_MPS = 25.0    # Blender wind-field strength per m/s (cloth effector weight 1.0)


def _wind(ctx, col):
    s = ctx.shot
    objs = []
    for name, loc in (("WLD_Wind", (0.0, 0.0, 10.0)), ("WLD_GustField", (clock.GATE_FIRE[0], 0.0, 10.0))):
        bpy.ops.object.effector_add(type="WIND", location=loc, rotation=(0.0, math.radians(90.0), 0.0))
        ob = bpy.context.object
        ob.name = name
        core.link(ob, col)
        objs.append(ob)
    wind, gust = objs
    wind.field.strength = clock.WIND[0] * WIND_PER_MPS
    wind.field.noise = 0.6
    wind.field.flow = 0.0
    wind["mps"] = clock.WIND[0]
    wind["strength_per_mps"] = WIND_PER_MPS
    gf = gust.field
    # PLANE wind through the gate, blowing +X (toward the gate) for everything within 260 m of it.
    # (A POINT wind blows away from its origin, i.e. -X on the plaza, which was backwards.)
    gf.shape = "PLANE"
    gf.falloff_type = "SPHERE"
    gf.use_max_distance = True
    gf.distance_max = 260.0
    gf.falloff_power = 0.0
    # Integrator: the BIBLE's (1-r/260) factor left only ~0.4 m/s at the plaza (invisible next to the
    # 6 m/s wind); use the full 1.5 m/s breath so cloaks visibly flinch toward the gate with the flame.
    kk = 1.0
    gust["note"] = "1.5*pulse m/s toward +X within 260 m of the gate plane (synced to the gate flame)"

    def gfn(f):
        return 1.5 * clock.pulse(f, "gate") * clock.gate_fire_level(f) * kk * WIND_PER_MPS

    clock.key_series(gust, "field.strength", s.f0, s.f1, gfn)
    return wind, gust


def _capsule(name, col, r, h, mat):
    bm = bmesh.new()
    core.bm_cyl(bm, (0, 0, h / 2), r, max(h - 2 * r, 0.01), segs=20)
    core.bm_sphere(bm, (0, 0, r), r, 20, 10)
    core.bm_sphere(bm, (0, 0, h - r), r, 20, 10)
    return core.bmesh_object(name, bm, col, mat, smooth=True)


def _debug(ctx, col):
    s = ctx.shot
    mat = core.material("M_WLD_DebugGrey", "#7A7A7A", rough=0.7)
    for nm, h in clock.PARTY_HEIGHT.items():
        ob = _capsule(f"WLD_Dbg_{nm}", col, 0.24, h, mat)
        clock.key_series(ob, "location", s.f0, s.f1, lambda f, nm=nm: clock.party_xy(nm, f)[0], index=0)
        clock.key_series(ob, "location", s.f0, s.f1, lambda f, nm=nm: clock.party_xy(nm, f)[1], index=1)
    k = _capsule("WLD_Dbg_KING", col, 2.3, clock.KING_HEIGHT, mat)
    k.location = clock.KING_ROOT
    ld = bpy.data.lights.new("WLD_DbgGateFire", "POINT")
    ld.shadow_soft_size = 1.2
    ld.color = core.hex_rgba("#8A5CFF")[:3]
    p0 = 0.80 * 4 * math.pi ** 2 * 189.0 ** 2 * DEBUG_FIRE_K
    lo = core.new_object("WLD_DbgGateFire", ld, col)
    lo.location = clock.GATE_FIRE
    clock.key_series(ld, "energy", s.f0, s.f1, lambda f: p0 * clock.gate_fire_level(f))
    log(f"DEBUG capsules + gate fire {p0 / 1e6:.2f} MW x level (k={DEBUG_FIRE_K})")


# ================================================================ build
def build(ctx):
    t_all = time.time()
    s = ctx.shot
    col = core.collection("WORLD")
    cams = _cams(s)
    pxr = (36.0 / s.lens) / 1920.0
    # sanity: plain function vs clock away from the features
    tx = np.linspace(-3000, 1500, 23)
    ty = np.linspace(-2000, 2000, 19)
    gx, gy = np.meshgrid(tx, ty)
    far = (np.hypot(gx - CASTLE_C[0], gy) > 400) & ~((gx > -230) & (gx < -60) & (gy > -480) & (gy < -240))
    e = float(np.max(np.abs(clock.ground_z(gx, gy)[far] - _plain_z(gx, gy)[far])))
    if e > 1e-6:
        log(f"WARNING plain function differs from clock.ground_z by {e:.4f} m")
    sky_fn = _sky_group(s)
    ap = _ap_params(s, cams, sky_fn)
    hz_rgb = _horizon_rgb(s, cams)
    log(f"sky/haze: horizon {_to_hex(hz_rgb)} (x{float(np.max(hz_rgb)):.2f}), AP k_eff {ap['k_eff']:.6f} from "
        f"{ap['d0']:.0f} m (cam h {ap['h']:.1f} m)")
    m_salt = _mat_salt(pxr, ap)
    m_rock = _mat_rock(pxr, ap)
    tip = None if os.environ.get("FILM_WORLD_NOTIP") else TIP_SHOT.get(s.id)    # env: test switch
    m_pave = _mat_paving(pxr, clock.gate_fire_level(s.f0), tip)
    clock.key_series(m_pave.node_tree, 'nodes["GateLvl"].outputs[0].default_value', s.f0, s.f1,
                     clock.gate_fire_level)
    if tip:
        clock.key_series(m_pave.node_tree, 'nodes["TipX"].outputs[0].default_value', s.f0, s.f1,
                         lambda f: _tip_x(tip, f))
        log(f"analytic {tip['name']} finger tip X {_tip_x(tip, s.f0):.2f} -> {_tip_x(tip, s.f1):.2f} "
            f"(black to +{tip['black']} m, fade to +{tip['fade']} m, half width {tip['half_w']} m)")
    _terrain(cams, col, m_salt)
    _canyon(col, m_rock, m_salt)
    _spur(col, m_rock, m_salt)
    _plaza(col, m_pave)
    _stones(ctx, cams, col, _mat_stone())
    e_mid = clock.e(clock.m_at(s.mid))
    _ridge(col, 2.5 * math.exp(-max(e_mid - 1.5, 0.0) / 0.6), ap)
    _sky(ctx, s.f0, s.f1, sky_fn)
    _sun(ctx, col)
    _fogbox(ctx, cams, col, hz_rgb)
    _wind(ctx, col)
    if DEBUG:
        _debug(ctx, col)
    act = shots.ACTS[s.act]
    look = dict(fog=_to_hex(hz_rgb * MIST_TINT.get(s.id, 1.0)), k=act["k"],
                mist_max=MIST_MAX.get(s.id, 0.6))
    look.update(LOOK.get(s.id, {}))
    if os.environ.get("FILM_WORLD_LOOK"):            # test override, e.g. '{"mist_max": 0}'
        import json
        look.update(json.loads(os.environ["FILM_WORLD_LOOK"]))
    ctx.reg["look"] = look
    log(f"{s.id} built in {time.time() - t_all:.1f}s look={look}")

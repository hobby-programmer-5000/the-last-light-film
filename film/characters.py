"""film/characters.py — the hero party (BIBLE §6.1, §7; CONTRACT.md).

Collection PARTY, prefixes PTY_RIA_ PTY_GOR_ PTY_SIE_ PTY_INE_.

Bodies  MPFB 2.0.18 CC0 base humans ('default' rig), generated once into
        build/cache/characters/<key>_base_<BASE_VERSION>.blend and appended on every build.
Armour  rigid pieces cut from the rest body (bisect + smooth + offset + solidify) or built from
        primitives, each Object-parented to ONE bone (no deforming shells). The body under them is
        removed with a Mask modifier; heads are always hidden (cowl, box great-helm, veil, small hood).
Motion  own FK + 2-bone IK in Python. Every shot is choreographed per frame (gait generator with
        planted feet, stances, prop poses in the body frame or exact world anchors) and written as
        LINEAR keys. Props (Dawnedge, tower shield, staff + ring lens, bow) are world-keyed objects and
        the hands are solved onto their grips, so the S07/S14/S15 anchors are exact by construction.
Cloth   Ria's half-cape, Siel's veil and Ine's hood tail are low-res cloth simulated per shot in a
        private scene with the world wind (WLD_Wind / WLD_GustField, or a local stand-in only when
        they are missing), written to build/cache/characters/cloth/<shot>/*.pc2 and replayed with a
        Mesh Cache modifier. Fallback: armature-only drape.
"""
from __future__ import annotations

import hashlib
import math
import os
import struct
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

import clock
import core
import shots

VERSION = "c4"                 # dressing / choreography (cloth cache key)
BASE_VERSION = "c1"            # MPFB base humans
# per-build shot look (set in build(): exposure, act haze colours for the reflected-sky term)
CFG = dict(sid="", exposure=0.0, hor="#C9A27E", zen="#5B4A6E", gnd="#B9B2A6", sky_gain=0.75)
ZENITH = {"I": "#5B4A6E", "II": "#57486A", "III": "#4A3E48", "IV": "#3E3A5C", "V": "#14121F"}
SKY_GAIN = {"I": 0.75, "II": 0.7, "III": 0.5, "IV": 0.45, "V": 0.1}
METAL_SHOT = {"S09": (0.22, 0.2), "S08": (0.5, 0.1),     # (base-colour gain, roughness add) for party metals
              "S13": (0.7, 0.3),    # S13 looks straight into the sun: rough metal so rims stay orange, never clip white
              "S12": (0.8, 0.3)}    # S12 looks into the sun past the party: no white sun glints off rivets / helm
# S13 (r2): the sun sits right behind the party, and the grazing specular on dielectrics (Siel's staff shaft, gloves,
# straps) clipped to white (255,255,250), a white-hot rod next to the gold blade before f1817. There the leather /
# wood specular is cut and roughened; the rims stay orange (BIBLE: only the sun rim and the blade edge are bright).
SPEC_SHOT = {"S13": (0.2, 0.3)}     # (specular scale, roughness add) for leather / wood
WARM_SHOTS = ("S02", "S06", "S07", "S08", "S09")
TEAL_WARM = ("#1F5C96", 0.36)
CACHE_DIR = os.path.join(core.CACHE, "characters")
CLOTH_DIR = os.path.join(CACHE_DIR, "cloth")
FPS = 24
PREROLL = 32
# motion review (S06 f721-733): running from the first pre-roll frame at 6 m/s kicked the capes like a pendulum
# (period ~1.7 s) that was still swinging at f0. In these shots the cloth pre-roll is longer and the party starts
# it standing, then accelerates smoothly over RUNUP (shot-local frames, velocity eases 0 -> full) and runs at full
# speed for the last 16 frames, so every position at lf >= RUNUP[1] (and every visible foot plant) is unchanged.
PREROLL_SHOT = {"S06": 88}
RUNUP = {"S06": (-72.0, -16.0)}
IKLOG = os.environ.get("PTY_IKLOG", "") != ""      # test only: log every frame with an IK shortfall > 3 cm
KEYS = ("RIA", "GOR", "SIE", "INE")
SIDE = {"L": 1.0, "R": -1.0}

CHARS = {
    "RIA": dict(height=1.72, pheno=dict(gender=0.0, muscle=0.7, weight=0.45, height=0.62, age=0.5, proportions=0.6)),
    "GOR": dict(height=1.98, pheno=dict(gender=1.0, muscle=0.9, weight=0.75, height=0.75, age=0.55, proportions=0.6)),
    "SIE": dict(height=1.85, pheno=dict(gender=0.5, muscle=0.3, weight=0.40, height=0.72, age=0.5, proportions=0.65)),
    "INE": dict(height=1.62, pheno=dict(gender=0.0, muscle=0.5, weight=0.40, height=0.50, age=0.5, proportions=0.6)),
}

PAL = dict(
    cream="#EDE3CF", gold="#C9A24A", cape="#A3322A", ria_leather="#4A3528",
    teal="#1F5C5A", bronze="#8C6A3A", mirror="#B8925E", boards="#4A3528",
    saffron="#D99A2B", veil="#E9D7B0", brass="#B08D57",
    moss="#3E5634", ine_leather="#5C4632",
    blade="#8D8F94", charge0="#F2B35B", charge1="#FFD27A", whitegold="#FFF3D6",
    drain="#8C8C8C", void="#0B0A0D", wood="#3A2A1E",
)


def log(msg):
    print(f"[characters] {msg}", flush=True)


# ================================================================ small math
def rq(axis, deg):
    return Quaternion(Vector(axis), math.radians(deg))


def _frame(v, n):
    v = Vector(v).normalized()
    n = Vector(n) - v * Vector(n).dot(v)
    if n.length < 1e-8:
        n = v.orthogonal()
    n.normalize()
    return Matrix((v, n, v.cross(n))).transposed()


def _align(v_rest, n_rest, v_new, n_new):
    """Rotation taking the (v_rest, n_rest) frame onto (v_new, n_new) (v exact)."""
    return (_frame(v_new, n_new) @ _frame(v_rest, n_rest).transposed()).to_quaternion()


def basis_zx(z, x):
    z = Vector(z).normalized()
    x = Vector(x) - z * Vector(x).dot(z)
    if x.length < 1e-8:
        x = z.orthogonal()
    x.normalize()
    return Matrix((x, z.cross(x), z)).transposed()


def basis_yz(y, z):
    y = Vector(y).normalized()
    z = Vector(z) - y * Vector(z).dot(y)
    if z.length < 1e-8:
        z = y.orthogonal()
    z.normalize()
    return Matrix((y.cross(z), y, z)).transposed()


def mat(loc, rot3):
    m = rot3.to_4x4() if rot3.__class__ is Matrix and len(rot3) == 3 else rot3.to_matrix().to_4x4()
    m.translation = Vector(loc)
    return m


def unscaled(m):
    r = m.to_3x3().normalized().to_4x4()
    r.translation = m.translation
    return r


def ss(e0, e1, x):
    return core.smoothstep(e0, e1, x)


def preroll(sid):
    return PREROLL_SHOT.get(sid, PREROLL)


def ease_trap(t, r=0.25):
    """0..1 -> 0..1 with a trapezoidal speed profile (linear speed ramps over the first / last fraction r):
    peak speed 1 / (1 - r) x the average (smoothstep peaks at 1.5x)."""
    t = min(1.0, max(0.0, t))
    v = 1.0 / (1.0 - r)
    if t < r:
        return v * t * t / (2 * r)
    if t > 1.0 - r:
        u = 1.0 - t
        return 1.0 - v * u * u / (2 * r)
    return v * (t - r / 2)


def lerpv(a, b, t):
    return Vector(a).lerp(Vector(b), t)


def blend_pose(a, b, t):
    """Interpolate two (loc, quat) poses."""
    return (lerpv(a[0], b[0], t), a[1].slerp(b[1], t))


def keyed(track, lf):
    """track: [(lf, value)] with value a float, Vector or (Vector, Quaternion); smoothstep between keys."""
    if lf <= track[0][0]:
        return track[0][1]
    for (fa, va), (fb, vb) in zip(track, track[1:]):
        if fa <= lf <= fb:
            t = ss(0.0, 1.0, (lf - fa) / max(1e-6, fb - fa))
            if isinstance(va, tuple):
                return blend_pose(va, vb, t)
            if isinstance(va, Vector):
                return va.lerp(vb, t)
            return va + (vb - va) * t
    return track[-1][1]


def bdir(fwd, left, up):
    return Vector((fwd, left, up)).normalized()


ARM_FROM_BODY = Matrix.Rotation(-math.pi / 2, 3, "Z")     # body frame (X fwd, Y left) -> armature (-Y fwd, X left)
ARM_FROM_BODY_Q = ARM_FROM_BODY.to_quaternion()


def body_rot(p, y, r):
    """Armature-space rotation from body-frame angles (deg): pitch forward, yaw left, roll left."""
    return rq((0, 0, 1), y) @ rq((1, 0, 0), p) @ rq((0, 1, 0), r)


# ================================================================ keys (bulk fcurves)
class Keys:
    def __init__(self):
        self.ch = {}

    def put(self, idb, path, f, value, index=None):
        if index is None and hasattr(value, "__len__"):
            for i, v in enumerate(value):
                self.put(idb, path, f, float(v), i)
            return
        idx = 0 if index is None else index
        k = (id(idb), path, idx)
        e = self.ch.get(k)
        if e is None:
            e = self.ch[k] = (idb, path, idx, [], [])
        e[3].append(float(f))
        e[4].append(float(value))

    def flush(self):
        for idb, path, idx, fs, vs in self.ch.values():
            _write_fcurve(idb, path, idx, fs, vs)
        self.ch.clear()


def _write_fcurve(idb, path, idx, fs, vs):
    ad = idb.animation_data or idb.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(f"PTY_ACT_{idb.name}")
    fc = None
    try:
        fc = ad.action.fcurve_ensure_for_datablock(idb, path, index=idx)
    except Exception:
        fc = None
    if fc is None:
        for f, v in zip(fs, vs):
            core.key(idb, path, f, v, index=idx if "[" not in path or "rotation" in path or "location" in path else -1)
        return
    kp = fc.keyframe_points
    n0 = len(kp)
    kp.add(len(fs))
    flat = np.empty(2 * (n0 + len(fs)), np.float32)
    kp.foreach_get("co", flat)
    flat[2 * n0::2] = fs
    flat[2 * n0 + 1::2] = vs
    kp.foreach_set("co", flat)
    try:
        kp.foreach_set("interpolation", np.full(len(kp), 1, np.int32))
    except Exception:
        for p in kp:
            p.interpolation = "LINEAR"
    fc.update()


# ================================================================ materials
def _rgba(color):
    """'#hex' or ('#hex', k): linear RGBA, optionally scaled (albedo kept below clipping under the
    low sun: a vertical face receives the full G/sin(e) sun energy, ~30x the ground)."""
    if isinstance(color, tuple) and isinstance(color[0], str):
        c = core.hex_rgba(color[0])
        return (c[0] * color[1], c[1] * color[1], c[2] * color[1], 1.0)
    return core.hex_rgba(color) if isinstance(color, str) else color


def _attr(n, name, kind="VIEW_LAYER"):
    a = n.new("ShaderNodeAttribute")
    a.attribute_type = kind
    a.attribute_name = name
    return a.outputs["Fac"]


def _mix(n, fac, a, b, blend="MIX"):
    m = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": blend})
    n._feed(m.inputs["Factor"], fac)
    n._feed(m.inputs[6], a)
    n._feed(m.inputs[7], b)
    return m.outputs[2]


def _noise(n, scale, detail=4.0, rough=0.55, coord=None):
    t = n.new("ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
    if coord is not None:
        n.link(coord, t.inputs["Vector"])
    return t


def _base_mat(name):
    mat = bpy.data.materials.get(name)
    if mat:
        return mat, None, None, None
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    n.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
    tc = n.new("ShaderNodeTexCoord")
    return mat, n, bsdf, tc


def _dirt(n, tc, col, amount=0.35, height=0.5, dust="#6B5A4A", dust_k=1.0, grime=1.0):
    """Dust toward the feet (object Z: body pieces are authored in rest armature space) + grime. dust_k scales
    the dust colour to the cloth's own albedo level (a bright brown dust on a dark dyed cloth turned Gorvan's
    teal gambeson olive / lime under the orange sun)."""
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(tc.outputs["Object"], sep.inputs[0])
    zf = n.new("ShaderNodeMapRange", props={"clamp": True})
    n.link(sep.outputs["Z"], zf.inputs["Value"])
    zf.inputs["From Min"].default_value = 0.0
    zf.inputs["From Max"].default_value = height
    zf.inputs["To Min"].default_value = amount
    zf.inputs["To Max"].default_value = 0.0
    g = _noise(n, 4.0, 3.0, 0.6, coord=tc.outputs["Object"])
    gm = n.math("MULTIPLY", n.math("SUBTRACT", g.outputs["Fac"], 0.5), 0.5 * grime)
    fac = n.math("ADD", zf.outputs["Result"], n.math("MAXIMUM", gm, 0.0), clamp_=True)
    dc = core.hex_rgba(dust)
    return _mix(n, fac, col, (dc[0] * dust_k, dc[1] * dust_k, dc[2] * dust_k, 1.0))


def _aura(n, col):
    """King's colour-drain aura (BIBLE 6.2): saturation 0.6 + 0.4 clamp((d-8)/40) by distance to DK_Root."""
    oi = n.new("ShaderNodeObjectInfo")
    d = n.new("ShaderNodeVectorMath", props={"operation": "DISTANCE"})
    n.link(oi.outputs["Location"], d.inputs[0])
    d.inputs[1].default_value = clock.KING_ROOT
    k = n.math("MULTIPLY", n.math("SUBTRACT", d.outputs["Value"], 8.0), 1.0 / 40.0, clamp_=True)
    sat = n.math("ADD", 0.6, n.math("MULTIPLY", k, 0.4))
    hs = n.new("ShaderNodeHueSaturation")
    n.link(sat, hs.inputs["Saturation"])
    n._feed(hs.inputs["Color"], col)
    return hs.outputs["Color"]


def _sky_term(n, bsdf, normal, tint, k, fres_floor=0.45):
    """Reflected-sky emission (as armies' mirror shields): the world gives glossy surfaces almost no sky
    to reflect (indirect <= 0.05), so polished bronze / glass would read black. Emission = fresnel *
    env(reflected view ray) * tint * k * act gain, env = haze at the horizon -> act zenith above, sunlit
    salt below. k = 0 (e.g. S13, where the party must hold as silhouettes) leaves the BSDF untouched."""
    g = k * CFG["sky_gain"]
    if g <= 0.0:
        return
    geo = n.new("ShaderNodeNewGeometry")
    rv = n.new("ShaderNodeVectorMath", props={"operation": "REFLECT"})
    neg = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
    n.link(geo.outputs["Incoming"], neg.inputs[0])
    neg.inputs["Scale"].default_value = -1.0
    n.link(neg.outputs[0], rv.inputs[0])
    n.link(normal if normal is not None else geo.outputs["Normal"], rv.inputs[1])
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(rv.outputs[0], sep.inputs[0])
    up = n.math("POWER", n.math("MAXIMUM", sep.outputs["Z"], 0.0), 0.6)
    sky = _mix(n, up, core.hex_rgba(CFG["hor"]), core.hex_rgba(CFG["zen"]))
    below = n.math("LESS_THAN", sep.outputs["Z"], -0.02)
    env = _mix(n, below, sky, core.hex_rgba(CFG["gnd"]))
    env = _mix(n, 1.0, env, _rgba(tint), blend="MULTIPLY")
    lw = n.new("ShaderNodeLayerWeight", Blend=0.5)
    if normal is not None:
        n.link(normal, lw.inputs["Normal"])
    fres = n.math("ADD", fres_floor, n.math("MULTIPLY", lw.outputs["Fresnel"], 1.0 - fres_floor), clamp_=True)
    n.link(env, bsdf.inputs["Emission Color"])
    n.link(n.math("MULTIPLY", fres, g), bsdf.inputs["Emission Strength"])


def mat_fabric(name, color, rough=0.9, var=0.12, weave=45.0, dirt=0.35, sheen=0.3, grey_prop=None, mail=0.0,
               spec=0.5, grime=1.0):
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = spec
    c = _rgba(color)
    t = _noise(n, 7.0, 4.0, 0.6, coord=tc.outputs["Object"])
    darker = tuple(x * (1 - var * 2) for x in c[:3]) + (1.0,)
    col = _mix(n, t.outputs["Fac"], darker, c)
    if grey_prop:
        col = _mix(n, _attr(n, grey_prop, "OBJECT"), col, core.hex_rgba(PAL["drain"]))
    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    col = _dirt(n, tc, col, amount=dirt, dust_k=max(0.15, min(1.0, lum / 0.107)), grime=grime)
    col = _aura(n, col)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = rough
    for k in ("Sheen Weight", "Sheen"):
        if k in bsdf.inputs:
            bsdf.inputs[k].default_value = sheen
            break
    wv = n.new("ShaderNodeTexWave", props={"wave_type": "BANDS"}, Scale=weave, Distortion=3.0)
    n.link(tc.outputs["Object"], wv.inputs["Vector"])
    bump = n.new("ShaderNodeBump", Strength=0.12, Distance=0.002)
    if mail > 0:
        # quilted gambeson (horizontal channels) with riveted mail rings showing through: a fine Voronoi
        # ring pattern plus quilting bands; the mail cells get a little steel sheen
        q = n.new("ShaderNodeTexWave", props={"wave_type": "BANDS", "bands_direction": "Z"}, Scale=3.2,
                  Distortion=0.4)
        n.link(tc.outputs["Object"], q.inputs["Vector"])
        vo = n.new("ShaderNodeTexVoronoi", props={"feature": "F1"}, Scale=150.0)
        n.link(tc.outputs["Object"], vo.inputs["Vector"])
        ring = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", vo.outputs["Distance"], 0.32)), 6.0), clamp_=True)
        h = n.math("ADD", n.math("MULTIPLY", q.outputs["Fac"], 0.6), n.math("MULTIPLY", ring, 0.4 * mail))
        n.link(h, bump.inputs["Height"])
        bump.inputs["Strength"].default_value = 0.35
        if "Specular IOR Level" in bsdf.inputs:
            n.link(n.math("ADD", spec, n.math("MULTIPLY", ring, 0.12 * mail)), bsdf.inputs["Specular IOR Level"])
    else:
        n.link(wv.outputs["Fac"], bump.inputs["Height"])
    n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = c
    return mat


def mat_boards(name="PTY_M_ShieldBoards"):
    """Back of the tower shield: dark #4A3528 vertical boards with seams and grain."""
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    c = _rgba((PAL["boards"], 0.45))        # sun-facing faces get ~25x the ground light: keep the boards dark brown
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(tc.outputs["Object"], sep.inputs[0])
    fr = n.math("FRACT", n.math("ADD", n.math("DIVIDE", sep.outputs["X"], 0.183), 0.5))
    seam = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", n.math("ABSOLUTE", n.math("SUBTRACT", fr, 0.5)), 2.0))
    seam = n.math("POWER", seam, 14.0)                 # 1 on the seam line, 0 across the board
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (40.0, 40.0, 3.0)
    n.link(tc.outputs["Object"], mp.inputs["Vector"])
    gr = n.new("ShaderNodeTexNoise", Scale=3.0, Detail=6.0, Roughness=0.7)
    n.link(mp.outputs["Vector"], gr.inputs["Vector"])
    col = _mix(n, gr.outputs["Fac"], tuple(x * 0.7 for x in c[:3]) + (1,), tuple(min(1, x * 1.25) for x in c[:3]) + (1,))
    col = _mix(n, seam, col, core.hex_rgba("#140D09"))
    col = _dirt(n, tc, col, amount=0.25)
    n.link(col, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.78
    bump = n.new("ShaderNodeBump", Strength=0.4, Distance=0.004)
    n.link(n.math("ADD", n.math("MULTIPLY", seam, -1.0), n.math("MULTIPLY", gr.outputs["Fac"], 0.3)), bump.inputs["Height"])
    n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = c
    return mat


def mat_leather(name, color, rough=0.6, dirt=0.3):
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    k_s, r_s = SPEC_SHOT.get(CFG["sid"], (1.0, 0.0))
    rough = rough + r_s
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5 * k_s
    c = core.hex_rgba(color)
    t = _noise(n, 22.0, 6.0, 0.65, coord=tc.outputs["Object"])
    lighter = tuple(min(1.0, x * 1.6) for x in c[:3]) + (1.0,)
    wear = n.math("POWER", t.outputs["Fac"], 3.0)
    col = _mix(n, wear, c, lighter)
    col = _dirt(n, tc, col, amount=dirt)
    col = _aura(n, col)
    n.link(col, bsdf.inputs["Base Color"])
    rr = n.math("ADD", n.math("MULTIPLY", t.outputs["Fac"], 0.25), rough - 0.12)
    n.link(rr, bsdf.inputs["Roughness"])
    bump = n.new("ShaderNodeBump", Strength=0.25, Distance=0.002)
    n.link(t.outputs["Fac"], bump.inputs["Height"])
    n.link(bump.outputs["Normal"], bsdf.inputs["Normal"])
    mat.diffuse_color = c
    return mat


def mat_metal(name, color, rough=0.32, patina=None, patina_amt=0.3, dirt=0.25, sky=0.0):
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    if sky > 0:
        _sky_term(n, bsdf, None, color, sky)
    c = core.hex_rgba(color)
    # down-sun shots (camera with the sun at its back): the low sun reflects straight back off flat armour faces
    # at ~25x the ground light and clipped them white ("chrome robot", S09). Darker, rougher metal there.
    g_m, r_m = METAL_SHOT.get(CFG["sid"], (1.0, 0.0))
    c = (c[0] * g_m, c[1] * g_m, c[2] * g_m, 1.0)
    rough = rough + r_m
    t = _noise(n, 6.0, 5.0, 0.6, coord=tc.outputs["Object"])
    col = _mix(n, t.outputs["Fac"], tuple(x * 0.72 for x in c[:3]) + (1.0,), c)
    if patina:
        p = _noise(n, 14.0, 6.0, 0.7, coord=tc.outputs["Object"])
        pm = n.new("ShaderNodeMapRange", props={"clamp": True})
        n.link(p.outputs["Fac"], pm.inputs["Value"])
        pm.inputs["From Min"].default_value = 1.0 - patina_amt
        pm.inputs["From Max"].default_value = 1.0 - patina_amt + 0.12
        col = _mix(n, pm.outputs["Result"], col, core.hex_rgba(patina))
        n.link(n.math("SUBTRACT", 1.0, pm.outputs["Result"]), bsdf.inputs["Metallic"])
    else:
        bsdf.inputs["Metallic"].default_value = 1.0
    col = _dirt(n, tc, col, amount=dirt, dust="#5A4A3C")
    n.link(col, bsdf.inputs["Base Color"])
    mp = n.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (60.0, 4.0, 60.0)
    n.link(tc.outputs["Object"], mp.inputs["Vector"])
    s = n.new("ShaderNodeTexNoise", Scale=4.0, Detail=8.0, Roughness=0.7)
    n.link(mp.outputs["Vector"], s.inputs["Vector"])
    n.link(n.math("ADD", n.math("MULTIPLY", s.outputs["Fac"], 0.22), rough - 0.1), bsdf.inputs["Roughness"])
    mat.diffuse_color = c
    return mat


def mat_enamel(name, color, chip="#8A8C90", rough=0.4, dirt=0.3, chip_amt=0.66):
    """Painted plate with chipped spots showing metal (edge wear)."""
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    k_s, r_s = SPEC_SHOT.get(CFG["sid"], (1.0, 0.0))      # S13: no white grazing glints on plates / chips
    rough = rough + r_s
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5 * k_s
    c = _rgba(color)
    t = _noise(n, 16.0, 7.0, 0.7, coord=tc.outputs["Object"])
    cm = n.new("ShaderNodeMapRange", props={"clamp": True})
    n.link(t.outputs["Fac"], cm.inputs["Value"])
    cm.inputs["From Min"].default_value = chip_amt
    cm.inputs["From Max"].default_value = chip_amt + 0.04
    v = _noise(n, 5.0, 3.0, 0.5, coord=tc.outputs["Object"])
    shade = _mix(n, v.outputs["Fac"], tuple(x * 0.82 for x in c[:3]) + (1,), c)
    col = _mix(n, cm.outputs["Result"], shade, core.hex_rgba(chip))
    col = _dirt(n, tc, col, amount=dirt)
    col = _aura(n, col)
    n.link(col, bsdf.inputs["Base Color"])
    n.link(cm.outputs["Result"], bsdf.inputs["Metallic"])
    n.link(n.math("ADD", n.math("MULTIPLY", v.outputs["Fac"], 0.15), rough), bsdf.inputs["Roughness"])
    mat.diffuse_color = c
    return mat


def mat_mirror(name="PTY_M_Mirror"):
    """Convex bronze face of the tower shield: metallic, roughness ~0.18 with a verdigris patina mask
    (rough, non-metal) and the reflected-sky term (off in S13 so the party holds as silhouettes)."""
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    c = core.hex_rgba(PAL["mirror"])
    t = _noise(n, 2.0, 3.0, 0.5, coord=tc.outputs["Object"])
    col = _mix(n, t.outputs["Fac"], tuple(x * 0.82 for x in c[:3]) + (1,), c)
    p = _noise(n, 5.5, 6.0, 0.7, coord=tc.outputs["Object"])
    pm = n.new("ShaderNodeMapRange", props={"clamp": True})
    n.link(p.outputs["Fac"], pm.inputs["Value"])
    pm.inputs["From Min"].default_value = 0.6
    pm.inputs["From Max"].default_value = 0.68
    # keep the patina off the reflection centre line (S07 / S14 reflection points): |x| < 0.12
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(tc.outputs["Object"], sep.inputs[0])
    clean = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", n.math("SUBTRACT", 0.2, n.math("ABSOLUTE", sep.outputs["X"])), 12.0), clamp_=True)
    pat = n.math("MULTIPLY", pm.outputs["Result"], clean)
    col = _mix(n, pat, col, core.hex_rgba("#3F6E5E"))
    n.link(col, bsdf.inputs["Base Color"])
    n.link(n.math("SUBTRACT", 1.0, pat), bsdf.inputs["Metallic"])
    s = _noise(n, 7.0, 3.0, 0.5, coord=tc.outputs["Object"])
    rough = n.math("ADD", n.math("MULTIPLY", n.math("POWER", s.outputs["Fac"], 3.0), 0.12), 0.15)
    n.link(n.math("ADD", rough, n.math("MULTIPLY", pat, 0.5)), bsdf.inputs["Roughness"])
    _sky_term(n, bsdf, None, PAL["mirror"], 0.6 if CFG["sid"] != "S13" else 0.0)
    mat.diffuse_color = c
    return mat


def mat_blade(name="PTY_M_Dawnedge"):
    """Matte grey #8D8F94 when empty. Emission fills tip -> hilt by wc_charge (#F2B35B -> #FFD27A);
    #FFF3D6 only once wc_charge reaches 1.0 (global f1817). Object Z = 0 at the guard, 1.0 at the tip.
    Object property pty_shimmer (sun on the blade, 0 under smoke) drives the tip glint."""
    mat, n, bsdf, tc = _base_mat(name)
    if n is None:
        return mat
    c = core.hex_rgba(PAL["blade"])
    t = _noise(n, 30.0, 5.0, 0.6, coord=tc.outputs["Object"])
    grey = _mix(n, t.outputs["Fac"], tuple(x * 0.85 for x in c[:3]) + (1,), c)
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(tc.outputs["Object"], sep.inputs[0])
    u = sep.outputs["Z"]
    ch = _attr(n, "wc_charge")
    d = n.math("SUBTRACT", u, n.math("SUBTRACT", 1.0, ch))      # > 0 inside the filled tip part
    fill = n.new("ShaderNodeMapRange", props={"clamp": True})
    n.link(d, fill.inputs["Value"])
    fill.inputs["From Min"].default_value = -0.004
    fill.inputs["From Max"].default_value = 0.012
    inblade = n.math("GREATER_THAN", u, 0.0)
    fillv = n.math("MULTIPLY", fill.outputs["Result"], inblade)
    # matte grey sunglass (metallic 0.1, roughness 0.8): no grazing low-sun sheen that could read as charge
    # (S13 looks straight into the sun past the blade); the charge reads only through its emission
    bsdf.inputs["Metallic"].default_value = 0.1
    bsdf.inputs["Roughness"].default_value = 0.8
    # the filled part is all emission: no diffuse / specular lift (a grey sheen paled the gold toward (240,204,160))
    n.link(_mix(n, fillv, grey, (0.01, 0.008, 0.006, 1.0)), bsdf.inputs["Base Color"])
    if "Specular IOR Level" in bsdf.inputs:
        n.link(n.math("SUBTRACT", 0.4, n.math("MULTIPLY", fillv, 0.4)), bsdf.inputs["Specular IOR Level"])
    # bright band (~4 cm) riding the fill front, only while the blade is filling
    band = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, n.math("MINIMUM", n.math("MULTIPLY", n.math("ABSOLUTE", d), 24.0), 1.0)),
                  n.math("MULTIPLY", inblade, n.math("GREATER_THAN", ch, 0.001)))
    white = _attr(n, "pty_white", "OBJECT")                    # 0 before global f1817, 1 from it (keyed)
    band = n.math("MULTIPLY", band, n.math("SUBTRACT", 1.0, white))
    # review r2: the filled part reads #F2B35B just behind the front -> #FFD27A at the tip, with a brighter band
    # (<= ~(255,215,150) on screen) at the front; #FFF3D6 only once pty_white = 1 (global f1817). Colours and
    # strengths are the scene-linear values that AgX - Medium High Contrast shows as those hexes (post exposure).
    t_al = n.math("DIVIDE", d, n.math("MAXIMUM", ch, 0.05))
    t_al = n.math("MINIMUM", n.math("MAXIMUM", t_al, 0.0), 1.0)
    (c_lo, s_lo), (c_hi, s_hi), (c_bd, s_bd), (c_wh, s_wh) = (BLADE_EMIT[k] for k in ("lo", "hi", "band", "white"))
    col = _mix(n, t_al, c_lo, c_hi)
    st = n.math("ADD", s_lo, n.math("MULTIPLY", t_al, s_hi - s_lo))
    bmx = n.math("MINIMUM", band, 1.0)
    col = _mix(n, bmx, col, c_bd)
    st = n.math("ADD", st, n.math("MULTIPLY", bmx, n.math("SUBTRACT", s_bd, st)))
    col = _mix(n, white, col, c_wh)
    st = n.math("ADD", st, n.math("MULTIPLY", white, n.math("SUBTRACT", s_wh, st)))
    E = _attr(n, "pty_emis", "OBJECT")                          # per-shot exposure compensation 2^-EV
    # per-shot calibration of the gold fill (BLADE_SHOT_K, measured on full-build stills: compositor grade slope,
    # fog glow of the nearby sun, the S14 lens in front of the blade); the white-gold phase (pty_white) is untouched
    G = _attr(n, "pty_gain", "OBJECT")
    E = n.math("MULTIPLY", E, n.math("ADD", G, n.math("MULTIPLY", white, n.math("SUBTRACT", 1.0, G))))
    sh = _attr(n, "pty_shimmer", "OBJECT")
    tn = _noise(n, 18.0, 2.0, 0.5, coord=tc.outputs["Object"])
    tipm = n.new("ShaderNodeMapRange", props={"clamp": True})
    n.link(u, tipm.inputs["Value"])
    tipm.inputs["From Min"].default_value = 0.9
    tipm.inputs["From Max"].default_value = 1.0
    shim = n.math("MULTIPLY", n.math("MULTIPLY", tipm.outputs["Result"], n.math("ADD", 0.35, tn.outputs["Fac"])),
                  n.math("MULTIPLY", sh, n.math("GREATER_THAN", ch, 0.0005)))
    # the tip shimmer (sun on the blade) adds at most up to the band level; it carries the first gold at c ~ 0
    shim_k = n.math("MULTIPLY", shim, n.math("SUBTRACT", 1.0, n.math("MULTIPLY", fillv, 0.75)))
    strength = n.math("MULTIPLY", n.math("MULTIPLY", fillv, st), BLADE_K["fill"])
    strength = n.math("ADD", strength, n.math("MULTIPLY", shim_k, BLADE_K["glint"]))
    strength = n.math("MINIMUM", strength, n.math("ADD", s_bd * BLADE_K["fill"], n.math("MULTIPLY", white, 100.0)))
    n.link(col, bsdf.inputs["Emission Color"])
    n.link(n.math("MULTIPLY", strength, E), bsdf.inputs["Emission Strength"])
    mat.diffuse_color = c
    return mat


# Dawnedge emission (linear colours / strengths at exposure 0; pty_emis rescales by 2^-exposure).
# Calibrated on renders (AgX Medium High Contrast) so the fill reads #F2B35B -> #FFD27A and the
# fill-front band stays below ~(255,215,150) before f1817.
BLADE_EMIT = {"lo": ((1.0, 0.362, 0.0, 1.0), 1.47),       # #F2B35B
              "hi": ((1.0, 0.52, 0.0, 1.0), 1.94),        # #FFD27A
              "band": ((1.0, 0.67, 0.0, 1.0), 2.3),       # ~(255,215,150): the brightest a filling blade gets
              "white": ((1.0, 0.64, 0.036, 1.0), 6.2)}    # #FFF3D6 (from f1817 only)
BLADE_K = dict(fill=1.0, glint=1.0)
# Per-shot gain on the gold fill before f1817 (1.0 = the AgX calibration above). Measured on full-build draft stills
# (review r2 H3): S13's blade sits ~60 px from the sun disc and its fog glow added ~20 % (the fill read pale,
# (242,204,147)); S14's blade is seen through the edge of Siel's lens (tip ~0.65x, front ~0.94x); S10-S12 are
# graded with a 1.2 slope and the blade lies over the lifted gold band, where its fog glow turned the pixels
# around it cream (~(249,222,192), S11 f1420 at 100 %); 0.6 keeps it below the glare threshold.
BLADE_SHOT_K = {"S10": 0.6, "S11": 0.6, "S12": 0.6, "S13": 0.8, "S14": 1.25}


def mat_glass(name="PTY_M_Lens"):
    """Ring lens: thin clear glass (IOR 1.5, roughness 0) in every shot: a Transparent BSDF (the transmitted
    background, no refraction offset, as through a 2 cm slab) mixed by the IOR-1.5 Fresnel with a black, roughness-0
    glossy layer that carries the reflected-sky term. Review r2: the Principled transmission-1 version fell back to
    the dim world probe (EEVEE did not ray-trace its refraction), so in S14 the lens rendered as an opaque dark
    dish in front of Ria and the relay read as two shields; this one shows the sky, Ria and her blade through it."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    tr = n.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = core.hex_rgba("#FBF6EC")
    gl = n.new("ShaderNodeBsdfPrincipled")
    gl.inputs["Base Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    gl.inputs["Roughness"].default_value = 0.0
    gl.inputs["IOR"].default_value = 1.5
    _sky_term(n, gl, None, "#FFF4E2", 0.6 if CFG["sid"] != "S13" else 0.0, fres_floor=0.05)
    fr = n.new("ShaderNodeFresnel", IOR=1.5)
    mx = n.new("ShaderNodeMixShader")
    n.link(n.math("ADD", 0.04, n.math("MULTIPLY", fr.outputs["Fac"], 0.96), clamp_=True), mx.inputs[0])
    n.link(tr.outputs[0], mx.inputs[1])
    n.link(gl.outputs[0], mx.inputs[2])
    n.link(mx.outputs[0], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = True       # the far face of the slab would show total internal reflection
    mat.diffuse_color = (0.9, 0.85, 0.75, 0.2)
    return mat


def mat_ghost(name="PTY_M_Ghost"):
    """S15 dash afterimages: additive gold (Transparent + Emission), alpha from object property
    pty_ghost_a (0.6 / 0.4 / 0.2 x the dash envelope); rims brighter so the copy keeps Ria's shape."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    tr = n.new("ShaderNodeBsdfTransparent")
    tr.inputs["Color"].default_value = (1, 1, 1, 1)
    em = n.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = core.hex_rgba("#F59A24")
    lw = n.new("ShaderNodeLayerWeight", Blend=0.45)
    a = _attr(n, "pty_ghost_a", "OBJECT")
    rim = n.math("ADD", 0.35, n.math("MULTIPLY", lw.outputs["Facing"], 1.0))
    # ~3 stacked layers (cloth, armour, cape) add up: 0.65 keeps the 0.6 ghost a pale gold, not white
    n.link(n.math("MULTIPLY", n.math("MULTIPLY", rim, a), 0.65 * 2.0 ** (-CFG["exposure"])), em.inputs["Strength"])
    add = n.new("ShaderNodeAddShader")
    n.link(tr.outputs[0], add.inputs[0])
    n.link(em.outputs[0], add.inputs[1])
    n.link(add.outputs[0], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    mat.use_backface_culling = True
    mat.diffuse_color = (1.0, 0.75, 0.35, 0.4)
    return mat


def materials():
    M = {}
    M["ria_cloth"] = mat_fabric("PTY_M_RiaGambeson", (PAL["cream"], 0.22), var=0.10)
    M["ria_leather"] = mat_leather("PTY_M_RiaLeather", PAL["ria_leather"])
    M["ria_plate"] = mat_enamel("PTY_M_RiaPlate", (PAL["cream"], 0.26), chip="#6E6A64")
    M["gold"] = mat_metal("PTY_M_Gold", PAL["gold"], rough=0.3)
    # Dawnedge guard + pommel: darker, satin gold, so the low-sun rim on the guard never reads as the
    # reserved white-gold next to the blade (S13 looks straight into the sun past it)
    M["hilt"] = mat_metal("PTY_M_Hilt", "#8E6E36", rough=0.78, dirt=0.15)
    M["ria_cape"] = mat_fabric("PTY_M_RiaCape", (PAL["cape"], 0.22), var=0.14, dirt=0.3, grey_prop="pty_grey", sheen=0.2)
    M["ria_hood"] = mat_fabric("PTY_M_RiaHood", ("#E3D7BF", 0.22), var=0.12)
    M["ria_tunic"] = mat_fabric("PTY_M_RiaTunic", (PAL["cream"], 0.2), var=0.12)
    # Gorvan: teal gambeson with mail on torso and skirt, bronze only on pauldrons, helm and trim,
    # dark blued steel elsewhere (roughness ~0.4 so nothing chromes out under the low sun)
    # r2: the gambeson read lime (155,136,20) in S09: the orange sun's specular on a dark cloth outweighed its teal
    # diffuse, and the bright brown dust mixed into it (now scaled to the cloth's albedo). Dull cloth (specular 0.1),
    # darker albedo: a dark teal under the 2300 K key
    # in the warm, sun-keyed shots the 2300-2700 K sun carries almost no blue, so #1F5C5A rendered olive / lime;
    # there the dye is pushed toward blue so it still reads as a dark teal (TEAL_WARM)
    M["gor_cloth"] = mat_fabric("PTY_M_GorGambeson", TEAL_WARM if CFG["sid"] in WARM_SHOTS else (PAL["teal"], 0.42),
                                var=0.12, sheen=0.03, mail=1.0, rough=0.85, spec=0.1, dirt=0.1, grime=0.15)
    M["gor_dark"] = mat_fabric("PTY_M_GorUnder", ("#2E2B27", 0.8), var=0.1, sheen=0.1)
    M["bronze"] = mat_metal("PTY_M_Bronze", PAL["bronze"], rough=0.40, patina="#3F7A6A", patina_amt=0.26, sky=0.25)
    M["bronze_trim"] = mat_metal("PTY_M_BronzeTrim", "#9A7A48", rough=0.38)
    M["gor_steel"] = mat_metal("PTY_M_GorSteel", "#55585E", rough=0.42, dirt=0.3, sky=0.2)
    M["mirror"] = mat_mirror()
    M["teal_paint"] = mat_enamel("PTY_M_TealPaint", (PAL["teal"], 0.6), chip="#8C6A3A", chip_amt=0.62, rough=0.5)
    M["gor_leather"] = mat_leather("PTY_M_GorLeather", "#3B2C22")
    M["gor_shield_back"] = mat_boards()
    M["ria_tabard"] = mat_fabric("PTY_M_RiaTabard", (PAL["cream"], 0.24), var=0.08, weave=60.0, sheen=0.25)
    M["ghost"] = mat_ghost()
    # motion review (S11 f1394): the slowly raised ring threw a one-frame specular star off its thin rim; in the
    # plaza shots it is rougher so the sun glint spreads over several frames (S12 is already +0.3 via METAL_SHOT)
    M["ring_brass"] = mat_metal("PTY_M_RingBrass", "#9C7A45", rough=0.5 if CFG["sid"] in ("S10", "S11") else 0.34,
                                sky=0.4)
    M["sie_robe"] = mat_fabric("PTY_M_SielRobe", (PAL["saffron"], 0.13), var=0.12, sheen=0.2)
    M["sie_veil"] = mat_fabric("PTY_M_SielVeil", (PAL["veil"], 0.22), var=0.06, weave=90.0, sheen=0.3, dirt=0.1)
    M["brass"] = mat_metal("PTY_M_Brass", PAL["brass"], rough=0.3)
    M["wood"] = mat_leather("PTY_M_Wood", PAL["wood"], rough=0.55, dirt=0.1)
    M["ine_cloth"] = mat_fabric("PTY_M_IneTunic", PAL["moss"], var=0.14)
    M["ine_leather"] = mat_leather("PTY_M_IneLeather", PAL["ine_leather"])
    M["boot"] = mat_leather("PTY_M_Boot", "#2A211B", dirt=0.5)
    M["glove"] = mat_leather("PTY_M_Glove", "#33261D")
    M["void"] = core.material("PTY_M_Void", PAL["void"], rough=1.0, specular=0.0)
    M["blade"] = mat_blade()
    M["lens"] = mat_glass()
    M["steel"] = mat_metal("PTY_M_Steel", "#7C7E83", rough=0.4)
    M["string"] = core.material("PTY_M_String", "#CDBF9E", rough=0.8)
    M["fletch"] = core.material("PTY_M_Fletch", "#D8D2C4", rough=0.9)
    M["horn"] = core.material("PTY_M_Horn", "#D9CBAE", rough=0.45)
    return M


# ================================================================ MPFB base humans (cached)
def base_path(key):
    return os.path.join(CACHE_DIR, f"{key.lower()}_base_{BASE_VERSION}.blend")


def make_base(key):
    import addon_utils
    addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
    from bl_ext.user_default.mpfb.services.humanservice import HumanService
    t0 = time.time()
    hi = HumanService._create_default_human_info_dict()
    hi["phenotype"].update(CHARS[key]["pheno"])
    hi["rig"] = "default"
    ds = HumanService.get_default_deserialization_settings()
    ds["load_clothes"] = False
    ds["subdiv_levels"] = 0
    before = set(bpy.data.objects)
    body = HumanService.deserialize_from_dict(hi, ds)
    rig = body.parent
    for o in [o for o in bpy.data.objects if o not in before and o not in (body, rig)]:
        bpy.data.objects.remove(o)
    me = body.data
    if me.shape_keys:
        mix = body.shape_key_add(name="mix", from_mix=True)
        co = np.empty(len(me.vertices) * 3, np.float32)
        mix.data.foreach_get("co", co)
        body.shape_key_clear()
        me.vertices.foreach_set("co", co)
    gi = body.vertex_groups["body"].index
    bm = bmesh.new()
    bm.from_mesh(me)
    dl = bm.verts.layers.deform.active
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if v[dl].get(gi, 0.0) < 0.5], context="VERTS")
    bm.to_mesh(me)
    bm.free()
    for m in list(body.modifiers):
        if m.type != "ARMATURE":
            body.modifiers.remove(m)
    me.materials.clear()
    body.name = me.name = f"PTYB_{key}_body"
    rig.name = rig.data.name = f"PTYB_{key}_rig"
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    rig["pty_h"] = float(co.reshape(-1, 3)[:, 2].max())
    os.makedirs(CACHE_DIR, exist_ok=True)
    bpy.data.libraries.write(base_path(key), {rig, body}, compress=True)
    log(f"{key}: MPFB base generated in {time.time() - t0:.1f}s, raw height {rig['pty_h']:.3f}")
    for ob in (body, rig):
        data = ob.data
        bpy.data.objects.remove(ob)
        if data.users == 0:
            (bpy.data.meshes if isinstance(data, bpy.types.Mesh) else bpy.data.armatures).remove(data)


def load_base(key, col):
    if not os.path.exists(base_path(key)):
        make_base(key)
    with bpy.data.libraries.load(base_path(key), link=False) as (src, dst):
        dst.objects = [n for n in src.objects if n.startswith(f"PTYB_{key}_")]
    rig = body = None
    for ob in dst.objects:
        col.objects.link(ob)
        if ob.type == "ARMATURE":
            rig = ob
        else:
            body = ob
    rig.name = f"PTY_{key}_Rig"
    body.name = f"PTY_{key}_Body"
    body.parent = rig
    body.matrix_parent_inverse = Matrix.Identity(4)
    return rig, body


# ================================================================ rig: FK / IK / grips
ARM = ("clavicle", "shoulder01", "upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist")
LEG = ("pelvis", "upperleg01", "upperleg02", "lowerleg01", "lowerleg02", "foot")
SPINE = ("root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "neck03", "head")
FINGERS = tuple([f"finger{i}-{j}" for i in range(1, 6) for j in range(1, 4)])
SPINE_W = (("spine05", 0.15), ("spine04", 0.35), ("spine03", 0.55), ("spine02", 0.8), ("spine01", 1.0))


class Rig:
    def __init__(self, key, rig, body):
        self.key, self.rig, self.body = key, rig, body
        self.H = CHARS[key]["height"]
        self.s = self.H / float(rig["pty_h"])
        bones = rig.data.bones
        self.rest = {b.name: b.matrix_local.copy() for b in bones}
        self.rest_inv = {n: m.inverted() for n, m in self.rest.items()}
        self.B = {n: m.to_quaternion() for n, m in self.rest.items()}
        self.Binv = {n: q.inverted() for n, q in self.B.items()}
        self.par = {b.name: (b.parent.name if b.parent else None) for b in bones}
        self.h = {n: m.translation.copy() for n, m in self.rest.items()}
        self.t = {b.name: b.tail_local.copy() for b in bones}
        need = set(SPINE) | {f"{b}.{s}" for s in "LR" for b in ARM + LEG + FINGERS}
        need = {n for n in need if n in self.rest}
        for n in list(need):
            p = self.par[n]
            while p:
                need.add(p)
                p = self.par[p]
        depth = {}

        def d(n):
            if n not in depth:
                depth[n] = 0 if self.par[n] is None else d(self.par[n]) + 1
            return depth[n]
        self.order = sorted(need, key=lambda n: (d(n), n))
        self.limb = {}
        for s in "LR":
            self.limb["arm" + s] = self._limb(f"upperarm01.{s}", f"lowerarm01.{s}", f"wrist.{s}", Vector((0, 1, -0.4)))
            self.limb["leg" + s] = self._limb(f"upperleg01.{s}", f"lowerleg01.{s}", f"foot.{s}", Vector((0, -1, 0)))
        self.hand = {s: self._hand(s) for s in "LR"}
        self.ankle_h = self.h["foot.L"].z * self.s
        self.keyed = (["root", "spine05", "spine04", "spine03", "spine02", "spine01", "neck01", "neck02", "head"]
                      + [f"{b}.{s}" for s in "LR" for b in ("clavicle", "upperarm01", "lowerarm01", "wrist",
                                                              "upperleg01", "lowerleg01", "foot")]
                      + [f"{fg}.{s}" for s in "LR" for fg in FINGERS if f"{fg}.{s}" in self.rest])
        self.keyed = [k for k in self.keyed if k in self.rest]
        for pb in rig.pose.bones:
            pb.rotation_mode = "QUATERNION"
        self.qprev = {}
        self.resid = {}
        self.resid_f = {}
        self.dbg = {}

    def _limb(self, up, lo, end, pole_rest):
        S, E, Hh = self.h[up], self.h[lo], self.h[end]
        v1, v2 = E - S, Hh - E
        w = pole_rest - v1.normalized() * pole_rest.dot(v1.normalized())
        n = v1.cross(w).normalized()
        return dict(up=up, lo=lo, end=end, v1=v1, v2=v2, L1=v1.length, L2=v2.length, n=n)

    def _hand(self, s):
        w = self.h[f"wrist.{s}"]
        mid = self.h[f"finger3-1.{s}"]
        hd = (mid - w)
        hdn = hd.normalized()
        across = self.h[f"finger2-1.{s}"] - self.h[f"finger5-1.{s}"]
        across = (across - hdn * across.dot(hdn)).normalized()
        pn = across.cross(hdn).normalized() * SIDE[s]
        z = -across
        x = hdn
        y = z.cross(x)
        HF = Matrix((x, y, z)).transposed().to_4x4()
        HF.translation = w + hd * 0.62 + pn * 0.026
        return dict(HF=HF, HF3inv=HF.to_3x3().transposed(), curl=hdn.cross(pn).normalized(), wrist=w.copy())

    # ------------------------------------------------------------------ evaluation
    def world(self, x, y, z, yaw):
        return (Matrix.Translation((x, y, z)) @ Matrix.Rotation(yaw + math.pi / 2, 4, "Z")
                @ Matrix.Diagonal((self.s, self.s, self.s, 1.0)))

    def fk(self, Q):
        M, Qa = {}, {}
        for n in self.order:
            p = self.par[n]
            qp = Qa[p] if p else Quaternion()
            q = Q.get(n)
            if q is None:
                q = qp
            elif isinstance(q, tuple):
                q = qp @ Quaternion(q[0], q[1])
            Qa[n] = q
            rb = self.Binv[n] @ qp.inverted() @ q @ self.B[n]
            rm = rb.to_matrix().to_4x4()
            M[n] = (M[p] @ self.rest_inv[p] @ self.rest[n] @ rm) if p else (self.rest[n] @ rm)
        return M, Qa

    def basis(self, Qa):
        out = {}
        for n in self.keyed:
            p = self.par[n]
            qp = Qa[p] if p else Quaternion()
            q = self.Binv[n] @ qp.inverted() @ Qa[n] @ self.B[n]
            prev = self.qprev.get(n)
            if prev is not None and prev.dot(q) < 0:
                q.negate()
            self.qprev[n] = q
            out[n] = q
        return out

    def solve(self, Q, M, limb, target, pole):
        a = self.limb[limb]
        S = M[a["up"]].translation
        T = Vector(target)
        self.dbg[limb] = (S.copy(), T.copy())
        L1, L2 = a["L1"], a["L2"]
        dv = T - S
        dist = dv.length
        D = max(abs(L1 - L2) + 1e-4, min(L1 + L2 - 1e-4, dist))
        u = dv / max(dist, 1e-9)
        aa = (L1 * L1 - L2 * L2 + D * D) / (2 * D)
        hh = math.sqrt(max(0.0, L1 * L1 - aa * aa))
        w = Vector(pole) - u * Vector(pole).dot(u)
        if w.length < 1e-6:
            w = u.orthogonal()
        w.normalize()
        E = S + u * aa + w * hh
        Hc = S + u * D
        d1, d2 = E - S, Hc - E
        nn = d1.cross(w)
        if nn.length < 1e-9:
            nn = u.cross(w)
        nn.normalize()
        Q[a["up"]] = _align(a["v1"], a["n"], d1, nn)
        Q[a["lo"]] = _align(a["v2"], a["n"], d2, nn)
        r = max(0.0, dist - D) * self.s
        self.resid[limb] = max(self.resid.get(limb, 0.0), r)
        self.resid_f[limb] = r
        return r

    def fk_arm(self, Q, side, up_dir, fore_dir, pole=None):
        a = self.limb["arm" + side]
        u = Vector(up_dir).normalized()
        f = Vector(fore_dir).normalized()
        nn = u.cross(f)
        if nn.length < 1e-3:
            p = Vector(pole) if pole is not None else Vector((0, 1, -0.4))
            nn = u.cross(p - u * p.dot(u))
            nn = -nn if nn.length > 1e-6 else u.orthogonal()
        nn.normalize()
        # rest convention: n = v1 x w (w = elbow pole); for a bent elbow u x f = -(v1 x w)
        Q[a["up"]] = _align(a["v1"], a["n"], u, -nn)
        Q[a["lo"]] = _align(a["v2"], a["n"], f, -nn)

    def grip_target(self, side, Gw, W):
        """Hand frame on a prop grip frame Gw (world) -> (wrist target in armature space, hand quaternion)."""
        hf = self.hand[side]
        HFa = W.inverted() @ Gw
        R = HFa.to_3x3().normalized() @ hf["HF3inv"]
        tgt = HFa.translation - R @ (hf["HF"].translation - hf["wrist"])
        return tgt, R.to_quaternion()

    def hand_world(self, side, M, W):
        hf = self.hand[side]
        n = f"wrist.{side}"
        HFa = M[n] @ self.rest_inv[n] @ hf["HF"]
        return unscaled(W @ HFa)

    def fist(self, Q, side, amount):
        if amount <= 0:
            return
        ax = self.hand[side]["curl"]
        for i in range(1, 6):
            for j, ang in ((1, 62), (2, 80), (3, 55)):
                n = f"finger{i}-{j}.{side}"
                if n not in self.rest:
                    continue
                if i == 1:
                    ang = (0, 10, 28, 25)[j]
                Q[n] = (ax, math.radians(ang * amount))


# ================================================================ body regions
REGIONS = ("pelvis", "belly", "chest", "neck", "head", "shoulder", "uarm", "farm", "hand", "thigh", "shin", "foot")
RID = {r: i for i, r in enumerate(REGIONS)}


def _region_of_bone(n):
    base = n.split(".")[0]
    if base in ("root", "pelvis", "spine05"):
        return "pelvis"
    if base in ("spine04", "spine03"):
        return "belly"
    if base in ("spine02", "spine01", "breast"):
        return "chest"
    if base.startswith("neck"):
        return "neck"
    if base in ("clavicle", "shoulder01"):
        return "shoulder"
    if base.startswith("upperarm"):
        return "uarm"
    if base.startswith("lowerarm"):
        return "farm"
    if base.startswith(("wrist", "metacarpal", "finger")):
        return "hand"
    if base.startswith("upperleg"):
        return "thigh"
    if base.startswith("lowerleg"):
        return "shin"
    if base.startswith(("foot", "toe")):
        return "foot"
    return "head"


class BodyInfo:
    def __init__(self, rd):
        me = rd.body.data
        n = len(me.vertices)
        co = np.empty(n * 3, np.float32)
        me.vertices.foreach_get("co", co)
        self.co = co.reshape(-1, 3).astype(np.float64)
        greg = [RID[_region_of_bone(g.name)] if g.name in rd.rest else -1 for g in rd.body.vertex_groups]
        reg = np.full(n, RID["head"], np.int32)
        bw = np.zeros(n)
        for v in me.vertices:
            i = v.index
            for g in v.groups:
                r = greg[g.group]
                if r >= 0 and g.weight > bw[i]:
                    bw[i] = g.weight
                    reg[i] = r
        self.region = reg
        np_ = len(me.polygons)
        self.ls = np.empty(np_, np.int32)
        self.lt = np.empty(np_, np.int32)
        me.polygons.foreach_get("loop_start", self.ls)
        me.polygons.foreach_get("loop_total", self.lt)
        self.lv = np.empty(len(me.loops), np.int32)
        me.loops.foreach_get("vertex_index", self.lv)
        self.hide = np.zeros(n, bool)
        self.bulk = np.zeros(n)

    def select(self, regs, side=None, planes=(), margin=0.0):
        sel = np.isin(self.region, [RID[r] for r in regs])
        if side == "L":
            sel &= self.co[:, 0] > -0.005
        elif side == "R":
            sel &= self.co[:, 0] < 0.005
        for pco, pno in planes:
            d = (self.co - np.asarray(pco)) @ np.asarray(pno)
            sel &= d >= margin
        return sel

    def box(self, regs, side=None, zr=None):
        sel = self.select(regs, side)
        if zr is not None:
            sel &= (self.co[:, 2] >= zr[0]) & (self.co[:, 2] <= zr[1])
        p = self.co[sel]
        return Vector(p.min(0)), Vector(p.max(0)), Vector(p.mean(0))

    def slice(self, regs, z, tol=0.02, side=None):
        """(cx, cy, rx, ry) of the body cross-section at height z."""
        sel = self.select(regs, side) & (np.abs(self.co[:, 2] - z) < tol)
        p = self.co[sel]
        if len(p) < 4:
            return None
        return ((p[:, 0].max() + p[:, 0].min()) / 2, (p[:, 1].max() + p[:, 1].min()) / 2,
                (p[:, 0].max() - p[:, 0].min()) / 2, (p[:, 1].max() - p[:, 1].min()) / 2)


def _bone_parent(ob, rd, bone):
    ob.parent = rd.rig
    ob.parent_type = "BONE"
    ob.parent_bone = bone
    L = (rd.t[bone] - rd.h[bone]).length
    ob.matrix_parent_inverse = (rd.rest[bone] @ Matrix.Translation((0, L, 0))).inverted()
    ob.matrix_basis = Matrix.Identity(4)


def _finish(ob, mats, thick=0.0, rim=True, smooth=True, offset=1.0, angle=50):
    for m in mats:
        ob.data.materials.append(m)
    if smooth:
        ob.data.shade_smooth()
        ob.data.set_sharp_from_angle(angle=math.radians(angle))
    if thick:
        s = ob.modifiers.new("Solid", "SOLIDIFY")
        s.thickness = thick
        s.offset = offset
        s.use_even_offset = True
        s.use_rim = True
        if rim and len(mats) > 1:
            s.material_offset_rim = 1
    return ob


def cut_piece(rd, info, col, name, regs, bone, mats, planes=(), side=None, offset=0.02, thick=0.012,
              smooth=3, inflate=None, hide=True, margin=0.012, drape=None):
    """Rigid plate from the rest body: region faces bisected by planes (keep (co-p).n >= 0),
    interior smoothed, pushed out along the normals, solidified and parented to `bone`.
    drape=(z_cinch, sign): cloth hanging off the bust: below each point the panel never comes back
    toward the body (sign -1 = front, rest space -Y), blending back to the body at z_cinch (a belt)."""
    sel = info.select(regs, side)
    fsel = np.minimum.reduceat(sel.astype(np.int8)[info.lv], info.ls) > 0
    bm = bmesh.new()
    vm = {}
    for f in np.nonzero(fsel)[0]:
        ids = info.lv[info.ls[f]:info.ls[f] + info.lt[f]]
        vs = []
        for vi in ids:
            v = vm.get(vi)
            if v is None:
                v = vm[vi] = bm.verts.new(info.co[vi])
            vs.append(v)
        try:
            bm.faces.new(vs)
        except ValueError:
            pass
    for pco, pno in planes:
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-5, plane_co=Vector(pco), plane_no=Vector(pno), clear_inner=True)
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    if smooth:
        inner = [v for v in bm.verts if not v.is_boundary]
        for _ in range(smooth):
            bmesh.ops.smooth_vert(bm, verts=inner, factor=0.5, use_axis_x=True, use_axis_y=True, use_axis_z=True)
        edge = [v for v in bm.verts if v.is_boundary]
        for _ in range(3):
            bmesh.ops.smooth_vert(bm, verts=edge, factor=0.4, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.normal_update()
    for v in bm.verts:
        v.co += v.normal * offset
    if inflate is not None:
        c, k = inflate
        c = Vector(c)
        for v in bm.verts:
            d = v.co - c
            v.co = c + Vector((d.x * k[0], d.y * k[1], d.z * k[2]))
    if drape is not None:
        zc, sg = drape
        vs = sorted(bm.verts, key=lambda v: -v.co.z)
        best = {}
        for v in vs:                                  # top -> bottom, per 1.5 cm column in x
            b = round(v.co.x / 0.015)
            ext = max([best.get(b + o, -1e9) for o in (-1, 0, 1)])
            y = sg * v.co.y
            if y < ext:
                w = core.smoothstep(zc, zc + 0.14, v.co.z)
                v.co.y = sg * (y + (ext - y) * w)
            best[b] = max(best.get(b, -1e9), sg * v.co.y)
    ob = core.bmesh_object(name, bm, col)
    _finish(ob, mats, thick)
    _bone_parent(ob, rd, bone)
    if hide:
        info.hide |= info.select(regs, side, planes, margin)
    return ob


def _lpn(d, p):
    return (abs(d.x) ** p + abs(d.y) ** p + abs(d.z) ** p) ** (1.0 / p)


def shell(name, col, center, radii, keep, mats, thick=0.012, segs=32, rings=20, power=2.0, warp=None,
          offset=-1.0, rot=None):
    """(Super)ellipsoid shell; keep(d) -> bool keeps a face by its unit direction from the centre."""
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0)
    kill = [f for f in bm.faces if not keep(f.calc_center_median().normalized())]
    bmesh.ops.delete(bm, geom=kill, context="FACES")
    for v in bm.verts:
        d = v.co.normalized()
        q = d / _lpn(d, power) if power != 2.0 else d
        p = Vector((q.x * radii[0], q.y * radii[1], q.z * radii[2]))
        if warp:
            p = warp(d, p)
        if rot is not None:
            p = rot @ p
        v.co = Vector(center) + p
    ob = core.bmesh_object(name, bm, col)
    return _finish(ob, mats, thick, offset=offset)


def loft(name, col, rings, mats, segs=24, thick=0.01, keep=None, offset=-1.0, cap=False):
    """rings: [(z, cx, cy, rx, ry)] elliptic loft; keep(angle_rad) drops faces (angle 0 = +X, pi/2 = +Y)."""
    bm = bmesh.new()
    loops = []
    for z, cx, cy, rx, ry in rings:
        loops.append([bm.verts.new((cx + rx * math.cos(2 * math.pi * j / segs),
                                    cy + ry * math.sin(2 * math.pi * j / segs), z)) for j in range(segs)])
    for a, b in zip(loops, loops[1:]):
        for j in range(segs):
            if keep is not None and not keep(2 * math.pi * (j + 0.5) / segs):
                continue
            bm.faces.new((a[j], a[(j + 1) % segs], b[(j + 1) % segs], b[j]))
    if cap:
        bm.faces.new(loops[-1])
    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ob = core.bmesh_object(name, bm, col)
    return _finish(ob, mats, thick, offset=offset)


def tube(name, col, p0, p1, r0, r1=None, mats=(), segs=12, thick=0.0, cap=True):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    bm = bmesh.new()
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    m = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4()
    bmesh.ops.create_cone(bm, cap_ends=cap, segments=segs, radius1=r0, radius2=(r0 if r1 is None else r1),
                          depth=d.length, matrix=m)
    if not cap:
        pass
    ob = core.bmesh_object(name, bm, col)
    return _finish(ob, mats, thick, smooth=True, offset=-1.0)


def box_piece(name, col, center, size, mats, rot=None, bevel=0.0, segs=2):
    bm = bmesh.new()
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ rot.to_4x4()
    bmesh.ops.create_cube(bm, size=1.0, matrix=m @ Matrix.Diagonal((*size, 1.0)))
    if bevel:
        bmesh.ops.bevel(bm, geom=bm.edges[:], offset=bevel, segments=segs, profile=0.5, affect="EDGES")
    ob = core.bmesh_object(name, bm, col)
    return _finish(ob, mats, 0.0, smooth=True, angle=40)


def skirt(rd, info, col, name, z0, z1, mats, follow=0.55, flare=0.06, margin=0.03, segs=28, rings=9,
          front_bias=0.0, folds=()):
    """Skirt / robe skinned to the hips and thighs (fabric, not armour). Hides the legs above the hem.
    folds: [(angle_rad, half_width_rad, depth_m)] vertical fold ridges deepening toward the hem
    (angle 0 = rest +X, -pi/2 = front)."""
    co, reg = info.co, info.region
    legs = np.isin(reg, [RID["pelvis"], RID["thigh"], RID["shin"], RID["belly"]])
    prev = None
    ring_dims = []
    for i in range(rings):
        t = i / (rings - 1)
        z = z0 + (z1 - z0) * t
        m = legs & (np.abs(co[:, 2] - z) < 0.025)
        if m.sum() < 8:
            dims = prev
        else:
            p = co[m]
            rx = np.abs(p[:, 0]).max() + margin
            fy, by = p[:, 1].min() - margin, p[:, 1].max() + margin
            dims = [rx, (fy + by) / 2, (by - fy) / 2]
        if prev is not None:
            dims = [max(dims[0], prev[0]), dims[1], max(dims[2], prev[2])]
        prev = dims
        ring_dims.append((z, dims[1] - front_bias * t * t, dims[0] + flare * t * t, dims[2] + flare * 0.85 * t * t))
    bm = bmesh.new()
    loops = []
    for i, (z, cy, rx, ry) in enumerate(ring_dims):
        t = i / (rings - 1)
        ring = []
        for j in range(segs):
            a = 2 * math.pi * j / segs
            k = 1.0
            for fa, fw, fd in folds:
                da = (a - fa + math.pi) % (2 * math.pi) - math.pi
                # a soft ridge with a shallow trough each side: reads as a pressed fold in the low sun
                k += (fd / max(0.05, (rx + ry) / 2)) * (0.25 + 0.75 * t) * (math.exp(-(da / fw) ** 2)
                                                                           - 0.45 * math.exp(-((abs(da) - 1.7 * fw) / (0.6 * fw)) ** 2))
            ring.append(bm.verts.new((rx * k * math.cos(a), cy + ry * k * math.sin(a), z)))
        loops.append(ring)
    for a, b in zip(loops, loops[1:]):
        for j in range(segs):
            bm.faces.new((a[j], a[(j + 1) % segs], b[(j + 1) % segs], b[j]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    ob = core.bmesh_object(name, bm, col)
    _finish(ob, mats, 0.008, offset=-1.0)
    ob.parent = rd.rig
    ob.matrix_parent_inverse = Matrix.Identity(4)
    groot = ob.vertex_groups.new(name="spine05")
    gl = ob.vertex_groups.new(name="upperleg02.L")
    gr = ob.vertex_groups.new(name="upperleg02.R")
    for v in ob.data.vertices:
        t = (z0 - v.co.z) / max(1e-6, z0 - z1)
        sl = core.smoothstep(-0.45, 0.45, v.co.x / max(0.05, abs(ring_dims[-1][2])))
        wl = follow * t * sl
        wr = follow * t * (1 - sl)
        groot.add([v.index], max(0.0, 1 - wl - wr), "REPLACE")
        gl.add([v.index], wl, "REPLACE")
        gr.add([v.index], wr, "REPLACE")
    am = ob.modifiers.new("Arm", "ARMATURE")
    am.object = rd.rig
    ob.modifiers.move(len(ob.modifiers) - 1, 0)
    info.hide |= legs & (co[:, 2] > z1 + 0.06) & (co[:, 2] < z0 - 0.03)
    return ob


# ================================================================ dressing
def body_materials(rd, info, mapping, M):
    """Assign the body faces a material per region (the body is the fabric/leather under-layer)."""
    me = rd.body.data
    names = []
    for r in REGIONS:
        m = mapping.get(r, M["void"])
        if m.name not in names:
            names.append(m.name)
    for nm in names:
        me.materials.append(bpy.data.materials[nm])
    slot = {r: names.index(mapping.get(r, M["void"]).name) for r in REGIONS}
    freg = info.region[info.lv[info.ls]]   # region of the first vertex of each face (good enough)
    idx = np.array([slot[REGIONS[r]] for r in range(len(REGIONS))], np.int32)[freg]
    me.polygons.foreach_set("material_index", idx)
    me.shade_smooth()


def finalize_body(rd, info, bulk):
    """Mask (hidden verts) + bulk displacement (cloth thickness) on the body."""
    ob = rd.body
    co = info.co
    w = np.zeros(len(co))
    for r, a in bulk.items():
        w[info.region == RID[r]] = a
    mx = max(1e-6, w.max())
    gb = ob.vertex_groups.new(name="PTY_bulk")
    for val in np.unique(w):
        if val <= 0:
            continue
        ids = np.nonzero(w == val)[0].tolist()
        gb.add(ids, float(val / mx), "REPLACE")
    gh = ob.vertex_groups.new(name="PTY_hide")
    ids = np.nonzero(info.hide)[0].tolist()
    if ids:
        gh.add(ids, 1.0, "REPLACE")
    mk = ob.modifiers.new("PTY_Mask", "MASK")
    mk.vertex_group = "PTY_hide"
    mk.invert_vertex_group = True
    dp = ob.modifiers.new("PTY_Bulk", "DISPLACE")
    dp.direction = "NORMAL"
    dp.mid_level = 0.0
    dp.strength = float(mx)
    dp.vertex_group = "PTY_bulk"
    # order: Mask, Displace, Armature
    while ob.modifiers[0].name != "PTY_Mask":
        ob.modifiers.move(ob.modifiers.find("PTY_Mask"), 0)
    ob.modifiers.move(ob.modifiers.find("PTY_Bulk"), 1)


def head_dims(info):
    lo, hi, _ = info.box(("head",))
    c = (lo + hi) / 2
    return c, (hi - lo) / 2


def hide_head(info, rd):
    info.hide |= info.select(("head",))
    zc = rd.h["neck02"].z if "neck02" in rd.h else rd.h["neck01"].z + 0.04
    info.hide |= info.select(("neck",)) & (info.co[:, 2] > zc)


def face_void(rd, col, name, c, r, M, back=0.0):
    ob = shell(name, col, c + Vector((0, back, -0.005)), (r.x * 0.9, r.y * 0.85, r.z * 0.92),
               lambda d: True, [M["void"]], thick=0.0, segs=16, rings=10)
    _bone_parent(ob, rd, "head")
    ob.visible_shadow = False
    return ob


def dress_common(rd, info, col, P, M, hood_mat, hood_r=(0.055, 0.07, 0.055), opening=0.6, peak=0.08,
                 mantle=True, mantle_mat=None, mantle_drop=0.13, brim=0.035):
    """Cowl-style hood + face void + shoulder mantle (Ria, Ine)."""
    c, r = head_dims(info)
    hc = c + Vector((0, 0.012, 0.012))
    R = (r.x + hood_r[0], r.y + hood_r[1], r.z + hood_r[2])

    def keep(d):
        face = d.y < -0.2 and abs(d.x) < opening and -0.85 < d.z < 0.42
        return not face and d.z > -0.8

    def warp(d, p):
        k = max(0.0, d.z - 0.1) * max(0.0, d.y + 0.25)
        p = p + Vector((0, 1.1 * k * peak, 0.9 * k * peak))
        if d.z < -0.25:                                   # drape flares onto the shoulders
            fl = (-0.25 - d.z) / 0.55
            p = p + Vector((d.x * 0.06 * fl, max(0.0, d.y) * 0.05 * fl, -0.02 * fl))
        if d.y < -0.1 and d.z > 0.0:                       # brim of the cowl hangs over the face
            p = p + Vector((0, -brim * min(1.0, d.z * 2.0), -0.3 * brim * d.z))
        return p
    hood = shell(f"{P}Hood", col, hc, R, keep, [hood_mat, M["gold"]] if hood_mat is M["ria_hood"] else [hood_mat],
                 thick=0.012, warp=warp)
    _bone_parent(hood, rd, "head")
    face_void(rd, col, f"{P}FaceShadow", c, r, M, back=0.004)
    hide_head(info, rd)
    if mantle:
        zn = rd.h["neck01"].z
        zc = rd.h["clavicle.L"].z
        sx = abs(rd.h["upperarm01.L"].x)
        nk = info.slice(("neck",), zn + 0.01) or (0, 0.0, 0.055, 0.055)
        ch = info.slice(("chest", "shoulder"), zc - 0.03) or (0, 0.0, sx, 0.11)
        rings = [(zn + 0.06, 0, nk[1] + 0.005, nk[2] + 0.05, nk[3] + 0.055),
                 (zc + 0.03, 0, ch[1], sx * 0.9, ch[3] + 0.045),
                 (zc - mantle_drop, 0, ch[1], sx + 0.06, ch[3] + 0.06)]
        mt = loft(f"{P}Mantle", col, rings, [mantle_mat or hood_mat], segs=28, thick=0.012)
        _bone_parent(mt, rd, "spine01")
    return c, r


def dress_RIA(rd, info, col, M):
    P = "PTY_RIA_"
    h = rd.h
    body_materials(rd, info, {"chest": M["ria_cloth"], "belly": M["ria_cloth"], "shoulder": M["ria_cloth"],
                              "uarm": M["ria_cloth"], "farm": M["ria_cloth"], "neck": M["ria_cloth"],
                              "pelvis": M["ria_leather"], "thigh": M["ria_leather"], "shin": M["ria_leather"],
                              "foot": M["boot"], "hand": M["glove"], "head": M["void"]}, M)
    dress_common(rd, info, col, P, M, M["ria_hood"], peak=0.06)
    zw = h["spine03"].z + 0.005
    zt = h["clavicle.L"].z - 0.025
    _, _, cm = info.box(("chest", "belly"))
    yc = cm.y + 0.01
    front = cut_piece(rd, info, col, f"{P}Cuirass", ("chest", "belly"), "spine02", [M["ria_plate"], M["gold"]],
                      planes=[((0, 0, zw), (0, 0, 1)), ((0, 0, zt), (0, 0, -1)), ((0, yc, 0), (0, -1, 0))],
                      offset=0.02, thick=0.011, smooth=6)
    back = cut_piece(rd, info, col, f"{P}Backplate", ("chest", "belly"), "spine02", [M["ria_plate"], M["gold"]],
                     planes=[((0, 0, zw + 0.03), (0, 0, 1)), ((0, 0, zt), (0, 0, -1)), ((0, yc, 0), (0, 1, 0))],
                     offset=0.018, thick=0.01, smooth=6)
    # belted cream tabard over the cuirass: front and back panels over the middle of the chest, hanging
    # straight off the bust (no moulded chest), cinched by a wide belt; the cuirass shows at the sides
    clo, chi, _ = rd.chest_box
    wx = (chi.x - clo.x) / 2 * 0.62
    zb_t = h["spine04"].z - 0.005
    for nm, sgn, off in (("TabardFront", -1, 0.046), ("TabardBack", 1, 0.04)):
        cut_piece(rd, info, col, f"{P}{nm}", ("chest", "belly", "pelvis"), "spine02", [M["ria_tabard"], M["gold"]],
                  planes=[((0, 0, zb_t - 0.03), (0, 0, 1)), ((0, 0, zt + 0.012), (0, 0, -1)),
                          ((0, yc, 0), (0, sgn, 0)), ((wx, 0, 0), (-1, 0, 0)), ((-wx, 0, 0), (1, 0, 0))],
                  offset=off, thick=0.006, smooth=10, hide=False, drape=(zb_t, sgn))
    # left pauldron only (asymmetric): dome + two lames
    sh = h["upperarm01.L"]
    pc = sh + Vector((0.012, 0.0, 0.03))
    for i, (sc, zlo, zhi, bone) in enumerate(((1.0, -0.15, 1.0, "shoulder01.L"), (1.1, -0.5, -0.05, "shoulder01.L"),
                                              (1.2, -0.8, -0.38, "upperarm01.L"))):
        def keep(d, zlo=zlo, zhi=zhi, i=i):
            return zlo < d.z < zhi and (d.x > -0.35 if i == 0 else d.x > -0.05)
        p = shell(f"{P}Pauldron{i}", col, pc + Vector((0.004 * i, 0, -0.012 * i)),
                  (0.082 * sc, 0.098 * sc, 0.07 * sc), keep, [M["ria_plate"], M["gold"]], thick=0.008, power=2.3)
        _bone_parent(p, rd, bone)
    info.hide |= info.select(("shoulder", "uarm"), "L") & (info.co[:, 2] > sh.z - 0.06) & (info.co[:, 0] > sh.x - 0.03)
    # forearms: vambraces + gauntlet cuffs
    for s in "LR":
        E, Hh = h[f"lowerarm01.{s}"], h[f"wrist.{s}"]
        v = Hh - E
        cut_piece(rd, info, col, f"{P}Vambrace{s}", ("farm",), f"lowerarm01.{s}", [M["ria_leather"], M["gold"]],
                  planes=[(E + v * 0.18, v.normalized()), (E + v * 0.78, -v.normalized())], side=s,
                  offset=0.012, thick=0.008, smooth=3)
        cuff = tube(f"{P}Cuff{s}", col, E + v * 0.74, Hh + v * 0.06, 0.042, 0.05, [M["ria_plate"]], segs=14,
                    thick=0.006, cap=False)
        _bone_parent(cuff, rd, f"lowerarm01.{s}")
        # greaves + knee cops + boot cuffs
        K, A = h[f"lowerleg01.{s}"], h[f"foot.{s}"]
        _, _, sm = info.box(("shin",), s)
        cut_piece(rd, info, col, f"{P}Greave{s}", ("shin",), f"lowerleg01.{s}", [M["ria_plate"], M["gold"]],
                  planes=[((0, 0, K.z - 0.05), (0, 0, -1)), ((0, 0, A.z + 0.05), (0, 0, 1)), ((0, sm.y + 0.012, 0), (0, -1, 0))],
                  side=s, offset=0.014, thick=0.009, smooth=4)
        kc = shell(f"{P}Knee{s}", col, K + Vector((0, -0.045, 0.01)), (0.05, 0.035, 0.058), lambda d: d.y < 0.25,
                   [M["ria_plate"], M["gold"]], thick=0.007)
        _bone_parent(kc, rd, f"lowerleg01.{s}")
        sl = info.slice(("shin",), A.z + 0.09, side=s) or (A.x, A.y, 0.045, 0.05)
        bc = loft(f"{P}BootCuff{s}", col, [(A.z + 0.13, sl[0], sl[1], sl[2] + 0.024, sl[3] + 0.026),
                                         (A.z + 0.02, sl[0], sl[1], sl[2] + 0.02, sl[3] + 0.024)],
                  [M["boot"]], segs=16, thick=0.008)
        _bone_parent(bc, rd, f"lowerleg01.{s}")
    # belt, pouch, tassets
    zb = h["spine04"].z - 0.005
    sb = info.slice(("pelvis", "belly"), zb) or (0, 0.0, 0.15, 0.1)
    belt = loft(f"{P}Belt", col, [(zb + 0.03, sb[0], sb[1], sb[2] + 0.05, sb[3] + 0.056),
                                 (zb - 0.03, sb[0], sb[1], sb[2] + 0.054, sb[3] + 0.06)], [M["ria_leather"]],
                segs=28, thick=0.009)
    _bone_parent(belt, rd, "spine05")
    bk = box_piece(f"{P}Buckle", col, (0, sb[1] - sb[3] - 0.066, zb), (0.055, 0.014, 0.045), [M["gold"]], bevel=0.004)
    _bone_parent(bk, rd, "spine05")
    pch = box_piece(f"{P}Pouch", col, (-sb[2] - 0.075, sb[1] + 0.02, zb - 0.07), (0.05, 0.085, 0.09),
                    [M["ria_leather"]], bevel=0.012)
    _bone_parent(pch, rd, "spine05")
    skirt(rd, info, col, f"{P}Surcoat", zb + 0.01, h["lowerleg01.L"].z + 0.13, [M["ria_tunic"]], follow=0.78,
          flare=0.05, margin=0.03)
    for s in "LR":
        g = SIDE[s]
        cut_piece(rd, info, col, f"{P}Tasset{s}", ("thigh",), f"upperleg02.{s}", [M["ria_plate"], M["gold"]],
                  planes=[((0, 0, zb - 0.04), (0, 0, -1)), ((0, 0, zb - 0.19), (0, 0, 1)),
                          ((g * 0.03, sb[1], 0), (g * 0.8, -0.6, 0))], side=s, offset=0.06, thick=0.008, smooth=3,
                  hide=False)
    # scabbard slung diagonally across the back: throat behind the right shoulder, chape at the left hip
    L = 1.05 / rd.s
    _, cmax, _ = rd.chest_box
    top = Vector((-0.11, cmax.y + 0.045, h["clavicle.R"].z + 0.03))
    dsc = Vector((0.3, 0.02, -0.95)).normalized()
    sc = tube(f"{P}Scabbard", col, top, top + dsc * L, 0.021, 0.015, [M["ria_leather"]], segs=10)
    _bone_parent(sc, rd, "spine02")
    ch = tube(f"{P}Chape", col, top + dsc * (L - 0.06), top + dsc * (L + 0.005), 0.018, 0.012, [M["gold"]], segs=10)
    _bone_parent(ch, rd, "spine02")
    th = tube(f"{P}Throat", col, top - dsc * 0.005, top + dsc * 0.05, 0.025, 0.024, [M["gold"]], segs=10)
    _bone_parent(th, rd, "spine02")
    st = tube(f"{P}Baldric", col, Vector((0.13, cmax.y - 0.2, h["clavicle.L"].z - 0.02)), top + Vector((0, 0.01, -0.02)),
              0.012, 0.012, [M["ria_leather"]], segs=6)
    _bone_parent(st, rd, "spine02")
    rd.sheath = (top, dsc)
    # cape clasp
    cl = shell(f"{P}Clasp", col, Vector((0.05, h["clavicle.L"].y - 0.085, h["clavicle.L"].z + 0.005)),
               (0.022, 0.01, 0.022), lambda d: True, [M["gold"]], thick=0.0, segs=12, rings=8)
    _bone_parent(cl, rd, "spine01")
    finalize_body(rd, info, {"chest": 0.012, "belly": 0.012, "shoulder": 0.012, "uarm": 0.011, "farm": 0.008,
                             "neck": 0.01, "pelvis": 0.007, "thigh": 0.007, "shin": 0.006, "foot": 0.01, "hand": 0.003})


def dress_GOR(rd, info, col, M):
    P = "PTY_GOR_"
    h = rd.h
    body_materials(rd, info, {"chest": M["gor_cloth"], "belly": M["gor_cloth"], "shoulder": M["gor_dark"],
                              "uarm": M["gor_dark"], "farm": M["gor_dark"], "neck": M["gor_dark"],
                              "pelvis": M["gor_dark"], "thigh": M["gor_dark"], "shin": M["gor_dark"],
                              "foot": M["boot"], "hand": M["glove"], "head": M["void"]}, M)
    c, r = head_dims(info)
    # box great-helm with a horizontal sight slit
    hc = c + Vector((0, 0.008, 0.012))
    R = (r.x + 0.045, r.y + 0.05, r.z + 0.05)
    helm = shell(f"{P}Helm", col, hc, R, lambda d: d.z > -0.88, [M["bronze"], M["bronze_trim"]], thick=0.012,
                 power=5.0, segs=36, rings=24)
    _bone_parent(helm, rd, "head")
    zs = hc.z + 0.16 * R[2]
    yf = hc.y - R[1]
    for nm, cen, size, m in (("Slit", (0, yf - 0.002, zs), (R[0] * 1.45, 0.03, 0.017), M["void"]),
                             ("BrowBand", (0, yf - 0.004, zs + 0.028), (R[0] * 1.9, 0.016, 0.022), M["bronze_trim"]),
                             ("Ridge", (0, yf - 0.006, zs - 0.075), (0.026, 0.02, 0.12), M["bronze_trim"]),
                             ("CrownBand", (0, hc.y, hc.z + R[2] * 0.55), (R[0] * 2.05, R[1] * 2.05, 0.02), M["bronze_trim"])):
        b = box_piece(f"{P}Helm{nm}", col, cen, size, [m], bevel=0.004)
        _bone_parent(b, rd, "head")
    for k in range(-3, 4):
        if k == 0:
            continue
        b = box_piece(f"{P}HelmVent{k}", col, (k * 0.018, yf - 0.002, zs - 0.06), (0.006, 0.012, 0.03), [M["void"]])
        _bone_parent(b, rd, "head")
    hide_head(info, rd)
    # gorget
    zn = h["neck01"].z
    zc = h["clavicle.L"].z
    nk = info.slice(("neck",), zn + 0.01) or (0, 0.0, 0.065, 0.065)
    ch = info.slice(("chest", "shoulder"), zc - 0.03) or (0, 0.0, 0.2, 0.12)
    sx = abs(h["upperarm01.L"].x)
    g = loft(f"{P}Gorget", col, [(hc.z - R[2] * 0.82, 0, nk[1] + 0.005, nk[2] + 0.06, nk[3] + 0.06),
                                (zc + 0.03, 0, ch[1], sx * 0.72, ch[3] + 0.05),
                                (zc - 0.05, 0, ch[1], sx * 0.86, ch[3] + 0.06)], [M["gor_steel"]], segs=28, thick=0.012)
    _bone_parent(g, rd, "spine01")
    zw = h["spine03"].z - 0.01
    zt = zc - 0.02
    _, _, cm = info.box(("chest", "belly"))
    yc = cm.y + 0.01
    cut_piece(rd, info, col, f"{P}Cuirass", ("chest", "belly"), "spine02", [M["gor_cloth"], M["gor_leather"]],
              planes=[((0, 0, zw), (0, 0, 1)), ((0, 0, zt), (0, 0, -1)), ((0, yc, 0), (0, -1, 0))],
              offset=0.03, thick=0.014, smooth=8, inflate=(cm, (1.04, 1.12, 1.0)))
    cut_piece(rd, info, col, f"{P}Backplate", ("chest", "belly"), "spine02", [M["gor_cloth"], M["gor_leather"]],
              planes=[((0, 0, zw + 0.03), (0, 0, 1)), ((0, 0, zt), (0, 0, -1)), ((0, yc, 0), (0, 1, 0))],
              offset=0.028, thick=0.012, smooth=8, inflate=(cm, (1.04, 1.05, 1.0)))
    # 0.5 m square pauldrons (two stacked lames each)
    for s in "LR":
        g_ = SIDE[s]
        sh = h[f"upperarm01.{s}"]
        half = 0.25 / rd.s
        for i, (sc_, zlo, bone) in enumerate(((1.0, -0.35, f"shoulder01.{s}"), (1.08, -0.75, f"upperarm01.{s}"))):
            def keep(d, zlo=zlo, g_=g_, i=i):
                return d.z > zlo and d.x * g_ > (-0.45 if i == 0 else 0.05) and (i == 0 or d.z < 0.1)
            p = shell(f"{P}Pauldron{s}{i}", col, sh + Vector((g_ * 0.035, 0.01, 0.03 - 0.035 * i)),
                      (0.145 * sc_, half * sc_, 0.085 * sc_), keep, [M["bronze"], M["bronze_trim"]], thick=0.012,
                      power=6.0, segs=32, rings=18,
                      warp=lambda d, p, g_=g_: p + Vector((0, 0, -0.05 * max(0.0, d.x * g_) ** 2)))
            _bone_parent(p, rd, bone)
        info.hide |= info.select(("shoulder", "uarm"), s) & (info.co[:, 2] > sh.z - 0.05)
        E, Hh = h[f"lowerarm01.{s}"], h[f"wrist.{s}"]
        v = Hh - E
        cut_piece(rd, info, col, f"{P}Vambrace{s}", ("farm",), f"lowerarm01.{s}", [M["gor_steel"], M["bronze_trim"]],
                  planes=[(E + v * 0.15, v.normalized()), (E + v * 0.8, -v.normalized())], side=s,
                  offset=0.016, thick=0.01, smooth=3)
        cuff = tube(f"{P}Cuff{s}", col, E + v * 0.76, Hh + v * 0.08, 0.05, 0.062, [M["bronze_trim"]], segs=14,
                    thick=0.007, cap=False)
        _bone_parent(cuff, rd, f"lowerarm01.{s}")
        Uh = h[f"upperarm01.{s}"]
        cut_piece(rd, info, col, f"{P}Rerebrace{s}", ("uarm",), f"upperarm02.{s}", [M["gor_steel"], M["bronze_trim"]],
                  planes=[(Uh + (E - Uh) * 0.45, (E - Uh).normalized()), (Uh + (E - Uh) * 0.85, -(E - Uh).normalized())],
                  side=s, offset=0.014, thick=0.008, smooth=3)
        K, A = h[f"lowerleg01.{s}"], h[f"foot.{s}"]
        cut_piece(rd, info, col, f"{P}Greave{s}", ("shin",), f"lowerleg01.{s}", [M["gor_steel"], M["bronze_trim"]],
                  planes=[((0, 0, K.z - 0.05), (0, 0, -1)), ((0, 0, A.z + 0.03), (0, 0, 1))],
                  side=s, offset=0.016, thick=0.01, smooth=4)
        kc = shell(f"{P}Knee{s}", col, K + Vector((0, -0.05, 0.012)), (0.062, 0.042, 0.068), lambda d: d.y < 0.25,
                   [M["gor_steel"], M["bronze_trim"]], thick=0.008, power=2.6)
        _bone_parent(kc, rd, f"lowerleg01.{s}")
        _, _, fm = info.box(("foot",), s)
        sab = shell(f"{P}Sabaton{s}", col, fm + Vector((0, -0.01, 0.012)), (0.06, 0.13, 0.05),
                    lambda d: d.z > -0.15, [M["gor_steel"], M["bronze_trim"]], thick=0.007, power=2.4)
        _bone_parent(sab, rd, f"foot.{s}")
    zb = h["spine04"].z - 0.01
    sb = info.slice(("pelvis", "belly"), zb) or (0, 0.0, 0.17, 0.12)
    skirt(rd, info, col, f"{P}Tabard", zb + 0.02, h["lowerleg01.L"].z + 0.07, [M["gor_cloth"]], follow=0.7,
          flare=0.07, margin=0.035)
    belt = loft(f"{P}Belt", col, [(zb + 0.03, sb[0], sb[1], sb[2] + 0.05, sb[3] + 0.05),
                                 (zb - 0.035, sb[0], sb[1], sb[2] + 0.055, sb[3] + 0.055)], [M["gor_leather"]],
                segs=28, thick=0.01)
    _bone_parent(belt, rd, "spine05")
    bk = box_piece(f"{P}Buckle", col, (0, sb[1] - sb[3] - 0.06, zb), (0.07, 0.014, 0.055), [M["bronze_trim"]], bevel=0.005)
    _bone_parent(bk, rd, "spine05")
    for s in "LR":
        g_ = SIDE[s]
        cut_piece(rd, info, col, f"{P}Tasset{s}", ("thigh",), f"upperleg02.{s}", [M["gor_steel"], M["bronze_trim"]],
                  planes=[((0, 0, zb - 0.05), (0, 0, -1)), ((0, 0, zb - 0.27), (0, 0, 1)),
                          ((g_ * 0.02, sb[1], 0), (g_ * 0.75, -0.65, 0))], side=s, offset=0.06, thick=0.01,
                  smooth=3, hide=False)
    finalize_body(rd, info, {"chest": 0.016, "belly": 0.016, "shoulder": 0.014, "uarm": 0.014, "farm": 0.012,
                             "neck": 0.014, "pelvis": 0.01, "thigh": 0.012, "shin": 0.01, "foot": 0.012, "hand": 0.004})


def dress_SIE(rd, info, col, M):
    P = "PTY_SIE_"
    h = rd.h
    body_materials(rd, info, {"chest": M["sie_robe"], "belly": M["sie_robe"], "shoulder": M["sie_robe"],
                              "uarm": M["sie_robe"], "farm": M["sie_robe"], "neck": M["sie_veil"],
                              "pelvis": M["sie_robe"], "thigh": M["sie_robe"], "shin": M["sie_robe"],
                              "foot": M["boot"], "hand": M["glove"], "head": M["void"]}, M)
    c, r = dress_common(rd, info, col, P, M, M["sie_robe"], hood_r=(0.05, 0.065, 0.07), opening=0.66, peak=0.11,
                        mantle=False, brim=0.045)
    hc = c + Vector((0, 0.01, 0.01))
    R = (r.x + 0.03, r.y + 0.035, r.z + 0.035)
    zb = hc.z + 0.22 * R[2]
    circ = loft(f"{P}Circlet", col, [(zb + 0.014, hc.x, hc.y, R[0] + 0.032, R[1] + 0.034),
                                    (zb - 0.014, hc.x, hc.y, R[0] + 0.032, R[1] + 0.034)], [M["brass"]], segs=28,
                thick=0.006)
    _bone_parent(circ, rd, "head")
    rd.veil_ring = (zb, hc, R)
    # high collar: open at the front, flares up behind the head
    zn = h["neck01"].z
    zc = h["clavicle.L"].z
    sx = abs(h["upperarm01.L"].x)
    ch = info.slice(("chest", "shoulder"), zc - 0.03) or (0, 0.0, sx, 0.11)
    # BIBLE: high standing collar framing the hood from the shoulders to the crown (stays under the hood
    # top so it does not lengthen her shadow), open at the front
    # r2: the earlier collar flared to R + 0.25 all round and read as a wide hat brim from behind (S02); this
    # one stands close behind the hood (back ~250 deg, open at the front) and rises to the crown
    ztop = hc.z + 0.3 * R[2]
    keep = lambda a: not (abs(a - 1.5 * math.pi) < 1.15)   # noqa: E731
    coll = loft(f"{P}Collar", col, [(zc - 0.02, 0, ch[1] + 0.01, sx * 0.86, ch[3] + 0.05),
                                   (zn + 0.03, 0, hc.y + 0.03, R[0] + 0.07, R[1] + 0.06),
                                   (hc.z - 0.03, 0, hc.y + 0.05, R[0] + 0.09, R[1] + 0.08),
                                   (ztop, 0, hc.y + 0.07, R[0] + 0.12, R[1] + 0.1)],
                [M["sie_robe"], M["brass"]], segs=36, thick=0.014, keep=keep)
    _bone_parent(coll, rd, "spine01")
    tr = loft(f"{P}CollarTrim", col, [(ztop + 0.008, 0, hc.y + 0.07, R[0] + 0.126, R[1] + 0.105),
                                     (ztop - 0.024, 0, hc.y + 0.068, R[0] + 0.115, R[1] + 0.096)],
              [M["brass"]], segs=36, thick=0.007, keep=keep)
    _bone_parent(tr, rd, "spine01")
    # robe skirt to the ankles, pressed vertical folds (two in front, two behind: 2-3 read from any side so the
    # robe is no longer a smooth cone / bollard), sash, bell sleeves
    zw = h["spine04"].z
    skirt(rd, info, col, f"{P}Robe", zw + 0.02, h["foot.L"].z + 0.03, [M["sie_robe"]], follow=0.6, flare=0.16,
          margin=0.03, segs=72, folds=((-math.pi / 2 - 0.5, 0.15, 0.1), (-math.pi / 2 + 0.42, 0.14, 0.095),
                                       (math.pi / 2 - 0.38, 0.15, 0.11), (math.pi / 2 + 0.45, 0.14, 0.105),
                                       (math.pi / 2 + 0.03, 0.12, 0.07)))
    sb = info.slice(("pelvis", "belly"), zw) or (0, 0.0, 0.15, 0.1)
    sash = loft(f"{P}Sash", col, [(zw + 0.05, sb[0], sb[1], sb[2] + 0.03, sb[3] + 0.03),
                                 (zw - 0.03, sb[0], sb[1], sb[2] + 0.035, sb[3] + 0.035)], [M["brass"]], segs=28,
                thick=0.006)
    _bone_parent(sash, rd, "spine05")
    tail = box_piece(f"{P}SashTail", col, (0.06, sb[1] - sb[3] - 0.04, zw - 0.2), (0.07, 0.01, 0.34), [M["sie_veil"]])
    _bone_parent(tail, rd, "spine05")
    for s in "LR":
        E, Hh = h[f"lowerarm01.{s}"], h[f"wrist.{s}"]
        v = Hh - E
        sl = tube(f"{P}Sleeve{s}", col, E + v * 0.1, Hh + v * 0.12, 0.05, 0.11, [M["sie_robe"]], segs=18,
                  thick=0.008, cap=False)
        _bone_parent(sl, rd, f"lowerarm01.{s}")
        rim = tube(f"{P}SleeveRim{s}", col, Hh + v * 0.08, Hh + v * 0.125, 0.104, 0.112, [M["brass"]], segs=18,
                   thick=0.006, cap=False)
        _bone_parent(rim, rd, f"lowerarm01.{s}")
        info.hide |= info.select(("farm",), s) & (((info.co - np.asarray(E)) @ np.asarray(v.normalized())) > v.length * 0.2)
    finalize_body(rd, info, {"chest": 0.016, "belly": 0.02, "shoulder": 0.014, "uarm": 0.016, "farm": 0.012,
                             "neck": 0.01, "pelvis": 0.01, "thigh": 0.01, "shin": 0.01, "foot": 0.01, "hand": 0.003})


def dress_INE(rd, info, col, M):
    P = "PTY_INE_"
    h = rd.h
    body_materials(rd, info, {"chest": M["ine_cloth"], "belly": M["ine_cloth"], "shoulder": M["ine_cloth"],
                              "uarm": M["ine_cloth"], "farm": M["ine_cloth"], "neck": M["ine_cloth"],
                              "pelvis": M["ine_leather"], "thigh": M["ine_leather"], "shin": M["ine_leather"],
                              "foot": M["boot"], "hand": M["glove"], "head": M["void"]}, M)
    c, r = dress_common(rd, info, col, P, M, M["ine_cloth"], hood_r=(0.022, 0.03, 0.028), opening=0.55, peak=0.03,
                        mantle_drop=0.08)
    rd.hood_peak = c + Vector((0, r.y + 0.03, r.z * 0.45))
    zw = h["spine04"].z
    skirt(rd, info, col, f"{P}Tunic", zw + 0.03, h["upperleg02.L"].z - 0.18, [M["ine_cloth"]], follow=0.75, flare=0.04,
          margin=0.025)
    sb = info.slice(("pelvis", "belly"), zw) or (0, 0.0, 0.14, 0.1)
    belt = loft(f"{P}Belt", col, [(zw + 0.02, sb[0], sb[1], sb[2] + 0.03, sb[3] + 0.03),
                                 (zw - 0.025, sb[0], sb[1], sb[2] + 0.033, sb[3] + 0.033)], [M["ine_leather"]],
                segs=28, thick=0.008)
    _bone_parent(belt, rd, "spine05")
    pch = box_piece(f"{P}Pouch", col, (sb[2] + 0.035, sb[1] - 0.02, zw - 0.06), (0.045, 0.075, 0.085),
                    [M["ine_leather"]], bevel=0.012)
    _bone_parent(pch, rd, "spine05")
    for s in "LR":
        E, Hh = h[f"lowerarm01.{s}"], h[f"wrist.{s}"]
        v = Hh - E
        cut_piece(rd, info, col, f"{P}Bracer{s}", ("farm",), f"lowerarm01.{s}", [M["ine_leather"]],
                  planes=[(E + v * 0.2, v.normalized()), (E + v * 0.92, -v.normalized())], side=s,
                  offset=0.01, thick=0.007, smooth=3)
        K, A = h[f"lowerleg01.{s}"], h[f"foot.{s}"]
        _, _, sm = info.box(("shin",), s)
        cut_piece(rd, info, col, f"{P}Shin{s}", ("shin",), f"lowerleg01.{s}", [M["ine_leather"]],
                  planes=[((0, 0, K.z - 0.06), (0, 0, -1)), ((0, 0, A.z + 0.04), (0, 0, 1)), ((0, sm.y + 0.015, 0), (0, -1, 0))],
                  side=s, offset=0.012, thick=0.007, smooth=4)
        sl = info.slice(("shin",), A.z + 0.09, side=s) or (A.x, A.y, 0.04, 0.045)
        bc = loft(f"{P}BootCuff{s}", col, [(A.z + 0.15, sl[0], sl[1], sl[2] + 0.022, sl[3] + 0.024),
                                         (A.z + 0.02, sl[0], sl[1], sl[2] + 0.018, sl[3] + 0.022)],
                  [M["boot"]], segs=16, thick=0.007)
        _bone_parent(bc, rd, f"lowerleg01.{s}")
    # quiver on the back, top over the right shoulder
    _, cmax, cm = info.box(("chest",))
    qa = Vector((-0.32, 0.12, 1.0)).normalized()
    qc = Vector((0.0, cmax.y + 0.07, h["spine02"].z + 0.02))
    q0, q1 = qc - qa * 0.3 / rd.s, qc + qa * 0.3 / rd.s
    qv = tube(f"{P}Quiver", col, q0, q1, 0.05, 0.058, [M["ine_leather"]], segs=14)
    _bone_parent(qv, rd, "spine02")
    qr = tube(f"{P}QuiverRim", col, q1 - qa * 0.02, q1 + qa * 0.005, 0.062, 0.062, [M["ine_cloth"]], segs=14)
    _bone_parent(qr, rd, "spine02")
    bm = bmesh.new()
    rng = core.rng("ine_quiver")
    for i in range(9):
        a = 2 * math.pi * i / 9
        off = Vector((math.cos(a) * 0.028, math.sin(a) * 0.028, 0))
        rot = Vector((0, 0, 1)).rotation_difference(qa).to_matrix()
        base = q1 + rot @ off
        tip = base + qa * (0.11 + 0.03 * rng.random())
        core.bm_cyl(bm, (base + tip) / 2, 0.004, (tip - base).length, segs=5,
                    rot=Vector((0, 0, 1)).rotation_difference(qa).to_euler())
        for k in range(3):
            fa = a + k * 2.1
            fo = rot @ Vector((math.cos(fa) * 0.012, math.sin(fa) * 0.012, 0))
            for vv in core.bm_box(bm, tip - qa * 0.05 + fo, (0.002, 0.002, 0.07)):
                pass
    fl = core.bmesh_object(f"{P}Arrows", bm, col, M["fletch"])
    _bone_parent(fl, rd, "spine02")
    finalize_body(rd, info, {"chest": 0.01, "belly": 0.01, "shoulder": 0.009, "uarm": 0.009, "farm": 0.007,
                             "neck": 0.008, "pelvis": 0.006, "thigh": 0.007, "shin": 0.006, "foot": 0.01, "hand": 0.003})


DRESS = {"RIA": dress_RIA, "GOR": dress_GOR, "SIE": dress_SIE, "INE": dress_INE}


# Shadow-map receiver bias on the near-horizontal paving: EEVEE lifts each receiver point by ~1-2 shadow texels
# along its normal before the lookup, and at e ~1.8 deg a lift b shortens every shadow by b / tan(e) (~31 b).
# Measured on S11 (sun angle 0.12 deg, renders read along Y = 0): with shadow_resolution_scale 1.0 / 16 steps the
# visible end of Ria's finger sat ~1.9 m short of the geometric tip both at 100 % (final) and at 40 % (draft), and
# ~5.5 m short at shadow_resolution_scale 0.5 / 6 steps. The cap's top is lifted by b = CAP_B1 * (1 / rs) ** CAP_P
# (5.7 cm at rs 1.0, 17 cm at rs 0.5), so the VISIBLE tip is ~0.5 m short at f1420 and meets the hem at the contact
# frame f1512 (S11 f1420 / f1512 measured at 40 % and 100 %). The lift is fixed at build time from the scene's
# shadow resolution (a driver on the render settings is not re-evaluated for the render, measured).
CAP_B1 = 0.057
CAP_P = 1.585
CAP_LIFT_REF = 0.40          # m (world) of the shape key 'Lift' at value 1


def cap_lift(scene):
    rs = max(0.05, float(getattr(scene.eevee, "shadow_resolution_scale", 1.0)))
    return CAP_B1 * (1.0 / rs) ** CAP_P, rs


def ria_shadow_cap(rd, col):
    """S10-S12: shadow-only caster (invisible to the camera) filling Ria's cowl silhouette to a blunt
    0.34 m-wide top just under the hood's crown, so the finger tip that touches the hem at the contact frame
    reads on screen (a round hood's last metres of shadow are a few cm wide). Its top is lifted by the
    receiver-bias compensation above (cap_lift), so the VISIBLE tip meets the hem at clock.contact_frame()."""
    hood = bpy.data.objects.get("PTY_RIA_Hood")
    co = np.empty(len(hood.data.vertices) * 3, np.float32)
    hood.data.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    top = float(co[:, 2].max())
    yc = float(co[:, 1].mean())
    cap = box_piece("PTY_RIA_ShadowCap", col, (0.0, yc, top - 0.006 - 0.09), (0.34, 0.12, 0.18), [], bevel=0.015)
    _bone_parent(cap, rd, "head")
    for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter"):
        if hasattr(cap, attr):
            setattr(cap, attr, False)
    cap.visible_shadow = True
    # shape key 'Lift': the upper half of the box rises CAP_LIFT_REF m (rest space / rig scale)
    cap.shape_key_add(name="Basis", from_mix=False)
    sk = cap.shape_key_add(name="Lift", from_mix=False)
    zmid = top - 0.006 - 0.09
    for i, v in enumerate(cap.data.vertices):
        if v.co.z > zmid:
            sk.data[i].co = v.co + Vector((0.0, 0.0, CAP_LIFT_REF / rd.s))
    sk.slider_max = 2.0
    if os.environ.get("PTY_CAP_LIFT"):          # test override: constant lift (m)
        b, rs = float(os.environ["PTY_CAP_LIFT"]), 0.0
    else:
        b, rs = cap_lift(bpy.context.scene)
    sk.value = min(2.0, b / CAP_LIFT_REF)
    log(f"shadow cap lift {b * 100:.1f} cm for shadow res {rs} (visible tip compensation +{b / 0.0319:.2f} m)")
    return cap


# ================================================================ props
class Prop:
    def __init__(self, key, ob, grips):
        self.key, self.ob, self.grips = key, ob, grips
        self.qprev = None
        ob.rotation_mode = "QUATERNION"


def grip_frame(c, axis, fwd):
    return mat(c, basis_zx(axis, fwd))


def make_sword(col, M):
    bm = bmesh.new()
    st = [(0.0, 0.031), (0.05, 0.03), (0.82, 0.027), (0.93, 0.017), (1.0, 0.0)]
    t = 0.0065
    rings = []
    for z, w in st:
        if w <= 0:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((w, 0, z)), bm.verts.new((0, t, z)), bm.verts.new((-w, 0, z)), bm.verts.new((0, -t, z))])
    for a, b in zip(rings, rings[1:]):
        for j in range(4):
            if len(b) == 1:
                bm.faces.new((a[j], a[(j + 1) % 4], b[0]))
            else:
                bm.faces.new((a[j], a[(j + 1) % 4], b[(j + 1) % 4], b[j]))
    bm.faces.new(rings[0][::-1])
    nb = len(bm.faces)
    core.bm_box(bm, (0, 0, -0.016), (0.22, 0.026, 0.032))
    for sx in (-1, 1):
        core.bm_sphere(bm, (sx * 0.11, 0, -0.012), 0.017, segs=8, rings=6)
    ng = len(bm.faces)
    core.bm_cyl(bm, (0, 0, -0.14), 0.016, 0.22, segs=10)
    ngr = len(bm.faces)
    core.bm_cyl(bm, (0, 0, -0.27), 0.03, 0.035, segs=6)
    for i, f in enumerate(bm.faces):
        f.material_index = 0 if i < nb else (1 if i < ng else (2 if i < ngr else 1))
    ob = core.bmesh_object("PTY_RIA_Dawnedge", bm, col, [M["blade"], M["hilt"], M["ria_leather"]])
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=math.radians(30))
    ob["pty_shimmer"] = 0.0
    ob["pty_white"] = 0.0
    ob["pty_emis"] = 2.0 ** (-CFG["exposure"])        # emission rescaled so the look survives each shot's EV
    ob["pty_gain"] = float(BLADE_SHOT_K.get(CFG["sid"], 1.0))
    g = {"main": ((0, 0, -0.10), (0, 0, 1), (1, 0, 0)),
         "second": ((0, 0, -0.205), (0, 0, 1), (1, 0, 0))}
    return Prop("sword", ob, g)


SHIELD_W, SHIELD_H, SHIELD_SAG, SHIELD_T = 1.1, 2.1, 0.10, 0.045
SHIELD_CHAMFER = (0.24, 0.2)      # top corners cut (dx, dz): elongated hexagon
SHIELD_TAPER = (0.13, 0.6)        # bottom: blunt point half-width, taper height
BOSS_R, BOSS_H = 0.16, 0.072


def shield_halfwidth(z):
    """Half-width of the hexagonal tower shield at local height z (centre z=0)."""
    hw, hh = SHIELD_W / 2, SHIELD_H / 2
    cx, cz = SHIELD_CHAMFER
    tw, th = SHIELD_TAPER
    if z > hh - cz:
        return hw - cx * (z - (hh - cz)) / cz
    if z < -hh + th:
        return tw + (hw - tw) * max(0.0, z + hh) / th
    return hw


def make_shield(col, M):
    """2.1 x 1.1 m hexagonal tower shield, bottom tapered to a blunt point. Origin on the front face centre
    line; +Y = face normal, +Z up. The bronze front is barrel-convex across X only, so the normal along x=0
    is exactly +Y (S07 / S14 reflection points), with a raised boss at the centre and a raised hex rim.
    Back: dark #4A3528 boards, leather straps, battens, grips and bronze rivets."""
    bm = bmesh.new()
    nx, nz = 22, 42
    hw, hh = SHIELD_W / 2, SHIELD_H / 2

    def fy(x):
        return -SHIELD_SAG * (x / hw) ** 2

    def P(i, k, back=False):
        z = -hh + SHIELD_H * k / nz
        x = (-1 + 2 * i / nx) * shield_halfwidth(z)
        return (x, fy(x) - (SHIELD_T if back else 0.0), z)
    F = [[bm.verts.new(P(i, k)) for k in range(nz + 1)] for i in range(nx + 1)]
    Bk = [[bm.verts.new(P(i, k, True)) for k in range(nz + 1)] for i in range(nx + 1)]
    front, back, side = [], [], []
    for i in range(nx):
        for k in range(nz):
            front.append(bm.faces.new((F[i][k], F[i + 1][k], F[i + 1][k + 1], F[i][k + 1])))
            back.append(bm.faces.new((Bk[i][k + 1], Bk[i + 1][k + 1], Bk[i + 1][k], Bk[i][k])))
    for i in range(nx):
        side.append(bm.faces.new((F[i + 1][0], F[i][0], Bk[i][0], Bk[i + 1][0])))
        side.append(bm.faces.new((F[i][nz], F[i + 1][nz], Bk[i + 1][nz], Bk[i][nz])))
    for k in range(nz):
        side.append(bm.faces.new((F[0][k + 1], F[0][k], Bk[0][k], Bk[0][k + 1])))
        side.append(bm.faces.new((F[nx][k], F[nx][k + 1], Bk[nx][k + 1], Bk[nx][k])))
    for f in front:
        f.material_index = 0
    for f in back:
        f.material_index = 4
    for f in side:
        f.material_index = 1
    n0 = len(bm.faces)

    def strip(p0, p1, w, proud, depth=0.03):
        """Bar from p0 to p1 lying on the (front or back) face, width w in-plane, standing `proud` off it."""
        p0, p1 = Vector(p0), Vector(p1)
        d = p1 - p0
        L = d.length
        mid = (p0 + p1) / 2
        nrm = Vector((2 * SHIELD_SAG * mid.x / hw ** 2, 1.0, 0.0)).normalized()
        if proud < 0:
            nrm = -nrm
            proud = -proud
        R3 = basis_zx(nrm, d).to_4x4()
        m = Matrix.Translation(mid + nrm * (proud - depth / 2)) @ R3 @ Matrix.Diagonal((L + w * 0.5, w, depth, 1.0))
        bmesh.ops.create_cube(bm, size=1.0, matrix=m)
    # raised hex rim along the outline (inset 3 cm), each edge split so it follows the barrel curve
    cx_, cz_ = SHIELD_CHAMFER
    tw, th = SHIELD_TAPER
    ins = 0.035
    poly = [(-(hw - cx_), hh), (hw - cx_, hh), (hw, hh - cz_), (hw, -hh + th), (tw, -hh), (-tw, -hh),
            (-hw, -hh + th), (-hw, hh - cz_)]
    cxy = (0.0, -0.05)
    poly = [(x - math.copysign(ins, x) if abs(x) > 1e-6 else x,
             z - math.copysign(ins * 1.2, z - cxy[1])) for x, z in poly]
    for (xa, za), (xb, zb) in zip(poly, poly[1:] + poly[:1]):
        nseg = max(1, int(abs(xb - xa) / 0.12 + 0.5))
        for s in range(nseg):
            x0, z0 = xa + (xb - xa) * s / nseg, za + (zb - za) * s / nseg
            x1, z1 = xa + (xb - xa) * (s + 1) / nseg, za + (zb - za) * (s + 1) / nseg
            strip((x0, fy(x0), z0), (x1, fy(x1), z1), 0.075, 0.026, depth=0.04)
    n_rim = len(bm.faces)
    # boss with a flange at the centre
    core.bm_cyl(bm, (0.0, 0.006, 0.0), BOSS_R + 0.055, 0.024, segs=24, rot=(math.pi / 2, 0, 0))
    n_fl = len(bm.faces)
    core.bm_sphere(bm, (0.0, 0.0, 0.0), BOSS_R, segs=20, rings=12, scale=(1.0, BOSS_H / BOSS_R, 1.0))
    n_boss = len(bm.faces)
    # rivets round the rim
    for (xa, za), (xb, zb) in zip(poly, poly[1:] + poly[:1]):
        nseg = max(1, int(math.hypot(xb - xa, zb - za) / 0.28 + 0.5))
        for s in range(nseg):
            x, z = xa + (xb - xa) * s / nseg, za + (zb - za) * s / nseg
            core.bm_sphere(bm, (x, fy(x) + 0.03, z), 0.016, segs=8, rings=5, scale=(1, 0.6, 1))
    n_riv = len(bm.faces)
    # back: two leather straps, two battens, grips, bronze rivets
    for zz in (0.55, -0.62):
        w_ = shield_halfwidth(zz) - 0.05
        pts = [(-w_ + 2 * w_ * i / 8, zz) for i in range(9)]
        for (xa, za), (xb, zb) in zip(pts, pts[1:]):
            strip((xa, fy(xa) - SHIELD_T, za), (xb, fy(xb) - SHIELD_T, zb), 0.075, -0.012, depth=0.016)
    for xx in (-0.3, 0.3):
        strip((xx, fy(xx) - SHIELD_T, -hh + 0.45), (xx, fy(xx) - SHIELD_T, hh - 0.12), 0.07, -0.02, depth=0.025)
    for (cx, cz, L) in ((0.0, -0.05, 0.18), (0.26, -0.4, 0.16)):
        core.bm_box(bm, (cx, -SHIELD_T - 0.075, cz), (0.032, 0.03, L))
        for dz in (-L / 2, L / 2):
            core.bm_box(bm, (cx, -SHIELD_T - 0.04, cz + dz), (0.03, 0.07, 0.03))
    n_back = len(bm.faces)
    for zz in (0.55, -0.62):
        for xx in (-0.42, -0.3, -0.12, 0.12, 0.3, 0.42):
            if abs(xx) < shield_halfwidth(zz) - 0.06:
                core.bm_sphere(bm, (xx, fy(xx) - SHIELD_T - 0.016, zz), 0.014, segs=6, rings=4)
    for i, f in enumerate(bm.faces):
        if i < n0:
            continue
        if i < n_rim:
            f.material_index = 1
        elif i < n_fl:
            f.material_index = 1
        elif i < n_boss:
            f.material_index = 2
        elif i < n_riv:
            f.material_index = 1
        elif i < n_back:
            f.material_index = 3
        else:
            f.material_index = 1
    ob = core.bmesh_object("PTY_GOR_Shield", bm, col, [M["mirror"], M["bronze_trim"], M["bronze"], M["gor_leather"],
                                                       M["gor_shield_back"]])
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=math.radians(35))
    g = {"handle": ((0.0, -SHIELD_T - 0.075, -0.05), (0, 0, 1), (0, 1, 0)),
         "handle2": ((0.26, -SHIELD_T - 0.075, -0.4), (0, 0, 1), (0, 1, 0)),
         "rim": ((0.2, -0.02, hh - 0.02), (-1, 0, 0), (0, 1, 0.3)),
         "edgeR": ((hw - 0.02, -0.05, 0.25), (0, 0, 1), (-1, 0.4, 0))}
    return Prop("shield", ob, g)


LENS_R = 1.1
STAFF_L = 2.6


def make_staff(col, M):
    """Origin = lens centre; ring in the local XZ plane (normal +Y); the staff hangs from the rim at
    (0,0,-1.1) down to (0,0,-3.7)."""
    obs = []
    bm = bmesh.new()
    bmesh.ops.create_circle(bm, cap_ends=False, segments=72, radius=1.0)
    ring = bmesh.new()
    seg, rs = 72, 10
    loops = []
    for i in range(seg):
        a = 2 * math.pi * i / seg
        ca, sa = math.cos(a), math.sin(a)
        loops.append([ring.verts.new(((LENS_R + 0.024 * math.cos(b)) * ca, 0.024 * math.sin(b) * 1.25,
                                      (LENS_R + 0.024 * math.cos(b)) * sa))
                      for b in [2 * math.pi * j / rs for j in range(rs)]])
    for i in range(seg):
        a, b = loops[i], loops[(i + 1) % seg]
        for j in range(rs):
            ring.faces.new((a[j], b[j], b[(j + 1) % rs], a[(j + 1) % rs]))
    bm.free()
    # mount at the rim + staff + ferrules
    core.bm_box(ring, (0, 0, -LENS_R - 0.05), (0.07, 0.05, 0.12))
    core.bm_cyl(ring, (0, 0, -LENS_R - 0.13), 0.03, 0.08, segs=10)
    for z in (-LENS_R - 0.95, -LENS_R - 1.55, -LENS_R - STAFF_L + 0.04):
        core.bm_cyl(ring, (0, 0, z), 0.027, 0.05, segs=10)
    nm = len(ring.faces)
    core.bm_cyl(ring, (0, 0, -LENS_R - STAFF_L / 2 - 0.05), 0.022, STAFF_L - 0.1, segs=10)
    for i, f in enumerate(ring.faces):
        f.material_index = 0 if i < nm else 1
    ob = core.bmesh_object("PTY_SIE_Staff", ring, col, [M["ring_brass"], M["wood"]])
    ob.data.shade_smooth()
    ob.data.set_sharp_from_angle(angle=math.radians(40))
    obs.append(ob)
    # lens disc (child of the staff)
    lb = bmesh.new()
    bmesh.ops.create_circle(lb, cap_ends=True, segments=64, radius=LENS_R - 0.01)
    bmesh.ops.subdivide_edges(lb, edges=lb.edges[:], cuts=1)
    ext = bmesh.ops.extrude_face_region(lb, geom=lb.faces[:])
    for v in [e for e in ext["geom"] if isinstance(e, bmesh.types.BMVert)]:
        v.co.z -= 0.02
    lb.normal_update()
    for v in lb.verts:
        r2 = (v.co.x ** 2 + v.co.y ** 2) / (LENS_R ** 2)
        v.co.z += (0.012 if v.co.z > -0.01 else -0.012) * (1 - r2) - (0.0 if v.co.z > -0.01 else 0.0)
    lens = core.bmesh_object("PTY_SIE_Lens", lb, col, M["lens"])
    lens.data.transform(Matrix.Rotation(math.pi / 2, 4, "X") @ Matrix.Translation((0, 0, 0.01)))
    lens.data.shade_smooth()
    lens.parent = ob
    lens.visible_shadow = False
    g = {"hi": ((0, 0, -LENS_R - 0.95), (0, 0, 1), None),
         "mid": ((0, 0, -LENS_R - 1.25), (0, 0, 1), None),
         "lo": ((0, 0, -LENS_R - 1.6), (0, 0, 1), None)}
    p = Prop("staff", ob, g)
    p.lens = lens
    return p


BOW_H = 0.75
BRACE = 0.13
DRAW = 0.38


def _bow_y(z):
    a = abs(z) / BOW_H
    return -0.2 * a * a + 0.07 * ss(0.62, 1.0, a)


def make_bow(col, M):
    """Origin = grip centre; +Z bow up, +Y toward the target. String: hooked to PTY_INE_Nock."""
    bm = bmesh.new()
    n = 40
    rs = 8
    loops = []
    for i in range(n + 1):
        z = -BOW_H + 2 * BOW_H * i / n
        y = _bow_y(z)
        a = abs(z) / BOW_H
        r = 0.02 if a < 0.1 else 0.017 * (1 - a) + 0.007
        dy = (_bow_y(z + 0.01) - _bow_y(z - 0.01)) / 0.02
        tn = Vector((0, dy, 1)).normalized()
        nx = Vector((1, 0, 0))
        ny = tn.cross(nx)
        loops.append([bm.verts.new(Vector((0, y, z)) + nx * (r * 0.75 * math.cos(2 * math.pi * j / rs)) +
                                   ny * (r * math.sin(2 * math.pi * j / rs))) for j in range(rs)])
    for a_, b_ in zip(loops, loops[1:]):
        for j in range(rs):
            bm.faces.new((a_[j], a_[(j + 1) % rs], b_[(j + 1) % rs], b_[j]))
    nlimb = len(bm.faces)
    core.bm_cyl(bm, (0, 0.0, 0), 0.024, 0.17, segs=10)
    ngrip = len(bm.faces)
    for s in (-1, 1):
        core.bm_sphere(bm, (0, _bow_y(s * BOW_H), s * BOW_H), 0.011, segs=6, rings=4)
    for i, f in enumerate(bm.faces):
        f.material_index = 0 if i < nlimb else (1 if i < ngrip else 2)
    ob = core.bmesh_object("PTY_INE_Bow", bm, col, [M["wood"], M["ine_leather"], M["horn"]])
    ob.data.shade_smooth()
    # string: three verts, middle one hooked to the nock empty
    yt = _bow_y(BOW_H)
    nock = core.empty("PTY_INE_Nock", col, size=0.05)
    sme = bpy.data.meshes.new("PTY_INE_String")
    sme.from_pydata([(0, yt, BOW_H), (0, 0, 0), (0, yt, -BOW_H)], [(0, 1), (1, 2)], [])
    st = core.new_object("PTY_INE_String", sme, col)
    st.parent = ob
    hk = st.modifiers.new("Nock", "HOOK")
    hk.object = nock
    hk.vertex_indices_set([1])
    sk = st.modifiers.new("Skin", "SKIN")
    try:
        for v in sme.skin_vertices[0].data:
            v.radius = (0.0022, 0.0022)
    except Exception:
        pass
    st.data.materials.append(M["string"])
    sme.shade_smooth()
    g = {"handle": ((0, 0, 0.005), (0, 0, 1), (0, 1, 0))}
    p = Prop("bow", ob, g)
    p.nock = nock
    p.string = st
    # nocked arrow (shown while drawing)
    ab = bmesh.new()
    core.bm_cyl(ab, (0, 0, 0.375), 0.0045, 0.75, segs=6)
    core.bm_cone(ab, (0, 0, 0.77), 0.014, 0.05, segs=4)
    na = len(ab.faces)
    for k in range(3):
        a = k * 2.094
        core.bm_box(ab, (math.cos(a) * 0.01, math.sin(a) * 0.01, 0.07), (0.003 + 0.012 * abs(math.cos(a)), 0.003 + 0.012 * abs(math.sin(a)), 0.09))
    for i, f in enumerate(ab.faces):
        f.material_index = 0 if i < na else 1
    arrow = core.bmesh_object("PTY_INE_Arrow", ab, col, [M["wood"], M["fletch"]])
    arrow.rotation_mode = "QUATERNION"
    p.arrow = arrow
    return p


# ================================================================ cloth meshes
def grid_obj(name, col, top, drop, rows, mats, pin_rows=((0, 1.0), (1, 0.55)), bulge=None):
    """Hanging sheet: column j starts at top[j] and runs to top[j] + drop[j]."""
    cols = len(top)
    verts, faces = [], []
    for r in range(rows):
        t = r / (rows - 1)
        for j in range(cols):
            p = Vector(top[j]) + Vector(drop[j]) * t
            if bulge is not None:
                p += Vector(bulge[j]) * math.sin(math.pi * t) * 0.5 + Vector(bulge[j]) * t * 0.5
            verts.append(p)
    for r in range(rows - 1):
        for j in range(cols - 1):
            a = r * cols + j
            faces.append((a, a + 1, a + cols + 1, a + cols))
    ob = core.mesh_object(name, verts, faces, col, smooth=True)
    for m in mats:
        ob.data.materials.append(m)
    g = ob.vertex_groups.new(name="pin")
    for r, w in pin_rows:
        g.add([r * cols + j for j in range(cols)], w, "REPLACE")
    ob["pty_rows"], ob["pty_cols"] = rows, cols
    return ob


def attach_cloth(ob, rd, bone_weights):
    ob.parent = rd.rig
    ob.matrix_parent_inverse = Matrix.Identity(4)
    for bone, w in bone_weights:
        g = ob.vertex_groups.new(name=bone)
        g.add(list(range(len(ob.data.vertices))), w, "REPLACE")
    am = ob.modifiers.new("Arm", "ARMATURE")
    am.object = rd.rig
    return ob


def make_cape(rd, info, col, M):
    """Half-cape draped over the LEFT shoulder: from the front of the collarbone over the shoulder to the
    spine, falling 1.1 m. Its top edge runs under the pauldron lames."""
    h = rd.h
    zt = h["clavicle.L"].z + 0.02
    sb = info.slice(("chest", "shoulder"), zt - 0.03) or (0, 0.0, 0.18, 0.1)
    yb = sb[1] + sb[3] + 0.03
    yf = sb[1] - sb[3] - 0.02
    sx = abs(h["upperarm01.L"].x)
    cx = sx * 0.72
    cols = 15
    L = 1.1 / rd.s
    top, drop = [], []
    for j in range(cols):
        t = j / (cols - 1)
        # walk an ellipse around the shoulder centre (cx, 0) from front (-Y) via outer (+X) to back (+Y),
        # then straight along the back to the spine
        if t <= 0.72:
            u = t / 0.72
            th = math.radians(-90 + 180 * u)
            x = cx + (sx * 0.42 + 0.05) * math.cos(th)
            y = (yf if th < 0 else yb) * abs(math.sin(th))
            z = zt + 0.035 * math.cos(th) - 0.01
        else:
            u = (t - 0.72) / 0.28
            x = cx * (1 - u) + 0.02 * u
            y = yb
            z = zt - 0.01 - 0.01 * u
        top.append(Vector((x, y, z)))
        out = Vector((x - cx * 0.6, y * 0.6, 0.0))
        out = out.normalized() if out.length > 1e-6 else Vector((1, 0, 0))
        drop.append(Vector((out.x * 0.14, out.y * 0.12, -L)))
    ob = grid_obj("PTY_RIA_Cape", col, top, drop, 22, [M["ria_cape"]])
    ob["pty_grey"] = 0.0
    attach_cloth(ob, rd, [("spine01", 1.0)])
    return ob


def make_veil(rd, col, M):
    zb, hc, R = rd.veil_ring
    cols = 11
    top, drop = [], []
    L = 0.46 / rd.s
    for j in range(cols):
        a = math.radians(-115 + 230 * j / (cols - 1))     # around the front (-Y)
        x = (R[0] + 0.016) * math.sin(a)
        y = hc.y - (R[1] + 0.016) * math.cos(a)
        top.append(Vector((x, y, zb - 0.01)))
        drop.append(Vector((x * 0.35, -0.06 * math.cos(a) + 0.02, -L)))
    ob = grid_obj("PTY_SIE_Veil", col, top, drop, 10, [M["sie_veil"]])
    attach_cloth(ob, rd, [("head", 1.0)])
    return ob


def make_tail(rd, col, M):
    p = rd.hood_peak
    L = 0.55 / rd.s
    top = [p + Vector((-0.035, 0.0, 0)), p, p + Vector((0.035, 0.0, 0))]
    drop = [Vector((0.012, 0.06, -L)), Vector((0.0, 0.065, -L)), Vector((-0.012, 0.06, -L))]
    ob = grid_obj("PTY_INE_HoodTail", col, top, drop, 12, [M["ine_cloth"]], pin_rows=((0, 1.0), (1, 0.7)))
    attach_cloth(ob, rd, [("head", 1.0)])
    return ob


# ================================================================ choreography helpers
PRESENT = {"S15": ("RIA", "INE")}
SHOT_IDS = ("S02", "S06", "S07", "S08", "S09", "S10", "S11", "S12", "S13", "S14", "S15")
STANCE = {"RIA": (0.11, 0.05, -0.04), "GOR": (0.15, 0.06, -0.05), "SIE": (0.1, 0.03, -0.02), "INE": (0.1, 0.06, -0.05)}
S06_RELEASE = clock.S06_FLARE_FRAME - 3   # Ine looses at local f57; the flare bursts at clock.S06_FLARE f781
S13_INE = (-3.0, 2.4)                    # BIBLE S13: Ine at (-3, +2.4)


def ground(x, y):
    return float(clock.ground_z(x, y))


def body_frame(x, y, yaw):
    return Matrix.Translation((x, y, ground(x, y))) @ Matrix.Rotation(yaw, 4, "Z")


def elev(a, out=0.0, fwd_sign=1.0):
    """Body-frame unit vector: a = deg from straight down toward forward (90 horizontal, 180 up);
    out = deg rolled toward the left (+) / right (-)."""
    ar, orr = math.radians(a), math.radians(out)
    return Vector((math.sin(ar) * fwd_sign, math.sin(orr) * math.cos(ar), -math.cos(orr) * math.cos(ar))).normalized()


def hang(side, fwd=3.0, out=9.0, bend=16.0):
    g = SIDE[side]
    return ("fk", elev(fwd, out * g), elev(fwd + bend, out * g * 0.5))


def sword_pose(grip, d, edge=(0, 0, 1)):
    """Body/world matrix of Dawnedge with the main grip at `grip`, blade direction d, true edge ~edge."""
    R = basis_zx(d, edge)
    return mat(Vector(grip) + R @ Vector((0, 0, 0.10)), R)


def shield_pose(c, n, up=(0, 0, 1)):
    return mat(c, basis_yz(n, up))


def staff_pose(c, n, s):
    """c lens centre, n lens normal, s direction from the ring down the staff (forced perpendicular to n)."""
    return mat(c, basis_yz(n, -Vector(s)))


def bow_pose(grip, aim, up=(0, 0, 1)):
    return mat(grip, basis_yz(aim, up))


def to_pose(m):
    return (m.translation.copy(), m.to_quaternion())


def from_pose(p):
    return mat(p[0], p[1])


def breathe(lf, key, amp=1.0):
    ph = {"RIA": 0.0, "GOR": 1.7, "SIE": 3.1, "INE": 4.4}[key]
    return amp * math.sin(2 * math.pi * 0.24 * lf / FPS + ph)


class Cx:
    def __init__(self, ctx, chars, props, M):
        self.ctx = ctx
        self.sid = ctx.shot_id
        self.shot = ctx.shot
        self.f0, self.f1 = ctx.shot.f0, ctx.shot.f1
        self.chars, self.props, self.M = chars, props, M
        self.n = self.f1 - self.f0

    def pos(self, key, lf):
        """clock party position, linearly extrapolated outside the shot (pre-roll); in RUNUP shots the pre-roll
        starts standing and the speed eases in (smoothstep) over the RUNUP window."""
        def at(l):
            return clock.party_xy(key, self.f0 + int(l))
        if lf < 0:
            a, b = at(0), at(1)
            ru = RUNUP.get(self.sid)
            s = lf
            if ru is not None and lf < ru[1]:
                r0, r1 = ru
                u = min(1.0, max(0.0, (lf - r0) / (r1 - r0)))
                s = r1 - (r1 - r0) * (0.5 - (u ** 3 - 0.5 * u ** 4))    # integral of the eased speed
            return (a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s)
        if lf > self.n:
            a, b = at(self.n - 1), at(self.n)
            return (b[0] + (b[0] - a[0]) * (lf - self.n), b[1] + (b[1] - a[1]) * (lf - self.n))
        i = int(math.floor(lf))
        fr = lf - i
        a = at(i)
        if fr < 1e-6:
            return a
        b = at(min(self.n, i + 1))
        return (a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr)

    def base(self, key, x, y, yaw):
        return dict(key=key, pos=(x, y), yaw=yaw, dz=-0.012, pelvis=(0.0, 0.0, 0.0), chest=(0.0, 0.0, 0.0),
                    head=(0.0, 0.0, 0.0), feet=None, stance=STANCE[key], arms={"L": hang("L"), "R": hang("R")},
                    fist={"L": 0.7, "R": 0.7}, clav={"L": 0.0, "R": 0.0}, look=None)


def locomote(cx, rd, S, lf, path, cad, duty, lift, dz, bob, lean, width, run=False, phase0=0.0, sway=5.0):
    """Gait with planted feet: path(lf) -> (x, y, yaw). Sets pos, yaw, feet, dz, pelvis, chest."""
    t = lf / FPS
    x, y, yaw = path(lf)
    S["pos"], S["yaw"] = (x, y), yaw
    ph = cad * t + phase0
    feet = {}
    for s, off in (("L", 0.0), ("R", 0.5)):
        u = (ph + off) % 1.0
        k = math.floor(ph + off)

        def plant(kk, s=s, off=off):
            tm = (kk - off - phase0 + duty / 2) / cad
            px, py, pyaw = path(tm * FPS)
            lat = width * SIDE[s]
            X = px - math.sin(pyaw) * lat
            Y = py + math.cos(pyaw) * lat
            return Vector((X, Y, ground(X, Y) + rd.ankle_h))
        if u < duty:
            p, pitch = plant(k), 0.0
        else:
            q = (u - duty) / (1 - duty)
            a, b = plant(k), plant(k + 1)
            p = a.lerp(b, ss(0.0, 1.0, q)) + Vector((0, 0, lift * math.sin(math.pi * q)))
            pitch = (40.0 if run else 22.0) * math.sin(math.pi * min(1.0, q * 1.6)) - (12.0 * ss(0.7, 1.0, q))
        feet[s] = (p, pitch)
    S["feet"] = feet
    c2 = math.cos(4 * math.pi * (ph - duty / 2))
    S["dz"] = dz + (-bob * c2 if run else bob * c2)
    sw = math.sin(2 * math.pi * ph)
    S["pelvis"] = (lean * 0.45, sway * sw, 0.0)
    S["chest"] = (lean, -sway * 0.8 * sw, 0.0)
    return ph


def swing_arms(S, ph, base=8.0, amp=26.0, bend=80.0, out=7.0, sides="LR"):
    for s in sides:
        off = 0.0 if s == "L" else 0.5
        a = base - amp * math.cos(2 * math.pi * (ph + off))
        S["arms"][s] = ("fk", elev(a, out * SIDE[s]), elev(a + bend, out * SIDE[s] * 0.3))


def look_at(S, target, yaw_lim=80.0, pitch_lim=40.0, w=1.0, base=None):
    """Head toward `target`. w < 1 blends the head angles (pitch, yaw) from S['head'] (or from looking at the
    point `base`) toward the target, so a look can fade in / out or move between two targets without a snap."""
    S["look"] = (Vector(target), yaw_lim, pitch_lim, float(w), None if base is None else Vector(base))


# ---------------------------------------------------------------- prop poses (body frame)
def ria_low(lf, key="RIA", bob=0.0):
    sw = 0.01 * math.sin(2 * math.pi * 0.3 * lf / FPS)
    return sword_pose((0.17, -0.24, 0.95 + bob + sw), (0.62, -0.12, -0.78), edge=(1, 0, 0))


def ria_guard(lf, bob=0.0):
    """S09-S12 low guard: the blade points at the King almost level (tip ~0.75 m, guard ~0.95 m). Held above
    ~0.6 m so the S10-S12 floor-only gold-band lift (render.py, z < 0.6 m) never re-tints the charge line, and
    the side camera (S11) sees the whole blade length; its shadow ends at X ~ 30 m, far behind her head's."""
    sw = 0.008 * math.sin(2 * math.pi * 0.3 * lf / FPS)
    return sword_pose((0.24, -0.27, 0.99 + bob + sw), (0.95, -0.07, -0.15), edge=(0, 0, 1))


def ria_vertical(bob=0.0, edge=(1, 0, 0)):
    return sword_pose((0.21, -0.49, 1.02 + bob), (0.05, -0.08, 1.0), edge=edge)


def gor_planted(y=0.2):
    return shield_pose((0.56, y, SHIELD_H / 2 - 0.03), (1, 0, 0))


def gor_back_rest(rd, info=None):
    """Shield slung on Gorvan's back, armature rest space (spine02). The bronze face (and its boss) turns
    in toward his back; the boards, straps and grips face outward, so a slung shield never throws the
    low sun back into a camera behind the party (S06, S08)."""
    s = rd.s
    _, cmax, _ = rd.chest_box
    c = Vector((0.0, cmax.y + (BOSS_H + 0.1) / s, 1.5 / s))
    return mat(c, basis_yz(Vector((0, -1, 0)), Vector((0, 0, 1))))


def sie_planted(z_extra=0.0):
    return staff_pose((0.3, -0.16, LENS_R + STAFF_L + 0.02 + z_extra), bdir(0.7, 0.7, 0.0), (0, 0, -1))


def sie_trail(cx_=-1.5, cy=-0.4, cz=1.85, n=(0.0, 1.0, 0.0)):
    """Staff carried at the trail: the ring low behind her shoulder (centre cz, top ~cz+1.1), the staff
    sloping down-forward through both hands; ring plane vertical along the line of travel, so a camera
    on the X axis sees it edge-on (a thin bronze line, never a disc)."""
    s = Vector((0.93, 0.0, -0.36)).normalized()
    nn = Vector(n) - s * Vector(n).dot(s)
    return staff_pose((cx_, cy, cz), nn.normalized(), s)


def sie_raised():
    n = bdir(-0.45, 0.8, 0.3)
    s = Vector((0.05, -0.05, -1.0))
    s = (s - n * s.dot(n)).normalized()
    return staff_pose((0.52, -0.55, 3.45), n, s)     # hands at chest height (their shadow stays short)


def sie_low_flat():
    """S02: the ring carried low and nearly flat ahead at her left, trailed one-handed like a lowered standard:
    lens centre 1.95 m ahead / 0.85 m left at 0.72 m, plane tipped 4.5 deg toward the sun (forward); the staff
    runs back past her left hip (left hand on the 'hi' grip) and behind her."""
    a = math.radians(4.5)
    n = Vector((math.sin(a), 0.0, math.cos(a)))
    s0 = Vector((-0.965, -0.261, 0.0))
    s = (s0 - n * s0.dot(n)).normalized()
    return staff_pose((1.95, 0.85, 0.72), n, s)


def sie_lean(view_xy, tilt=35.0, tail=(-0.25, -0.75)):
    """Staff butt on the paving beside her right foot, leaning `tilt` deg away from the camera (along the body-
    frame view direction view_xy), the ring plane vertical and containing that direction: the camera sees the
    ring edge-on (a thin bronze line) and its top stays ~1.1 m lower than when planted upright."""
    d = Vector((view_xy[0], view_xy[1], 0.0)).normalized()
    t = math.radians(tilt)
    u = Vector((d.x * math.sin(t), d.y * math.sin(t), math.cos(t)))
    c = Vector((tail[0], tail[1], 0.03)) + u * (LENS_R + STAFF_L)
    n = Vector((d.y, -d.x, 0.0))
    return staff_pose(c, n, -u)


def sie_aloft():
    """S13: the ring held up high on the staff (centre 4.1 m, ring bottom ~3.0 m), above the frame top of the
    180 mm chest-height shot; only the staff shaft rises through the frame. Hands on the 'mid' / 'lo' grips."""
    n = bdir(-0.45, 0.8, 0.3)
    s = Vector((0.03, -0.03, -1.0))
    s = (s - n * s.dot(n)).normalized()
    return staff_pose((0.4, -0.42, 4.12), n, s)


def ine_carry(lf, bob=0.0):
    return bow_pose((0.07, 0.24, 0.86 + bob), Vector((1, 0, 0)), (0.18, 0.05, 1.0))


def ine_ready(bob=0.0):
    return bow_pose((0.3, 0.16, 1.0 + bob), Vector((0.9, -0.1, -0.15)), (0.55, 0.15, 1.0))


def gor_rest_shield(bx=0.42, by=0.88):
    """Body-frame pose of the tower shield laid down flat at Gorvan's left while he kneels (S11, S12): face
    DOWN on its boss, boards / straps / grips up, long axis toward the King. Its top is ~0.3 m above the
    paving, so its shadow ends within ~10 m even with the 0.12 deg S10-S12 sun (review r2: only Ria's finger may
    reach the hem first). Face up, the bronze mirror threw the low sun into S12's camera as a clipped white blob
    beside Ria (255,255,255 at f1540-1556)."""
    R = Matrix((Vector((0.0, -1.0, 0.0)), Vector((0.0, 0.0, -1.0)), Vector((1.0, 0.0, 0.0)))).transposed()
    return mat((bx, by, BOSS_H + 0.006), R)


def gor_carry_side(lift=0.78):
    """Body-frame pose of the shield carried on its long edge at his left (S10 crouched advance): long axis
    forward, face +Y (outward), edge-on to the sun; its upper edge is ~1.35 m high, so the thin edge-on
    shadow stays far shorter than Ria's finger. The handle bar runs fore-aft under his left hand."""
    R = Matrix((Vector((0.0, 0.0, -1.0)), Vector((0.0, 1.0, 0.0)), Vector((1.0, 0.0, 0.0)))).transposed()
    return mat((0.25, 0.42, lift), R)


def gor_kneel(cx, S, lf, flinch=0.0):
    """Gorvan on his right knee (sitting back toward the heel), left foot planted forward, the shield
    laid down flat at his left: head ~1.3 m. The right knee and ankle are solved in pose_char so the
    knee lands on the paving whatever the hip height."""
    rd = cx.chars["GOR"]
    hip0 = rd.h["upperleg01.L"].z * rd.s
    b = breathe(lf, "GOR")
    S["dz"] = 0.44 - hip0 + 0.003 * b
    S["kneel"] = {"R": dict(knee_z=0.065, rise=9.0, pitch=42.0)}
    x, y = S["pos"]
    Bf = body_frame(x, y, S["yaw"])
    fl = Bf @ Vector((0.5, 0.17, 0.0))
    S["feet"] = {"L": (Vector((fl.x, fl.y, ground(fl.x, fl.y) + rd.ankle_h)), 0.0), "R": None}
    # review r2: head ~1.3 m (helm top ~1.33): sitting back toward the heel, shoulders bowed over the raised knee
    S["pelvis"] = (8.0, 6.0, 0.0)
    S["chest"] = (19.0 + 0.8 * b, -4.0, 0.0)
    S["arms"]["L"] = hang("L", fwd=48, out=6, bend=62)       # forearm resting on the raised left knee
    S["arms"]["R"] = hang("R", fwd=30, out=10, bend=50)
    S["fist"] = {"L": 0.6, "R": 0.85}
    return ("body", "GOR", gor_rest_shield())


# ================================================================ shots
# S02 back draw (motion review f152-157: the blade turned ~90 deg/frame about a still hand). Local frames:
# 'slide' the hilt rises along the scabbard axis as far as her arm reaches (rd.draw_lift); 'turn' the blade swings
# tip-down -> out to her right -> vertical in the plane of her back (flat to the camera behind her, never across
# the hood) at <= ~19 deg/frame (trapezoid speed) while the hand moves out to her right; 'up' to the sun pose P4.
S02_DRAW = dict(slide=(3.0, 10.0), turn=(9.0, 23.0), up=(23.0, 32.0),
                mid=(-0.16, -0.44, 1.72), vert=(0.08, -0.42, 1.5))


def _s02_lift(rd):
    """Hilt lift along the scabbard axis that keeps the sword hand at 95 % of the right arm's reach."""
    A = Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Diagonal((rd.s, rd.s, rd.s, 1.0))
    sh_b = A @ rd.h["upperarm01.R"]
    lm = rd.limb["armR"]
    reach = (lm["L1"] + lm["L2"]) * rd.s + 0.06
    g0 = rd.sheath_body[0]
    a = -Vector(rd.sheath_b[1]).normalized()
    p = g0 + a * 0.10 - sh_b
    b = p.dot(a)
    c = p.dot(p) - (0.95 * reach) ** 2
    lift = -b + math.sqrt(max(0.0, b * b - c))
    return max(0.25, min(0.9, lift)), reach


def s02_draw(rd, lf):
    """Body-frame matrix of Dawnedge during the draw (lf <= S02_DRAW['up'][0])."""
    if getattr(rd, "draw_lift", None) is None:
        rd.draw_lift, reach = _s02_lift(rd)
        A = Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Diagonal((rd.s, rd.s, rd.s, 1.0))
        log(f"S02 draw: hilt slides {rd.draw_lift:.2f} m along the scabbard (arm reach {reach:.2f} m, right "
            f"shoulder {tuple(round(c, 3) for c in A @ rd.h['upperarm01.R'])}, throat "
            f"{tuple(round(c, 3) for c in rd.sheath_b[0])} body frame)")
    g0, q_s = rd.sheath_body
    dsc = Vector(rd.sheath_b[1]).normalized()
    a = -dsc
    l1 = rd.draw_lift
    s0, s1 = S02_DRAW["slide"]
    t0, t1 = S02_DRAW["turn"]
    lift = l1 * ss(s0, s1, lf)
    right = Vector((0.0, -1.0, 0.0))
    right = (right - dsc * right.dot(dsc)).normalized()
    axis = dsc.cross(right).normalized()            # +rotation takes the tip from down toward her right
    up = Vector((0.0, 0.0, 1.0))
    upp = (up - axis * up.dot(axis)).normalized()
    th_v = math.atan2(axis.dot(dsc.cross(upp)), dsc.dot(upp))
    if th_v < 0:
        th_v += 2 * math.pi
    u = ease_trap((lf - t0) / (t1 - t0))
    q = Quaternion(axis, th_v * u) @ q_s
    d = q @ Vector((0.0, 0.0, 1.0))
    h1 = g0 + a * (l1 + 0.10)
    hm, hv = Vector(S02_DRAW["mid"]), Vector(S02_DRAW["vert"])
    c = 2 * hm - (h1 + hv) / 2
    bz = h1 * (1 - u) ** 2 + c * (2 * u * (1 - u)) + hv * u * u
    hand = g0 + a * (lift + 0.10) + (bz - h1)
    return mat(hand + d * 0.10, q)


def shot_S02(cx, lf):
    specs, props = {}, {}
    yaw = math.pi
    for k in cx.chars:
        x, y = cx.pos(k, lf)
        S = cx.base(k, x, y, yaw)
        b = breathe(lf, k)
        S["chest"] = (b * 0.8, 0, 0)
        S["head"] = (-5.0, 0, 0)
        specs[k] = S
    if "RIA" in cx.chars:
        rd = cx.chars["RIA"]
        S = specs["RIA"]
        # review r2: lifted toward the sun at 40 deg; from the camera 9 m behind her (on her sun axis) the
        # blade's silhouette is a diagonal reaching for the sun disc (it leans 40 deg to her left, where the
        # disc sits on screen)
        th, ph = math.radians(40.0), math.radians(40.0)
        d4 = Vector((math.cos(th) * math.cos(ph), math.cos(th) * math.sin(ph), math.sin(th)))
        P4 = to_pose(sword_pose((0.38, 0.04, 1.6), d4, edge=(0, -1, 0)))
        sway = 0.008 * math.sin(2 * math.pi * 0.4 * lf / FPS)
        P4b = (P4[0] + Vector((0, 0, sway)), P4[1])
        u0, u1 = S02_DRAW["up"]
        if lf < u0:
            props["sword"] = ("body", "RIA", s02_draw(rd, lf))
        elif lf < u1:
            props["sword"] = ("body", "RIA", from_pose(blend_pose(to_pose(s02_draw(rd, u0)), P4, ss(u0, u1, lf))))
        else:
            props["sword"] = ("body", "RIA", from_pose(keyed([(u1, P4), (143, P4b)], lf)))
        # elbow out to her right / up while the hand is over the shoulder, back down for the raise
        ke = ss(2, 6, lf) * (1 - ss(16, 26, lf))
        S["arms"]["R"] = ("grip", "sword", "main", lerpv((-0.2, -0.6, -0.5), (0.35, -0.75, 0.25), ke))
        tw = ss(0, 4, lf) * (1 - ss(18, 26, lf))
        rs = ss(22, 34, lf)
        S["chest"] = (S["chest"][0] - 4 * tw - 5 * rs, -14 * tw + 10 * rs, 6 * tw)
        S["pelvis"] = (0, -5 * tw + 4 * rs, 0)
        S["clav"] = {"L": 0.0, "R": 18 * tw + 14 * rs}
        S["head"] = (keyed([(0, 4.0), (14, 2.0), (30, -12.0)], lf), -10 * tw + 12 * rs, 0)
        S["arms"]["L"] = hang("L", fwd=8 + 10 * tw + 6 * rs, out=12 + 8 * rs)
    if "GOR" in cx.chars:
        S = specs["GOR"]
        rest = to_pose(gor_planted())
        n = Vector((math.cos(math.radians(14)), 0, math.sin(math.radians(14))))
        up = Vector((-n.z, 0, n.x))
        up_p = to_pose(shield_pose((0.58, 0.12, 1.6), n, up))
        props["shield"] = ("body", "GOR", from_pose(keyed([(12, rest), (38, up_p)], lf)))
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((0.4, 0.0, -0.6)))
        S["arms"]["R"] = ("grip", "shield", "handle2", Vector((-0.5, 0.0, -0.5)))
        k = ss(12, 38, lf)
        S["chest"] = (S["chest"][0] - 6 * k, 0, 0)
        S["dz"] = -0.03 - 0.03 * k
        S["head"] = (-8 * k, 0, 0)
    if "SIE" in cx.chars:
        # review r2: the camera sits 9 m behind Ria, so a vertical 2.2 m ring at Siel's side filled the frame as a
        # big gold ellipse. She carries it low and flat at her left (hip height, 2 m ahead), seen edge-on from
        # the low camera as a thin bronze line; its plane tips 4.5 deg toward the sun so the sun can never
        # glint in the glass while the camera cranes up (only Ria's blade tip catches the first gold)
        props["staff"] = ("body", "SIE", sie_low_flat())
        specs["SIE"]["arms"]["L"] = ("grip", "staff", "hi", Vector((-0.3, 0.6, -0.4)))
        specs["SIE"]["arms"]["R"] = hang("R", fwd=6, out=8, bend=20)
    if "INE" in cx.chars:
        props["bow"] = ("body", "INE", ine_carry(lf))
        specs["INE"]["arms"]["L"] = ("grip", "bow", "handle", Vector((0.3, 0.3, -0.6)))
    # first gold: a larger glint on the tip once the blade is up to the sun (global f200-230)
    f = cx.f0 + lf
    glint = 0.25 * ss(cx.f0 + 34, cx.f0 + 44, f) + 1.6 * ss(196, 204, f) * (1.0 - ss(226, 236, f))
    return specs, props, {"shimmer": glint}


def run_path(cx, key):
    def path(lf):
        x, y = cx.pos(key, lf)
        return x, y, 0.0
    return path


def shot_S06(cx, lf):
    specs, props = {}, {}
    for k, rd in cx.chars.items():
        S = cx.base(k, 0, 0, 0)
        H = rd.H
        cad = 2.6 / math.sqrt(H / 1.8)
        ph = locomote(cx, rd, S, lf, run_path(cx, k), cad, 0.36, 0.3 * H / 1.8, -0.07 * H / 1.8, 0.04, 13.0, 0.085,
                      run=True, phase0={"RIA": 0.0, "GOR": 0.31, "SIE": 0.62, "INE": 0.17}[k])
        swing_arms(S, ph)
        S["head"] = (-8.0, 0, 0)
        S["fist"] = {"L": 0.9, "R": 0.9}
        specs[k] = S
        S["_ph"] = ph
    if "RIA" in cx.chars:
        S = specs["RIA"]
        bob = S["dz"] + 0.07 * cx.chars["RIA"].H / 1.8
        sw = 0.05 * math.sin(2 * math.pi * S["_ph"])
        props["sword"] = ("body", "RIA", sword_pose((0.14 + sw, -0.3, 0.9 + bob), (-0.72, -0.28, -0.62), edge=(0, 0, -1)))
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.1, -0.5, -0.6)))
    if "GOR" in cx.chars:
        # r2: slung on his back the 2.1 m shield hid Gorvan and read as a black slab over the run; he carries it
        # at his left on its long edge (as in S10): end-on to the tracking camera, edge-on to the sun
        S = specs["GOR"]
        props["shield"] = ("body", "GOR", gor_carry_side(lift=0.98 + 0.5 * (S["dz"] + 0.07)))
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((-0.3, 0.6, -0.6)))
        S["fist"]["L"] = 0.9
    if "SIE" in cx.chars:
        S = specs["SIE"]
        bob = S["dz"]
        # review r2: the ring rides low at the trail behind her right shoulder, edge-on to the tracking
        # camera ahead of the party, so it stays below the top of frame (~3.6 m there) for the whole shot; carried
        # one-handed (right hand on the 'hi' grip by her hip), the left arm swings with the run
        props["staff"] = ("body", "SIE", sie_trail(-1.86, -0.36, 1.84 + bob))
        S["arms"]["R"] = ("grip", "staff", "hi", Vector((-0.3, -0.6, -0.5)))
        S["chest"] = (8.0, 0, 0)
    if "INE" in cx.chars:
        S = specs["INE"]
        rd = cx.chars["INE"]
        bob = S["dz"]
        k_in = ss(36, 46, lf) * (1 - ss(62, 74, lf))
        rl = S06_RELEASE - cx.f0
        draw = ss(rl - 11, rl - 1, lf) * (1.0 if lf < rl else 0.0)
        carry = ine_carry(lf, bob)
        S["chest"] = (S["chest"][0] * (1 - k_in), S["chest"][1] * (1 - k_in) + 88 * k_in, 0)
        S["pelvis"] = (S["pelvis"][0], S["pelvis"][1] * (1 - k_in) + 28 * k_in, 0)
        props["bow"] = ("aim", "INE", Vector(clock.S06_FLARE), draw, k_in, carry, 8.0)
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.0, 0.3, -0.7)))
        # motion review (f778-785, 793-794): continuous weights instead of switches. The right hand eases from the
        # run swing onto the string (lf 36-44); at the release it leaves the anchor for the follow-through over
        # ~3 frames, never returns to the string, and blends back into the run swing over rl+4..rl+12. The head
        # look follows k_in, so head and arm come back over the same window as the torso (lf 62-74).
        swing = S["arms"]["R"]
        string = ("grip", "bow", "string", Vector((0.0, -0.4, -0.3)))
        if lf < rl:
            S["arms"]["R"] = ("mix", swing, string, ss(36, 44, lf))
        else:
            S["_string_draw"] = 1.0                      # the anchor the hand leaves from
            follow = ("fk", elev(70, -55), elev(95, -40))
            S["arms"]["R"] = ("mix", ("mix", string, follow, ss(rl - 1, rl + 2, lf)), swing, ss(rl + 4, rl + 12, lf))
        look_at(S, Vector(clock.S06_FLARE), yaw_lim=175.0, pitch_lim=50.0, w=k_in)
        S["_arrow"] = (40 <= lf < rl)
        S["_draw"] = draw
    return specs, props, {"shimmer": 1.0 - ss(26, 31, lf)}


def shot_S07(cx, lf):
    specs, props = {}, {}
    heart = Vector(clock.GOLEM_HEART)
    n_fin = Vector(clock.S07_SHIELD_NORMAL).normalized()
    a_fin = math.atan2(n_fin.y, n_fin.x)
    a0 = math.radians(108.0)
    k = ss(28, 56, lf)
    ang = a0 + (a_fin - a0) * k
    nz = 0.17 + (n_fin.z - 0.17) * k
    n = Vector((math.cos(ang) * math.sqrt(1 - nz * nz), math.sin(ang) * math.sqrt(1 - nz * nz), nz))
    if lf >= 56:
        n = n_fin.copy()
    if "GOR" in cx.chars:
        sh = Vector(clock.S07_SHIELD)
        nxy = Vector((n_fin.x, n_fin.y)).normalized()
        gx, gy = sh.x - nxy.x * 0.64, sh.y - nxy.y * 0.64
        S = cx.base("GOR", gx, gy, a_fin)
        S["stance"] = (0.2, 0.18, -0.24)
        S["dz"] = -0.13
        S["pelvis"] = (10.0, -0.5 * math.degrees(a_fin - ang), 0)
        S["chest"] = (20.0 + breathe(lf, "GOR"), math.degrees(ang - a_fin), 0)
        props["shield"] = ("world", None, shield_pose(sh, n))
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((0.4, 0.2, -0.6)))
        S["arms"]["R"] = ("grip", "shield", "edgeR", Vector((-0.5, 0.2, -0.5)))
        look_at(S, heart)
        specs["GOR"] = S
    for kk in ("RIA", "SIE", "INE"):
        if kk not in cx.chars:
            continue
        x, y = cx.pos(kk, lf)
        yaw = math.atan2(heart.y - y, heart.x - x)
        S = cx.base(kk, x, y, yaw)
        b = breathe(lf, kk)
        S["chest"] = (b, 0, 0)
        look_at(S, heart)
        specs[kk] = S
    if "RIA" in cx.chars:
        S = specs["RIA"]
        S["stance"] = (0.15, 0.2, -0.18)
        S["dz"] = -0.07
        S["chest"] = (6.0 + breathe(lf, "RIA"), 0, 0)
        props["sword"] = ("body", "RIA", sword_pose((0.3, -0.06, 1.18), (0.3, 0.08, 0.95), edge=(1, 0, 0)))
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.2, -0.6, -0.6)))
        S["arms"]["L"] = ("grip", "sword", "second", Vector((0.2, 0.6, -0.6)))
    if "SIE" in cx.chars:
        props["staff"] = ("body", "SIE", sie_planted())
        specs["SIE"]["arms"]["R"] = ("grip", "staff", "hi", Vector((-0.4, -0.3, -0.6)))
        specs["SIE"]["arms"]["L"] = ("grip", "staff", "mid", Vector((0.4, -0.2, -0.6)))
    if "INE" in cx.chars:
        S = specs["INE"]
        draw = ss(8, 22, lf)
        S["stance"] = (0.14, 0.12, -0.14)
        S["chest"] = (0, 80 * ss(0, 8, lf), 0)
        S["pelvis"] = (0, 30 * ss(0, 8, lf), 0)
        props["bow"] = ("aim", "INE", heart, draw, ss(0, 8, lf), ine_ready(), 6.0)
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.0, 0.3, -0.7)))
        S["arms"]["R"] = ("grip", "bow", "string", Vector((0.0, -0.4, -0.3)))
        S["_arrow"] = True
        S["_draw"] = draw
        look_at(S, heart, yaw_lim=175)
    return specs, props, {"shimmer": 1.0}


def shot_walk(cx, lf, cad0, duty, lift, lean, carry_shield, sie_n=(0.12, 1.0, 0.0), sie_side=-0.36, side_carry=False,
              ria="low"):
    specs, props = {}, {}
    for k, rd in cx.chars.items():
        S = cx.base(k, 0, 0, 0)
        H = rd.H
        cad = cad0 * math.sqrt(1.8 / H)
        crouch = k == "GOR" and carry_shield
        ph = locomote(cx, rd, S, lf, run_path(cx, k), cad, duty, lift * H / 1.8 * (0.8 if crouch else 1.0),
                      -0.3 if crouch else -0.025, 0.018, 16.0 if crouch else lean, 0.11 if crouch else 0.09,
                      phase0={"RIA": 0.0, "GOR": 0.4, "SIE": 0.15, "INE": 0.7}[k], sway=4.0)
        swing_arms(S, ph, base=3.0, amp=13.0, bend=22.0, out=8.0)
        S["_ph"] = ph
        specs[k] = S
    if "RIA" in cx.chars:
        S = specs["RIA"]
        props["sword"] = ("body", "RIA", (ria_guard if ria == "guard" else ria_low)(lf, bob=S["dz"]))
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.1, -0.5, -0.6)))
    if "GOR" in cx.chars:
        S = specs["GOR"]
        if carry_shield:
            # S10 (review r2): Gorvan advances in a crouch, the shield carried on its long edge at his left,
            # edge-on to the sun: his finger and the shield's thin line stay far shorter than Ria's
            props["shield"] = ("body", "GOR", gor_carry_side(lift=0.8 + 0.6 * (S["dz"] + 0.3)))
            S["arms"]["L"] = ("grip", "shield", "handle", Vector((-0.3, 0.6, -0.6)))
            S["fist"]["R"] = 0.9
        elif side_carry:
            # S08 (r2): upright walk, the shield carried at his left on its long edge, so helm, pauldrons and
            # gambeson read in front of it instead of a 2 m slab on his back; edge-on to the sun (no glint)
            props["shield"] = ("body", "GOR", gor_carry_side(lift=0.98 + 0.6 * (S["dz"] + 0.025)))
            S["arms"]["L"] = ("grip", "shield", "handle", Vector((-0.3, 0.6, -0.6)))
            S["fist"]["L"] = 0.9
        else:
            props["shield"] = ("bone", "GOR", "spine02", cx.chars["GOR"].shield_back)
    if "SIE" in cx.chars:
        S = specs["SIE"]
        props["staff"] = ("body", "SIE", staff_pose((0.2, sie_side, LENS_R + STAFF_L + 0.1 + S["dz"]),
                                                    bdir(*sie_n), (0, 0, -1)))
        S["arms"]["R" if sie_side < 0 else "L"] = ("grip", "staff", "hi", Vector((-0.4, 0.3 * (1 if sie_side > 0 else -1), -0.6)))
    if "INE" in cx.chars:
        S = specs["INE"]
        props["bow"] = ("body", "INE", ine_carry(lf, S["dz"]))
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.3, 0.3, -0.6)))
    return specs, props


def shot_S08(cx, lf):
    # review r2: the ring rides on her +Y (left) side, held edge-on to the 3/4 camera at y -6
    specs, props = shot_walk(cx, lf, 1.1, 0.62, 0.12, 4.0, carry_shield=False, sie_n=(0.86, -0.52, 0.0),
                             sie_side=0.36, side_carry=True)
    for k, S in specs.items():
        S["head"] = (-4.0 - 6.0 * ss(30, 90, lf), 0, 0)
    return specs, props, {"shimmer": 1.0}


def shot_S10(cx, lf):
    specs, props = shot_walk(cx, lf, 0.8, 0.66, 0.09, 3.0, carry_shield=True, ria="guard")
    for k, S in specs.items():
        look_at(S, Vector((55, 0, 5.0)))
    return specs, props, {"shimmer": 1.0}


def stand_specs(cx, lf, pos_override=None):
    specs = {}
    for k in cx.chars:
        x, y = (pos_override or {}).get(k) or cx.pos(k, lf)
        S = cx.base(k, x, y, 0.0)
        b = breathe(lf, k)
        S["chest"] = (b * 0.9, 0, 0)
        S["pelvis"] = (0.0, 0.0, 0.6 * math.sin(2 * math.pi * 0.11 * lf / FPS + len(k)))
        S["dz"] = -0.015 + 0.002 * b
        specs[k] = S
    return specs


def standard_props(cx, specs, props, lf, sie="planted", sie_k=0.0, ria="low"):
    if "RIA" in cx.chars:
        S = specs["RIA"]
        props["sword"] = ("body", "RIA", ria_low(lf) if ria == "low" else ria_guard(lf) if ria == "guard" else
                          ria_vertical(edge=(0, 1, 0)) if ria == "vertical_flat" else ria_vertical())
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.1, -0.5, -0.6)))
    if "GOR" in cx.chars:
        S = specs["GOR"]
        props["shield"] = ("body", "GOR", gor_planted())
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((0.4, 0.3, -0.6)))
        S["fist"]["R"] = 0.9
    if "SIE" in cx.chars:
        S = specs["SIE"]
        a = to_pose(sie_planted())
        b = to_pose(sie_raised())
        props["staff"] = ("body", "SIE", from_pose(blend_pose(a, b, sie_k)))
        S["arms"]["R"] = ("grip", "staff", "hi", Vector((-0.4, -0.3, -0.6)))
        S["arms"]["L"] = ("grip", "staff", "mid", Vector((0.4, -0.2, -0.6)))
        S["head"] = (-12.0 * sie_k, 0, 0)
    if "INE" in cx.chars:
        S = specs["INE"]
        props["bow"] = ("body", "INE", ine_ready())
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.3, 0.4, -0.6)))
        S["arms"]["R"] = hang("R", fwd=14, out=6, bend=30)


def shot_S09(cx, lf):
    specs = {}
    for k, rd in cx.chars.items():
        S = cx.base(k, 0, 0, 0)
        locomote(cx, rd, S, lf, run_path(cx, k), 0.34, 0.86, 0.05, -0.015, 0.003, 1.0, 0.1,
                 phase0={"RIA": 0.1, "GOR": 0.5, "SIE": 0.3, "INE": 0.8}[k], sway=1.0)
        S["chest"] = (breathe(lf, k), S["chest"][1], 0)
        fx_ = clock.fire_stream_x(cx.f0 + int(lf)) if lf >= 0 else None
        tgt = Vector((fx_, 0.0, 2.0)) if fx_ is not None else Vector((55.0, 0.0, 4.0 if lf > 90 else 15.0))
        look_at(S, tgt)
        specs[k] = S
    props = {}
    standard_props(cx, specs, props, lf, ria="guard")
    if "GOR" in cx.chars:
        # continuity S08 -> S10 (r2): the shield stays carried at his left on its long edge (no 2 m slab facing
        # the camera behind the party, nothing broadside to the sun); he lays it down and kneels in S11
        S = specs["GOR"]
        props["shield"] = ("body", "GOR", gor_carry_side(lift=0.99 + 0.6 * (S["dz"] + 0.015)))
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((-0.3, 0.6, -0.6)))
        S["fist"]["L"] = 0.9
    if "SIE" in cx.chars:
        # the upright ring (top 4.8 m) was cut by the frame top and filled the upper-left quarter: the staff leans
        # 35 deg away from the camera with the ring edge-on to it (camera -> Siel is ~(0.68, 0.73) in S09)
        props["staff"] = ("body", "SIE", sie_lean((0.68, 0.73), 35.0))
        specs["SIE"]["arms"]["R"] = ("grip", "staff", "mid", Vector((-0.3, -0.6, -0.5)))
        specs["SIE"]["arms"]["L"] = ("grip", "staff", "hi", Vector((0.3, 0.4, -0.6)))
    return specs, props, {"shimmer": 1.0}


# Ria's stance height offset in S10-S12 so that her hood's shadow tip meets the hem (X 54.0) exactly at the
# contact frame (clock.contact_frame(), S11's last frame); calibrated from the measured shadow tips.
RIA_CONTACT_DZ = -0.063
SIE_CONTACT_DZ = -0.11           # Siel's hood tip must stay > 0.5 m short of the hem at the contact
S13_GOR = (-1.25, -3.3)          # beside the planted shield (north edge Y -1.9), not hidden behind it
S13_SHIELD = (-0.94, -2.45)


def shot_S11(cx, lf):
    specs = stand_specs(cx, lf)
    props = {}
    k = ss(30, 160, lf)
    standard_props(cx, specs, props, lf, sie_k=k, ria="guard")
    for kk, S in specs.items():
        look_at(S, Vector((55.0, 0.0, 6.0)))
    if "SIE" in specs:
        # motion review (S11 f1399-1408): the look target used to switch from the King to the sky behind her at
        # k > 0.3 (lf 78 = f1399); the one-frame head snap moved her hood and veil, and with them the tip of her
        # 48 m shadow finger (~2 cm of height there is ~0.9 m of finger). The head now turns over lf 64-98.
        look_at(specs["SIE"], Vector((-20.0, -8.0, 14.0 * k + 4.0)), yaw_lim=60, w=ss(64, 98, lf),
                base=Vector((55.0, 0.0, 6.0)))
    if "GOR" in specs:
        props["shield"] = gor_kneel(cx, specs["GOR"], lf)
        look_at(specs["GOR"], Vector((55.0, 0.0, 5.0)))
    if "RIA" in specs:
        specs["RIA"]["dz"] += RIA_CONTACT_DZ
        specs["RIA"]["stance"] = (0.13, 0.08, -0.07)
    if "SIE" in specs:
        specs["SIE"]["dz"] += SIE_CONTACT_DZ
    return specs, props, {"shimmer": 1.0}


def pulse_x(f):
    """X of the violet pulse racing back from the hem along the fingers (starts at the contact)."""
    return clock.CLOAK_FRONT_X - clock.PULSE_SPEED * max(0.0, f - clock.contact_frame()) / FPS


CAPE_FLICKER = (1.0, 1.0, 0.9, 0.25, 1.0, 1.0, 0.15, 1.0, 1.0, 0.95, 0.4, 1.0, 0.85)   # ~0.5 s from Ria's arrival


def shot_S12(cx, lf):
    """Review r2: the pulse starts at the contact (S11's last frame) and reaches each member at
    clock.pulse_arrival_frame(name); each flinches at their own arrival, Ria's cape flickers grey for ~0.5 s
    from hers. Eyes follow the pulse running back along their own finger."""
    specs = stand_specs(cx, lf)
    props = {}
    standard_props(cx, specs, props, lf, sie_k=1.0, ria="guard")
    if "GOR" in specs:
        props["shield"] = gor_kneel(cx, specs["GOR"], lf)
    if "RIA" in specs:
        specs["RIA"]["dz"] += RIA_CONTACT_DZ
        specs["RIA"]["stance"] = (0.13, 0.08, -0.07)
    if "SIE" in specs:
        specs["SIE"]["dz"] += SIE_CONTACT_DZ
    f = cx.f0 + lf
    ks = {}
    for kk, S in specs.items():
        a = clock.pulse_arrival_frame(kk) - cx.f0
        k = ss(a, a + 6, lf) * (1 - ss(a + 22, a + 48, lf))
        ks[kk] = k
        p = {"RIA": 1.0, "GOR": 0.6, "SIE": 0.8, "INE": 0.9}[kk] * k
        S["pelvis"] = (S["pelvis"][0] - 4 * p, S["pelvis"][1], S["pelvis"][2])
        S["chest"] = (S["chest"][0] - 10 * p, S["chest"][1], 0)
        S["dz"] -= 0.035 * p
        S["clav"] = {"L": 8 * p, "R": 8 * p}
        px = pulse_x(f)
        tx = max(px, S["pos"][0] + 2.5)
        look_at(S, Vector((tx, S["pos"][1], 0.0 if px < 45 else 1.5)), pitch_lim=45)
    if "RIA" in cx.chars:
        S = specs["RIA"]
        k = ks["RIA"]
        a = clock.pulse_arrival_frame("RIA") - cx.f0
        # the flinch at her arrival: the blade snaps from the level guard (end-on to this camera) up to a vertical
        # guard close in front of her, its flat to the King's side, so a gold upright line appears on her dark
        # silhouette; she recoils and throws the left forearm up across her face. The vertical guard carries into S13.
        lo = to_pose(ria_guard(lf))
        hi = to_pose(sword_pose((0.27, -0.2, 1.12), (0.12, -0.08, 1.0), edge=(0, 1, 0)))
        props["sword"] = ("body", "RIA", from_pose(blend_pose(lo, hi, ss(a, a + 7, lf))))
        S["arms"]["L"] = hang("L", fwd=10 + 75 * k, out=14 + 6 * k, bend=16 + 75 * k)
        S["chest"] = (S["chest"][0] - 8 * k, S["chest"][1] + 6 * k, 0)
        S["pelvis"] = (S["pelvis"][0] - 3 * k, S["pelvis"][1], S["pelvis"][2])
    if "INE" in cx.chars:
        k = ks["INE"]
        specs["INE"]["arms"]["R"] = hang("R", fwd=14 + 30 * k, out=8, bend=30 + 40 * k)
    grey = 0.0
    i = int(math.floor(f - round(clock.pulse_arrival_frame("RIA"))))
    if 0 <= i < len(CAPE_FLICKER):
        grey = CAPE_FLICKER[i]
    return specs, props, {"shimmer": 1.0, "grey": grey}


def shot_S13(cx, lf):
    specs = stand_specs(cx, lf, pos_override={"INE": S13_INE, "GOR": S13_GOR})
    props = {}
    # the blade turns its flat to the camera on the axis (S13): the charge line reads across its width
    standard_props(cx, specs, props, lf, sie_k=1.0, ria="vertical_flat")
    if "GOR" in cx.chars:
        # review r2: Gorvan stands BESIDE his planted shield (left hand on its edge), so helm and pauldrons
        # read as his own big square silhouette instead of a man hidden behind a 2 m slab
        S = specs["GOR"]
        props["shield"] = ("world", None, shield_pose((S13_SHIELD[0], S13_SHIELD[1], SHIELD_H / 2 - 0.03), (1, 0, 0)))
        S["arms"]["L"] = ("grip", "shield", "edgeR", Vector((-0.3, 0.5, -0.6)))
        S["arms"]["R"] = hang("R", fwd=8, out=12, bend=24)
        S["stance"] = (0.17, 0.08, -0.08)
    if "SIE" in cx.chars:
        # the raised ring would be cut by the frame top (a stray bright arc over the sun): hold it aloft, out of frame
        props["staff"] = ("body", "SIE", sie_aloft())
        specs["SIE"]["arms"]["R"] = ("grip", "staff", "mid", Vector((-0.4, -0.3, -0.6)))
        specs["SIE"]["arms"]["L"] = ("grip", "staff", "lo", Vector((0.4, -0.2, -0.6)))
        specs["SIE"]["head"] = (-8.0, 0, 0)
    for kk, S in specs.items():
        look_at(S, Vector((55.0, 0.0, 6.0)))
    return specs, props, {"shimmer": 1.0}


S14_RIA = (-0.04, -1.36)
S14_SWORD_DIR = Vector((0.0, -0.22, 0.975)).normalized()
ACCEPT = {"S02": (175, 230), "S06": (780,), "S07": (900,), "S08": (1000,), "S09": (1120,), "S10": (1260,),
          "S11": (1400,), "S12": (1540,), "S13": (1668,), "S14": (1840,), "S15": (1915, 1921)}


def s14_staff():
    """Staff direction for S14 (in the lens plane) and Siel's stance beside the hand segment."""
    L, T = Vector(clock.S14_LENS), Vector(clock.S14_TIP)
    n = (T - L).normalized()
    d = Vector((0.12, 1.0, -0.5))
    sdir = (d - n * d.dot(n)).normalized()
    g_hi = L + sdir * (LENS_R + 0.95)
    g_mid = L + sdir * (LENS_R + 1.25)
    m = (g_hi + g_mid) / 2
    perp = Vector((sdir.y, -sdir.x, 0)).normalized()
    if perp.x < 0:
        perp = -perp
    pos = (m.x + perp.x * 0.4, m.y + perp.y * 0.4)
    return sdir, pos, math.atan2(-perp.y, -perp.x)


S14_SIE = s14_staff()[1]


def s14_apex(lf):
    """Focus apex (shot-local lf): on the scorch line p0 -> p1 (lf 16-40), and inside clock.S14_LENS_SWING up from
    the ground to the guard and along the blade to the tip, eased by arc length: the same path as fx.relay_s14."""
    p0 = Vector((*clock.S14_SCORCH[0], 0.0))
    p1 = Vector((*clock.S14_SCORCH[1], 0.0))
    g = p0.lerp(p1, min(1.0, max(0.0, (lf - 16) / 24.0)))
    sw0, sw1 = clock.S14_LENS_SWING
    if lf <= sw0:
        return g
    T = Vector(clock.S14_TIP)
    gd = T - S14_SWORD_DIR * 1.0                       # the guard on the blade line
    l_a, l_b = (gd - g).length, (T - gd).length
    s_ = core.ease_in_out((lf - sw0) / (sw1 - sw0)) * (l_a + l_b)
    if s_ <= l_a:
        return g.lerp(gd, s_ / l_a)
    return gd.lerp(T, (s_ - l_a) / l_b)


def s14_lens(lf):
    """Lens centre fixed at S14_LENS; the normal leans 30 % of the way from the final blade-tip aim toward the focus
    apex (scorch line, then the eased swing up to the tip in clock.S14_LENS_SWING: motion review f1770-1773, the old
    swing ran in 4 frames); exact on the tip from the end of the swing."""
    L, T = Vector(clock.S14_LENS), Vector(clock.S14_TIP)
    n_fin = (T - L).normalized()
    apex = s14_apex(lf)
    n = (n_fin + 0.3 * ((apex - L).normalized() - n_fin)).normalized()
    if lf < 16:
        n = n_fin.lerp(n, ss(4, 16, lf)).normalized()
    if lf >= clock.S14_LENS_SWING[1]:
        n = n_fin
    return L, n


def shot_S14(cx, lf):
    specs = stand_specs(cx, lf, pos_override={"RIA": S14_RIA, "SIE": S14_SIE})
    props = {}
    Sh = Vector(clock.S14_SHIELD)
    nS = Vector(clock.S14_SHIELD_NORMAL).normalized()
    up = Vector((0, 0, 1)) - nS * nS.z
    up.normalize()
    if "GOR" in cx.chars:
        nxy = Vector((nS.x, nS.y)).normalized()
        yaw = math.atan2(nxy.y, nxy.x)
        S = cx.base("GOR", Sh.x - nxy.x * 0.55, Sh.y - nxy.y * 0.55, yaw)
        S["stance"] = (0.2, 0.14, -0.26)
        k = ss(0, 6, lf)
        S["dz"] = -0.16 - 0.04 * (1 - k)
        S["pelvis"] = (14.0, 0, 0)
        S["chest"] = (24.0 + breathe(lf, "GOR") * 0.5, 0, 0)
        origin = Sh + up * (SHIELD_H / 2 - (0.75 / up.z))
        R_fin = basis_yz(nS, up)
        n0 = (nS + Vector((0.0, 0.0, 0.18))).normalized()
        R0 = basis_yz(n0, up)
        loc = origin + Vector((0.0, 0.0, 0.32)) * (1 - core.ease_in(ss(0, 6, lf)))
        R = R0.to_quaternion().slerp(R_fin.to_quaternion(), core.ease_in(ss(0, 6, lf))).to_matrix() if lf < 6 else R_fin
        props["shield"] = ("world", None, mat(loc, R))
        S["arms"]["L"] = ("grip", "shield", "handle", Vector((0.4, 0.3, -0.6)))
        S["arms"]["R"] = ("grip", "shield", "edgeR", Vector((-0.5, 0.2, -0.5)))
        look_at(S, Vector(clock.S14_LENS))
        specs["GOR"] = S
        cx.s14_shield_origin = origin
    if "SIE" in cx.chars:
        S = specs["SIE"]
        L, n = s14_lens(lf)
        sdir, _, yaw = s14_staff()
        S["yaw"] = yaw
        S["chest"] = (12.0 + breathe(lf, "SIE"), 0, 0)
        s = (sdir - n * sdir.dot(n)).normalized()
        props["staff"] = ("world", None, staff_pose(L, n, s))
        S["arms"]["R"] = ("grip", "staff", "mid", Vector((-0.5, 0.0, -0.6)))
        S["arms"]["L"] = ("grip", "staff", "hi", Vector((0.5, 0.0, -0.6)))
        # the head lifts from the scorch to the blade tip with the lens swing (was a one-frame switch at lf 37)
        look_at(S, lerpv((1.0, -2.8, 0.0), clock.S14_TIP, ss(30, 46, lf)), pitch_lim=60)
    if "RIA" in cx.chars:
        S = specs["RIA"]
        T = Vector(clock.S14_TIP)
        Bf = body_frame(S14_RIA[0], S14_RIA[1], 0.0)
        fin = sword_pose(T - S14_SWORD_DIR * 1.10, S14_SWORD_DIR, edge=(1, 0, 0))
        start = Bf @ ria_vertical()
        k = ss(8, 36, lf)
        props["sword"] = ("world", None, from_pose(blend_pose(to_pose(start), to_pose(fin), k)) if lf < 36 else fin)
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.6, -0.2, -0.4)))
        S["arms"]["L"] = hang("L", fwd=12 + 18 * k, out=18 + 10 * k, bend=30)
        S["pelvis"] = (0, 0, 2.0 * k)
        S["chest"] = (S["chest"][0] - 6 * k, 0, 4.0 * k)
        S["clav"] = {"L": 0.0, "R": 24.0 * k}
        S["tiptoe"] = 0.065 * ss(20, 36, lf)
        S["dz"] = S["dz"] + S["tiptoe"]
        look_at(S, T if lf > 20 else Vector((1.0, -2.6, 0.5)), pitch_lim=60)
    if "INE" in cx.chars:
        S = specs["INE"]
        draw = 0.7 * ss(100, 138, lf)
        kin = ss(90, 104, lf)
        props["bow"] = ("aim", "INE", Vector((51.0, 2.0, 7.0)), draw, kin, ine_ready(), 4.0)
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.0, 0.3, -0.7)))
        if kin > 0.05:
            S["arms"]["R"] = ("grip", "bow", "string", Vector((0.0, -0.4, -0.3)))
        S["chest"] = (S["chest"][0], 80 * kin, 0)
        S["pelvis"] = (0, 30 * kin, 0)
        S["_arrow"] = lf >= 96
        S["_draw"] = draw
        look_at(S, Vector((51.0, 2.0, 6.0)), yaw_lim=175)
    return specs, props, {"shimmer": 1.0}


def s15_strike():
    d = Vector((0.55, 0.3, 0.78)).normalized()
    C = Vector(clock.S15_CLASH)
    return sword_pose(C - d * 0.8, d, edge=(0, -1, 0.3))


def shot_S15(cx, lf):
    specs, props = {}, {}
    f = cx.f0 + lf
    if "RIA" in cx.chars:
        rd = cx.chars["RIA"]
        x = clock.ria_dash_x(int(f)) if lf >= 0 else 0.0
        if 0 <= lf < cx.n:
            x = x + (clock.ria_dash_x(int(f) + 1) - x) * (lf - int(lf))
        lunge = ss(42, 48, lf)
        x += 0.24 * lunge
        y = 0.35 * lunge
        S = cx.base("RIA", x, y, 0.0)
        coil = ss(10, 21, lf)
        dash = ss(20, 24, lf) * (1 - ss(39, 44, lf))
        leap = ss(39, 47, lf)
        land = ss(54, 72, lf)
        S["dz"] = -0.13 * coil * (1 - dash) - 0.2 * dash * (1 - leap) + 0.75 * leap * (1 - 0.8 * land)
        S["pelvis"] = (12 * coil * (1 - dash) + 22 * dash - 10 * leap, 6 * coil * (1 - leap) + 18 * leap, 0)
        S["chest"] = (18 * coil * (1 - dash) + 30 * dash * (1 - leap) + 24 * leap,
                      10 * coil * (1 - dash) - 6 * dash + 12 * leap, 0)
        Bf = body_frame(x, y, 0.0)
        z0 = ground(x, y) + rd.ankle_h
        if leap > 0.12:
            zz = ground(x, y) + S["dz"]
            fa = Bf @ Vector((0.32, 0.14, 0.0))
            fb = Bf @ Vector((-0.45, -0.12, 0.0))
            S["feet"] = {"L": (Vector((fa.x, fa.y, max(z0, zz + 0.42))), 15.0),
                         "R": (Vector((fb.x, fb.y, max(z0 + 0.1, zz + 0.52))), 55.0)}
        elif dash > 0.5:
            fa = Bf @ Vector((0.62, 0.1, 0.0))
            fb = Bf @ Vector((-0.75, -0.1, 0.0))
            S["feet"] = {"L": (Vector((fa.x, fa.y, z0)), 0.0), "R": (Vector((fb.x, fb.y, z0 + 0.22)), 45.0)}
        else:
            S["stance"] = (0.14, 0.22, -0.3)
        trail = sword_pose((0.02, -0.33, 0.82 + S["dz"]), (-0.8, -0.22, -0.55), edge=(0, 0, -1))
        # the strike is authored in the body frame Ria has at the clash (f48), so it travels with her and is
        # exact in the world at f48 and after (she hangs there through the flash)
        x48 = clock.ria_dash_x(clock.S15_STRIKE) + 0.24
        strike_b = body_frame(x48, 0.35, 0.0).inverted() @ s15_strike()
        k = ss(36, 46, lf)
        props["sword"] = ("body", "RIA", from_pose(blend_pose(to_pose(trail), to_pose(strike_b), k)))
        S["arms"]["R"] = ("grip", "sword", "main", Vector((-0.5, -0.3, -0.3)))
        if lf >= 38:
            S["arms"]["L"] = ("grip", "sword", "second", Vector((0.5, 0.2, -0.4)))
        else:
            S["arms"]["L"] = ("fk", elev(-35 * dash + 10, 15), elev(10 - 20 * dash, 10))
        look_at(S, Vector((55.0, 0.0, 6.5)), pitch_lim=50)
        specs["RIA"] = S
    if "INE" in cx.chars:
        x, y = cx.pos("INE", lf)
        A = clock.S15_ARROW
        p0, p1 = Vector(A["start"]), Vector(A["hit"])
        tang = (p1 - p0) + Vector((0, 0, 1.6 * math.pi))
        tgt = p0 + tang.normalized() * 30.0
        S = cx.base("INE", x, y, math.atan2(p1.y - y, p1.x - x))
        S["stance"] = (0.14, 0.12, -0.14)
        draw = 1.0 if lf < 0 else 0.0
        props["bow"] = ("aim", "INE", tgt, draw, 1.0 - ss(26, 44, lf), ine_ready(), 4.0)
        S["chest"] = (0, 80 * (1 - ss(26, 44, lf)), 0)
        S["pelvis"] = (0, 30 * (1 - ss(26, 44, lf)), 0)
        S["arms"]["L"] = ("grip", "bow", "handle", Vector((0.0, 0.3, -0.7)))
        if lf < 0:
            S["arms"]["R"] = ("grip", "bow", "string", Vector((0.0, -0.4, -0.3)))
        else:
            k = ss(0, 6, lf) * (1 - ss(24, 40, lf))
            S["arms"]["R"] = ("fk", elev(60 + 10 * k, -70 * k - 10), elev(90 + 20 * k, -50 * k - 5))
        S["_arrow"] = lf < 0
        S["_draw"] = draw
        look_at(S, Vector((51.0, 2.0, 6.0)), yaw_lim=175)
        specs["INE"] = S
    return specs, props, {"shimmer": 1.0 - ss(44, 48, lf)}


SHOT_FN = {"S02": shot_S02, "S06": shot_S06, "S07": shot_S07, "S08": shot_S08, "S09": shot_S09,
           "S10": shot_S10, "S11": shot_S11, "S12": shot_S12, "S13": shot_S13, "S14": shot_S14, "S15": shot_S15}


# ================================================================ per-frame evaluation
def _stance_feet(rd, S, Bf):
    w, fl, fr = S["stance"]
    tt = S.get("tiptoe", 0.0)
    pitch = math.degrees(math.asin(min(0.9, tt / 0.13))) if tt > 0 else 0.0
    out = {}
    for s, fw in (("L", fl), ("R", fr)):
        p = Bf @ Vector((fw, w * SIDE[s], 0.0))
        out[s] = (Vector((p.x, p.y, ground(p.x, p.y) + rd.ankle_h + tt)), pitch)
    return out


def _kneel_leg(rd, M, W, S, s, k):
    """Ankle target for a kneeling leg: the knee rests on the ground (knee_z above it) in front of the hip,
    the shin runs back rising `rise` deg, toes down (pitch)."""
    a = rd.limb["leg" + s]
    L1, L2 = a["L1"] * rd.s, a["L2"] * rd.s
    hip = W @ M[f"upperleg01.{s}"].translation
    yaw = S["yaw"]
    fwd = Vector((math.cos(yaw), math.sin(yaw), 0.0))
    zg = ground(hip.x, hip.y) + k.get("knee_z", 0.06)
    dh = hip.z - zg
    if dh >= L1:
        knee = hip - Vector((0.0, 0.0, L1))
    else:
        knee = Vector((hip.x, hip.y, zg)) + fwd * math.sqrt(max(0.0, L1 * L1 - dh * dh))
    b = math.radians(k.get("rise", 8.0))
    ankle = knee - fwd * (L2 * math.cos(b)) + Vector((0.0, 0.0, L2 * math.sin(b)))
    return ankle, k.get("pitch", 40.0)


def _bow_aim(cx, rd, M, W, mode, Bf):
    _, _, target, draw, blend, carry_b, cant = mode
    sh = W @ M["upperarm01.L"].translation
    aim = (Vector(target) - sh).normalized()
    reach = 0.9 * (rd.limb["armL"]["L1"] + rd.limb["armL"]["L2"]) * rd.s + 0.03
    grip = sh + aim * reach
    up = Vector((0, 0, 1))
    side = aim.cross(up).normalized()
    up_c = (up * math.cos(math.radians(cant)) + side * math.sin(math.radians(cant)))
    aim_m = bow_pose(grip, aim, up_c)
    carry_w = Bf @ carry_b
    if blend >= 1.0:
        return aim_m
    if blend <= 0.0:
        return carry_w
    return from_pose(blend_pose(to_pose(carry_w), to_pose(aim_m), blend))


def pose_char(cx, rd, S, pw):
    """Solve one character for one frame. pw: dict of resolved prop world matrices (updated in place)."""
    x, y = S["pos"]
    yaw = S["yaw"]
    Bf = body_frame(x, y, yaw)
    W = rd.world(x, y, ground(x, y) + S["dz"], yaw)
    Winv = W.inverted()
    Q = {}
    qp = body_rot(*S["pelvis"])
    qc = body_rot(*S["chest"])
    if S.get("look") is not None:
        tgt, ylim, plim, w, base = S["look"]
        Bfi = Bf.inverted()

        def angles(t):
            hd = Bfi @ t - Vector((0, 0, rd.H * 0.92 + S["dz"]))
            return (max(-plim, min(plim, -math.degrees(math.atan2(hd.z, math.hypot(hd.x, hd.y))))),
                    max(-ylim, min(ylim, math.degrees(math.atan2(hd.y, hd.x)))))
        hp, hy = angles(tgt)
        hr = 0.0
        if w < 1.0:
            hp0, hy0, hr0 = (angles(base) + (0.0,)) if base is not None else tuple(S["head"])
            hp, hy, hr = hp0 + (hp - hp0) * w, hy0 + (hy - hy0) * w, hr0 * (1.0 - w)
        qh = body_rot(hp, hy, hr)
        cy = S["chest"][1]
        if abs(hy - cy) > 75:
            qh = body_rot(hp, cy + math.copysign(75, hy - cy), hr)
    else:
        qh = body_rot(*S["head"])
    Q["root"] = qp
    for n, w in SPINE_W:
        Q[n] = qp.slerp(qc, w)
    Q["neck01"] = qc.slerp(qh, 0.35)
    Q["neck02"] = qc.slerp(qh, 0.7)
    Q["head"] = qh
    for s in "LR":
        c = S["clav"].get(s, 0.0)
        if c:
            Q[f"clavicle.{s}"] = qc @ rq((0, 1, 0), -SIDE[s] * c)
    M, Qa = rd.fk(Q)
    # props that depend on this body (bone / aim)
    for name, mode in list(cx._pending.items()):
        if mode[1] != rd.key:
            continue
        if mode[0] == "bone":
            bone = mode[2]
            pw[name] = unscaled(W @ M[bone] @ rd.rest_inv[bone] @ mode[3])
            del cx._pending[name]
        elif mode[0] == "aim":
            pw[name] = _bow_aim(cx, rd, M, W, mode, Bf)
            S["_aim_draw"] = mode[3]
            del cx._pending[name]
    # legs
    feet = S["feet"] or _stance_feet(rd, S, Bf)
    kn = S.get("kneel") or {}
    pyaw = S["pelvis"][1]
    for s in "LR":
        if s in kn:
            tw, pitch = _kneel_leg(rd, M, W, S, s, kn[s])
        else:
            tw, pitch = feet[s]
        rd.solve(Q, M, "leg" + s, Winv @ Vector(tw), qp @ Vector((SIDE[s] * 0.12, -1.0, 0.0)))
        Q[f"foot.{s}"] = rq((0, 0, 1), pyaw) @ rq((1, 0, 0), pitch)
    # arms
    for s in "LR":
        if _solve_arm(cx, rd, S, s, S["arms"][s], Q, M, W, pw, qc) is not False:
            rd.fist(Q, s, S["fist"].get(s, 0.7))
    M, Qa = rd.fk(Q)
    return W, M, Qa


def _solve_arm(cx, rd, S, s, spec, Q, M, W, pw, qc):
    """One arm spec into Q: ('fk', upper dir, fore dir) | ('grip', prop, grip id, pole) |
    ('mix', spec_a, spec_b, w): both solved, then the upper / fore arm and hand rotations slerped by w."""
    if spec[0] == "mix":
        _, sa, sb, w = spec
        if w <= 0.0 or w >= 1.0:
            _solve_arm(cx, rd, S, s, sa if w <= 0.0 else sb, Q, M, W, pw, qc)
            return
        Qa_, Qb_ = dict(Q), dict(Q)
        _solve_arm(cx, rd, S, s, sa, Qa_, M, W, pw, qc)
        _solve_arm(cx, rd, S, s, sb, Qb_, M, W, pw, qc)
        lm = rd.limb["arm" + s]
        for n in (lm["up"], lm["lo"]):
            Q[n] = Qa_[n].slerp(Qb_[n], w)
        qa_w = Qa_.get(lm["end"])
        qb_w = Qb_.get(lm["end"])
        qa_w = Qa_[lm["lo"]] if qa_w is None else qa_w      # an FK arm's hand follows its forearm
        qb_w = Qb_[lm["lo"]] if qb_w is None else qb_w
        Q[lm["end"]] = qa_w.slerp(qb_w, w)
        return
    if spec[0] == "fk":
        rd.fk_arm(Q, s, qc @ (ARM_FROM_BODY @ spec[1]), qc @ (ARM_FROM_BODY @ spec[2]))
        return
    if spec[0] == "grip":
        _, pname, gid, pole_b = spec
        P = pw.get(pname)
        if P is None:
            rd.fk_arm(Q, s, qc @ (ARM_FROM_BODY @ elev(3, 9 * SIDE[s])), qc @ (ARM_FROM_BODY @ elev(19, 5 * SIDE[s])))
            return False        # (no fist, as before)
        prop = cx.props[pname]
        if gid == "string":
            # '_string_draw' (if set) holds the hand at that draw after the bow's own draw has snapped back (release)
            dr = S.get("_string_draw", S.get("_aim_draw", 0.0))
            c, a, fw = (0.0, -(BRACE + DRAW * dr) - 0.025, 0.0), (0, 0, 1), (0, 1, 0)
        else:
            c, a, fw = prop.grips[gid]
        Pc = P @ Vector(c)
        Pa = P.to_3x3() @ Vector(a)
        fw_w = (Pc - W @ M[f"upperarm01.{s}"].translation) if fw is None else P.to_3x3() @ Vector(fw)
        tgt, qhand = rd.grip_target(s, mat(Pc, basis_zx(Pa, fw_w)), W)
        pole = qc @ (ARM_FROM_BODY @ Vector(pole_b))
        rd.solve(Q, M, "arm" + s, tgt, pole)
        Q[f"wrist.{s}"] = qhand


def white_at(f):
    """pty_white (the #FFF3D6 phase of Dawnedge): 0 through f1816, then an ease-out bloom to 1 at f1820 (motion
    review: the one-frame step 1816 -> 1817 read as a pop); white-gold still first appears at f1817 (0.44)."""
    t = (f - (clock.S14_RELAY[1] - 1)) / 4.0
    if t <= 0.0:
        return 0.0
    return 1.0 if t >= 1.0 else 1.0 - (1.0 - t) ** 2


def animate(cx):
    keys = Keys()
    f0, f1 = cx.f0, cx.f1
    fn = SHOT_FN[cx.sid]
    pre = preroll(cx.sid)
    for rd in cx.chars.values():
        rd.qprev = {}
        rd.resid = {}
        rd.yprev = None
        rd.ahash = hashlib.md5()
    for p in cx.props.values():
        p.qprev = None
    vis_arrow = []
    for f in range(f0 - pre, f1 + 1):
        lf = f - f0
        specs, pmodes, extra = fn(cx, lf)
        pw = {}
        cx._pending = {}
        for name, mode in pmodes.items():
            if mode[0] == "world":
                pw[name] = mode[2]
            elif mode[0] == "body":
                S = specs[mode[1]]
                pw[name] = body_frame(S["pos"][0], S["pos"][1], S["yaw"]) @ mode[2]
            else:
                cx._pending[name] = mode
        for k, rd in cx.chars.items():
            S = specs[k]
            rd.resid_f = {}
            W, M, Qa = pose_char(cx, rd, S, pw)
            if IKLOG and f >= f0 and any(b > 0.03 for b in rd.resid_f.values()):
                log(f"{cx.sid} f{f} {k} IK shortfall (cm): "
                    + ", ".join(f"{a} {b * 100:.1f}" for a, b in sorted(rd.resid_f.items()) if b > 0.03))
            if f in ACCEPT.get(cx.sid, ()):
                res = ", ".join(f"{a} {b * 100:.1f}" for a, b in sorted(rd.resid_f.items()) if b > 0.005)
                log(f"{cx.sid} f{f} {k} IK shortfall (cm): {res or 'none'}")
                for lb, b_ in sorted(rd.resid_f.items()):
                    if b_ > 0.03 and lb in rd.dbg:
                        Sa, Ta = rd.dbg[lb]
                        lm = rd.limb[lb]
                        log(f"   {lb}: root {tuple(round(c, 3) for c in W @ Sa)} target {tuple(round(c, 3) for c in W @ Ta)} "
                            f"dist {(Ta - Sa).length * rd.s:.3f} reach {(lm['L1'] + lm['L2']) * rd.s:.3f}")
            loc = W.translation
            yw = S["yaw"] + math.pi / 2
            prev = getattr(rd, "yprev", None)
            if prev is not None:
                yw += 2 * math.pi * round((prev - yw) / (2 * math.pi))
            rd.yprev = yw
            keys.put(rd.rig, "location", f, loc)
            rd.ahash.update(repr((round(loc.x, 3), round(loc.y, 3), round(loc.z, 3), round(yw, 3))).encode())
            for bn in ("spine01", "head", "clavicle.L", "upperarm01.L", "lowerarm01.L"):
                q = Qa.get(bn)
                if q is not None:
                    rd.ahash.update(repr(tuple(round(c, 3) for c in q)).encode())
            keys.put(rd.rig, "rotation_euler", f, (0.0, 0.0, yw))
            for n, q in rd.basis(Qa).items():
                keys.put(rd.rig, f'pose.bones["{n}"].rotation_quaternion', f, q)
            if k == "INE" and "bow" in pw:
                vis_arrow.append((f, bool(S.get("_arrow", False))))
        rd0 = None
        for name, P in pw.items():
            prop = cx.props[name]
            loc = P.translation
            q = P.to_quaternion()
            if prop.qprev is not None and prop.qprev.dot(q) < 0:
                q.negate()
            prop.qprev = q
            keys.put(prop.ob, "location", f, loc)
            keys.put(prop.ob, "rotation_quaternion", f, q)
            if name == "bow":
                S = specs.get("INE", {})
                draw = S.get("_draw", 0.0) if S else 0.0
                nock = P @ Vector((0.0, _bow_y(BOW_H) - DRAW * draw * (1.0 if S.get("_arrow") else 0.0), 0.0))
                keys.put(prop.nock, "location", f, nock)
                aq = P.to_quaternion() @ Quaternion(Vector((1, 0, 0)), -math.pi / 2)
                if getattr(prop, "aprev", None) is not None and prop.aprev.dot(aq) < 0:
                    aq.negate()
                prop.aprev = aq
                keys.put(prop.arrow, "location", f, nock)
                keys.put(prop.arrow, "rotation_quaternion", f, aq)
            if name == "sword":
                keys.put(prop.ob, '["pty_shimmer"]', f, float(extra.get("shimmer", 1.0)))
                keys.put(prop.ob, '["pty_white"]', f, white_at(f))
        if "cape" in cx.cloth and "grey" in extra:
            keys.put(cx.cloth["cape"], '["pty_grey"]', f, float(extra["grey"]))
        del rd0
        cx.pw_last = pw
        if f in cx.measure_frames:
            cx.measured[f] = {k: v.copy() for k, v in pw.items()}
    keys.flush()
    for rd in cx.chars.values():
        rd.rig.rotation_mode = "XYZ"
    if "bow" in cx.props:
        ar = cx.props["bow"].arrow
        last = None
        for f, v in vis_arrow:
            if v != last:
                ar.hide_render = not v
                ar.hide_viewport = not v
                ar.keyframe_insert("hide_render", frame=f)
                ar.keyframe_insert("hide_viewport", frame=f)
                last = v
        core.set_interp(ar, "CONSTANT", "hide_")
    return keys


# ================================================================ cloth (per-shot bake -> PC2 -> Mesh Cache)
def wind_signature():
    w = bpy.data.objects.get("WLD_Wind")
    g = bpy.data.objects.get("WLD_GustField")
    if w is None:
        return "localwind"
    s = f"{w.field.strength:.2f}_{w.field.noise:.2f}_{tuple(round(a, 3) for a in w.rotation_euler)}"
    if g is not None:
        s += f"_g{g.field.shape}_{g.field.strength:.2f}"
        if g.animation_data and g.animation_data.action:
            s += f"_{len(core.fcurves_of(g))}"
    return "w" + hashlib.md5(s.encode()).hexdigest()[:8]


def _ellip_proxy(name, col, rd, bone, p0, p1, r):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=1.0)
    L = d.length / 2
    q = Vector((0, 0, 1)).rotation_difference(d.normalized() if d.length > 1e-6 else Vector((0, 0, 1)))
    m = Matrix.Translation((p0 + p1) / 2) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((r, r, L + r, 1.0))
    bmesh.ops.transform(bm, matrix=m, verts=bm.verts[:])
    ob = core.bmesh_object(name, bm, col)
    _bone_parent(ob, rd, bone)
    ob.modifiers.new("Collision", "COLLISION")
    ob.collision.thickness_outer = 0.01
    ob.collision.cloth_friction = 4.0
    ob.hide_render = True
    return ob


def _proxies(rd, col, which):
    h = rd.h
    obs = []
    lo, hi, cm = rd.chest_box
    rx = (hi.x - lo.x) / 2 + 0.02
    zc = h["spine02"].z
    P = f"PTY_{rd.key}_Px"
    obs.append(_ellip_proxy(P + "Chest", col, rd, "spine02", Vector((0, cm.y, zc - 0.02)), Vector((0, cm.y, h["clavicle.L"].z)), rx * 0.95))
    obs.append(_ellip_proxy(P + "Hips", col, rd, "spine05", Vector((0, cm.y, h["upperleg01.L"].z - 0.08)), Vector((0, cm.y, h["spine04"].z)), rx * 0.95))
    for s in "LR":
        obs.append(_ellip_proxy(P + "UArm" + s, col, rd, f"upperarm01.{s}", h[f"upperarm01.{s}"], h[f"lowerarm01.{s}"], 0.055))
        obs.append(_ellip_proxy(P + "FArm" + s, col, rd, f"lowerarm01.{s}", h[f"lowerarm01.{s}"], h[f"wrist.{s}"], 0.05))
        obs.append(_ellip_proxy(P + "Thigh" + s, col, rd, f"upperleg02.{s}", h[f"upperleg02.{s}"], h[f"lowerleg01.{s}"], 0.075))
        obs.append(_ellip_proxy(P + "Shin" + s, col, rd, f"lowerleg01.{s}", h[f"lowerleg01.{s}"], h[f"foot.{s}"], 0.06))
    hc, hr = rd.head_c, rd.head_r
    obs.append(_ellip_proxy(P + "Head", col, rd, "head", hc - Vector((0, 0, hr.z * 0.3)), hc + Vector((0, 0, hr.z * 0.3)),
                            max(hr.x, hr.y) + 0.045))
    if which == "RIA":
        sh = h["upperarm01.L"]
        obs.append(_ellip_proxy(P + "Pauldron", col, rd, "shoulder01.L", sh + Vector((0.01, 0, 0.02)), sh + Vector((0.01, 0, 0.05)), 0.1))
        top, dsc = rd.sheath
        obs.append(_ellip_proxy(P + "Scabbard", col, rd, "spine02", top, top + dsc * (1.0 / rd.s), 0.03))
    if which == "INE":
        obs.append(_ellip_proxy(P + "Quiver", col, rd, "spine02", rd.quiver[0], rd.quiver[1], 0.07))
    return obs


def _write_pc2(path, arr):
    nfr, nv, _ = arr.shape
    with open(path, "wb") as fh:
        fh.write(b"POINTCACHE2\0")
        fh.write(struct.pack("<iiffi", 1, nv, 0.0, 1.0, nfr))
        fh.write(arr.astype("<f4").tobytes())


def _pc2_ok(path, nv, nfr):
    if not os.path.exists(path):
        return False
    try:
        with open(path, "rb") as fh:
            head = fh.read(32)
        sig, ver, n, st, rate, frames = head[:12], *struct.unpack("<iiffi", head[12:32])
        return sig == b"POINTCACHE2\0" and n == nv and frames == nfr and os.path.getsize(path) == 32 + nv * nfr * 12
    except Exception:
        return False


def cloth_stage(cx):
    if not cx.cloth:
        return
    sid = cx.sid
    sig = wind_signature()
    d = os.path.join(CLOTH_DIR, sid)
    os.makedirs(d, exist_ok=True)
    nfr = cx.f1 - cx.f0 + 1
    paths = {}
    todo = {}
    for name, ob in cx.cloth.items():
        nv = len(ob.data.vertices)
        owner = cx.chars[{"cape": "RIA", "veil": "SIE", "tail": "INE"}[name]]
        ah = owner.ahash.hexdigest()[:6]
        p = os.path.join(d, f"{ob.name}_{VERSION}_{sig}_{ah}.pc2")
        paths[name] = p
        if not _pc2_ok(p, nv, nfr):
            todo[name] = ob
    ok = {name: True for name in cx.cloth}
    if todo:
        t0 = time.time()
        try:
            res = _bake(cx, todo, paths)
            ok.update(res)
            log(f"{sid}: cloth baked {sorted(todo)} in {time.time() - t0:.1f}s (wind {sig})")
        except Exception as e:      # pragma: no cover - fallback path
            import traceback
            traceback.print_exc()
            log(f"{sid}: cloth bake failed ({e}); armature-only drape")
            for name in todo:
                ok[name] = False
    else:
        log(f"{sid}: cloth from cache ({sig})")
    for name, ob in cx.cloth.items():
        for m in list(ob.modifiers):
            if m.type == "CLOTH":
                ob.modifiers.remove(m)
        if ok.get(name):
            for m in list(ob.modifiers):
                if m.type == "ARMATURE":
                    ob.modifiers.remove(m)
            mc = ob.modifiers.new("PTY_ClothCache", "MESH_CACHE")
            mc.cache_format = "PC2"
            mc.filepath = paths[name]
            mc.frame_start = float(cx.f0)
            mc.time_mode = "FRAME"
            mc.play_mode = "SCENE"
            mc.deform_mode = "OVERWRITE"
            mc.interpolation = "LINEAR"
        else:
            wv = ob.modifiers.new("PTY_Flutter", "WAVE")
            wv.height = 0.02
            wv.width = 0.35
            wv.speed = 0.12
            wv.use_normal = True
        sd = ob.modifiers.new("Solid", "SOLIDIFY")
        sd.thickness = 0.005
        sd.offset = 0.0


def _bake(cx, todo, paths):
    sim = bpy.data.scenes.new("PTY_ClothSim")
    sim.render.fps = FPS
    tmp = bpy.data.collections.new("PTY_ClothTmp")
    sim.collection.children.link(tmp)
    owners = {"cape": "RIA", "veil": "SIE", "tail": "INE"}
    linked = []
    for name in todo:
        rd = cx.chars[owners[name]]
        if rd.rig.name not in sim.collection.objects:
            sim.collection.objects.link(rd.rig)
            linked.append(rd.rig)
        sim.collection.objects.link(todo[name])
        linked.append(todo[name])
    proxies = []
    for name in todo:
        rd = cx.chars[owners[name]]
        proxies += _proxies(rd, tmp, owners[name])
    temp_wind = []
    for wn in ("WLD_Wind", "WLD_GustField"):
        w = bpy.data.objects.get(wn)
        if w is not None:
            sim.collection.objects.link(w)
            linked.append(w)
    if bpy.data.objects.get("WLD_Wind") is None:
        wd = bpy.data.objects.new("PTY_TmpWind", None)
        tmp.objects.link(wd)
        wd.rotation_euler = (0.0, math.radians(90.0), 0.0)
        wd.field.type = "WIND"
        wd.field.strength = clock.WIND[0] * 25.0
        wd.field.noise = 0.6
        wd.field.flow = 0.0
        temp_wind.append(wd)
    fs = cx.f0 - preroll(cx.sid)
    sim.frame_start, sim.frame_end = fs, cx.f1
    fast = cx.sid == "S15"
    for name, ob in todo.items():
        cm = ob.modifiers.new("Cloth", "CLOTH")
        st = cm.settings
        st.quality = 14 if fast else 7
        st.mass = 0.22 if name == "cape" else 0.12
        st.air_damping = 1.0
        st.tension_stiffness = 15.0
        st.compression_stiffness = 15.0
        st.shear_stiffness = 8.0
        st.bending_stiffness = 0.6 if name == "cape" else 0.2
        st.vertex_group_mass = "pin"
        st.pin_stiffness = 1.0
        cs = cm.collision_settings
        cs.use_collision = True
        cs.distance_min = 0.008
        cs.collision_quality = 3
        cs.use_self_collision = False
        cm.point_cache.frame_start = fs
        cm.point_cache.frame_end = cx.f1
    nfr = cx.f1 - cx.f0 + 1
    buf = {name: np.empty((nfr, len(ob.data.vertices), 3), np.float32) for name, ob in todo.items()}
    vl = sim.view_layers[0]
    pre_d = {name: [] for name in todo}
    for f in range(fs, cx.f1 + 1):
        sim.frame_set(f)
        dg = vl.depsgraph
        for name, ob in todo.items():
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            ev.to_mesh_clear()
            co = co.reshape(-1, 3)
            if f < cx.f0:
                cols = ob["pty_cols"]
                pre_d[name].append(co[-cols:].mean(0) - co[:cols].mean(0))
                continue
            buf[name][f - cx.f0] = co
    res = {}
    for name, ob in todo.items():
        a = buf[name]
        rows, cols = ob["pty_rows"], ob["pty_cols"]
        # settle check (motion review S06): the hem-minus-pin-row vector at f0 should match its mean over f20+
        dv = a[:, -cols:].mean(1) - a[:, :cols].mean(1)
        mref = dv[20:].mean(0) if len(dv) > 24 else dv.mean(0)
        dev = np.linalg.norm(dv - mref, axis=1)
        pdv = np.linalg.norm(np.array(pre_d[name]) - mref, axis=1) if pre_d[name] else np.zeros(1)
        log(f"{cx.sid}: {name} settle (m, hem vs pin row, rig space): pre-roll "
            f"{' '.join(f'{x:.2f}' for x in pdv[::8])} | f0..f12 {' '.join(f'{x:.2f}' for x in dev[:13])} | "
            f"mean over f20+ {dev[20:].mean() if len(dev) > 24 else 0.0:.3f}")
        pin = a[:, :cols, :].mean(1, keepdims=True)
        spread = np.linalg.norm(a - pin, axis=2).max()
        good = bool(np.isfinite(a).all() and spread < 3.0)
        if good:
            _write_pc2(paths[name], a)
        else:
            log(f"{cx.sid}: {name} cloth unstable (spread {spread:.2f}); fallback")
        res[name] = good
    for ob in proxies + temp_wind:
        bpy.data.objects.remove(ob, do_unlink=True)
    for ob in linked:
        if ob.name in sim.collection.objects:
            sim.collection.objects.unlink(ob)
    bpy.data.collections.remove(tmp)
    bpy.data.scenes.remove(sim)
    return res


# ================================================================ S15 dash afterimages
GHOST_LAGS = (2, 4, 6)
# motion review (S15 f1916-1920): the 0.6 lead ghost read as Ria while the real one vanished as an unlit silhouette
# against the King. Ghosts are now <= 0.3 and the lead one fades out over the last frames of the dash; the real
# Ria carries a faint blade-light rim (RIM), rising from f1910 to full at f1915 as she reaches the dark mass.
GHOST_ALPHA = (0.3, 0.2, 0.1)
GHOST_FADE0 = (-7, -2)          # Ghost_0 fades out over S15_DASH[1] + these frames (the others after the dash)
RIM = dict(on=(1910, 1915), off=(1927, 1945), col="#F2A64B", k=1.25, base=0.08, power=2.2)


def make_ghosts(cx, col):
    """PTY_RIA_Ghost_0..2: Ria's evaluated body, armour, cape and blade at f-2 / f-4 / f-6 during the S15
    dash (clock.S15_DASH) and a few frames after, as additive gold copies (alpha 0.6 / 0.4 / 0.2).
    All of Ria's meshes are baked once per frame in world space into one PC2 (constant topology); each
    ghost replays it through a Mesh Cache modifier offset by its lag."""
    sc = cx.ctx.scene
    a, b = clock.S15_DASH
    F0, F1 = a - max(GHOST_LAGS) - 1, b + 9
    obs = [ob for ob in bpy.data.objects if ob.name.startswith("PTY_RIA_") and ob.type == "MESH"
           and not ob.hide_render and "FaceShadow" not in ob.name and "Ghost" not in ob.name]
    frames = []
    faces = None
    t0 = time.time()
    for f in range(F0, F1 + 1):
        sc.frame_set(f)
        dg = bpy.context.evaluated_depsgraph_get()
        cos, fl, off = [], [], 0
        for ob in obs:
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            nv = len(me.vertices)
            co = np.empty(nv * 3, np.float32)
            me.vertices.foreach_get("co", co)
            co = co.reshape(-1, 3)
            Mw = np.array(ob.matrix_world, np.float32)
            cos.append(co @ Mw[:3, :3].T + Mw[:3, 3])
            if faces is None:
                for p in me.polygons:
                    fl.append([v + off for v in p.vertices])
            off += nv
            ev.to_mesh_clear()
        if faces is None:
            faces = fl
        frames.append(np.concatenate(cos, 0))
    nvs = {len(x) for x in frames}
    if len(nvs) != 1:
        log(f"S15 ghosts: topology changes over the dash ({sorted(nvs)}); skipped")
        return
    arr = np.stack(frames, 0)
    d = os.path.join(CACHE_DIR, "ghosts")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"S15_ria_ghost_{VERSION}.pc2")
    _write_pc2(path, arr)
    mat_g = cx.M["ghost"]

    def env_i(i, f):
        e0, e1 = (b + GHOST_FADE0[0], b + GHOST_FADE0[1]) if i == 0 else (b + 1, b + 8)
        return ss(a, a + 2, f) * (1.0 - ss(e0, e1, f))
    for i, (lag, alpha) in enumerate(zip(GHOST_LAGS, GHOST_ALPHA)):
        env = lambda f, i=i: env_i(i, f)   # noqa: E731
        me = bpy.data.meshes.new(f"PTY_RIA_Ghost_{i}")
        me.from_pydata(arr[0].tolist(), [], faces)
        me.materials.append(mat_g)
        me.shade_smooth()
        ob = core.new_object(f"PTY_RIA_Ghost_{i}", me, col)
        ob.visible_shadow = False
        mc = ob.modifiers.new("PTY_GhostCache", "MESH_CACHE")
        mc.cache_format = "PC2"
        mc.filepath = path
        mc.frame_start = float(F0 + lag)
        mc.time_mode = "FRAME"
        mc.play_mode = "SCENE"
        mc.deform_mode = "OVERWRITE"
        mc.interpolation = "LINEAR"
        ob["pty_ghost_a"] = 0.0
        for f in range(cx.f0, cx.f1 + 1):
            ob["pty_ghost_a"] = float(alpha * env(f))
            ob.keyframe_insert('["pty_ghost_a"]', frame=f)
        core.set_interp(ob, "LINEAR", '["pty_ghost_a"]')
        core.visible_between(ob, a, b + 8)
    sc.frame_set(cx.f0)
    log(f"S15 ghosts: {len(obs)} Ria meshes, {arr.shape[1]:,} verts x {arr.shape[0]} frames "
        f"(f{F0}-{F1}) baked in {time.time() - t0:.1f}s; lags {GHOST_LAGS}, alpha {GHOST_ALPHA}")


def ria_rim(cx):
    """S15: a faint warm rim on the real Ria (light spilled from the charged blade), so she reads against the dark
    King and castle during the end of the dash and the clash. Every material on Ria's meshes (not the blade) gets
    Emission(rim) added to its surface, weighted by the object property pty_rim, which only Ria's objects carry
    (Ine shares some materials; a missing object attribute reads 0)."""
    obs = [ob for ob in bpy.data.objects if ob.name.startswith("PTY_RIA_") and ob.type == "MESH"
           and "Ghost" not in ob.name and ob.name != "PTY_RIA_Dawnedge" and not ob.hide_render]
    mats = {m for ob in obs for m in ob.data.materials if m is not None and m.use_nodes and m.name not in ("PTY_M_Dawnedge", "PTY_M_Void")}
    E = 2.0 ** (-CFG["exposure"])
    for m in mats:
        nt = m.node_tree
        out = next((nd for nd in nt.nodes if nd.type == "OUTPUT_MATERIAL" and nd.is_active_output), None)
        if out is None or not out.inputs["Surface"].is_linked or nt.nodes.get("PTY_Rim") is not None:
            continue
        src = out.inputs["Surface"].links[0].from_socket
        n = core.Nodes(nt)
        lw = n.new("ShaderNodeLayerWeight", Blend=0.35)
        rim = n.math("POWER", lw.outputs["Facing"], RIM["power"])
        a = _attr(n, "pty_rim", "OBJECT")
        st = n.math("MULTIPLY", n.math("MULTIPLY", n.math("ADD", RIM["base"], rim), a), RIM["k"] * E)
        em = n.new("ShaderNodeEmission")
        em.name = "PTY_Rim"
        em.inputs["Color"].default_value = core.hex_rgba(RIM["col"])
        n.link(st, em.inputs["Strength"])
        add = n.new("ShaderNodeAddShader")
        n.link(src, add.inputs[0])
        n.link(em.outputs[0], add.inputs[1])
        n.link(add.outputs[0], out.inputs["Surface"])
    keys = Keys()
    for f in range(cx.f0, cx.f1 + 1):
        v = ss(*RIM["on"], f) * (1.0 - ss(*RIM["off"], f))
        for ob in obs:
            keys.put(ob, '["pty_rim"]', f, v)
    for ob in obs:
        ob["pty_rim"] = 0.0
    keys.flush()
    log(f"S15 rim: {len(obs)} Ria meshes, {len(mats)} materials, on f{RIM['on'][0]}-{RIM['on'][1]}, "
        f"off f{RIM['off'][0]}-{RIM['off'][1]}, k {RIM['k']}")


# ================================================================ S02 first-gold tip glint
GLINT = dict(f=(196, 204, 226, 236), arm=0.26, core=0.07, width=0.05)
GLINT_COL = ((1.0, 0.36, 0.0), 1.47, (1.0, 0.52, 0.0), 1.94)   # #F2B35B / #FFD27A after AgX (post-exposure linear)


def mat_glint(name="PTY_M_Glint"):
    """Alpha-mixed (not additive) gold star at the blade tip, so it reads #F2B35B -> #FFD27A even against the
    bright sky beside the sun. Object coords: radial mask 1 at the centre -> 0 at the arm ends."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = core.Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    tc = n.new("ShaderNodeTexCoord")
    ln = n.new("ShaderNodeVectorMath", props={"operation": "LENGTH"})
    n.link(tc.outputs["Object"], ln.inputs[0])
    r = n.math("MULTIPLY", ln.outputs["Value"], 1.0 / GLINT["arm"])
    k = n.math("SUBTRACT", 1.0, r, clamp_=True)
    k2 = n.math("POWER", k, 1.3)
    g = _attr(n, "pty_glint", "OBJECT")
    E = 2.0 ** (-CFG["exposure"])
    c0, s0, c1, s1 = GLINT_COL
    col = _mix(n, k, tuple(c0) + (1.0,), tuple(c1) + (1.0,))
    em = n.new("ShaderNodeEmission")
    n.link(col, em.inputs["Color"])
    n.link(n.math("MULTIPLY", n.math("ADD", s0, n.math("MULTIPLY", k, s1 - s0)), E), em.inputs["Strength"])
    tr = n.new("ShaderNodeBsdfTransparent")
    mx = n.new("ShaderNodeMixShader")
    n.link(n.math("MULTIPLY", n.math("MINIMUM", n.math("MULTIPLY", k2, 1.6), 1.0), g, clamp_=True), mx.inputs[0])
    n.link(tr.outputs[0], mx.inputs[1])
    n.link(em.outputs[0], mx.inputs[2])
    n.link(mx.outputs[0], out.inputs["Surface"])
    mat.surface_render_method = "BLENDED"
    mat.diffuse_color = (1.0, 0.7, 0.3, 0.5)
    return mat


def _cam_pos(shot, f):
    """Shot camera location (same interpolation as the integrator's cameras; no shake), for billboards."""
    keys = shot.keys
    lf = f - shot.f0
    if lf <= keys[0][0]:
        return Vector(keys[0][1])
    for (fa, la, _), (fb, lb, _) in zip(keys, keys[1:]):
        if fa <= lf <= fb:
            t = (lf - fa) / max(1, fb - fa)
            if shot.interp == "smooth":
                t = t * t * (3 - 2 * t)
            return Vector(la).lerp(Vector(lb), t)
    return Vector(keys[-1][1])


def make_glint(cx, col):
    """S02 (review r2): Dawnedge's first gold (c = 0.004) as a 4-point star at the tip over global f200-230,
    ~3x the old tip shimmer: two crossed tapered arms + a small core, billboarded to the shot camera."""
    sw = cx.props.get("sword")
    if sw is None:
        return None
    bm = bmesh.new()
    L, w, rc = GLINT["arm"], GLINT["width"], GLINT["core"]
    for ax in ((1.0, 0.0), (0.0, 1.0)):
        u = Vector((ax[0], ax[1], 0.0))
        v = Vector((-ax[1], ax[0], 0.0))
        vs = [bm.verts.new(p) for p in (u * L, v * w, -u * L, -v * w)]
        bm.faces.new(vs)
    segs = 16
    ring = [bm.verts.new((rc * math.cos(2 * math.pi * i / segs), rc * math.sin(2 * math.pi * i / segs), 0.001))
            for i in range(segs)]
    bm.faces.new(ring)
    ob = core.bmesh_object("PTY_RIA_TipGlint", bm, col, mat_glint())
    ob.visible_shadow = False
    for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter"):
        if hasattr(ob, attr):
            setattr(ob, attr, False)
    ob.rotation_mode = "QUATERNION"
    sc = cx.ctx.scene
    a0, a1, b0, b1 = GLINT["f"]
    keys = Keys()
    ob["pty_glint"] = 0.0
    for f in range(cx.f0, cx.f1 + 1):
        env = ss(a0, a1, f) * (1.0 - ss(b0, b1, f))
        tw = 0.82 + 0.18 * math.sin(2 * math.pi * f / 7.0) * math.sin(2 * math.pi * f / 11.0)
        if env > 0.0:
            sc.frame_set(f)
            tip = sw.ob.matrix_world @ Vector((0.0, 0.0, 1.0))
            d = (_cam_pos(cx.shot, f) - tip).normalized()
            q = d.to_track_quat("Z", "Y")
            q = q @ Quaternion(Vector((0, 0, 1)), math.radians(12.0))      # slight star tilt
            keys.put(ob, "location", f, tip + d * 0.03)
            keys.put(ob, "rotation_quaternion", f, q)
            keys.put(ob, "scale", f, Vector((1, 1, 1)) * (0.75 + 0.25 * env))
        else:
            keys.put(ob, "scale", f, Vector((0.001, 0.001, 0.001)))
        keys.put(ob, '["pty_glint"]', f, float(env * tw))
    keys.flush()
    sc.frame_set(cx.f0)
    core.visible_between(ob, a0, b1)
    log(f"S02 tip glint: star {2 * L:.2f} m over f{a0}-{b1} (peak f{a1}-{b0}), gold #F2B35B -> #FFD27A")
    return ob


# ================================================================ build
def _measure(cx):
    """Report the exact anchors from the keyed F-curves (what renders)."""
    sc = cx.ctx.scene
    out = []

    def mw(ob, f):
        sc.frame_set(f)
        return ob.matrix_world.copy()
    sid = cx.sid

    def turn_rate(ob, axis, fa, fb):
        """Largest per-frame turn (deg) of the object's local axis over global frames fa..fb."""
        prev, worst = None, (0.0, fa)
        for f in range(fa, fb + 1):
            v = (mw(ob, f).to_3x3() @ Vector(axis)).normalized()
            if prev is not None:
                a = math.degrees(prev.angle(v, 0.0))
                if a > worst[0]:
                    worst = (a, f)
            prev = v
        return worst
    if sid == "S02" and cx.props.get("sword"):
        ob = cx.props["sword"].ob
        a, f = turn_rate(ob, (0, 0, 1), cx.f0, cx.f0 + 40)
        tips = [mw(ob, f_) @ Vector((0, 0, 1.0)) for f_ in range(cx.f0 + 2, cx.f0 + 35)]
        out.append(f"S02 draw: blade turns at most {a:.1f} deg/frame (f{f}); tip speed max "
                   f"{max((b - a_).length for a_, b in zip(tips, tips[1:])):.2f} m/frame")
    if sid == "S14":
        st = cx.props.get("staff")
        if st:
            a, f = turn_rate(st.ob, (0, 1, 0), cx.f0 + 26, cx.f0 + 60)
            out.append(f"S14 lens swing: normal turns at most {a:.2f} deg/frame (f{f}) over local 26-60")
        for f in (clock.S14_RELAY[1], 1840):
            sw = cx.props.get("sword")
            if sw:
                tip = mw(sw.ob, f) @ Vector((0, 0, 1.0))
                out.append(f"S14 f{f} tip error {(tip - Vector(clock.S14_TIP)).length * 100:.2f} cm")
            if st:
                m = mw(st.ob, f)
                n_ = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
                n_fin = (Vector(clock.S14_TIP) - Vector(clock.S14_LENS)).normalized()
                out.append(f"S14 f{f} lens centre error {(m.translation - Vector(clock.S14_LENS)).length * 100:.2f} cm, "
                           f"normal off the tip line {math.degrees(n_.angle(n_fin, 0.0)):.3f} deg")
        f = 1840
        sw = cx.props.get("sword")
        if sw:
            tip = mw(sw.ob, f) @ Vector((0, 0, 1.0))
            out.append(f"S14 f{f} tip error {(tip - Vector(clock.S14_TIP)).length * 100:.2f} cm")
        if st:
            m = mw(st.ob, f)
            out.append(f"S14 f{f} lens centre error {(m.translation - Vector(clock.S14_LENS)).length * 100:.2f} cm, "
                       f"lens normal {tuple(round(c, 3) for c in (m.to_3x3() @ Vector((0, 1, 0))).normalized())}")
        sh = cx.props.get("shield")
        if sh:
            m = mw(sh.ob, f)
            nrm = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
            up = (m.to_3x3() @ Vector((0, 0, 1))).normalized()
            o = m.translation
            Sh = Vector(clock.S14_SHIELD)
            # point on the face centre line (x=0) nearest to Sh
            dz = (Sh - o).dot(up)
            p = o + up * dz
            out.append(f"S14 f{f} shield point error {(p - Sh).length * 100:.2f} cm, normal error "
                       f"{math.degrees(nrm.angle(Vector(clock.S14_SHIELD_NORMAL).normalized())):.3f} deg, bottom z "
                       f"{(o - up * SHIELD_H / 2).z:.3f}")
        # sun path west of the shield: y -3.0 +- 0.6, x < 2, below the ray to Sh
        dg = bpy.context.evaluated_depsgraph_get()
        hits = 0
        for ob in bpy.data.objects:
            if not ob.name.startswith("PTY_") or ob.type != "MESH" or ob.hide_render or ob.name == "PTY_GOR_Shield":
                continue
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            ev.to_mesh_clear()
            co = co.reshape(-1, 3)
            Mw = np.array(ob.matrix_world)
            wc = co @ Mw[:3, :3].T + Mw[:3, 3]
            zr = Sh.z + (Sh.x - wc[:, 0]) * math.tan(math.radians(clock.e(clock.m_at(f))))
            m_ = (wc[:, 0] < Sh.x - 0.08) & (np.abs(wc[:, 1] + 3.0) < 0.6) & (np.abs(wc[:, 2] - zr) < 0.6)
            if m_.any():
                hits += int(m_.sum())
                out.append(f"  sun path blocked by {ob.name} ({int(m_.sum())} verts)")
        out.append(f"S14 f{f} sun path clear: {hits == 0}")
    tip_frames = {"S09": (1150,), "S10": (1260, 1320), "S11": (1330, 1420, 1512), "S12": (1513, 1540)}.get(sid, ())
    for f in tip_frames:
        # shadow tips along the sun (+X): each shadow-casting vertex lands at x + z / tan(e) on the paving
        sc.frame_set(f)
        te = math.tan(math.radians(clock.e(clock.m_at(f))))
        dg = bpy.context.evaluated_depsgraph_get()
        best = {}
        for ob in bpy.data.objects:
            if not ob.name.startswith("PTY_") or ob.type != "MESH" or ob.hide_render or not ob.visible_shadow:
                continue
            key = ob.name[4:7] if "ShadowCap" not in ob.name else "RIA+cap"
            if key not in KEYS and key != "RIA+cap":
                continue
            ev = ob.evaluated_get(dg)
            me = ev.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            ev.to_mesh_clear()
            if not len(co):
                continue
            co = co.reshape(-1, 3)
            Mw = np.array(ob.matrix_world)
            wc = co @ Mw[:3, :3].T + Mw[:3, 3]
            tip = wc[:, 0] + wc[:, 2] / te
            i = int(np.argmax(tip))
            b = best.get(key)
            if b is None or tip[i] > b[0]:
                best[key] = (float(tip[i]), ob.name, float(wc[:, 2].max()), float(wc[i, 1]))
            else:
                best[key] = (b[0], b[1], max(b[2], float(wc[:, 2].max())), b[3])
        out.append(f"{sid} f{f} shadow tips (hem X {clock.CLOAK_FRONT_X}): " + ", ".join(
            f"{k} {v[0]:.2f} (y {v[3]:.2f}, by {v[1][4:]}, top z {v[2]:.3f})" for k, v in sorted(best.items())))
    if sid == "S06":
        bw = cx.props.get("bow")
        if bw:
            for f in (clock.S06_FLARE_FRAME - 3, clock.S06_FLARE_FRAME):
                m = mw(bw.ob, f)
                aim = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
                to = (Vector(clock.S06_FLARE) - m.translation).normalized()
                out.append(f"S06 f{f} Ine's bow aim vs the flare point {tuple(clock.S06_FLARE)}: "
                           f"{math.degrees(aim.angle(to)):.2f} deg")
    if sid == "S07":
        f = 900
        sh = cx.props.get("shield")
        if sh:
            m = mw(sh.ob, f)
            nrm = (m.to_3x3() @ Vector((0, 1, 0))).normalized()
            out.append(f"S07 f{f} shield centre error {(m.translation - Vector(clock.S07_SHIELD)).length * 100:.2f} cm, "
                       f"normal error {math.degrees(nrm.angle(Vector(clock.S07_SHIELD_NORMAL).normalized())):.3f} deg")
    if sid == "S15":
        f = 1921
        sw = cx.props.get("sword")
        if sw:
            m = mw(sw.ob, f)
            a, b = m.translation, m @ Vector((0, 0, 1.0))
            C = Vector(clock.S15_CLASH)
            t = max(0.0, min(1.0, (C - a).dot(b - a) / (b - a).length_squared))
            out.append(f"S15 f{f} blade-to-clash distance {((a + (b - a) * t) - C).length * 100:.2f} cm (along blade {t:.2f})")
    sc.frame_set(cx.f0)
    for line in out:
        log(line)
    return out


def build(ctx):
    sid = ctx.shot_id
    if sid not in SHOT_FN:
        log(f"{sid}: party not in this shot")
        return
    t0 = time.time()
    act = ctx.shot.act
    CFG.update(sid=sid, exposure=float(ctx.scene.view_settings.exposure), act=act,
               hor=(ctx.reg.get("look") or {}).get("fog", shots.ACTS[act]["fog"]), zen=ZENITH[act],
               sky_gain=SKY_GAIN[act], raytrace=bool(getattr(ctx.scene.eevee, "use_raytracing", ctx.shot.raytrace)))
    col = core.collection("PARTY")
    M = materials()
    present = PRESENT.get(sid, KEYS)
    chars, props = {}, {}
    cloth = {}
    for k in present:
        rig, body = load_base(k, col)
        rd = Rig(k, rig, body)
        info = BodyInfo(rd)
        rd.chest_box = info.box(("chest",))
        rd.head_c, rd.head_r = head_dims(info)
        DRESS[k](rd, info, col, M)
        rig.scale = (rd.s, rd.s, rd.s)
        if k == "RIA":
            top, dsc = rd.sheath
            Rb = ARM_FROM_BODY
            A = Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Diagonal((rd.s, rd.s, rd.s, 1.0))
            g_arm = top - dsc * (0.03 / rd.s)
            loc_b = A @ g_arm
            d_b = (Rb.inverted() @ dsc).normalized()
            R = basis_zx(d_b, Vector((0.0, 1.0, 0.0)))
            rd.sheath_body = (loc_b + Vector((0, 0, -0.012)), R.to_quaternion())
            rd.sheath_b = (loc_b, d_b)
            cloth["cape"] = make_cape(rd, info, col, M)
            if sid in ("S10", "S11", "S12"):
                ria_shadow_cap(rd, col)
        if k == "GOR":
            rd.shield_back = gor_back_rest(rd)
        if k == "SIE":
            cloth["veil"] = make_veil(rd, col, M)
        if k == "INE":
            cloth["tail"] = make_tail(rd, col, M)
            _, cmax, _ = rd.chest_box
            qa = Vector((-0.32, 0.12, 1.0)).normalized()
            qc = Vector((0.0, cmax.y + 0.07, rd.h["spine02"].z + 0.02))
            rd.quiver = (qc - qa * 0.3 / rd.s, qc + qa * 0.3 / rd.s)
        chars[k] = rd
    if "RIA" in chars:
        props["sword"] = make_sword(col, M)
    if "GOR" in chars:
        props["shield"] = make_shield(col, M)
    if "SIE" in chars:
        props["staff"] = make_staff(col, M)
    if "INE" in chars:
        props["bow"] = make_bow(col, M)
    t1 = time.time()
    cx = Cx(ctx, chars, props, M)
    cx.cloth = cloth
    cx.measure_frames = set()
    cx.measured = {}
    animate(cx)
    t2 = time.time()
    # Siel's staff / ring and the lens cast no shadow in the long-shadow plaza shots (keeps the four
    # black fingers of BIBLE 2.5 readable; see report)
    if "staff" in props and sid in ("S09", "S10", "S11", "S12", "S13"):
        props["staff"].ob.visible_shadow = False
    for rd in chars.values():
        res = ", ".join(f"{k} {v * 100:.1f}" for k, v in sorted(rd.resid.items()) if v > 0.005)
        if res:
            log(f"{sid} {rd.key} IK reach shortfall (cm, max over shot): {res}")
    cloth_stage(cx)
    if sid == "S15" and "RIA" in chars:
        make_ghosts(cx, col)
        ria_rim(cx)
    if sid == "S02" and "RIA" in chars:
        make_glint(cx, col)
    t3 = time.time()
    _measure(cx)
    if os.environ.get("PTY_SILHOUETTE"):        # test only: BIBLE 6.1.7 black-silhouette check
        blk = core.material("PTY_M_Silhouette", "#000000", rough=1.0, specular=0.0)
        for ob in bpy.data.objects:
            if ob.name.startswith("PTY_") and ob.type == "MESH":
                ob.data.materials.clear()
                ob.data.materials.append(blk)
                ob.visible_shadow = False
        log("PTY_SILHOUETTE: party rendered as black shapes")
    log(f"{sid}: party {sorted(chars)} built: dress {t1 - t0:.1f}s, animate {t2 - t1:.1f}s, cloth {t3 - t2:.1f}s, "
        f"total {time.time() - t0:.1f}s")

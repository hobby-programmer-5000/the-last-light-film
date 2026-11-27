"""film/demonking.py — Seluan, the Demon King: collection `KING`, prefix `DK_` (BIBLE §6.2, shots S09–S15).

A 7.2 m living lantern. Everything is built in world coordinates in the rest pose (facing -X, the party)
and moved by per-frame keyed delta transforms (rest = identity), so geometry, hooks and parents never need
inverse matrices:

  DK_Rig_*      empties (torso, head, arm segments, hands) keyed every frame from pose(f)
  DK_Body       Skin-modifier skeleton (hooks -> Skin -> Subsurf 2): "wick" body; r5 thicker arms, and the
                legs (below the hips) a paler charred grey with dense vertical violet cracks so they read in the
                robe's split
  DK_Vambrace_* r5: iron forearm guards (rib iron, violet rims) parented to the forearm empties
  DK_Fingers_*  0.6 m rigid finger segments (three per finger) parented to the hand empties
  DK_Robe       pleated under-robe split in front from the chest down (r3; r5 fully open, 1.2 m, from the hips
                down, its edges no longer drawing a glowing pointed arch) so the legs show; its pooled front
                hem stays the shadow-contact line X = 54.0 (Y -1.5..+1.5)
  DK_Cloak      cape from the neck yoke over the 4 m shoulder ring (sloping shoulders, r3; r4 a bell that keeps
                widening from the shoulders to ~6 m at the ground, not straight sides) to a 9 m hem
                trailing to X = 64.5; low-res cloth (40x60) baked per shot into a PC2 file
                build/cache/demonking/cloth/<shot>/ (Mesh Cache modifier on later builds) + GN slate scales
                (3,200, fixed seed, tilt ripple running down at 2 m/s)
  DK_Mantle     high collar: 6 flat iron ribs flaring ~34 deg out over the shoulders to 4.6 m (r3), 0.44 m clear
                of the head cage, tips turned back in like the castle's ribs (r4: free spikes read as a crown),
                dark webbing over their lower part (DK_CollarWeb), yoke, low bronze band; r5 blades 0.34 -> 0.24 m
  DK_ShadowProxy shadow-only sheet filling the collar + head outline for the gate fire (r3): no camera/diffuse/
                glossy rays, back faces cast no (sun) shadow, excluded from DK_HeadFire's blockers. r5 A/B in S13:
                it is what darkens the party (without it Gorvan's front reads ~(7,55,147)); at draft shadow tracing
                (6 steps) a little gate light still leaks onto the mirror shield, at 16 steps (final) none does
  DK_HeadCage   hexagonal iron lantern head (1.4 x 1.0); DK_HeadFlame (6 cards) + DK_HeadCore (volume 0.8 m)
  DK_HeadFire   the King's only light: point, shadows on, power breathing with clock.pulse(f, 'head')
  DK_Staff      twisted 9 m lantern pole in the right hand with a bracket; chain ring at clock.STAFF_HEAD
  DK_Censer     miniature lantern on a 24-link chain swinging by clock.censer_angle; cut in S15
  DK_Ward       violet ward arcs, r 6 m in front of the King, lit while clock.ward_on(f); collapse in S15

S09: the King condenses bottom-up with clock.king_presence(f) (GN reveal height keyed on every mesh).
S11: 8 deg head tilt. S12: right arm (with the staff) raised ~100 deg out to his right, clock.HALT_START + 0..36
(r5: the fist ends ~2.0 m outside the shoulder line, ~2.2 m clear of the outline in the S12 frame). r4: both arms hang outside the bell with the claws at mid-thigh, the
staff is planted ~0.5-1.3 m outside the cloak on +Y, slate scales are flat plates with little jitter, low specular
and a trace of sheen (the 10-25x light on vertical cloak faces made them glint white / rim like velvet).
S15: chain cut f1895, censer lands f1915, wards collapse, staff lowered to block at clock.S15_CLASH at f1921.
Test-only env switches (never set in film builds): DK_DEBUG_GATE=1 (gate-key stand-in when castle is absent),
DK_DEBUG_HEADFIRE=<k> (head fire x k, to inspect its shadows / the proxy's light link), DK_DEBUG_NOPROXY=1 (proxy casts
no shadow), DK_DEBUG_PROXYWIDEN=<k>, DK_DEBUG_SHQ=1|steps|res (final-quality shadow tracing in a draft still),
DK_DEBUG_NOSCALES=1 (bare cloak cloth), DK_DEBUG_HIDE=<name prefixes> (hide King objects to identify a shape).
r5 scales: one tone per plate, faint strata (the fine strata read as terry cloth), and no specular/sheen/rim glow on
plates seen edge-on or from inside (the gate fire grazing the cloak's left side drew S15's pale 'blade').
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

VERSION = "v5"
CLOTH_VERSION = "c10"         # bump to invalidate cloth bakes (r4: bell flare from the shoulders down)
KING_SHOTS = ("S09", "S10", "S11", "S12", "S13", "S14", "S15")
CACHE_DIR = os.path.join(core.CACHE, "demonking")
FPS = core.FPS
N_SCALES = 3200
NU, NV = 40, 60               # cloth grid (columns across, rows down)


def log(msg):
    print(f"[demonking] {msg}", flush=True)


# ================================================================ anatomy (rest pose, world coordinates)
AX = Vector((55.12, 0.0, 0.0))          # body axis in plan (root is clock.KING_ROOT = (55, 0))
L_UP, L_FO = 1.25, 1.20                 # upper arm, forearm (+ palm 0.35 + fingers 0.6 = 3.4 m)
S_R = Vector((54.95, 1.50, 5.02))       # right shoulder (+Y side; the King faces -X)
S_L = Vector((54.95, -1.50, 5.02))
POLE_R = Vector((0.25, 1.0, -0.3))      # r3: elbows point out (and a little back): the arms leave the cloak
POLE_L = Vector((0.35, -1.0, -0.3))
NECK_PIVOT = Vector((55.12, 0.0, 5.38))
CHEST_C = Vector((55.12, 0.0, 4.5))
HEAD_C = Vector((55.12, 0.0, 6.22))     # flame centre
HEAD_Z0, HEAD_Z1 = 5.64, 7.02           # cage bottom / top (1.38 m) + finial to 7.2
W_L0 = Vector((54.50, -2.78, 3.05))     # left wrist: r4 held out from the bell cloak, claw at mid-thigh

# staff (r3): planted ~1.2 m outside the cloak on the +Y side, gripped by the right claw at thigh height, the
# arm reaching out of the cloak; a crook-like bracket carries the chain ring exactly at clock.STAFF_HEAD
G0 = Vector((54.30, 3.15, 3.05))        # grip centre on the shaft axis (r4: further out, clear of the bell)
D0 = Vector((-0.30, -0.14, 1.0)).normalized()      # leans forward/in: foot out at y~3.6, top towards the censer
JUNC_Z = 7.35                           # bracket junction height (the chain ring hangs at z 7.0)
STAFF_BELOW = G0.z / D0.z               # grip -> foot (foot on the ground)
STAFF_ABOVE = (JUNC_Z - G0.z) / D0.z    # grip -> bracket junction
FINIAL = 1.40                           # shaft + finial = 8.75 m
PIVOT0 = Vector(clock.STAFF_HEAD)       # chain top (51, 2, 7)
CHAIN_N = 24
CENSER_HALF = 0.6                       # censer is 1.2 m tall; its centre hangs 3.0 m below the pivot
CHAIN_PITCH = (3.0 - CENSER_HALF) / CHAIN_N
CUT_LINK = 10                           # links >= 10 fall (arrow hits 1.0 m below the pivot)


def _perp(v, axis):
    return (v - axis * v.dot(axis)).normalized()


E1 = _perp(S_R - G0, D0)                # from the shaft towards the wrist
E2 = D0.cross(E1)
W_R0 = G0 + E1 * 0.42                   # right wrist
K_R0 = G0 + E1 * 0.17                   # right knuckles (fist wraps the shaft)

# choreography
S11, S12, S15 = shots.SHOTS["S11"], shots.SHOTS["S12"], shots.SHOTS["S15"]
TILT = (S11.f0 + 40, S11.f0 + 100)      # 2.5 s head tilt
RAISE = (clock.HALT_START, clock.HALT_START + 36)      # 1.5 s hand raise (global 1537-1573), starts the halt
BLOCK = (clock.S15_STRIKE - 36, clock.S15_STRIKE)   # 1885 -> 1921
F_CUT = clock.S15_ARROW["f_cut"]        # 1895
F_LAND = clock.S15_CENSER_LAND          # 1915
# S12 (r3): the right arm rises ~100 deg from hanging, out to his right and a little forward, so the claw clears
# the cloak by > 1.5 m; the staff comes up with it, held upright in the fist.
ARM_UP_DIR = Vector((-0.15, 0.98, 0.17)).normalized()      # r5: 100 deg, the fist ~1.7 m clear of the S12 outline
W_UP = S_R + ARM_UP_DIR * 2.38
D_UP = Vector((-0.06, 0.10, 1.0)).normalized()


def _grip_for_wrist(W, D):
    """Grip point on the shaft (direction D) whose wrist (0.42 m towards the shoulder) lands on W."""
    G = W.copy()
    for _ in range(8):
        G = W - _perp(S_R - G, D) * 0.42
    return G


G_UP = _grip_for_wrist(W_UP, D_UP)
C15 = Vector(clock.S15_CLASH)
D_BLK = (Vector((53.6, 2.4, 4.6)) - C15).normalized()   # staff lowered diagonally across his front
G_BLK = C15 + D_BLK * (STAFF_BELOW - 0.55)              # the shaft passes exactly through the clash point


def _staff_q(G, D):
    """Rotation taking the rest shaft D0 to D, twisted about D so the wrist stays on the shoulder side."""
    q1 = D0.rotation_difference(D)
    e = q1 @ E1
    tgt = _perp(S_R - G, D)
    ang = math.atan2(e.cross(tgt).dot(D), e.dot(tgt))
    return Quaternion(D, ang) @ q1


Q_UP = _staff_q(G_UP, D_UP)
Q_BLK = _staff_q(G_BLK, D_BLK)


def _ss(e0, e1, x):
    return core.smoothstep(e0, e1, x)


def staff_delta(f):
    """Delta transform of the staff (and the right fist) from the rest pose at global frame f."""
    q, g = Quaternion(), G0.copy()
    if S12.f0 <= f <= S12.f1:
        k = _ss(RAISE[0], RAISE[1], f)
        q, g = Quaternion().slerp(Q_UP, k), G0.lerp(G_UP, k)
    elif S15.f0 <= f <= S15.f1:
        t = core.clamp((f - BLOCK[0]) / float(BLOCK[1] - BLOCK[0]))
        s = t ** 2.4                     # very slow start: the chain is still where the arrow aims at f1895
        k = s * s * (3 - 2 * s)
        q, g = Quaternion().slerp(Q_BLK, k), G0.lerp(G_BLK, k)
        if f > BLOCK[1]:                 # the blade's impact pushes the shaft back, damped
            dt = (f - BLOCK[1]) / FPS
            g = g + Vector((0.10, 0.02, -0.02)) * math.exp(-dt * 3.0) * math.sin(min(dt * 9.0, math.pi * 0.5))
    return Matrix.Translation(g) @ q.to_matrix().to_4x4() @ Matrix.Translation(-G0)


def torso_delta(f):
    s = 1.0 + 0.01 * math.sin(2 * math.pi * 0.2 * f / FPS)          # 0.2 Hz, 1 % chest breathing
    return Matrix.Translation(CHEST_C) @ Matrix.Diagonal((s, s, s, 1.0)) @ Matrix.Translation(-CHEST_C)


def head_angle(f):
    if S11.f0 <= f <= S11.f1:
        return math.radians(8.0) * _ss(TILT[0], TILT[1], f)
    if S12.f0 <= f <= S12.f1:
        return math.radians(8.0)
    if S15.f0 <= f <= S15.f1:
        return math.radians(5.0) * _ss(BLOCK[0], BLOCK[1], f)
    return 0.0


HEAD_AXIS = Vector((0.35, -1.0, 0.0)).normalized()   # forward nod with a slight roll


def head_delta(f):
    r = Matrix.Rotation(head_angle(f), 4, HEAD_AXIS)
    return torso_delta(f) @ Matrix.Translation(NECK_PIVOT) @ r @ Matrix.Translation(-NECK_PIVOT)


def _ik(S, W, pole):
    d = W - S
    dist = min(d.length, L_UP + L_FO - 1e-3)
    dn = d.normalized()
    a = (L_UP ** 2 - L_FO ** 2 + dist ** 2) / (2 * dist)
    h = math.sqrt(max(L_UP ** 2 - a * a, 0.0))
    pp = _perp(pole, dn)
    return S + dn * a + pp * h, S + dn * dist, d.length > L_UP + L_FO


def _frame(origin, ydir, pole):
    y = ydir.normalized()
    x = y.cross(pole).normalized()
    z = x.cross(y)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = origin
    return m


E_R0, _, _ = _ik(S_R, W_R0, POLE_R)
E_L0, _, _ = _ik(S_L, W_L0, POLE_L)
F_RUP0 = _frame(S_R, E_R0 - S_R, POLE_R).inverted()
F_RFO0 = _frame(E_R0, W_R0 - E_R0, POLE_R).inverted()
F_LUP0 = _frame(S_L, E_L0 - S_L, POLE_L).inverted()
F_LFO0 = _frame(E_L0, W_L0 - E_L0, POLE_L).inverted()
K_L0 = W_L0 + (W_L0 - E_L0).normalized() * 0.33


def pose(f):
    """dict of rig name -> delta Matrix (rest = identity) at global frame f."""
    P = {"torso": torso_delta(f), "head": head_delta(f)}
    ds = staff_delta(f)
    P["staff"] = ds
    P["r_hand"] = ds
    w = ds @ W_R0
    e, w2, bad = _ik(S_R, w, POLE_R)
    if bad:
        log(f"WARN right arm overstretched at f{f}")
    P["r_up"] = _frame(S_R, e - S_R, POLE_R) @ F_RUP0
    P["r_fo"] = _frame(e, w2 - e, POLE_R) @ F_RFO0
    e, w2, _ = _ik(S_L, W_L0, POLE_L)
    P["l_up"] = _frame(S_L, e - S_L, POLE_L) @ F_LUP0
    P["l_fo"] = _frame(e, w2 - e, POLE_L) @ F_LFO0
    P["l_hand"] = P["l_fo"]
    return P


def pivot_at(f):
    return staff_delta(f) @ PIVOT0


# ================================================================ small utilities
def _key(idb, path, frames, vals, index=-1, interp="LINEAR"):
    """One key per frame, fast (foreach_set)."""
    frames = list(frames)
    vals = [float(v) for v in vals]
    if index >= 0:
        idb.keyframe_insert(path, index=index, frame=frames[0])
    else:
        idb.keyframe_insert(path, frame=frames[0])
    fc = None
    for c in core.fcurves_of(idb):
        if c.data_path == path and (index < 0 or c.array_index == index):
            fc = c
    if fc is None:
        raise RuntimeError(f"no fcurve for {getattr(idb, 'name', idb)}.{path}[{index}]")
    kps = fc.keyframe_points
    n = len(frames)
    if len(kps) < n:
        kps.add(n - len(kps))
    co = np.empty(2 * n, dtype=np.float32)
    co[0::2] = frames
    co[1::2] = vals
    kps.foreach_set("co", co)
    for kp in kps:
        kp.interpolation = interp
    fc.update()
    return fc


def _key_matrix(ob, frames, mats, scale=False):
    locs, quats, scls = [], [], []
    prev = None
    for m in mats:
        loc, q, s = m.decompose()
        if prev is not None and prev.dot(q) < 0:
            q = -q
        prev = q
        locs.append(loc)
        quats.append(q)
        scls.append(s)
    ob.rotation_mode = "QUATERNION"
    for i in range(3):
        _key(ob, "location", frames, [v[i] for v in locs], index=i)
    for i in range(4):
        _key(ob, "rotation_quaternion", frames, [q[i] for q in quats], index=i)
    if scale:
        for i in range(3):
            _key(ob, "scale", frames, [s[i] for s in scls], index=i)


def _key_visible(ob, f_on, frames):
    """Hidden before global frame f_on (constant keys)."""
    vals = [0.0 if f >= f_on else 1.0 for f in frames]
    _key(ob, "hide_render", frames, vals, interp="CONSTANT")
    _key(ob, "hide_viewport", frames, vals, interp="CONSTANT")


def _avail(s):
    if getattr(s, "is_unavailable", False):
        return False
    return getattr(s, "enabled", True)


def _sock(coll, *names, i=0):
    for nm in names:
        c = [s for s in coll if s.name == nm and _avail(s)]
        if len(c) > i:
            return c[i]
    raise KeyError(f"no socket {names} in {[s.name for s in coll]}")


class _G:
    """Small node-tree builder for geometry and shader trees."""

    def __init__(self, tree):
        self.t = tree

    def n(self, idname, **props):
        node = self.t.nodes.new(idname)
        for k, v in props.items():
            setattr(node, k, v)
        return node

    def L(self, a, b):
        self.t.links.new(a, b)

    def feed(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.L(v, sock)
        else:
            sock.default_value = v

    def math(self, op, a, b=None, c=None, clamp=False):
        m = self.n("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.feed(m.inputs[0], a)
        if b is not None:
            self.feed(m.inputs[1], b)
        if c is not None:
            self.feed(m.inputs[2], c)
        return m.outputs[0]

    def vmath(self, op, a, b=None, scale=None):
        m = self.n("ShaderNodeVectorMath", operation=op)
        self.feed(m.inputs[0], a)
        if b is not None:
            self.feed(m.inputs[1], b)
        if scale is not None:
            self.feed(_sock(m.inputs, "Scale"), scale)
        if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE"):
            return _sock(m.outputs, "Value")
        return _sock(m.outputs, "Vector")

    def sep(self, v):
        s = self.n("ShaderNodeSeparateXYZ")
        self.feed(s.inputs[0], v)
        return s.outputs[0], s.outputs[1], s.outputs[2]

    def comb(self, x, y, z):
        c = self.n("ShaderNodeCombineXYZ")
        for i, v in enumerate((x, y, z)):
            self.feed(c.inputs[i], v)
        return c.outputs[0]

    def maprange(self, v, a, b, c=0.0, d=1.0, interp="LINEAR", clamp=True):
        m = self.n("ShaderNodeMapRange", data_type="FLOAT", interpolation_type=interp, clamp=clamp)
        for i, x in enumerate((v, a, b, c, d)):
            self.feed(m.inputs[i], x)
        return _sock(m.outputs, "Result")

    def noise(self, vec, scale, detail=2.0, rough=0.5):
        nz = self.n("ShaderNodeTexNoise")
        if vec is not None:
            self.feed(_sock(nz.inputs, "Vector"), vec)
        _sock(nz.inputs, "Scale").default_value = scale
        _sock(nz.inputs, "Detail").default_value = detail
        _sock(nz.inputs, "Roughness").default_value = rough
        return _sock(nz.outputs, "Factor", "Fac")

    def attr(self, name, kind="GEOMETRY"):
        a = self.n("ShaderNodeAttribute", attribute_type=kind, attribute_name=name)
        return _sock(a.outputs, "Factor", "Fac")

    def mix(self, fac, a, b):
        m = self.n("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
        self.feed(m.inputs[0], fac)
        self.feed(m.inputs[6], a)
        self.feed(m.inputs[7], b)
        return m.outputs[2]

    def value(self, v, name):
        nd = self.n("ShaderNodeValue")
        nd.name = nd.label = name
        nd.outputs[0].default_value = v
        return nd


H = core.hex_rgba
VIOLET = H("#7A4BD1")
FLAME = H("#9B6BFF")
CORE = H("#E6D6FF")


# ================================================================ materials
def _new_mat(name):
    m = bpy.data.materials.get(name)
    if m:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.node_tree.nodes.clear()
    return m, _G(m.node_tree)


def _principled(g, base, rough, metal=0.0, emis_col=None, emis_str=None, normal=None, spec=0.5):
    b = g.n("ShaderNodeBsdfPrincipled")
    g.feed(b.inputs["Base Color"], base)
    g.feed(b.inputs["Roughness"], rough)
    g.feed(b.inputs["Metallic"], metal)
    if "Specular IOR Level" in b.inputs:
        b.inputs["Specular IOR Level"].default_value = spec
    if emis_col is not None:
        g.feed(b.inputs["Emission Color"], emis_col)
        g.feed(b.inputs["Emission Strength"], emis_str)
    if normal is not None:
        g.L(normal, b.inputs["Normal"])
    return b


def _bump(g, height, strength, distance=0.02):
    bp = g.n("ShaderNodeBump")
    bp.inputs["Strength"].default_value = strength
    bp.inputs["Distance"].default_value = distance
    g.L(height, bp.inputs["Height"])
    return bp.outputs["Normal"]


def _front_glow(g, base_strength):
    """S09 condensation front: 'dk_front' attribute written by the reveal GN (0 elsewhere)."""
    fr = g.attr("dk_front")
    fr2 = g.math("POWER", fr, 2.0)
    return g.math("ADD", base_strength, g.math("MULTIPLY", fr2, 9.0))


def _out(g, shader, volume=None):
    o = g.n("ShaderNodeOutputMaterial")
    if shader is not None:
        g.L(shader, o.inputs["Surface"])
    if volume is not None:
        g.L(volume, o.inputs["Volume"])


def _drain(g, col):
    """Colour-drain aura on the King's own materials (BIBLE 6.2): saturation 0.6 inside 8 m of DK_Root."""
    hs = g.n("ShaderNodeHueSaturation")
    hs.inputs["Saturation"].default_value = 0.6
    g.feed(hs.inputs["Color"], col)
    return hs.outputs["Color"]


def mat_iron(name="DK_M_Iron", heat=False):
    m, g = _new_mat(name)
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    n1 = g.noise(obj, 2.5, 6.0, 0.6)
    n2 = g.noise(obj, 11.0, 4.0, 0.55)
    base = g.mix(g.math("POWER", n1, 2.2), H("#0E0D10"), H("#241A18"))     # soot iron -> rust bloom
    base = _drain(g, base)
    rough = g.maprange(n2, 0.0, 1.0, 0.58, 0.85)
    nrm = _bump(g, g.noise(obj, 45.0, 3.0), 0.25)
    inner = g.attr("dk_inner")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    breathe = g.math("MULTIPLY_ADD", pulse, 0.45, 0.55)
    seam = g.math("MULTIPLY", g.math("POWER", inner, 3.0), g.math("MULTIPLY", breathe, 2.2))
    strength = seam
    col = VIOLET
    if heat:   # bars nearest the flame glow faintly hot-violet
        d = g.vmath("DISTANCE", obj, tuple(HEAD_C))
        h = g.maprange(d, 0.75, 0.35, 0.0, 1.0, "SMOOTHSTEP")
        strength = g.math("ADD", strength, g.math("MULTIPLY", h, g.math("MULTIPLY", breathe, 1.6)))
        col = g.mix(h, VIOLET, FLAME)
    strength = _front_glow(g, strength)
    b = _principled(g, base, rough, 0.35, col, strength, nrm, spec=0.25)
    _out(g, b.outputs[0])
    return m


def mat_rib():
    """Collar ribs (r3): soot iron (no rust, so they do not read as wood or antler) with a violet #7A4BD1 seam
    (~1.5) on the broad faces of each blade and a violet edge glow where the blade turns away from the eye, so
    the flared ribs read against the sky and the gate."""
    m, g = _new_mat("DK_M_RibIron")
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    n1 = g.noise(obj, 2.5, 6.0, 0.6)
    n2 = g.noise(obj, 11.0, 4.0, 0.55)
    base = _drain(g, g.mix(g.math("POWER", n1, 2.2), H("#0A090D"), H("#17141C")))     # no rust: not wood/antler
    rough = g.maprange(n2, 0.0, 1.0, 0.5, 0.78)
    nrm = _bump(g, g.noise(obj, 45.0, 3.0), 0.25)
    seam = g.maprange(g.attr("dk_inner"), 0.72, 0.86, 0.0, 1.0, "SMOOTHSTEP")     # broad faces of the blades
    lw = g.n("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.5
    rim = g.maprange(_sock(lw.outputs, "Facing"), 0.55, 0.9, 0.0, 1.0, "SMOOTHSTEP")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    breathe = g.math("MULTIPLY_ADD", pulse, 0.45, 0.55)
    em = g.math("ADD", 0.25, g.math("ADD", g.math("MULTIPLY", seam, 1.5), g.math("MULTIPLY", rim, 1.0)))
    em = g.math("MULTIPLY", em, breathe)
    b = _principled(g, base, rough, 0.35, VIOLET, _front_glow(g, em), nrm, spec=0.3)
    _out(g, b.outputs[0])
    return m


def mat_shadow_proxy():
    """Shadow-only stand-in material: opaque; its back faces cast no shadow (EEVEE shadow backface culling), so the
    proxy (normals towards the gate) shadows the gate fire but never the low sun coming from the other side."""
    m, g = _new_mat("DK_M_ShadowProxy")
    b = g.n("ShaderNodeBsdfDiffuse")
    b.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    _out(g, b.outputs[0])
    flags = {}
    for attr in ("use_backface_culling", "use_backface_culling_shadow"):
        if hasattr(m, attr):
            setattr(m, attr, True)
            flags[attr] = getattr(m, attr)
    log(f"shadow proxy material culling flags {flags}")
    return m


def mat_bronze():
    m, g = _new_mat("DK_M_Bronze")
    obj = g.n("ShaderNodeTexCoord").outputs["Object"]
    n1 = g.noise(obj, 6.0, 5.0, 0.6)
    pat = g.maprange(n1, 0.55, 0.7, 0.0, 1.0, "SMOOTHSTEP")
    base = g.mix(pat, H("#3A2B18"), H("#1C3530"))
    rough = g.maprange(pat, 0.0, 1.0, 0.5, 0.8)
    metal = g.maprange(pat, 0.0, 1.0, 0.85, 0.2)
    b = _principled(g, base, rough, metal, VIOLET, _front_glow(g, 0.0))
    _out(g, b.outputs[0])
    return m


def mat_wick():
    """The body: a charred wick with violet fire running in its fibres."""
    m, g = _new_mat("DK_M_Wick")
    obj = g.n("ShaderNodeTexCoord").outputs["Object"]
    wave = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z", wave_profile="SIN")
    g.feed(_sock(wave.inputs, "Vector"), obj)
    _sock(wave.inputs, "Scale").default_value = 2.2
    _sock(wave.inputs, "Distortion").default_value = 9.0
    _sock(wave.inputs, "Detail").default_value = 3.0
    wv = _sock(wave.outputs, "Factor", "Fac")
    fib = g.maprange(wv, 0.86, 0.98, 0.0, 1.0, "SMOOTHSTEP")
    msk = g.maprange(g.noise(obj, 1.3, 2.0), 0.45, 0.65, 0.0, 1.0)
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    # r5 (D3): the 3.2 m legs must read in the robe's front split (S09/S15 read it as a dark 'doorway'): below the
    # hips the wick is a paler charred grey and its violet fibres run denser and brighter, so two veined columns
    # stand out against the black lining
    xx, yy, zz = g.sep(obj)
    leg = g.math("MULTIPLY", g.maprange(zz, 3.25, 2.85, 0.0, 1.0, "SMOOTHSTEP"),
                 g.maprange(g.math("ABSOLUTE", yy), 1.2, 0.95, 0.0, 1.0, "SMOOTHSTEP"))     # legs only, not the hands
    # long vertical cracks (noise stretched along z; the wick's ring bands read as striped tights on the legs)
    nl = g.noise(g.comb(g.math("MULTIPLY", xx, 5.0), g.math("MULTIPLY", yy, 5.0), g.math("MULTIPLY", zz, 0.7)),
                 1.0, 3.0, 0.55)
    fib_leg = g.maprange(g.math("ABSOLUTE", g.math("SUBTRACT", nl, 0.5)), 0.045, 0.0, 0.0, 1.0, "SMOOTHSTEP")
    fib = g.math("MAXIMUM", g.math("MULTIPLY", fib, g.math("SUBTRACT", 1.0, leg)), g.math("MULTIPLY", fib_leg, leg))
    msk = g.math("MAXIMUM", msk, g.math("MULTIPLY", leg, 0.75))
    em = g.math("MULTIPLY", g.math("MULTIPLY", fib, msk), g.math("MULTIPLY_ADD", pulse, 0.8, 0.6))
    em = g.math("MULTIPLY", em, g.math("MULTIPLY_ADD", leg, 1.2, 1.0))
    base = g.mix(g.noise(obj, 8.0, 4.0), H("#0A090C"), H("#16121A"))
    base = _drain(g, g.mix(g.math("MULTIPLY", leg, 0.8), base, H("#2C262C")))
    nrm = _bump(g, g.math("ADD", g.math("MULTIPLY", wv, g.math("SUBTRACT", 1.0, leg)), g.math("MULTIPLY", nl, leg)), 0.35)
    b = _principled(g, base, 0.8, 0.0, VIOLET, _front_glow(g, em), nrm, spec=0.2)
    _out(g, b.outputs[0])
    return m


def mat_claw():
    m, g = _new_mat("DK_M_Claw")
    obj = g.n("ShaderNodeTexCoord").outputs["Object"]
    base = g.mix(g.noise(obj, 9.0, 3.0), H("#0C0B0E"), H("#1A161E"))
    b = _principled(g, base, 0.45, 0.3, VIOLET, _front_glow(g, 0.0), spec=0.4)
    _out(g, b.outputs[0])
    return m


def mat_robe():
    """Under-robe: long dark strips with faint violet seams, a glowing hem edge (the wick's fire). r3: the front is
    split from the chest down (two panels, 1.2 m apart over the shins) so the legs show; the slit edges smoulder
    faintly. Kept as dark as the cloak: lit panels framing a glowing slit read as a shrine doorway."""
    m, g = _new_mat("DK_M_Robe")
    tc = g.n("ShaderNodeTexCoord")
    uv = tc.outputs["UV"]
    obj = tc.outputs["Object"]
    u, v, _ = g.sep(uv)
    strip = g.math("FRACT", g.math("ADD", g.math("MULTIPLY", u, 32.0), g.math("MULTIPLY", g.noise(obj, 0.7, 2.0), 0.6)))
    seam = g.maprange(g.math("ABSOLUTE", g.math("SUBTRACT", strip, 0.5)), 0.44, 0.5, 0.0, 1.0, "SMOOTHSTEP")
    hem = g.maprange(v, 0.975, 1.0, 0.0, 1.0, "SMOOTHSTEP")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    breathe = g.math("MULTIPLY_ADD", pulse, 0.4, 0.6)
    slit = g.math("POWER", g.attr("dk_slit"), 2.0)
    inside = _sock(g.n("ShaderNodeNewGeometry").outputs, "Backfacing")
    em = g.math("ADD", g.math("MULTIPLY", seam, g.math("MULTIPLY", v, 0.6)), g.math("MULTIPLY", hem, 1.5))
    # r5: the slit edges barely smoulder (0.45 drew a glowing pointed-arch outline: a shrine doorway); the legs'
    # own veins carry the split now
    em = g.math("ADD", em, g.math("ADD", g.math("MULTIPLY", slit, 0.12), g.math("MULTIPLY", inside, 0.03)))
    em = g.math("MULTIPLY", em, breathe)
    n1 = g.noise(obj, 5.0, 6.0, 0.6)
    dirt = g.maprange(v, 0.75, 1.0, 0.0, 1.0, "SMOOTHSTEP")           # salt dust caked on the pooled hem
    base = g.mix(n1, H("#050407"), H("#0B090D"))          # r3: as dark as the cloak: no lit 'doorway' panels
    base = g.mix(g.math("MULTIPLY", dirt, g.maprange(g.noise(obj, 3.0, 4.0), 0.4, 0.7)), base, H("#2A2624"))
    base = _drain(g, base)
    nrm = _bump(g, g.math("ADD", g.math("MULTIPLY", seam, -0.5), g.math("MULTIPLY", n1, 0.3)), 0.5)
    rough = g.maprange(n1, 0.0, 1.0, 0.88, 1.0)
    b = _principled(g, base, rough, 0.0, VIOLET, _front_glow(g, em), nrm, spec=0.03)
    _out(g, b.outputs[0])
    return m


def mat_cape_cloth():
    """Under-cloth of the cloak; its front edges and hem carry a thin smouldering violet line."""
    m, g = _new_mat("DK_M_CapeCloth")
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    u, v, _ = g.sep(tc.outputs["UV"])
    edge_u = g.maprange(g.math("MINIMUM", u, g.math("SUBTRACT", 1.0, u)), 0.012, 0.0, 0.0, 1.0, "SMOOTHSTEP")
    edge_v = g.maprange(v, 0.985, 1.0, 0.0, 1.0, "SMOOTHSTEP")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    flick = g.maprange(g.noise(obj, 1.2, 2.0), 0.35, 0.65, 0.4, 1.0)
    em = g.math("MULTIPLY", g.math("MAXIMUM", g.math("MULTIPLY", edge_u, 0.5), edge_v),
                g.math("MULTIPLY", flick, g.math("MULTIPLY_ADD", pulse, 0.6, 0.9)))
    base = g.mix(g.noise(obj, 3.0, 3.0), H("#030204"), H("#07060A"))
    b = _principled(g, base, 0.97, 0.0, VIOLET, _front_glow(g, em), spec=0.03)
    _out(g, b.outputs[0])
    return m


def mat_slate():
    """Slate scales (instances) #2C2A33: per-scale tone, split-stone strata, pale worn rims, violet edge
    glow (r3: 1.5, brighter on the ripple crest). r3: roughness ~0.35 with a sheen so the low sun and the gate fire
    give each scale a hard slate glint instead of the fuzzy 'terry cloth' read; less tone noise."""
    m, g = _new_mat("DK_M_Slate")
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    rnd = g.attr("rnd", "INSTANCER")
    lift = g.attr("dk_lift", "INSTANCER")
    flash = g.attr("dk_flash", "INSTANCER")
    rim = g.attr("rim")
    strat = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Y", wave_profile="SIN")
    g.feed(_sock(strat.inputs, "Vector"), g.vmath("ADD", obj, g.comb(rnd, g.math("MULTIPLY", rnd, 3.1), 0.0)))
    _sock(strat.inputs, "Scale").default_value = 9.0
    _sock(strat.inputs, "Distortion").default_value = 4.0
    _sock(strat.inputs, "Detail").default_value = 2.0
    st = _sock(strat.outputs, "Factor", "Fac")
    # r5: each plate one tone (0.82 .. 1.18) and the strata faint: the fine strata stripes + bump, finer than the
    # 0.35 m plates, were what read as terry cloth from behind (S12)
    tone = g.math("MULTIPLY_ADD", rnd, 0.36, 0.82)
    base0 = g.mix(g.math("MULTIPLY", st, 0.08), H("#100F14"), H("#1A1820"))
    base = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    base.inputs[0].default_value = 1.0
    g.feed(base.inputs[6], base0)
    g.L(g.comb(tone, tone, tone), base.inputs[7])
    wear = g.math("MULTIPLY", g.maprange(rim, 0.6, 0.95, 0.0, 1.0, "SMOOTHSTEP"),
                  g.maprange(g.noise(obj, 14.0, 3.0), 0.42, 0.62, 0.0, 1.0))
    basec = g.mix(g.math("MULTIPLY", wear, 0.12), base.outputs[2], H("#2A2630"))
    tip = g.attr("tip")
    # root under the row above: r4 a gentle 0.55..1.05 ramp (0.25..1.4 striped every row like towelling)
    occl = g.math("ADD", 0.55, g.math("MULTIPLY", g.math("POWER", tip, 1.3), 0.5))
    shade = g.n("ShaderNodeMix", data_type="RGBA", blend_type="MULTIPLY")
    shade.inputs[0].default_value = 1.0
    g.feed(shade.inputs[6], basec)
    g.L(g.comb(occl, occl, occl), shade.inputs[7])
    basec = shade.outputs[2]
    basec = _drain(g, basec)
    rough = g.math("ADD", 0.33, g.math("MULTIPLY", rnd, 0.06))         # r5: per plate, not per stratum
    edge = g.math("POWER", g.maprange(rim, 0.88, 1.0, 0.0, 1.0, "SMOOTHSTEP"), 2.0)
    edge = g.math("MULTIPLY", edge, g.maprange(g.attr("tip"), 0.45, 0.85, 0.0, 1.0, "SMOOTHSTEP"))   # free edge only
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    gain = g.math("ADD", g.math("MULTIPLY", g.math("MULTIPLY_ADD", pulse, 0.9, 1.05),
                                g.math("ADD", 1.0, g.math("MULTIPLY", lift, 1.6))),
                  g.math("MULTIPLY", flash, 10.0))
    # not every rim glows: a slow per-scale flicker field so the violet reads as embers, not a printed net
    glow = g.maprange(g.math("FRACT", g.math("ADD", g.math("MULTIPLY", rnd, 7.31), g.math("MULTIPLY", pulse, 0.15))),
                      0.15, 0.85, 0.9, 1.05)          # r4: gentler (per-scale flicker read as speckle at distance)
    em = g.math("MULTIPLY", g.math("MULTIPLY", edge, gain), glow)
    # r4: rims seen edge-on (the cloak's sides at grazing view) stack dozens of glowing rows into one clipped
    # lavender line (S15 read it as a pale blade at the King's left, S11 as a stripe): fade the glow at grazing
    # (by the scale plane's normal 'dk_nrm' from the GN, so the rims' side faces fade with their plate)
    na = g.n("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="dk_nrm")
    inc = _sock(g.n("ShaderNodeNewGeometry").outputs, "Incoming")
    # r5: signed: a plate seen from the inside of the cloak (the overhanging last scale of each row at the cloak's
    # front edge shows its glowing underside) counts as edge-on too -- S15's pale 'blade' at his left was that line
    cos_v = g.math("MAXIMUM", g.vmath("DOT_PRODUCT", inc, _sock(na.outputs, "Vector")), 0.0)
    face_on = g.maprange(cos_v, 0.06, 0.4, 0.0, 1.0, "SMOOTHSTEP")
    em = g.math("MULTIPLY", em, g.math("ADD", 0.2, g.math("MULTIPLY", face_on, 0.8)))
    nrm = _bump(g, st, 0.015, 0.01)
    # r4: the low gate fire and sun hit vertical cloak surfaces ~10-25x harder than the ground; at spec 0.5 the
    # back's glint clipped white in S12. A low specular level keeps a slate sheen without the white stripe.
    b = _principled(g, basec, rough, 0.0, VIOLET, em, nrm, spec=0.05)
    # r4: only a trace of sheen: at grazing angles the 10-25x light on vertical cloak faces blew the edge-on scales
    # out to a white rim (S15 cloak edge read as a pale blade), and a strong sheen rim is what makes cloth read as cloth
    for k, v in (("Sheen Weight", 0.08), ("Sheen Roughness", 0.35)):
        if k in b.inputs:
            b.inputs[k].default_value = v
    # r5: the pale blade at the King's left in S15 was still there: the gate fire behind him grazing the cloak's side
    # silhouette, reflected by Fresnel (any dielectric goes mirror-like at grazing). Plates seen edge-on get no
    # specular or sheen at all; face-on plates keep the slate sheen (spec 0.05; 0.1 drew a lavender stripe down the
    # back in S12)
    # (Fresnel still goes to 1 at grazing for any level > 0, so the level must reach exactly 0 there: a stricter fade)
    spec_on = g.maprange(cos_v, 0.3, 0.55, 0.0, 1.0, "SMOOTHSTEP")
    g.L(g.math("MULTIPLY", spec_on, 0.05), b.inputs["Specular IOR Level"])
    if "Sheen Weight" in b.inputs:
        g.L(g.math("MULTIPLY", spec_on, 0.08), b.inputs["Sheen Weight"])
    _out(g, b.outputs[0])
    return m


def mat_staff():
    m, g = _new_mat("DK_M_Staff")
    obj = g.n("ShaderNodeTexCoord").outputs["Object"]
    grain = g.n("ShaderNodeTexWave", wave_type="BANDS", bands_direction="Z", wave_profile="SIN")
    g.feed(_sock(grain.inputs, "Vector"), obj)
    _sock(grain.inputs, "Scale").default_value = 1.5
    _sock(grain.inputs, "Distortion").default_value = 14.0
    _sock(grain.inputs, "Detail").default_value = 4.0
    gr = _sock(grain.outputs, "Factor", "Fac")
    base = _drain(g, g.mix(gr, H("#0D0A09"), H("#1C1612")))
    nrm = _bump(g, gr, 0.4)
    b = _principled(g, base, 0.75, 0.0, VIOLET, _front_glow(g, 0.0), nrm, spec=0.2)
    _out(g, b.outputs[0])
    return m


def mat_flame(name, strength, cards=True):
    """Additive flame cards: tear-drop mask with upward-scrolling noise; #9B6BFF edges, #E6D6FF core.
    Value node 'reveal' (S09) and 'gutter' (censer after landing) scale the strength."""
    m, g = _new_mat(name)
    m.surface_render_method = "BLENDED"
    uv = g.n("ShaderNodeTexCoord").outputs["UV"]
    u, v, _ = g.sep(uv)
    cid = g.attr("cid")
    tw = g.attr("wc_tw", "VIEW_LAYER")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    nv = g.comb(g.math("MULTIPLY_ADD", u, 1.7, g.math("MULTIPLY", cid, 3.1)),
                g.math("SUBTRACT", g.math("MULTIPLY", v, 2.3), g.math("MULTIPLY", tw, 1.9)),
                g.math("MULTIPLY", cid, 1.7))
    nz = g.noise(nv, 2.0, 3.0, 0.55)
    x = g.math("MULTIPLY", g.math("SUBTRACT", u, 0.5), 2.0)
    xd = g.math("ABSOLUTE", g.math("ADD", x, g.math("MULTIPLY", g.math("SUBTRACT", nz, 0.5),
                                                         g.math("MULTIPLY", v, 1.1))))
    w = g.math("MULTIPLY", g.maprange(v, 0.0, 0.2, 0.0, 1.0, "SMOOTHSTEP"),
               g.math("POWER", g.math("SUBTRACT", 1.0, v, clamp=True), 0.65))
    w = g.math("MULTIPLY", w, 0.95)
    mask = g.math("SUBTRACT", 1.0, g.maprange(xd, g.math("MULTIPLY", w, 0.3), w, 0.0, 1.0, "SMOOTHSTEP"))
    vtop = g.math("ADD", v, g.math("MULTIPLY", g.math("SUBTRACT", nz, 0.5), 0.35))
    mask = g.math("MULTIPLY", mask, g.maprange(vtop, 0.95, 0.6, 0.0, 1.0, "SMOOTHSTEP"))
    hot = g.math("MULTIPLY", g.math("POWER", mask, 2.0), g.math("SUBTRACT", 1.15, v), clamp=True)
    col = g.mix(hot, FLAME, CORE)
    rv = g.value(1.0, "reveal").outputs[0]
    gut = g.value(1.0, "gutter").outputs[0]
    s = g.math("MULTIPLY", mask, g.math("MULTIPLY_ADD", pulse, 0.45, 0.55))
    s = g.math("MULTIPLY", s, g.math("MULTIPLY", rv, gut))
    s = g.math("MULTIPLY", s, strength)
    em = g.n("ShaderNodeEmission")
    g.L(col, em.inputs["Color"])
    g.L(s, em.inputs["Strength"])
    tr = g.n("ShaderNodeBsdfTransparent")
    add = g.n("ShaderNodeAddShader")
    g.L(tr.outputs[0], add.inputs[0])
    g.L(em.outputs[0], add.inputs[1])
    _out(g, add.outputs[0])
    return m


def mat_core():
    """Small volume core of the head flame (0.8 m)."""
    m, g = _new_mat("DK_M_HeadCore")
    obj = g.n("ShaderNodeTexCoord").outputs["Object"]
    tw = g.attr("wc_tw", "VIEW_LAYER")
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    d = g.vmath("LENGTH", g.vmath("MULTIPLY", obj, (1.0, 1.0, 0.78)))
    fall = g.maprange(d, 0.4, 0.1, 0.0, 1.0, "SMOOTHSTEP")
    nz = g.noise(g.vmath("ADD", obj, g.comb(0.0, 0.0, g.math("MULTIPLY", tw, -1.3))), 4.0, 2.0)
    dens = g.math("MULTIPLY", fall, g.maprange(nz, 0.3, 0.7, 0.3, 1.0))
    rv = g.value(1.0, "reveal").outputs[0]
    vol = g.n("ShaderNodeVolumePrincipled")
    vol.inputs["Color"].default_value = FLAME
    g.L(g.math("MULTIPLY", dens, g.math("MULTIPLY", rv, 2.5)), vol.inputs["Density"])
    vol.inputs["Emission Color"].default_value = CORE
    es = g.math("MULTIPLY", g.math("MULTIPLY", dens, g.math("MULTIPLY_ADD", pulse, 0.5, 0.5)),
                g.math("MULTIPLY", rv, 7.0))
    g.L(es, vol.inputs["Emission Strength"])
    _out(g, None, vol.outputs[0])
    return m


def mat_ward():
    """Violet ward arcs: thin horizontal arcs + a faint cell curtain. Values 'env' and 'collapse' keyed."""
    m, g = _new_mat("DK_M_Ward")
    m.surface_render_method = "BLENDED"
    uv = g.n("ShaderNodeTexCoord").outputs["UV"]
    u, v, _ = g.sep(uv)                      # u: metres along the arc, v: height in metres
    env = g.value(0.0, "env").outputs[0]
    col = g.value(0.0, "collapse").outputs[0]
    # lantern-glass lattice: three families of lines at 0/60/120 deg (the hex motif of the cage and paving)
    lines = None
    for ang in (0.0, 60.0, 120.0):
        a = math.radians(ang)
        d = g.math("ADD", g.math("MULTIPLY", u, math.cos(a)), g.math("MULTIPLY", v, math.sin(a)))
        ph = g.math("FRACT", g.math("MULTIPLY", d, 1.0 / 1.3))
        ln = g.maprange(g.math("ABSOLUTE", g.math("SUBTRACT", ph, 0.5)), 0.465, 0.5, 0.0, 1.0, "SMOOTHSTEP")
        lines = ln if lines is None else g.math("MAXIMUM", lines, ln)
    top = g.math("MULTIPLY", WARD_H, g.math("SUBTRACT", 1.0, col))
    fade = g.math("POWER", g.maprange(v, 0.0, top, 1.0, 0.0), 1.2)
    ground = g.maprange(v, 0.18, 0.0, 0.0, 1.0, "SMOOTHSTEP")
    rnd = g.noise(g.comb(g.math("MULTIPLY", u, 0.9), g.math("MULTIPLY", v, 0.9), 0.0), 3.0, 1.0)
    glass = g.math("MULTIPLY", g.maprange(rnd, 0.3, 0.7, 0.05, 0.35), fade)
    # horizontal arcs: the top rim and two inner arcs carry the shape; the lattice is only a faint glass
    arcs = None
    for hh in (1.5, 3.1):
        a_ = g.maprange(g.math("ABSOLUTE", g.math("SUBTRACT", v, hh)), 0.06, 0.0, 0.0, 1.0, "SMOOTHSTEP")
        arcs = a_ if arcs is None else g.math("MAXIMUM", arcs, a_)
    rim = g.maprange(g.math("ABSOLUTE", g.math("SUBTRACT", v, g.math("SUBTRACT", top, 0.08))), 0.08, 0.0, 0.0, 1.0,
                     "SMOOTHSTEP")
    # r3: kept well below AgX's white shoulder so the ward stays violet (#8A5CFF lattice, #9B6BFF arcs), no white core
    s = g.math("ADD", g.math("MULTIPLY", lines, 0.7), g.math("MULTIPLY", glass, 0.7))
    s = g.math("ADD", s, g.math("MULTIPLY", arcs, 1.3))
    s = g.math("ADD", g.math("MULTIPLY", s, fade), g.math("ADD", g.math("MULTIPLY", ground, 2.0),
                                                           g.math("MULTIPLY", rim, 1.6)))
    # collapse: the lattice above the falling edge breaks up at random
    keep = g.maprange(g.math("ADD", v, g.math("MULTIPLY", rnd, 1.5)), top, g.math("SUBTRACT", top, 0.4), 0.0, 1.0)
    s = g.math("MULTIPLY", g.math("MULTIPLY", s, keep), env)
    em = g.n("ShaderNodeEmission")
    g.L(g.mix(g.math("MAXIMUM", arcs, g.math("MAXIMUM", rim, ground)), H("#8A5CFF"), H("#9B6BFF")),
        em.inputs["Color"])
    g.L(s, em.inputs["Strength"])
    tr = g.n("ShaderNodeBsdfTransparent")
    add = g.n("ShaderNodeAddShader")
    g.L(tr.outputs[0], add.inputs[0])
    g.L(em.outputs[0], add.inputs[1])
    _out(g, add.outputs[0])
    return m


# ================================================================ geometry helpers
def _bm_tube(bm, p0, p1, r0, r1, segs=6):
    d = p1 - p0
    q = Vector((0, 0, 1)).rotation_difference(d.normalized())
    m = Matrix.Translation((p0 + p1) * 0.5) @ q.to_matrix().to_4x4()
    return bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r0, radius2=r1,
                                 depth=d.length, matrix=m)["verts"]


def _bm_ball(bm, c, r, sub=1):
    return bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r, matrix=Matrix.Translation(c))["verts"]


def _sweep(bm, path, outward, w0, w1, sides=6, layer=None, cap=True, taper_pow=1.0):
    """Sweep an elliptic section (half-widths w=(radial, tangential)) along `path` (list of Vectors).
    `outward(i)` gives the reference 'radial' direction. Optional float vertex layer marks the inner face."""
    rings = []
    n = len(path)
    for i, p in enumerate(path):
        t = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        nn = outward(i)
        nn = (nn - t * nn.dot(t)).normalized()
        bb = t.cross(nn)
        s = (i / (n - 1)) ** taper_pow
        a = core.lerp(w0[0], w1[0], s)
        b = core.lerp(w0[1], w1[1], s)
        ring = []
        for k in range(sides):
            ang = 2 * math.pi * (k + 0.5) / sides
            v = bm.verts.new(p + nn * (a * math.cos(ang)) + bb * (b * math.sin(ang)))
            if layer is not None:
                v[layer] = max(0.0, -math.cos(ang)) ** 2
            ring.append(v)
        rings.append(ring)
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(sides):
            bm.faces.new((r0[k], r0[(k + 1) % sides], r1[(k + 1) % sides], r1[k]))
    if cap:
        bm.faces.new(list(reversed(rings[0])))
        bm.faces.new(rings[-1])
    return rings


def _bezier(p0, p1, p2, p3, t):
    u = 1 - t
    return p0 * (u * u * u) + p1 * (3 * u * u * t) + p2 * (3 * u * t * t) + p3 * (t * t * t)


def _mesh_from_np(name, verts, faces_quads, col, mat=None):
    me = bpy.data.meshes.new(name)
    nv = len(verts)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.asarray(verts, dtype=np.float32).ravel())
    q = np.asarray(faces_quads, dtype=np.int32)
    me.loops.add(q.size)
    me.loops.foreach_set("vertex_index", q.ravel())
    me.polygons.add(len(q))
    me.polygons.foreach_set("loop_start", np.arange(0, q.size, 4, dtype=np.int32))
    me.update()
    me.validate()
    ob = core.new_object(name, me, col)
    if mat is not None:
        me.materials.append(mat)
    return ob


def _grid_quads(nu, nv, wrap_u=False):
    idx = np.arange(nu * nv).reshape(nu, nv)
    a = idx[:, :-1]
    b = idx[:, 1:]
    if wrap_u:
        a2, b2 = np.roll(a, -1, axis=0), np.roll(b, -1, axis=0)
    else:
        a, b = a[:-1], b[:-1]
        a2, b2 = idx[1:, :-1], idx[1:, 1:]
    return np.stack([a.ravel(), a2.ravel(), b2.ravel(), b.ravel()], 1)


def _set_uv(me, uvs_per_vert):
    uvl = me.uv_layers.new(name="UVMap")
    vi = np.empty(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", vi)
    uv = np.asarray(uvs_per_vert, dtype=np.float32)[vi]
    uvl.data.foreach_set("uv", uv.ravel())


# ================================================================ rig + body
def build_rig(col, frames):
    rig = {}
    for nm in ("torso", "head", "r_up", "r_fo", "r_hand", "l_up", "l_fo", "l_hand"):
        e = core.empty(f"DK_Rig_{nm}", col, (0, 0, 0), size=0.3)
        rig[nm] = e
    poses = [pose(f) for f in frames]
    for nm, e in rig.items():
        _key_matrix(e, frames, [P[nm] for P in poses], scale=(nm in ("torso", "head")))
    return rig, poses


def build_body(col, rig, mat):
    pts, rad, grp, edges = [], [], [], []

    def add(co, r, g, parent=None):
        pts.append(Vector(co))
        rad.append(r)
        grp.append(g)
        i = len(pts) - 1
        if parent is not None:
            edges.append((parent, i))
        return i

    pel = add((55.08, 0, 3.05), 0.46, "static")
    sp1 = add((55.10, 0, 3.70), 0.40, "static", pel)
    sp2 = add((55.14, 0, 4.30), 0.44, "torso", sp1)
    ch = add((55.12, 0, 4.85), 0.50, "torso", sp2)
    n0 = add((55.12, 0, 5.24), 0.24, "torso", ch)
    n1 = add((55.12, 0, 5.52), 0.16, "head", n0)
    add((55.12, 0, 5.66), 0.20, "head", n1)
    for side, S, E, W, K, gp in ((1, S_R, E_R0, W_R0, K_R0, "r"), (-1, S_L, E_L0, W_L0, K_L0, "l")):
        cl = add((55.05, 0.8 * side, 5.05), 0.30, "torso", ch)
        s = add(S, 0.44, "torso", cl)                     # r5: arms thicker again (S12's raised arm read as a
        um = add(S.lerp(E, 0.5), 0.40, gp + "_up", s)     # 0.25 m line against the plaza)
        e = add(E, 0.34, gp + "_fo", um)
        fm = add(E.lerp(W, 0.45), 0.31, gp + "_fo", e)
        w = add(W, 0.22, gp + "_hand", fm)
        add(K, 0.24, gp + "_hand", w)
        hip = add((55.05, 0.42 * side, 2.9), 0.30, "static", pel)
        kn = add((54.92, 0.52 * side, 1.6), 0.22, "static", hip)
        an = add((55.0, 0.62 * side, 0.22), 0.15, "static", kn)
        add((54.72, 0.66 * side, 0.08), 0.10, "static", an)
    me = bpy.data.meshes.new("DK_Body")
    me.from_pydata([tuple(p) for p in pts], edges, [])
    me.update()
    ob = core.new_object("DK_Body", me, col)
    for gname in ("torso", "head", "r_up", "r_fo", "r_hand", "l_up", "l_fo", "l_hand"):
        vg = ob.vertex_groups.new(name=gname)
        vg.add([i for i, g in enumerate(grp) if g == gname], 1.0, "REPLACE")
        hk = ob.modifiers.new(f"Hook_{gname}", "HOOK")
        hk.object = rig[gname]
        hk.vertex_group = gname
        hk.falloff_type = "NONE"
        hk.strength = 1.0
        hk.matrix_inverse = Matrix.Identity(4)
    sk = ob.modifiers.new("Skin", "SKIN")
    sk.branch_smoothing = 0.6
    for i, r in enumerate(rad):
        sv = me.skin_vertices[0].data[i]
        sv.radius = (r, r)
        sv.use_root = (i == pel)
    ss = ob.modifiers.new("Subsurf", "SUBSURF")
    ss.levels = 1
    ss.render_levels = 2
    me.materials.append(mat)
    return ob


def build_fingers(col, rig, mat):
    out = []
    # right fist: four fingers wrap the shaft, thumb wraps the other way
    bm = bmesh.new()
    rho = 0.2                                            # r3: a bigger claw (reads at shot scale)
    for j, a in enumerate((0.135, 0.045, -0.045, -0.135)):
        base = G0 + D0 * a
        angs = [math.radians(x) for x in (0, 74, 148, 214)]
        prev = None
        for k, th in enumerate(angs):
            p = base + (E1 * math.cos(th) + E2 * math.sin(th)) * rho
            if prev is not None:
                r0 = 0.072 - 0.013 * k
                _bm_tube(bm, prev, p, r0, r0 - 0.013 if k < 3 else 0.016, 6)
            _bm_ball(bm, p, 0.078 - 0.011 * k)
            prev = p
    base = G0 + D0 * 0.24 + E1 * 0.08
    prev = base
    for k, th in enumerate((-70, -140)):
        t = math.radians(th)
        p = G0 + D0 * (0.26 - 0.03 * k) + (E1 * math.cos(t) + E2 * math.sin(t)) * 0.17
        _bm_tube(bm, prev, p, 0.05, 0.03 if k else 0.04, 6)
        _bm_ball(bm, prev, 0.05)
        prev = p
    o = core.bmesh_object("DK_Fingers_R", bm, col, mat, smooth=True)
    o.parent = rig["r_hand"]
    out.append(o)
    # left hand: relaxed, fingers fan downwards with a slight curl
    bm = bmesh.new()
    fwd = (W_L0 - E_L0).normalized()
    side = _perp(Vector((0, 1, 0)), fwd)                 # across the hand
    palm = fwd.cross(side).normalized()                  # palm normal
    if palm.dot(Vector((0, 1, 0))) < 0:                  # palm faces the body (+Y for the left hand)
        palm = -palm
    for j, off in enumerate((-0.09, -0.03, 0.03, 0.09)):
        p = K_L0 + side * off
        d = (fwd + side * off * 0.9).normalized()
        for k, (ln, bend) in enumerate(((0.22, 12), (0.2, 18), (0.18, 22))):
            d = (Matrix.Rotation(math.radians(bend), 3, side) @ d).normalized()
            if d.dot(palm) < 0:
                d = (Matrix.Rotation(math.radians(-2 * bend), 3, side) @ d).normalized()
            q = p + d * ln
            _bm_ball(bm, p, 0.068 - 0.01 * k)
            _bm_tube(bm, p, q, 0.062 - 0.011 * k, 0.048 - 0.012 * k if k < 2 else 0.014, 6)
            p = q
    p = W_L0 + fwd * 0.12 + palm * 0.06 - side * 0.08
    d = (fwd * 0.7 + palm * 0.5 - side * 0.3).normalized()
    for k in range(2):
        q = p + d * 0.2
        _bm_ball(bm, p, 0.045)
        _bm_tube(bm, p, q, 0.042, 0.025 if k else 0.035, 6)
        p = q
        d = (d + fwd * 0.4).normalized()
    o = core.bmesh_object("DK_Fingers_L", bm, col, mat, smooth=True)
    o.parent = rig["l_hand"]
    out.append(o)
    for o in out:
        core.smooth_by_angle(o, 50)
    return out


def build_vambraces(col, rig, mat):
    """r5 (D3): iron vambraces over both forearms (rib iron with the violet rim glow) so the arms read as limbs:
    the gate fire catches them from behind (S12's raised arm) and the low sun from the front (S09)."""
    out = []
    for side, E, W, pole in (("r", E_R0, W_R0, POLE_R), ("l", E_L0, W_L0, POLE_L)):
        bm = bmesh.new()
        lay = bm.verts.layers.float.new("dk_inner")
        path = [E.lerp(W, t) for t in np.linspace(0.10, 0.90, 9)]
        rings = _sweep(bm, path, lambda i, p=pole: p.copy(), (0.30, 0.28), (0.24, 0.22), 8, None)
        for ring in rings[:1] + rings[-1:]:
            for v in ring:
                v[lay] = 1.0                      # the cuffs' rims smoulder like the rib seams
        # three raised bands
        for t in (0.18, 0.5, 0.82):
            c = E.lerp(W, t)
            d = (W - E).normalized()
            _bm_tube(bm, c - d * 0.05, c + d * 0.05, 0.32 - 0.08 * t, 0.32 - 0.08 * t, 8)
        o = core.bmesh_object(f"DK_Vambrace_{side.upper()}", bm, col, mat, smooth=True)
        core.smooth_by_angle(o, 40)
        o.parent = rig[side + "_fo"]
        out.append(o)
    return out


# ================================================================ mantle (collar cage) + head
RIB_DEG = (-104.0, -66.0, -26.0, 26.0, 66.0, 104.0)   # from +X (his back) towards +Y: a collar open in front
RIB_AZ = [math.radians(d) for d in RIB_DEG]


def _ellipse_r(az, a_front, a_back, b):
    c, s = math.cos(az), math.sin(az)
    a = a_front if c < 0 else a_back                     # the King faces -X
    return 1.0 / math.sqrt((c / a) ** 2 + (s / b) ** 2)


def _yoke_r(az):
    return _ellipse_r(az, 1.0, 1.12, 1.2)          # iron yoke round the neck: the ribs rise from it


def _tip_r(az):
    return _ellipse_r(az, 2.1, 2.3, 2.65)          # r4: rib control radius (the swell peaks at ~4.6 m across)


YOKE_Z, RIB_TOP = 5.42, 7.15


def rib_profile(az, t):
    """(r, z) on rib `az` at t (0 base on the yoke .. 1 tip). The ribs leave the yoke ~0.44 m clear of the head
    cage and flare ~30-35 deg outward over the shoulders to ~4.6 m across. r4: like the castle's ribs in small,
    the last quarter turns back in (a tulip / lantern collar, blunt tips) instead of ending in free spikes, which
    read as a crown from behind (S12). Nothing closes over the head (r2's top ring made collar + head one dome)."""
    rb, rt = _yoke_r(az), _tip_r(az)
    hz = RIB_TOP - YOKE_Z
    p0 = Vector((rb, YOKE_Z))
    p1 = Vector((rb + 0.40, YOKE_Z + 0.38 * hz))
    p2 = Vector((rt + 0.15, YOKE_Z + 0.82 * hz))
    p3 = Vector((rt - 0.60, RIB_TOP))       # tips turn back in ~0.25 m
    return _bezier(p0, p1, p2, p3, t)


def build_mantle(col, rig, rib_mat, bronze, web_mat):
    bm = bmesh.new()
    lay = bm.verts.layers.float.new("dk_inner")
    for az in RIB_AZ:
        ca, sa = math.cos(az), math.sin(az)
        path = []
        for i in range(29):
            r, z = rib_profile(az, i / 28)
            path.append(Vector((AX.x + r * ca, AX.y + r * sa, z)))
        # flat iron blades (0.3 m wide, 0.12 m thick at the shoulder) whose broad faces look forward/back, so
        # the fan reads wide from the front (S09/S11/S15) and from behind (S12); 'dk_inner' marks the broad faces
        # r5 (D3): thicker blades, 0.34 m at the shoulder to 0.24 m at the tip (were 0.30 -> 0.13: thin horns)
        rings = _sweep(bm, path, lambda i: Vector((1.0, 0.0, 0.0)), (0.07, 0.17), (0.05, 0.12), 6, None,
                       taper_pow=0.9)
        for ring in rings:
            for k, v in enumerate(ring):
                v[lay] = abs(math.cos(2 * math.pi * (k + 0.5) / 6))
        # riveted socket where the rib leaves the yoke
        tng = (path[2] - path[0]).normalized()
        _bm_tube(bm, path[0] - tng * 0.06, path[0] + tng * 0.26, 0.155, 0.13, 6)
    # yoke: iron ring resting on the cloak round the neck
    path = []
    for i in range(73):
        az = 2 * math.pi * i / 72
        r = _yoke_r(az)
        path.append(Vector((AX.x + r * math.cos(az), r * math.sin(az), YOKE_Z - 0.02)))
    _sweep(bm, path, lambda i: Vector((0, 0, 1)), (0.06, 0.09), (0.06, 0.09), 6, None, cap=False)
    mantle = core.bmesh_object("DK_Mantle", bm, col, rib_mat, smooth=True)
    web = build_collar_web(col, rig, web_mat)
    core.smooth_by_angle(mantle, 40)
    mantle.parent = rig["torso"]
    # one low bronze band ties the ribs round the back (well below the head: no dome)
    bm = bmesh.new()
    tb, w = 0.16, 0.04
    path = []
    for i in range(81):
        deg = RIB_DEG[0] + (RIB_DEG[-1] - RIB_DEG[0]) * i / 80
        j0 = max(0, min(len(RIB_DEG) - 2, int(np.searchsorted(RIB_DEG, deg, side="right")) - 1))
        tt = (deg - RIB_DEG[j0]) / (RIB_DEG[j0 + 1] - RIB_DEG[j0])
        p0, p1 = rib_profile(RIB_AZ[j0], tb), rib_profile(RIB_AZ[j0 + 1], tb)
        sm = 0.5 - 0.5 * math.cos(math.pi * tt)
        r = core.lerp(p0.x, p1.x, sm) * (1.0 + 0.02 * math.sin(math.pi * tt))
        z = core.lerp(p0.y, p1.y, sm) - 0.04 * math.sin(math.pi * tt)
        az = math.radians(deg)
        path.append(Vector((AX.x + r * math.cos(az), r * math.sin(az), z)))
    _sweep(bm, path, lambda i: Vector((0, 0, 1)), (w, w * 1.6), (w, w * 1.6), 6, None)
    band = core.bmesh_object("DK_MantleBand", bm, col, bronze, smooth=True)
    band.parent = rig["torso"]
    gap = min(_yoke_r(a) for a in RIB_AZ) - 0.09 - 0.60          # rib inner face -> cage bars
    span = 2 * max(abs(math.sin(a)) * rib_profile(a, t)[0] for a in RIB_AZ for t in np.linspace(0, 1, 21)) + 0.25
    d0 = rib_profile(RIB_AZ[0], 0.08) - rib_profile(RIB_AZ[0], 0.0)
    log(f"collar: {span:.2f} m across, neck gap to the head cage {gap:.2f} m, "
        f"rib flare at the yoke {math.degrees(math.atan2(d0.x, d0.y)):.0f} deg from vertical")
    return [mantle, band, web]


WEB_T = 0.78            # the webbing fills the ribs' lower ~70 % (scalloped), the tips stand free


def build_collar_web(col, rig, mat):
    """Dark slate webbing stretched between neighbouring ribs over their lower ~55-78 %, with a scalloped top edge
    (dk_edge=1 there) that smoulders violet: the collar reads as one flared shape, not a bundle of spikes."""
    nu, nv = 12, 10
    V, UV, E = [], [], []
    F = []
    for k in range(len(RIB_AZ) - 1):
        a0, a1 = RIB_AZ[k], RIB_AZ[k + 1]
        base = len(V)
        for i in range(nu + 1):
            s_ = i / nu
            ttop = WEB_T * (1.0 - 0.28 * math.sin(math.pi * s_))
            for j in range(nv + 1):
                t = ttop * j / nv
                p0, p1 = rib_profile(a0, t), rib_profile(a1, t)
                az = core.lerp(a0, a1, s_)
                r = core.lerp(p0.x, p1.x, s_) * (1.0 - 0.05 * math.sin(math.pi * s_))   # sags in a little
                z = core.lerp(p0.y, p1.y, s_)
                V.append((AX.x + r * math.cos(az), r * math.sin(az), z))
                UV.append((k + s_, j / nv))
                E.append(1.0 if j == nv else max(0.0, 1.0 - (nv - j) / 2.0))
        for i in range(nu):
            for j in range(nv):
                a = base + i * (nv + 1) + j
                F.append((a, a + 1, a + nv + 2, a + nv + 1))
    o = core.mesh_object("DK_CollarWeb", V, F, col, mat, smooth=True)
    _set_uv(o.data, UV)
    at = o.data.attributes.new("dk_edge", "FLOAT", "POINT")
    at.data.foreach_set("value", np.asarray(E, dtype=np.float32))
    o.parent = rig["torso"]
    return o


def mat_collar_web():
    m, g = _new_mat("DK_M_CollarWeb")
    tc = g.n("ShaderNodeTexCoord")
    obj = tc.outputs["Object"]
    n1 = g.noise(obj, 6.0, 4.0, 0.6)
    base = _drain(g, g.mix(n1, H("#060509"), H("#100D14")))
    edge = g.math("POWER", g.attr("dk_edge"), 3.0)
    pulse = g.attr("wc_pulse_head", "VIEW_LAYER")
    em = g.math("MULTIPLY", edge, g.math("MULTIPLY_ADD", pulse, 0.8, 1.0))
    nrm = _bump(g, g.noise(obj, 18.0, 3.0), 0.3)
    b = _principled(g, base, 0.5, 0.0, VIOLET, _front_glow(g, em), nrm, spec=0.35)
    _out(g, b.outputs[0])
    return m


def _hex(r, z, rot=0.0):
    return [Vector((AX.x + r * math.cos(rot + k * math.pi / 3), r * math.sin(rot + k * math.pi / 3), z))
            for k in range(6)]


def build_head(col, rig, cage_iron, flame_mat, core_mat):
    bm = bmesh.new()

    def rc(z):
        return 0.5 + 0.06 * math.sin(math.pi * (z - HEAD_Z0) / (HEAD_Z1 - HEAD_Z0))

    zs = np.linspace(HEAD_Z0 + 0.04, HEAD_Z1 - 0.02, 18)
    for k in range(6):
        a = math.pi / 6 + k * math.pi / 3                 # corners at +-30 deg: a flat face looks at the party
        path = [Vector((AX.x + rc(z) * math.cos(a), rc(z) * math.sin(a), z)) for z in zs]
        _sweep(bm, path, lambda i, a=a: Vector((math.cos(a), math.sin(a), 0)), (0.035, 0.03), (0.035, 0.03), 4)
    for z, w in ((HEAD_Z0 + 0.04, 0.05), (HEAD_Z0 + 0.55, 0.022), (HEAD_Z1 - 0.02, 0.045)):
        ring = _hex(rc(z), z, math.pi / 6)
        _sweep(bm, ring + [ring[0]], lambda i: Vector((0, 0, 1)), (w, w * 1.3), (w, w * 1.3), 4, None, cap=False)
    # base dish and roof ribs + finial
    base = _hex(0.46, HEAD_Z0 - 0.02, math.pi / 6)
    bot = _hex(0.22, HEAD_Z0 - 0.12, math.pi / 6)
    vs = [bm.verts.new(p) for p in base] + [bm.verts.new(p) for p in bot]
    for k in range(6):
        bm.faces.new((vs[k], vs[(k + 1) % 6], vs[6 + (k + 1) % 6], vs[6 + k]))
    bm.faces.new(vs[6:][::-1])
    bm.faces.new(vs[:6])
    apex = Vector((AX.x, 0.0, HEAD_Z1 + 0.13))
    for p in _hex(rc(HEAD_Z1), HEAD_Z1, math.pi / 6):
        _sweep(bm, [p, p.lerp(apex, 0.5) + Vector((0, 0, 0.03)), apex], lambda i, p=p: Vector((p.x - AX.x, p.y, 0)),
               (0.025, 0.025), (0.02, 0.02), 4)
    _bm_tube(bm, apex, apex + Vector((0, 0, 0.12)), 0.035, 0.0, 6)
    ring = [apex + Vector((0, 0.07 * math.cos(t), 0.12 + 0.07 + 0.07 * math.sin(t)))
            for t in np.linspace(0, 2 * math.pi, 13)]
    _sweep(bm, ring, lambda i: Vector((1, 0, 0)), (0.015, 0.015), (0.015, 0.015), 4, None, cap=False)
    cage = core.bmesh_object("DK_HeadCage", bm, col, cage_iron, smooth=True)
    core.smooth_by_angle(cage, 40)
    cage.parent = rig["head"]
    # flame: six emission cards crossing on the axis
    verts, faces, uvs, cids = [], [], [], []
    for k in range(6):
        a = k * math.pi / 6
        dx, dy = math.cos(a), math.sin(a)
        hw = 0.33
        z0, z1 = HEAD_Z0 + 0.12, HEAD_Z0 + 1.12
        b = len(verts)
        for (s, z, uu, vv) in ((-hw, z0, 0, 0), (hw, z0, 1, 0), (hw, z1, 1, 1), (-hw, z1, 0, 1)):
            verts.append((AX.x + dx * s, dy * s, z))
            uvs.append((uu, vv))
            cids.append(float(k))
        faces.append((b, b + 1, b + 2, b + 3))
    me = bpy.data.meshes.new("DK_HeadFlame")
    me.from_pydata(verts, [], faces)
    me.update()
    _set_uv(me, uvs)
    at = me.attributes.new("cid", "FLOAT", "POINT")
    at.data.foreach_set("value", np.asarray(cids, dtype=np.float32))
    me.materials.append(flame_mat)
    flame = core.new_object("DK_HeadFlame", me, col)
    flame.parent = rig["head"]
    flame.visible_shadow = False
    # volume core (0.8 m)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.4)
    for v in bm.verts:
        v.co.z *= 1.28
    corev = core.bmesh_object("DK_HeadCore", bm, col, core_mat)
    corev.location = HEAD_C - Vector((0, 0, 0.12))
    corev.parent = rig["head"]
    corev.visible_shadow = False
    # the King's light
    ld = bpy.data.lights.new("DK_HeadFire", "POINT")
    ld.color = FLAME[:3]
    ld.shadow_soft_size = 0.18
    ld.use_shadow = True
    light = core.new_object("DK_HeadFire", ld, col)
    light.location = HEAD_C
    light.parent = rig["head"]
    return cage, flame, corev, light


# ================================================================ fire-shadow silhouette proxy (r3, D1)
SHP_X = 54.1          # a vertical sheet just in front of the collar and the head cage (normals towards the gate)
# (z, half-width) of the bell shoulders + collar + head seen from the gate: ~0.2 m outside the real outline where the
# party's gate-fire rays land (z 5.0-6.9: they must stay in the umbra of the 1.2 m fire), r4: hugging the collar's
# in-turned tips (hw ~2.0 at z 7.15) and the head finial above that
SHP_OUTLINE = ((4.62, 2.22), (5.20, 2.33), (6.00, 2.41), (6.90, 2.45), (7.10, 2.22), (7.20, 1.70),
               (7.28, 0.75), (7.40, 0.40), (7.50, 0.06))


def _shp_hw(z):
    zz = [a for a, _ in SHP_OUTLINE]
    return float(np.interp(z, zz, [b for _, b in SHP_OUTLINE]))


def build_shadow_proxy(col, rig, mat, light, widen=1.0):
    """Shadow-only silhouette of the collar + head cage. The ribs and the cage are open bars, and the party's
    upper bodies (0-2 m at X~0) map onto them at z 5.1-6.8 as seen from the gate fire (215, 0, 20), so the
    12.5 MW key shone through and lit the party in S13 and perforated the gold band in S10/S11. This sheet
    fills that outline for shadows only (camera/diffuse/glossy/transmission/volume rays off), follows the torso,
    casts no sun shadow (backface culled: the sun comes from the -X side) and is excluded from DK_HeadFire's
    blockers by light linking, so the head fire still shines out of the cage."""
    zs = np.arange(4.62, 7.5001, 0.06)
    ny = 16
    V, F = [], []
    for z in zs:
        hw = max(_shp_hw(z) * (widen if z < 7.2 else 1.0), 0.05)
        for k in range(ny + 1):
            V.append((SHP_X, -hw + 2 * hw * k / ny, float(z)))
    for r in range(len(zs) - 1):
        for k in range(ny):
            a = r * (ny + 1) + k
            F.append((a, a + 1, a + ny + 2, a + ny + 1))      # +Y then +Z -> normal +X (towards the gate)
    o = core.mesh_object("DK_ShadowProxy", V, F, col, mat)
    o.parent = rig["torso"]
    for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter"):
        if hasattr(o, attr):
            setattr(o, attr, False)
    o.visible_shadow = True
    for attr in ("hide_probe_volume", "hide_probe_sphere", "hide_probe_plane"):
        if hasattr(o, attr):
            setattr(o, attr, True)
    blk = bpy.data.collections.new("DK_HeadFire_Blockers")      # light-link set (not linked to the scene)
    blk.objects.link(o)
    light.light_linking.blocker_collection = blk
    for co in blk.collection_objects:
        co.light_linking.link_state = "EXCLUDE"
    states = [co.light_linking.link_state for co in blk.collection_objects]
    # where the gate-fire rays to the party cross the sheet (they must all land inside the outline)
    worst = []
    for name, (px, py) in (("RIA", (0.0, 0.0)), ("GOR", (-1.5, -2.4)), ("SIE", (-2.0, 1.6)), ("SIE09", (-5.0, 1.6)),
                           ("INE", (-3.0, 2.6)), ("INE13", (-3.0, 2.4))):
        gx, gy, gz = clock.GATE_FIRE
        t = (gx - SHP_X) / (gx - px)
        for pz in (0.3, 1.0, 1.7, 2.1):
            for dy in (-0.35, 0.35):
                y, z = (py + dy) * t, gz + (pz - gz) * t
                worst.append((_shp_hw(z) * widen - abs(y) if 4.62 <= z <= 7.50 else -9.0, name, round(y, 2),
                              round(z, 2)))
    worst.sort()
    log(f"shadow proxy: {len(F)} faces at x={SHP_X}, z 4.62-7.50, {2 * max(b for _, b in SHP_OUTLINE) * widen:.1f} m "
        f"wide; DK_HeadFire blockers {states}; "
        f"tightest party ray margin {worst[0][0]:.2f} m ({worst[0][1]} y={worst[0][2]} z={worst[0][3]})")
    return o


# ================================================================ staff, chain, censer
def staff_points():
    foot = G0 - D0 * STAFF_BELOW
    junc = G0 + D0 * STAFF_ABOVE
    top = junc + D0 * FINIAL
    return foot, junc, top


def build_staff(col, iron, bronze, staff_mat):
    foot, junc, top = staff_points()
    side = Vector((0, 1, 0))
    bx = _perp(Vector((-1, 0, 0)), D0)                    # bracket direction (towards -X)
    by = D0.cross(bx)
    bm = bmesh.new()
    L = (junc - foot).length
    n = 150
    for s in range(3):
        path = []
        for i in range(n + 1):
            t = i / n
            ang = 2 * math.pi * (t * L / 1.15) + s * 2 * math.pi / 3
            rr = core.lerp(0.06, 0.045, t)
            c = foot + D0 * (t * L)
            path.append(c + (bx * math.cos(ang) + by * math.sin(ang)) * rr)
        _sweep(bm, path, lambda i, p=path: (p[i] - (foot + D0 * (i / n * L))), (0.052, 0.052), (0.038, 0.038), 8)
    staff_wood = core.bmesh_object("DK_Staff", bm, col, staff_mat, smooth=True)
    # iron + bronze fittings, bracket, finial
    bm = bmesh.new()
    _bm_tube(bm, foot, foot + D0 * 0.35, 0.05, 0.1, 8)                         # foot ferrule
    for t in (0.18, 0.42, 0.63, 0.86):
        c = foot + D0 * (L * t)
        _bm_tube(bm, c - D0 * 0.05, c + D0 * 0.05, 0.115, 0.115, 8)
    _bm_tube(bm, junc - D0 * 0.12, junc + D0 * 0.12, 0.12, 0.1, 6)           # junction collar
    _bm_tube(bm, junc, top, 0.07, 0.004, 4)                                   # needle finial
    _bm_tube(bm, top - D0 * 0.7, top - D0 * 0.58, 0.06, 0.06, 6)
    # bracket arm to the chain ring, slightly drooping, with a scroll underneath
    ring_c = PIVOT0 + Vector((0, 0, 0.085))
    arm_end = ring_c + Vector((0.02, 0, 0.08))
    hdir = Vector((arm_end.x - junc.x, arm_end.y - junc.y, 0.0)).normalized()    # r3: the crook runs in/forward
    side = hdir.cross(Vector((0, 0, 1)))
    arm = [junc.lerp(arm_end, t) + Vector((0, 0, 0.22 * math.sin(math.pi * t ** 0.8))) for t in np.linspace(0, 1, 22)]
    _sweep(bm, arm, lambda i: side, (0.065, 0.05), (0.045, 0.035), 6)
    scroll = []
    c0 = junc.lerp(arm_end, 0.4) - Vector((0, 0, 0.30))
    for t in np.linspace(0, 1, 30):
        a = math.pi * 0.5 + t * math.pi * 2.6
        r = 0.30 * (1 - 0.75 * t)
        scroll.append(c0 + hdir * (r * math.cos(a) * 1.3) + Vector((0, 0, r * math.sin(a))))
    scroll.insert(0, junc - D0 * 0.5)
    _sweep(bm, scroll, lambda i: side, (0.03, 0.025), (0.02, 0.018), 6)
    ring = [ring_c + Vector((0.085 * math.cos(t), 0, 0.085 * math.sin(t))) for t in np.linspace(0, 2 * math.pi, 17)]
    _sweep(bm, ring, lambda i: Vector((0, 1, 0)), (0.02, 0.02), (0.02, 0.02), 6, None, cap=False)
    fit = core.bmesh_object("DK_StaffIron", bm, col, iron, smooth=True)
    core.smooth_by_angle(fit, 40)
    fit.parent = staff_wood
    return staff_wood, fit


def _link_mesh(name, mat):
    bm = bmesh.new()
    ring = []
    for t in np.linspace(0, 2 * math.pi, 13):
        ring.append(Vector((0.032 * math.cos(t), 0.0, 0.055 * math.sin(t) * 1.15)))
    _sweep(bm, ring, lambda i: Vector((0, 1, 0)), (0.013, 0.013), (0.013, 0.013), 6, None, cap=False)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    me.materials.append(mat)
    me.shade_smooth()
    return me


def build_censer(col, iron, flame_mat):
    """Miniature lantern (1.2 m x 0.55 m), local origin at its centre."""
    bm = bmesh.new()
    hz = CENSER_HALF
    r = 0.27

    def hx(rr, z):
        return [Vector((rr * math.cos(k * math.pi / 3 + math.pi / 6), rr * math.sin(k * math.pi / 3 + math.pi / 6), z))
                for k in range(6)]

    for k in range(6):
        a = math.pi / 6 + k * math.pi / 3
        path = [Vector(((r + 0.03 * math.sin(math.pi * t)) * math.cos(a), (r + 0.03 * math.sin(math.pi * t)) * math.sin(a),
                        -hz + 0.25 + t * 0.62)) for t in np.linspace(0, 1, 8)]
        _sweep(bm, path, lambda i, a=a: Vector((math.cos(a), math.sin(a), 0)), (0.022, 0.02), (0.022, 0.02), 4)
    for z in (-hz + 0.25, hz - 0.13):
        ring = hx(r, z)
        _sweep(bm, ring + [ring[0]], lambda i: Vector((0, 0, 1)), (0.025, 0.03), (0.025, 0.03), 4, None, cap=False)
    # bottom bowl + roof
    bot = [bm.verts.new(p) for p in hx(r, -hz + 0.25)] + [bm.verts.new(p) for p in hx(0.08, -hz)]
    for k in range(6):
        bm.faces.new((bot[(k + 1) % 6], bot[k], bot[6 + k], bot[6 + (k + 1) % 6]))
    bm.faces.new(bot[6:])
    roof = [bm.verts.new(p) for p in hx(r + 0.05, hz - 0.13)]
    apex = bm.verts.new(Vector((0, 0, hz - 0.03)))
    for k in range(6):
        bm.faces.new((roof[k], roof[(k + 1) % 6], apex))
    bm.faces.new(roof[::-1])
    ring = [Vector((0, 0.05 * math.cos(t), hz + 0.02 + 0.05 * math.sin(t))) for t in np.linspace(0, 2 * math.pi, 13)]
    _sweep(bm, ring, lambda i: Vector((1, 0, 0)), (0.014, 0.014), (0.014, 0.014), 4, None, cap=False)
    censer = core.bmesh_object("DK_Censer", bm, col, iron, smooth=True)
    core.smooth_by_angle(censer, 40)
    # small flame inside (2 crossed cards)
    verts, faces, uvs, cids = [], [], [], []
    for k in range(2):
        a = k * math.pi / 2 + 0.4
        dx, dy = math.cos(a), math.sin(a)
        b = len(verts)
        for (s, z, uu, vv) in ((-0.15, -hz + 0.26, 0, 0), (0.15, -hz + 0.26, 1, 0), (0.15, hz - 0.18, 1, 1),
                               (-0.15, hz - 0.18, 0, 1)):
            verts.append((dx * s, dy * s, z))
            uvs.append((uu, vv))
            cids.append(7.0 + k)
        faces.append((b, b + 1, b + 2, b + 3))
    me = bpy.data.meshes.new("DK_CenserFlame")
    me.from_pydata(verts, [], faces)
    me.update()
    _set_uv(me, uvs)
    at = me.attributes.new("cid", "FLOAT", "POINT")
    at.data.foreach_set("value", np.asarray(cids, dtype=np.float32))
    me.materials.append(flame_mat)
    fl = core.new_object("DK_CenserFlame", me, col)
    fl.parent = censer
    fl.visible_shadow = False
    return censer, fl


def chain_state(f):
    """World transforms of the censer and the 24 chain links at global frame f.
    Returns (censer Matrix, [link Matrix ...])."""
    piv = pivot_at(f)
    th = clock.censer_angle(f)

    def hang(theta, k_dist):
        return piv + Vector((0.0, k_dist * math.sin(theta), -k_dist * math.cos(theta)))

    links = []
    if f < F_CUT or not (S15.f0 <= f <= S15.f1):
        rot = Matrix.Rotation(th, 4, "X")
        for k in range(CHAIN_N):
            p = hang(th, (k + 0.5) * CHAIN_PITCH)
            links.append(Matrix.Translation(p) @ rot @ Matrix.Rotation(math.pi / 2 * (k % 2), 4, "Z"))
        cm = Matrix.Translation(hang(th, 3.0)) @ rot
        return cm, links
    # --- S15 after the cut: upper links dangle from the moving pivot, the rest falls with the censer
    th0 = clock.censer_angle(F_CUT)
    w0 = (clock.censer_angle(F_CUT + 1) - clock.censer_angle(F_CUT - 1)) * FPS / 2.0
    dt = (f - F_CUT) / FPS
    damp = math.exp(-dt * 1.2)
    th_up = th0 * math.cos(dt * 2 * math.pi / 2.0) * damp
    rot_up = Matrix.Rotation(th_up, 4, "X")
    for k in range(CUT_LINK):
        p = piv + Vector((0.0, (k + 0.5) * CHAIN_PITCH * math.sin(th_up), -(k + 0.5) * CHAIN_PITCH * math.cos(th_up)))
        links.append(Matrix.Translation(p) @ rot_up @ Matrix.Rotation(math.pi / 2 * (k % 2), 4, "Z"))
    piv_cut = pivot_at(F_CUT)
    c0 = piv_cut + Vector((0.0, 3.0 * math.sin(th0), -3.0 * math.cos(th0)))
    vy = 3.0 * w0 * math.cos(th0)
    T = (F_LAND - F_CUT) / FPS
    if f <= F_LAND:
        tt = dt
        c = c0 + Vector((0.0, vy * tt, -3.4 * (tt / T) ** 2))
        cm = Matrix.Translation(c) @ Matrix.Rotation(th0 + w0 * tt * 0.6, 4, "X")
        rot = Matrix.Rotation(th0 + w0 * tt * 0.6, 4, "X")
        for k in range(CUT_LINK, CHAIN_N):
            dk = 3.0 - (k + 0.5) * CHAIN_PITCH
            p = c + rot.to_3x3() @ Vector((0, 0, dk))
            links.append(Matrix.Translation(p) @ rot @ Matrix.Rotation(math.pi / 2 * (k % 2), 4, "Z"))
        return cm, links
    # landed: bounce, tip over towards -X, chain links pile on the ground
    land = c0 + Vector((0.0, vy * T, -3.4))
    ta = (f - F_LAND) / FPS
    tip = core.ease_out(core.clamp(ta / 0.45)) * math.radians(78)
    bounce = 0.12 * max(0.0, math.sin(min(ta / 0.25, 1.0) * math.pi)) * (1.0 if ta < 0.25 else 0.0)
    # rotate about the bottom-front edge
    pivot_edge = land + Vector((-0.27, 0.0, -CENSER_HALF))
    R = Matrix.Rotation(-tip, 4, "Y")
    cm = Matrix.Translation(pivot_edge) @ R @ Matrix.Translation(-pivot_edge) @ Matrix.Translation(land + Vector((0, 0, bounce)))
    top = cm @ Vector((0, 0, CENSER_HALF + 0.05))
    for k in range(CUT_LINK, CHAIN_N):
        j = k - CUT_LINK
        start = land + Vector((0.0, 0.0, CENSER_HALF + 0.05 + (CHAIN_N - 1 - k) * CHAIN_PITCH))
        a = 2.3 * j
        rest = Vector((top.x - 0.25 - 0.12 * math.cos(a) * (1 + 0.15 * j), top.y + 0.12 * math.sin(a) * (1 + 0.15 * j),
                       0.03 + 0.012 * (j % 3)))
        delay = (CHAIN_N - 1 - k) * 0.025
        kk = core.ease_in(core.clamp((ta - delay * 0.3) / (0.25 + delay)))
        p = start.lerp(rest, kk)
        p.z = max(p.z, 0.03)
        lr = Matrix.Rotation(kk * (math.pi / 2), 4, "Y") @ Matrix.Rotation(math.pi / 2 * (k % 2) + a, 4, "Z")
        links.append(Matrix.Translation(p) @ lr)
    return cm, links


# ================================================================ robe (front skirt; contact hem X = 54.0)
SLIT_HW = 0.62                                   # half-width of the front split (two panels ~1.2 m apart)


def slit_hw(z):
    """Half-width (m) of the robe's front split at height z: closed at the chest, open 1.24 m over the legs,
    closing again just above the pooled hem so the contact hem X = 54.0 stays whole across Y -1.5..1.5."""
    if z >= 0.55:                                # a coat parting: closed at the chest, r5 fully open from the hips
        return SLIT_HW * core.smoothstep(4.65, 2.9, z)      # (r3 opened only below the knees: legs hidden)
    return SLIT_HW * core.smoothstep(0.30, 0.55, z)


def robe_param(nu=64, nv=34):
    """Under-robe: a pleated sheet from the chest (z 4.86) that pools on the ground; the pooled front edge is the
    shadow-contact line X = 54.0 (Y -1.5..1.5). r3: an open sheet whose two front edges part from the chest down
    (slit_hw) so the legs show. Returns verts ((nu+1)*nv, 3), uv, slit-edge weight, nu+1, nv."""
    cx = 55.15
    vs = np.linspace(0, 1, nv)
    x0, x1, yh, rr = 54.0, 56.25, 1.9, 0.5      # hem: rounded rectangle, flat front for |y| <= 1.4..1.5

    def hem_pt(psi):
        d = Vector((-math.cos(psi), -math.sin(psi)))
        lo, hi = 0.0, 4.0
        for _ in range(40):
            mid = (lo + hi) / 2
            p = Vector((cx, 0.0)) + d * mid
            qx = max(x0 + rr - p.x, p.x - (x1 - rr), 0.0)
            qy = max(abs(p.y) - (yh - rr), 0.0)
            lo, hi = (mid, hi) if math.hypot(qx, qy) <= rr else (lo, mid)
        return Vector((cx, 0.0)) + d * lo

    VK = 0.8                                     # column / pool split
    nc = nu + 1
    V = np.zeros((nc, nv, 3))
    UV = np.zeros((nc, nv, 2))
    SL = np.zeros((nc, nv))
    for j, v in enumerate(vs):
        if v <= VK:
            t = v / VK
            z = 4.86 + (0.32 - 4.86) * t
            ry = 0.68 + (1.04 - 0.68) * t ** 0.8
        else:
            t = (v - VK) / (1.0 - VK)
            z = 0.32 * (1.0 - t) ** 2.2 + 0.004
            ry = 9.0
        yg = slit_hw(z) if v <= VK else 0.0
        psi_a = math.asin(min(yg / ry, 0.95))
        for i in range(nc):
            u = i / nu
            psi = psi_a + (2 * math.pi - 2 * psi_a) * u
            c, sn = math.cos(psi), math.sin(psi)
            top = Vector((cx - (0.58 if c > 0 else 0.62) * c, -0.68 * sn))
            knee = Vector((cx - (0.86 if c > 0 else 0.9) * c, -1.04 * sn))
            if v <= VK:
                p = top.lerp(knee, t ** 0.8)
            else:
                p = knee.lerp(hem_pt(psi), 1.0 - (1.0 - t) ** 1.6)
            amp = 0.09 * min(1.0, v * 1.6)
            pl = 0.5 + 0.5 * math.sin(16 * psi + 0.7 * math.sin(5 * psi))
            dirc = (p - Vector((cx, 0.0))).normalized()
            p = p - dirc * amp * pl                 # inward pleats keep the hem front on X = 54.0
            V[i, j] = (p.x, p.y, z)
            UV[i, j] = (psi / (2 * math.pi), v)
            k = min(i, nu - i)
            SL[i, j] = max(0.0, 1.0 - k / 2.5) * core.smoothstep(0.0, 0.2, yg)
    return V.reshape(-1, 3), UV.reshape(-1, 2), SL.ravel(), nc, nv


def build_robe(col, mat):
    V, UV, SL, nc, nv = robe_param()
    q = _grid_quads(nc, nv)[:, ::-1]           # normals out of the robe (the inside glows through 'Backfacing')
    ob = _mesh_from_np("DK_Robe", V, q, col, mat)
    _set_uv(ob.data, UV)
    at = ob.data.attributes.new("dk_slit", "FLOAT", "POINT")
    at.data.foreach_set("value", SL.astype(np.float32))
    ob.data.shade_smooth()
    # check the contact line and the split
    P = V.reshape(nc, nv, 3)
    front = P[:, -1]
    sel = front[(np.abs(front[:, 1]) <= 1.5) & (front[:, 0] < 55.15)]
    log(f"robe hem front X: min {sel[:, 0].min():.3f} max {sel[:, 0].max():.3f} (Y -1.5..1.5)")
    gap = P[0, :, 1] - P[-1, :, 1]
    jm = int(np.argmax(np.abs(gap)))
    log(f"robe front split: {abs(gap[jm]):.2f} m wide at z {P[0, jm, 2]:.2f}, open over z "
        f"{P[0, np.abs(gap) > 0.3, 2].min():.2f}-{P[0, np.abs(gap) > 0.3, 2].max():.2f}")
    return ob


# ================================================================ cloak (cape) rest shape
CAPE_T_Z = 5.40                         # r3: the cloak starts under the yoke round the neck ...
SHOULDER_B = 2.05                       # ... and runs over the 4 m shoulder ring (half-width 2.05 m)
PHI0 = 86.0                             # front edges just in front of the shoulder points: the arms come out
TRAIN_X = 64.5                          # back-centre hem: 57.7 (where the cloth meets the ground) + 6.8


def _cape_top(phi):
    """Neck point N and shoulder-ring point R of the meridian at angle phi (0 = front, 180 = back)."""
    c, s = math.cos(phi), math.sin(phi)
    an = 0.95 if c > 0 else 1.06                         # just inside the yoke
    N = Vector((AX.x - an * c, -1.13 * s, CAPE_T_Z - 0.03 * c))
    ar = 0.95 if c > 0 else 1.30
    R = Vector((AX.x - ar * c, -SHOULDER_B * s, CAPE_T_Z - 0.48 * s * s - 0.02))   # sloping shoulders
    return N, R


def _cape_meridian(u):
    """Polyline (N,3) of the cape meridian at u (0 left front edge, 0.5 back, 1 right front edge).
    r3: neck ring -> over the 4 m shoulder ring (shoulders slope ~0.5 m) -> bell -> ground -> train."""
    phi = math.radians(core.lerp(PHI0, 360.0 - PHI0, u))
    N, R = _cape_top(phi)
    out = Vector((R.x - AX.x, R.y, 0.0)).normalized()
    phid = math.radians(core.lerp(105.0, 255.0, u))
    D = Vector((56.0 - 1.7 * math.cos(phid), -3.2 * math.sin(phid), 0.0))       # sides fall behind the body
    outd = Vector((D.x - 56.0, D.y, 0.0)).normalized()
    w = 2 * u - 1
    Hm = Vector((TRAIN_X - 3.4 * w * w, 4.5 * w, 0.0))   # 9 m hem; the train runs 6.8 m behind the back
    C = N.lerp(R, 0.55) + Vector((0, 0, 0.16)) + out * 0.04       # rounded shoulder over the ring
    shoulder = [N.lerp(C, t).lerp(C.lerp(R, t), t) for t in np.linspace(0, 1, 14)]
    # r4: a bell, not a box: the side leaves the shoulder ring already sloping out and keeps widening all the way
    # down (half-width 2.05 at the shoulder, ~2.25 at z 3.7, ~2.45 at z 2.4, ~2.7 at z 1.1, ~3.05 at the ground)
    B1 = R + out * 0.28 + Vector((0, 0, -1.45))
    B2 = D + Vector((0, 0, 1.3)) - outd * 0.55
    hang = [_bezier(R, B1, B2, D, t) for t in np.linspace(0, 1, 90)[1:]]
    trail = [D.lerp(Hm, t) for t in np.linspace(0, 1, 70)[1:]]
    pts = np.array([tuple(p) for p in shoulder + hang + trail])
    # round the hang/trail corner (pooling cloth)
    ic = len(shoulder) + len(hang) - 1
    for _ in range(40):
        sm = pts.copy()
        lo, hi = max(1, ic - 14), min(len(pts) - 2, ic + 10)
        sm[lo:hi + 1] = 0.25 * pts[lo - 1:hi] + 0.5 * pts[lo:hi + 1] + 0.25 * pts[lo + 1:hi + 2]
        pts = sm
    pts[:, 2] = np.maximum(pts[:, 2], 0.0)
    return pts


def _shoulder_len(u):
    phi = math.radians(core.lerp(PHI0, 360.0 - PHI0, u))
    N, R = _cape_top(phi)
    return (R - N).length + 0.1


def _resample(pts, n):
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n)
    out = np.stack([np.interp(t, s, pts[:, k]) for k in range(3)], 1)
    return out, t


def cape_grid(us, nv):
    """Rest positions (len(us), nv, 3) with pleats and folds, and arc length from the top (len(us), nv)."""
    P = np.zeros((len(us), nv, 3))
    S = np.zeros((len(us), nv))
    for i, u in enumerate(us):
        pts, s = _resample(_cape_meridian(float(u)), nv)
        P[i], S[i] = pts, s
    # pleats: hang part pushed along the horizontal outward direction, trail ridges raise z
    u2 = np.asarray(us)[:, None]
    L = S[:, -1:]
    v = S / L
    pl = np.sin(2 * math.pi * 5.0 * u2 + 0.8 * np.sin(9.0 * u2))
    hang = np.clip(P[:, :, 2] / 0.6, 0, 1)
    amp = 0.045 * np.clip(v / 0.3, 0, 1) ** 1.2          # r3: shallow folds (deep pleats read as towel stripes)
    out = P[:, :, :2] - np.array([AX.x, 0.0])
    out /= np.maximum(np.linalg.norm(out, axis=2, keepdims=True), 1e-6)
    P[:, :, :2] += out * (amp * pl * hang)[:, :, None]
    trail = 1.0 - hang
    fade = np.clip((1.0 - v) / 0.25, 0, 1)
    ridge = 0.07 * (0.5 + 0.5 * pl) * fade + 0.04 * np.clip(np.sin(S * 2 * math.pi / 0.95 + 3 * u2), 0, None) * fade
    P[:, :, 2] += ridge * trail
    P[:, :, 2] = np.maximum(P[:, :, 2], 0.0) + 0.015
    return P, S


def build_cloak_mesh(col, mat):
    us = np.linspace(0, 1, NU)
    P, S = cape_grid(us, NV)
    q = _grid_quads(NU, NV)[:, ::-1]          # winding -> normals point OUT of the cloak (scales sit outside)
    ob = _mesh_from_np("DK_Cloak", P.reshape(-1, 3), q, col, mat)
    UV = np.stack([np.repeat(us, NV), (S / S[:, -1:]).ravel()], 1)
    _set_uv(ob.data, UV)
    ob.data.shade_smooth()
    # pin / goal weights: top rows pinned, hanging part strongly held, trail softer
    vg = ob.vertex_groups.new(name="dk_pin")
    vv = (S / S[:, -1:]).ravel()
    z = P[:, :, 2].ravel()
    sl = np.repeat([_shoulder_len(float(u)) for u in us], NV)
    sv = S.ravel()
    for i in range(len(vv)):
        if vv[i] < 1.5 / (NV - 1) or sv[i] < sl[i]:       # neck + the roll over the shoulder ring hold
            w = 1.0
        elif z[i] > 0.5:
            w = 0.36 - 0.24 * vv[i]
        else:
            w = 0.16
        vg.add([i], float(w), "REPLACE")
    log(f"cloak rest: {NU}x{NV}, meridian length {S[:, -1].min():.1f}-{S[:, -1].max():.1f} m, "
        f"hem width {P[:, -1, 1].max() - P[:, -1, 1].min():.1f} m, train to X={P[:, -1, 0].max():.2f}")
    return ob, P, S


def scale_points(n_target=N_SCALES):
    """Fish-scale rows on the cape rest surface: uv per scale, arc length down the cape, random."""
    us = np.linspace(0, 1, 161)
    P, S = cape_grid(us, 241)
    L = S[:, -1]

    def rows(k):
        ds, dw = 0.15 * k, 0.215 * k
        out = []
        smax = L.max()
        r = 0
        s = 0.06
        while s < smax - 0.15:
            ok = L - 0.12 > s
            if ok.sum() > 2:
                idx = np.nonzero(ok)[0]
                vv = s / L[idx]
                pts = np.stack([np.array([np.interp(vv[j], S[i] / L[i], P[i, :, c]) for c in range(3)])
                                for j, i in enumerate(idx)])
                seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
                # split where the curve leaves the valid range (gaps)
                cum = np.concatenate([[0.0], np.cumsum(seg)])
                off = (dw * 0.5) if (r % 2) else 0.0
                tq = np.arange(off + dw * 0.25, cum[-1], dw)
                uq = np.interp(tq, cum, us[idx])
                vq = s / np.interp(uq, us, L)
                for uu, vvq in zip(uq, vq):
                    out.append((uu, vvq, s))
            s += ds
            r += 1
        return out

    k = 1.0
    pts = rows(k)
    for _ in range(3):
        k *= math.sqrt(len(pts) / n_target)
        pts = rows(k)
    if len(pts) < n_target:
        k *= 0.99
        pts = rows(k)
    pts = sorted(pts, key=lambda p: p[2])[:n_target]      # drop the excess at the hem end
    rng = np.random.default_rng(0x5E1A + 7)
    rnd = rng.random(len(pts))
    return np.asarray(pts), rnd, k


def build_scale_proto(col, mat):
    """One slate scale 0.35 x 0.5 m, attachment edge at the origin, hanging along -Y, normal +Z."""
    bm = bmesh.new()
    rim = bm.verts.layers.float.new("rim")
    tipl = bm.verts.layers.float.new("tip")
    outline = []
    N = 24
    for i in range(N):
        t = i / N
        a = 2 * math.pi * t
        x = 0.175 * math.sin(a)
        y = -0.25 + 0.25 * math.cos(a)
        y = y - 0.06 * max(0.0, -math.cos(a)) ** 3      # slightly pointed lower tip
        outline.append(Vector((x, y, 0.0)))
    c = Vector((0.0, -0.25, 0.0))

    def lift(p, k):
        d = (p.x / 0.175) ** 2 + ((p.y + 0.25) / 0.27) ** 2
        return 0.014 * (1 - min(d, 1.0)) * k          # r4: a nearly flat plate (a domed scale glints like a sequin)

    top_c = bm.verts.new(c + Vector((0, 0, 0.014 + 0.012)))
    top_c[rim] = 0.0
    inner, outer, under = [], [], []
    for p in outline:
        pi = c.lerp(p, 0.8)
        vi = bm.verts.new(pi + Vector((0, 0, lift(pi, 1.0) + 0.012)))
        vi[rim] = 0.78
        vo = bm.verts.new(p + Vector((0, 0, 0.012)))
        vo[rim] = 1.0
        vu = bm.verts.new(p + Vector((0, 0, -0.004)))
        vu[rim] = 1.0
        inner.append(vi)
        outer.append(vo)
        under.append(vu)
    for i in range(N):
        j = (i + 1) % N
        bm.faces.new((top_c, inner[j], inner[i]))
        bm.faces.new((inner[i], inner[j], outer[j], outer[i]))
        bm.faces.new((outer[i], outer[j], under[j], under[i]))
    bm.faces.new(under)
    # the free end rises off the cloth and curls out: each row casts a thin shadow line on the next
    for v in bm.verts:
        tp = min(max(-v.co.y / 0.53, 0.0), 1.0)
        v[tipl] = tp
        v.co.z += 0.012 * tp + 0.008 * tp ** 3          # r4: flatter still (no fringe at grazing angles)
    o = core.bmesh_object("DK_ScaleProto", bm, col, mat, smooth=True)
    core.smooth_by_angle(o, 60)
    return o


def build_scale_points(col, pts, rnd):
    me = bpy.data.meshes.new("DK_ScalePts")
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", np.zeros(len(pts) * 3, dtype=np.float32))
    a = me.attributes.new("suv", "FLOAT_VECTOR", "POINT")
    suv = np.zeros((len(pts), 3), dtype=np.float32)
    suv[:, 0] = pts[:, 0]
    suv[:, 1] = pts[:, 1]
    a.data.foreach_set("vector", suv.ravel())
    a = me.attributes.new("sdn", "FLOAT", "POINT")
    a.data.foreach_set("value", pts[:, 2].astype(np.float32))
    a = me.attributes.new("rnd", "FLOAT", "POINT")
    a.data.foreach_set("value", rnd.astype(np.float32))
    return core.new_object("DK_ScalePts", me, col)


# ================================================================ geometry nodes
def gn_reveal_tree():
    """Delete faces above the condensation height H (+ jitter) and write 'dk_front' for the shader."""
    tree, gi, go = core.gn_tree("DK_RevealGN", [("H", "NodeSocketFloat")])
    g = _G(tree)
    geo = gi.outputs["Geometry"]
    Hs = gi.outputs["H"]
    pos = g.n("GeometryNodeInputPosition").outputs[0]
    z = g.sep(pos)[2]
    jit = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(pos, 1.7, 2.0), 0.5), 0.6)
    over = g.math("GREATER_THAN", g.math("ADD", z, jit), Hs)
    dele = g.n("GeometryNodeDeleteGeometry", domain="FACE", mode="ALL")
    g.L(geo, dele.inputs["Geometry"])
    g.L(over, dele.inputs["Selection"])
    front = g.math("SUBTRACT", 1.0, g.math("DIVIDE", g.math("SUBTRACT", Hs, g.math("ADD", z, jit)), 0.7), clamp=True)
    st = g.n("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    g.L(dele.outputs[0], st.inputs["Geometry"])
    st.inputs["Name"].default_value = "dk_front"
    g.L(front, _sock(st.inputs, "Value"))
    g.L(st.outputs[0], go.inputs["Geometry"])
    return tree


def gn_scales_tree(pts_obj, proto_obj):
    tree, gi, go = core.gn_tree("DK_ScalesGN", [("H", "NodeSocketFloat"), ("Amp", "NodeSocketFloat")])
    g = _G(tree)
    cloak = gi.outputs["Geometry"]
    Hs = gi.outputs["H"]
    # --- the cloth itself (reveal + front glow)
    pos = g.n("GeometryNodeInputPosition").outputs[0]
    z = g.sep(pos)[2]
    jit = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(pos, 1.7, 2.0), 0.5), 0.6)
    dele = g.n("GeometryNodeDeleteGeometry", domain="FACE", mode="ALL")
    g.L(cloak, dele.inputs["Geometry"])
    g.L(g.math("GREATER_THAN", g.math("ADD", z, jit), Hs), dele.inputs["Selection"])
    front = g.math("SUBTRACT", 1.0, g.math("DIVIDE", g.math("SUBTRACT", Hs, g.math("ADD", z, jit)), 0.7), clamp=True)
    st = g.n("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
    g.L(dele.outputs[0], st.inputs["Geometry"])
    st.inputs["Name"].default_value = "dk_front"
    g.L(front, _sock(st.inputs, "Value"))
    cloth_out = st.outputs[0]
    # --- scale points sampled on the deformed cloth by their rest UV
    oi = g.n("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    oi.inputs["Object"].default_value = pts_obj
    pts = _sock(oi.outputs, "Geometry")
    suv = _sock(g.n("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR").outputs, "Attribute")
    suv_node = suv.node
    suv_node.inputs["Name"].default_value = "suv"
    uvmap_n = g.n("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR")
    uvmap_n.inputs["Name"].default_value = "UVMap"
    uvmap = _sock(uvmap_n.outputs, "Attribute")

    def sample(value, uv):
        s = g.n("GeometryNodeSampleUVSurface", data_type="FLOAT_VECTOR")
        g.L(cloak, s.inputs["Mesh"])
        g.L(value, _sock(s.inputs, "Value"))
        g.L(uvmap, _sock(s.inputs, "UV Map", "Source UV Map"))
        g.L(uv, _sock(s.inputs, "Sample UV"))
        return _sock(s.outputs, "Value")

    pos_c = g.n("GeometryNodeInputPosition").outputs[0]
    nrm_c = _sock(g.n("GeometryNodeInputNormal").outputs, "Normal")
    p = sample(pos_c, suv)
    nrm = g.vmath("NORMALIZE", sample(nrm_c, suv))
    p2 = sample(pos_c, g.vmath("ADD", suv, (0.0, 0.006, 0.0)))
    tang = g.vmath("NORMALIZE", g.vmath("SUBTRACT", p2, p))
    sdn = _sock(g.n("GeometryNodeInputNamedAttribute", data_type="FLOAT").outputs, "Attribute")
    sdn.node.inputs["Name"].default_value = "sdn"
    rnd = _sock(g.n("GeometryNodeInputNamedAttribute", data_type="FLOAT").outputs, "Attribute")
    rnd.node.inputs["Name"].default_value = "rnd"
    t = _sock(g.n("GeometryNodeInputSceneTime").outputs, "Seconds")
    # ripple: phase wave running down the cape at 2 m/s, wavelength 2.6 m
    ph = g.math("DIVIDE", g.math("SUBTRACT", sdn, g.math("MULTIPLY", t, 2.0)), 2.6)
    wave = g.math("POWER", g.math("MAXIMUM", g.math("SINE", g.math("MULTIPLY", ph, 2 * math.pi)), 0.0), 1.5)
    ang = g.math("ADD", g.math("MULTIPLY", wave, gi.outputs["Amp"]), g.math("MULTIPLY", rnd, 0.012))   # r4: less jitter
    r1 = g.n("FunctionNodeAlignRotationToVector", axis="Z", pivot_axis="AUTO")
    g.L(nrm, r1.inputs["Vector"])
    r2 = g.n("FunctionNodeAlignRotationToVector", axis="Y", pivot_axis="Z")
    g.L(r1.outputs[0], r2.inputs["Rotation"])
    g.L(g.vmath("SCALE", tang, None, -1.0), r2.inputs["Vector"])
    aa = g.n("FunctionNodeAxisAngleToRotation")
    aa.inputs["Axis"].default_value = (1.0, 0.0, 0.0)
    g.L(g.math("MULTIPLY", ang, -1.0), aa.inputs["Angle"])
    rr = g.n("FunctionNodeRotateRotation", rotation_space="LOCAL")
    g.L(r2.outputs[0], rr.inputs["Rotation"])
    g.L(aa.outputs[0], rr.inputs["Rotate By"])
    # reveal (S09): scales grow in as the condensation front passes them
    pz = g.sep(p)[2]
    sf = g.math("DIVIDE", g.math("ADD", g.math("SUBTRACT", Hs, pz), g.math("MULTIPLY", rnd, 0.3)), 0.35)
    sf = g.math("MINIMUM", g.math("MAXIMUM", sf, 0.0), 1.0)
    flash = g.math("MULTIPLY", g.math("SUBTRACT", 1.0, g.math("DIVIDE", g.math("SUBTRACT", Hs, pz), 1.2), clamp=True),
                   g.math("GREATER_THAN", sf, 0.0))
    size = g.math("MULTIPLY", sf, g.math("MULTIPLY_ADD", rnd, 0.25, 0.88))
    sp = g.n("GeometryNodeSetPosition")
    g.L(pts, sp.inputs["Geometry"])
    g.L(g.vmath("ADD", p, g.vmath("SCALE", nrm, None, 0.03)), sp.inputs["Position"])
    geo = sp.outputs[0]
    for name, val in (("dk_lift", wave), ("dk_flash", flash)):
        s = g.n("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain="POINT")
        g.L(geo, s.inputs["Geometry"])
        s.inputs["Name"].default_value = name
        g.L(val, _sock(s.inputs, "Value"))
        geo = s.outputs[0]
    s = g.n("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR", domain="POINT")    # r4: plate normal
    g.L(geo, s.inputs["Geometry"])
    s.inputs["Name"].default_value = "dk_nrm"
    g.L(nrm, _sock(s.inputs, "Value"))
    geo = s.outputs[0]
    po = g.n("GeometryNodeObjectInfo", transform_space="ORIGINAL")
    po.inputs["Object"].default_value = proto_obj
    iop = g.n("GeometryNodeInstanceOnPoints")
    g.L(geo, iop.inputs["Points"])
    g.L(g.math("GREATER_THAN", sf, 0.001), iop.inputs["Selection"])
    g.L(_sock(po.outputs, "Geometry"), iop.inputs["Instance"])
    g.L(rr.outputs[0], iop.inputs["Rotation"])
    g.L(size, iop.inputs["Scale"])
    join = g.n("GeometryNodeJoinGeometry")
    g.L(iop.outputs[0], join.inputs[0])
    g.L(cloth_out, join.inputs[0])
    g.L(join.outputs[0], go.inputs["Geometry"])
    return tree


# ================================================================ cloth bake -> PC2 cache
def _field_signature(sc):
    sig = []
    for o in sorted(sc.objects, key=lambda o: o.name):
        if o.name.startswith("WLD_") and o.field and o.field.type != "NONE":
            sig.append(f"{o.name}:{o.field.type}:{o.field.strength:.2f}:{o.field.flow:.2f}:{o.field.noise:.2f}")
    return sig


def _write_pc2(path, arr):
    n_frames, n_verts, _ = arr.shape
    tmp = path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as fh:
        fh.write(b"POINTCACHE2\0")
        fh.write(struct.pack("<iiffi", 1, n_verts, 0.0, 1.0, n_frames))
        fh.write(arr.astype("<f4").tobytes())
    os.replace(tmp, path)


WIND_PER_MPS = 25.0     # same Blender-strength-per-m/s scale as the world builder's WLD_Wind


def _add_temp_wind(sim_col, frames):
    """Local stand-in for the world's wind (6 m/s +X) + the gate-breath gust 1.5*pulse*(1-r/260) m/s towards
    the gate (BIBLE 2.4), used only when the scene has no WLD_Wind. Plane field along +X, strength keyed."""
    bpy.ops.object.effector_add(type="WIND", location=(40.0, 0.0, 4.0), rotation=(0.0, math.radians(90.0), 0.0))
    w = bpy.context.object
    w.name = "DK_WindTemp"
    core.link(w, sim_col)
    w.field.noise = 0.6
    w.field.flow = 0.0
    w.field.seed = 7
    kk = 1.0 - (clock.GATE_FIRE[0] - clock.KING_ROOT[0]) / 260.0

    def mps(f):
        return clock.WIND[0] + 1.5 * clock.pulse(f, "gate") * clock.gate_fire_level(f) * kk

    _key(w, "field.strength", frames, [WIND_PER_MPS * mps(f) for f in frames])
    return w


def cloth_cache(ctx, ob, sim_col, kcol):
    """Bake the cape for this shot (or reuse the PC2 cache) and leave a Mesh Cache modifier on `ob`."""
    sc = ctx.scene
    s = ctx.shot
    sig = _field_signature(sc)
    rest0 = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
    ob.data.vertices.foreach_get("co", rest0)
    geo = hashlib.md5(np.round(rest0, 3).tobytes()).hexdigest()[:6]      # rest shape change -> new bake
    tag = hashlib.md5(("|".join([CLOTH_VERSION, s.id, geo] + sig)).encode()).hexdigest()[:8]
    cdir = os.path.join(CACHE_DIR, "cloth", s.id)
    os.makedirs(cdir, exist_ok=True)
    path = os.path.join(cdir, f"cape_{CLOTH_VERSION}_{tag}.pc2")
    pre = 32
    fa = s.f0 - pre
    if not os.path.exists(path):
        t0 = time.time()
        frames = list(range(fa, s.f1 + 1))
        world_fields = [o for o in sc.objects if o.name.startswith("WLD_") and o.field and o.field.type != "NONE"]
        if world_fields and not any(o.name == "WLD_Wind" for o in world_fields):
            world_fields = []
        if world_fields:
            fcol = world_fields[0].users_collection[0]
            log(f"cloth uses world fields {[o.name for o in world_fields]} (collection {fcol.name})")
        else:
            _add_temp_wind(sim_col, frames)
            fcol = sim_col
            log("no WLD_ wind field: local temporary DK_WindTemp")
        cl = ob.modifiers.new("DK_Cloth", "CLOTH")
        st = cl.settings
        st.quality = 6
        st.mass = 3.0                    # BIBLE 6.2: heavy slate-scaled cloak
        st.air_damping = 0.5
        st.tension_stiffness = 80.0
        st.compression_stiffness = 80.0
        st.shear_stiffness = 30.0
        st.bending_stiffness = 12.0
        st.vertex_group_mass = "dk_pin"
        st.pin_stiffness = 2.5
        st.effector_weights.wind = 1.5     # the heavy cloak still answers the gate-breath gusts
        st.effector_weights.collection = fcol
        cs = cl.collision_settings
        cs.use_collision = True
        cs.collection = sim_col
        cs.distance_min = 0.01
        cs.use_self_collision = False
        pc = cl.point_cache
        pc.frame_start = fa
        pc.frame_end = s.f1
        bpy.context.view_layer.update()
        with bpy.context.temp_override(scene=sc, active_object=ob, object=ob, point_cache=pc):
            bpy.ops.ptcache.bake(bake=True)
        t1 = time.time()
        rest = np.empty(len(ob.data.vertices) * 3, dtype=np.float32)
        ob.data.vertices.foreach_get("co", rest)
        rest = rest.reshape(-1, 3)
        arr = np.empty((s.f1 - s.f0 + 1, len(rest), 3), dtype=np.float32)
        dg = bpy.context.evaluated_depsgraph_get()
        buf = np.empty(len(rest) * 3, dtype=np.float32)
        for i, f in enumerate(range(s.f0, s.f1 + 1)):
            sc.frame_set(f)
            ev = ob.evaluated_get(dg)
            ev.data.vertices.foreach_get("co", buf)
            arr[i] = buf.reshape(-1, 3)
        _write_pc2(path, arr)
        dmax = np.linalg.norm(arr - rest[None], axis=2)
        mot = np.linalg.norm(np.diff(arr, axis=0), axis=2)
        log(f"cloth baked {s.id} {len(frames)} f in {t1 - t0:.1f}s, read+write {time.time() - t1:.1f}s; "
            f"offset from rest mean {dmax.mean():.3f} max {dmax.max():.3f} m; motion/frame mean {mot.mean() * 100:.2f} cm "
            f"max {mot.max() * 100:.1f} cm -> {os.path.basename(path)}")
        ob.modifiers.remove(cl)
        sc.frame_set(s.f0)
    else:
        log(f"cloth cache hit {os.path.relpath(path, core.ROOT)}")
    mc = ob.modifiers.new("DK_ClothCache", "MESH_CACHE")
    mc.cache_format = "PC2"
    mc.filepath = path
    mc.frame_start = float(s.f0)
    mc.frame_scale = 1.0
    mc.time_mode = "FRAME"
    mc.play_mode = "SCENE"
    mc.deform_mode = "OVERWRITE"
    mc.interpolation = "LINEAR"
    mc.forward_axis = "POS_Y"
    mc.up_axis = "POS_Z"
    return path


def _cloth_fallback(ob):
    """BIBLE §10 fallback: GN-free sine/noise flutter via a Displace + Wave (kept for emergencies)."""
    wv = ob.modifiers.new("DK_Wave", "WAVE")
    wv.use_x = True
    wv.use_y = False
    wv.height = 0.08
    wv.width = 2.0
    wv.speed = 0.08
    wv.vertex_group = "dk_pin"
    wv.invert_vertex_group = True


# ================================================================ ward
WARD_H = 4.8            # height of the ward pane


def build_ward(col, mat):
    """An arc pane r = 6 m around DK_Root in front of the King (towards -X), leaning in slightly at the top
    (r 5.3 m at 4.8 m) like a lantern glass; it stays outside the censer's swing (4.5 m from the root)."""
    nu, nv = 81, 16
    span = math.radians(62)
    V, UV = [], []
    for i in range(nu):
        a = -span + 2 * span * i / (nu - 1)
        for j in range(nv):
            t = j / (nv - 1)
            hf = math.cos(0.5 * math.pi * min(abs(a) / span, 0.999)) ** 0.55   # arched top edge
            rr = 6.0 - 0.7 * (t * hf) ** 2
            x = clock.KING_ROOT[0] - rr * math.cos(a)
            y = rr * math.sin(a)
            z = WARD_H * t * hf
            V.append((x, y, z))
            UV.append((6.0 * (a + span), WARD_H * t))
    ob = _mesh_from_np("DK_Ward", np.asarray(V), _grid_quads(nu, nv), col, mat)
    _set_uv(ob.data, UV)
    ob.visible_shadow = False
    return ob


WARD_QUIET = (-14, 4)   # frames around clock.contact_frame() with no ward flash (motion review: the touch stays clean)


def ward_quiet():
    """Global frames (first, last) of the contact window in which the ward never flashes (S11 end + S12 start)."""
    fc = clock.contact_frame()
    return fc + WARD_QUIET[0], fc + WARD_QUIET[1]


def ward_env(f):
    """0..1 smooth flash around each swing extreme; > 0 only while clock.ward_on(f).
    Motion review: dark from contact-14 to contact+4 (S11 and S12 both call this, so the cut matches); a flash whose
    swing extreme falls in that window is dropped whole, so no stray tail is left after it; the attack is
    smoothstep**1.5 (first lit frame well under 20 %) instead of the old hard (1 - d/0.15)**0.6 ramp."""
    if not clock.ward_on(f):
        return 0.0
    q0, q1 = ward_quiet()
    if q0 <= f <= q1:
        return 0.0
    t = clock.t_world(clock.m_at(f))
    half = clock.CENSER_PERIOD / 2.0
    ph = (t - clock.CENSER_PERIOD / 4.0) % half
    d = min(ph, half - ph)
    # this flash's swing extreme, in frames (world time runs 1 s per FPS frames inside a shot)
    f_ext = f + (-ph if ph <= half / 2.0 else half - ph) * FPS
    if q0 <= f_ext <= q1:
        return 0.0
    return core.smoothstep(0.0, 1.0, 1.0 - d / 0.15) ** 1.5


# ================================================================ build
def build(ctx):
    sid = ctx.shot_id
    if sid not in KING_SHOTS:
        return
    t_start = time.time()
    s = ctx.shot
    frames = list(ctx.frames)
    col = core.collection("KING")
    sim = core.collection("KING_SIM", col)
    sim.hide_render = True
    os.makedirs(CACHE_DIR, exist_ok=True)

    iron = mat_iron("DK_M_Iron")
    rib_m = mat_rib()
    proxy_m = mat_shadow_proxy()
    cage_iron = mat_iron("DK_M_CageIron", heat=True)
    bronze = mat_bronze()
    wick = mat_wick()
    claw = mat_claw()
    robe_m = mat_robe()
    cloth_m = mat_cape_cloth()
    slate = mat_slate()
    staff_m = mat_staff()
    flame_m = mat_flame("DK_M_HeadFlame", 9.0)
    cflame_m = mat_flame("DK_M_CenserFlame", 6.0)
    core_m = mat_core()

    rig, poses = build_rig(col, frames)
    t1 = time.time()
    body = build_body(col, rig, wick)
    fingers = build_fingers(col, rig, claw)
    vambraces = build_vambraces(col, rig, rib_m)
    mantle = build_mantle(col, rig, rib_m, bronze, mat_collar_web())
    cage, flame, corev, light = build_head(col, rig, cage_iron, flame_m, core_m)
    # S13 (the King is behind the camera): the staged party spans |y| <= 3.6 at X~0, wider than the BIBLE band
    # (3.1 m); the proxy is widened there only so all four stand in the umbra (penumbra 0.31 m at the sheet)
    widen = 1.32 if sid == "S13" else 1.0
    if os.environ.get("DK_DEBUG_PROXYWIDEN"):   # TEST ONLY: widen the proxy to look for leaks at its edges
        widen *= float(os.environ["DK_DEBUG_PROXYWIDEN"])
        log(f"DEBUG shadow proxy widen x{widen:.2f}")
    proxy = build_shadow_proxy(col, rig, proxy_m, light, widen=widen)
    if os.environ.get("DK_DEBUG_SHQ"):          # TEST ONLY: final-quality shadow tracing in a draft still
        q = os.environ["DK_DEBUG_SHQ"]
        if q in ("1", "steps"):
            ctx.scene.eevee.shadow_step_count = 16
        if q in ("1", "res"):
            ctx.scene.eevee.shadow_resolution_scale = 1.0
        log(f"DEBUG shadow steps {ctx.scene.eevee.shadow_step_count}, resolution {ctx.scene.eevee.shadow_resolution_scale}")
    if os.environ.get("DK_DEBUG_NOPROXY"):      # TEST ONLY: A/B the fire-shadow proxy
        proxy.visible_shadow = False
        log("DEBUG shadow proxy disabled")
    staff, staff_fit = build_staff(col, iron, bronze, staff_m)
    robe = build_robe(col, robe_m)
    _key_matrix(staff, frames, [P["staff"] for P in poses])
    log(f"rig + body + props {time.time() - t1:.1f}s")
    foot, junc, top = staff_points()
    log(f"right arm rest: wrist {tuple(round(x, 2) for x in W_R0)}, reach {(W_R0 - S_R).length:.2f}/"
        f"{L_UP + L_FO:.2f} m; staff foot {tuple(round(x, 2) for x in foot)} top {tuple(round(x, 2) for x in top)}, "
        f"bracket {(PIVOT0 - junc).length:.2f} m")
    if sid == "S12":
        k = staff_delta(RAISE[1]) @ K_R0
        log(f"S12 raised fist (f{RAISE[1]}): {tuple(round(x, 2) for x in k)}; "
            f"{abs(k.y) - SHOULDER_B:.2f} m outside the shoulder ring, arm {math.degrees((k - S_R).angle(Vector((0, 0, -1)))):.0f} deg "
            f"from hanging; censer pivot {tuple(round(x, 2) for x in pivot_at(RAISE[1]))}")

    # censer + chain (keyed world transforms every frame)
    censer, cfl = build_censer(col, iron, cflame_m)
    link_me = _link_mesh("DK_ChainLink", iron)
    links = [core.new_object(f"DK_Chain_{k:02d}", link_me, col) for k in range(CHAIN_N)]
    states = [chain_state(f) for f in frames]
    _key_matrix(censer, frames, [st[0] for st in states])
    for k, lk in enumerate(links):
        _key_matrix(lk, frames, [st[1][k] for st in states])
    if sid == "S15":   # the censer flame gutters after landing
        nt = cflame_m.node_tree
        _key(nt, 'nodes["gutter"].outputs[0].default_value', frames,
             [1.0 if f < F_LAND else max(0.12, math.exp(-(f - F_LAND) / 10.0)) for f in frames])
    if sid == "S15":
        c0 = chain_state(F_CUT)[1][CUT_LINK]
        log(f"S15 chain at the cut f{F_CUT}: link {CUT_LINK} at {tuple(round(x, 3) for x in c0.translation)} "
            f"(arrow aims at {clock.S15_ARROW['hit']}); censer lands f{F_LAND} at "
            f"{tuple(round(x, 2) for x in chain_state(F_LAND)[0].translation)}")
        ds = staff_delta(clock.S15_STRIKE)
        a = ds @ (G0 - D0 * STAFF_BELOW)
        b = ds @ (G0 + D0 * STAFF_ABOVE)
        d = (C15 - a) - (b - a).normalized() * (C15 - a).dot((b - a).normalized())
        log(f"S15 staff axis distance to S15_CLASH at f{clock.S15_STRIKE}: {d.length * 100:.1f} cm")

    # head light: breathing with the shared pulse (R3), gated by presence in S09
    pres_head = [1.0] * len(frames)
    reveal_H = None
    if sid == "S09":
        def H_of(f):
            return -0.4 + 8.2 * clock.king_presence(f)
        reveal_H = H_of
        pres_head = [core.smoothstep(5.7, 7.1, H_of(f)) for f in frames]
    P0 = 480.0
    if os.environ.get("DK_DEBUG_HEADFIRE"):     # TEST ONLY: boost the head fire to see its shadows (light-link check)
        P0 *= float(os.environ["DK_DEBUG_HEADFIRE"])
        log(f"DEBUG head fire x{os.environ['DK_DEBUG_HEADFIRE']}")
    _key(light.data, "energy", frames,
         [P0 * (0.55 + 0.45 * clock.pulse(f, "head")) * ph for f, ph in zip(frames, pres_head)])
    if os.environ.get("DK_DEBUG_GATE") and not ctx.has("castle"):
        # TEST ONLY (never set by the integrator): stand-in for the castle's calibrated gate key so the
        # King's back is lit as it will be in the film when castle.py is not part of the test build.
        ld = bpy.data.lights.new("DK_DbgGateFire", "POINT")
        ld.shadow_soft_size = 1.2
        ld.color = H("#8A5CFF")[:3]
        gl = core.new_object("DK_DbgGateFire", ld, col)
        gl.location = clock.GATE_FIRE
        _key(ld, "energy", frames, [1.25e7 * clock.gate_fire_level(f) * (0.85 + 0.3 * clock.pulse(f, "gate"))
                                    for f in frames])
        log("DEBUG gate fire stand-in (DK_DEBUG_GATE)")

    # ward arcs (not in S13/S14: behind those cameras and they light nothing)
    if sid not in ("S13", "S14"):
        ward_m = mat_ward()
        ward = build_ward(col, ward_m)
        nt = ward_m.node_tree
        env = []
        colp = []
        for f in frames:
            e = ward_env(f)
            c = 0.0
            if sid == "S15" and f >= F_CUT:               # final flare, then the arc collapses
                k = (f - F_CUT) / 16.0
                e = 1.4 * max(0.0, 1.0 - k) ** 0.7 if k < 1 else 0.0
                c = core.clamp(k) ** 0.8
            if reveal_H is not None and clock.king_presence(f) < 1.0:
                e = 0.0
            env.append(e)
            colp.append(c)
        _key(nt, 'nodes["env"].outputs[0].default_value', frames, env)
        _key(nt, 'nodes["collapse"].outputs[0].default_value', frames, colp)
        q0, q1 = ward_quiet()
        if s.f0 <= q1 and q0 <= s.f1:
            lit = [f for f, e in zip(frames, env) if e > 0.0]
            log(f"ward quiet f{q0}-{q1} (contact f{clock.contact_frame()}); lit frames in shot "
                f"{lit[0] if lit else '-'}..{lit[-1] if lit else '-'} ({len(lit)}), "
                f"max in window {max([e for f, e in zip(frames, env) if q0 <= f <= q1] or [0.0]):.2f}")

    # cloak: cloth bake (cached) + slate scales
    t2 = time.time()
    cloak, P_rest, S_rest = build_cloak_mesh(col, cloth_m)
    floor = core.mesh_object("DK_ClothFloor", [(40, -15, 0), (70, -15, 0), (70, 15, 0), (40, 15, 0)], [(0, 1, 2, 3)], sim)
    # r3 (D2): collision helper only -- never rendered, never casts a shadow (it would z-fight the plaza)
    floor.hide_render = True
    for attr in ("visible_camera", "visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter"):
        if hasattr(floor, attr):
            setattr(floor, attr, False)
    floor.display_type = "WIRE"
    log(f"DK_ClothFloor (collision only): hide_render {floor.hide_render}, visible_camera "
        f"{getattr(floor, 'visible_camera', None)}, visible_shadow {floor.visible_shadow}, in {sim.name} "
        f"(hide_render {sim.hide_render})")
    floor.modifiers.new("Collision", "COLLISION")
    floor.collision.thickness_outer = 0.015
    try:
        floor.collision.cloth_friction = 8.0
    except AttributeError:
        pass
    try:
        cloth_cache(ctx, cloak, sim, col)
    except Exception as ex:  # noqa: BLE001  — BIBLE §10 fallback
        log(f"WARN cloth bake failed ({ex!r}); using the wave fallback")
        for m in list(cloak.modifiers):
            cloak.modifiers.remove(m)
        _cloth_fallback(cloak)
    t3 = time.time()
    spts, rnd, kspace = scale_points()
    pts_obj = build_scale_points(sim, spts, rnd)
    proto = build_scale_proto(sim, slate)
    tree = gn_scales_tree(pts_obj, proto)
    scale_mod = core.gn_modifier(cloak, tree, "DK_Scales", H=100.0, Amp=math.radians(4.0))
    log(f"cloak {time.time() - t2:.1f}s (scales {len(spts)}, spacing x{kspace:.2f}, points {time.time() - t3:.1f}s)")

    # S09 condensation: every mesh is revealed bottom-up by a keyed height
    if reveal_H is not None:
        rtree = gn_reveal_tree()
        keyf = [s.f0, s.f0 + 96, s.f0 + 132]
        keyv = [reveal_H(f) for f in keyf]
        targets = [body, robe, staff, staff_fit, cage, proxy] + fingers + vambraces + mantle
        for o in targets:
            md = core.gn_modifier(o, rtree, "DK_Reveal", H=-1.0)
            _key(o, core.gn_input_path(md, "H"), keyf, keyv)
        _key(cloak, core.gn_input_path(scale_mod, "H"), keyf, keyv)
        # small props pop in when the front passes them
        def f_at(zz):
            for f in range(s.f0 + 96, s.f1 + 1):
                if reveal_H(f) >= zz:
                    return f
            return s.f1
        for o, P in [(censer, states[0][0])] + [(lk, states[0][1][k]) for k, lk in enumerate(links)]:
            _key_visible(o, f_at(P.translation.z + 0.2), frames)
        _key_visible(cfl, f_at(4.4), frames)
        for nt in (flame_m.node_tree, core_m.node_tree):
            _key(nt, 'nodes["reveal"].outputs[0].default_value', frames, pres_head)
        _key(cflame_m.node_tree, 'nodes["reveal"].outputs[0].default_value', frames,
             [core.smoothstep(3.6, 4.6, reveal_H(f)) for f in frames])
        log(f"S09 condensation: H {keyv[1]:.1f} -> {keyv[2]:.1f} m over f{keyf[1]}-{keyf[2]}")

    if os.environ.get("DK_DEBUG_NOSCALES"):    # TEST ONLY: the bare cloak cloth without its scales
        scale_mod.show_render = False
        log("DEBUG scales off")
    if os.environ.get("DK_DEBUG_HIDE"):        # TEST ONLY: hide objects by name prefix (identify a shape)
        pre = tuple(os.environ["DK_DEBUG_HIDE"].split(","))
        hid = [o.name for o in col.all_objects if o.name.startswith(pre)]
        for nm in hid:
            bpy.data.objects[nm].hide_render = True
        log(f"DEBUG hidden {hid}")
    log(f"{sid} built in {time.time() - t_start:.1f}s: objects {len(col.all_objects)}")

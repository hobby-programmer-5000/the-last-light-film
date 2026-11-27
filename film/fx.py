"""film/fx.py — effects for "The Last Light" (BIBLE §2.5, §6, §7 fx column, §9, §10).

Owns collection FX / prefix FX_. Builds only what the current shot sees:

  S01        dark salt crows perched on the castle ribs; flocks burst off each rib as the violet seam passes
             (GN points); the Southspur dishes far away (stowed face-up, seen edge-on, hazed like the castle)
  S02        march dust: low golden dust kicked up by the allied blocks, backlit by the sun (volume)
  S03 S04    the twelve Southspur dishes FX_Dish_00..11: 96 polished bronze hex facets (mirrors that reflect
             the sky; dark when idle, hot #FFE2A8 glints when firing, R5), hex-panelled bronze back + rim, U-yoke
             on a turntable over a hex stone plinth; stowed face-up until S04 f389
  S04        twelve beams dish -> spot (mirror normal = bisector of sun and target, incidence logged),
             hot spots + flames + light, burn smoke leaning +X (advected volume), ground haze glow over the line
  S04..S16   burnt path X -347..-7, |Y|<=12 (revealed by the sweep, permanent, R4); embers age in WORLD time
  S05        contact dust where/when the lines meet (clock.contact_m_at, advected volume, 15-25 m tall),
             cavalry dust trail + impact burst at (-330, 260) from f625, path smoulder
  S06        smoke column that buries the sun from local f30 (dense downwind plume on the camera-sun line,
             dim red smudge where the sun is), 85 % shadow, Ine's cold flare in the column at f781
  S07        ash-and-salt puff where G1's fist lands (armies' slam, local f34); Gorvan's shield reflection to the
             golem heart f56 (beam, heart flare + light, sparks)
  S08        thin smoke over the burnt path, clearing toward the plaza
  S09        FX_FireStream: the gate flame pours across the bridge as a rolling violet flame ribbon and
             reaches the King at local f96 (head flame cards + a Y=0 flame ribbon + floor glow + moving violet
             shadow light)
  S12        violet pulse racing back along the black shadow fingers from the contact (global 1512)
  S11..S16   grey drain strip (Y=0, 1.2 m wide, 1.6 m in S13; CLOAK_FRONT_X west to clock.drain_at(f), permanent):
             luminance-matched neutral grey (Shader to RGB), hard dark edges, bright crawling front, ash motes and a
             low ash curtain on the front so it reads in profile from S13's 0.2 m camera
  S14        relay sun -> shield -> lens -> sword tip (thickness/brightness ~ v), scorch + smoke (permanent)
  S15        Ine's arrow, dash light ribbon, golden footprints (permanent), clash arcs, flash core, sparks,
             dust shock ring 120 m/s (the dash afterimages belong to characters: PTY_RIA_Ghost_*)

Time-varying values are keyed per frame (clock.key_series / keyed Value nodes); GN systems read Scene
Time. No frame_change handlers. Shadow-casting lights: only FX_Flare (S06) and FX_FireStream (S09).
Persistent traces (R4) compute their age in world seconds (t_world), so S05 (2 min after the sweep)
shows cooled embers and S06 (6 min after) cold char, although only a few hundred frames separate them.
Volumes are only built inside the shot's vol_end; beams are emissive geometry (BIBLE §9).
White-gold #FFF3D6 is used only by the S15 flash core; every other emitter is scaled to stay below
display white (probe: max channel < 250) until S14 f1817.
Set FX_DEBUG=sun,proxies,fire only for module tests (debug sun disc / grey proxies / gate fire light).
"""
from __future__ import annotations

import math
import os
import time

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

import clock
import core
import shots

VERSION = "fx4"
FPS = 24
DEBUG = set(x for x in os.environ.get("FX_DEBUG", "").split(",") if x)
WIND = Vector(clock.WIND)
SQ3 = math.sqrt(3.0)
# Golden light in LINEAR rgb that AgX displays as the BIBLE hexes (r3: hex-converted #F2B35B / #FFE2A8 are so pale
# in linear that bright beams displayed cream-white): (1, .33, 0) shows #F2B35B at ~1.9, #FFE2A8 near the top.
GOLD_HALO = (1.0, 0.34, 0.03)
GOLD_CORE = (1.0, 0.44, 0.07)


def log(msg):
    print(f"[fx] {msg}", flush=True)


def hash_str(s):
    h = 2166136261
    for ch in s.encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return h


def _rng(tag):
    return np.random.default_rng(hash_str("fx" + tag) ^ 0x5E1A)


def _lin(h):
    return core.hex_rgba(h)[:3]


def tw_at(f):
    """World seconds since ignition at global frame f."""
    return clock.t_world(clock.m_at(f))


# ====================================================================== node-tree helper
class T:
    """Tiny builder for shader and geometry node trees (math as calls)."""

    def __init__(self, tree, clear=False):
        self.tree = tree
        if clear:
            tree.nodes.clear()
        self._i = 0

    def new(self, kind, inputs=None, **props):
        nd = self.tree.nodes.new(kind)
        self._i += 1
        nd.location = ((self._i % 40) * 180, -(self._i // 40) * 260)
        for k, v in props.items():
            setattr(nd, k, v)
        for k, v in (inputs or {}).items():
            self.feed(nd.inputs[k], v)
        return nd

    def feed(self, sock, v):
        if v is None:
            return
        if isinstance(v, bpy.types.NodeSocket):
            self.tree.links.new(v, sock)
            return
        dv = sock.default_value
        if isinstance(v, str) and v.startswith("#"):
            v = core.hex_rgba(v)
        if isinstance(dv, str):
            sock.default_value = v
            return
        if hasattr(dv, "__len__"):
            n = len(dv)
            if isinstance(v, (tuple, list, Vector)):
                v = tuple(v)
                v = v + (1.0,) * (n - len(v)) if len(v) < n else v[:n]
            else:
                v = (float(v),) * n
        sock.default_value = v

    def m(self, op, a, b=None, c=None, clamp=False):
        nd = self.new("ShaderNodeMath", operation=op, use_clamp=clamp)
        self.feed(nd.inputs[0], a)
        if b is not None:
            self.feed(nd.inputs[1], b)
        if c is not None:
            self.feed(nd.inputs[2], c)
        return nd.outputs[0]

    def add(self, a, b): return self.m("ADD", a, b)
    def sub(self, a, b): return self.m("SUBTRACT", a, b)
    def mul(self, a, b): return self.m("MULTIPLY", a, b)
    def div(self, a, b): return self.m("DIVIDE", a, b)
    def mx(self, a, b): return self.m("MAXIMUM", a, b)
    def mn(self, a, b): return self.m("MINIMUM", a, b)
    def pw(self, a, b): return self.m("POWER", a, b)
    def ab(self, a): return self.m("ABSOLUTE", a)
    def ex(self, a): return self.m("EXPONENT", a)
    def cl(self, a): return self.m("ADD", a, 0.0, clamp=True)
    def mad(self, a, b, c): return self.m("MULTIPLY_ADD", a, b, c)
    def sq(self, a): return self.m("MULTIPLY", a, a)

    def expdecay(self, age, tau):
        """exp(-max(age,0)/tau)"""
        return self.ex(self.mul(self.mx(age, 0.0), -1.0 / tau))

    def gauss(self, d, sigma):
        return self.ex(self.mul(self.sq(d), -1.0 / (sigma * sigma)))

    def ss(self, e0, e1, x):
        nd = self.new("ShaderNodeMapRange", data_type="FLOAT", interpolation_type="SMOOTHSTEP")
        self.feed(nd.inputs["Value"], x)
        self.feed(nd.inputs["From Min"], e0)
        self.feed(nd.inputs["From Max"], e1)
        nd.inputs["To Min"].default_value = 0.0
        nd.inputs["To Max"].default_value = 1.0
        return nd.outputs["Result"]

    def vm(self, op, a, b=None, scale=None):
        nd = self.new("ShaderNodeVectorMath", operation=op)
        self.feed(nd.inputs[0], a)
        if b is not None:
            self.feed(nd.inputs[1], b)
        if scale is not None:
            self.feed(nd.inputs["Scale"], scale)
        if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE"):
            return nd.outputs["Value"]
        return nd.outputs["Vector"]

    def vadd(self, a, b): return self.vm("ADD", a, b)
    def vsub(self, a, b): return self.vm("SUBTRACT", a, b)
    def vmul(self, a, b): return self.vm("MULTIPLY", a, b)
    def vsc(self, a, s): return self.vm("SCALE", a, scale=s)
    def dot(self, a, b): return self.vm("DOT_PRODUCT", a, b)
    def norm(self, a): return self.vm("NORMALIZE", a)
    def vlen(self, a): return self.vm("LENGTH", a)

    def xyz(self, x=0.0, y=0.0, z=0.0):
        nd = self.new("ShaderNodeCombineXYZ")
        self.feed(nd.inputs[0], x)
        self.feed(nd.inputs[1], y)
        self.feed(nd.inputs[2], z)
        return nd.outputs[0]

    def sep(self, v):
        nd = self.new("ShaderNodeSeparateXYZ")
        self.feed(nd.inputs[0], v)
        return nd.outputs[0], nd.outputs[1], nd.outputs[2]

    def noise(self, vec, scale, detail=2.0, rough=0.5, w=None, distortion=0.0, color=False):
        nd = self.new("ShaderNodeTexNoise", noise_dimensions="4D" if w is not None else "3D")
        self.feed(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Detail"].default_value = detail
        nd.inputs["Roughness"].default_value = rough
        nd.inputs["Distortion"].default_value = distortion
        if w is not None:
            self.feed(nd.inputs["W"], w)
        return nd.outputs["Color"] if color else nd.outputs["Fac"]

    def voronoi_edge(self, vec, scale, rnd=1.0):
        nd = self.new("ShaderNodeTexVoronoi", feature="DISTANCE_TO_EDGE")
        self.feed(nd.inputs["Vector"], vec)
        nd.inputs["Scale"].default_value = scale
        nd.inputs["Randomness"].default_value = rnd
        return nd.outputs["Distance"]

    def mixc(self, fac, a, b):
        nd = self.new("ShaderNodeMix", data_type="RGBA", blend_type="MIX")
        self.feed(nd.inputs[0], fac)
        self.feed(nd.inputs[6], a)
        self.feed(nd.inputs[7], b)
        return nd.outputs[2]

    def hex_de(self, x, y, tile=1.2):
        """Distance (m) to the nearest paving joint centre line: the same hex lattice as the plaza paving
        (1.2 m across flats, flat sides facing +-X, lattice origin at world 0,0), so overlays line up."""
        hx = self.add(self.div(x, tile), 1000.0)
        hy = self.add(self.div(y, tile), 1000.0 * SQ3)
        p = self.xyz(hx, hy, 0.0)
        rr = (1.0, SQ3, 1.0)
        hh = (0.5, SQ3 / 2.0, 0.0)
        a = self.vsub(self.vm("MODULO", p, rr), hh)
        b = self.vsub(self.vm("MODULO", self.vsub(p, hh), rr), hh)
        sel = self.m("LESS_THAN", self.dot(a, a), self.dot(b, b))
        gv = self.vadd(self.vsc(a, sel), self.vsc(b, self.sub(1.0, sel)))
        gx, gy, _ = self.sep(gv)
        ax, ay = self.ab(gx), self.ab(gy)
        hd = self.mx(ax, self.add(self.mul(ax, 0.5), self.mul(ay, SQ3 / 2.0)))
        return self.mul(self.sub(0.5, hd), tile)


# ====================================================================== materials
def _mat(name, method="DITHERED", cull=False):
    mat = bpy.data.materials.get(name)
    if mat is not None:
        bpy.data.materials.remove(mat)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.surface_render_method = method
    mat.use_backface_culling = cull
    t = T(mat.node_tree, clear=True)
    out = t.new("ShaderNodeOutputMaterial")
    return mat, t, out


def _frame(mat, t, ctx):
    """Value node equal to the global frame (two LINEAR keys spanning the shot, linear extrapolation)."""
    nd = t.new("ShaderNodeValue")
    nd.name = "FX_F"
    path = 'nodes["FX_F"].outputs[0].default_value'
    for f in (ctx.shot.f0, ctx.shot.f1):
        nd.outputs[0].default_value = float(f)
        mat.node_tree.keyframe_insert(path, frame=f)
    core.set_interp(mat.node_tree, "LINEAR", path)
    for fc in core.fcurves_of(mat.node_tree):
        if fc.data_path == path:
            fc.extrapolation = "LINEAR"
    return nd.outputs[0]


def _kval(mat, t, name, ctx, fn, f0=None, f1=None):
    """Value node keyed once per frame with fn(global frame)."""
    nd = t.new("ShaderNodeValue")
    nd.name = name
    clock.key_series(mat.node_tree, f'nodes["{name}"].outputs[0].default_value',
                     ctx.shot.f0 if f0 is None else f0, ctx.shot.f1 if f1 is None else f1, fn)
    return nd.outputs[0]


def _tw(mat, t, ctx):
    """Keyed world time (seconds since ignition)."""
    return _kval(mat, t, "FX_TW", ctx, tw_at)


def _geo(t):
    g = t.new("ShaderNodeNewGeometry")
    return g.outputs["Position"], g.outputs["Normal"], g.outputs["Incoming"]


def _additive(t, out, color, strength, absorb=None):
    """Emission added over the background; absorb (0..1 socket) also darkens what is behind."""
    em = t.new("ShaderNodeEmission")
    t.feed(em.inputs["Color"], color)
    t.feed(em.inputs["Strength"], strength)
    tr = t.new("ShaderNodeBsdfTransparent")
    if absorb is not None:
        k = t.sub(1.0, absorb)
        t.feed(tr.inputs["Color"], t.xyz(k, k, k))
    add = t.new("ShaderNodeAddShader")
    t.feed(add.inputs[0], tr.outputs[0])
    t.feed(add.inputs[1], em.outputs[0])
    t.feed(out.inputs["Surface"], add.outputs[0])


def _principled(t, out, base, rough=0.8, metal=0.0, alpha=None, em_col=None, em_str=None, normal=None, spec=0.5):
    b = t.new("ShaderNodeBsdfPrincipled")
    t.feed(b.inputs["Base Color"], base)
    t.feed(b.inputs["Roughness"], rough)
    t.feed(b.inputs["Metallic"], metal)
    t.feed(b.inputs["Specular IOR Level"], spec)
    if alpha is not None:
        t.feed(b.inputs["Alpha"], alpha)
    if em_col is not None:
        t.feed(b.inputs["Emission Color"], em_col)
        t.feed(b.inputs["Emission Strength"], 1.0 if em_str is None else em_str)
    if normal is not None:
        t.feed(b.inputs["Normal"], normal)
    t.feed(out.inputs["Surface"], b.outputs[0])
    return b


def _volume(t, out, density, color, aniso=0.3, absorb="#000000", em_col=None, em_str=None):
    """Principled volume: Color = single-scattering albedo, Absorption Color black = extinction = density."""
    v = t.new("ShaderNodeVolumePrincipled")
    t.feed(v.inputs["Color"], color)
    t.feed(v.inputs["Density"], density)
    v.inputs["Anisotropy"].default_value = aniso
    t.feed(v.inputs["Absorption Color"], absorb)
    if em_col is not None:
        t.feed(v.inputs["Emission Color"], em_col)
        t.feed(v.inputs["Emission Strength"], em_str)
    t.feed(out.inputs["Volume"], v.outputs["Volume"])
    return v


def _metal_mat(name, base, patina="#3F7A6A", rough=0.38, metal=0.85, scale=0.9):
    """Bronze / iron with noise patina, crevice dirt (AO), edge wear and scale variation."""
    mat, t, out = _mat(name)
    P, N, V = _geo(t)
    n1 = t.noise(P, scale, detail=5, rough=0.6)
    n2 = t.noise(P, scale * 7.0, detail=3)
    pat = t.ss(0.55, 0.7, t.add(n1, t.mul(t.sub(n2, 0.5), 0.25)))
    ao = t.new("ShaderNodeAmbientOcclusion")
    ao.inputs["Distance"].default_value = 0.6
    dirt = t.ss(0.35, 0.95, ao.outputs["AO"])
    geo = t.new("ShaderNodeNewGeometry")
    edge = t.ss(0.35, 0.8, geo.outputs["Pointiness"])
    col = t.mixc(pat, base, patina)
    col = t.mixc(t.sub(1.0, dirt), col, "#1A1512")
    col = t.mixc(t.mul(edge, 0.5), col, "#C9A26A")
    col = t.mixc(t.mul(t.sub(n2, 0.5), 0.6), col, "#C9A26A")
    r = t.add(t.add(rough, t.mul(pat, 0.35)), t.mul(t.sub(n2, 0.5), 0.15))
    mtl = t.sub(metal, t.mul(pat, 0.6))
    bump = t.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.25
    bump.inputs["Distance"].default_value = 0.02
    t.feed(bump.inputs["Height"], n2)
    _principled(t, out, col, rough=r, metal=mtl, normal=bump.outputs["Normal"])
    mat.diffuse_color = core.hex_rgba(base)
    return mat


def _stone_mat(name, base="#6E665B"):
    mat, t, out = _mat(name)
    P, N, V = _geo(t)
    n1 = t.noise(P, 1.3, detail=6, rough=0.6)
    n2 = t.noise(P, 9.0, detail=3)
    col = t.mixc(t.mul(n1, 0.6), base, "#3D3833")
    col = t.mixc(t.ss(0.6, 0.75, n2), col, "#B9B2A6")
    _, _, nz = t.sep(N)
    col = t.mixc(t.mul(t.ss(0.6, 0.9, nz), 0.5), col, "#D9D2C3")        # salt dust on top faces
    bump = t.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.4
    bump.inputs["Distance"].default_value = 0.03
    t.feed(bump.inputs["Height"], t.add(n1, n2))
    _principled(t, out, col, rough=0.88, normal=bump.outputs["Normal"], spec=0.3)
    return mat


def _haze_aov(mat, value=1.0):
    """Opt a material into the compositor's distance haze (render.py's `haze_mask` AOV, CONTRACT r2).
    Used for far FX that sit beside hazed castle / army geometry (S01, S16 dishes; crows partly)."""
    nt = mat.node_tree
    if any(nd.bl_idname == "ShaderNodeOutputAOV" and nd.aov_name == "haze_mask" for nd in nt.nodes):
        return mat
    out = nt.nodes.new("ShaderNodeOutputAOV")
    out.aov_name = "haze_mask"
    out.inputs["Value"].default_value = float(value)
    return mat


def _beam_mat(name, ctx, col_halo, col_core, inten_fn, sigma_halo=0.55, sigma_core=0.14, core_k=2.5,
              end_fade=(0.015, 0.985), dust=0.6, inv_max=6.0, scroll=0.0, dust_scale=0.12, taper=1.0):
    """Volumetric-looking light shaft on a cone whose local +Z runs 0..1 from source to target.

    Emission = Gaussian beam profile integrated along the view ray through the cone: b = impact parameter / R
    (from the radial normal and the view vector), chord length ~ 1/sin(angle between view and axis).
    taper: brightness factor at the target end (1 = uniform; < 1 fades from source to target so the
    direction of the light reads)."""
    mat, t, out = _mat(name, "BLENDED", cull=True)
    F = _frame(mat, t, ctx)
    I = _kval(mat, t, "FX_I", ctx, inten_fn)
    P, N, V = _geo(t)
    vt = t.new("ShaderNodeVectorTransform", vector_type="VECTOR", convert_from="OBJECT", convert_to="WORLD")
    vt.inputs["Vector"].default_value = (0.0, 0.0, 1.0)
    A = t.norm(vt.outputs["Vector"])
    VA = t.dot(V, A)
    sin2 = t.mx(t.sub(1.0, t.mul(VA, VA)), 0.004)
    sinT = t.m("SQRT", sin2)
    NA = t.dot(N, A)
    Np = t.norm(t.vsub(N, t.vsc(A, NA)))
    c = t.cl(t.div(t.ab(t.dot(Np, V)), sinT))
    b2 = t.sub(1.0, t.mul(c, c))
    halo = t.add(t.ex(t.mul(b2, -1.0 / (sigma_halo ** 2))), t.mul(t.ex(t.mul(b2, -1.0 / 0.3)), 0.12))
    halo = t.mul(halo, t.ss(1.0, 0.75, t.m("SQRT", t.mx(b2, 0.0))))
    core_ = t.ex(t.mul(b2, -1.0 / (sigma_core ** 2)))
    inv = t.mn(t.div(1.0, sinT), inv_max)
    tc = t.new("ShaderNodeTexCoord")
    _, _, lz = t.sep(tc.outputs["Object"])
    fade = t.mul(t.ss(0.0, end_fade[0], lz), t.ss(1.0, end_fade[1], lz))
    if taper != 1.0:
        fade = t.mul(fade, t.add(1.0, t.mul(t.cl(lz), taper - 1.0)))
    sec = t.mul(F, 1.0 / FPS)
    flow = t.vsc(A, t.mul(sec, scroll))
    dn = t.noise(t.vadd(P, flow), dust_scale, detail=4, rough=0.6)
    dn2 = t.noise(t.vadd(t.vsc(P, 1.0), t.vsc(flow, 0.4)), dust_scale * 9.0, detail=2)
    dustf = t.add(1.0 - dust * 0.5, t.mul(t.add(t.mul(dn, 0.7), t.mul(dn2, 0.3)), dust))
    dustf = t.mul(dustf, dustf)
    colv = t.vadd(t.vsc(col_halo, halo), t.vsc(col_core, t.mul(core_, core_k)))
    s = t.mul(t.mul(t.mul(inv, fade), dustf), I)
    _additive(t, out, colv, s)
    return mat


def _glow_card_mat(name, ctx, col_hot, col_cool, inten_fn, mode="flame", rise=3.0):
    """Additive card (UV 0..1, v up). mode 'flame' (glow at the base + rising tongues),
    'round' (radial glow with a hot core), 'soft' (plain soft disc), 'star' (hard 4-point glint)
    or 'streak' (bright at v=1 fading to v=0)."""
    mat, t, out = _mat(name, "BLENDED")
    F = _frame(mat, t, ctx)
    I = _kval(mat, t, "FX_I", ctx, inten_fn)
    tc = t.new("ShaderNodeTexCoord")
    u, v, _ = t.sep(tc.outputs["UV"])
    oi = t.new("ShaderNodeObjectInfo")
    seed = t.mul(oi.outputs["Random"], 37.0)
    cx = t.mul(t.sub(u, 0.5), 2.0)
    sec = t.mul(F, 1.0 / FPS)
    if mode == "round":
        cy = t.mul(t.sub(v, 0.5), 2.0)
        r2 = t.add(t.mul(cx, cx), t.mul(cy, cy))
        tot = t.add(t.mul(t.ex(t.mul(r2, -6.0)), 0.6), t.mul(t.ex(t.mul(r2, -70.0)), 4.0))
        tot = t.mul(tot, t.ss(1.0, 0.7, r2))
        col = t.mixc(t.ss(0.0, 0.2, r2), col_hot, col_cool)
    elif mode == "soft":
        cy = t.mul(t.sub(v, 0.5), 2.0)
        r2 = t.add(t.mul(cx, cx), t.mul(cy, cy))
        tot = t.mul(t.ex(t.mul(r2, -4.5)), t.ss(1.0, 0.7, r2))
        col = t.mixc(t.ss(0.0, 0.5, r2), col_hot, col_cool)
    elif mode == "star":
        # hard 4-point glint: thin horizontal + vertical spikes decaying from a small hot core
        cy = t.mul(t.sub(v, 0.5), 2.0)
        ax, ay = t.ab(cx), t.ab(cy)
        r2 = t.add(t.mul(cx, cx), t.mul(cy, cy))
        sp_h = t.mul(t.ex(t.mul(ax, -5.5)), t.ex(t.mul(t.mul(cy, cy), -2600.0)))
        sp_v = t.mul(t.ex(t.mul(ay, -5.5)), t.ex(t.mul(t.mul(cx, cx), -2600.0)))
        core_ = t.add(t.mul(t.ex(t.mul(r2, -400.0)), 3.0), t.mul(t.ex(t.mul(r2, -40.0)), 0.5))
        tot = t.mul(t.add(t.mul(t.add(sp_h, sp_v), 1.4), core_), t.mul(t.ss(1.0, 0.8, ax), t.ss(1.0, 0.8, ay)))
        col = t.mixc(t.ss(0.0, 0.05, r2), col_hot, col_cool)
    elif mode == "streak":
        tot = t.mul(t.ex(t.mul(t.mul(cx, cx), -6.0)), t.pw(v, 2.0))
        col = t.mixc(t.ss(1.0, 0.3, v), col_hot, col_cool)
    else:
        vv = t.sub(v, 0.08)
        glow = t.ex(t.mul(t.add(t.mul(t.mul(cx, cx), 7.0), t.mul(t.mul(vv, vv), 30.0)), -1.0))
        tot = t.mul(glow, 2.0)
        nv = t.xyz(t.mul(cx, 1.4), t.sub(t.mul(v, 2.2), t.mul(sec, rise)), seed)
        n = t.noise(nv, 1.6, detail=4, rough=0.55)
        th = t.add(0.42, t.mul(v, 0.55))
        fl = t.ss(th, t.add(th, 0.12), n)
        side = t.pw(t.cl(t.sub(1.0, t.ab(cx))), 1.3)
        top = t.ss(1.0, 0.55, v)
        tot = t.add(tot, t.mul(t.mul(t.mul(fl, side), top), 1.6))
        tot = t.mul(tot, t.mul(t.ss(1.0, 0.75, t.ab(cx)), t.ss(0.0, 0.04, v)))
        col = t.mixc(t.ss(0.05, 0.6, v), col_hot, col_cool)
    _additive(t, out, col, t.mul(tot, I))
    return mat


def _tall_flame_mat(name, ctx, inten_fn, rise=4.0):
    """Additive + partly opaque camera-facing flame card (UV 0..1, v up) whose tongues reach the top of the
    card: violet fire (#8A5CFF family), lavender at the hot base, deep violet tips (S09 fire stream)."""
    mat, t, out = _mat(name, "BLENDED")
    F = _frame(mat, t, ctx)
    I = _kval(mat, t, "FX_I", ctx, inten_fn)
    tc = t.new("ShaderNodeTexCoord")
    u, v, _ = t.sep(tc.outputs["UV"])
    oi = t.new("ShaderNodeObjectInfo")
    seed = t.mul(oi.outputs["Random"], 37.0)
    cx = t.mul(t.sub(u, 0.5), 2.0)
    sec = t.mul(F, 1.0 / FPS)
    nv = t.xyz(t.mul(cx, 2.4), t.sub(t.mul(v, 2.6), t.mul(sec, rise / 2.0)), seed)
    n = t.noise(nv, 1.0, detail=3, rough=0.6, distortion=0.3, w=t.mul(sec, 0.9))
    val = t.mul(n, t.sub(1.22, t.mul(t.ab(cx), 0.7)))
    th = t.add(0.3, t.mul(v, 0.36))
    fl = t.mul(t.ss(th, t.add(th, 0.06), val), t.ss(0.0, 0.03, v))
    edge = t.ss(th, t.add(th, 0.16), val)                          # bright tongue cores, darker rims
    base = t.ex(t.mul(t.add(t.mul(t.mul(cx, cx), 3.0), t.mul(t.sq(t.sub(v, 0.08)), 10.0)), -1.0))
    # saturated violet (r3: the stacked cards clipped to lavender-white): violet body, deep violet tips
    col = t.mixc(t.ss(0.03, 0.22, v), (0.42, 0.12, 1.0), (0.36, 0.02, 1.0))    # r4: less green -> violet, not blue-lavender
    col = t.mixc(t.ss(0.5, 0.95, v), col, (0.17, 0.0, 0.58))
    em = t.add(t.mul(t.mul(fl, t.add(0.45, t.mul(edge, 0.9))), t.add(1.0, t.mul(t.sub(1.0, v), 0.3))),
               t.mul(base, 0.25))
    on = t.m("GREATER_THAN", I, 0.001)
    _additive(t, out, col, t.mul(em, I), absorb=t.mul(t.mul(fl, 0.7), on))
    return mat


def _ground_haze_mat(name, ctx, col_hot, col_cool, inten_fn, height, u_front, z0):
    """Additive camera-facing card for light scattered in the dust over a burning line (S04).
    Card UV: u along the card (world +X, the wind drift), v up over `height` m starting at z0 (below ground).
    Brightest 3-4 m above the ground, gone by ~30 m; sharp on the upwind (-X) side of the front at u_front,
    a long tail downwind (+X) where the burnt strip still smokes."""
    mat, t, out = _mat(name, "BLENDED")
    F = _frame(mat, t, ctx)
    I = _kval(mat, t, "FX_I", ctx, inten_fn)
    tc = t.new("ShaderNodeTexCoord")
    u, v, _ = t.sep(tc.outputs["UV"])
    z = t.add(t.mul(v, height), z0)                                   # metres above the ground
    vert = t.mul(t.ss(-0.3, 3.5, z), t.ex(t.mul(t.mx(t.sub(z, 3.5), 0.0), -1.0 / 7.5)))
    vert = t.mul(vert, t.ss(1.0, 0.9, v))
    du = t.sub(u, u_front)
    up = t.ex(t.mul(t.sq(t.div(t.mn(du, 0.0), 0.05)), -1.0))          # upwind: quick fade
    dn = t.ex(t.mul(t.mx(du, 0.0), -1.0 / 0.32))                       # downwind: long drifting tail
    horiz = t.mul(t.mul(up, dn), t.mul(t.ss(0.0, 0.06, u), t.ss(1.0, 0.94, u)))
    sec = t.mul(F, 1.0 / FPS)
    n = t.noise(t.xyz(t.sub(t.mul(u, 9.0), t.mul(sec, 0.35)), t.mul(v, 3.0), 0.0), 1.0, detail=3)
    tot = t.mul(t.mul(vert, horiz), t.add(0.65, t.mul(n, 0.7)))
    col = t.mixc(t.ss(0.0, 0.5, t.add(t.mul(t.ab(du), 2.0), t.mul(v, 1.5))), col_hot, col_cool)
    _additive(t, out, col, t.mul(tot, I))
    return mat


def _face_axis_euler(direction, at, cam):
    """Rotation for a _card (local Z = its long axis, normal -Y): long axis along `direction`,
    face turned toward the camera."""
    d = Vector(direction).normalized()
    to_cam = Vector(cam) - Vector(at)
    yv = -(to_cam - d * to_cam.dot(d))
    if yv.length < 1e-6:
        yv = d.orthogonal()
    yv.normalize()
    xv = yv.cross(d).normalized()
    return Matrix((xv, yv, d)).transposed().to_euler()


# ====================================================================== mesh helpers
def _mesh(name, verts, faces, col, mats=(), smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    if smooth:
        me.shade_smooth()
    ob = core.new_object(name, me, col)
    for m in mats:
        ob.data.materials.append(m)
    return ob


def _uv_from_xy(me, uvs):
    """uvs: per-vertex (u, v) list -> UV layer 'UVMap' on loops."""
    lay = me.uv_layers.new(name="UVMap")
    li = np.zeros(len(me.loops), dtype=np.int32)
    me.loops.foreach_get("vertex_index", li)
    uv = np.asarray(uvs, dtype=np.float32)[li]
    lay.data.foreach_set("uv", uv.ravel())


def _grid_strip(name, x0, x1, y0, y1, dx, dy, col, zfn, lift=0.03):
    xs = np.linspace(x0, x1, max(2, int(round((x1 - x0) / dx)) + 1))
    ys = np.linspace(y0, y1, max(2, int(round((y1 - y0) / dy)) + 1))
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    gz = zfn(gx, gy) + lift
    nx, ny = gx.shape
    verts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1).astype(np.float32)
    idx = np.arange(nx * ny).reshape(nx, ny)
    quads = np.stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()], 1)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", verts.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.astype(np.int32).ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    me.update()
    u = ((gx - x0) / max(1e-6, x1 - x0)).ravel()
    v = ((gy - y0) / max(1e-6, y1 - y0)).ravel()
    _uv_from_xy(me, np.stack([u, v], 1))
    return core.new_object(name, me, col)


def _flat(a, b):
    return np.zeros_like(a)


def _cone(name, r0, r1, col, segs=24, rings=6):
    verts, faces = [], []
    for j in range(rings + 1):
        z = j / rings
        r = r0 + (r1 - r0) * z
        for k in range(segs):
            a = 2 * math.pi * k / segs
            verts.append((r * math.cos(a), r * math.sin(a), z))
    for j in range(rings):
        for k in range(segs):
            i0 = j * segs + k
            i1 = j * segs + (k + 1) % segs
            faces.append((i0, i1, i1 + segs, i0 + segs))
    return _mesh(name, verts, faces, col, smooth=True)


def _card(name, w, h, col, z0=0.0):
    """Vertical card in the local XZ plane (normal -Y), bottom at z0, UV 0..1."""
    verts = [(-w / 2, 0, z0), (w / 2, 0, z0), (w / 2, 0, z0 + h), (-w / 2, 0, z0 + h)]
    ob = _mesh(name, verts, [(0, 1, 2, 3)], col)
    _uv_from_xy(ob.data, [(0, 0), (1, 0), (1, 1), (0, 1)])
    return ob


def _box(name, mn, mx, col, mat=None):
    bm = bmesh.new()
    c = [(a + b) / 2 for a, b in zip(mn, mx)]
    s = [b - a for a, b in zip(mn, mx)]
    core.bm_box(bm, c, s)
    return core.bmesh_object(name, bm, col, mat)


def _no_shadow(ob):
    ob.visible_shadow = False
    return ob


def _key_obj(ob, frames, fn):
    """fn(f) -> dict of location / rotation_euler / scale; one LINEAR key per frame."""
    prev = None
    for f in frames:
        d = fn(f)
        for k, v in d.items():
            if k == "rotation_euler":
                e = Euler(v)
                if prev is not None:
                    e.make_compatible(prev)
                prev = e.copy()
                v = e
            setattr(ob, k, v)
            ob.keyframe_insert(k, frame=f)
    core.set_interp(ob, "LINEAR")


def _point_light(name, col, loc, color, power, radius, shadow):
    ld = bpy.data.lights.new(name, "POINT")
    ld.color = _lin(color)
    ld.energy = power
    ld.shadow_soft_size = radius
    ld.use_shadow = shadow
    ob = core.new_object(name, ld, col)
    ob.location = loc
    return ob


def _track_euler(direction):
    return Vector(direction).to_track_quat("Z", "Y").to_euler()


def _cam_loc(shot, f):
    """Shot camera location (same interpolation as cameras.py, which fx must not import)."""
    lf = f - shot.f0
    if shot.orbit:
        o = shot.orbit
        tt = lf / max(1, shot.n - 1)
        th = math.radians(core.lerp(o["th0"], o["th1"], tt))
        c = o["center"]
        return Vector((c[0] + o["radius"] * math.cos(th), c[1] + o["radius"] * math.sin(th), o["z"]))
    keys = shot.keys
    if lf <= keys[0][0]:
        return Vector(keys[0][1])
    for (fa, la, _), (fb, lb, _) in zip(keys, keys[1:]):
        if fa <= lf <= fb:
            tt = (lf - fa) / max(1, fb - fa)
            if shot.interp == "smooth":
                tt = tt * tt * (3 - 2 * tt)
            return Vector(la).lerp(Vector(lb), tt)
    return Vector(keys[-1][1])


def _face_cam(p, cam):
    """Z rotation for a _card (normal -Y) so it faces the camera horizontally."""
    dv = Vector(cam) - Vector(p)
    return math.atan2(dv.x, -dv.y)


def _points_object(name, col, pts, attrs):
    """Vertex-only mesh with float / vector point attributes (numpy arrays)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(-1, 3)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(pts))
    me.vertices.foreach_set("co", pts.ravel())
    for k, v in attrs.items():
        v = np.asarray(v, dtype=np.float32)
        if v.ndim == 2:
            a = me.attributes.new(k, "FLOAT_VECTOR", "POINT")
            a.data.foreach_set("vector", v.ravel())
        else:
            a = me.attributes.new(k, "FLOAT", "POINT")
            a.data.foreach_set("value", v.ravel())
    me.update()
    return core.new_object(name, me, col)


def _gn_attr(t, name, vec=False):
    nd = t.new("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR" if vec else "FLOAT")
    nd.inputs["Name"].default_value = name
    return nd.outputs["Attribute"]


def _gn_store(t, geo, name, value, vec=False):
    nd = t.new("GeometryNodeStoreNamedAttribute", data_type="FLOAT_VECTOR" if vec else "FLOAT", domain="POINT")
    t.feed(nd.inputs["Geometry"], geo)
    nd.inputs["Name"].default_value = name
    t.feed(nd.inputs["Value"], value)
    return nd.outputs["Geometry"]


def _gn_setmat(t, geo, mat_sock):
    nd = t.new("GeometryNodeSetMaterial")
    t.feed(nd.inputs["Geometry"], geo)
    t.feed(nd.inputs["Material"], mat_sock)
    return nd.outputs["Geometry"]


def _gn_rot(t, vec):
    """Euler vector -> rotation socket (explicit node when available)."""
    try:
        nd = t.new("FunctionNodeEulerToRotation")
    except RuntimeError:
        return vec
    t.feed(nd.inputs[0], vec)
    return nd.outputs[0]


# ====================================================================== the FX builder
class FX:
    def __init__(self, ctx):
        self.ctx = ctx
        self.sc = ctx.scene
        self.shot = ctx.shot
        self.sid = ctx.shot_id
        self.f0, self.f1 = ctx.shot.f0, ctx.shot.f1
        self.frames = range(self.f0, self.f1 + 1)
        self.col = core.collection("FX")
        self.made = []
        self.cam0 = _cam_loc(self.shot, self.f0)
        self.cam1 = _cam_loc(self.shot, self.f1)

    def note(self, what):
        self.made.append(what)

    def lift_for(self, xmin, xmax, ymin, ymax, z=0.0):
        """Decal lift above the ground: grows with camera distance (depth precision, coarse far terrain)."""
        d = 1e9
        for c in (self.cam0, self.cam1):
            dx = max(xmin - c.x, 0.0, c.x - xmax)
            dy = max(ymin - c.y, 0.0, c.y - ymax)
            d = min(d, math.sqrt(dx * dx + dy * dy + (c.z - z) ** 2))
        return float(min(0.6, max(0.03, 2.5e-4 * d)))

    # ------------------------------------------------------------------ dishes
    DISH_R = 5.0
    DISH_F = 13.9          # artistic focal length for the visible concavity (sag 0.45 m)
    YOKE_X = 5.6
    HEX_W = 0.92           # facet size across flats; 97 lattice cells inside r 4.8, the centre one is the hub

    def _dish_mesh(self, name, mats):
        """10 m sunglass dish: 96 flat polished hex facets on the paraboloid (each tilted a little, so they
        catch the sky one by one), thin dark seams (the shell front shows between them), a bronze
        back shell, rim, rear hub and trunnion stubs. No spokes, no rings.
        Material slots: 0 facet mirror, 1 bronze, 2 dark seam, 3 back shell (hex panels)."""
        bm = bmesh.new()
        fr = bm.faces.layers.float.new("fr")
        rg = _rng("dishfacets")
        Fo, R = self.DISH_F, 4.95
        sag = lambda r: r * r / (4 * Fo)  # noqa: E731
        w = self.HEX_W
        a_out = w / SQ3                    # hex circumradius
        a_in = a_out - 0.035 / (SQ3 / 2)   # 3.5 cm half seam
        nfac = 0
        for q in range(-8, 9):
            for rr in range(-8, 9):
                cx, cy = w * (q + rr / 2.0), w * SQ3 / 2.0 * rr
                rc = math.hypot(cx, cy)
                if rc > 4.8 or rc < 1e-6:
                    continue
                # facet plane: through the paraboloid point, normal = paraboloid normal + a small random tilt
                cz = sag(rc) + 0.03
                gx, gy = -cx / (2 * Fo), -cy / (2 * Fo)        # -dz/dx, -dz/dy
                gx += float(rg.normal()) * 0.008
                gy += float(rg.normal()) * 0.008
                ring = []
                for k in range(6):
                    ang = math.pi / 6 + k * math.pi / 3          # pointy sides on +-Y, flats on +-X
                    vx, vy = cx + a_in * math.cos(ang), cy + a_in * math.sin(ang)
                    rv = math.hypot(vx, vy)
                    if rv > R:                                  # clip the outer cells to the rim
                        vx, vy = vx * R / rv, vy * R / rv
                    vz = cz - gx * (vx - cx) - gy * (vy - cy)
                    ring.append(bm.verts.new((vx, vy, vz)))
                f = bm.faces.new(ring)
                f.material_index = 0
                f[fr] = float(rg.random())
                for i in range(6):                              # 5 cm thick facet edges
                    j = (i + 1) % 6
                    p, q2 = ring[i].co, ring[j].co
                    b0 = bm.verts.new((p.x, p.y, p.z - 0.05))
                    b1 = bm.verts.new((q2.x, q2.y, q2.z - 0.05))
                    sf = bm.faces.new((b0, b1, ring[j], ring[i]))
                    sf.material_index = 1
                nfac += 1

        # shell: front (dark seams) and back (bronze), polar grid 0..R, closed by the rim lip
        nseg, rings = 72, 12
        radii = [R * (i / rings) ** 0.8 for i in range(rings + 1)]
        front, back = [], []
        for i, r in enumerate(radii):
            fr_ring, bk_ring = [], []
            for k in range(nseg if i else 1):
                ang = 2 * math.pi * k / nseg
                x, y = r * math.cos(ang), r * math.sin(ang)
                fr_ring.append(bm.verts.new((x, y, sag(r) - 0.03)))
                bk_ring.append(bm.verts.new((x, y, sag(r) - 0.22 - 0.05 * (r / R) ** 2)))
            front.append(fr_ring)
            back.append(bk_ring)

        def grid(rows, mi, flip):
            for i in range(rings):
                A, B = rows[i], rows[i + 1]
                for k in range(nseg):
                    k1 = (k + 1) % nseg
                    if i == 0:
                        vs = [A[0], B[k], B[k1]]
                    else:
                        vs = [A[k], B[k], B[k1], A[k1]]
                    face = bm.faces.new(vs[::-1] if flip else vs)
                    face.material_index = mi

        grid(front, 2, False)
        grid(back, 3, True)
        # rim: a rolled bronze lip standing proud of the facets
        lip_r = [(R, sag(R) - 0.03), (R + 0.12, sag(R) + 0.09), (R + 0.2, sag(R) - 0.02),
                 (R + 0.16, sag(R) - 0.3), (R, sag(R) - 0.27)]
        lip = [[bm.verts.new((rr * math.cos(2 * math.pi * k / nseg), rr * math.sin(2 * math.pi * k / nseg), zz))
                for (rr, zz) in lip_r] for k in range(nseg)]
        for k in range(nseg):
            k1 = (k + 1) % nseg
            for j in range(len(lip_r) - 1):
                face = bm.faces.new((lip[k][j], lip[k][j + 1], lip[k1][j + 1], lip[k1][j]))
                face.material_index = 1
        # hub: hex bronze boss in the centre cell (front) and the rear bearing drum
        for (zc, r0, dep, segs) in ((0.08, 0.5, 0.2, 6), (-0.45, 0.7, 0.5, 18)):
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=r0,
                                        radius2=r0 * 0.85, depth=dep, matrix=Matrix.Translation((0, 0, zc)))
            for face in {face for v in ret["verts"] for face in v.link_faces}:
                face.material_index = 1
        # trunnion stubs on the pivot axis (local X) into the yoke bearings
        for sx in (-1, 1):
            m = Matrix.Translation((sx * 5.3, 0, 0.0)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.24, radius2=0.24, depth=0.75,
                                        matrix=m)
            for face in {face for v in ret["verts"] for face in v.link_faces}:
                face.material_index = 1
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = core.new_object(name, me, self.col)
        for m in mats:
            ob.data.materials.append(m)
        core.smooth_by_angle(ob, 30)
        return ob, nfac

    def _yoke_mesh(self, name, mats):
        """U-yoke on a turntable: a bronze turntable ring with two solid tapered uprights carrying the
        trunnion bearings at the dish pivot (5.5 m). Slots: 0 bronze, 1 dark iron (bearing caps)."""
        bm = bmesh.new()
        X, H = self.YOKE_X, 5.5
        n = 72
        # turntable ring (rotates with the yoke) on the plinth top (z 0.15)
        ring_prof = [(5.0, 0.15), (6.05, 0.15), (6.05, 0.42), (5.0, 0.42)]
        rv = [[bm.verts.new((r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z))
               for (r, z) in ring_prof] for k in range(n)]
        for k in range(n):
            k1 = (k + 1) % n
            for j in range(4):
                j1 = (j + 1) % 4
                face = bm.faces.new((rv[k][j], rv[k1][j], rv[k1][j1], rv[k][j1]))
                face.material_index = 0
        for sx in (-1, 1):
            x = sx * X
            core.bm_box(bm, (x, 0, 0.62), (0.9, 2.2, 0.4))          # foot block on the ring
            # tapered upright: bottom 0.62 x 1.5 m, top 0.46 x 0.9 m
            zb, zt = 0.82, H + 0.15
            bot = [(x + a * 0.31, b * 0.75, zb) for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            top = [(x + a * 0.23, b * 0.45, zt) for (a, b) in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            vb = [bm.verts.new(p) for p in bot]
            vt = [bm.verts.new(p) for p in top]
            bm.faces.new(vb[::-1])
            bm.faces.new(vt)
            for i in range(4):
                j = (i + 1) % 4
                bm.faces.new((vb[i], vb[j], vt[j], vt[i]))
            # bearing housing (along X) and its cap
            m = Matrix.Translation((x, 0, H)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
            bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.55, radius2=0.55, depth=0.7, matrix=m)
            m2 = Matrix.Translation((x + sx * 0.38, 0, H)) @ Matrix.Rotation(math.pi / 2, 4, "Y")
            ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=0.36, radius2=0.3, depth=0.12,
                                        matrix=m2)
            for face in {face for v in ret["verts"] for face in v.link_faces}:
                face.material_index = 1
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = core.new_object(name, me, self.col)
        for m in mats:
            ob.data.materials.append(m)
        core.smooth_by_angle(ob, 30)
        return ob

    def _base_mesh(self, name, mats):
        """Hex stone plinth (6.6 m to the corners) the turntable sits on. Slot 0 stone."""
        bm = bmesh.new()
        for (r, z0, z1) in ((6.6, -0.6, 0.0), (6.25, 0.0, 0.15)):
            bmesh.ops.create_cone(bm, cap_ends=True, segments=6, radius1=r, radius2=r - 0.08,
                                  depth=z1 - z0, matrix=Matrix.Translation((0, 0, (z0 + z1) / 2)))
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        ob = core.new_object(name, me, self.col)
        for m in mats:
            ob.data.materials.append(m)
        return ob

    # dish aiming ------------------------------------------------------
    SPOT_YS = (-10.0, -6.0, -2.0, 2.0, 6.0, 10.0)

    @classmethod
    def spot_layout(cls, k):
        """Dish k -> (spot Y, X offset from the sweep front). 2 rows x 6, 4 m apart; west dishes aim north.
        Lead row at front-4 m keeps every incidence angle <= 60 deg (max 59.92 at dish 00, f409)."""
        row, col = divmod(k, 6)
        y = cls.SPOT_YS[5 - col] + (1.0, -1.0)[row]
        off = (-4.0, 0.0)[row]
        return y, off

    @classmethod
    def spot_pos(cls, k, f):
        a, b = clock.S04_SWEEP
        fx = clock.beam_front_x(min(max(f, a), b))
        y, off = cls.spot_layout(k)
        x = fx + off
        return Vector((x, y, float(clock.ground_z(x, y))))

    @staticmethod
    def dish_normal(dish, target, f):
        s = Vector(clock.to_sun(clock.m_at(f)))
        r = (Vector(target) - Vector(dish)).normalized()
        n = (s + r).normalized()
        inc = math.degrees(s.angle(r)) / 2.0
        return n, inc

    @staticmethod
    def angles_of(n):
        th = math.acos(max(-1.0, min(1.0, n.z)))
        ph = math.atan2(n.x, -n.y)
        return th, ph

    def dishes(self):
        sid = self.sid
        bronze = _metal_mat("M_FX_Bronze", "#8C6A3A", patina="#3F7A6A", rough=0.7, metal=0.65, scale=0.7)
        back = self._dish_back_mat()
        iron = _metal_mat("M_FX_Iron", "#2F2B2A", patina="#5A3B2A", rough=0.5, metal=0.75, scale=1.4)
        stone = _stone_mat("M_FX_Plinth")
        glass, seam = self._sunglass_mats()
        mats = (bronze, iron, stone, glass, seam, back)
        if sid in ("S01", "S16"):       # 2-4 km away, beside the hazed castle: share its aerial perspective
            for m in mats:
                _haze_aov(m, 1.0)
        incs = {}
        nfac = 0
        for k, d in enumerate(clock.DISHES):
            gz = float(clock.ground_z(d[0], d[1]))
            base = self._base_mesh(f"FX_DishBase_{k:02d}", [stone])
            base.location = (d[0], d[1], gz)
            yoke = self._yoke_mesh(f"FX_DishYoke_{k:02d}", [bronze, iron])
            yoke.location = (d[0], d[1], gz)
            dish, nfac = self._dish_mesh(f"FX_Dish_{k:02d}", [glass, bronze, seam, back])
            dish.parent = yoke
            dish.location = (0, 0, d[2] - gz)
            a0 = clock.S04_SWEEP[0]
            th_a, ph_a = self.angles_of(self.dish_normal(d, self.spot_pos(k, a0), a0)[0])
            if sid == "S04":
                a, b = clock.S04_SWEEP
                # r3: stowed face-up (mirror to the zenith, yoke already turned to its first aim azimuth): seen
                # edge-on from the far S01 camera instead of as two round 'eyes'; swings up to aim from f389
                th_s, ph_s = 0.0, ph_a
                t0, t1 = self.f0 + 4, a - 1

                def pose(f, k=k, d=d, th_s=th_s, ph_s=ph_s, th_a=th_a, ph_a=ph_a, t0=t0, t1=t1, a=a, b=b):
                    if f <= t0:
                        return th_s, ph_s
                    if f < a:
                        u = core.ease_in_out((f - t0) / (t1 - t0))
                        return core.lerp(th_s, th_a, u), core.lerp(ph_s, ph_a, u)
                    n, _ = self.dish_normal(d, self.spot_pos(k, f), min(f, b))
                    return self.angles_of(n)

                clock.key_series(yoke, "rotation_euler", self.f0, self.f1, lambda f, pose=pose: pose(f)[1], index=2)
                clock.key_series(dish, "rotation_euler", self.f0, self.f1, lambda f, pose=pose: pose(f)[0], index=0)
                incs[k] = [self.dish_normal(d, self.spot_pos(k, f), f)[1] for f in range(a, b + 1)]
            elif sid in ("S01", "S03"):     # stowed face-up (see S04)
                yoke.rotation_euler = (0, 0, ph_a)
                dish.rotation_euler = (0.0, 0, 0)
            else:   # spent: left where the sweep ended
                b = clock.S04_SWEEP[1]
                n, _ = self.dish_normal(d, self.spot_pos(k, b), b)
                th, ph = self.angles_of(n)
                yoke.rotation_euler = (0, 0, ph)
                dish.rotation_euler = (th, 0, 0)
        if incs:
            a, b = clock.S04_SWEEP
            worst = max(max(v) for v in incs.values())
            least = min(min(v) for v in incs.values())
            c = Vector((-147.0, -297.5, 35.5))
            ca = self.dish_normal(c, (-7.0, 0.0, 0.0), a)[1]
            cb = self.dish_normal(c, (-347.0, 0.0, 0.0), b)[1]
            log(f"S04 incidence (battery centre) {ca:.1f} -> {cb:.1f} deg (BIBLE 57.7 -> 28.6); all dishes "
                f"{least:.2f}..{worst:.2f} deg (<=60: {'OK' if worst <= 60.0 else 'FAIL'}), "
                f"effective aperture cos i >= {math.cos(math.radians(worst)):.3f}")
            for k in range(12):
                log(f"  FX_Dish_{k:02d} f{a} {incs[k][0]:.2f} -> f{b} {incs[k][-1]:.2f} deg  (max {max(incs[k]):.2f})")
        self.note(f"dishes x12 ({nfac} hex facets each)")

    def _sunglass_mats(self):
        """Polished bronze sunglass facets: mirrors (metallic 1, roughness 0.04, tint #B07A3A) that reflect the
        sky, dark when idle; R5 stored light shows as hot #FFE2A8 glints flickering facet by facet while the
        battery charges and fires. Seam: the dark shell face between the facets."""
        ctx = self.ctx
        mat, t, out = _mat("M_FX_Sunglass")
        F = _frame(mat, t, ctx)
        glow = _kval(mat, t, "FX_Glow", ctx, self._dish_glow)
        P, N, V = _geo(t)
        fr = t.new("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="fr").outputs["Fac"]
        flick = t.noise(t.xyz(t.mul(fr, 50.0), t.mul(F, 0.21), 0.0), 1.0, detail=1)
        # a few facets at a time flare up; the rest hold a low ember of stored light
        hotf = t.ss(0.52, 0.8, t.add(flick, t.mul(t.sub(fr, 0.5), 0.3)))
        strength = t.mul(glow, t.add(0.12, t.mul(hotf, 1.0)))
        col = t.mixc(t.mul(fr, 0.6), "#FFE2A8", "#F2B35B")
        base = t.mixc(t.mul(fr, 0.6), "#B07A3A", "#C08A48")
        _principled(t, out, base, rough=t.add(0.03, t.mul(fr, 0.025)), metal=1.0, em_col=col, em_str=strength)
        ms, ts, os_ = _mat("M_FX_DishSeam")
        _principled(ts, os_, "#1A1512", rough=0.6, metal=0.3, spec=0.3)
        return mat, ms

    def _dish_back_mat(self):
        """Back of the mirror: the hex facet back-plates as bronze panels (the same 0.92 m lattice as the facets) with
        dark riveted seams and #3F7A6A patina, so the dish seen from behind reads as a hand-built faceted mirror,
        not a smooth modern dish shell."""
        mat, t, out = _mat("M_FX_DishBack")
        tc = t.new("ShaderNodeTexCoord")
        ox, oy, oz = t.sep(tc.outputs["Object"])
        P, N, V = _geo(t)
        de = t.hex_de(t.mul(oy, 1.0), ox, tile=self.HEX_W)          # pointy sides on +-Y like the facets
        seam = t.ss(0.03, 0.012, de)
        n1 = t.noise(tc.outputs["Object"], 0.9, detail=4, rough=0.6)
        n2 = t.noise(tc.outputs["Object"], 6.0, detail=3)
        pat = t.ss(0.5, 0.68, t.add(n1, t.mul(t.sub(n2, 0.5), 0.3)))
        col = t.mixc(pat, "#8C6A3A", "#3F7A6A")
        col = t.mixc(t.mul(t.sub(n2, 0.5), 0.5), col, "#6E5230")
        col = t.mixc(seam, col, "#1A1512")
        bump = t.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.35
        bump.inputs["Distance"].default_value = 0.03
        t.feed(bump.inputs["Height"], t.sub(t.mul(n2, 0.2), seam))
        _principled(t, out, col, rough=t.add(0.58, t.mul(pat, 0.3)), metal=t.sub(0.8, t.mul(pat, 0.6)),
                    normal=bump.outputs["Normal"])
        mat.diffuse_color = core.hex_rgba("#8C6A3A")
        return mat

    def _dish_glow(self, f):
        """Facet emission level (R5): barely lit while stowed (S01), dark when idle (S03), charging -> firing
        -> spent in S04. Kept so the glints stay below display white (no white-gold before S14 f1817)."""
        sid = self.sid
        if sid == "S01":
            return 0.03 + 0.05 * core.smoothstep(1, 144, f)
        if sid == "S03":
            return 0.04
        if sid == "S04":
            a, b = clock.S04_SWEEP
            if f < a:
                return 0.08 + 0.5 * core.smoothstep(self.f0, a, f) + 0.04 * math.sin(f * 0.9)
            if f <= b:
                # motion review: the stored light runs out over the last ~10 frames with the beams (S04_END_TAPER)
                env = self.s04_env(f)
                return max(0.15, 1.5 * math.exp(-(f - a) / 30.0)) * env + 0.02 * (1.0 - env)
            return 0.02
        return 0.0

    # motion review (S04 f489-490): beams, spots, flames, the spot light and the facet glow used to stop in one
    # frame at the sweep end. They now share this envelope: 1 until b-10, smoothly to 0 at b (global 479 -> 489).
    S04_END_TAPER = 10

    @classmethod
    def s04_env(cls, f):
        b = clock.S04_SWEEP[1]
        return 1.0 - core.smoothstep(b - cls.S04_END_TAPER, b, f)

    # ------------------------------------------------------------------ S04 beams, spots, smoke
    def beams_s04(self):
        a, b = clock.S04_SWEEP
        cam = self.cam0

        def inten(f):
            if f < a or f > b:
                return 0.0
            ramp = core.smoothstep(a - 0.5, a + 1.5, f) * (1.0 - 0.35 * core.smoothstep(b - 30, b, f))
            return ramp * self.s04_env(f) * (0.93 + 0.07 * math.sin(f * 1.7))

        def after(f):
            """Afterglow of the burnt line in the dust: rises while the beams taper, then dies away."""
            if f <= b:
                return 1.0 - self.s04_env(f) if f >= a else 0.0
            return math.exp(-(f - b) / 10.0)

        # review r2: 0.45 -> 0.2 and core 3.0 -> 1.5 so the core reads #FFE2A8 instead of clipping to white
        bmat = _beam_mat("M_FX_DishBeam", self.ctx, GOLD_HALO, GOLD_CORE, lambda f: 0.2 * inten(f),
                         sigma_halo=0.5, sigma_core=0.1, core_k=1.5, end_fade=(0.004, 0.8), dust=0.75,
                         inv_max=2.4, scroll=-50.0, dust_scale=0.08)   # r4: 12 cones converge in depth at the spots
                                                                       # (f470 clipped 253,219,192): cap 4 -> 2.4, fade from 0.8
        R0, R1 = 4.2, 1.6
        for k, d in enumerate(clock.DISHES):
            ob = _no_shadow(_cone(f"FX_Beam_{k:02d}", R0, R1, self.col, segs=20, rings=8))
            ob.data.materials.append(bmat)

            def xf(f, k=k, d=d):
                ff = min(max(f, a), b)
                tgt = self.spot_pos(k, ff)
                n, _ = self.dish_normal(d, tgt, ff)
                src = Vector(d) + n * 0.7
                dvec = tgt - src
                return dict(location=src, rotation_euler=_track_euler(dvec), scale=(1.0, 1.0, dvec.length))

            _key_obj(ob, self.frames, xf)
            core.visible_between(ob, a, b)
        # white-hot focal spots on the ground (the 3.1-3.3 m images)
        sm, t, out = _mat("M_FX_SpotCore", "BLENDED")
        I = _kval(sm, t, "FX_I", self.ctx, lambda f: inten(f))
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        r = t.vlen(t.xyz(t.mul(t.sub(u, 0.5), 2.0), t.mul(t.sub(v, 0.5), 2.0), 0.0))
        e = t.mul(t.add(t.mul(t.ss(1.0, 0.45, r), 2.2), t.mul(t.ss(0.5, 0.0, r), 2.6)), 0.1)  # r4: the S04 camera looks up the spot
        # rows (Y), so the 12 flat cores stack ~6-12 deep on screen (the f470 clip at x~205 turned out to be world:
        # it stays with every FX_ object hidden, build/stills/t_nofx_S04_f00470.png)
        col = t.mixc(t.ss(0.2, 0.9, r), GOLD_CORE, (1.0, 0.26, 0.02))
        _additive(t, out, col, t.mul(e, I))
        for k in range(12):
            disc = _no_shadow(_grid_strip(f"FX_Spot_{k:02d}", -2.2, 2.2, -2.2, 2.2, 1.1, 1.1, self.col,
                                          _flat, lift=0.25))
            disc.data.materials.append(sm)
            _key_obj(disc, self.frames, lambda f, k=k: dict(location=self.spot_pos(k, f)))
            core.visible_between(disc, a, b)
        # spot flames (camera-facing cards)
        cm = _glow_card_mat("M_FX_SpotFlame", self.ctx, GOLD_HALO, (0.9, 0.16, 0.02),
                            lambda f: 0.0 if (f < a or f > b + 3) else 0.3 * core.smoothstep(a - 0.5, a + 2, f)
                            * (1.0 - core.smoothstep(b - self.S04_END_TAPER + 1, b + 3, f)), rise=5.0)
        rg = _rng("spotflames")
        for k in range(12):
            w = float(rg.uniform(5.0, 7.5))
            h = float(rg.uniform(8.0, 13.0))
            card = _no_shadow(_card(f"FX_SpotFlame_{k:02d}", w, h, self.col, z0=-0.8))
            card.data.materials.append(cm)
            _key_obj(card, self.frames, lambda f, k=k: dict(
                location=self.spot_pos(k, f) + Vector((1.5, 0, 0)),
                rotation_euler=(0.0, 0.0, _face_cam(self.spot_pos(k, f), cam))))
            core.visible_between(card, a, b + 3)
        # the burning line's light scattering in the dust over it: a ground-hugging glow, brightest 3-4 m up,
        # gone by ~30 m, trailing downwind (+X) over the still-smoking strip (review r2: no floating "sun")
        H, Wd, uf, z0 = 34.0, 120.0, 0.18, -1.5
        hz = _ground_haze_mat("M_FX_SpotHaze", self.ctx, _lin("#FFC98A"), _lin("#C8602A"),
                              lambda f: 0.15 * inten(f) + 0.05 * after(f), H, uf, z0)
        hc = _no_shadow(_card("FX_SpotHaze", Wd, H, self.col, z0=z0))
        hc.data.materials.append(hz)

        def haze_xf(f):
            fx = clock.beam_front_x(min(max(f, a), b))
            ctr = Vector((fx + (0.5 - uf) * Wd, 0.0, float(clock.ground_z(fx, 0.0))))
            return dict(location=ctr, rotation_euler=(0.0, 0.0, _face_cam(ctr, cam)))

        _key_obj(hc, self.frames, haze_xf)
        core.visible_between(hc, a, self.f1)
        lt = _point_light("FX_SpotLight", self.col, (0, 0, 0), "#FFC98A", 0.0, 6.0, False)
        _key_obj(lt, self.frames, lambda f: dict(location=(clock.beam_front_x(min(max(f, a), b)) - 1.0, 0.0, 6.0)))
        clock.key_series(lt.data, "energy", self.f0, self.f1, lambda f: 2.0e4 * inten(f))
        self.note("beams x12 + spots")

    def _burn_tw(self):
        """World seconds at which the sweep burns X (linear in X): tw_b(x) = A + K * x."""
        a, b = clock.S04_SWEEP
        x0, x1 = clock.S04_SWEEP_X
        ta, tb = tw_at(a), tw_at(b)
        K = (tb - ta) / (x1 - x0)
        return ta - K * x0, K

    def smoke_s04(self):
        """Burn smoke: parcels leave the burnt strip once the spots pass, rise at W and drift +X with the wind."""
        A0, K = self._burn_tw()
        W, U = 11.0, WIND.x          # buoyant flash plume: the fused crust vaporises under ~100x sunlight
        mat, t, out = _mat("M_FX_SmokeS04")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        tau = t.mul(z, 1.0 / W)
        x0 = t.sub(x, t.mul(tau, U))
        te = t.sub(TW, tau)
        tb = t.add(A0, t.mul(x0, K))
        sa = t.sub(te, tb)
        E = t.mul(t.ss(0.0, 0.35, sa), t.add(0.35, t.mul(t.expdecay(sa, 4.0), 0.65)))
        inpath = t.mul(t.ss(-352.0, -340.0, x0), t.ss(-2.0, -12.0, x0))
        adv = t.vsub(P, t.xyz(t.mul(TW, U), 0.0, t.mul(TW, W * 0.5)))
        n1 = t.noise(adv, 0.045, detail=4, rough=0.6, distortion=0.4)
        n2 = t.noise(adv, 0.2, detail=3)
        nn = t.add(t.mul(n1, 0.75), t.mul(n2, 0.25))
        lat = t.ss(t.add(15.0, t.mul(z, 0.4)), t.add(6.0, t.mul(z, 0.2)), t.add(t.ab(y), t.mul(t.sub(n2, 0.5), 8.0)))
        shape = t.ss(0.34, 0.6, nn)
        dens = t.mul(t.mul(t.mul(t.mul(E, inpath), lat), shape), t.ex(t.mul(z, -1.0 / 55.0)))
        # fresh smoke is lit from below by the burning line (hottest low and young)
        hot = t.mul(t.mul(t.expdecay(sa, 1.4), t.ss(0.0, 0.1, sa)), t.add(0.35, t.mul(t.ex(t.mul(z, -1.0 / 14.0)), 0.65)))
        emc = t.mixc(t.ss(0.0, 1.0, hot), "#6E2A10", "#F08A3A")
        _volume(t, out, t.mul(dens, 0.17), "#6D6058", aniso=0.35, em_col=emc,
                em_str=t.mul(t.mul(hot, dens), 2.4))
        box = _box("FX_SmokeS04", (-372.0, -34.0, 0.0), (40.0, 34.0, 70.0), self.col, mat)
        _no_shadow(box)
        self.note("burn smoke (volume)")

    # ------------------------------------------------------------------ burnt path decal (R4)
    def burnt_path(self):
        bp = clock.BURNT_PATH
        x0, x1 = bp["x0"] - 6, bp["x1"] + 4
        y0, y1 = -bp["half_w"] - 3.5, bp["half_w"] + 3.5
        lift = self.lift_for(x0, x1, y0, y1)
        step = 1.0 if lift < 0.1 else 2.0
        ob = _grid_strip("FX_BurntPath", x0, x1, y0, y1, step, step, self.col, clock.ground_z, lift=lift)
        _no_shadow(ob)
        ob.data.materials.append(self._burnt_mat())
        self.note(f"burnt path (lift {lift:.2f})")

    def _burnt_mat(self):
        """Sun-fused salt crust: black char, glassy fused streaks along the sweep, wind-blown ash, shrinkage
        cracks, browned halo. Emission ages in world seconds: white-hot at the spot, orange glow (s), embers (min)."""
        mat, t, out = _mat("M_FX_Burnt", "BLENDED")
        TW = _tw(mat, t, self.ctx)
        A0, K = self._burn_tw()
        P, N, V = _geo(t)
        x, y, z = t.sep(P)
        nVL = t.noise(P, 0.012, detail=2)
        nL = t.noise(P, 0.04, detail=3)
        nM = t.noise(P, 0.3, detail=5, rough=0.6)
        nF = t.noise(P, 2.5, detail=4)
        nE = t.noise(P, 0.35, detail=1.5)
        en = t.add(t.add(t.mul(t.sub(nVL, 0.5), 14.0), t.mul(t.sub(nL, 0.5), 8.0)), t.mul(t.sub(nE, 0.5), 2.4))
        age = t.add(t.sub(TW, t.add(A0, t.mul(x, K))), t.mul(t.sub(nM, 0.5), 0.05))
        rev = t.ss(-0.03, 0.03, age)
        ay = t.ab(y)
        core_ = t.ss(12.2, 11.6, t.add(ay, en))
        halo = t.ss(13.6, 11.8, t.add(ay, t.mul(en, 1.15)))
        ends = t.mul(t.ss(-353.0, -341.0, t.sub(t.add(x, en), t.mul(t.sq(t.div(y, 12.0)), 6.0))),
                     t.ss(-5.0, -7.5, t.add(x, t.mul(en, 0.7))))
        if self.sid in ("S06", "S16"):
            # S06: the party runs ON the corridor at ground level: it must hide the world's salt crust everywhere
            # inside |Y| <= 12 (review r2), only the ragged rim beyond that stays noisy. S16 (r4): at 2 km the
            # ragged edges thinned the 3 px sliver to a notch, so it is solid there too
            core_ = t.mx(core_, t.ss(12.4, 12.0, ay))
            halo = t.mx(halo, core_)
        alpha = t.mul(t.mul(t.mx(core_, t.mul(halo, 0.9)), ends), rev)
        # lanes from the 12 spot tracks (2 m period) and streaks along X
        lane = t.add(0.8, t.mul(t.m("SINE", t.mul(t.add(y, t.mul(t.sub(nM, 0.5), 0.8)), math.pi)), 0.2))
        sv = t.xyz(t.mul(x, 0.06), t.mul(y, 1.1), 0.0)
        streak = t.noise(sv, 1.0, detail=4, rough=0.55)
        glass = t.mul(t.mul(t.ss(0.6, 0.7, t.add(streak, t.mul(t.sub(nF, 0.5), 0.1))), core_), 0.6)
        # wind-blown ash drifts (+X streaks), more toward the edges
        av = t.xyz(t.mul(x, 0.12), t.mul(y, 0.55), 0.0)
        ashn = t.noise(av, 1.0, detail=4)
        edge_t = t.ss(7.0, 12.5, t.add(ay, en))
        ash = t.ss(0.52, 0.68, t.add(t.add(t.mul(ashn, 0.7), t.mul(nL, 0.3)), t.mul(edge_t, 0.08)))
        # crust shrinkage cracks (warped cells, ~1.4 m)
        warp = t.vsc(t.vsub(t.noise(P, 0.6, detail=3, color=True), (0.5, 0.5, 0.5)), 0.9)
        d = t.voronoi_edge(t.vadd(P, warp), 0.75, rnd=1.0)
        crack = t.mul(t.ss(0.03, 0.0, t.add(d, t.mul(t.sub(nF, 0.5), 0.04))), t.sub(1.0, glass))
        # colour layers. Per-shot looks (review r2): S06 runs ON the path at ground level, so it is a dark
        # matte corridor (#1E1A18, roughness 0.95, cracks and ash subdued, sparse glass); S16 sees it from
        # 2 km at dusk, so it is near-black with a faint cold sky rim along its edges.
        sid = self.sid
        dark = sid in ("S06", "S16")
        ash_k = 0.12 if sid == "S06" else (0.05 if sid == "S16" else 0.75)
        crack_k = 0.1 if sid == "S06" else 0.7
        if sid == "S06":
            charc = t.mixc(t.mul(t.add(t.mul(nM, 0.7), t.mul(nL, 0.3)), 0.5), "#1E1A18", "#2A2420")
        elif sid == "S16":
            charc = t.mixc(t.mul(nM, 0.5), "#0C0B0C", "#151314")
        else:
            charc = t.vsc(t.mixc(t.add(t.mul(nM, 0.7), t.mul(nL, 0.3)), "#1E1915", "#4A3F36"), lane)
        halo_c = t.mixc(t.ss(11.6, 13.6, t.add(ay, en)), "#3E3026", "#7E6A54") if not dark else             t.mixc(t.ss(11.6, 13.6, t.add(ay, en)), "#1E1A18", "#4A3F33")
        col = t.mixc(t.mul(t.sub(1.0, core_), 0.95), charc, halo_c)
        col = t.mixc(t.mul(t.mul(ash, ash_k), core_), col, "#8A847B")
        if sid == "S06":
            glass = t.mul(glass, t.ss(0.62, 0.7, nM))       # keep the fused-glass glints sparse
        col = t.mixc(glass, col, "#0B0A0C")
        col = t.mixc(t.mul(crack, crack_k), col, "#040304")
        if dark:
            rough = t.sub(0.95, t.mul(glass, 0.25))
        else:
            rough = t.sub(t.add(0.92, t.mul(ash, 0.06)), t.mul(glass, 0.3))
        # emission (world seconds)
        hot = t.mul(t.expdecay(age, 0.18), rev)
        warm = t.mul(t.expdecay(age, 2.5), rev)
        ember = t.mul(t.expdecay(age, 35.0), rev)
        smoulder = t.mul(t.expdecay(age, 240.0), rev)
        sparse = t.ss(0.58, 0.72, nM)
        if sid == "S04":
            # motion review: the beams taper over the sweep's last S04_END_TAPER frames, so the white-hot / warm
            # front they leave fades with them over the matching last stretch of the path (burn frame b-10 -> b)
            a_, b_ = clock.S04_SWEEP
            sx0, sx1 = clock.S04_SWEEP_X
            xt = sx0 + (sx1 - sx0) * (b_ - self.S04_END_TAPER - a_) / (b_ - a_)
            envx = t.ss(sx1, xt, x)
            hot = t.mul(hot, envx)
            warm = t.mul(warm, t.add(0.25, t.mul(envx, 0.75)))
        e1 = t.vsc(GOLD_CORE, t.mul(t.mul(hot, 2.2), core_))          # r3: was 7x #FFE2A8 (clipped white)
        e2 = t.vsc(_lin("#E2622B"), t.mul(t.mul(warm, t.add(0.2, t.mul(crack, 1.5))), t.mul(t.add(0.4, nM), core_)))
        e3 = t.vsc(_lin("#B8401A"), t.mul(t.mul(ember, crack), t.mul(sparse, 1.2)))
        e4 = t.vsc(_lin("#8A2A10"), t.mul(t.mul(smoulder, crack), t.mul(t.ss(0.66, 0.76, nM), 0.25)))
        em = t.vadd(t.vadd(e1, e2), t.vadd(e3, e4))
        em = t.vsc(em, t.sub(1.0, t.mul(ash, 0.7)))
        if sid == "S16":
            # faint cold rim: fused crust along both edges catching the blue dusk sky, so the strip reads at 2 km
            rim = t.mul(t.mul(t.ss(9.8, 11.2, t.add(ay, t.mul(en, 0.3))), t.ss(12.8, 11.6, t.add(ay, t.mul(en, 0.3)))),
                        ends)
            em = t.vadd(em, t.vsc(_lin("#7F8FB8"), t.mul(rim, 0.16)))
        bump = t.new("ShaderNodeBump")
        bump.inputs["Strength"].default_value = 0.1 if dark else 0.35
        bump.inputs["Distance"].default_value = 0.04
        t.feed(bump.inputs["Height"], t.sub(t.mul(t.mul(nF, 0.5), t.sub(1.0, glass)),
                                            t.mul(crack, 0.15 if sid == "S06" else 0.9)))
        spec = t.add(0.2, t.mul(glass, 0.1))
        if sid == "S13":
            spec = t.mul(spec, 0.3)                          # far glints read as city lights from 0.2 m up
        elif sid == "S16":
            # r4: seen at 0.7 deg from 2 km the crust's grazing (Fresnel) reflection of the violet dusk sky made it as
            # bright as the plain around it (only a notch of the strip read dark): no specular lobe at all there
            spec = 0.0
        elif dark:
            spec = t.add(0.12, t.mul(glass, 0.12))
        _principled(t, out, col, rough=rough, alpha=alpha, em_col=em, em_str=1.0, normal=bump.outputs["Normal"],
                    spec=spec)
        return mat

    # ------------------------------------------------------------------ S01 crows
    def crows(self):
        """Dark salt crows (#2A2630, ~3 m wingspan) in flocks along the 24 ribs. Each flock bursts off its rib
        within ~0.15 s of the violet seam front passing its perch height (clock.seam_z), so the bursts stagger
        down the cage with the seam. Flocks favour the ribs facing the S01 camera and the silhouette ribs,
        where the dark birds read against the pale cage and the sky."""
        rg = _rng("crows")
        cx, cy = clock.CASTLE_C
        seam = [(f, clock.seam_z(f)) for f in range(1, self.f1 + 60)]
        cam_az = math.atan2(self.cam0.y - cy, self.cam0.x - cx)
        pts, toff, dirs, yaw0 = [], [], [], []
        flocks = []
        for i in range(24):
            az = math.radians(7.5 + 15.0 * i)
            dv = abs((az - cam_az + math.pi) % (2 * math.pi) - math.pi)     # 0 = rib faces the camera
            facing = dv < math.radians(55)
            silhouette = abs(dv - math.pi / 2) < math.radians(28)
            nfl = 4 if facing else (3 if silhouette else 1)
            for _ in range(nfl):
                flocks.append((i, az, float(rg.uniform(0.32, 0.97)), int(rg.integers(14, 30))))
        for (i, az, tt0, nb) in flocks:
            ca, sa = math.cos(az), math.sin(az)
            got, tries = 0, 0
            zs = []
            while got < nb and tries < nb * 20:
                tries += 1
                tt = min(0.985, max(0.3, tt0 + rg.normal() * 0.018))
                r, z = clock.rib_point(tt)
                r2, z2 = clock.rib_point(min(1.0, tt + 0.002))
                dr, dz = r2 - r, z2 - z
                ln = math.hypot(dr, dz)
                nr, nz = dz / ln, -dr / ln          # outward normal in (r, z)
                if nz < 0.2:                        # only on the upward-facing back of the rib
                    continue
                half_d = core.lerp(5.0, 2.0, tt)
                half_w = core.lerp(7.0, 2.5, tt) * 0.85
                lat = rg.uniform(-half_w, half_w)
                rr = r + nr * (half_d + 0.2)
                zz = z + nz * (half_d + 0.2)
                pts.append((cx + rr * ca - lat * sa, cy + rr * sa + lat * ca, zz))
                zs.append(zz)
                dirs.append((ca, sa, 0.0))
                yaw0.append(az + math.pi + rg.uniform(-1.4, 1.4))
                got += 1
            if not zs:
                continue
            ztop = max(zs)
            f_burst = next((f for f, sz in seam if sz <= ztop), self.f1 + 200)
            toff += [f_burst + float(rg.uniform(0.0, 3.5)) for _ in zs]
        n = len(pts)
        dirs = np.asarray(dirs, dtype=np.float32)
        attrs = dict(fo=np.asarray(toff), dir=dirs, spd=rg.uniform(8.0, 14.0, n), climb=rg.uniform(2.5, 7.0, n),
                     ph=rg.random(n), flap=rg.uniform(3.2, 4.6, n), yaw0=np.asarray(yaw0), sz=rg.uniform(2.3, 2.6, n))
        ob = _points_object("FX_Crows", self.col, pts, attrs)
        tmpl = self._crow_templates()
        mod = core.gn_modifier(ob, self._crow_tree(), "FX_Crows")
        core.gn_set_input(mod, "Perch", tmpl[0])
        core.gn_set_input(mod, "WingUp", tmpl[1])
        core.gn_set_input(mod, "WingDown", tmpl[2])
        core.gn_set_input(mod, "Scale", 1.0)
        zs = [p[2] for p in pts]
        flown = {f: sum(1 for fo in toff if fo <= f) for f in (80, 100, 120, self.f1)}
        log(f"crows: {n} in {len(flocks)} flocks on 24 ribs z {min(zs):.0f}..{max(zs):.0f} m, wingspan "
            f"{1.24 * 2.3:.1f}-{1.24 * 2.6:.1f} m; airborne {flown} (seam_z f80={clock.seam_z(80):.0f}, "
            f"f100={clock.seam_z(100):.0f}, f120={clock.seam_z(120):.0f})")
        self.note("crows")

    def _crow_templates(self):
        mat = core.material("M_FX_Crow", "#2A2630", rough=0.8)
        head = core.material("M_FX_CrowHead", "#1E1C22", rough=0.7)
        for m in (mat, head):           # a little of the castle's haze, so they sit at 4 km but stay dark
            _haze_aov(m, 0.3)
        out = []
        for kind in ("perch", "up", "down"):
            bm = bmesh.new()
            core.bm_sphere(bm, (0, 0, 0.18), 0.12, segs=8, rings=6, scale=(2.0, 0.85, 0.85))
            hv = core.bm_sphere(bm, (0.24, 0, 0.25), 0.07, segs=8, rings=5)
            for f in {f for v in hv for f in v.link_faces}:
                f.material_index = 1
            tail = [bm.verts.new(p) for p in ((-0.2, -0.03, 0.18), (-0.42, -0.08, 0.15), (-0.42, 0.08, 0.15),
                                               (-0.2, 0.03, 0.18))]
            bm.faces.new(tail)
            if kind == "perch":
                for s in (-1, 1):
                    w = [bm.verts.new(p) for p in ((0.12, s * 0.1, 0.24), (-0.3, s * 0.11, 0.2), (-0.05, s * 0.12, 0.13))]
                    bm.faces.new(w)
            else:
                dz = 0.28 if kind == "up" else -0.22
                for s in (-1, 1):
                    w = [bm.verts.new(p) for p in ((0.1, s * 0.08, 0.22), (-0.12, s * 0.08, 0.2),
                                                   (-0.2, s * 0.62, 0.2 + dz), (0.02, s * 0.62, 0.22 + dz * 1.1))]
                    bm.faces.new(w if s > 0 else w[::-1])
            me = bpy.data.meshes.new(f"FX_CrowTmpl_{kind}")
            bm.to_mesh(me)
            bm.free()
            ob = core.new_object(f"FX_CrowTmpl_{kind}", me, self.col)
            ob.data.materials.append(mat)
            ob.data.materials.append(head)
            ob.hide_render = True
            ob.hide_viewport = True
            out.append(ob)
        return out

    def _crow_tree(self):
        tree, gi, go = core.gn_tree("FX_CrowGN", [("Perch", "NodeSocketObject"), ("WingUp", "NodeSocketObject"),
                                                  ("WingDown", "NodeSocketObject"), ("Scale", "NodeSocketFloat")])
        t = T(tree)
        F = t.new("GeometryNodeInputSceneTime").outputs["Frame"]
        fo = _gn_attr(t, "fo")
        age = t.mx(t.mul(t.sub(F, fo), 1.0 / FPS), 0.0)
        fly = t.m("GREATER_THAN", F, fo)
        d = _gn_attr(t, "dir", True)
        spd, climb, ph, flap = _gn_attr(t, "spd"), _gn_attr(t, "climb"), _gn_attr(t, "ph"), _gn_attr(t, "flap")
        ramp = t.mn(age, 1.0)
        php = t.mul(ph, 6.2832)
        wob = t.xyz(t.mul(t.m("SINE", t.add(t.mul(age, 1.7), php)), 3.0),
                    t.mul(t.m("COSINE", t.add(t.mul(age, 1.3), php)), 3.0),
                    t.mul(t.m("SINE", t.add(t.mul(age, 2.3), php)), 1.2))
        wob = t.vsc(wob, ramp)
        horiz = t.vsc(d, t.mul(spd, age))
        vert = t.xyz(0.0, 0.0, t.mul(climb, age))
        drift = t.vsc(tuple(WIND), age)
        off = t.vadd(t.vadd(t.vadd(horiz, vert), drift), wob)
        pos = t.new("GeometryNodeInputPosition").outputs["Position"]
        sp = t.new("GeometryNodeSetPosition")
        t.feed(sp.inputs["Geometry"], gi.outputs["Geometry"])
        t.feed(sp.inputs["Position"], t.vadd(pos, off))
        dx, dy, _ = t.sep(d)
        yaw_f = t.m("ARCTAN2", t.mul(dy, spd), t.add(t.mul(dx, spd), WIND.x))
        yaw = t.add(t.mul(yaw_f, fly), t.mul(_gn_attr(t, "yaw0"), t.sub(1.0, fly)))
        rot = t.xyz(0.0, t.mul(fly, -0.15), yaw)
        rot_r = _gn_rot(t, rot)
        flp = t.m("FLOOR", t.mul(t.m("FRACT", t.add(t.mul(age, flap), ph)), 2.0))
        sels = [t.sub(1.0, fly), t.mul(fly, t.sub(1.0, flp)), t.mul(fly, flp)]
        sz = t.mul(_gn_attr(t, "sz"), gi.outputs["Scale"])
        join = t.new("GeometryNodeJoinGeometry")
        for sock_name, sel in zip(("Perch", "WingUp", "WingDown"), sels):
            oi = t.new("GeometryNodeObjectInfo", transform_space="ORIGINAL")
            t.feed(oi.inputs["Object"], gi.outputs[sock_name])
            iop = t.new("GeometryNodeInstanceOnPoints")
            t.feed(iop.inputs["Points"], sp.outputs["Geometry"])
            t.feed(iop.inputs["Selection"], sel)
            t.feed(iop.inputs["Instance"], oi.outputs["Geometry"])
            t.feed(iop.inputs["Rotation"], rot_r)
            t.feed(iop.inputs["Scale"], t.xyz(sz, sz, sz))
            t.feed(join.inputs["Geometry"], iop.outputs["Instances"])
        t.feed(go.inputs["Geometry"], join.outputs["Geometry"])
        return tree

    # ------------------------------------------------------------------ S02 march dust
    def march_dust(self):
        mat, t, out = _mat("M_FX_MarchDust")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        adv = t.vsub(P, t.xyz(t.mul(TW, WIND.x), 0.0, 0.0))
        n1 = t.noise(adv, 0.05, detail=3, distortion=0.3)
        n2 = t.noise(adv, 0.35, detail=3)
        blocks = t.mul(t.ss(-1125.0, -1105.0, x), t.ss(-1000.0, -1030.0, x))
        dens = t.mul(t.mul(t.ex(t.mul(z, -1.0 / 2.2)), blocks), t.ss(0.35, 0.75, t.add(t.mul(n1, 0.7), t.mul(n2, 0.3))))
        _volume(t, out, t.mul(dens, 0.12), "#E2C49A", aniso=0.6, absorb="#C9A27E")
        _no_shadow(_box("FX_MarchDust", (-1130.0, -150.0, 0.0), (-985.0, 150.0, 12.0), self.col, mat))
        self.note("march dust")

    # ------------------------------------------------------------------ S05 contact dust + smoulder
    def contact_dust(self):
        """Dust thrown up where and when the lines meet: t >= t_world(contact_m_at(y)) (the front ranks start
        kicking it ~1 s before they touch). Violent first burst rising at 7 m/s into a 15-25 m wall, leaning
        +X with the wind; dense enough to read from the S05 crane (radius 240 m, z 120 m)."""
        tc0 = clock.t_world(clock.CONTACT_M)
        kY = 1.0 / clock.CONTACT_SPREAD
        W, U = 7.0, WIND.x
        mat, t, out = _mat("M_FX_ContactDust")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        tau = t.mul(z, 1.0 / W)
        x0 = t.sub(x, t.mul(tau, U))
        te = t.sub(TW, tau)
        adv = t.vsub(P, t.xyz(t.mul(TW, U), 0.0, t.mul(TW, 1.2)))
        n1 = t.noise(adv, 0.06, detail=4, rough=0.6, distortion=0.4)
        n2 = t.noise(adv, 0.25, detail=3)
        n3 = t.noise(t.xyz(t.mul(x, 0.04), t.mul(y, 0.04), 0.0), 1.0, detail=2)
        tcy = t.add(tc0, t.mul(t.add(t.ab(y), t.mul(t.sub(n2, 0.5), 3.0)), kY))
        sa = t.sub(te, tcy)
        # the charging front ranks raise dust ~2 s before the lines touch (r4: was ~1 s, which left the contact frame
        # f529 with only a ground-hugging puff), so the contact frame already shows a dense 10-15 m column at the centre
        E = t.mul(t.ss(-2.6, -0.9, sa), t.add(0.55, t.mul(t.expdecay(sa, 2.5), 0.9)))
        melee = t.mul(t.ss(-372.0, -360.0, x0), t.ss(-322.0, -334.0, x0))
        Hc = t.add(15.0, t.mul(n3, 10.0))                     # wall top 15-25 m
        top = t.ss(t.add(Hc, 2.0), t.sub(Hc, 6.0), t.add(z, t.mul(t.sub(n1, 0.5), 8.0)))
        nn = t.add(t.mul(n1, 0.75), t.mul(n2, 0.25))
        # r4: the low-frequency noise put a hole over the centre at f529 (no dust at the contact frame at all): the
        # young burst (first ~3 s at each point of the line) keeps a noisy floor so the first impact always shows
        young = t.ss(4.0, 1.0, sa)
        shape = t.mx(t.ss(0.34, 0.62, nn), t.mul(t.mul(young, 0.6), t.ss(0.12, 0.38, nn)))   # integrator r4: sparser
        # r4: x0.9 -> x2.0: a 15 m wall seen from ~270 m spans less than one volume slice (EEVEE froxels, worst at draft),
        # which averaged it to a faint smudge (fx-only f529 test); the denser wall stays opaque after that averaging
        # integrator r4: 2.0 -> 0.55. At final quality (8 px tiles) x2.0 rendered an opaque brown slab with box-like edges
        dens = t.mul(t.mul(t.mul(t.mul(E, melee), top), shape), 0.06)   # optical depth ~2-4 across the wall
        _volume(t, out, dens, "#A08668", aniso=0.35)   # integrator r4: lighter dust, still darker than the sunlit sand
        _no_shadow(_box("FX_ContactDust", (-378.0, -80.0, 0.0), (-286.0, 80.0, 32.0), self.col, mat))
        self.contact_puffs(tc0)
        reach0 = clock.CONTACT_SPREAD * max(0.0, tw_at(self.f0 + 55) - tc0)
        log(f"contact dust: contact t_w {tc0:.1f}s (f{self.f0 + (self.shot.m0 - clock.CONTACT_M) * 1440:.1f}), "
            f"spreads {clock.CONTACT_SPREAD} m/s: |Y|<={reach0:.1f} m at f{self.f0 + 55}, "
            f"{clock.CONTACT_SPREAD * (tw_at(self.f1) - tc0):.0f} m at f{self.f1}; wall 15-25 m, rise {W} m/s")
        self.note("contact dust (volume)")

    PUFF_LIN = (0.62, 0.36, 0.2)     # integrator r4: lighter sandy dust (the darker tone read as a lens smudge)

    def contact_puffs(self, tc0):
        """The low part of the contact dust as camera-facing dust puffs. From the S05 crane (~270 m, 26 deg down) EEVEE's
        volume slices are ~20-30 m deep there, so volume dust within ~12 m of the ground falls into the slice that holds
        the ground and is dropped (r4 test: with density forced on, only the top of the wall rendered; the contact frame
        f529 showed nothing). Each puff starts where the clock's contact reaches its Y (2 s early: the charging
        ranks kick it up), billows to 8-14 m and drifts +X with the wind; it leans on the volume wall above it."""
        rg = _rng("contactpuffs")
        s = self.shot
        mat, t, out = _mat("M_FX_ContactPuff", "BLENDED")
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        oi = t.new("ShaderNodeObjectInfo")
        fade = t.sep(oi.outputs["Color"])[0]
        seed = t.mul(oi.outputs["Random"], 53.0)
        cx, cy = t.mul(t.sub(u, 0.5), 2.0), t.mul(t.sub(v, 0.5), 2.0)
        r2 = t.add(t.mul(cx, cx), t.mul(cy, cy))
        n = t.noise(t.xyz(t.mul(cx, 1.7), t.mul(cy, 1.7), seed), 1.0, detail=4, rough=0.6, distortion=0.3)
        a = t.mul(t.ss(1.0, 0.25, t.add(r2, t.mul(t.sub(n, 0.5), 0.9))), t.ss(0.25, 0.6, n))
        a = t.mul(t.mul(a, fade), 0.38)     # integrator r4: 0.9 -> 0.38, the 26 overlapping cards read as one opaque blob
        a = t.mul(a, t.add(0.85, t.mul(n, 0.3)))
        # self-lit, not shaded: a vertical card under a 5 deg sun is either ~10x brighter than the ground (facing the
        # sun) or black (facing away, late in the orbit); dust lit through and around reads as one even sandy-brown
        # mass, so the puff shows a fixed lit-dust radiance over what it hides (absorb = its alpha)
        # PUFF_LIN through S05's dehaze grade (offset -0.246/-0.114/-0.067, slope 1.5) at -1 EV displays ~#7A5030:
        # dust brown, darker than the sunlit plain like the volume wall above it (tools/gradesim.py chain)
        _additive(t, out, self.PUFF_LIN, a, absorb=a)
        n_y = 13
        made = 0
        for i in range(n_y):
            for row in (-1, 1):
                y = (i - (n_y - 1) / 2) * 7.0 + float(rg.uniform(-2.0, 2.0))
                x = -347.0 + row * 4.0 + float(rg.uniform(-2.0, 2.0))
                ts = tc0 + abs(y) / clock.CONTACT_SPREAD - 2.0 + float(rg.uniform(-0.3, 0.3))
                size0, grow = float(rg.uniform(5.0, 7.0)), float(rg.uniform(2.2, 3.2))
                card = _no_shadow(_card(f"FX_ContactPuff_{made:02d}", 1.0, 1.0, self.col, z0=-0.5))
                card.data.materials.append(mat)
                made += 1

                def xf(f, x=x, y=y, ts=ts, size0=size0, grow=grow):
                    age = tw_at(f) - ts
                    if age <= 0.0:
                        return dict(location=(x, y, 1.0), scale=(0.0, 0.0, 0.0), color=(0.0, 0.0, 0.0, 1.0),
                                    rotation_euler=(0.0, 0.0, 0.0))
                    sz = min(14.0, size0 + grow * math.sqrt(age) * 2.0)
                    p = Vector((x + WIND.x * 0.6 * age, y, 0.45 * sz + 1.2 * age))
                    cam = _cam_loc(s, f)
                    dv = cam - p
                    k = core.smoothstep(0.0, 0.6, age) * (0.55 + 0.45 * math.exp(-age / 6.0))
                    return dict(location=p, scale=(sz, 1.0, sz), color=(k, k, k, 1.0),
                                rotation_euler=(-math.atan2(dv.z, math.hypot(dv.x, dv.y)), 0.0, _face_cam(p, cam)))

                _key_obj(card, self.frames, xf)
        log(f"contact dust puffs: {made} low camera-facing puffs along the line (volume slices drop dust near the "
            f"ground from the crane)")

    def cavalry_dust(self):
        """Dust plume trailing the north cavalry wedge along clock.CAVALRY (via -> impact, 11 m/s, hits at f625)
        and the impact burst at (-330, 260) from f625, both drifting and leaning +X with the wind."""
        cav = clock.CAVALRY
        via, imp = Vector((*cav["via"], 0.0)), Vector((*cav["impact"], 0.0))
        L = (imp - via).length
        ux, uy = (imp - via).x / L, (imp - via).y / L
        t_imp = tw_at(cav["impact_frame"])
        spd = cav["speed"]
        Wr, U = 2.4, WIND.x
        mat, t, out = _mat("M_FX_CavalryDust")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        # trail: a parcel at height z rose for z/Wr s; trace it back to its source on the ground
        age_z = t.mul(z, 1.0 / Wr)
        xs = t.sub(x, t.mul(age_z, U))
        rx, ry = t.sub(xs, via.x), t.sub(y, via.y)
        s_ = t.add(t.mul(rx, ux), t.mul(ry, uy))                            # along the path
        lat = t.ab(t.sub(t.mul(ry, ux), t.mul(rx, uy)))                     # off the path
        t_pass = t.sub(t_imp, t.div(t.sub(L, s_), spd))
        age = t.sub(t.sub(TW, age_z), t_pass)                               # since the wedge passed
        adv = t.vsub(P, t.xyz(t.mul(TW, U), 0.0, t.mul(TW, 0.8)))
        n1 = t.noise(adv, 0.07, detail=4, rough=0.6, distortion=0.4)
        n2 = t.noise(adv, 0.3, detail=3)
        wid = t.add(16.0, t.mul(age, 1.2))
        on_path = t.mul(t.ss(-6.0, 4.0, s_), t.ss(L + 4.0, L - 2.0, s_))
        trail = t.mul(t.mul(t.ss(t.add(wid, 6.0), t.sub(wid, 6.0), t.add(lat, t.mul(t.sub(n1, 0.5), 10.0))),
                            on_path), t.mul(t.ss(-0.2, 0.6, age), t.add(0.35, t.mul(t.expdecay(age, 7.0), 0.65))))
        trail = t.mul(trail, t.ss(t.add(4.0, t.mul(age, 1.1)), 1.0, t.add(z, t.mul(t.sub(n2, 0.5), 3.0))))
        # impact burst: from f625 at (-330, 260), drifting +X, growing to ~20 m
        ai = t.sub(TW, t_imp)
        cxb = t.add(imp.x, t.mul(t.mx(ai, 0.0), U))
        dxy = t.vlen(t.xyz(t.sub(x, t.add(cxb, t.mul(z, 0.35))), t.sub(y, imp.y), 0.0))
        Rb = t.add(10.0, t.mul(t.m("SQRT", t.mx(ai, 0.0)), 11.0))
        Hb = t.mn(t.add(5.0, t.mul(t.mx(ai, 0.0), 6.0)), 22.0)
        burst = t.mul(t.mul(t.ss(t.add(Rb, 8.0), t.sub(Rb, 6.0), t.add(dxy, t.mul(t.sub(n1, 0.5), 12.0))),
                            t.ss(t.add(Hb, 2.0), t.sub(Hb, 6.0), t.add(z, t.mul(t.sub(n2, 0.5), 6.0)))),
                      t.mul(t.ss(-0.1, 0.25, ai), t.add(0.5, t.mul(t.expdecay(ai, 2.0), 0.8))))
        shape = t.ss(0.27, 0.52, t.add(t.mul(n1, 0.75), t.mul(n2, 0.25)))
        dens = t.mul(t.mul(t.mx(t.mul(trail, 0.7), burst), shape), 0.1)   # integrator r4: 1.5 -> 0.1 (opaque smear at final quality)
        _volume(t, out, dens, "#7E6A55", aniso=0.35)   # r3: darker than the sunlit sand so it reads from the crane
        _no_shadow(_box("FX_CavalryDust", (-600.0, 200.0, 0.0), (-250.0, 440.0, 30.0), self.col, mat))
        log(f"cavalry dust: trail along via {tuple(cav['via'])} -> impact {tuple(cav['impact'])} at {spd} m/s "
            f"(impact f{cav['impact_frame']}), burst from f{cav['impact_frame']}")
        self.note("cavalry dust (volume)")

    def smoulder(self, dens_k=0.02, top=22.0):
        """Thin smoke wisps rising off the cooling burnt path (S05+), drifting +X."""
        A0, K = self._burn_tw()
        mat, t, out = _mat(f"M_FX_Smoulder_{self.sid}")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        adv = t.vsub(P, t.xyz(t.mul(TW, WIND.x), 0.0, t.mul(TW, 1.5)))
        n1 = t.noise(adv, 0.08, detail=4, distortion=0.6)
        n2 = t.noise(t.xyz(t.mul(x, 0.2), t.mul(y, 0.2), 0.0), 1.0, detail=2)
        x0 = t.sub(x, t.mul(z, WIND.x / 1.5))
        inpath = t.mul(t.ss(-352.0, -340.0, x0), t.ss(-4.0, -12.0, x0))
        lat = t.ss(15.0, 9.0, t.ab(y))
        col_ = t.ss(0.58, 0.72, n2)                     # sparse smouldering sources
        hgt = t.ss(top, 0.0, z)
        age = t.sub(TW, t.add(A0, t.mul(x0, K)))
        fade = t.add(0.25, t.mul(t.expdecay(age, 300.0), 0.75))
        dens = t.mul(t.mul(t.mul(t.mul(t.mul(inpath, lat), t.add(0.25, col_)), hgt), t.ss(0.45, 0.7, n1)), fade)
        _volume(t, out, t.mul(dens, dens_k), "#4A4038", aniso=0.4)
        _no_shadow(_box(f"FX_Smoulder", (-360.0, -20.0, 0.0), (20.0, 20.0, top + 4.0), self.col, mat))
        self.note("smoulder")

    # ------------------------------------------------------------------ S06 smoke column + flare
    S06 = dict(xs=-284.0, ys=0.6, f_erupt=10, rise=6.2, lean=0.6)
    S06_FLARE_FALLBACK = (-280.0, 7.0, 5.5)   # on screen, in the column's right (north) lobe, ~130 px from the sun

    def _s06_plume_front(self, f):
        """X of the downwind (+X) front of the S06 plume: the column's smoke drifting with the wind."""
        B = self.S06
        age = max(0.0, (f - (self.shot.f0 + B["f_erupt"])) / FPS)
        return min(-256.0, B["xs"] + 3.0 + WIND.x * 0.85 * age)

    def smoke_s06(self):
        """Smoke column rising behind the running party from local f10. From local f30 it buries the sun: the
        billow plus a dense plume drifting downwind (+X) along the camera-sun line keeps the sun's
        transmittance well below 0.05 even with coarse volume slices. Its shadow on the party is ~85 %."""
        s, B = self.shot, self.S06
        tw0 = tw_at(s.f0 + B["f_erupt"])
        mat, t, out = _mat("M_FX_SmokeS06")
        TW = _tw(mat, t, self.ctx)
        PF = _kval(mat, t, "FX_PlumeX", self.ctx, self._s06_plume_front)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        A = t.mx(t.sub(TW, tw0), 0.0)
        Htop = t.mul(A, B["rise"])
        adv = t.vsub(P, t.xyz(t.mul(TW, WIND.x * 0.5), 0.0, t.mul(TW, 2.5)))
        n1 = t.noise(adv, 0.2, detail=4, rough=0.58, distortion=0.5)
        n2 = t.noise(adv, 0.75, detail=3)
        nb = t.noise(adv, 0.06, detail=2)
        xc = t.add(B["xs"], t.mul(z, B["lean"]))
        ycw = t.add(B["ys"], t.mul(t.mul(t.m("SINE", t.add(t.mul(z, 0.11), 0.6)), 2.2), t.ss(5.0, 16.0, z)))
        rz = t.add(4.4, t.mul(z, 0.1))
        cap = t.mul(t.ex(t.mul(t.sq(t.div(t.sub(z, t.sub(Htop, 3.0)), 3.6)), -1.0)), 4.2)
        r = t.add(t.add(rz, cap), t.mul(t.sub(nb, 0.5), 6.0))
        d = t.vlen(t.xyz(t.sub(x, xc), t.sub(y, ycw), 0.0))
        body = t.ss(t.mul(r, 1.15), t.mul(r, 0.45), t.add(d, t.mul(t.sub(n1, 0.5), t.mul(r, 1.1))))
        capm = t.ss(t.add(Htop, 1.5), t.sub(Htop, 2.5), t.add(z, t.mul(t.sub(n2, 0.5), 4.5)))
        # a lower side plume rolling off to the north
        H2 = t.mul(Htop, 0.55)
        d2 = t.vlen(t.xyz(t.sub(x, t.add(xc, 3.0)), t.sub(y, t.add(B["ys"], 7.5)), t.mul(t.sub(z, t.mul(H2, 0.6)), 0.7)))
        r2 = t.add(t.mul(H2, 0.42), 1.5)
        side = t.ss(t.mul(r2, 1.1), t.mul(r2, 0.4), t.add(d2, t.mul(t.sub(n1, 0.5), 3.5)))
        skirt = t.mul(t.mul(t.ss(10.0, 3.0, t.add(d, t.mul(t.sub(n2, 0.5), 4.0))), t.ss(3.0, 0.4, z)),
                      t.cl(t.div(A, 0.8)))
        # dense downwind plume: the billow's smoke dragged +X by the wind under the column top
        along = t.sub(x, xc)
        pl_w = t.add(3.2, t.mul(t.mx(along, 0.0), 0.12))
        plume = t.mul(t.ss(-2.0, 2.0, along), t.ss(t.add(PF, 1.0), t.sub(PF, 3.0), t.add(x, t.mul(t.sub(n2, 0.5), 3.0))))
        plume = t.mul(plume, t.ss(t.add(pl_w, 2.0), t.sub(pl_w, 1.5), t.add(t.ab(t.sub(y, ycw)), t.mul(t.sub(n1, 0.5), 2.5))))
        plume = t.mul(plume, t.mul(t.ss(0.6, 2.2, z), t.ss(t.sub(Htop, 0.5), t.sub(Htop, 3.5), z)))
        bil = t.mul(t.mx(t.mx(t.mx(t.mul(body, capm), t.mul(side, 0.8)), skirt), t.mul(plume, 0.55)),
                    t.add(0.55, t.mul(n1, 1.0)))
        # low smoke drifting along the burnt path
        low = t.mul(t.mul(t.ex(t.mul(z, -1.0 / 2.0)), t.ss(18.0, 8.0, t.ab(y))), t.ss(0.45, 0.75, n1))
        dens = t.add(t.mul(bil, 2.6), t.mul(low, 0.025))
        # r3: fade to zero inside the box faces (the grown column hit the old box and showed a hard vertical edge)
        boxf = t.mul(t.mul(t.ss(-334.0, -322.0, x), t.ss(38.0, 30.0, y)), t.mul(t.ss(-36.0, -28.0, y), t.ss(54.0, 46.0, z)))
        dens = t.mul(dens, boxf)
        # fake silver lining: thin edges of the billow glow with the sun behind it (no volume self-shadowing here)
        rim = t.mul(t.mul(t.mul(body, t.sub(1.0, body)), capm), 4.0)
        _volume(t, out, dens, "#3E3631", aniso=0.25, em_col="#FFB060",
                em_str=t.mul(t.mul(rim, t.cl(t.div(A, 1.5))), 0.45))
        _no_shadow(_box("FX_SmokeS06", (-336.0, -38.0, 0.0), (-236.0, 40.0, 56.0), self.col, mat))
        # the billow's shadow on the party once it covers the sun: shadow-only caster, 15 % of the sun gets through
        sh, t2, out2 = _mat("M_FX_SmokeShadow")
        COV = _kval(sh, t2, "FX_Cov", self.ctx, lambda f: core.smoothstep(22, 30, f - s.f0))
        TW2 = _tw(sh, t2, self.ctx)
        P2, _, _ = _geo(t2)
        nn = t2.noise(t2.vsub(P2, t2.xyz(t2.mul(TW2, WIND.x), 0.0, 0.0)), 0.15, detail=3)
        _, y2, z2 = t2.sep(P2)
        band = t2.ss(9.5, 5.0, t2.add(t2.ab(t2.sub(y2, B["ys"] + 1.0)), t2.mul(t2.sub(nn, 0.5), 5.0)))
        al = t2.mul(t2.mul(COV, band), t2.ss(0.22, 0.36, t2.add(nn, 0.12)))
        _principled(t2, out2, (0.1, 0.1, 0.1), alpha=t2.mul(t2.cl(al), 0.85))
        caster = _card("FX_SmokeShadowCaster", 46.0, 22.0, self.col)
        caster.data.materials.append(sh)
        for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                     "visible_volume_scatter"):
            if hasattr(caster, attr):
                setattr(caster, attr, False)
        caster.location = (B["xs"] + 4.0, B["ys"], 0.6)
        caster.rotation_euler = (0.0, 0.0, math.pi / 2)
        # the buried sun: a dim red smudge on the camera-sun line, just inside the plume's front
        sm = _glow_card_mat("M_FX_SunSmudge", self.ctx, _lin("#9A3418"), _lin("#4A140A"),
                            lambda f: 0.42 * core.smoothstep(26, 36, f - s.f0), mode="soft")
        sc = _no_shadow(_card("FX_SunSmudge", 1.0, 1.0, self.col, z0=-0.5))
        sc.data.materials.append(sm)

        def smudge(f):
            cam = _cam_loc(s, f)
            ts = Vector(clock.to_sun(clock.m_at(f)))
            xs_ = self._s06_plume_front(f) - 1.5
            D = (cam.x - xs_) / max(1e-3, -ts.x)
            p = cam + ts * D
            k = 2.0 * D * math.tan(math.radians(1.3))
            dv = cam - p
            return dict(location=p, scale=(k, 1.0, k),
                        rotation_euler=(-math.atan2(dv.z, math.hypot(dv.x, dv.y)), 0.0, _face_cam(p, cam)))

        _key_obj(sc, self.frames, smudge)
        core.visible_between(sc, s.f0 + 24, s.f1)
        f30 = s.f0 + 30
        cam = _cam_loc(s, f30)
        x_line = B["xs"] + 3.5
        sun_line = cam.z + (cam.x - x_line) * math.tan(math.radians(clock.e(clock.m_at(f30))))
        top30 = B["rise"] * (tw_at(f30) - tw0)
        log(f"S06 billow at X {B['xs']}: top {B['rise'] * (tw_at(s.f0 + 20) - tw0):.1f} m at f20, {top30:.1f} m at f30 "
            f"(camera's sun line crosses the column at z={sun_line:.1f} m); plume front X "
            f"{self._s06_plume_front(f30):.1f} at f30 -> {self._s06_plume_front(s.f1):.1f} at f{s.f1 - s.f0}; "
            f"charge pauses at m={clock.SMOKE_M[0]} (local f{(s.m0 - clock.SMOKE_M[0]) * 1440:.0f})")
        self.note("S06 smoke column (volume) + 85% shadow + sun smudge")

    def _s06_on_screen(self, p, f, margin=0.06):
        """Does world point p project inside the S06 frame at global f? (camera = cameras.py's party-center
        look-at, recomputed here because fx may not read the camera object)."""
        s = self.shot
        cam = _cam_loc(s, f)
        pts = [clock.party_xy(n, f) for n in clock.PARTY_OFFSETS]
        cx = sum(q[0] for q in pts) / len(pts)
        cy = sum(q[1] for q in pts) / len(pts)
        tgt = Vector((cx, cy, float(clock.ground_z(cx, cy)) + s.extra.get("target_z", 1.2)))
        fw = (tgt - cam).normalized()
        rt = fw.cross(Vector((0, 0, 1))).normalized()
        up = rt.cross(fw)
        dv = Vector(p) - cam
        depth = dv.dot(fw)
        if depth <= 0:
            return False, (None, None)
        tx = 18.0 / s.lens
        ty = tx * 804.0 / 1920.0
        sx, sy = dv.dot(rt) / depth / tx, dv.dot(up) / depth / ty
        return (abs(sx) < 1 - margin and abs(sy) < 1 - margin), (round(sx, 2), round(sy, 2))

    def flare_s06(self):
        """Ine's flare: a cold streak rises from her bow (f778-780, from her release) and bursts at clock.S06_FLARE_FRAME inside the
        smoke column, well right of the buried sun: #F4F1FF core with a hard 4-point glint, a 400 W light of
        radius 1.0 m decaying over 0.8 s that lights the smoke from within."""
        s = self.shot
        f_burst = clock.S06_FLARE_FRAME
        f_shot = f_burst - 3            # motion review: Ine releases on f778 (characters' S06_RELEASE = flare - 3)
        burst = Vector(clock.S06_FLARE)
        ok, scr = self._s06_on_screen(burst, f_burst)
        if not ok:
            log(f"S06 flare: clock.S06_FLARE {tuple(burst)} projects off frame at f{f_burst} (screen {scr}); "
                f"bursting at the on-screen fallback {self.S06_FLARE_FALLBACK} instead (integrator: please move "
                f"clock.S06_FLARE there so Ine's aim matches)")
            burst = Vector(self.S06_FLARE_FALLBACK)
            ok, scr = self._s06_on_screen(burst, f_burst)
        ine0 = clock.party_xy("INE", f_shot)
        src = Vector((ine0[0] - 0.4, ine0[1], 1.45))
        tau = 0.8 * FPS

        def energy(f):
            if f < f_burst:
                return 0.0
            k = f - f_burst
            return 400.0 * core.smoothstep(-0.5, 1.5, k) * math.exp(-k / tau)

        def drift(f):
            return burst + Vector((WIND.x * 0.25, 0.0, -0.4)) * max(0, f - f_burst) / FPS

        ld = _point_light("FX_Flare", self.col, burst, "#F4F1FF", 0.0, 1.0, True)
        ld.data.volume_factor = 14.0      # scatter strongly in the smoke it bursts inside (power stays 400 W)
        clock.key_series(ld.data, "energy", self.f0, self.f1, energy)
        _key_obj(ld, self.frames, lambda f: dict(location=drift(f)))
        f_end = min(self.f1, f_burst + int(4 * tau))
        # core and glint cards face the camera, sit 1 m in front of the burst so the smoke does not swallow them
        # r4: k 0.8 -> 0.55: the core showed 18 px of pure (255,255,255); it now peaks near #F4F1FF itself
        for nm, mode, size, k in (("FX_FlareGlow", "round", 2.4, 0.55), ("FX_FlareGlint", "star", 9.0, 0.55)):
            cm = _glow_card_mat(f"M_{nm}", self.ctx, _lin("#F4F1FF"), _lin("#B8C4FF"),
                                lambda f, k=k: k * energy(f) / 400.0, mode=mode)
            card = _no_shadow(_card(nm, size, size, self.col, z0=-size / 2))
            card.data.materials.append(cm)

            def cxf(f):
                cam = _cam_loc(s, f)
                p = drift(f)
                p = p + (cam - p).normalized() * 1.0
                dv = cam - p
                return dict(location=p, rotation_euler=(-math.atan2(dv.z, math.hypot(dv.x, dv.y)), 0.0,
                                                        _face_cam(p, cam)))

            _key_obj(card, self.frames, cxf)
            core.visible_between(card, f_burst, f_end)
        # the rising streak from Ine's bow
        am = _glow_card_mat("M_FX_FlareTrail", self.ctx, _lin("#F4F1FF"), _lin("#9FB0FF"), lambda f: 2.6,
                            mode="streak")
        L_TRAIL = 6.0
        arrow = _no_shadow(_card("FX_FlareArrow", 0.16, L_TRAIL, self.col, z0=-L_TRAIL))
        arrow.data.materials.append(am)
        dvec = burst - src

        def af(f):
            # motion review: k = 0 at the release (f778, the streak leaves the bow), 1 at the burst; the trail
            # only reaches back as far as the flare has travelled (no streak behind the bow on the release frame)
            k = core.clamp((f - f_shot) / (f_burst - f_shot))
            p = src.lerp(burst, k) + Vector((0, 0, 0.6 * math.sin(math.pi * k)))
            ln = max(0.6, min(L_TRAIL, dvec.length * k))
            return dict(location=p, rotation_euler=_face_axis_euler(dvec, p, _cam_loc(s, f)),
                        scale=(1.0, 1.0, ln / L_TRAIL))

        _key_obj(arrow, self.frames, af)
        core.visible_between(arrow, f_shot, f_burst - 1)
        log(f"S06 flare: streak from Ine's bow {tuple(round(c, 1) for c in src)} f{f_shot}-{f_burst - 1} -> burst "
            f"{tuple(round(c, 1) for c in burst)} at f{f_burst} (screen {scr}), 400 W r 1.0 m, decay 0.8 s, "
            f"#F4F1FF core + 4-point glint")
        self.note("flare")

    # ------------------------------------------------------------------ S07 slam dust
    # Local copies (fx may not read armies): armies' r4 slam lands at G1_FIST_LAND = S07.f0 + G1_SLAM[1] (local 34,
    # global 875) with the ground contact G1_FIST_LAND_XYZ = (-33.74, 2.02, 0.0). Keep in sync with armies.
    S07_FIST_LAND_LF = 34
    S07_FIST_LAND_XY = (-33.74, 2.02)

    # self-lit sunlit ash-and-salt dust (linear): the low sun is behind the S07 camera, so the puff is front-lit and
    # reads lighter and warmer than the dark burnt crust it is thrown off
    SLAM_LIN = (0.8, 0.5, 0.3)

    def slam_dust_s07(self):
        """Motion review (S07): the golem's fist hit the burnt crust without a trace. An ash-and-salt puff now bursts
        where it lands (armies' G1_FIST_LAND): a ring of low puffs rolling out fast along the ground (5-9 m in ~1 s)
        and a few rising from the impact to ~6 m, all growing, drifting +X with the wind and thinning over ~2 s.
        Camera-facing self-lit cards, like the S05 contact puffs (a first volume version smeared into a dark band in
        the froxels near the ground)."""
        s = self.shot
        f_land = s.f0 + self.S07_FIST_LAND_LF
        Lx, Ly = self.S07_FIST_LAND_XY
        t_land = tw_at(f_land)
        rg = _rng("slamdust")
        mat, t, out = _mat("M_FX_SlamPuff", "BLENDED")
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        oi = t.new("ShaderNodeObjectInfo")
        fade = t.sep(oi.outputs["Color"])[0]
        seed = t.mul(oi.outputs["Random"], 53.0)
        F = _frame(mat, t, self.ctx)
        sec = t.mul(F, 1.0 / FPS)
        cx, cy = t.mul(t.sub(u, 0.5), 2.0), t.mul(t.sub(v, 0.5), 2.0)
        r2 = t.add(t.mul(cx, cx), t.mul(cy, cy))
        n = t.noise(t.xyz(t.mul(cx, 1.7), t.sub(t.mul(cy, 1.7), t.mul(sec, 0.25)), seed), 1.0, detail=4, rough=0.6,
                    distortion=0.3)
        a = t.mul(t.ss(1.0, 0.2, t.add(r2, t.mul(t.sub(n, 0.5), 0.9))), t.ss(0.22, 0.6, n))
        a = t.mul(t.mul(a, fade), 0.5)
        col = t.vsc(self.SLAM_LIN, t.add(0.75, t.mul(cy, 0.25)))           # a little brighter on top
        _additive(t, out, col, a, absorb=a)
        U = WIND.x
        specs = []
        n_ring = 11
        for i in range(n_ring):                       # low ring rolling out along the ground
            th = 2 * math.pi * (i + float(rg.uniform(-0.3, 0.3))) / n_ring
            specs.append(dict(th=th, r1=float(rg.uniform(5.0, 9.0)), tau=float(rg.uniform(0.3, 0.5)),
                              s0=float(rg.uniform(1.6, 2.4)), s1=float(rg.uniform(4.0, 5.5)), rise=0.35,
                              dt=float(rg.uniform(0.0, 0.06)), k=1.0))
        for i in range(4):                            # the column thrown up at the impact
            th = float(rg.uniform(0, 2 * math.pi))
            specs.append(dict(th=th, r1=float(rg.uniform(0.5, 2.0)), tau=0.6, s0=2.0, s1=float(rg.uniform(5.5, 7.0)),
                              rise=float(rg.uniform(1.4, 2.2)), dt=float(rg.uniform(0.02, 0.12)), k=0.7))
        for j, sp in enumerate(specs):
            card = _no_shadow(_card(f"FX_SlamPuff_{j:02d}", 1.0, 1.0, self.col, z0=-0.5))
            card.data.materials.append(mat)

            def xf(f, sp=sp):
                age = tw_at(f) - t_land - sp["dt"]
                if age <= 0.0:
                    return dict(location=(Lx, Ly, 0.5), scale=(0.0, 0.0, 0.0), color=(0.0, 0.0, 0.0, 1.0),
                                rotation_euler=(0.0, 0.0, 0.0))
                rr = 1.0 + sp["r1"] * (1.0 - math.exp(-age / sp["tau"]))
                sz = sp["s0"] + (sp["s1"] - sp["s0"]) * (1.0 - math.exp(-age / 0.7))
                p = Vector((Lx + rr * math.cos(sp["th"]) + U * 0.5 * age, Ly + rr * math.sin(sp["th"]),
                            0.42 * sz + sp["rise"] * min(age, 2.5)))
                cam = _cam_loc(s, f)
                dv = cam - p
                k = sp["k"] * core.smoothstep(0.0, 0.1, age) * (0.2 + 0.8 * math.exp(-age / 1.0))
                return dict(location=p, scale=(sz, 1.0, sz), color=(k, k, k, 1.0),
                            rotation_euler=(-math.atan2(dv.z, math.hypot(dv.x, dv.y)), 0.0, _face_cam(p, cam)))

            _key_obj(card, self.frames, xf)
            core.visible_between(card, f_land, s.f1)
        log(f"S07 slam dust: G1's fist lands local f{self.S07_FIST_LAND_LF} (global {f_land}) at "
            f"({Lx:.1f}, {Ly:.1f}) (local copy of armies' G1_FIST_LAND / G1_FIST_LAND_XYZ); {n_ring} ring puffs "
            f"5-9 m out in ~1 s + 4 rising, drift {U * 0.5:.1f} m/s +X")
        self.note("S07 slam dust")

    # ------------------------------------------------------------------ S07 shield beam
    def shield_beam_s07(self):
        s = self.shot
        f_hit = s.f0 + 56
        f_off = s.f0 + 114
        sh = Vector(clock.S07_SHIELD)
        heart = Vector(clock.GOLEM_HEART)
        m = clock.m_at(f_hit)
        sd = Vector(clock.sun_dir(m))
        n_req = ((-sd) + (heart - sh).normalized()).normalized()
        inc = math.degrees((-sd).angle((heart - sh).normalized())) / 2
        log(f"S07 shield normal {tuple(round(c, 3) for c in n_req)} (clock {clock.S07_SHIELD_NORMAL}), "
            f"incidence {inc:.1f} deg (<=60 OK: {inc <= 60})")
        low = Vector((-28.4, -11.0, 0.0))

        def aim(f):
            k = core.smoothstep(f_hit - 9, f_hit, f)
            return low.lerp(heart, k)

        def inten(f):
            if f < f_hit - 9 or f > f_off + 6:
                return 0.0
            on = core.smoothstep(f_hit - 9, f_hit - 7, f)
            off = 1.0 - core.smoothstep(f_off, f_off + 6, f)
            return on * off * (1.0 + 0.5 * math.exp(-max(0, f - f_hit) / 3.0))

        bm = _beam_mat("M_FX_ShieldBeam", self.ctx, GOLD_HALO, GOLD_CORE, lambda f: 0.3 * inten(f),
                       sigma_halo=0.55, sigma_core=0.12, core_k=1.8, end_fade=(0.015, 0.99), dust=0.85,
                       scroll=-20.0, dust_scale=0.5)
        ob = _no_shadow(_cone("FX_ShieldBeam", 0.75, 0.62, self.col))
        ob.data.materials.append(bm)

        def xf(f):
            d = aim(f) - sh
            return dict(location=sh, rotation_euler=_track_euler(d), scale=(1, 1, d.length))

        _key_obj(ob, self.frames, xf)
        core.visible_between(ob, f_hit - 9, f_off + 6)
        # no incident shaft in S07: the sun comes from behind the lens, a shaft would pass beside the camera
        # ground spot while the beam is swept up (f47-56)
        gm = _glow_card_mat("M_FX_ShieldSpot", self.ctx, GOLD_CORE, GOLD_HALO,
                            lambda f: 0.15 * 3.0 * inten(f) * (1.0 - core.smoothstep(f_hit - 5, f_hit - 2, f)),
                            mode="round")       # review r2: x0.4 asked; r3 x0.15 + golden linear so it stays < 250
        gs = _no_shadow(_grid_strip("FX_ShieldSpot", -0.8, 0.8, -0.8, 0.8, 0.8, 0.8, self.col, _flat, lift=0.04))
        gs.data.materials.append(gm)
        gs.location = (low.x, low.y, float(clock.ground_z(low.x, low.y)))
        core.visible_between(gs, f_hit - 9, f_hit - 1)
        # heart: hot glow + light + sparks
        hm = _glow_card_mat("M_FX_HeartHit", self.ctx, GOLD_CORE, GOLD_HALO,
                            lambda f: 0.15 * 2.6 * inten(f) if f >= f_hit - 1 else 0.0, mode="round")   # r3: x0.15
        cam = _cam_loc(s, f_hit)
        hc = _no_shadow(_card("FX_HeartGlow", 5.0, 5.0, self.col, z0=-2.5))
        hc.data.materials.append(hm)
        hc.location = heart + (cam - heart).normalized() * 2.0
        dv = cam - heart
        hc.rotation_euler = (-math.atan2(dv.z, math.hypot(dv.x, dv.y)), 0.0, _face_cam(heart, cam))
        core.visible_between(hc, f_hit - 1, f_off + 6)
        hl = _point_light("FX_HeartLight", self.col, heart + (cam - heart).normalized() * 2.5, "#FFD9A0", 0.0, 1.0, False)
        clock.key_series(hl.data, "energy", self.f0, self.f1, lambda f: 1500.0 * inten(f) if f >= f_hit - 1 else 0.0)
        self._sparks("FX_HeartSparks", heart, f_hit, 40, ("#FFE2A8", "#F2B35B"), speed=11.0, n=110, length=1.3)
        self.note("S07 shield beam")

    # ------------------------------------------------------------------ sparks (radial streak bursts)
    def _sparks(self, name, center, f_start, life_f, colors, speed=10.0, n=60, length=0.8, gravity=6.0, up_bias=0.3,
                thick=0.012):
        rg = _rng(name)
        d = rg.normal(size=(n, 3))
        d[:, 2] = np.abs(d[:, 2]) * 0.6 + up_bias
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        v = d * rg.uniform(0.4, 1.0, (n, 1)) * speed
        cols = np.array([_lin(colors[i % len(colors)]) for i in range(n)], dtype=np.float32)
        fs = f_start + rg.uniform(0, 5, n)
        pts = np.repeat(np.asarray(center, dtype=np.float32)[None], n, 0)
        attrs = dict(fs=fs, life=rg.uniform(life_f * 0.4, life_f, n), vel=v, col=cols, g=np.full(n, gravity),
                     ln=np.full(n, length), th=np.full(n, thick))
        ob = _points_object(name, self.col, pts, attrs)
        mod = core.gn_modifier(ob, self._spark_tree(), "FX_Sparks")
        core.gn_set_input(mod, "Material", self._spark_mat())
        ob.data.materials.append(self._spark_mat())
        _no_shadow(ob)
        return ob

    def _spark_tree(self):
        tree = bpy.data.node_groups.get("FX_SparkGN")
        if tree:
            return tree
        tree, gi, go = core.gn_tree("FX_SparkGN", [("Material", "NodeSocketMaterial")])
        t = T(tree)
        F = t.new("GeometryNodeInputSceneTime").outputs["Frame"]
        fs, life = _gn_attr(t, "fs"), _gn_attr(t, "life")
        age_f = t.sub(F, fs)
        age01 = t.div(age_f, life)
        age = t.mx(t.mul(age_f, 1.0 / FPS), 0.0)
        dead = t.add(t.m("LESS_THAN", age01, 0.0), t.m("GREATER_THAN", age01, 1.0))
        vel = _gn_attr(t, "vel", True)
        g = _gn_attr(t, "g")
        off = t.vadd(t.vsc(vel, age), t.xyz(0.0, 0.0, t.mul(t.mul(t.mul(age, age), g), -0.5)))
        vnow = t.vadd(vel, t.xyz(0.0, 0.0, t.mul(t.mul(age, g), -1.0)))
        pos = t.new("GeometryNodeInputPosition").outputs["Position"]
        dl = t.new("GeometryNodeDeleteGeometry", domain="POINT")
        t.feed(dl.inputs["Geometry"], gi.outputs["Geometry"])
        t.feed(dl.inputs["Selection"], dead)
        gg = _gn_store(t, dl.outputs["Geometry"], "age01", age01)
        sp = t.new("GeometryNodeSetPosition")
        t.feed(sp.inputs["Geometry"], gg)
        t.feed(sp.inputs["Position"], t.vadd(pos, off))
        cyl = t.new("GeometryNodeMeshCylinder")
        cyl.inputs["Vertices"].default_value = 4
        cyl.inputs["Radius"].default_value = 1.0
        cyl.inputs["Depth"].default_value = 1.0
        rot = t.new("FunctionNodeAlignRotationToVector", axis="Z")
        t.feed(rot.inputs["Vector"], vnow)
        ln = t.mul(_gn_attr(t, "ln"), t.sub(1.0, t.mul(age01, 0.7)))
        th = _gn_attr(t, "th")
        iop = t.new("GeometryNodeInstanceOnPoints")
        t.feed(iop.inputs["Points"], sp.outputs["Geometry"])
        t.feed(iop.inputs["Instance"], _gn_setmat(t, cyl.outputs["Mesh"], gi.outputs["Material"]))
        t.feed(iop.inputs["Rotation"], rot.outputs[0])
        t.feed(iop.inputs["Scale"], t.xyz(th, th, ln))
        t.feed(go.inputs["Geometry"], iop.outputs["Instances"])
        return tree

    def _spark_mat(self):
        mat = bpy.data.materials.get("M_FX_Spark")
        if mat:
            return mat
        mat, t, out = _mat("M_FX_Spark", "BLENDED")
        col = t.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="col").outputs["Color"]
        age = t.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="age01").outputs["Fac"]
        _additive(t, out, col, t.mul(t.ss(1.0, 0.3, age), 7.0))
        return mat

    # ------------------------------------------------------------------ S09 fire stream
    # S09 stream timing (local frames). Review r2: the head must reach the King (55, 0) at local f96, when he
    # starts to condense (clock.king_presence), so the stream visibly becomes him. clock.fire_stream_x still
    # ends at local f120; fx keeps its own curve until the integrator moves it (see the build log / report).
    STREAM = dict(head0=24, head1=96, tail0=54, tail1=126, gone=132)

    def _stream_head(self, f):
        S = self.STREAM
        lf = f - self.shot.f0
        x0, x1 = clock.GATE_FIRE[0], clock.KING_ROOT[0]
        if lf <= S["head0"]:
            return x0 + 3.0
        if lf >= S["head1"]:
            return x1
        u = (lf - S["head0"]) / (S["head1"] - S["head0"])
        u = 0.5 * u * u / (0.15 * 0.925) if u < 0.15 else (u - 0.075) / 0.925   # full speed after 0.15 of the way
        return core.lerp(x0, x1, min(1.0, u))

    def _stream_tail(self, f):
        S = self.STREAM
        lf = f - self.shot.f0
        x0, x1 = clock.GATE_FIRE[0], clock.KING_ROOT[0]
        if lf <= S["tail0"]:
            return x0 + 6.0
        return max(x1 + 0.5, core.lerp(x0, x1, (lf - S["tail0"]) / (S["tail1"] - S["tail0"])))

    def fire_stream(self):
        """The gate flame pours across the bridge to the King: a 3-5 m tall rolling violet flame ribbon on the
        deck centreline, white-hot lavender at the head (emission >= 15), tongues fading over ~1 s behind it,
        a dimmer body flowing until the tail leaves the gate. Camera-facing slices every 2 m (the stream comes
        almost straight at the S09 camera), a glowing floor and a moving shadow-casting violet light."""
        s, S = self.shot, self.STREAM
        X_K, X_G = clock.KING_ROOT[0], clock.GATE_FIRE[0]
        speed = (X_G - X_K) / ((S["head1"] - S["head0"]) / FPS)
        head, tail = self._stream_head, self._stream_tail

        def inten(f):
            lf = f - s.f0
            if lf < S["head0"] - 3:
                return 0.0
            return core.smoothstep(S["head0"] - 3, S["head0"] + 3, lf) * (1.0 - core.smoothstep(S["tail1"], S["gone"], lf))

        def headk(f):        # the head pours into the King as he condenses
            return 1.0 - 0.85 * core.smoothstep(S["head1"], S["head1"] + 18, f - s.f0)

        # flames: camera-facing flame cards (the stream comes almost straight at the S09 camera, so stacked
        # slices only averaged into a haze): one tall head flame, a trail of smaller flames spaced 4.5 m behind
        # it fading over ~1 s, and a small white-hot core (emission 15) at the head's base
        # r3: S09 sees the stream almost end-on, so every trail card stacks on the head on screen; the trail is
        # kept dim per card (sum ~ the head) so the pile reads saturated violet, not lavender-white
        # r4: the r3 pile (head 1.7 + 16 trail cards) displayed lavender-white and the light pool clipped the plaza;
        # the head card now sits at the level AgX still shows violet, a few trail cards give it body, and the long
        # body of the stream is a flame ribbon standing on the centreline (below)
        n_trail, gap = 6, 3.0
        for i in range(n_trail + 1):
            d_i = gap * i
            env_i = math.exp(-d_i / (0.9 * speed))
            w_i, h_i = (5.0, 5.6) if i == 0 else (3.8 * (1.0 - 0.03 * i), 5.0 * (1.0 - 0.05 * i))

            def I_i(f, i=i, env_i=env_i):
                return (0.8 * headk(f) if i == 0 else 0.3 * env_i) * inten(f)

            mi = _tall_flame_mat(f"M_FX_StreamFlame_{i:02d}", self.ctx, I_i, rise=4.5)
            card = _no_shadow(_card(f"FX_StreamFlame_{i:02d}", w_i, h_i, self.col, z0=-0.1))
            card.data.materials.append(mi)

            def xf(f, d_i=d_i):
                xx = head(f) + d_i
                on = 1.0 if xx <= tail(f) + 1.0 else 0.0
                p = Vector((xx, 0.0, 0.0))
                return dict(location=p, rotation_euler=(0.0, 0.0, _face_cam(p, _cam_loc(s, f))),
                            scale=(on, on, on))

            _key_obj(card, self.frames, xf)
            core.visible_between(card, s.f0 + S["head0"] - 2, s.f0 + S["gone"])
        cm = _glow_card_mat("M_FX_StreamCore", self.ctx, _lin("#D9C6FF"), _lin("#9C74FF"),
                            lambda f: 15.0 / 4.6 * inten(f) * headk(f), mode="round")
        cc = _no_shadow(_card("FX_StreamCore", 1.3, 1.3, self.col, z0=-0.65))
        cc.data.materials.append(cm)

        def cxf(f):
            p = Vector((head(f) - 0.6, 0.0, 1.0))
            return dict(location=p, rotation_euler=(0.0, 0.0, _face_cam(p, _cam_loc(s, f))))

        _key_obj(cc, self.frames, cxf)
        core.visible_between(cc, s.f0 + S["head0"] - 2, s.f0 + S["gone"])
        self._stream_ribbon(speed, inten, headk)
        # glowing deck under the stream
        gm, tg, og = _mat("M_FX_FireStreamFloor", "BLENDED")
        Hg = _kval(gm, tg, "FX_Head", self.ctx, head)
        TLg = _kval(gm, tg, "FX_Tail", self.ctx, tail)
        Ig = _kval(gm, tg, "FX_I", self.ctx, inten)
        Fg = _frame(gm, tg, self.ctx)
        Pg, _, _ = _geo(tg)
        xg, yg, _ = tg.sep(Pg)
        sxg = tg.sub(xg, Hg)
        ex_g = tg.mul(tg.ss(-2.0, 1.0, sxg), tg.ss(tg.add(TLg, 3.0), tg.sub(TLg, 5.0), xg))
        envg = tg.add(0.25, tg.mul(tg.ex(tg.mul(tg.mx(sxg, 0.0), -1.0 / 40.0)), 0.75))
        wg = tg.add(0.9, tg.mul(tg.expdecay(sxg, 9.0), 0.9))          # r3: a narrow river on the centreline
        ng = tg.noise(tg.xyz(tg.mul(tg.add(xg, tg.mul(Fg, speed / FPS)), 0.3), tg.mul(yg, 0.6), 0.0), 1.0, detail=3)
        eg = tg.mul(tg.mul(tg.mul(tg.mul(ex_g, envg), tg.gauss(tg.div(yg, wg), 0.8)), tg.add(0.4, ng)), tg.mul(Ig, 0.9))
        _additive(tg, og, "#8A5CFF", eg)
        fl_ob = _no_shadow(_grid_strip("FX_FireStreamFloor", X_K - 3.0, X_G + 6.0, -6.0, 6.0, 2.0, 1.0,
                                       self.col, _flat, lift=0.05))
        fl_ob.data.materials.append(gm)
        # the moving violet light (shadow-casting: one of the <= 4). r4: 6e4 W at 4 m turned the paving within ~5 m
        # of the head lavender-white (clipped at f1150); 1e4 W at 5.5 m keeps the pool violet
        lt = _point_light("FX_FireStream", self.col, (X_G, 0, 3.5), "#8A5CFF", 0.0, 2.0, True)
        _key_obj(lt, self.frames, lambda f: dict(location=(head(f) + 1.5, 0.0, 5.5)))
        clock.key_series(lt.data, "energy", self.f0, self.f1,
                         lambda f: 1.0e4 * inten(f) * headk(f) * (0.85 + 0.15 * clock.pulse(f, "gate")))
        fh = s.f0 + S["head1"]
        cx = clock.fire_stream_x(fh)
        log(f"S09 fire stream: head X {X_G:.0f} -> {X_K:.0f} local f{S['head0']}-{S['head1']} ({speed:.1f} m/s, "
            f"at the King when he starts to condense, king_presence f{fh}={clock.king_presence(fh):.2f}), tail leaves "
            f"the gate f{S['tail0']} and arrives f{S['tail1']}; head X at f1120={head(1120):.1f}, f1150={head(1150):.1f}. "
            f"NOTE clock.fire_stream_x(local {S['head1']})={cx if cx is None else round(cx, 1)} (clock still ends at "
            f"local f120)")
        self.note("fire stream")

    def _stream_ribbon(self, speed, inten, headk):
        """The body of the stream: a vertical flame ribbon standing on the deck centreline (Y=0, facing the S09
        camera at -Y) from the head back to the tail. 5.4 m tall at the head, ~2.4 m further back; tongues roll
        with the flow (pattern advected toward the King at the stream speed) and fade over ~1 s (0.9 s x speed)
        behind the head to a dim violet body that runs back to the gate until the tail leaves it. Emission is
        kept at the level AgX still shows violet (not lavender-white): ~1.2 at the head, ~0.35 in the body."""
        s, S = self.shot, self.STREAM
        X_K, X_G = clock.KING_ROOT[0], clock.GATE_FIRE[0]
        mat, t, out = _mat("M_FX_StreamRibbon", "BLENDED")
        F = _frame(mat, t, self.ctx)
        Hd = _kval(mat, t, "FX_Head", self.ctx, self._stream_head)
        Tl = _kval(mat, t, "FX_Tail", self.ctx, self._stream_tail)
        I = _kval(mat, t, "FX_I", self.ctx, lambda f: inten(f))
        HK = _kval(mat, t, "FX_HK", self.ctx, headk)
        P, _, _ = _geo(t)
        x, _, z = t.sep(P)
        sec = t.mul(F, 1.0 / FPS)
        sb = t.sub(x, Hd)                                                     # metres behind the head (>= 0)
        on = t.mul(t.ss(-1.2, 0.6, sb), t.ss(t.add(Tl, 4.0), t.sub(Tl, 3.0), x))
        env = t.add(0.28, t.mul(t.expdecay(sb, 0.9 * speed), 0.72))
        env = t.mul(env, t.add(t.mul(t.sub(1.0, t.expdecay(sb, 6.0)), 1.0), t.mul(t.expdecay(sb, 6.0), HK)))
        Hs = t.add(2.4, t.mul(t.expdecay(sb, 25.0), 3.0))                     # 5.4 m at the head -> 2.4 m
        zn = t.div(z, Hs)
        # rolling tongues: noise advected toward the King with the flow, rising at ~3 m/s
        nv = t.xyz(t.mul(t.add(x, t.mul(sec, speed)), 0.22), t.sub(t.mul(z, 0.55), t.mul(sec, 1.6)), 3.7)
        n = t.noise(nv, 1.0, detail=4, rough=0.55, distortion=0.4, w=t.mul(sec, 0.7))
        th = t.add(0.28, t.mul(zn, 0.5))
        fl = t.mul(t.ss(th, t.add(th, 0.1), t.mul(n, t.sub(1.25, t.mul(zn, 0.3)))), t.ss(0.0, 0.08, z))
        core_ = t.ss(t.add(th, 0.05), t.add(th, 0.22), n)                     # bright tongue cores
        em = t.mul(t.mul(fl, t.add(0.55, t.mul(core_, 0.6))), t.add(1.0, t.mul(t.sub(1.0, t.cl(zn)), 0.5)))
        em = t.mul(t.mul(t.mul(em, env), on), t.mul(I, 1.25))
        col = t.mixc(t.ss(0.15, 0.85, zn), (0.38, 0.03, 1.0), (0.17, 0.0, 0.6))
        _additive(t, out, col, em, absorb=t.mul(t.mul(fl, on), t.mul(t.m("GREATER_THAN", I, 0.001), 0.45)))
        xs = np.arange(X_K - 2.0, X_G + 8.01, 1.0)
        zs = np.array([0.0, 1.5, 3.0, 4.5, 6.0])
        verts = [(float(xx), 0.0, float(zz)) for xx in xs for zz in zs]
        nz = len(zs)
        faces = [(i * nz + j, (i + 1) * nz + j, (i + 1) * nz + j + 1, i * nz + j + 1)
                 for i in range(len(xs) - 1) for j in range(nz - 1)]
        ob = _no_shadow(_mesh("FX_StreamRibbon", verts, faces, self.col))
        ob.data.materials.append(mat)
        core.visible_between(ob, s.f0 + S["head0"] - 2, s.f0 + S["gone"])
        log(f"S09 stream ribbon: Y=0 flame sheet X {X_K - 2:.0f}..{X_G + 8:.0f}, 5.4 m at the head -> 2.4 m, "
            f"fades over 0.9 s ({0.9 * speed:.0f} m) behind the head")

    # ------------------------------------------------------------------ S12 pulse along the fingers
    PULSE_HEAD_H = {"GOR": 1.35}     # Gorvan kneels in S09-S12 (head ~1.35 m, as clock.checks assumes)

    def pulse_s12(self):
        """Violet pulse (#8A5CFF) racing back from the contact (clock.contact_frame(), the hem at X=54) at
        clock.PULSE_SPEED. One front for everyone: it runs down Ria's finger and lights each other finger where
        the front passes its tip, so it reaches each member at clock.pulse_arrival_frame(name). S12 opens one
        frame after the contact, with the pulse already running back. Emission x0.3 of r2 so it stays violet."""
        fc = clock.contact_frame()
        m = clock.m_at(fc)
        tan_e = math.tan(math.radians(clock.e(m)))
        vp = clock.PULSE_SPEED
        X0 = clock.CLOAK_FRONT_X
        made = []
        for name in ("RIA", "GOR", "SIE", "INE"):
            px, py = clock.party_xy(name, fc)
            h = self.PULSE_HEAD_H.get(name, clock.PARTY_HEIGHT[name])
            tip = min(px + h / tan_e, X0)
            strength = 1.0 if name == "RIA" else 0.5
            mat, t, out = _mat(f"M_FX_Pulse_{name}", "BLENDED")
            F = _frame(mat, t, self.ctx)
            P, _, _ = _geo(t)
            x, y, _ = t.sep(P)
            dt = t.mul(t.sub(F, float(fc)), 1.0 / FPS)
            hx = t.sub(X0, t.mul(dt, vp))                         # shared front
            started = t.ss(-0.03, 0.0, dt)
            arrived = t.sub(1.0, t.ss(0.0, 0.5, t.sub(dt, (X0 - px) / vp)))
            on_finger = t.ss(tip + 0.3, tip - 0.3, x)
            d = t.sub(x, hx)
            headg = t.gauss(d, 1.8)                               # r3: a longer head reads at 60-90 m
            wake = t.mul(t.expdecay(d, 6.0), t.m("GREATER_THAN", d, 0.0))
            flash = t.mul(t.expdecay(dt, 0.12), t.mul(started, t.ss(X0 - 3.0, X0 - 0.2, x))) if name == "RIA" else 0.0
            # finger: narrow near the person, a little wider with distance (sun penumbra); kept inside the black
            # finger so the violet adds over black, not over the gold band (gold + violet displayed pink-lavender)
            sig = t.add(0.17, t.mul(t.sub(x, px), 0.003))
            lat = t.ex(t.mul(t.sq(t.div(t.sub(y, py), sig)), -1.0))
            de = t.hex_de(x, y)
            joint = t.ex(t.mul(t.sq(t.div(de, 0.045)), -1.0))
            sp = t.noise(P, 2.2, detail=2)
            body = t.add(t.mul(headg, 3.0), t.mul(wake, 0.9))
            e = t.mul(t.mul(body, started), t.mul(arrived, on_finger))
            if name == "RIA":
                e = t.add(e, t.mul(flash, 1.2))
            # BIBLE 2.5: at the contact the joints inside every black finger flash violet at once (0.15 s), then the
            # pulse races back -- so S12's first frame (one frame after the contact) already shows the reaction
            fall = t.mul(t.mul(t.expdecay(dt, 0.15), started), t.mul(on_finger, t.ss(px + 0.3, px + 1.2, x)))
            e = t.add(e, t.mul(fall, 2.8))
            e = t.mul(t.mul(e, lat), t.add(t.mul(joint, 1.5), t.add(1.2, t.mul(headg, 0.6))))
            # r4 (review r2: x0.3, #8A5CFF): the r3 head displayed lavender (180,165,236) = ~2.5x the linear level at
            # which AgX still shows violet. The head between joints is now ~1.3 linear in (0.35, 0, 1): through the S12
            # grade + AgX that displays ~(150,105,225) = #8A5CFF's hue (tools/gradesim.py chain); #8A5CFF itself
            # (0.25, 0.1, 1) displays bluish-lavender at any level, so the red/green balance is pre-compensated
            e = t.mul(t.mul(e, t.add(0.7, t.mul(sp, 0.6))), strength * 0.24)
            col = t.mixc(t.ss(0.3, 1.0, headg), (0.27, 0.0, 0.8), (0.35, 0.0, 1.0))
            _additive(t, out, col, e)
            ob = _no_shadow(_grid_strip(f"FX_Pulse_{name}", px + 0.15, tip + 0.5, py - 0.9, py + 0.9, 0.25, 0.15,
                                        self.col, _flat, lift=0.035))
            ob.data.materials.append(mat)
            made.append(f"{name} tip {tip:.1f} -> {px:.1f} (arrives f{clock.pulse_arrival_frame(name):.1f})")
            if name == "RIA":
                lt = _point_light("FX_PulseLight", self.col, (X0, py, 0.5), "#8A5CFF", 0.0, 0.4, False)
                _key_obj(lt, self.frames, lambda f, px=px: dict(
                    location=(max(px + 0.4, X0 - vp * max(0.0, (f - fc) / FPS)), py, 0.5)))
                clock.key_series(lt.data, "energy", self.f0, self.f1, lambda f, px=px: 0.0 if (
                    f < fc or (f - fc) / FPS > (X0 - px) / vp + 0.3) else 8.0)
        log(f"S12 pulse from contact f{fc} (m={m:.4f}) at {vp} m/s, #8A5CFF x0.3: " + ", ".join(made))
        self.note("pulse")

    # ------------------------------------------------------------------ drain strip (R4)
    def _drain_w(self):
        return 1.6 if self.sid == "S13" else 1.2

    # grey emission floor (review r2: ~0.15-0.25 scaled to the shot's exposure): 0.2 at 0 EV, x 2^-EV, clamped
    DRAIN_MATCH = 2.4     # x the Lambert estimate of the paving under the scene lights: the world paving reads ~2.4x
                          # brighter than Lambert at the S13 grazing view (gold band linear luminance ~0.16 through
                          # the OCIO chain vs 0.048 Lambert), so the strip lands at the ground's value + the grey glow

    def _drain_em(self):
        s = self.shot
        if s.id == "S15":
            # the sun is down to ~3 % and the strip lies in the King's (now unlit) fire-shadow band: a brighter grey
            # floor keeps it a pale neutral thread between the black band and the violet floor (r4: the top of the
            # review's 0.15-0.25 range)
            return 0.25
        ev = s.exposure if s.exposure is not None else shots.ACTS[s.act]["exposure"]
        return min(0.25, max(0.15, 0.2 * 2.0 ** (-ev)))

    def drain(self):
        """Drained stones on the Y=0 line from the cloak hem west to clock.drain_at(f) (permanent, R4): the same
        paving, its colour drunk. Neutral grey #8C8C8C whose value matches the lit ground around it (Shader to
        RGB of the paving albedo under the scene lights, desaturated), plus a grey glow so it still reads
        inside Ria's black finger; hard 5 cm dark edges, a 0.3 m crawling front line at 2x."""
        fc = clock.contact_frame()
        W = self._drain_w()
        hw = W / 2.0
        mat, t, out = _mat("M_FX_Drain", "BLENDED")
        DX = _kval(mat, t, "FX_Drain", self.ctx, lambda f: clock.drain_at(f) if (clock.drain_at(f) is not None
                                                                                   and f > fc) else 99.0)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        n1 = t.noise(P, 0.9, detail=4)
        n2 = t.noise(P, 6.0, detail=3)
        ay = t.ab(y)
        lat = t.ss(hw + 0.012, hw - 0.004, ay)                  # hard side edges
        front = t.ss(t.sub(DX, 0.03), t.add(DX, 0.03), x)       # hard crawling front
        endc = t.ss(clock.CLOAK_FRONT_X + 0.25, clock.CLOAK_FRONT_X - 0.1, x)
        alpha = t.mul(t.mul(lat, front), endc)
        # lit value of the paving here: the plaza salt-stone (albedo + its grazing sheen) under the scene lights
        # r3: diffuse only -- a Principled lobe picked up the low sun's grazing specular in S13 (camera 0.2 m up,
        # looking into the sun) and the strip clipped to white
        dif = t.new("ShaderNodeBsdfDiffuse")
        t.feed(dif.inputs["Color"], "#B9B2A6")
        s2r = t.new("ShaderNodeShaderToRGB")
        t.feed(s2r.inputs["Shader"], dif.outputs["BSDF"])
        lr, lg, lb = t.sep(s2r.outputs["Color"])
        lum = t.mul(t.add(t.add(t.mul(lr, 0.2126), t.mul(lg, 0.7152)), t.mul(lb, 0.0722)), self.DRAIN_MATCH)
        # stone-to-stone value variation, dark joints from the paving lattice
        de = t.hex_de(x, y)
        joint = t.ss(0.008, 0.022, de)
        stone = t.add(0.88, t.mul(t.add(t.mul(n2, 0.6), t.mul(n1, 0.4)), 0.24))
        E = self._drain_em() * _lin("#8C8C8C")[0]
        val = t.mul(t.add(lum, E), stone)
        val = t.mul(val, t.add(0.55, t.mul(joint, 0.45)))
        dxf = t.sub(x, DX)
        fr_line = t.mul(t.ss(-0.01, 0.02, dxf), t.ss(0.3, 0.26, dxf))   # 0.3 m crawling front line
        val = t.mul(val, t.add(1.0, fr_line))
        edge = t.ss(hw - 0.05, hw - 0.04, ay)                    # 5 cm dark edges both sides
        val = t.mul(val, t.sub(1.0, t.mul(edge, 0.88)))
        em = t.new("ShaderNodeEmission")
        t.feed(em.inputs["Color"], t.xyz(val, val, val))
        t.feed(em.inputs["Strength"], 1.0)
        tr = t.new("ShaderNodeBsdfTransparent")
        mix = t.new("ShaderNodeMixShader")
        t.feed(mix.inputs[0], alpha)
        t.feed(mix.inputs[1], tr.outputs[0])
        t.feed(mix.inputs[2], em.outputs[0])
        t.feed(out.inputs["Surface"], mix.outputs[0])
        x_end = clock.CLOAK_FRONT_X + 0.4
        dx0, dx1 = clock.drain_at(self.f0), clock.drain_at(self.f1)
        x_start = max(-6.5, (dx1 if dx1 is not None else x_end) - 1.0)
        lift = self.lift_for(x_start, x_end, -hw, hw)
        ob = _no_shadow(_grid_strip("FX_Drain", x_start, x_end, -hw - 0.05, hw + 0.05, 0.25, 0.05, self.col, _flat,
                                    lift=lift))
        ob.data.materials.append(mat)
        log(f"drain: contact f{fc}, west end X {'-' if dx0 is None else round(dx0, 2)} -> "
            f"{'-' if dx1 is None else round(dx1, 2)} in {self.sid}, width {W} m, grey emission "
            f"{self._drain_em():.2f}")
        if self.sid not in ("S11", "S16") and dx1 is not None:
            self.drain_motes(dx0 if dx0 is not None else clock.CLOAK_FRONT_X, dx1, hw, lift)
            self.drain_veil(hw, lift)
        self.note("drain")

    def drain_veil(self, hw, lift):
        """The crawling front in profile: a 12 cm curtain of grey ash haze standing on the front line (faces +X, the
        S13 ground-level camera). From 0.2 m up a 0.3 m-deep line on the ground is ~1 px tall; the curtain shows the
        front as a pale neutral seam between the drained grey and the gold it is about to eat."""
        fc = clock.contact_frame()
        H = 0.12
        mat, t, out = _mat("M_FX_DrainVeil", "BLENDED")
        F = _frame(mat, t, self.ctx)
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        P, _, _ = _geo(t)
        sec = t.mul(F, 1.0 / FPS)
        n = t.noise(t.xyz(t.mul(u, 9.0), t.sub(t.mul(v, 2.0), t.mul(sec, 0.8)), t.mul(sec, 0.3)), 1.0, detail=3)
        prof = t.mul(t.pw(t.cl(t.sub(1.0, v)), 1.6), t.ss(0.0, 0.08, v))           # densest just above the stones
        side = t.mul(t.ss(0.0, 0.08, u), t.ss(1.0, 0.92, u))
        a = t.mul(t.mul(prof, side), t.add(0.45, t.mul(n, 0.8)))
        g = _lin("#8C8C8C")
        _additive(t, out, g, t.mul(a, 1.1 * self._drain_em() / 0.2), absorb=t.mul(t.cl(a), 0.55))
        card = _no_shadow(_card("FX_DrainVeil", 2 * hw, H, self.col))
        card.data.materials.append(mat)
        card.rotation_euler = (0.0, 0.0, math.pi / 2)        # card normal -Y -> +X: faces the S13 camera

        def xf(f):
            dx = clock.drain_at(f)
            on = dx is not None and f > fc
            return dict(location=((dx if on else clock.CLOAK_FRONT_X) - 0.03, 0.0, lift), scale=(1.0, 1.0, 1.0)
                        if on else (0.0, 0.0, 0.0))

        _key_obj(card, self.frames, xf)

    def drain_motes(self, d0, d1, hw, lift):
        """Sparse grey ash motes lifting 0.2-0.5 m off the last 6 m of drained stones behind the creeping front,
        so the strip reads in profile from S13's ground-level camera (GN points, Scene Time)."""
        rg = _rng("drainmotes" + self.sid)
        span = min(6.0, clock.CLOAK_FRONT_X - d1)
        if span <= 0.2:
            return
        # r3: sparse (the 180 mm S13 lens turns every mote into a ~20 px bokeh disc) and denser at the head, so it
        # reads as a grey shimmer over the creeping front rather than snow. Each mote keeps its distance `bk`
        # behind the moving front (GN), so the head stays populated through the shot.
        # r4: the r3 motes (7-14 mm, grey 0.05 linear) vanished into the S13 background (ridge / army band ~0.1
        # linear): now 1.2-2.4 cm flakes at the strip's own grey value (~0.2 linear), so each one shows as a neutral
        # grey disc even through the 180 mm defocus (blur ~4.5 px radius at 40 %, flake 3-6 px)
        n = int(max(10, min(90, 4.5 * span * 2 * hw)))
        if self.sid == "S13":
            # integrator r3: through the 180 mm f/2.8 lens the flakes in front of the focus plane bloomed into
            # white 'snow' discs over the silhouettes; the grey strip itself now reads, so keep only a few, low
            n = max(6, n // 6)
        bk = np.minimum(span, 0.05 + rg.exponential(1.6, n))
        ys = rg.uniform(-hw * 0.95, hw * 0.95, n)
        pts = np.stack([d0 + bk, ys, np.full(n, lift)], 1)
        hmax_hi = 0.25 if self.sid == "S13" else 0.5          # S13: stay below the party's knees (no discs on bodies)
        attrs = dict(bk=bk, ph=rg.random(n), cyc=rg.uniform(1.4, 2.8, n), hmax=rg.uniform(0.15, hmax_hi, n),
                     sz=rg.uniform(0.012, 0.024, n), wob=rg.random(n))
        ob = _points_object("FX_DrainMotes", self.col, pts, attrs)
        tree, gi, go = core.gn_tree("FX_DrainMotesGN", [("Material", "NodeSocketMaterial")])
        t = T(tree)
        Fr = t.new("GeometryNodeInputSceneTime").outputs["Frame"]
        sec = t.mul(Fr, 1.0 / FPS)
        k = (d1 - d0) / max(1, self.f1 - self.f0)
        DXg = t.add(d0, t.mul(t.sub(Fr, float(self.f0)), k))      # drain_x is linear in frames inside a shot
        pos = t.new("GeometryNodeInputPosition").outputs["Position"]
        px, py, pz = t.sep(pos)
        behind = _gn_attr(t, "bk")
        base = t.xyz(t.add(DXg, behind), py, pz)
        dead = t.m("GREATER_THAN", t.add(DXg, behind), clock.CLOAK_FRONT_X)
        ph, cyc, hmax, wob = _gn_attr(t, "ph"), _gn_attr(t, "cyc"), _gn_attr(t, "hmax"), _gn_attr(t, "wob")
        u = t.m("FRACT", t.add(ph, t.div(sec, cyc)))
        zz = t.mul(u, hmax)
        sway = t.mul(t.m("SINE", t.add(t.mul(sec, 1.7), t.mul(wob, 6.28))), 0.05)
        off = t.xyz(t.add(t.mul(u, 0.25), sway), t.mul(sway, 0.6), zz)
        fade = t.mul(t.m("SINE", t.mul(u, math.pi)), t.mul(t.ss(6.0, 3.5, behind), t.ss(0.0, 0.15, behind)))
        dl = t.new("GeometryNodeDeleteGeometry", domain="POINT")
        t.feed(dl.inputs["Geometry"], gi.outputs["Geometry"])
        t.feed(dl.inputs["Selection"], dead)
        gg = _gn_store(t, dl.outputs["Geometry"], "mote_a", fade)
        sp = t.new("GeometryNodeSetPosition")
        t.feed(sp.inputs["Geometry"], gg)
        t.feed(sp.inputs["Position"], t.vadd(base, off))
        ico = t.new("GeometryNodeMeshIcoSphere")
        ico.inputs["Radius"].default_value = 1.0
        ico.inputs["Subdivisions"].default_value = 1
        sz = _gn_attr(t, "sz")
        iop = t.new("GeometryNodeInstanceOnPoints")
        t.feed(iop.inputs["Points"], sp.outputs["Geometry"])
        t.feed(iop.inputs["Instance"], _gn_setmat(t, ico.outputs["Mesh"], gi.outputs["Material"]))
        t.feed(iop.inputs["Scale"], t.xyz(sz, sz, sz))
        t.feed(go.inputs["Geometry"], iop.outputs["Instances"])
        mat, tm, om = _mat("M_FX_DrainMote", "BLENDED")
        a = tm.new("ShaderNodeAttribute", attribute_type="INSTANCER", attribute_name="mote_a").outputs["Fac"]
        g = _lin("#8C8C8C")
        _additive(tm, om, g, tm.mul(a, 0.62 * self._drain_em() / 0.2), absorb=tm.mul(a, 0.7))
        mod = core.gn_modifier(ob, tree, "FX_DrainMotes")
        core.gn_set_input(mod, "Material", mat)
        ob.data.materials.append(mat)
        _no_shadow(ob)
        log(f"drain motes: {n} within {span:.1f} m behind the front ({d0:.2f} -> {d1:.2f}, half within "
            f"{float(np.median(bk)):.1f} m), rise 0.2-0.5 m")

    # ------------------------------------------------------------------ S14 relay + scorch
    # Local copies (fx may not read characters): Ria's S14 blade direction (characters.S14_SWORD_DIR) and the guard's
    # distance below the tip (blade 1.0 m, BIBLE §6; characters puts the main grip 1.10 m below the tip).
    S14_SWORD_DIR = (0.0, -0.22, 0.975)
    S14_GUARD_D = 1.0

    def relay_s14(self):
        s = self.shot
        Sh, Ln, Tp = Vector(clock.S14_SHIELD), Vector(clock.S14_LENS), Vector(clock.S14_TIP)
        p0 = Vector((*clock.S14_SCORCH[0], 0.0))
        p1 = Vector((*clock.S14_SCORCH[1], 0.0))
        f_on, f_sc0, f_sc1 = s.f0 + 8, s.f0 + 16, s.f0 + 40
        v0 = clock.v(clock.m_at(s.f0))
        m = clock.m_at(s.f0 + 40)
        sd = Vector(clock.sun_dir(m))
        inc = math.degrees((-sd).angle((Ln - Sh).normalized())) / 2
        n_req = ((-sd) + (Ln - Sh).normalized()).normalized()
        log(f"S14 relay: shield incidence {inc:.1f} deg (BIBLE 26), normal {tuple(round(c, 3) for c in n_req)} "
            f"(clock {clock.S14_SHIELD_NORMAL}); v {v0:.3f} -> {clock.v(clock.m_at(s.f1)):.3f}")

        def vk(f):
            return clock.v(clock.m_at(f)) / v0

        def on(f, a):
            return core.smoothstep(a - 2, a + 3, f)

        # motion review (S14 f1771): the focus used to jump ground -> tip in 4 frames on a straight line through
        # Ria's hands. It now moves in Siel's eased lens swing (clock.S14_LENS_SWING, local 34-52, the same window
        # as characters): up from the scorch line to the guard, then up the blade line from the guard to the tip.
        # Below the guard the focus is in the air (nothing to scatter it), so glow and light sit at ~0.2.
        sw0, sw1 = (s.f0 + clock.S14_LENS_SWING[0], s.f0 + clock.S14_LENS_SWING[1])
        bdir = Vector(self.S14_SWORD_DIR).normalized()
        Gd = Tp - bdir * self.S14_GUARD_D                  # the guard on the blade line
        L_GB = (Tp - Gd).length

        def ground(f):
            if f < f_sc0:
                return p0 + Vector((0, 0, 0.03))
            return p0.lerp(p1, core.clamp((f - f_sc0) / (f_sc1 - f_sc0))) + Vector((0, 0, 0.03))

        def swing(f):
            """(apex, arc length from the ground, arc length of the guard) during the lens swing."""
            g = ground(f)
            l_a = (Gd - g).length
            s_ = core.ease_in_out((f - sw0) / (sw1 - sw0)) * (l_a + L_GB)
            if s_ <= l_a:
                return g.lerp(Gd, s_ / l_a), s_, l_a
            return Gd.lerp(Tp, (s_ - l_a) / L_GB), s_, l_a

        def apex(f):
            if f <= sw0:
                return ground(f)
            return swing(f)[0]

        def focus_level(f):
            """1 on the ground and on the upper blade; ~0.2 while the focus is in the air below the guard."""
            if f <= sw0:
                return 1.0
            _, s_, l_a = swing(f)
            on_ground = core.smoothstep(0.45, 0.0, s_)
            on_blade = core.smoothstep(0.0, 0.85 * L_GB, s_ - l_a)
            return 0.2 + 0.8 * max(on_ground, on_blade)

        H_grip = Tp - bdir * 1.15                            # Ria's sword hand (grip 1.10 m below the tip)
        LT_OFF = Vector((0, -0.3, 0.25))
        d_fin = (Tp + LT_OFF - H_grip).length

        def light_k(f):
            """FocusLight energy factor: focus_level, and never closer to her hand than at the tip in effect
            (inverse square), so the hand never gets more light than it does from the final focus."""
            d = (apex(f) + LT_OFF - H_grip).length
            return focus_level(f) * min(1.0, (d / d_fin) ** 2)

        def reveal(f):      # review r2: glints x0.35 until the white-gold reveal (S14 f1817), then ramp up
            return 0.35 + 0.65 * core.smoothstep(clock.S14_RELAY[1], clock.S14_RELAY[1] + 6, f)

        # shield -> lens: bright at the shield, fading toward the lens so the direction of the light reads
        b1 = _beam_mat("M_FX_RelayShieldLens", self.ctx, GOLD_HALO, GOLD_CORE,
                       lambda f: 0.8 * vk(f) * on(f, f_on), sigma_halo=0.42, sigma_core=0.13, core_k=2.0,
                       end_fade=(0.02, 0.97), dust=0.5, dust_scale=1.5, scroll=-3.0, taper=0.12)
        o1 = _no_shadow(_cone("FX_RelayShieldLens", 0.4, 0.37, self.col))
        o1.data.materials.append(b1)
        d1 = Ln - Sh
        o1.location = Sh
        o1.rotation_euler = _track_euler(d1)
        _key_obj(o1, self.frames, lambda f: dict(scale=(vk(f), vk(f), d1.length)))
        core.visible_between(o1, f_on - 2, s.f1)
        # the first link: a faint sun shaft from frame left (the west) along Y=-3.0 into the shield, scaled with
        # v and broken up by the haze (dust noise drifting with the wind)
        bi = _beam_mat("M_FX_RelayIncident", self.ctx, GOLD_HALO, (1.0, 0.4, 0.05),
                       lambda f: 0.16 * vk(f) * on(f, f_on - 6), sigma_halo=0.5, sigma_core=0.14, core_k=1.5,
                       end_fade=(0.02, 0.985), dust=0.9, dust_scale=0.9, scroll=6.0, taper=1.35)
        oi = _no_shadow(_cone("FX_RelayIncident", 0.6, 0.55, self.col))
        oi.data.materials.append(bi)
        st = Sh - sd * 40.0
        oi.location = st
        oi.rotation_euler = _track_euler(Sh - st)
        _key_obj(oi, self.frames, lambda f: dict(scale=(vk(f), vk(f), (Sh - st).length)))
        core.visible_between(oi, s.f0, s.f1)
        # hot specular bloom on the shield face where the sun strikes it
        cam = self.cam0
        bm_ = _glow_card_mat("M_FX_ShieldBloom", self.ctx, _lin("#FFE2A8"), _lin("#F2B35B"),
                             lambda f: 1.3 * vk(f) * on(f, f_on - 4) * (0.8 + 0.2 * reveal(f)), mode="round")
        sb = _no_shadow(_card("FX_ShieldBloom", 1.8, 1.8, self.col, z0=-0.9))
        sb.data.materials.append(bm_)
        sb.location = Sh + (cam - Sh).normalized() * 0.25
        sb.rotation_euler = (0, 0, _face_cam(Sh, cam))
        core.visible_between(sb, f_on - 6, s.f1)
        b2 = _beam_mat("M_FX_RelayLensCone", self.ctx, (1.0, 0.4, 0.05), GOLD_CORE,
                       lambda f: 1.0 * vk(f) * on(f, f_sc0 - 2), sigma_halo=0.45, sigma_core=0.18, core_k=2.5,
                       end_fade=(0.03, 0.999), dust=0.3, dust_scale=1.5)
        o2 = _no_shadow(_cone("FX_RelayLensCone", 0.42, 0.012, self.col))
        o2.data.materials.append(b2)

        def x2(f):
            a = apex(f)
            d = a - Ln
            return dict(location=Ln, rotation_euler=_track_euler(d), scale=(vk(f), vk(f), d.length))

        _key_obj(o2, self.frames, x2)
        core.visible_between(o2, f_sc0 - 3, s.f1)
        # focus glow at the apex (ground while scorching, then the tip)
        gm = _glow_card_mat("M_FX_FocusGlow", self.ctx, _lin("#FFE2A8"), _lin("#FFD27A"),
                            lambda f: (3.0 if f < clock.S14_RELAY[1] else 4.5) * vk(f) * on(f, f_sc0 - 2) * reveal(f)
                            * focus_level(f), mode="round")
        g = _no_shadow(_card("FX_FocusGlow", 0.9, 0.9, self.col, z0=-0.45))
        g.data.materials.append(gm)
        _key_obj(g, self.frames, lambda f: dict(location=apex(f) + (cam - apex(f)).normalized() * 0.15,
                                                rotation_euler=(0, 0, _face_cam(apex(f), cam))))
        core.visible_between(g, f_sc0 - 2, s.f1)
        lt = _point_light("FX_FocusLight", self.col, (0, 0, 0), "#FFD9A0", 0.0, 0.1, False)
        _key_obj(lt, self.frames, lambda f: dict(location=apex(f) + LT_OFF))
        clock.key_series(lt.data, "energy", self.f0, self.f1, lambda f: 90.0 * vk(f) * on(f, f_sc0) * light_k(f))
        # the 0.1 m light's own mirror image on Ria's armour read as a near-white ellipse at f1771-1772 even at a few W:
        # no specular from it while the focus is in the air or low on the blade (the glow card is the visible focus)
        clock.key_series(lt.data, "specular_factor", self.f0, self.f1, lambda f: (focus_level(f) - 0.2) / 0.8)
        log(f"S14 focus: scorch line f{f_sc0}-{f_sc1}, swing (clock.S14_LENS_SWING) f{sw0}-{sw1}: ground -> guard "
            f"{tuple(round(c, 2) for c in Gd)} -> tip; apex per frame "
            + " ".join(f"{f - s.f0}:{apex(f).z:.2f}/{focus_level(f):.2f}/{light_k(f):.2f}" for f in range(sw0, sw1 + 1, 2)))
        # lens glint where the shield light enters the ring lens
        lm = _glow_card_mat("M_FX_LensGlint", self.ctx, _lin("#FFE2A8"), _lin("#F2B35B"),
                            lambda f: 2.2 * vk(f) * on(f, f_on) * reveal(f), mode="round")
        lg = _no_shadow(_card("FX_LensGlint", 1.4, 1.4, self.col, z0=-0.7))
        lg.data.materials.append(lm)
        lg.location = Ln + (cam - Ln).normalized() * 0.2
        lg.rotation_euler = (0, 0, _face_cam(Ln, cam))
        core.visible_between(lg, f_on - 2, s.f1)
        self.note("relay")

    def scorch_smoke(self):
        """Thin smoke streaming +X off the scorch line (small volume, S14 vol_end 150)."""
        ev = clock.build_events()["scorch_s14"]
        p0, p1 = clock.S14_SCORCH
        fa, fb = ev["frame"], ev["end"]
        twa, twb = tw_at(fa), tw_at(fb)
        mat, t, out = _mat("M_FX_ScorchSmoke")
        TW = _tw(mat, t, self.ctx)
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        W, U = 0.9, WIND.x
        tau = t.mul(z, 1.0 / W)
        xq = t.sub(x, t.mul(tau, U))
        # parameter along the scorch segment of the source point (project (xq, y) onto p0->p1)
        dxs, dys = p1[0] - p0[0], p1[1] - p0[1]
        L2 = dxs * dxs + dys * dys
        u = t.cl(t.div(t.add(t.mul(t.sub(xq, p0[0]), dxs), t.mul(t.sub(y, p0[1]), dys)), L2))
        cx = t.add(p0[0], t.mul(u, dxs))
        cy = t.add(p0[1], t.mul(u, dys))
        dist = t.vlen(t.xyz(t.sub(xq, cx), t.sub(y, cy), 0.0))
        tb = t.add(twa, t.mul(u, twb - twa))
        sa = t.sub(t.sub(TW, tau), tb)
        E = t.mul(t.ss(0.0, 0.2, sa), t.add(0.2, t.mul(t.expdecay(sa, 3.0), 0.8)))
        n1 = t.noise(t.vsub(P, t.xyz(t.mul(TW, U), 0.0, t.mul(TW, W))), 1.4, detail=4, distortion=0.4)
        wid = t.add(0.12, t.mul(z, 0.35))
        dens = t.mul(t.mul(t.mul(E, t.ss(wid, t.mul(wid, 0.2), dist)), t.ss(0.4, 0.68, n1)), 2.2)
        _volume(t, out, dens, "#8A8078", aniso=0.4)
        _no_shadow(_box("FX_ScorchSmoke", (-0.5, -4.6, 0.0), (14.0, -0.6, 3.5), self.col, mat))
        self.note("scorch smoke")

    def scorch(self):
        p0 = Vector((*clock.S14_SCORCH[0], 0.0))
        p1 = Vector((*clock.S14_SCORCH[1], 0.0))
        ev = clock.build_events()["scorch_s14"]
        twa, twb = tw_at(ev["frame"]), tw_at(ev["end"])
        mat, t, out = _mat("M_FX_Scorch", "BLENDED")
        TW = _tw(mat, t, self.ctx)
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        P, _, _ = _geo(t)
        tb = t.add(twa, t.mul(u, twb - twa))
        age = t.sub(TW, tb)
        n1 = t.noise(P, 6.0, detail=4)
        n2 = t.noise(P, 22.0, detail=3)
        lat = t.ss(0.5, 0.15, t.add(t.ab(t.sub(v, 0.5)), t.mul(t.sub(n1, 0.5), 0.25)))
        core_ = t.ss(0.3, 0.05, t.add(t.ab(t.sub(v, 0.5)), t.mul(t.sub(n2, 0.5), 0.1)))
        rev = t.ss(-0.05, 0.02, age)
        ends = t.mul(t.ss(0.0, 0.04, u), t.ss(1.0, 0.96, u))
        alpha = t.mul(t.mul(lat, rev), ends)
        col = t.mixc(n1, "#120F10", "#3A2A20")
        col = t.mixc(t.mul(t.sub(1.0, core_), t.sub(1.0, lat)), col, "#6B5642")
        heat = t.expdecay(age, 0.35)
        if self.sid == "S14":
            # motion review: the focus leaves the ground in the lens swing (local 34 on, u 0.75) and is ~0.4 m up
            # by local 38 (u 0.92): the last stretch of the line stops burning white-hot as the focus lifts off it
            heat = t.mul(heat, t.sub(1.0, t.mul(t.ss(0.75, 0.92, u), 0.85)))
        hot = t.vsc(_lin("#FFB45A"), t.mul(t.mul(heat, 7.0), core_))
        ember = t.vsc(_lin("#C8501F"), t.mul(t.mul(t.expdecay(age, 8.0), 0.9), t.mul(core_, t.ss(0.4, 0.7, n1))))
        ember2 = t.vsc(_lin("#8A2A10"), t.mul(t.mul(t.expdecay(age, 60.0), 0.15), t.mul(core_, t.ss(0.55, 0.7, n2))))
        _principled(t, out, col, rough=0.9, alpha=alpha, em_col=t.vadd(t.vadd(hot, ember), ember2), em_str=1.0,
                    spec=0.3)
        d = (p1 - p0).normalized()
        side = Vector((-d.y, d.x, 0))
        verts, uvs, faces = [], [], []
        nseg = 24
        lift = self.lift_for(min(p0.x, p1.x), max(p0.x, p1.x), min(p0.y, p1.y), max(p0.y, p1.y))
        for i in range(nseg + 1):
            k = i / nseg
            c = p0.lerp(p1, k)
            w = 0.2 + 0.05 * math.sin(k * 9.0)
            for j, sv in enumerate((-1, 1)):
                pp = c + side * (sv * w)
                verts.append((pp.x, pp.y, lift))
                uvs.append((k, j))
        for i in range(nseg):
            a = 2 * i
            faces.append((a, a + 2, a + 3, a + 1))
        ob = _no_shadow(_mesh("FX_Scorch", verts, faces, self.col))
        _uv_from_xy(ob.data, uvs)
        ob.data.materials.append(mat)
        self.note("scorch")

    # ------------------------------------------------------------------ S15
    def arrow_s15(self):
        A = clock.S15_ARROW
        p0, p1 = Vector(A["start"]), Vector(A["hit"])
        fa, fb = A["f_shoot"], A["f_cut"]

        def pos(f):
            k = core.clamp((f - fa) / (fb - fa))
            return p0.lerp(p1, k) + Vector((0, 0, 1.4 * math.sin(math.pi * k)))

        def xf(f):
            p = pos(f)
            d = pos(f + 0.5) - pos(f - 0.5)
            if d.length < 1e-6:
                d = p1 - p0
            return dict(location=p, rotation_euler=_track_euler(d))

        bm = bmesh.new()
        core.bm_cyl(bm, (0, 0, -0.38), 0.008, 0.76, segs=6)
        core.bm_cone(bm, (0, 0, 0.06), 0.03, 0.14, segs=4)
        me = bpy.data.meshes.new("FX_Arrow")
        bm.to_mesh(me)
        bm.free()
        ar = core.new_object("FX_Arrow", me, self.col)
        ar.data.materials.append(core.material("M_FX_ArrowShaft", "#5C4632", rough=0.6))
        _key_obj(ar, self.frames, xf)
        core.visible_between(ar, fa, fb)
        tm = _glow_card_mat("M_FX_ArrowTrail", self.ctx, _lin("#F4F1FF"), _lin("#C9D2FF"), lambda f: 2.5, mode="streak")
        for i, rz in enumerate((0.0, math.pi / 2)):
            tr = _no_shadow(_card(f"FX_ArrowTrail_{i}", 0.1, 4.0, self.col, z0=-4.0))
            tr.data.materials.append(tm)
            tr.parent = ar
            tr.matrix_parent_inverse = Matrix.Identity(4)
            tr.rotation_euler = (0.0, 0.0, rz)
            core.visible_between(tr, fa, fb)
        self._sparks("FX_ChainCut", p1, fb, 26, ("#9B6BFF", "#FFD27A", "#E6D6FF"), speed=8.0, n=70, length=0.45)
        self.note("arrow")

    LUNGE_Y = 0.35      # characters' S15 report: Ria lunges +0.35 m in y at local f42-48 (not in clock yet)

    def _ria_y(self, f):
        """Ria's lateral position in S15: clock.ria_xy plus the clash lunge (local f42-48)."""
        f0 = clock.shot_of(f).f0
        return clock.ria_xy(f)[1] + self.LUNGE_Y * core.smoothstep(f0 + 42, f0 + 48, f)

    def dash_ribbon_s15(self):
        """The light ribbon the charged blade leaves in the air along the dash (fades in 0.3 s). The dash
        afterimages themselves are characters' PTY_RIA_Ghost_* (copies of Ria's mesh)."""
        a, b = clock.S15_DASH
        rm, t, out = _mat("M_FX_DashRibbon", "BLENDED")
        F = _frame(rm, t, self.ctx)
        RX = _kval(rm, t, "FX_RX", self.ctx, lambda f: clock.ria_dash_x(f))
        P, _, _ = _geo(t)
        x, y, z = t.sep(P)
        tc = t.new("ShaderNodeTexCoord")
        _, v, _ = t.sep(tc.outputs["UV"])
        behind = t.sub(RX, x)
        age = t.div(behind, 50.0)
        e = t.mul(t.mul(t.expdecay(age, 0.12), t.ss(-0.3, 0.2, behind)), t.ss(0.0, 0.25, t.mul(v, t.sub(1.0, v))))
        nn = t.noise(t.xyz(t.mul(t.sub(x, t.mul(F, 1.0)), 0.8), t.mul(z, 3.0), 0.0), 1.0, detail=3)
        _additive(t, out, t.mixc(v, "#F2B35B", "#FFD27A"), t.mul(t.mul(e, t.ss(0.35, 0.75, nn)), 1.1))
        verts, faces, uvs = [], [], []
        xs = np.linspace(0.0, clock.S15_DASH_END_X, 80)
        for i, xx in enumerate(xs):
            fx = next((f for f in range(a, b + 1) if clock.ria_dash_x(f) >= xx), b)
            yy = self._ria_y(fx)
            verts += [(xx, yy, 0.7), (xx, yy, 1.25)]
            uvs += [(i / 79, 0.0), (i / 79, 1.0)]
        for i in range(79):
            faces.append((2 * i, 2 * i + 2, 2 * i + 3, 2 * i + 1))
        rb = _no_shadow(_mesh("FX_DashRibbon", verts, faces, self.col))
        _uv_from_xy(rb.data, uvs)
        rb.data.materials.append(rm)
        core.visible_between(rb, a, b + 10)
        self.note("dash ribbon")

    def footprints(self):
        """Golden sun-step footprints along the dash (permanent, R4); y follows Ria (clock.ria_xy + lunge)."""
        ev = clock.build_events()["footprints_s15"]
        a, b = clock.S15_DASH
        xs = np.arange(ev["spacing"], ev["x1"] + 1e-6, ev["spacing"])
        verts, faces, uvs, fr = [], [], [], []
        lift = self.lift_for(0.0, ev["x1"], -0.5, 0.9)
        ys = []
        for i, x in enumerate(xs):
            fstep = next((f for f in range(a, b + 2) if clock.ria_dash_x(f) >= x), b)
            y = self._ria_y(fstep) + (0.13 if i % 2 else -0.13)
            ys.append(y)
            L, W = 0.62, 0.36
            j = len(verts)
            verts += [(x - L / 2, y - W / 2, lift), (x + L / 2, y - W / 2, lift),
                      (x + L / 2, y + W / 2, lift), (x - L / 2, y + W / 2, lift)]
            uvs += [(0, 0), (1, 0), (1, 1), (0, 1)]
            faces.append((j, j + 1, j + 2, j + 3))
            fr += [tw_at(fstep)] * 4
        ob = _no_shadow(_mesh("FX_Footprints", verts, faces, self.col))
        _uv_from_xy(ob.data, uvs)
        at = ob.data.attributes.new("twstep", "FLOAT", "POINT")
        at.data.foreach_set("value", np.asarray(fr, dtype=np.float32))
        mat, t, out = _mat("M_FX_Footprint", "BLENDED")
        TW = _tw(mat, t, self.ctx)
        tws = t.new("ShaderNodeAttribute", attribute_type="GEOMETRY", attribute_name="twstep").outputs["Fac"]
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        P, _, _ = _geo(t)
        cu = t.mul(t.sub(u, 0.5), 2.0)
        cv = t.mul(t.sub(v, 0.5), 2.0)
        heel = t.add(t.pw(t.div(t.add(cu, 0.5), 0.34), 2.0), t.pw(t.div(cv, 0.5), 2.0))
        ball = t.add(t.pw(t.div(t.sub(cu, 0.22), 0.5), 2.0), t.pw(t.div(cv, 0.7), 2.0))
        sole = t.mx(t.ss(1.0, 0.6, heel), t.ss(1.0, 0.6, ball))
        n = t.noise(P, 9.0, detail=3)
        halo = t.ss(1.0, 0.0, t.add(t.add(t.mul(cu, cu), t.mul(cv, cv)), t.mul(t.sub(n, 0.5), 0.4)))
        age = t.sub(TW, tws)
        rev = t.ss(-0.03, 0.02, age)
        alpha = t.mul(t.cl(t.add(t.mul(halo, 0.6), sole)), rev)
        col = t.mixc(sole, "#2A1E14", "#7A5A22")
        glow = t.add(t.mul(t.expdecay(age, 0.5), 10.0), t.add(t.mul(t.expdecay(age, 20.0), 0.8), 0.25))
        em = t.vsc(_lin("#FFD27A"), t.mul(t.mul(t.mul(sole, glow), rev), t.add(0.6, t.mul(n, 0.6))))
        _principled(t, out, col, rough=0.6, metal=0.3, alpha=alpha, em_col=em, em_str=1.0, spec=0.5)
        ob.data.materials.append(mat)
        log(f"footprints: {len(xs)} steps x {xs[0]:.1f}..{xs[-1]:.1f}, y {min(ys):+.2f}..{max(ys):+.2f} "
            f"(clock.ria_xy + lunge {self.LUNGE_Y} m at local f42-48)")
        self.note(f"footprints x{len(xs)}")

    def clash_s15(self):
        fcl = clock.S15_STRIKE
        C = Vector(clock.S15_CLASH)
        cam = _cam_loc(self.shot, fcl)
        face = _face_cam(C, cam)
        for nm, colh, colc, r, a0, a1, tilt, sgn in (("Gold", "#FFD27A", "#FFE2A8", 1.9, -1.2, 1.35, 0.35, 1),
                                                     ("Violet", "#9B6BFF", "#E6D6FF", 1.6, 1.9, 4.3, -0.25, -1)):
            verts, faces, uvs = [], [], []
            nseg = 28
            for i in range(nseg + 1):
                k = i / nseg
                ang = a0 + (a1 - a0) * k
                w = 0.32 * math.sin(math.pi * k) ** 0.8
                for j, rr in enumerate((r - w, r + w * 0.4)):
                    verts.append((rr * math.cos(ang), 0.0, rr * math.sin(ang)))
                    uvs.append((k, j))
            for i in range(nseg):
                q = 2 * i
                faces.append((q, q + 2, q + 3, q + 1))
            ob = _no_shadow(_mesh(f"FX_ClashArc_{nm}", verts, faces, self.col))
            _uv_from_xy(ob.data, uvs)
            mat, t, out = _mat(f"M_FX_ClashArc_{nm}", "BLENDED")

            def inten(f):
                if f < fcl - 3 or f > fcl + 9:
                    return 0.0
                return core.smoothstep(fcl - 3, fcl, f) * (1 - core.smoothstep(fcl + 3, fcl + 9, f)) * 12.0

            I = _kval(mat, t, "FX_I", self.ctx, inten)
            tc = t.new("ShaderNodeTexCoord")
            u, v, _ = t.sep(tc.outputs["UV"])
            edge = t.ss(0.0, 1.0, v)
            tip = t.mul(t.ss(0.0, 0.2, u), t.ss(1.0, 0.75, u))
            col = t.mixc(edge, colh, colc)
            _additive(t, out, col, t.mul(t.mul(t.add(t.mul(edge, 2.0), 0.4), tip), I))
            ob.data.materials.append(mat)
            ob.location = C
            _key_obj(ob, self.frames, lambda f, sgn=sgn, tilt=tilt: dict(
                rotation_euler=(tilt, 0.0, face + sgn * 0.25 * core.smoothstep(fcl - 3, fcl + 9, f)),
                scale=(1.0 + 0.9 * core.smoothstep(fcl - 1, fcl + 9, f),) * 3))
        # flash core: the one place besides the charged blade where white-gold #FFF3D6 is allowed (S15 flash)
        fm = _glow_card_mat("M_FX_FlashCore", self.ctx, _lin("#FFF3D6"), _lin("#FFD27A"),
                            lambda f: 0.0 if (f < fcl or f > fcl + 8) else 25.0 * (1 - core.smoothstep(fcl + 1, fcl + 8, f)),
                            mode="round")
        fc = _no_shadow(_card("FX_FlashCore", 7.0, 7.0, self.col, z0=-3.5))
        fc.data.materials.append(fm)
        fc.location = C + (cam - C).normalized() * 0.6
        fc.rotation_euler = (0, 0, face)
        core.visible_between(fc, fcl, fcl + 8)
        fl = _point_light("FX_FlashLight", self.col, C + Vector((0, -0.6, 0.2)), "#FFF3D6", 0.0, 0.5, False)
        clock.key_series(fl.data, "energy", self.f0, self.f1,
                         lambda f: 0.0 if f < fcl else 3.0e4 * math.exp(-(f - fcl) / 2.5))
        self._sparks("FX_ClashSparksGold", C, fcl, 30, ("#FFD27A", "#FFE2A8"), speed=16.0, n=120, length=1.1, up_bias=0.1)
        self._sparks("FX_ClashSparksViolet", C, fcl, 30, ("#9B6BFF", "#E6D6FF"), speed=13.0, n=80, length=0.9,
                     up_bias=0.1)
        self.note("clash")

    def dust_ring_s15(self):
        fcl = clock.S15_STRIKE
        C = Vector(clock.S15_CLASH)
        segs = 128
        verts, faces, uvs = [], [], []
        prof = [(1.0, 0.0), (0.995, 0.35), (0.97, 0.7), (0.93, 1.0)]
        for k in range(segs + 1):
            a = 2 * math.pi * k / segs
            for (r, z) in prof:
                verts.append((r * math.cos(a), r * math.sin(a), z))
                uvs.append((k / segs, z))
        npf = len(prof)
        for k in range(segs):
            for j in range(npf - 1):
                i0 = k * npf + j
                faces.append((i0, i0 + npf, i0 + npf + 1, i0 + 1))
        ob = _no_shadow(_mesh("FX_DustRing", verts, faces, self.col, smooth=True))
        _uv_from_xy(ob.data, uvs)
        mat, t, out = _mat("M_FX_DustRing", "BLENDED")

        def fade(f):
            if f < fcl:
                return 0.0
            k = (f - fcl) / 22.0
            return max(0.0, 1.0 - k) ** 1.5

        A_ = _kval(mat, t, "FX_A", self.ctx, fade)
        tc = t.new("ShaderNodeTexCoord")
        u, v, _ = t.sep(tc.outputs["UV"])
        P, N, V = _geo(t)
        n = t.noise(t.xyz(t.mul(u, 70.0), t.mul(v, 2.0), 0.0), 1.0, detail=5, rough=0.6)
        top = t.ss(1.0, 0.15, t.add(v, t.mul(t.sub(n, 0.5), 0.7)))
        facing = t.ab(t.dot(N, V))
        a = t.cl(t.mul(t.mul(t.mul(top, t.ss(0.3, 0.62, n)), t.add(0.35, t.mul(t.sub(1.0, facing), 0.9))), A_))
        _principled(t, out, t.vsc(_lin("#9A8A7A"), t.add(0.7, t.mul(n, 0.5))), rough=1.0, alpha=a, spec=0.0)
        ob.data.materials.append(mat)

        def xf(f):
            dt = max(0.0, (f - fcl) / FPS)
            R = 0.5 + 120.0 * dt
            h = 0.5 + 0.035 * R
            return dict(location=(C.x, C.y, 0.0), scale=(R, R, h))

        _key_obj(ob, self.frames, xf)
        core.visible_between(ob, fcl, min(self.f1, fcl + 24))
        self.note("dust ring 120 m/s")

    # ------------------------------------------------------------------ debug helpers (tests only)
    def debug(self):
        if "proxies" in DEBUG:
            grey = core.material("M_FX_DebugProxy", "#7A7A7A", rough=0.7)
            f = self.shot.mid
            if self.sid in ("S06", "S09", "S10", "S11", "S12", "S13", "S14", "S15"):
                for name, h in clock.PARTY_HEIGHT.items():
                    x, y = clock.party_xy(name, f)
                    bm = bmesh.new()
                    core.bm_cyl(bm, (x, y, h / 2), 0.22, h, segs=12)
                    core.bmesh_object(f"FX_DBG_{name}", bm, self.col, grey)
            if self.sid in ("S12", "S13", "S14", "S15"):
                bm = bmesh.new()
                core.bm_cyl(bm, (55.5, 0, 3.6), 1.4, 7.2, segs=16)
                core.bmesh_object("FX_DBG_King", bm, self.col, grey)
            if self.sid == "S07":
                bm = bmesh.new()
                core.bm_sphere(bm, clock.GOLEM_HEART, 1.5)
                core.bm_cyl(bm, (clock.S07_SHIELD[0], clock.S07_SHIELD[1], 0.65), 0.3, 1.3, segs=10)
                core.bmesh_object("FX_DBG_Golem", bm, self.col, grey)
        if "fire" in DEBUG and self.sid in ("S10", "S11", "S12", "S13", "S14"):
            _point_light("FX_DBG_GateFire", self.col, clock.GATE_FIRE, "#8A5CFF", 1.13e6, 1.2, True)
        if "sun" in DEBUG:
            f = self.shot.f0
            cam = self.cam0
            ts = Vector(clock.to_sun(clock.m_at(f)))
            dist = 250.0
            p = cam + ts * dist
            r = dist * math.tan(math.radians(clock.SUN_R))
            bm = bmesh.new()
            bmesh.ops.create_circle(bm, cap_ends=True, segments=32, radius=r,
                                    matrix=Matrix.Translation(p) @ ts.to_track_quat("Z", "Y").to_matrix().to_4x4())
            core.bmesh_object("FX_DBG_SunDisc", bm, self.col, core.emission_material("M_FX_DebugSun", "#FFD8A0", 60.0))


# ====================================================================== entry point
def build(ctx):
    t0 = time.time()
    fx = FX(ctx)
    sid = ctx.shot_id
    f1 = ctx.shot.f1
    ev = clock.build_events()
    if sid in ("S01", "S03", "S04", "S16"):
        fx.dishes()
    if sid == "S01":
        fx.crows()
    if sid == "S02":
        fx.march_dust()
    if sid == "S04":
        fx.beams_s04()
        fx.smoke_s04()
    if f1 >= ev["burnt_path"]["frame"]:
        fx.burnt_path()
    if sid == "S05":
        fx.smoulder(0.09, 26.0)
        fx.contact_dust()
        fx.cavalry_dust()
    if sid == "S06":
        fx.smoke_s06()
        fx.flare_s06()
    if sid == "S07":
        fx.shield_beam_s07()
        fx.slam_dust_s07()
    if sid == "S08":
        fx.smoulder(0.012, 12.0)
    if sid == "S09":
        fx.fire_stream()
    if sid == "S12":
        fx.pulse_s12()
    if f1 >= ev["drain"]["frame"]:
        fx.drain()
    if sid == "S14":
        fx.relay_s14()
        fx.scorch_smoke()
    if f1 >= ev["scorch_s14"]["frame"]:
        fx.scorch()
    if sid == "S15":
        fx.arrow_s15()
        fx.dash_ribbon_s15()
        fx.clash_s15()
        fx.dust_ring_s15()
    if f1 >= ev["footprints_s15"]["frame"]:
        fx.footprints()
    if DEBUG:
        fx.debug()
        for tok in DEBUG:                       # FX_DEBUG=hide:FX_Beam+FX_Spot -> hide those prefixes (tests only)
            if tok.startswith("hide:"):
                pre = tuple(tok[5:].split("+"))
                for ob in fx.col.all_objects:
                    if ob.name.startswith(pre):
                        ob.hide_render = True
    log(f"{sid}: {', '.join(fx.made) or 'nothing in view'} ({time.time() - t0:.1f}s, version {VERSION})")

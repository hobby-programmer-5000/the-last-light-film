"""film/render.py — per-shot render settings, colour management and the compositor (BIBLE §9).

Owned by the integrator. Module builders do not touch scene.render / scene.eevee /
view_settings / the compositor; they may leave look hints in ctx.reg["look"]:
    {"fog": "#rrggbb", "mist_max": 0.0..1.0, "k": float}   (world.py)

Compositor: render layer -> AOV-masked distance haze (HAZE per-shot cap / tint) -> glare -> lens dispersion ->
vignette -> per-shot ASC-CDL grade (GRADE) -> S10-S12 gold-band hue lift (HUE_LIFT) -> S16 sunlit-cap lift (CAP_LIFT)
-> S15 flash tint.
finish() also keys per-shot exposure (S06, S15, S16), light-links the mesa off the gate key with a mesa-only
fill (MESA_FILL) and the party off DK_HeadFire in S13. Tools: tools/histo.py (luma percentiles),
tools/gradesim.py (re-grade a still offline through the same OCIO chain), tools/camproj.py (framing checks).
"""
from __future__ import annotations

import math
import os

import bpy

import core
import shots

CONFRONT = {"S09", "S10", "S11", "S12", "S13", "S14", "S15"}
# r4 (I5): draft stills of these shots also get the final shadow resolution / steps. At draft settings (scale 0.5,
# 6 steps) the 0.2 m head shadow at the tip of Ria's finger faded ~1.5 m short of the King's hem at the S11 contact
# frame (f1512), while the final-quality render shows the finger reaching the hem; review stills must show the touch.
FINGER_SHOTS = {"S10", "S11", "S12"}

COMP = dict(
    glare_type="Fog Glow",
    glare_threshold=1.0,
    glare_strength=0.6,
    glare_size=0.7,
    lens_dispersion=0.004,
    vignette=0.25,
    mist_max=0.85,
    haze_max=0.92,      # cap for the compositor haze on castle / armies / party / King
)

# Per-shot compositor haze overrides. "max" caps the haze factor; "tint" multiplies the fog colour (linear RGB)
# used for the haze on haze-masked materials only (sky and terrain keep their own aerial perspective).
# r3 (I3): at 4.4 km the S01 castle hazed to 80-90 % of a fog colour brighter than the sky and read as a milky
# ghost; a lower cap and a darker, cooler tint keep the atmosphere but leave a dusk silhouette with violet seams.
HAZE = {
    "S01": dict(max=0.6, tint=(0.2, 0.22, 0.34)),
    "S16": dict(max=0.75, tint=(0.8, 0.8, 0.95)),
}

# Per-shot grade (BIBLE §3: a black point near #0D0D10 and a highlight in every key frame). Scene-linear ASC-CDL
# after the vignette, per channel: out = max(in * slope + offset, 0) ** power. Scalars or (r, g, b).
# Tuned on draft stills with tools/histo.py and tools/gradesim.py (inverts a still through Blender's OCIO AgX chain and
# re-grades it offline). Hazy wides use a per-channel "dehaze" offset = -k x slope x veil, the veil being the mean
# pre-grade colour of the frame's darkest 2 % (a neutral offset there turned the frame orange). Targets: luma
# p1 <= ~15, p99 as high as the frame's content allows (>= ~215 where there are lit highlights), < ~1 % at black.
GRADE = {
    # dehaze toward a dark castle silhouette; r5: G/B offsets eased (-0.225/-0.19 -> -0.215/-0.165) so the drum body is a
    # cool violet-black #120C1A (luma ~15, was red-black #17070A, luma 11) that keeps a trace of the 4.4 km air.
    # (The pure-black ribs at f1-39 are not the grade: castle's M_Seam returns NaN while wc_seam_z = 10000, see report.)
    "S01": dict(offset=(-0.36, -0.215, -0.165), slope=1.4),
    "S02": dict(offset=-0.008, slope=1.05,      # backlit silhouettes, then the crane over the bright sand
                keys=[(66, -0.008, 1.05), (105, -0.065, 1.17)]),   # follows the crane start (local 66)   # r5: crane frames f250 p1 30 -> ~15, f288 15 -> ~7
    "S03": dict(offset=(-0.482, -0.26, -0.208), slope=1.6),     # dehaze: -0.95 x slope x veil
    "S04": dict(offset=-0.04, slope=1.1),
    "S05": dict(offset=(-0.246, -0.114, -0.067), slope=1.5),    # dehaze: -0.9 x slope x veil
    "S07": dict(offset=(-0.131, -0.064, -0.067), slope=1.4),     # dehaze: -0.9 x slope x veil
    "S08": dict(offset=-0.012, slope=1.15,      # dark plaza while the party walks; the crane reveal (castle + sky) is flat
                keys=[(40, -0.012, 1.15), (75, -0.02, 1.25)]),   # r3: -0.05 pushed the basalt to terracotta
    "S09": dict(offset=0.0, slope=1.1),
    "S10": dict(offset=-0.006, slope=1.2),
    "S11": dict(offset=-0.01, slope=1.2),
    "S12": dict(offset=-0.04, slope=1.2),
    "S14": dict(offset=-0.005, slope=1.0),
    "S15": dict(offset=0.0, slope=1.05),
    "S16": dict(offset=-0.015, slope=1.15),
}

# Hue-selective lift for the sun-only gold band (S10-S12). The band is lit by the sun alone (2,300 K, linear hue
# ~0.03-0.05, blue ~0), so it is darker than the sun+fire plaza and AgX shows it as brown #874400. On the plaza
# floor (z < ~0.4 m, inside the band's X/Y box), saturated orange hues (linear HSV hue h0..h3, saturation s0..s1,
# value above v0..v1 so the dark burnt path inside the band does not turn olive)
# are mixed toward their own luminance x `tint` x `lift` (box: X -6..60, |Y| < 8: the band on the plaza; west of X -7 the band lies on the scorched burnt path,
# which the lift turned olive in S12, so it keeps its own colour): through AgX that displays as gold (~#D1A15C, measured on
# the r2 S10 band with tools/gradesim.py's OCIO chain) and reads brighter than the lilac plaza. The black fingers
# (luminance ~0) stay black; violet / lilac plaza, flames, armour and the far plain are outside the mask.
HUE_LIFT = dict(h=(0.006, 0.02, 0.09, 0.12), s=(0.45, 0.7), v=(0.05, 0.1), z=(0.2, 0.6), x=(-6.0, 60.0), y=8.0,
                tint=(1.736, 0.868, 0.139), lift=4.0)
HUE_LIFT_SHOTS = {"S10": 1.0, "S11": 1.0, "S12": 1.0}

# S16 sunlit cap (r4, I2): the last light on the castle top (z > 258, BIBLE #F2B35B) rendered as brown-orange
# (median #8A4C31, luma ~87) under the mauve sky, so the final image had no highlight (luma p99.9 157). The same
# hue-selective mix, masked to world Z above ~255 m (`zr`: rising ramp) instead of the plaza box, lifts it to pale
# gold (median ~#B2885A, brightest ~#F0DBC6; the crack below the terminator, the seams and the sky are untouched).
# Simulated on the r4 f2041 still through the OCIO chain; lift 3 pushed the top toward white-gold, which is reserved.
CAP_LIFT = dict(h=(0.0, 0.01, 0.11, 0.15), s=(0.35, 0.55), v=(0.01, 0.03), zr=(250.0, 262.0),
                tint=(1.6, 0.9, 0.35), lift=2.3, depth=3.0e4)
CAP_LIFT_SHOTS = {"S16": 1.0}

# S15 strike flash (+4 EV, local f48-53): the frame went lavender-white (#C3BCE1). During the flash the frame is
# mixed (FLASH_MIX) toward luminance x FLASH_TINT. The lit ground there has a pre-exposure luminance of ~0.12; with
# this tint (2.4 x a luminance-1 gold) it displays ~#FFF3D8 through AgX at +4 EV, i.e. the white-gold #FFF3D6
# (OCIO chain of tools/gradesim.py). A 0.85 mix left the ground pinkish #EEE0DB (the violet scene is bright in B).
FLASH_TINT = (3.62, 2.26, 0.23)
FLASH_MIX = 0.95

# I6: shots rendered without fast GI. S13 A/B at f1668 (r3, with demonking's WIP shadow proxy): fast GI on vs off gave
# identical party fronts (Siel box mean #54301C both); without the proxy the fronts stayed lit with GI off too, so
# the light was the gate key leaking through the King's open cage, not bounce. Kept on everywhere; FILM_FAST_GI=on|off
# overrides it for tests.
NO_FAST_GI: set = set()

# I4: the mesa top between the bridge and the drum (X 135-215) is 20-80 m from the 12.5 MW gate key and clipped
# to white. It is excluded from the key (added to castle's own receiver collection) and gets this shadowless,
# mesa-only fill instead: same colour and flicker as the key, placed in front of / above the gate so the glow
# pools at the drum foot (~2.3 irradiance) and fades to ~0.4 at the bridge end (X=135).
MESA_FILL = dict(loc=(205.0, 0.0, 45.0), radius=5.0, share=0.019, objects=("WLD_Mesa",))


def exposure_of(shot):
    return shot.exposure if shot.exposure is not None else shots.ACTS[shot.act]["exposure"]


def build(ctx):
    sc, s = ctx.scene, ctx.shot
    final = ctx.quality == "final"
    r = sc.render
    r.engine = "BLENDER_EEVEE"
    r.resolution_x, r.resolution_y = 1920, 804
    r.resolution_percentage = 100
    r.fps = core.FPS
    r.filter_size = 1.5
    r.film_transparent = False
    r.use_motion_blur = bool(s.mb)
    r.motion_blur_shutter = 0.5
    sc.frame_start, sc.frame_end = s.f0, s.f1

    ee = sc.eevee
    ee.taa_render_samples = s.samples if final else 16
    ee.motion_blur_steps = 1
    ee.use_shadows = True
    ee.shadow_ray_count = 1
    try:    # motion review: S03 shadows refreshed in steps (virtual shadow pages evicted from the 512 MB default pool)
        ee.shadow_pool_size = "2048"
    except (AttributeError, TypeError):
        pass
    sharp = s.id in CONFRONT and (final or s.id in FINGER_SHOTS or s.id == "S13")   # S13: draft must match final
    ee.shadow_step_count = 16 if sharp else 6
    ee.shadow_resolution_scale = 1.0 if sharp else 0.5
    ee.use_raytracing = bool(s.raytrace)
    ee.ray_tracing_method = "SCREEN"
    try:
        ee.ray_tracing_options.resolution_scale = "2"
    except (AttributeError, TypeError):
        pass
    ee.use_fast_gi = s.id not in NO_FAST_GI
    if os.environ.get("FILM_FAST_GI") in ("on", "off"):      # A/B test override
        ee.use_fast_gi = os.environ["FILM_FAST_GI"] == "on"
    ee.volumetric_tile_size = ("4" if s.id in CONFRONT else "8") if final else "16"
    ee.volumetric_samples = 64 if final else 32
    ee.volumetric_sample_distribution = 0.8
    ee.volumetric_start = 1.0
    ee.volumetric_end = float(min(1500.0, s.vol_end))
    ee.use_volumetric_shadows = bool(s.vol_shadows)

    vs = sc.view_settings
    vs.view_transform = "AgX"
    try:
        vs.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    vs.exposure = exposure_of(s)
    bpy.context.view_layer.use_pass_z = True


def _key_exposure(sc, pts):
    """pts: [(global_frame, ev)] keyed LINEAR on scene.view_settings.exposure."""
    for f, ev in pts:
        sc.view_settings.exposure = ev
        sc.keyframe_insert("view_settings.exposure", frame=f)
    core.set_interp(sc, "LINEAR", "view_settings.exposure")


def _fade_ev(base, k):
    """Exposure for a fade weight k (0 = black, 1 = full) that is even in displayed brightness (~2.2 gamma)."""
    k = max(0.0, min(1.0, k))
    return base + 2.2 * math.log2(max(k, 2.0 ** -6))


def finish(ctx):
    sc, s = ctx.scene, ctx.shot
    base = exposure_of(s)
    if s.id == "S15":      # white flash f48-53 (+4 EV), fade to black f60-84, black to the end
        f0 = s.f0
        pts = [(f0, base), (f0 + 47, base), (f0 + 48, base + 4), (f0 + 53, base + 4), (f0 + 58, base)]
        # motion review: a linear-in-EV fade was front-loaded (black by local 70); key every frame so the displayed
        # brightness falls evenly over local 60-84
        pts += [(f0 + 60 + i, _fade_ev(base, 1.0 - i / 24.0)) for i in range(25)]
        pts += [(s.f1, -12.0)]
        _key_exposure(sc, pts)
    elif s.id == "S16":    # fade in from black f0-12, out f132-144 (per-frame keys, even in display brightness)
        f0 = s.f0
        pts = [(f0 + i, _fade_ev(base, i / 12.0)) for i in range(13)]
        pts += [(f0 + 132 + i, _fade_ev(base, 1.0 - i / 11.0)) for i in range(12)]
        _key_exposure(sc, pts)
    elif s.id == "S06":    # r3: smoke covers the sun at local f30; open up 0.8 EV over 1 s so the legs stay readable
        f0 = s.f0
        _key_exposure(sc, [(f0, base), (f0 + 30, base), (f0 + 54, base + 0.8), (s.f1, base + 0.8)])
    look = dict(fog=shots.ACTS[s.act]["fog"], k=shots.ACTS[s.act]["k"], mist_max=COMP["mist_max"])
    look.update(ctx.reg.get("look", {}))
    if s.id == "S13":   # BIBLE S13: the party stands in the King's fire shadow and reads as pure silhouette
        print(f"[film] S13 light-link: PARTY excluded from DK_HeadFire = {light_exclude('DK_HeadFire', 'PARTY')}",
              flush=True)
    if "castle" in ctx.only:
        print(f"[film] mesa off the gate key: {mesa_off_gate_key(sc, s)}", flush=True)
    n_mat = tag_haze_materials()
    cam = sc.camera
    zc = 1.6
    if cam is not None:
        sc.frame_set(s.mid)
        zc = float(cam.matrix_world.translation.z)
    print(f"[film] haze mask on {n_mat} materials, camera z {zc:.1f}", flush=True)
    build_compositor(sc, s, look, zc)


def _receivers(lo):
    """The light's receiver collection; created only when the light has none (an existing one is extended,
    never replaced: castle.py / demonking.py may already exclude their own objects there)."""
    rc = lo.light_linking.receiver_collection
    if rc is None:
        rc = bpy.data.collections.new(f"LL_{lo.name}_receivers")
        lo.light_linking.receiver_collection = rc
    return rc


def light_exclude(light_name, col_name):
    """Light-link: collection col_name stops receiving light from light_name (EXCLUDE entry added to the
    light's existing receiver collection)."""
    lo = bpy.data.objects.get(light_name)
    col = bpy.data.collections.get(col_name)
    if lo is None or col is None:
        return False
    rc = _receivers(lo)
    names = [c.name for c in rc.children]
    if col.name not in names:
        rc.children.link(col)
        names = [c.name for c in rc.children]
    # CollectionChild has no back-reference; collection_children follows rc.children's order
    rc.collection_children[names.index(col.name)].light_linking.link_state = "EXCLUDE"
    return True


def object_exclude(light_name, obj_names):
    """Light-link: these objects stop receiving light from light_name (added as EXCLUDE entries)."""
    lo = bpy.data.objects.get(light_name)
    if lo is None:
        return []
    rc = None
    done = []
    for nm in obj_names:
        ob = bpy.data.objects.get(nm)
        if ob is None:
            continue
        rc = rc or _receivers(lo)
        if ob.name not in rc.objects:
            rc.objects.link(ob)
        idx = [o.name for o in rc.objects].index(ob.name)     # collection_objects follows rc.objects' order
        rc.collection_objects[idx].light_linking.link_state = "EXCLUDE"
        done.append(ob.name)
    return done


def _energy_series(light_data, frames):
    """Keyed energy of a light per frame (F-curve evaluated), or None when it is not keyed."""
    for fc in core.fcurves_of(light_data):
        if fc.data_path == "energy":
            return [fc.evaluate(f) for f in frames]
    return None


def mesa_off_gate_key(sc, s):
    """I4: exclude the world's mesa from VK_GateFire_Key and light it with a mesa-only shadowless fill."""
    gate = bpy.data.objects.get("VK_GateFire_Key")
    if gate is None:
        return "no VK_GateFire_Key"
    done = object_exclude("VK_GateFire_Key", MESA_FILL["objects"])
    if not done:
        return "no mesa object"
    frames = list(range(s.f0, s.f1 + 1))
    series = _energy_series(gate.data, frames)
    if series is None:
        series = [gate.data.energy] * len(frames)
    ld = bpy.data.lights.new("RND_MesaGateGlow", "POINT")
    ld.color = gate.data.color
    ld.shadow_soft_size = MESA_FILL["radius"]
    ld.use_shadow = False
    try:
        ld.volume_factor = 0.0
    except AttributeError:
        pass
    ob = bpy.data.objects.new("RND_MesaGateGlow", ld)
    sc.collection.objects.link(ob)
    ob.location = MESA_FILL["loc"]
    rc = bpy.data.collections.new("LL_RND_MesaGateGlow_receivers")      # INCLUDE: only the mesa gets it
    for nm in done:
        rc.objects.link(bpy.data.objects[nm])
    ob.light_linking.receiver_collection = rc
    for f, e in zip(frames, series):
        ld.energy = MESA_FILL["share"] * e
        ld.keyframe_insert("energy", frame=f)
    core.set_interp(ld, "LINEAR")
    return f"{done} excluded; fill {MESA_FILL['share'] * max(series) / 1e3:.0f} kW peak"


# Objects whose materials get the compositor's distance haze. World geometry (terrain, ridge, sky)
# computes its own aerial perspective in its shaders, and volumes write no depth, so neither may be
# hazed here (doing so painted a band through smoke columns in front of the ridge).
HAZE_COLLECTIONS = ("CASTLE", "ARMY_ALLY", "ARMY_FADED", "ARMY_POSEBANK", "PARTY", "KING")
HAZE_AOV = "haze_mask"


def tag_haze_materials():
    """Add an AOV output (haze_mask = 1) to every material used by objects in HAZE_COLLECTIONS,
    including materials set inside their Geometry Nodes trees."""
    vl = bpy.context.view_layer
    if HAZE_AOV not in [a.name for a in vl.aovs]:
        aov = vl.aovs.add()
        aov.name = HAZE_AOV
        aov.type = "VALUE"
    mats, trees = set(), set()

    def walk(col, on):
        on = on or col.name in HAZE_COLLECTIONS
        if on:
            for ob in col.objects:
                for slot in getattr(ob, "material_slots", []):
                    if slot.material:
                        mats.add(slot.material)
                for md in ob.modifiers:
                    if md.type == "NODES" and md.node_group:
                        trees.add(md.node_group)
        for ch in col.children:
            walk(ch, on)

    for col in bpy.data.collections:
        if col.name in HAZE_COLLECTIONS:
            walk(col, True)

    seen = set()

    def scan(tree):
        if tree in seen:
            return
        seen.add(tree)
        for nd in tree.nodes:
            if nd.bl_idname == "GeometryNodeSetMaterial":
                m = nd.inputs["Material"].default_value
                if m:
                    mats.add(m)
            elif nd.bl_idname == "GeometryNodeGroup" and nd.node_tree:
                scan(nd.node_tree)
            for sock in nd.inputs:
                if sock.type == "MATERIAL" and getattr(sock, "default_value", None):
                    mats.add(sock.default_value)

    for t in list(trees):
        scan(t)
    n = 0
    for m in mats:
        if not m.use_nodes or m.node_tree is None:
            continue
        if any(nd.bl_idname == "ShaderNodeOutputAOV" and nd.aov_name == HAZE_AOV for nd in m.node_tree.nodes):
            continue
        out = m.node_tree.nodes.new("ShaderNodeOutputAOV")
        out.aov_name = HAZE_AOV
        out.inputs["Value"].default_value = 1.0
        out.location = (-400, -600)
        n += 1
    return n


def build_compositor(sc, s, look, zc=1.6):
    ng = bpy.data.node_groups.new("COMP_Main", "CompositorNodeTree")
    ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    sc.compositing_node_group = ng
    n = core.Nodes(ng)
    vl = bpy.context.view_layer
    vl.use_pass_z = True
    vl.use_pass_position = True
    rl = n.new("CompositorNodeRLayers")

    # --- distance haze beyond the volume range, only on haze-masked materials (castle, armies,
    # party, King). Same height-fog model as WLD_FogBox: rho(z) = 0.0012 k exp(-z/90); the mean density
    # factor along the camera->point path is g = 90 (e^(-zc/90) - e^(-zp/90)) / (zp - zc).
    depth = rl.outputs.get("Depth") or rl.outputs.get("Z")
    pos = rl.outputs.get("Position")
    mask = rl.outputs.get(HAZE_AOV)
    sep = n.new("ShaderNodeSeparateXYZ")
    n.link(pos, sep.inputs[0])
    zp = sep.outputs["Z"]
    dz = n.math("SUBTRACT", zp, float(zc))
    near = n.math("LESS_THAN", n.math("ABSOLUTE", dz), 0.7)
    dz = n.math("ADD", dz, n.math("MULTIPLY", near, 0.7))
    zp2 = n.math("ADD", dz, float(zc))
    e_p = n.math("EXPONENT", n.math("MULTIPLY", zp2, -1.0 / 90.0))
    num = n.math("SUBTRACT", math.exp(-float(zc) / 90.0), e_p)
    g = n.math("MAXIMUM", n.math("DIVIDE", n.math("MULTIPLY", num, 90.0), dz), 0.0)
    over = n.math("MINIMUM", n.math("MAXIMUM", n.math("SUBTRACT", depth, float(s.vol_end)), 0.0), 20000.0)
    od = n.math("MULTIPLY", n.math("MULTIPLY", over, g), 0.0012 * float(look["k"]))
    fac = n.math("SUBTRACT", 1.0, n.math("EXPONENT", n.math("MULTIPLY", od, -1.0)))
    hz = HAZE.get(s.id, {})
    fac = n.math("MULTIPLY", fac, float(hz.get("max", COMP["haze_max"])))
    fac = n.math("MULTIPLY", fac, n.math("LESS_THAN", depth, 1.0e5))
    if mask is not None:
        fac = n.math("MULTIPLY", fac, n.math("MINIMUM", n.math("MAXIMUM", mask, 0.0), 1.0))
    else:
        print("[film] WARNING: haze AOV missing; no compositor haze", flush=True)
        fac = n.math("MULTIPLY", fac, 0.0)
    mist = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MIX"})
    n.link(fac, mist.inputs["Factor"])
    n.link(rl.outputs["Image"], mist.inputs[6])
    fog = core.hex_rgba(look["fog"])
    tint = hz.get("tint", (1.0, 1.0, 1.0))
    mist.inputs[7].default_value = (fog[0] * tint[0], fog[1] * tint[1], fog[2] * tint[2], 1.0)

    glare = n.new("CompositorNodeGlare")
    glare.inputs["Type"].default_value = COMP["glare_type"]
    glare.inputs["Threshold"].default_value = COMP["glare_threshold"]
    glare.inputs["Strength"].default_value = COMP["glare_strength"]
    glare.inputs["Size"].default_value = COMP["glare_size"]
    n.link(mist.outputs[2], glare.inputs["Image"])

    lens = n.new("CompositorNodeLensdist")
    lens.inputs["Dispersion"].default_value = COMP["lens_dispersion"]
    lens.inputs["Distortion"].default_value = 0.0
    n.link(glare.outputs["Image"], lens.inputs["Image"])

    mask = n.new("CompositorNodeEllipseMask")
    mask.inputs["Size"].default_value = (0.95, 0.85)
    blur = n.new("CompositorNodeBlur")
    blur.inputs["Size"].default_value = (300, 300)
    n.link(mask.outputs["Mask"], blur.inputs["Image"])
    inv = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, blur.outputs["Image"]), COMP["vignette"])
    keep = n.math("SUBTRACT", 1.0, inv)
    vig = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
    vig.inputs["Factor"].default_value = 1.0
    n.link(lens.outputs["Image"], vig.inputs[6])
    n.link(keep, vig.inputs[7])
    img = vig.outputs[2]

    # --- per-shot grade (I2), hue-selective gold lift (S10-S12), keyed S15 flash tint
    g = GRADE.get(s.id)
    if g:
        img = _cdl(n, img, g.get("offset", 0.0), g.get("slope", 1.0), g.get("power", 1.0),
                   keys=g.get("keys"), f0=s.f0, ng=ng)
    if s.id in HUE_LIFT_SHOTS:
        img = _hue_lift(n, img, pos, depth, HUE_LIFT, HUE_LIFT_SHOTS[s.id])
    if s.id in CAP_LIFT_SHOTS:
        img = _hue_lift(n, img, pos, depth, CAP_LIFT, CAP_LIFT_SHOTS[s.id], exclude=rl.outputs.get("vk_crack"))
    if s.id == "S15":
        img = _flash_gain(n, ng, img, s)
    out = n.new("NodeGroupOutput")
    n.link(img, out.inputs[0])
    print(f"[film] grade {s.id}: haze {hz or 'default'} cdl {g} hue_lift {s.id in HUE_LIFT_SHOTS} cap_lift {s.id in CAP_LIFT_SHOTS}", flush=True)
    return ng


def _rgb3(v):
    return tuple(float(x) for x in v) if isinstance(v, (tuple, list)) else (float(v),) * 3


def _cdl(n, img, offset, slope, power, keys=None, f0=0, ng=None):
    """Scene-linear ASC-CDL per channel: max(in * slope + offset, 0) ** power (alpha passed through).
    keys: optional [(local_frame, offset, slope)] keyed LINEAR on the offset / slope sockets (scalars or (r, g, b))."""
    o, sl, pw = _rgb3(offset), _rgb3(slope), _rgb3(power)
    sep = n.new("CompositorNodeSeparateColor", props={"mode": "RGB"})
    n.link(img, sep.inputs[0])
    comb = n.new("CompositorNodeCombineColor", props={"mode": "RGB"})
    socks = []
    for i, ch in enumerate(("Red", "Green", "Blue")):
        mul = n.math("MULTIPLY", sep.outputs[ch], sl[i])
        add = n.math("ADD", mul, o[i])
        socks.append((mul.node.inputs[1], add.node.inputs[1]))
        v = n.math("MAXIMUM", add, 0.0)
        if abs(pw[i] - 1.0) > 1e-6:
            v = n.math("POWER", v, pw[i])
        n.link(v, comb.inputs[ch])
    n.link(sep.outputs["Alpha"], comb.inputs["Alpha"])
    if keys:
        for lf, ok, sk in keys:
            ok3, sk3 = _rgb3(ok), _rgb3(sk)
            for i, (s_sock, o_sock) in enumerate(socks):
                s_sock.default_value = sk3[i]
                o_sock.default_value = ok3[i]
                s_sock.keyframe_insert("default_value", frame=f0 + lf)
                o_sock.keyframe_insert("default_value", frame=f0 + lf)
        core.set_interp(ng, "LINEAR")
    return comb.outputs[0]


def _ramp(n, x, a, b):
    """clamp((x - a) / (b - a), 0, 1) (b < a gives a falling edge)."""
    return n.math("MINIMUM", n.math("MAXIMUM", n.math("DIVIDE", n.math("SUBTRACT", x, a), b - a), 0.0), 1.0)


def _hue_lift(n, img, pos, depth, cfg, strength, exclude=None):
    """Mix saturated orange hues toward luminance x tint x lift (the sun-only gold band on the plaza floor in
    S10-S12, the sunlit castle cap in S16). Optional world-position masks: z (falling), zr (rising), x box, |y|."""
    hsv = n.new("CompositorNodeSeparateColor", props={"mode": "HSV"})
    n.link(img, hsv.inputs[0])
    h0, h1, h2, h3 = cfg["h"]
    w = n.math("MINIMUM", _ramp(n, hsv.outputs[0], h0, h1), _ramp(n, hsv.outputs[0], h3, h2))
    w = n.math("MULTIPLY", w, _ramp(n, hsv.outputs[1], *cfg["s"]))
    w = n.math("MULTIPLY", w, _ramp(n, hsv.outputs[2], *cfg["v"]))     # not the dark scorched burnt path (olive)
    xyz = n.new("ShaderNodeSeparateXYZ")
    n.link(pos, xyz.inputs[0])
    if "z" in cfg:      # full below z0, gone above z1
        z0, z1 = cfg["z"]
        w = n.math("MULTIPLY", w, _ramp(n, xyz.outputs["Z"], z1, z0))
    if "zr" in cfg:     # gone below zr0, full above zr1
        w = n.math("MULTIPLY", w, _ramp(n, xyz.outputs["Z"], *cfg["zr"]))
    if "x" in cfg:
        x0, x1 = cfg["x"]
        w = n.math("MULTIPLY", w, n.math("MINIMUM", _ramp(n, xyz.outputs["X"], x0 - 4.0, x0),
                                         _ramp(n, xyz.outputs["X"], x1 + 6.0, x1)))
    if "y" in cfg:
        w = n.math("MULTIPLY", w, _ramp(n, n.math("ABSOLUTE", xyz.outputs["Y"]), cfg["y"] + 3.0, cfg["y"]))
    w = n.math("MULTIPLY", w, n.math("LESS_THAN", depth, float(cfg.get("depth", 1.0e4))))
    w = n.math("MULTIPLY", w, float(strength))
    if exclude is not None:     # e.g. castle's vk_crack AOV: the crack keeps its own gold inside the S16 cap
        w = n.math("MULTIPLY", w, n.math("SUBTRACT", 1.0, n.math("MINIMUM", n.math("MAXIMUM", exclude, 0.0), 1.0)))
    bw = n.new("CompositorNodeRGBToBW")
    n.link(img, bw.inputs[0])
    lift = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
    lift.inputs["Factor"].default_value = 1.0
    n.link(bw.outputs[0], lift.inputs[6])
    k = float(cfg["lift"])
    lift.inputs[7].default_value = (cfg["tint"][0] * k, cfg["tint"][1] * k, cfg["tint"][2] * k, 1.0)
    mix = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MIX"})
    n.link(w, mix.inputs["Factor"])
    n.link(img, mix.inputs[6])
    n.link(lift.outputs[2], mix.inputs[7])
    return mix.outputs[2]


def _flash_gain(n, ng, img, s):
    """S15 strike flash (+4 EV, local f48-53): mix the frame toward its own luminance times a warm tint,
    keyed on/off with the flash, so it reads white-gold #FFF3D6 instead of lavender. A plain per-channel
    gain cannot do it: the lit scene is violet (B > R) and AgX desaturates the +4 EV values to white."""
    bw = n.new("CompositorNodeRGBToBW")
    n.link(img, bw.inputs[0])
    tint = n.new("ShaderNodeMix", name="FlashTint", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
    tint.inputs["Factor"].default_value = 1.0
    n.link(bw.outputs[0], tint.inputs[6])
    tint.inputs[7].default_value = (*FLASH_TINT, 1.0)
    mix = n.new("ShaderNodeMix", name="FlashMix", props={"data_type": "RGBA", "blend_type": "MIX"})
    n.link(img, mix.inputs[6])
    n.link(tint.outputs[2], mix.inputs[7])
    sock = mix.inputs["Factor"]
    f0 = s.f0
    for f, v in ((f0 + 47, 0.0), (f0 + 48, FLASH_MIX), (f0 + 53, FLASH_MIX), (f0 + 58, 0.0)):
        sock.default_value = v
        sock.keyframe_insert("default_value", frame=f)
    core.set_interp(ng, "LINEAR")
    return mix.outputs[2]

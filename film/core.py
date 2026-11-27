"""core.py — shared helpers for every film module.

Every module imports this and nothing else from the project except the
modules its contract names. Pure helpers only: no module builds scene
content here.

Units: Blender Z-up, 1 unit = 1 m, FPS = 24.
"""
from __future__ import annotations

import math
import os
import random
from typing import Iterable

import bmesh
import bpy
from mathutils import Euler, Matrix, Vector, noise

FPS = 24
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
CACHE = os.path.join(BUILD, "cache")


# ---------------------------------------------------------------- time
def sec(s: float) -> int:
    """Seconds -> frame number (frame 1 = t 0)."""
    return int(round(s * FPS)) + 1


def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def smoothstep(e0, e1, x):
    t = clamp((x - e0) / (e1 - e0)) if e1 != e0 else float(x >= e1)
    return t * t * (3 - 2 * t)


def ease_in_out(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def ease_out(t):
    t = clamp(t)
    return 1 - (1 - t) ** 3


def ease_in(t):
    t = clamp(t)
    return t ** 3


# ---------------------------------------------------------------- random
def rng(seed) -> random.Random:
    """Deterministic RNG; seed may be any hashable (strings are stable)."""
    if isinstance(seed, str):
        h = 2166136261
        for ch in seed.encode():
            h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
        seed = h
    return random.Random(seed)


def fbm(x, y, z=0.0, octaves=4, lacunarity=2.0, gain=0.5, basis="PERLIN_ORIGINAL"):
    """Deterministic fractal noise in [-1, 1]-ish (mathutils Perlin)."""
    amp, freq, total, norm = 1.0, 1.0, 0.0, 0.0
    for _ in range(octaves):
        total += amp * noise.noise(Vector((x * freq, y * freq, z * freq)), noise_basis=basis)
        norm += amp
        amp *= gain
        freq *= lacunarity
    return total / norm


# ---------------------------------------------------------------- collections / objects
def collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    parent = parent or bpy.context.scene.collection
    if col.name not in [c.name for c in parent.children]:
        parent.children.link(col)
    return col


def link(obj: bpy.types.Object, col: bpy.types.Collection) -> bpy.types.Object:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)
    return obj


def new_object(name: str, data, col: bpy.types.Collection) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, data)
    col.objects.link(obj)
    return obj


def mesh_object(name: str, verts, faces, col, mat=None, smooth=False, edges=()) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], list(edges), [tuple(f) for f in faces])
    me.validate(clean_customdata=False)
    me.update()
    if smooth:
        me.shade_smooth()
    obj = new_object(name, me, col)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def bmesh_object(name: str, bm: bmesh.types.BMesh, col, mat=None, smooth=False) -> bpy.types.Object:
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        me.shade_smooth()
    obj = new_object(name, me, col)
    if mat is not None:
        if isinstance(mat, (list, tuple)):
            for m in mat:
                obj.data.materials.append(m)
        else:
            obj.data.materials.append(mat)
    return obj


def empty(name: str, col, loc=(0, 0, 0), kind="PLAIN_AXES", size=1.0) -> bpy.types.Object:
    obj = bpy.data.objects.new(name, None)
    obj.empty_display_type = kind
    obj.empty_display_size = size
    obj.location = loc
    col.objects.link(obj)
    return obj


def modifier(obj, kind: str, name: str | None = None, **props):
    mod = obj.modifiers.new(name or kind.title(), kind)
    for k, v in props.items():
        setattr(mod, k, v)
    return mod


def smooth_by_angle(obj, degrees=35.0):
    me = obj.data
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(degrees))


def apply_transform(obj):
    me = obj.data
    me.transform(obj.matrix_basis)
    obj.matrix_basis = Matrix.Identity(4)


def look_at_euler(src, dst, up_axis="Y", track="-Z") -> Euler:
    d = Vector(dst) - Vector(src)
    return d.to_track_quat(track, up_axis).to_euler()


# ---------------------------------------------------------------- keyframes
def key(obj_or_data, path: str, frame: float, value=None, index: int = -1, interp: str | None = None):
    """Set `path` to `value` (if given) and insert a keyframe at `frame`."""
    if value is not None:
        target, attr = _resolve(obj_or_data, path)
        if index >= 0:
            getattr(target, attr)[index] = value
        else:
            setattr(target, attr, value)
    obj_or_data.keyframe_insert(data_path=path, frame=frame, index=index)
    if interp:
        set_interp(obj_or_data, interp, path)


def _resolve(root, path):
    parts = path.replace('"]', "").split(".")
    target = root
    for p in parts[:-1]:
        if '["' in p:
            a, b = p.split('["')
            target = getattr(target, a)[b] if a else target[b]
        else:
            target = getattr(target, p)
    return target, parts[-1]


def fcurves_of(id_data):
    """All F-curves on an ID across Blender's layered actions (4.4+/5.x) or legacy actions."""
    ad = getattr(id_data, "animation_data", None)
    if not ad or not ad.action:
        return []
    act = ad.action
    if hasattr(act, "fcurves") and act.fcurves is not None and len(getattr(act, "layers", [])) == 0:
        return list(act.fcurves)
    out = []
    slot = getattr(ad, "action_slot", None)
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            if slot is not None and hasattr(strip, "channelbag"):
                cb = strip.channelbag(slot)
                if cb:
                    out.extend(cb.fcurves)
            else:
                for cb in getattr(strip, "channelbags", []):
                    out.extend(cb.fcurves)
    return out


def set_interp(id_data, interp="LINEAR", path_prefix: str | None = None):
    for fc in fcurves_of(id_data):
        if path_prefix and not fc.data_path.startswith(path_prefix):
            continue
        for kp in fc.keyframe_points:
            kp.interpolation = interp


def visible_between(obj, f_in: int, f_out: int):
    """Object renders only for frames [f_in, f_out]. Uses constant keys on hide_render/hide_viewport."""
    for f, hidden in ((f_in - 1, True), (f_in, False), (f_out, False), (f_out + 1, True)):
        obj.hide_render = hidden
        obj.hide_viewport = hidden
        obj.keyframe_insert("hide_render", frame=f)
        obj.keyframe_insert("hide_viewport", frame=f)
    set_interp(obj, "CONSTANT", "hide_")
    obj.hide_render = False
    obj.hide_viewport = False


def drive(id_data, path: str, expr: str, index: int = -1, variables: dict | None = None):
    """Attach a scripted-expression driver. `frame` is available in expr."""
    fc = id_data.driver_add(path, index) if index >= 0 else id_data.driver_add(path)
    fc.driver.type = "SCRIPTED"
    fc.driver.expression = expr
    for name, (target_id, target_path) in (variables or {}).items():
        v = fc.driver.variables.new()
        v.name = name
        v.type = "SINGLE_PROP"
        v.targets[0].id = target_id
        v.targets[0].data_path = target_path
    return fc


# ---------------------------------------------------------------- shader node helper
class Nodes:
    """Tiny builder for shader / geometry / compositor node trees.

    n = Nodes(mat.node_tree, clear=True)
    tex = n.new("ShaderNodeTexNoise", Scale=4.0, Detail=8.0)
    bsdf = n.new("ShaderNodeBsdfPrincipled", **{"Base Color": (1, 0, 0, 1)})
    n.link(tex.outputs["Fac"], bsdf.inputs["Roughness"])
    """

    def __init__(self, tree, clear=False):
        self.tree = tree
        self._x = 0
        if clear:
            tree.nodes.clear()

    def new(self, kind: str, *, name: str | None = None, props: dict | None = None, **inputs):
        node = self.tree.nodes.new(kind)
        node.location = (self._x, 0)
        self._x += 220
        if name:
            node.name = node.label = name
        for k, v in (props or {}).items():
            setattr(node, k, v)
        for k, v in inputs.items():
            self.set(node, k, v)
        return node

    @staticmethod
    def set(node, socket, value):
        sock = node.inputs[socket] if isinstance(socket, (str, int)) else socket
        sock.default_value = value

    def link(self, a, b):
        return self.tree.links.new(a, b)

    def math(self, op, a, b=None, clamp_=False):
        m = self.new("ShaderNodeMath", props={"operation": op, "use_clamp": clamp_})
        self._feed(m.inputs[0], a)
        if b is not None:
            self._feed(m.inputs[1], b)
        return m.outputs[0]

    def _feed(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.link(v, sock)
        else:
            sock.default_value = v

    def ramp(self, stops: Iterable[tuple[float, tuple]], fac=None, interpolation="LINEAR"):
        r = self.new("ShaderNodeValToRGB")
        cr = r.color_ramp
        cr.interpolation = interpolation
        stops = list(stops)
        while len(cr.elements) < len(stops):
            cr.elements.new(0.5)
        for el, (pos, col) in zip(cr.elements, stops):
            el.position = pos
            el.color = col if len(col) == 4 else (*col, 1.0)
        if fac is not None:
            self._feed(r.inputs["Fac"], fac)
        return r


def hex_rgba(h: str, a: float = 1.0):
    """'#ff8800' -> linear RGBA tuple (sRGB decoded), for Base Color / Emission."""
    h = h.lstrip("#")
    out = []
    for i in (0, 2, 4):
        c = int(h[i:i + 2], 16) / 255.0
        out.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return (*out, a)


def material(name: str, color="#808080", rough=0.6, metal=0.0, emission=None, strength=0.0,
             alpha=1.0, specular=0.5) -> bpy.types.Material:
    """Plain Principled material. Reuses an existing one with the same name."""
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    bsdf = n.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = hex_rgba(color) if isinstance(color, str) else color
    bsdf.inputs["Roughness"].default_value = rough
    bsdf.inputs["Metallic"].default_value = metal
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = specular
    if emission is not None and strength > 0:
        bsdf.inputs["Emission Color"].default_value = hex_rgba(emission) if isinstance(emission, str) else emission
        bsdf.inputs["Emission Strength"].default_value = strength
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.surface_render_method = "BLENDED"
    n.link(bsdf.outputs["BSDF"], out.inputs["Surface"])
    mat.diffuse_color = bsdf.inputs["Base Color"].default_value
    return mat


def emission_material(name: str, color="#ffaa44", strength=10.0, alpha=1.0) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat:
        return mat
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    n = Nodes(mat.node_tree, clear=True)
    out = n.new("ShaderNodeOutputMaterial")
    em = n.new("ShaderNodeEmission", Color=hex_rgba(color) if isinstance(color, str) else color, Strength=strength)
    if alpha < 1.0:
        tr = n.new("ShaderNodeBsdfTransparent")
        mix = n.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = alpha
        n.link(tr.outputs[0], mix.inputs[1])
        n.link(em.outputs[0], mix.inputs[2])
        n.link(mix.outputs[0], out.inputs["Surface"])
        mat.surface_render_method = "BLENDED"
    else:
        n.link(em.outputs[0], out.inputs["Surface"])
    return mat


# ---------------------------------------------------------------- geometry nodes helper
def gn_tree(name: str, inputs: Iterable[tuple[str, str]] = (), outputs_geometry=True):
    """New GeometryNodeTree with Geometry in/out plus extra input sockets [(name, 'NodeSocketFloat'), ...]."""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    iface = tree.interface
    iface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    for nm, typ in inputs:
        iface.new_socket(nm, in_out="INPUT", socket_type=typ)
    if outputs_geometry:
        iface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    gi = tree.nodes.new("NodeGroupInput")
    go = tree.nodes.new("NodeGroupOutput")
    gi.location = (-600, 0)
    go.location = (900, 0)
    return tree, gi, go


def gn_modifier(obj, tree, name="GN", **inputs):
    """Add a Geometry Nodes modifier and set inputs by socket NAME.

    Blender 5.x: modifier inputs live at mod.properties.inputs.<identifier>.value
    (the old mod["Socket_1"] = v ID-property route raises TypeError)."""
    mod = obj.modifiers.new(name, "NODES")
    mod.node_group = tree
    for nm, v in inputs.items():
        gn_set_input(mod, nm, v)
    return mod


def gn_set_input(mod, socket_name: str, value):
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == socket_name:
            getattr(mod.properties.inputs, item.identifier).value = value
            return
    raise KeyError(f"{mod.node_group.name} has no input {socket_name!r}")


def gn_input_path(mod, socket_name: str) -> str:
    """data_path (relative to the object) for keyframing/driving a GN modifier input."""
    for item in mod.node_group.interface.items_tree:
        if getattr(item, "in_out", None) == "INPUT" and item.name == socket_name:
            return f'modifiers["{mod.name}"].properties.inputs.{item.identifier}.value'
    raise KeyError(socket_name)


# ---------------------------------------------------------------- bmesh shapes
def bm_box(bm, center, size, rot_z=0.0):
    m = Matrix.Translation(Vector(center)) @ Matrix.Rotation(rot_z, 4, "Z") @ Matrix.Diagonal((*size, 1.0))
    return bmesh.ops.create_cube(bm, size=1.0, matrix=m)["verts"]


def bm_cyl(bm, center, radius, depth, segs=16, radius_top=None, rot=None):
    r2 = radius if radius_top is None else radius_top
    m = Matrix.Translation(Vector(center))
    if rot is not None:
        m = m @ Euler(rot).to_matrix().to_4x4()
    return bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=r2, depth=depth, matrix=m)["verts"]


def bm_cone(bm, center, radius, depth, segs=16, rot=None):
    return bm_cyl(bm, center, radius, depth, segs, radius_top=0.0, rot=rot)


def bm_sphere(bm, center, radius, segs=12, rings=8, scale=(1, 1, 1)):
    m = Matrix.Translation(Vector(center)) @ Matrix.Diagonal((*scale, 1.0))
    return bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=radius, matrix=m)["verts"]


# ---------------------------------------------------------------- scene
def reset_scene():
    """Empty the file completely (objects, meshes, materials, node groups, actions)."""
    for coll in (bpy.data.objects, bpy.data.meshes, bpy.data.materials, bpy.data.node_groups,
                 bpy.data.actions, bpy.data.lights, bpy.data.cameras, bpy.data.curves,
                 bpy.data.textures, bpy.data.images, bpy.data.armatures, bpy.data.worlds):
        for item in list(coll):
            coll.remove(item)
    for c in list(bpy.data.collections):
        bpy.data.collections.remove(c)
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start = 1
    return sc

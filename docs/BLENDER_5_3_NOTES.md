# Blender 5.3 API notes (verified on this machine, 2026-11-25)

Blender: `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe` (5.3.0, Python 3.13).
GPU: RTX 2070 Max-Q 8 GB (OptiX/CUDA visible to Cycles). EEVEE engine id: `BLENDER_EEVEE`.

## Verified behaviour
- **Geometry Nodes modifier inputs** are no longer ID properties. `mod["Socket_1"] = v` raises
  `TypeError`. Use `core.gn_set_input(mod, "Name", v)` (→ `mod.properties.inputs.<identifier>.value = v`).
  Keyframe them through `core.gn_input_path(mod, "Name")` as data_path on the object.
- `FunctionNodeRandomValue` outputs: use `outputs["Value"]` (there is one visible output per data type;
  index 1 is out of range).
- `GeometryNodeInputSceneTime` has `Seconds` and `Frame` outputs — use it for cheap crowd animation.
- Compositor: `scene.compositing_node_group = bpy.data.node_groups.new(name, "CompositorNodeTree")`,
  output via a `NodeGroupOutput` with an `Image` interface socket. No `CompositorNodeComposite`,
  no `CompositorNodeMixRGB` (use `ShaderNodeMix` with data_type RGBA inside the compositor).
  Node options are now **inputs** (`glare.inputs["Type"].default_value = "Bloom"`). Integrator owns this.
- Materials: `surface_render_method` is `DITHERED` (default, opaque/hashed) or `BLENDED`.
  Principled inputs: `Emission Color`, `Emission Strength`, `Specular IOR Level`, `Alpha`.
- Smooth shading: `mesh.shade_smooth()` then `mesh.set_sharp_from_angle(angle=radians)`; no auto-smooth.
- Animation is layered (actions with slots/channelbags). To edit keyframe interpolation use
  `core.fcurves_of(id)` / `core.set_interp(id, "LINEAR", path_prefix)`; `action.fcurves` may be empty.
- Scripted-expression drivers evaluate in background mode (`-y` is passed). Still, prefer keyframes;
  if you use a driver, check its value at two frames in your test.
- Colour management: `view_transform = "AgX"`, looks like `"AgX - Medium High Contrast"` (integrator sets).
- First EEVEE render in a process pays ~25 s of shader compilation; following frames are fast
  (bench: 3000 m terrain + 20k instanced cones + 40 towers + world volume fog → 0.9 s/frame at 1080p, 32 samples).
- A Geometry-Nodes army of 6,750 instanced units marching with Scene Time renders in ~3 s at 960x540
  including compile (`recipes/crowd_gn.py`).
- Blender exits 0 after a Python error unless `--python-exit-code` is given; `tools/blend.py` passes 3.

## MPFB 2.0.18 (MakeHuman) — base human generator, works headless
```python
import addon_utils; addon_utils.enable("bl_ext.user_default.mpfb", default_set=True)
from bl_ext.user_default.mpfb.services.humanservice import HumanService
hi = HumanService._create_default_human_info_dict()
hi["phenotype"].update(gender=1.0, muscle=0.75, height=0.6, weight=0.5, age=0.5)  # 0..1 macros
hi["rig"] = "default"            # 163-bone rig; "game_engine" is lighter
ds = HumanService.get_default_deserialization_settings()
ds["load_clothes"] = False; ds["subdiv_levels"] = 0
body = HumanService.deserialize_from_dict(hi, ds)   # ~23 s, mesh 'Human' (19k verts) parented to 'Human.rig'
```
- Result: ~2.0 m tall male at those macros, feet on ground, rest pose = T-pose-ish. Bones:
  `upperarm01.L`, `lowerarm01.L`, `hand.L`, `upperleg01.L`, `spine01..05`, `neck01`, `head`, …
- Modifiers on the body: `Armature`, `Hide helpers` (MASK). Skin material: assign your own.
- Pose by `rig.pose.bones[name].rotation_mode = 'XYZ'; .rotation_euler = ...` — local bone axes
  differ per bone; check with a test render (an arm rotated ±60° about local Z crossed in front of the body).
- Cache: creating a human costs ~23 s; build once per character into `build/cache/*.blend`
  and append on later builds (`bpy.data.libraries.load`). MPFB code is GPL-3.0 but we only use its
  output mesh (MakeHuman base assets are CC0), so the film's own code license is unaffected.

## Cloth (capes, banners) — bakes headless
A 31x41 grid cape pinned by a vertex group (`cloth.settings.vertex_group_mass = "pin"`) with a WIND
effector (strength 400, noise 2) baked 120 frames in 6 s:
```python
with bpy.context.temp_override(scene=sc, active_object=cape, point_cache=cl.point_cache):
    bpy.ops.ptcache.bake(bake=True)
```
Bake after every object that the cloth collides with / is parented to has its final animation.
For a cape on an animated character: parent the pin vertices to the rig (Armature modifier BEFORE
the Cloth modifier, pin group follows the shoulders). Keep cloth grids small (≤ 2k verts) and
the frame range limited to the shots where the cloth is seen.

## Fog warning
A world volume made with `ShaderNodeVolumePrincipled` (density 0.002, default Absorption Color black)
seen across ~2 km rendered almost fully black in the bench. For atmospheric haze use
`ShaderNodeVolumeScatter` (low density, anisotropy 0.3–0.6 for sun glow) and keep the optical depth
over the visible distance around 1–2; put denser local fog in volume *objects* (cubes with a
noise-driven density), not in the world. Always check a far-camera still.

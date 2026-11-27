"""film/main.py — builds ONE shot's scene inside Blender, then builds / stills / renders it.

Run through tools/blend.py, never directly. Arguments after `--`:
  build | still | anim
  --shot S10            shot id from shots.py (required)
  --only world,castle   build just these modules (world is always added; cameras always built)
  --frames 1260,1300    GLOBAL frames for `still` (default: the shot's middle frame)
  --scale 50            resolution percentage of 1920x804
  --samples 16          EEVEE samples override
  --quality draft|final draft = fast settings for test stills (default draft for still, final for anim)
  --cam S10 | x,y,z:tx,ty,tz:lens   camera for stills (default: the shot camera CAM_<shot>)
  --tag name            prefix for still file names
  --start/--end         global frame sub-range for `anim`
  --reuse 1             open build/<shot>.blend when it is newer than every film/*.py

Build order: render settings -> clock.bake_props -> world, castle, armies, characters,
demonking, fx (those listed in the shot's `mods`) -> cameras -> render.finish (compositor).
Each module exposes build(ctx). See CONTRACT.md.
"""
from __future__ import annotations

import glob
import importlib
import os
import sys
import time

FILM = os.path.dirname(os.path.abspath(__file__))
if FILM not in sys.path:
    sys.path.insert(0, FILM)

import bpy  # noqa: E402

import clock  # noqa: E402
import core  # noqa: E402
import shots  # noqa: E402

MODULES = ["world", "castle", "armies", "characters", "demonking", "fx"]
# Work-in-progress override: FILM_DEV="world=_wip_world,castle=_wip_castle" imports those files instead,
# so a builder can iterate without breaking the stable module other builders render with.
DEV = dict(kv.split("=", 1) for kv in os.environ.get("FILM_DEV", "").split(",") if "=" in kv)


class Ctx:
    """Shared build context.

    scene    the bpy scene
    shot     shots.Shot for this build; shot_id its id
    only     module names being built in this run
    quality  'draft' or 'final'
    reg      dict for handles other modules MAY read (documented in CONTRACT.md); a module
             must still work when an entry it reads is missing.
    """

    def __init__(self, scene, shot, only, quality):
        self.scene = scene
        self.shot = shot
        self.shot_id = shot.id
        self.only = only
        self.quality = quality
        self.reg: dict = {}

    def has(self, module):
        return module in self.only

    @property
    def frames(self):
        return range(self.shot.f0, self.shot.f1 + 1)


def parse(argv):
    args = {"cmd": "build", "shot": "", "only": "", "frames": "", "scale": 50, "samples": 0, "quality": "",
            "cam": "", "tag": "", "start": 0, "end": 0, "reuse": 0}
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    if argv:
        args["cmd"] = argv[0]
    i = 1
    while i < len(argv):
        k = argv[i].lstrip("-")
        val = argv[i + 1] if i + 1 < len(argv) else ""
        args[k] = type(args.get(k, ""))(val) if k in args else val
        i += 2
    return args


def build_shot(shot, only, quality):
    import render
    import cameras
    sc = core.reset_scene()
    ctx = Ctx(sc, shot, only, quality)
    t0 = time.time()
    render.build(ctx)
    clock.bake_props(sc, shot.f0, shot.f1)
    print(f"[film] {shot.id} settings + clock props {time.time() - t0:.1f}s", flush=True)
    for name in MODULES:
        if name not in only:
            continue
        if not os.path.exists(os.path.join(FILM, DEV.get(name, name) + ".py")):
            print(f"[film] skip {name}: film/{DEV.get(name, name)}.py not written yet", flush=True)
            continue
        t0 = time.time()
        mod = importlib.import_module(DEV.get(name, name))
        mod.build(ctx)
        print(f"[film] built {name} in {time.time() - t0:.1f}s "
              f"objects={len(bpy.data.objects)} meshes={len(bpy.data.meshes)}", flush=True)
    cameras.build(ctx)
    render.finish(ctx)
    sc.frame_set(shot.f0)
    return ctx


def set_still_camera(sc, spec, shot):
    if not spec:
        return
    cam_obj = bpy.data.objects.get(f"CAM_{spec}")
    if cam_obj is None and ":" in spec:
        loc, tgt, lens = spec.split(":")
        loc = tuple(float(x) for x in loc.split(","))
        tgt = tuple(float(x) for x in tgt.split(","))
        data = bpy.data.cameras.new("CAM_still")
        data.lens = float(lens)
        data.clip_start = 0.1
        data.clip_end = 30000
        cam_obj = bpy.data.objects.new("CAM_still", data)
        sc.collection.objects.link(cam_obj)
        cam_obj.location = loc
        cam_obj.rotation_euler = core.look_at_euler(loc, tgt)
    if cam_obj is None:
        raise SystemExit(f"[still] no camera {spec!r}")
    sc.camera = cam_obj


def blend_is_fresh(path):
    if not os.path.exists(path):
        return False
    t = os.path.getmtime(path)
    return all(os.path.getmtime(p) < t for p in glob.glob(os.path.join(FILM, "*.py")))


def main():
    a = parse(sys.argv)
    if not a["shot"] or a["shot"] not in shots.SHOTS:
        raise SystemExit(f"[film] --shot must be one of {list(shots.SHOTS)} (got {a['shot']!r})")
    shot = shots.SHOTS[a["shot"]]
    quality = a["quality"] or ("final" if a["cmd"] == "anim" else "draft")
    os.makedirs(core.BUILD, exist_ok=True)
    os.makedirs(core.CACHE, exist_ok=True)

    req = [m.strip() for m in a["only"].split(",") if m.strip()]
    only = [m for m in MODULES if (m in shot.mods or m == "world") and (not req or m in req or m == "world")]
    full = not req
    blend_path = os.path.join(core.BUILD, f"{shot.id}.blend" if full else f"{shot.id}_{'+'.join(only)}.blend")

    if a["reuse"] and full and quality == "final" and blend_is_fresh(blend_path):
        bpy.ops.wm.open_mainfile(filepath=blend_path)
        sc = bpy.context.scene
        print(f"[film] reused {blend_path}", flush=True)
    else:
        print(f"[film] building {shot.id} modules={only} quality={quality}", flush=True)
        ctx = build_shot(shot, only, quality)
        sc = ctx.scene
        if a["cmd"] != "still" or full:
            bpy.ops.wm.save_as_mainfile(filepath=blend_path, compress=False)
            print(f"[film] saved {blend_path}", flush=True)

    sc.render.resolution_percentage = int(a["scale"]) or 50
    if a["samples"]:
        sc.eevee.taa_render_samples = int(a["samples"])

    if a["cmd"] == "still":
        set_still_camera(sc, a["cam"], shot)
        frames = [int(f) for f in a["frames"].split(",") if f.strip()] or [shot.mid]
        tag = a["tag"] or shot.id
        out_dir = os.path.join(core.BUILD, "stills")
        os.makedirs(out_dir, exist_ok=True)
        for f in frames:
            sc.frame_set(f)
            sc.render.filepath = os.path.join(out_dir, f"{tag}_f{f:05d}.png")
            sc.render.image_settings.file_format = "PNG"
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            print(f"[still] {sc.render.filepath} {time.time() - t0:.1f}s cam={sc.camera.name if sc.camera else None}",
                  flush=True)
    elif a["cmd"] == "anim":
        out_dir = os.path.join(core.BUILD, "frames")
        os.makedirs(out_dir, exist_ok=True)
        sc.frame_start = max(shot.f0, int(a["start"]) or shot.f0)
        sc.frame_end = min(shot.f1, int(a["end"]) or shot.f1)
        sc.render.filepath = os.path.join(out_dir, "#####")
        sc.render.image_settings.file_format = "PNG"
        sc.render.use_overwrite = False  # resume-friendly: skip frames already on disk
        sc.render.use_placeholder = True
        t0 = time.time()
        bpy.ops.render.render(animation=True)
        n = sc.frame_end - sc.frame_start + 1
        print(f"[anim] {shot.id} {n} frames {time.time() - t0:.1f}s", flush=True)


main()

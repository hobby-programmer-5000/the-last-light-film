"""film/cameras.py — one camera per shot from shots.py (BIBLE §7). Owned by the integrator.

CAM_<shot> in collection CAMERAS, keyed every frame (location + rotation, LINEAR) so
look-at targets, orbits and the party-following target in S06 are exact.
"""
from __future__ import annotations

import math

from mathutils import Euler, Vector

import clock
import core


def _aim_lerp(la, ta, lb, tb, loc, t):
    """Target that turns the view direction evenly in yaw / pitch between two keys (shot.extra aim="angles").
    Lerping the target point itself whips the camera when one key looks at a point 18 m away and the next at
    one 460 m away (S08: 3 deg per frame for 6 frames, a smeared frame under motion blur)."""
    da = (Vector(ta) - Vector(la)).normalized()
    db = (Vector(tb) - Vector(lb)).normalized()
    ya, pa = math.atan2(da.y, da.x), math.asin(max(-1.0, min(1.0, da.z)))
    yb, pb = math.atan2(db.y, db.x), math.asin(max(-1.0, min(1.0, db.z)))
    dy = (yb - ya + math.pi) % (2 * math.pi) - math.pi
    yaw, pitch = ya + dy * t, pa + (pb - pa) * t
    d = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
    return loc + d * 100.0


def _interp(keys, lf, mode, aim=None):
    if lf <= keys[0][0]:
        return Vector(keys[0][1]), (None if keys[0][2] is None else Vector(keys[0][2]))
    for (fa, la, ta), (fb, lb, tb) in zip(keys, keys[1:]):
        if fa <= lf <= fb:
            t = (lf - fa) / max(1, fb - fa)
            if mode == "smooth":
                t = t * t * (3 - 2 * t)
            loc = Vector(la).lerp(Vector(lb), t)
            if ta is None:
                tgt = None
            elif aim == "angles":
                tgt = _aim_lerp(la, ta, lb, tb, loc, t)
            else:
                tgt = Vector(ta).lerp(Vector(tb), t)
            return loc, tgt
    return Vector(keys[-1][1]), (None if keys[-1][2] is None else Vector(keys[-1][2]))


def pose_at(shot, f):
    """(location, rotation Euler) of the shot camera at global frame f."""
    lf = f - shot.f0
    if shot.orbit:
        o = shot.orbit
        t = lf / max(1, shot.n - 1)
        th = math.radians(core.lerp(o["th0"], o["th1"], t))
        c = Vector(o["center"])
        loc = Vector((c.x + o["radius"] * math.cos(th), c.y + o["radius"] * math.sin(th), o["z"]))
        tgt = Vector(o["target"])
    else:
        loc, tgt = _interp([(k[0], k[1], k[2]) for k in shot.keys], lf, shot.interp, shot.extra.get("aim"))
        loc = Vector(loc)
        if tgt is None and shot.extra.get("target") == "party_center":
            pts = [clock.party_xy(n, f) for n in clock.PARTY_OFFSETS]
            cx = sum(p[0] for p in pts) / len(pts)
            cy = sum(p[1] for p in pts) / len(pts)
            tgt = Vector((cx, cy, clock.ground_z(cx, cy) + shot.extra.get("target_z", 1.2)))
    if shot.topdown:
        rot = Euler((0.0, 0.0, 0.0))
    else:
        rot = (tgt - loc).to_track_quat("-Z", "Y").to_euler("XYZ")
    # handheld noise
    amp = shot.shake_deg
    if shot.extra.get("shake_at") is not None:
        k = lf - shot.extra["shake_at"]
        if 0 <= k < 18:
            amp += shot.extra["shake_deg"] * math.exp(-k / 5.0)
    if amp:
        t = f / 24.0
        rot.x += math.radians(amp) * core.fbm(t * 1.7, 3.1, 0.0, octaves=3)
        rot.z += math.radians(amp) * core.fbm(t * 1.7, 7.9, 1.0, octaves=3)
    return loc, rot


def build(ctx):
    s = ctx.shot
    col = core.collection("CAMERAS")
    data = bpy_cam(s)
    cam = core.new_object(f"CAM_{s.id}", data, col)
    prev = None
    for f in ctx.frames:
        loc, rot = pose_at(s, f)
        if prev is not None:
            rot.make_compatible(prev)
        prev = rot.copy()
        cam.location = loc
        cam.rotation_euler = rot
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
    core.set_interp(cam, "LINEAR")
    ctx.scene.camera = cam
    ctx.reg["camera"] = cam
    return cam


def bpy_cam(s):
    import bpy
    data = bpy.data.cameras.new(f"CAM_{s.id}")
    data.lens = s.lens
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.clip_start = 0.05 if s.lens >= 100 or s.id in ("S13", "S14") else 0.2
    data.clip_end = 30000.0
    if s.dof:
        data.dof.use_dof = True
        data.dof.aperture_fstop = s.dof["fstop"]
        data.dof.focus_distance = s.dof["focus"]
    return data

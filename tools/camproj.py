"""tools/camproj.py — project world landmarks through a shot camera (no Blender; plain Python).

  python tools/camproj.py S03                       # shot camera at its first / middle / last frame
  python tools/camproj.py S03 --frames 289,384
  python tools/camproj.py S03 --cam -560,-250,50:90,-120,-10:135

Prints pixel positions in the 1920x804 frame (x right, y down; "in"/"OUT" flags) for the landmarks
listed in POINTS plus shot-specific extras (party, King, golems, rim arc). Same camera model as
film/cameras.py (track -Z to target, Y up, horizontal sensor 36 mm); handheld shake is ignored.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "film"))
import clock  # noqa: E402
import shots  # noqa: E402

W, H = 1920, 804


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def norm(a):
    n = math.sqrt(dot(a, a)) or 1.0
    return (a[0] / n, a[1] / n, a[2] / n)


def lerp3(a, b, t):
    return tuple(a[i] + (b[i] - a[i]) * t for i in range(3))


def pose(shot, f):
    lf = f - shot.f0
    if shot.orbit:
        o = shot.orbit
        t = lf / max(1, shot.n - 1)
        th = math.radians(o["th0"] + (o["th1"] - o["th0"]) * t)
        c = o["center"]
        return (c[0] + o["radius"] * math.cos(th), c[1] + o["radius"] * math.sin(th), o["z"]), tuple(o["target"])
    keys = shot.keys
    loc, tgt = keys[-1][1], keys[-1][2]
    if lf <= keys[0][0]:
        loc, tgt = keys[0][1], keys[0][2]
    else:
        for (fa, la, ta), (fb, lb, tb) in zip(keys, keys[1:]):
            if fa <= lf <= fb:
                t = (lf - fa) / max(1, fb - fa)
                if shot.interp == "smooth":
                    t = t * t * (3 - 2 * t)
                loc = lerp3(la, lb, t)
                if ta is None:
                    tgt = None
                elif shot.extra.get("aim") == "angles":      # same as cameras._aim_lerp
                    da, db = norm(sub(ta, la)), norm(sub(tb, lb))
                    ya, pa = math.atan2(da[1], da[0]), math.asin(da[2])
                    yb, pb = math.atan2(db[1], db[0]), math.asin(db[2])
                    dy = (yb - ya + math.pi) % (2 * math.pi) - math.pi
                    yaw, pitch = ya + dy * t, pa + (pb - pa) * t
                    d = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
                    tgt = (loc[0] + 100 * d[0], loc[1] + 100 * d[1], loc[2] + 100 * d[2])
                else:
                    tgt = lerp3(ta, tb, t)
                break
    if tgt is None and shot.extra.get("target") == "party_center":
        pts = [clock.party_xy(n, f) for n in clock.PARTY_OFFSETS]
        cx = sum(p[0] for p in pts) / len(pts)
        cy = sum(p[1] for p in pts) / len(pts)
        tgt = (cx, cy, clock.ground_z(cx, cy) + shot.extra.get("target_z", 1.2))
    return tuple(loc), tgt


def project(loc, tgt, lens, p, topdown=False):
    if topdown:
        fwd, right, up = (0, 0, -1), (1, 0, 0), (0, 1, 0)
    else:
        fwd = norm(sub(tgt, loc))
        right = norm(cross(fwd, (0, 0, 1)))
        up = cross(right, fwd)
    d = sub(p, loc)
    zc = dot(d, fwd)
    if zc <= 0:
        return None
    k = lens / 36.0 * W
    return W / 2 + dot(d, right) / zc * k, H / 2 - dot(d, up) / zc * k, zc


def golem_head(g, T):
    """Golem g (armies.GOLEMS, theta / t_head copied) head-top position while it climbs out of the canyon."""
    cfg = {1: (188.0, 358.0), 2: (196.0, 359.5), 3: (204.0, 360.5), 4: (212.0, 361.5), 5: (220.0, 362.5)}[g]
    th = math.radians(cfg[0])
    r = clock.CANYON["r_out"] - 3.0
    h = max(-18.0, min(18.0, 2.0 * (T - cfg[1])))
    return (clock.CASTLE_C[0] + r * math.cos(th), clock.CASTLE_C[1] + r * math.sin(th), h)


def points(shot, f):
    P = {}
    cx, cy = clock.CASTLE_C
    P["drum_W_base"] = (215, 0, 0)
    P["drum_W_top"] = (215, 0, 70)
    P["drum_SW_top"] = (cx + 180 * math.cos(math.radians(225)), cy + 180 * math.sin(math.radians(225)), 70)
    P["lantern"] = clock.LANTERN_FIRE
    P["finial"] = (395, 0, 440)
    P["gate_fire"] = clock.GATE_FIRE
    if shot.id in ("S03",):
        T = clock.t_world(clock.m_at(f))
        for th in (150, 160, 170, 180, 190, 200, 215, 230):
            a = math.radians(th)
            P[f"rim{th}"] = (cx + 330 * math.cos(a), cy + 330 * math.sin(a), 0)
        for g in range(1, 6):
            P[f"golem{g}_head"] = golem_head(g, T)
        sp = clock.SOUTHSPUR
        for nm, (sx, sy) in dict(NW=(-1, 1), NE=(1, 1), SE=(1, -1), SW=(-1, -1)).items():
            P[f"spur_{nm}_top"] = (sp["cx"] + sx * sp["hx"], sp["cy"] + sy * sp["hy"], sp["top"])
        P["dish_NE_top"] = (-116.0, -285.0, 40.5)
        P["dish_NW_top"] = (-178.5, -285.0, 40.5)
    if shot.id in ("S05",):
        P["contact"] = (*clock.CONTACT_XY, 0.0)
        P["cav_impact"] = (*clock.CAVALRY["impact"], 0.0)
        P["cav_via"] = (*clock.CAVALRY["via"], 0.0)
    if shot.id in ("S01", "S16"):
        P["army_front"] = (-1030, 0, 2)
        P["army_N"] = (-1030, 540, 2)
        P["army_S"] = (-1030, -540, 2)
    if "characters" in shot.mods:
        for n in clock.PARTY_OFFSETS:
            x, y = clock.party_xy(n, f)
            z = clock.ground_z(x, y)
            P[f"{n}_feet"] = (x, y, z)
            P[f"{n}_head"] = (x, y, z + clock.PARTY_HEIGHT[n])
        if shot.id >= "S09":
            P["KING_feet"] = (55, 0, 0)
            P["KING_head"] = (55, 0, 7.2)
            P["hem"] = (clock.CLOAK_FRONT_X, 0, 0)
            m = clock.m_at(f)
            rx, ry = clock.party_xy("RIA", f)
            P["RIA_shadow_tip"] = (rx + clock.shadow_length(clock.RIA_HEAD, m), ry, 0)
            P["violet_band_E"] = (100, 0, 0)
    if shot.id == "S14":
        P["shield_Sh"] = (2.0, -3.0, 0.7)
        P["lens_L"] = (0.8, -2.2, 2.1)
        P["tip_T"] = (0.02, -1.68, 3.01)
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shot")
    ap.add_argument("--frames", default="")
    ap.add_argument("--cam", default="")
    a = ap.parse_args()
    shot = shots.SHOTS[a.shot]
    frames = [int(x) for x in a.frames.split(",") if x] or [shot.f0, shot.mid, shot.f1]
    for f in frames:
        if a.cam:
            l, t, lens = a.cam.split(":")
            loc = tuple(float(x) for x in l.split(","))
            tgt = tuple(float(x) for x in t.split(","))
            lens = float(lens)
            td = False
        else:
            loc, tgt = pose(shot, f)
            lens, td = shot.lens, shot.topdown
        print(f"== {shot.id} f{f} cam {tuple(round(c, 2) for c in loc)} -> "
              f"{None if tgt is None else tuple(round(c, 2) for c in tgt)} {lens} mm")
        for name, p in points(shot, f).items():
            r = project(loc, tgt, lens, p, td)
            if r is None:
                print(f"  {name:16s} behind camera")
                continue
            x, y, z = r
            flag = "in " if (0 <= x <= W and 0 <= y <= H) else "OUT"
            print(f"  {name:16s} {flag} x={x:7.0f} y={y:6.0f}  ({x / W:5.2f},{y / H:5.2f})  dist {z:7.1f}")


if __name__ == "__main__":
    main()

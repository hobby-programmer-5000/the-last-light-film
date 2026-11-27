"""film/shots.py — the shot table (BIBLE §7, §9). Data only.

Global frames 1..2112 at 24 fps, 1920x804 (2.39:1). Camera keys use shot-local frames
(local 0 = shot.f0). Each key is (local_frame, location, target); cameras.py interpolates
between keys with `interp` ("linear" or "smooth") and keys every frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Acts: fog colour, k_act (haze density factor), exposure (EV)
ACTS = {
    "I":   dict(fog="#C9A27E", k=1.0, exposure=-1.0),
    "II":  dict(fog="#A88B6E", k=1.3, exposure=-1.0),
    "III": dict(fog="#5A4A40", k=1.6, exposure=-0.5),
    "IV":  dict(fog="#9A8290", k=0.6, exposure=0.0),
    "V":   dict(fog="#14121F", k=0.5, exposure=0.0),
}


@dataclass
class Shot:
    id: str
    f0: int
    f1: int
    m0: float
    lens: float
    keys: list                      # [(local_f, (x,y,z) loc, (x,y,z) target)]
    act: str
    vol_end: float
    mods: tuple                     # modules built for this shot (world/render/cameras always)
    interp: str = "smooth"
    samples: int = 32
    mb: bool = False
    raytrace: bool = False
    vol_shadows: bool = False
    exposure: float | None = None   # None -> act exposure
    shake_deg: float = 0.0          # handheld noise amplitude
    orbit: dict | None = None       # S05 crane orbit
    topdown: bool = False           # S10: rotation (0,0,0)
    dof: dict | None = None         # S13
    castle_lod: int = 0
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def n(self):
        return self.f1 - self.f0 + 1

    @property
    def mid(self):
        return (self.f0 + self.f1) // 2


_ALL = ("castle", "armies", "characters", "demonking", "fx")

SHOTS: dict[str, Shot] = {}


def _add(s: Shot):
    SHOTS[s.id] = s


_add(Shot("S01", 1, 144, 24.028, 135,
          [(0, (-4100, -300, 40), (395, 0, 210)), (143, (-4082, -300, 40), (395, 0, 216))],   # r2: army stays in frame
          "I", 700, ("castle", "armies", "fx"), interp="linear", castle_lod=1,
          note="lantern ignites f40, seams descend to z=70 at f133, gate flame f134"))
_add(Shot("S02", 145, 288, 22.0, 28,
          [(0, (-981, -32.5, 1.3), (-1100, -26.5, 12.6)), (66, (-981.5, -32.5, 1.4), (-1100, -26.5, 12.6)),
           (143, (-975, -40, 45), (-1046, -40.8, 0))],   # r3: on the blade tip's sun line (tip over the disc local 34-66), then crane
          "I", 600, ("armies", "characters", "fx"), raytrace=True, mb=True, samples=48,   # motion review: blur the crane
          note="shields raised from the back rows, Ria draws the grey blade to the sun"))
_add(Shot("S03", 289, 384, 18.0, 135,
          [(0, (-270, -840, 60), (105, -110, 22)), (95, (-270, -840, 60), (105, -110, 22))],   # r3: SSW of the arc, Southspur out of frame left; rim th 160-215, all five golems, drum backdrop right
          "II", 900, ("castle", "armies", "fx"), shake_deg=0.05, castle_lod=1,
          note="the Faded spill over the canyon's west arc, five golem heads rise"))
_add(Shot("S04", 385, 504, 17.0, 35,
          [(0, (-160, -345, 58), (-177, 0, 0)), (119, (-160, -345, 58), (-177, 0, 0))],   # behind/above the dishes so the plain shows
          "II", 700, ("armies", "fx"), raytrace=True, mb=True,
          extra=dict(shake_at=24, shake_deg=0.1),
          note="12 dishes fire, spots sweep (-7,0)->(-347,0) local f24-104"))
_add(Shot("S05", 505, 720, 15.0, 35, [], "II", 900, ("armies", "fx"), mb=True,
          orbit=dict(center=(-347, 0, 0), radius=240, z=120, th0=-110.0, th1=-74.0, target=(-340, 120, 0)),   # r2
          interp="linear",
          note="central contact f529, cavalry wedge f625"))
_add(Shot("S06", 721, 840, 11.0, 40,
          [(0, (-252, 0.5, 1.6), None), (119, (-222, 0.5, 1.6), None)],
          "III", 300, ("characters", "armies", "fx"), mb=True, interp="linear",
          extra=dict(target="party_center", target_z=1.2),
          note="party runs the burnt path; smoke covers the sun local f30; flare arrow f60"))
_add(Shot("S07", 841, 960, 9.0, 28,
          [(0, (-55, -10, 0.6), (-30, -6, 6)), (56, (-55, -10, 0.6), (-30, -6, 6)),
           (70, (-55, -10, 0.6), (-27, 0, 11)), (119, (-55, -10, 0.6), (-27, 0, 11))],
          "III", 300, ("castle", "characters", "armies", "fx"), mb=True, raytrace=True, castle_lod=1,
          note="golem G1 slams; Gorvan's shield beam hits the heart f56; chains break f114"))
_add(Shot("S08", 961, 1056, 6.0, 18,
          [(0, (-36, -7.5, 1.7), (-18, 0, 1.6)), (36, (-34.2, -7.3, 1.8), (-16, 0, 1.7)),
           (95, (-26, -6, 14), (395, 0, 200))],   # r3: all four walk through frame for 1.5 s, then the 18 mm reveal
          "III", 600, ("castle", "characters", "armies", "fx"), mb=True,
          extra=dict(aim="angles"),   # r4: turn evenly in yaw/pitch (lerping an 18 m -> 460 m target whipped 3 deg/frame at local 39-45)
          note="out of the smoke into the plaza: drum, ribs and spire in one frame"))
_add(Shot("S09", 1057, 1200, 4.20, 35,
          [(0, (-23, -7, 1.8), (50.1, 25.5, 3)), (60, (-23, -7, 1.8), (50.1, 25.5, 3)),
           (143, (-22.54, -6.8, 1.8), (50.1, 25.5, 3))],   # r3: 35 mm, party left / King right, Siel and Ine no longer stacked
          "IV", 400, ("castle", "armies", "characters", "demonking", "fx"), samples=48, vol_shadows=True,
          exposure=-0.7,   # r3: sun-facing armour on the backs clipped at 0 EV; the fire-lit plaza keeps highlights
          note="gate flame sucked in f12-36, fire stream crosses f24-120, King condenses f96-132"))
_add(Shot("S10", 1201, 1320, 3.30, 50,
          [(0, (40, 0, 165), (40, 0, 0)), (119, (40, 0, 165), (40, 0, 0))],   # r2: X -19..99, violet band in
          "IV", 250, ("castle", "armies", "characters", "demonking", "fx"), samples=48, vol_shadows=True, topdown=True,
          note="KEY IMAGE: gold band with four black fingers, violet band east of the King"))
_add(Shot("S11", 1321, 1512, 2.4900784, 28,   # integrator r2: contact (m_c) lands on S11's LAST frame, in the side view
          [(0, (27, -44, 35), (27, 0, 2)), (191, (27, -44, 35), (27, 0, 2))],   # r2: 37 deg down, band 1.6x taller
          "IV", 250, ("castle", "armies", "characters", "demonking", "fx"), samples=48, vol_shadows=True,
          note="stillness; three flames breathe at 0.8 Hz; gap 0.96 -> 0 m: Ria's finger touches the hem on the last frame"))
_add(Shot("S12", 1513, 1608, 2.3567451, 24,   # = m_c - 1 frame: S12 opens on the reaction (pulse racing back)
          [(0, (90, 8, 22), (17.6, 1.6, 0)), (95, (89.0, 7.89, 21.7), (17.6, 1.6, 0))],
          "IV", 600, ("castle", "characters", "demonking", "armies", "fx"), samples=48, vol_shadows=True,
          note="opens 1 frame after contact; violet pulse races back from f0; King raises hand f24-60; halt wave f24"))
_add(Shot("S13", 1609, 1728, 1.10, 180,
          [(0, (40, -1.2, 0.2), (0, -1.2, 1.0)), (119, (40, -1.2, 0.2), (0, -1.2, 1.0))],
          "IV", 300, ("castle", "characters", "demonking", "armies", "fx"), samples=48,
          dof=dict(fstop=2.8, focus=40.0),
          note="half-sunk sun between Gorvan's shield and Ria's blade, chest height"))
_add(Shot("S14", 1729, 1872, 0.70, 50,
          [(0, (1.6, -20, 1.6), (1.6, 0, 2.05)), (143, (1.6, -20, 1.6), (1.6, 0, 2.05))],   # r3: closer relay, blade tip in the upper third
          "V", 150, ("castle", "armies", "characters", "demonking", "fx"), samples=48, raytrace=True,
          exposure=-0.8,   # r3: dark act-V frame; only the c=1 blade and the relay beam clip
          note="shield -> lens -> sword tip relay; charge 0.76 -> 1.00 local f40-88; white gold at f88"))
_add(Shot("S15", 1873, 1968, 0.0333, 24,
          [(0, (20, -18, 0.6), (35, 0, 3)), (48, (20, -18, 0.6), (55, 0, 4)), (95, (20, -18, 0.6), (55, 0, 4))],
          "V", 400, ("castle", "characters", "demonking", "fx"), samples=48, mb=True,
          note="arrow f0, chain cut f22, dash f22-46, clash f48 (m=0), flash f48-53, black by f84"))
_add(Shot("S16", 1969, 2112, -4.60, 80,
          [(0, (-2300, -300, 25), (395, 0, 200)), (143, (-2300, -300, 25), (395, 0, 200))],
          "V", 700, ("castle", "armies", "fx"), exposure=1.0,
          note="4.6 min later; sunlit band above z~258; golden crack rises f24-96; black f132"))

FILM_FRAMES = (1, 2112)


def shot_ids():
    return list(SHOTS)


def check_table():
    s = list(SHOTS.values())
    total = sum(x.n for x in s)
    gaps = [(a.id, b.id) for a, b in zip(s, s[1:]) if b.f0 != a.f1 + 1]
    return total, gaps

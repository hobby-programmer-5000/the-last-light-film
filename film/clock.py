"""film/clock.py — the single source of world time, world geometry and shared choreography.

BIBLE.md §2.3–2.5, §5, §7. Pure Python (numpy optional); bpy is imported only inside the
bake/key helpers. Every module reads time-varying values from here, never from another module.

World time
  m   minutes left until the sun's upper limb sinks behind the western ridge (m=0 at 18:06).
      Ignition is m=24. Inside a shot m runs in real time: m(f) = m0 - (f - f0)/1440.
      Between shots it only jumps forward (m decreases).
  t_w world seconds since ignition = (24 - m) * 60.

Global frames 1..2112 (24 fps) index the whole film; shot-local frame = f - shot.f0.

Run `python film/clock.py` to print the self-checks (BIBLE §8 checks.py values).
"""
from __future__ import annotations

import math

try:  # numpy is optional for plain-python callers; Blender ships it
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

import shots as _shots

FPS = 24

# ---------------------------------------------------------------- sun & ridge (§2.3)
SUN_E0 = 1.235          # deg, sun centre elevation at m=0
SUN_RATE = 0.25         # deg per world minute
SUN_R = 0.265           # deg, disc radius
RIDGE_E = 1.500         # deg, ridge elevation seen from the origin
RIDGE_X = -12900.0      # m
RIDGE_H = 338.0         # m
SUN_ANGLE_DEG = 0.53    # light.angle for soft shadows

# ---------------------------------------------------------------- landmarks (§2.2, §6)
RIA_HEAD = 1.72
KING_ROOT = (55.0, 0.0, 0.0)
KING_HEIGHT = 7.2
CLOAK_FRONT_X = 54.0              # contact reference point (cloak front hem)
STAFF_HEAD = (51.0, 2.0, 7.0)
CENSER = (51.0, 2.0, 4.0)         # censer centre (rest), chain 3 m, amplitude 12 deg
CENSER_PERIOD = 2 * math.pi * math.sqrt(3.0 / 9.81)   # 3.475 s
GATE_FIRE = (215.0, 0.0, 20.0)
LANTERN_FIRE = (395.0, 0.0, 400.0)
CASTLE_C = (395.0, 0.0)
PLAZA_C = (65.0, 0.0)
PLAZA_R = 70.0
BRIDGE = dict(x0=65.0, x1=135.0, half_w=9.0)
CANYON = dict(r_in=260.0, r_out=330.0, floor=-180.0, wall=10.0)
SOUTHSPUR = dict(cx=-147.0, cy=-300.0, hx=40.0, hy=25.0, top=30.0, cliff=5.3,
                 ramp_half_w=4.0, ramp_len=120.0)
DISHES = [(x, y, 35.5) for y in (-285.0, -310.0)
          for x in (-178.5, -166.0, -153.5, -141.0, -128.5, -116.0)]
BURNT_PATH = dict(x0=-347.0, x1=-7.0, half_w=12.0)
GOLEM_G1 = (-27.0, 0.0)
GOLEM_HEART = (-27.0, 0.0, 12.0)
# r3: G1's boulders settle into two low rubble fields (top <= 1.2 m) so their sun shadows end west of x ~ +10
GOLEM_DEBRIS = dict(x=-30.5, y=0.0, r=12.0, fields=((-30.5, 32.75), (-30.5, -32.75)), half=(15.5, 7.25), h=1.2)
CONTACT_XY = (-347.0, 0.0)        # central army contact point

# Party stance relative to Ria (§2.2); everyone faces +X in the plaza.
PARTY_OFFSETS = {
    "RIA": (0.0, 0.0),
    "GOR": (-1.5, -2.4),
    "SIE": (-2.0, 1.6),
    "INE": (-3.0, 2.6),      # integrator: 3.2 -> 2.6 so her shadow lies inside the King's fire-shadow band (S10)
}
PARTY_HEIGHT = {"RIA": 1.72, "GOR": 1.98, "SIE": 1.85, "INE": 1.62}

# Review r2: in S09-S12 Siel stands further back so her head shadow reaches the hem only after Ria's
# (Gorvan kneels with the shield edge-on to the sun: a pose, see characters.py).
STANCE_S09_S12 = {"SIE": (-5.0, 1.6)}

# S06: Ine's flare bursts inside the smoke column, well off the buried sun's screen position.
S06_FLARE = (-280.0, 7.0, 5.5)       # r3: on screen inside the column's right lobe (fx fallback)
S06_FLARE_FRAME = 721 + 60

# Exact points other modules must hit (§7 S07, S14, S15)
S07_GOR_POS = (-29.0, -16.0)
S07_SHIELD = (-29.0, -16.0, 1.3)
S07_SHIELD_NORMAL = (-0.656, 0.610, 0.445)
S14_SHIELD = (2.0, -3.0, 0.7)            # Sh
S14_LENS = (0.8, -2.2, 2.1)              # L
S14_TIP = (0.02, -1.68, 3.01)            # T (sword tip)
S14_SHIELD_NORMAL = (-0.889, 0.221, 0.402)
S14_SCORCH = ((1.5, -3.4), (0.4, -2.0))  # local f16 -> f40
S14_LENS_SWING = (34, 52)                # local frames: Siel swings the focus from the scorch to the blade tip (eased)

# Armies (§5)
ALLY_FRONT0 = -1030.0
ALLY_SPEED = 1.62        # m/s
ALLY_MARCH_M = 22.0
FADED_CROSS_M = (18.3, 16.5)
CONTACT_M = 14.983
CONTACT_SPREAD = 6.2     # m/s along the line, to |Y| = 600
CAVALRY = dict(start=(-1100.0, 620.0), via=(-700.0, 420.0), impact=(-330.0, 260.0),
               speed=11.0, impact_frame=625)

WIND = (6.0, 0.0, 0.0)   # m/s, same in every shot


# ================================================================ helpers
def _clamp(x, a, b):
    return a if x < a else b if x > b else x


def smoothstep(e0, e1, x):
    t = _clamp((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def lerp(a, b, t):
    return a + (b - a) * t


# ================================================================ sun (§2.3, §2.5)
def e(m):
    """Sun centre elevation in degrees."""
    return SUN_E0 + SUN_RATE * m


def v(m):
    """Visible fraction of the sun disc above the ridge (0..1)."""
    d = e(m) - RIDGE_E
    x = _clamp(d / SUN_R, -1.0, 1.0)
    return 1.0 - (math.acos(x) - x * math.sqrt(max(0.0, 1.0 - x * x))) / math.pi


def ground_G(m):
    """Target ground illuminance from the sun (fire at plaza midpoint = 0.80)."""
    if m <= 0:
        return 0.0
    return 0.80 * (1.0 + 0.12 * (m - 2.6)) * v(m)


def sun_energy(m):
    """WLD_Sun.energy so that horizontal ground receives ground_G(m)."""
    if m <= 0:
        return 0.0
    return ground_G(m) / math.sin(math.radians(e(m)))


def sun_temp(m):
    return 2100.0 + 54.17 * max(m, 0.0)


def sun_dir(m):
    """Direction the sunlight travels (unit vector)."""
    r = math.radians(e(m))
    return (math.cos(r), 0.0, -math.sin(r))


def to_sun(m):
    r = math.radians(e(m))
    return (-math.cos(r), 0.0, math.sin(r))


class SunState:
    def __init__(self, m):
        self.m = m
        self.e_deg = e(m)
        self.euler = (0.0, math.radians(self.e_deg - 90.0), 0.0)
        self.energy = sun_energy(m)
        self.temp_K = sun_temp(m)
        self.v = v(m)
        self.G = ground_G(m)


def sun_state(m):
    return SunState(m)


def shadow_length(h, m):
    return h / math.tan(math.radians(e(m)))


def fire_share(m):
    return 0.8 / (0.8 + ground_G(m))


# ================================================================ frames <-> world time
def shot_of(f):
    for s in _shots.SHOTS.values():
        if s.f0 <= f <= s.f1:
            return s
    raise ValueError(f"frame {f} outside the film")


def m_at(f, shot=None):
    """World minutes at global frame f (shot inferred from f unless given)."""
    s = _shots.SHOTS[shot] if isinstance(shot, str) else (shot or shot_of(f))
    return s.m0 - (f - s.f0) / 1440.0


def t_world(m):
    return (24.0 - m) * 60.0


def m_contact():
    """m at which Ria's head shadow tip reaches the King's cloak hem (2.357)."""
    ec = math.degrees(math.atan(RIA_HEAD / CLOAK_FRONT_X))
    return (ec - SUN_E0) / SUN_RATE


M_C = m_contact()


def contact_frame():
    """Global frame of the shadow contact (m crosses m_c). Since review r2 it is S11's last frame
    (global 1512), seen in the side view; S12 opens one frame later on the reaction."""
    for s in _shots.SHOTS.values():
        m_end = s.m0 - (s.f1 - s.f0) / 1440.0
        if m_end <= M_C + 1e-9 <= s.m0 + 1e-9:
            return s.f0 + round((s.m0 - M_C) * 1440.0)
    raise ValueError("no shot contains the contact")


PULSE_SPEED = 40.0   # m/s, the violet pulse racing back along the fingers from the hem


def pulse_arrival_frame(name="RIA"):
    """Global frame at which the S12 violet pulse (starting at the contact) reaches party member `name`."""
    fc = contact_frame()
    px = party_xy(name, fc)[0]
    return fc + (CLOAK_FRONT_X - px) / PULSE_SPEED * FPS


# ================================================================ the three flames (R3)
S15_STRIKE = _shots.SHOTS["S15"].f0 + 48           # global 1921: m = 0, pulse breaks
S16_CRACK_START = _shots.SHOTS["S16"].f0 + 24      # global 1993
S16_CAGE_HIT = _shots.SHOTS["S16"].f0 + 96         # global 2065


def _hash01(i, salt=0):
    x = (int(i) * 374761393 + salt * 668265263) & 0xFFFFFFFF
    x = (x ^ (x >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFF) / 65535.0


def _flicker(f, salt):
    # smooth value noise over frames, 0..1
    i = math.floor(f / 2.0)
    t = f / 2.0 - i
    t = t * t * (3 - 2 * t)
    return lerp(_hash01(i, salt), _hash01(i + 1, salt), t)


FLAMES = {"gate": 1, "spire": 2, "head": 3}


def pulse(f, flame="gate"):
    """Shared 0.8 Hz breathing of the three flames (0..1).

    Normal: 0.5 + 0.5 sin(2*pi*0.8*t_w).  At S15 f48 the common pulse breaks: for 2 s each
    flame gutters on its own (near-dying flicker).  In S16 the gate and head flames are gone
    from view; the spire flame breathes again until the crack reaches the cage (S16 f96),
    then thrashes.
    """
    m = m_at(f)
    base = 0.5 + 0.5 * math.sin(2 * math.pi * 0.8 * t_world(m))
    salt = FLAMES.get(flame, 0)
    if S15_STRIKE <= f < S15_STRIKE + 48:
        k = (f - S15_STRIKE) / 48.0
        return _clamp(0.05 + 0.95 * _flicker(f * 3, salt) * (0.35 + 0.65 * k), 0.0, 1.0)
    if flame == "spire" and f >= S16_CAGE_HIT:
        return _clamp(0.15 + 1.1 * _flicker(f * 4, salt + 7), 0.0, 1.0)
    return base


def pulse_broken(f):
    return f >= S15_STRIKE


# ================================================================ sword charge (§2.5)
CHARGE_START_M = 22.0
SMOKE_M = (10.98, 9.2)     # sun covered by smoke: charge pauses
_CH_CACHE: dict = {}


def charge(m):
    """Dawnedge charge c(m) = 0.04 * integral_m^22 v(x) * (1 - smoke(x)) dx."""
    if m >= CHARGE_START_M:
        return 0.0
    key = round(m, 5)
    if key in _CH_CACHE:
        return _CH_CACHE[key]
    n = max(8, int((CHARGE_START_M - m) * 200))
    h = (CHARGE_START_M - m) / n
    acc = 0.0
    for i in range(n):
        x = CHARGE_START_M - (i + 0.5) * h
        smoke = 1.0 if SMOKE_M[1] <= x <= SMOKE_M[0] else 0.0
        acc += v(x) * (1.0 - smoke) * h
    c = 0.04 * acc
    _CH_CACHE[key] = c
    return c


S14_RELAY = (_shots.SHOTS["S14"].f0 + 40, _shots.SHOTS["S14"].f0 + 88)   # 1769 -> 1817


def charge_at(f):
    """Charge at a global frame, including the S14 relay (to 1.00 at f1817) and the release."""
    if f >= S15_STRIKE + 6:
        return 0.0                       # released in the strike
    if f >= S14_RELAY[1]:
        return 1.0
    c = charge(m_at(f))
    if f >= S14_RELAY[0]:
        k = smoothstep(S14_RELAY[0], S14_RELAY[1], f)
        c0 = charge(m_at(S14_RELAY[0]))
        return lerp(c0, 1.0, k)
    return c


# ================================================================ drain, seams, cracks, terminator
DRAIN_RATE = (CLOAK_FRONT_X - 0.29) / (M_C * 60.0)   # ~0.3797 m/s so drain hits X=0.29 at m=0


def drain_x(m):
    """West end of the grey drain strip (Y=0 line, width 1.2 m); None before contact."""
    if m > M_C:
        return None
    return max(-6.0, CLOAK_FRONT_X - DRAIN_RATE * (M_C - m) * 60.0)


def drain_at(f):
    return drain_x(m_at(f))


def terminator_h(m, X=205.0):
    """Height of the sunlit boundary on the castle (S16): above h is still in sun."""
    return RIDGE_H - (X - RIDGE_X) * math.tan(math.radians(e(m) + SUN_R))


SEAM_START = 40      # S01 global frame: lantern lights
SEAM_END = 133       # seams reach the drum top (z=70); the gate flame lights at f134
GATE_LIGHT_FRAME = 134

# Castle rib profile (BIBLE §4): cubic Bezier in (r, z) with these four control points.
# castle.py builds the 24 ribs on exactly this curve; fx perches crows on it.
RIB_BEZIER = ((186.0, 70.0), (200.0, 190.0), (120.0, 320.0), (24.0, 350.0))
CAGE_BOTTOM = (14.0, 380.0)   # where the seam starts (lantern cage bottom ring), joins the rib top


def rib_point(t):
    """(r, z) on the rib profile, t=0 at the drum (z=70), t=1 at the top (r=24, z=350)."""
    (r0, z0), (r1, z1), (r2, z2), (r3, z3) = RIB_BEZIER
    u = 1.0 - t
    a, b, c, d = u * u * u, 3 * u * u * t, 3 * u * t * t, t * t * t
    return (a * r0 + b * r1 + c * r2 + d * r3, a * z0 + b * z1 + c * z2 + d * z3)


def _seam_path():
    pts = [CAGE_BOTTOM] + [rib_point(1.0 - i / 400.0) for i in range(401)]
    acc = [0.0]
    for (ra, za), (rb, zb) in zip(pts, pts[1:]):
        acc.append(acc[-1] + math.hypot(rb - ra, zb - za))
    return pts, acc


_SEAM_PTS, _SEAM_S = _seam_path()
SEAM_LEN = _SEAM_S[-1]
SEAM_SPEED = SEAM_LEN / ((SEAM_END - SEAM_START) / FPS)   # m/s along the rib (~75-80)


def seam_front(f):
    """(r, z) of the descending seam front at global frame f (None before ignition)."""
    if f < SEAM_START:
        return None
    s = min(SEAM_LEN, SEAM_SPEED * (f - SEAM_START) / FPS)
    import bisect
    i = min(len(_SEAM_S) - 2, max(0, bisect.bisect_right(_SEAM_S, s) - 1))
    t = (s - _SEAM_S[i]) / max(1e-9, _SEAM_S[i + 1] - _SEAM_S[i])
    (ra, za), (rb, zb) = _SEAM_PTS[i], _SEAM_PTS[i + 1]
    return (lerp(ra, rb, t), lerp(za, zb, t))


def seam_z(f):
    """Purple rib seams glow where z > seam_z(f) (front moves at constant speed along the rib)."""
    p = seam_front(f)
    return 10000.0 if p is None else p[1]


def gate_fire_level(f):
    """0..1 envelope of the gate flame (multiply with the pulse breathing).
    Off before S01 f134; sucked into the gate in S09 local f12-36; relit S09 local f120-144."""
    if f < GATE_LIGHT_FRAME:
        return 0.0
    s9 = _shots.SHOTS["S09"]
    if s9.f0 <= f <= s9.f1:
        lf = f - s9.f0
        if lf < 12:
            return 1.0
        if lf < 36:
            return 1.0 - smoothstep(12, 36, lf)
        if lf < 120:
            return 0.0
        return smoothstep(120, 144, lf)
    return 1.0


def fire_stream_x(f):
    """S09: head of the fire stream crossing from the gate (215) to the King (55), local f24-120."""
    s9 = _shots.SHOTS["S09"]
    lf = f - s9.f0
    if not (s9.f0 <= f <= s9.f1) or lf < 24 or lf > 96:
        return None
    # r3: the head reaches the King's spot at local f96, when he starts to condense (matches fx._stream_head)
    return lerp(GATE_FIRE[0], KING_ROOT[0], (lf - 24) / 72.0)


def king_presence(f):
    """0..1 how condensed the King is: S09 local f96-132 bottom-to-top; 1 afterwards; 0 before S09."""
    s9 = _shots.SHOTS["S09"]
    if f < s9.f0 + 96:
        return 0.0
    if f > s9.f0 + 132:
        return 1.0
    return (f - (s9.f0 + 96)) / 36.0


def crack_z(f):
    """Golden cracks glow where z < crack_z(f) (S16, rising from the gate at 120 m/s)."""
    if f < S16_CRACK_START:
        return -10000.0
    return min(440.0, 20.0 + 120.0 * (f - S16_CRACK_START) / FPS)


def froude(h):
    """Motion-time multiplier for a body of height h (human 1.8 m = 1)."""
    return math.sqrt(h / 1.8)


# ================================================================ armies (§5)
def ally_front_x(m):
    if m >= ALLY_MARCH_M:
        return ALLY_FRONT0
    return min(CONTACT_XY[0], ALLY_FRONT0 + ALLY_SPEED * (ALLY_MARCH_M - m) * 60.0)


def contact_m_at(y):
    """World minute at which the lines meet at lateral position y (spreads from Y=0)."""
    return CONTACT_M - abs(y) / CONTACT_SPREAD / 60.0


HALT_START = _shots.SHOTS["S12"].f0 + 24     # global 1537, King's raised hand
HALT_SPEED = 200.0


def halt_frame(x, y, side="faded"):
    """Global frame at which the halt wave reaches (x, y). Allies halt 0.5 s after."""
    d = math.hypot(x - KING_ROOT[0], y - KING_ROOT[1])
    f = HALT_START + d / HALT_SPEED * FPS
    return f + (12 if side == "ally" else 0)


# ================================================================ party choreography (§7)
def ria_xy(f):
    """Ria's ground position at a global frame (shots where the party is on screen)."""
    s = shot_of(f)
    lf = f - s.f0
    sid = s.id
    if sid == "S02":
        return (-990.0, -32.0)
    if sid == "S06":                     # running east along the burnt path, 6 m/s
        return (-260.0 + 6.0 * lf / FPS, 0.0)
    if sid == "S07":
        return (-38.0, -9.0)
    if sid == "S08":                     # walking into the plaza past the golem debris
        return (-28.0 + 1.5 * lf / FPS, -1.0)
    if sid == "S09":
        return (-10.0 + 0.5 * smoothstep(0, s.f1 - s.f0, lf), 0.0)
    if sid == "S10":                     # 1 m/s advance X -5 -> 0
        return (-5.0 + 1.0 * lf / FPS, 0.0)
    if sid == "S15":
        return (ria_dash_x(f), 0.0)
    return (0.0, 0.0)


S15_DASH = (_shots.SHOTS["S15"].f0 + 22, _shots.SHOTS["S15"].f0 + 46)  # 1895 -> 1919
S15_DASH_END_X = 50.5    # stops with Dawnedge against the staff
S15_CLASH = (51.5, 0.6, 3.0)   # blade meets the lowered staff here at S15 local f48 (global 1921)


def ria_dash_x(f):
    a, b = S15_DASH
    if f <= a:
        return 0.0
    if f >= b:
        return S15_DASH_END_X
    t = (f - a) / (b - a)
    # accelerate hard, near-constant 50 m/s, brake in the last frames
    return S15_DASH_END_X * smoothstep(0.0, 1.0, t * 0.92 + 0.04) if t < 1 else S15_DASH_END_X


def party_xy(name, f):
    """Stance position of a party member (Ria + offset), except where a shot overrides it."""
    rx, ry = ria_xy(f)
    sid = shot_of(f).id
    if sid == "S07" and name == "GOR":
        return S07_GOR_POS
    if sid == "S15" and name == "RIA":
        return (rx, ry)
    if sid == "S15":
        ox, oy = PARTY_OFFSETS[name]
        return (ox, oy)
    if sid == "S02":                     # facing the sun (west): mirror the stance
        ox, oy = PARTY_OFFSETS[name]
        return (rx - ox, ry - oy)
    ox, oy = PARTY_OFFSETS[name]
    if sid in ("S09", "S10", "S11", "S12") and name in STANCE_S09_S12:
        ox, oy = STANCE_S09_S12[name]
    return (rx + ox, ry + oy)


def party_heading(f):
    """Yaw in radians (0 = facing +X)."""
    return math.pi if shot_of(f).id == "S02" else 0.0


# ================================================================ terrain height (§2.2)
def _np(x):
    return np is not None and isinstance(x, np.ndarray)


def ground_z(x, y):
    """Ground height of the salt plain, canyon ring and Southspur. Accepts floats or numpy arrays.

    Plain: amplitude A(r) = clamp((r-150)/450, 0, 1) * 1.0 m, wavelength ~400 m (slope <= 0.9 deg),
    flat inside r < 150 (plaza) and on the mesa. Canyon ring around (395, 0): r 260..330, floor -180,
    10 m-wide walls. Southspur: plateau top z=30 with 5.3 m cliffs and an 8 m ramp running south.
    The bridge deck (z=0) and plaza paving are separate objects at z=0.
    """
    use_np = _np(x) or _np(y)
    if use_np:
        sin, hypot, clip, mx, mn = np.sin, np.hypot, np.clip, np.maximum, np.minimum
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
    else:
        sin, hypot = math.sin, math.hypot
        clip = lambda a, lo, hi: _clamp(a, lo, hi)  # noqa: E731
        mx, mn = max, min
    k = 2 * math.pi / 400.0
    r = hypot(x, y)
    A = clip((r - 150.0) / 450.0, 0.0, 1.0)
    n = (0.5 * sin(k * (0.83 * x + 0.56 * y) + 1.3) * sin(0.9 * k * (-0.56 * x + 0.83 * y) + 0.4)
         + 0.3 * sin(1.13 * k * (0.31 * x - 0.95 * y) + 2.1)
         + 0.2 * sin(0.87 * k * (0.97 * x + 0.24 * y) + 4.0))
    rc = hypot(x - CASTLE_C[0], y - CASTLE_C[1])
    # keep the canyon rim and the mesa flat
    A = A * clip((rc - CANYON["r_out"]) / 60.0, 0.0, 1.0)
    z = 0.85 * A * n          # keeps the plain slope <= ~0.9 deg (sun can be as low as 1.2 deg)
    q = clip(mn((rc - CANYON["r_in"]) / CANYON["wall"], (CANYON["r_out"] - rc) / CANYON["wall"]), 0.0, 1.0)
    z = z * (1.0 - q) + CANYON["floor"] * q
    sp = SOUTHSPUR
    dx = mx(abs(x - sp["cx"]) - sp["hx"], 0.0)
    dy = mx(abs(y - sp["cy"]) - sp["hy"], 0.0)
    spur = sp["top"] * clip(1.0 - hypot(dx, dy) / sp["cliff"], 0.0, 1.0)
    ramp_y0 = sp["cy"] - sp["hy"]                       # south edge of the plateau
    on_ramp = clip((sp["ramp_half_w"] - abs(x - sp["cx"])) * 4.0, 0.0, 1.0)
    ramp = sp["top"] * clip((y - (ramp_y0 - sp["ramp_len"])) / sp["ramp_len"], 0.0, 1.0) \
        * clip((ramp_y0 + 1.0 - y) * 1e3, 0.0, 1.0) * on_ramp
    lift = mx(spur, ramp)                      # spur/ramp only ever raise the ground
    if use_np:
        return np.where(lift > 0.0, np.maximum(z, lift), z)
    return max(z, lift) if lift > 0.0 else z


# ================================================================ persistent events (R4)
def build_events():
    """Everything that, once it happened, stays at the same coordinates in later shots.
    'frame' is the global frame from which the trace exists."""
    S = _shots.SHOTS
    return {
        "burnt_path": dict(frame=S["S04"].f0 + 24, x0=BURNT_PATH["x0"], x1=BURNT_PATH["x1"],
                           half_w=BURNT_PATH["half_w"], sweep_end=S["S04"].f0 + 104),
        "golem_debris": dict(frame=S["S07"].f0 + 114, settled=S["S07"].f0 + 114 + 46, **GOLEM_DEBRIS),
        "scorch_s14": dict(frame=S["S14"].f0 + 16, end=S["S14"].f0 + 40,
                           p0=S14_SCORCH[0], p1=S14_SCORCH[1]),
        "footprints_s15": dict(frame=S15_DASH[0], end=S15_DASH[1], spacing=2.5,
                               x0=0.0, x1=S15_DASH_END_X, y=0.0),
        "drain": dict(frame=contact_frame(), x_start=CLOAK_FRONT_X, y=0.0, width=1.2,
                      rate=DRAIN_RATE),
        "seams_lit": dict(frame=SEAM_START),
        "gate_lit": dict(frame=GATE_LIGHT_FRAME),
        "halt": dict(frame=HALT_START, speed=HALT_SPEED, origin=KING_ROOT[:2]),
        "strike": dict(frame=S15_STRIKE),
    }


def happened(name, f):
    return f >= build_events()[name]["frame"]


# ================================================================ S04 beams, S15 arrow and censer
S04_SWEEP = (_shots.SHOTS["S04"].f0 + 24, _shots.SHOTS["S04"].f0 + 104)   # 409 -> 489
S04_SWEEP_X = (-7.0, -347.0)        # 102 m/s along Y=0, spots cover |Y| <= 12


def beam_front_x(f):
    """X of the dish-beam spot row during the S04 sweep, None outside it."""
    a, b = S04_SWEEP
    if f < a or f > b:
        return None
    return lerp(S04_SWEEP_X[0], S04_SWEEP_X[1], (f - a) / (b - a))


def burned_frame(x, y):
    """Global frame at which a point on the burnt path is hit by the sweep (None if outside)."""
    if abs(y) > BURNT_PATH["half_w"] or not (S04_SWEEP_X[1] <= x <= S04_SWEEP_X[0]):
        return None
    a, b = S04_SWEEP
    return a + (S04_SWEEP_X[0] - x) / (S04_SWEEP_X[0] - S04_SWEEP_X[1]) * (b - a)


S15_ARROW = dict(f_shoot=_shots.SHOTS["S15"].f0, f_cut=_shots.SHOTS["S15"].f0 + 22,
                 start=(-3.0, 2.6, 1.45), hit=(51.02, 2.18, 5.97))  # chain link 10 at f1895 (censer swung 8.4 deg)
S15_CENSER_LAND = _shots.SHOTS["S15"].f0 + 42                         # 3.4 m fall, lands at local f42


def censer_angle(f):
    """Censer swing angle in radians about the X axis (swings in the Y-Z plane), 12 deg amplitude.
    Uses world time so it is continuous inside a shot."""
    t = t_world(m_at(f))
    return math.radians(12.0) * math.sin(2 * math.pi * t / CENSER_PERIOD)


def ward_on(f):
    """True while a ward arc is lit: 0.3 s around each swing extreme (every half period)."""
    if f >= S15_ARROW["f_cut"]:
        return False
    t = t_world(m_at(f))
    half = CENSER_PERIOD / 2.0
    phase = (t - CENSER_PERIOD / 4.0) % half          # extremes at T/4 + k*T/2
    return phase < 0.15 or phase > half - 0.15


# ================================================================ Blender helpers
PROPS = ("m", "tw", "sun_e", "sun_S", "sun_T", "v", "G", "pulse", "pulse_spire", "pulse_head",
         "fire_share", "charge", "drain_x", "seam_z", "crack_z", "terminator_h", "halt_t")


def props_at(f):
    m = m_at(f)
    dx = drain_at(f)
    return {
        "m": m,
        "tw": t_world(m),
        "sun_e": e(m),
        "sun_S": sun_energy(m),
        "sun_T": sun_temp(m),
        "v": v(m),
        "G": ground_G(m),
        "pulse": pulse(f, "gate"),
        "pulse_spire": pulse(f, "spire"),
        "pulse_head": pulse(f, "head"),
        "fire_share": fire_share(m),
        "charge": charge_at(f),
        "drain_x": 99.0 if dx is None else dx,
        "seam_z": seam_z(f),
        "crack_z": crack_z(f),
        "terminator_h": terminator_h(m),
        "halt_t": (f - HALT_START) / FPS if f >= HALT_START else -1.0,
    }


def key_series(idblock, data_path, f0, f1, fn, index=-1):
    """Insert one LINEAR keyframe per frame f0..f1 with value fn(f)."""
    import core
    for f in range(f0, f1 + 1):
        val = fn(f)
        if data_path.startswith('["'):          # custom property
            idblock[data_path[2:-2]] = val
        elif index >= 0:
            idblock.path_resolve(data_path)[index] = val
        else:
            _set_path(idblock, data_path, val)
        idblock.keyframe_insert(data_path, frame=f, index=index)
    core.set_interp(idblock, "LINEAR", data_path)


def _set_path(idblock, data_path, val):
    if "." in data_path:
        owner_path, attr = data_path.rsplit(".", 1)
        setattr(idblock.path_resolve(owner_path), attr, val)
    else:
        setattr(idblock, data_path, val)


def bake_props(scene, f0, f1):
    """Key every wc_* scene property once per frame (LINEAR). Shaders read them with an
    Attribute node (type VIEW_LAYER, name 'wc_<prop>'); lights may use drivers or key_series."""
    import core
    for f in range(f0, f1 + 1):
        p = props_at(f)
        for k in PROPS:
            scene["wc_" + k] = float(p[k])
            scene.keyframe_insert(f'["wc_{k}"]', frame=f)
    core.set_interp(scene, "LINEAR", '["wc_')


# ================================================================ self-check
def checks():
    S = _shots.SHOTS
    out = []

    def chk(name, got, want, tol):
        ok = abs(got - want) <= tol
        out.append((ok, f"{name}: {got:.4f} (want {want} ±{tol})"))

    chk("m_c", M_C, 2.357, 0.001)
    out.append((contact_frame() == S["S11"].f1, f"contact frame {contact_frame()} == S11 last frame ({S['S11'].f1})"))
    s11 = S["S11"]
    gap0 = CLOAK_FRONT_X - shadow_length(RIA_HEAD, m_at(s11.f0))
    gap1 = CLOAK_FRONT_X - shadow_length(RIA_HEAD, m_at(s11.f1))
    chk("S11 gap start", gap0, 0.96, 0.03)
    chk("S11 gap at last frame", gap1, 0.0, 0.01)
    # only Ria's head shadow may reach the hem by the contact (S09-S12 stance)
    for nm in ("GOR", "SIE", "INE"):
        px = party_xy(nm, contact_frame())[0]
        h = {"GOR": 1.35}.get(nm, PARTY_HEIGHT[nm])          # Gorvan kneels (head ~1.3 m)
        tip = px + shadow_length(h, M_C)
        out.append((tip < CLOAK_FRONT_X - 0.5, f"{nm} shadow tip at contact {tip:.2f} < {CLOAK_FRONT_X - 0.5}"))
    s14 = S["S14"]
    chk("S14 v start", v(m_at(s14.f0)), 0.288, 0.003)
    chk("S14 v end", v(m_at(s14.f1 + 1, "S14")), 0.233, 0.003)
    s16 = S["S16"]
    chk("S16 h start", terminator_h(m_at(s16.f0)), 258.0, 0.3)
    chk("S16 h end", terminator_h(m_at(s16.f1 + 1, "S16")), 263.7, 0.3)
    chk("S15 m at f48", m_at(S["S15"].f0 + 48), 0.0, 0.0005)
    chk("drain at S15 f48", drain_at(S["S15"].f0 + 48), 0.29, 0.05)
    chk("censer period", CENSER_PERIOD, 3.475, 0.01)
    chk("sun energy m=24", sun_energy(24), 22.7, 0.1)
    chk("sun energy m=2.6", sun_energy(2.6), 24.3, 0.15)
    chk("charge S06 pause", charge(10.98), 0.44, 0.01)
    chk("charge S08", charge(S["S08"].m0), 0.57, 0.01)
    chk("charge S11", charge(S["S11"].m0), 0.70, 0.01)
    chk("charge S14 start", charge(S["S14"].m0), 0.76, 0.01)
    chk("S10 shadow start", shadow_length(RIA_HEAD, S["S10"].m0), 47.8, 0.1)
    chk("seam z at f133", seam_z(133), 70.0, 0.5)
    chk("crack passes terminator ~S16 f72", crack_z(S["S16"].f0 + 72), 260.0, 2.0)
    chk("King fire shadow length", KING_HEIGHT * 160.0 / (GATE_FIRE[2] - KING_HEIGHT), 90.0, 0.1)
    chk("halt reaches -347 (s)", (halt_frame(-347, 0) - HALT_START) / FPS, 2.0, 0.05)
    chk("ally front at contact", ally_front_x(CONTACT_M), -347.0, 1.5)
    # monotonic m across shots
    ms = [(s.m0, m_at(s.f1, s.id)) for s in S.values()]
    mono = all(ms[i][1] >= ms[i + 1][0] for i in range(len(ms) - 1))
    out.append((mono, "m decreases across shots"))
    return out


if __name__ == "__main__":
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    bad = 0
    for ok, msg in checks():
        bad += not ok
        print(("ok   " if ok else "FAIL ") + msg)
    print(f"{bad} failed")
    sys.exit(1 if bad else 0)

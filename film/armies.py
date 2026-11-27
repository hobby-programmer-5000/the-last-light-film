"""film/armies.py — both armies (BIBLE §5): Sunward Compact and the Faded, golems, deaths, ash heaps.

Deterministic and handler-free:
  * A numpy crowd MODEL (build/cache/armies/model_v<N>_{A,F}.npz) gives every agent a piecewise-linear
    world-time path (breakpoints), a state per path segment and override times (combat, burn, death, halt).
  * Per shot the model is cut to the shot window (build/cache/armies/<shot>_v<N>.npz): up to three linear
    segments per agent plus override times in shot seconds, baked as point attributes.
  * The Geometry Nodes group ARM_CrowdAgent evaluates position / pose / state from Scene Time
    (in-shot seconds = (frame - F0)/24), takes z from the same height function as clock.ground_z (the plain
    term, rebuilt in nodes and checked against clock.ground_z per point; no raycasts), picks a posed mesh from
    the pose bank (Collection Info + Pick Instance). r4 (motion review): frustum culling (shadow tips included)
    and the near / mid / far LOD split by projected pixel size are computed ONCE per shot in Python (shot_lod:
    union over every frame of the shot camera), so each object's instance set is constant through the shot,
    and every instance carries a stable 'id' (the agent index) that EEVEE's motion blur keys on. Heaps and
    ash cards are their own objects (ARM_F_Heap*, ARM_F_Ash*): never deleted per frame, no shadow casting.
  * Pose playback is tied to ground speed (cycles = distance / stride) and the instance is held in place for
    the duration of each pose (motion compensation), so a planted foot does not slide; r4: only for agents
    the shot sees >= ~48-96 px tall (CW), and never longer than the current path segment (no backward steps).
  * Golems are rigid boulder objects keyed per frame from an FK/IK rig (Froude-scaled timing).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

import clock
import shots

try:  # Blender side (the model part also runs in plain numpy for offline checks)
    import bpy
    import bmesh
    from mathutils import Matrix, Vector, Euler, Quaternion, noise as mnoise
    import core
except ImportError:  # pragma: no cover
    bpy = None
    from types import SimpleNamespace as _NS  # noqa: F401

VERSION = 18
FPS = 24
BIG = 1.0e6
TAU = 2.0 * math.pi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "build", "cache", "armies")


def _seed(name):
    h = 2166136261
    for ch in ("armies:" + name).encode():
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    return (h + 0x5E1A) & 0xFFFFFFFF


def log(msg):
    print(f"[armies] {msg}", flush=True)


# ====================================================================== kinds / states
INF, PIKE, CAV, STD, CREW, FLAG, FLAGC = 0, 1, 2, 3, 4, 5, 6
THRALL, HOUND, HEAP, ASH = 10, 11, 12, 13
KIND_NAME = {INF: "inf", PIKE: "pike", CAV: "cav", STD: "std", CREW: "crew", FLAG: "flag", FLAGC: "flag",
             THRALL: "thrall", HOUND: "hound", HEAP: "heap", ASH: "ash"}
IDLE, WALK, RUN, CLIMB, CLAW, COMBAT, GALLOP, STAGGER, HALT, WAVE, STILL, FALL = range(12)

# overhead-shield tilt sets (deg toward the sun) for the S02 shield wall: 14 +- 4 deg (r3)
SHIELD_TILTS = (10.0, 12.7, 15.3, 18.0)
N_TILT = len(SHIELD_TILTS)
N_OVER = 12                      # walk-cycle poses per tilt set

# pose banks: (kind, label, count). Order = order in the bank collection (KO offsets).
ALLY_BANK = [
    (INF, "march", 12), (INF, "raise", 4), (INF, "over", N_OVER * N_TILT), (INF, "fight", 6), (INF, "halt", 2),
    (PIKE, "march", 12), (PIKE, "level", 2), (PIKE, "halt", 1),
    (CAV, "gallop", 8), (CAV, "idle", 2), (CAV, "melee", 4),
    (STD, "march", 12), (STD, "halt", 2),
    (CREW, "stand", 2), (CREW, "work", 2),
    (FLAG, "wave", 8),
]
FADED_BANK = [
    (THRALL, "climb", 6), (THRALL, "walk", 10), (THRALL, "run", 8), (THRALL, "claw", 6), (THRALL, "halt", 2),
    (THRALL, "stag", 1), (THRALL, "fall", 1),
    (HOUND, "run", 8), (HOUND, "claw", 2), (HOUND, "idle", 2), (HOUND, "halt", 1), (HOUND, "stag", 1),
    (HEAP, "heap", 3), (ASH, "ash", 3),
]


def _bank_index(bank):
    """{(kind,label): (local_base, count)} and {kind: KO}."""
    ko, lab = {}, {}
    pos = 0
    kind_start = {}
    for kind, label, n in bank:
        kind_start.setdefault(kind, pos)
        lab[(kind, label)] = (pos - kind_start[kind], n)
        pos += n
    for k, v in kind_start.items():
        ko[k] = v
    return lab, ko, pos


A_LAB, A_KO, A_TOTAL = _bank_index(ALLY_BANK)
F_LAB, F_KO, F_TOTAL = _bank_index(FADED_BANK)
A_KO[FLAGC] = A_KO[FLAG]
A_LAB.update({(FLAGC, "wave"): A_LAB[(FLAG, "wave")]})

ALLY_STRIDE = 1.5       # m per walk cycle
PIKE_STRIDE = 1.5
CAV_STRIDE = 6.0
THRALL_WALK = 1.9
THRALL_RUN = 3.0
HOUND_STRIDE = 3.2

# state -> (label, cycles per metre, cycles per second)
SP = {
    INF: {WALK: ("march", 1 / ALLY_STRIDE, 0), IDLE: ("halt", 0, 0), COMBAT: ("fight", 0, 1.1),
          HALT: ("halt", 0, 0), GALLOP: ("march", 1 / ALLY_STRIDE, 0)},
    PIKE: {WALK: ("march", 1 / PIKE_STRIDE, 0), IDLE: ("halt", 0, 0), COMBAT: ("level", 0, 0.4),
           HALT: ("halt", 0, 0)},
    STD: {WALK: ("march", 1 / ALLY_STRIDE, 0), IDLE: ("halt", 0, 0), COMBAT: ("halt", 0, 0),
          HALT: ("halt", 0, 0)},
    CREW: {IDLE: ("work", 0, 0.0), HALT: ("stand", 0, 0), COMBAT: ("work", 0, 0)},
    CAV: {GALLOP: ("gallop", 1 / CAV_STRIDE, 0), WALK: ("gallop", 1 / CAV_STRIDE, 0), IDLE: ("idle", 0, 0),
          COMBAT: ("melee", 0, 0.9), HALT: ("idle", 0, 0)},
    FLAG: {WAVE: ("wave", 0, 1.4)},
    FLAGC: {WAVE: ("wave", 0, 1.8)},
    THRALL: {CLIMB: ("climb", 0, 1.0), WALK: ("walk", 1 / THRALL_WALK, 0), RUN: ("run", 1 / THRALL_RUN, 0),
             CLAW: ("claw", 0, 1.2), IDLE: ("halt", 0, 0), HALT: ("halt", 0, 0), STAGGER: ("stag", 0, 0),
             FALL: ("fall", 0, 0), COMBAT: ("claw", 0, 1.2)},
    HOUND: {CLIMB: ("run", 0, 1.6), WALK: ("run", 1 / HOUND_STRIDE, 0), RUN: ("run", 1 / HOUND_STRIDE, 0),
            GALLOP: ("run", 1 / HOUND_STRIDE, 0), CLAW: ("claw", 0, 1.4), IDLE: ("idle", 0, 0),
            HALT: ("halt", 0, 0), STAGGER: ("stag", 0, 0), FALL: ("stag", 0, 0), COMBAT: ("claw", 0, 1.4)},
    HEAP: {STILL: ("heap", 0, 0)},
    ASH: {STILL: ("ash", 0, 0)},
}
LOCO = {WALK, RUN, GALLOP}
HT = {INF: 1.9, PIKE: 1.9, CAV: 2.6, STD: 1.9, CREW: 1.8, FLAG: 2.2, FLAGC: 2.2,
      THRALL: 2.1, HOUND: 1.3, HEAP: 0.9, ASH: 1.2}


def _lab(kind):
    return F_LAB if kind >= THRALL else A_LAB


def _ko(kind):
    return F_KO[kind] if kind >= THRALL else A_KO[kind]


def _state_params(kind, state):
    tab = SP[kind]
    if state not in tab:
        for alt in (IDLE, WAVE, STILL, WALK, RUN):
            if alt in tab:
                state = alt
                break
    label, cm, cs = tab[state]
    b, n = _lab(kind)[(kind, label)]
    return b, n, cm, cs, state in LOCO and cm > 0


# ====================================================================== world-time helpers
def tw_of_m(m):
    return (24.0 - m) * 60.0


def tw_of_frame(f):
    return tw_of_m(clock.m_at(f))


T_MARCH = tw_of_m(clock.ALLY_MARCH_M)                                       # 120 s
T_STOP = tw_of_m(clock.ALLY_MARCH_M - (clock.CONTACT_XY[0] - clock.ALLY_FRONT0) / (clock.ALLY_SPEED * 60.0))
T_RIM0, T_RIM1 = tw_of_m(clock.FADED_CROSS_M[0]), tw_of_m(clock.FADED_CROSS_M[1])   # 342, 450
X_ALLY = clock.CONTACT_XY[0]          # -347 ally front after the stop
X_FADED = X_ALLY + 1.2                # Faded front rank stands 1.2 m east of it
CREEP_GAP, CREEP_V = 19.0, 0.40       # the Faded hesitate 19 m short of the shield wall and creep in
S12 = shots.SHOTS["S12"]
T_S06 = tw_of_m(shots.SHOTS["S06"].m0)


def t_contact(y):
    return tw_of_m(clock.CONTACT_M - np.abs(y) / clock.CONTACT_SPREAD / 60.0)


def t_halt(x, y, side):
    d = np.hypot(np.asarray(x) - clock.KING_ROOT[0], np.asarray(y) - clock.KING_ROOT[1])
    f = clock.HALT_START + d / clock.HALT_SPEED * FPS + (12 if side == "ally" else 0)
    return tw_of_m(S12.m0 - (f - S12.f0) / 1440.0)


def yaw_to_plaza(x, y):
    return np.arctan2(clock.PLAZA_C[1] - np.asarray(y), clock.PLAZA_C[0] - np.asarray(x))


T_IMPACT = tw_of_frame(clock.CAVALRY["impact_frame"])          # 545 s
S04 = shots.SHOTS["S04"]


def t_burn_at(x):
    """World time at which the S04 spot row passes X (sweep -7 -> -347, global f409-489)."""
    a, b = clock.S04_SWEEP
    x0, x1 = clock.S04_SWEEP_X
    f = a + (x0 - np.asarray(x)) / (x0 - x1) * (b - a)
    return tw_of_m(S04.m0 - (f - S04.f0) / 1440.0)


# r3: G1's rubble is a low field (<= 1.2 m) in two patches flanking the axis, |y| 25.5-40, x -46..-15, so its
# S12 sun shadows (e = 1.82 deg) stay <= 38 m and end west of x = +12 (short of the King), and both the rubble
# and its shadows (which run due east, keeping their y) stay outside S10's top-down frame (Y +-24.9).
DEBRIS_FIELDS = ((-30.5, 32.75), (-30.5, -32.75))     # centres (x, y)   -> clock.GOLEM_DEBRIS
DEBRIS_HALF = (15.5, 7.25)                           # half extents (x, y): x -46..-15, |y| 25.5..40.0
DEBRIS_Y_IN = 25.4                                   # no piece reaches |y| < 25.4
DEBRIS_HMAX = 1.2
# crowd keep-out around the rubble (the crowd model was built with this box; kept so the model and its caches stay)
_KEEPOUT_FIELDS = ((-30.5, 31.2), (-30.5, -31.2))
_KEEPOUT_HALF = (15.5, 8.6)


def debris_hmax(x):
    """Top height allowed for a rubble piece at x: <= 1.2 m and its S12 shadow tip west of x = +12."""
    te = math.tan(math.radians(clock.e(shots.SHOTS["S12"].m0)))
    return np.minimum(DEBRIS_HMAX, (12.0 - np.asarray(x, float)) * te * 0.95)


def _in_debris(x, y, pad=0.0, fields=None, half=None):
    x = np.asarray(x)
    y = np.asarray(y)
    fields = DEBRIS_FIELDS if fields is None else fields
    half = DEBRIS_HALF if half is None else half
    out = np.zeros(np.broadcast(x, y).shape, bool)
    for (cx, cy) in fields:
        out |= (np.abs(x - cx) < half[0] + pad) & (np.abs(y - cy) < half[1] + pad)
    return out


def _excluded(x, y):
    """Party lanes and camera spots of S06-S09 (heaps are permanent, R4) + the golem debris channel."""
    x = np.asarray(x)
    y = np.asarray(y)
    bad = (x > -268) & (x < -212) & (np.abs(y - 0.3) < 5.2)                 # S06 run lane + camera
    for (px, py, r) in ((-38.0, -9.0, 3.0), (-29.0, -16.0, 3.0), (-40.0, -7.4, 2.5), (-41.0, -5.8, 2.5),
                        (-55.0, -10.0, 3.5)):                               # S07 party, Gorvan, camera
        bad |= np.hypot(x - px, y - py) < r
    bad |= (x > -40) & (x < -15) & (np.abs(y + 1.0) < 5.5)                  # S08 walk + crane
    bad |= np.hypot(x - clock.GOLEM_G1[0], y - clock.GOLEM_G1[1]) < 8.0       # golem G1 feet
    bad |= _in_debris(x, y, 1.5, _KEEPOUT_FIELDS, _KEEPOUT_HALF)            # rubble field (S07 on)
    bad |= (x > -13) & (np.abs(y) < 6.0)                                    # plaza approach (S09+)
    return bad


# ====================================================================== the crowd model
class Group:
    """Agents with K path breakpoints (world seconds) and override times."""
    K = 6

    def __init__(self, n):
        K = self.K
        self.n = n
        self.kind = np.zeros(n, np.int32)
        self.BT = np.tile(np.arange(K, dtype=np.float64) * 1.0 + 2 * BIG, (n, 1))
        self.BT[:, 0] = -BIG
        self.BP = np.zeros((n, K, 3))
        self.BS = np.zeros((n, K), np.int32)
        self.BW = np.zeros((n, K))
        self.BG = np.ones((n, K), bool)          # z snapped to the ground
        self.hidden_before = np.zeros(n, bool)   # agent appears at BT[:,0]
        self.t_cmb = np.full(n, BIG)
        self.s_cmb = np.full(n, COMBAT, np.int32)
        self.r_cmb = np.ones(n)
        self.t_halt = np.full(n, BIG)
        self.w_halt = np.zeros(n)
        self.s_halt = np.full(n, HALT, np.int32)
        self.t_burn = np.full(n, BIG)
        self.t_die = np.full(n, BIG)
        self.ash_fix = np.ones(n)                # final dissolve level (1 = gone, 0.5 = husk)
        self.t_raise = np.full(n, BIG)
        self.phase = np.zeros(n)
        self.rate = np.ones(n)
        self.scale = np.ones(n)
        self.rnd = np.zeros(n)
        self.var = np.zeros(n, np.int32)         # pose-bank variant (INF: overhead-shield tilt set)

    def set_path(self, i, times, pts, states, yaws, ground):
        k = len(times)
        self.BT[i, :k] = times
        self.BT[i, k:] = times[-1] + 1.0 + np.arange(self.K - k)
        self.BP[i, :k] = pts
        self.BP[i, k:] = pts[-1]
        self.BS[i, :k] = states
        self.BS[i, k:] = states[-1]
        self.BW[i, :k] = yaws
        self.BW[i, k:] = yaws[-1]
        self.BG[i, :k] = ground
        self.BG[i, k:] = ground[-1]

    @staticmethod
    def concat(groups):
        out = Group(sum(g.n for g in groups))
        for name, val in vars(out).items():
            if isinstance(val, np.ndarray):
                setattr(out, name, np.concatenate([getattr(g, name) for g in groups], axis=0))
        return out

    def save(self, path):
        np.savez_compressed(path, **{k: v for k, v in vars(self).items() if isinstance(v, np.ndarray)})

    @staticmethod
    def load(path):
        d = np.load(path)
        g = Group(len(d["kind"]))
        for k in d.files:
            setattr(g, k, d[k])
        return g

    def seg_index(self, t):
        t = np.broadcast_to(np.asarray(t, float), (self.n,))
        k = (self.BT <= t[:, None]).sum(1) - 1
        return np.clip(k, 0, self.K - 1)

    def pos(self, t, ground=True):
        t = np.broadcast_to(np.asarray(t, float), (self.n,))
        k = (self.BT <= t[:, None]).sum(1) - 1
        before = k < 0
        k = np.clip(k, 0, self.K - 1)
        k1 = np.clip(k + 1, 0, self.K - 1)
        idx = np.arange(self.n)
        ta, tb = self.BT[idx, k], self.BT[idx, k1]
        pa, pb = self.BP[idx, k], self.BP[idx, k1]
        span = np.where(tb > ta, tb - ta, 1.0)
        u = np.clip((t - ta) / span, 0.0, 1.0)
        u = np.where((k1 == k) | (tb >= BIG), 0.0, u)
        p = pa + (pb - pa) * u[:, None]
        p = np.where(before[:, None], self.BP[:, 0], p)
        if ground:
            g = self.BG[idx, k]
            p[g, 2] = clock.ground_z(p[g, 0], p[g, 1])
        return p


def _rng(name):
    return np.random.default_rng(_seed(name))


# ---------------------------------------------------------------------- allies
CENTRAL_Y = (-204.0, -122.4, -40.8, 40.8, 122.4, 204.0)
PIKE_Y = (-122.4, 0.0, 122.4)
WING_Y = (300.0, 380.0, 460.0, 540.0, -300.0, -380.0, -460.0, -540.0)
SPACING = 1.6


def _ally_blocks():
    out = []
    for y in CENTRAL_Y:
        out.append(("inf", 0.0, y, True))
    for y in PIKE_Y:
        out.append(("pike", 48.0, y, False))
    for y in WING_Y:
        out.append(("wing", 0.0, y, True))
    return out


def build_allies():
    rng = _rng("allies")
    rows = []
    for bi, (rule, xoff, yc, front) in enumerate(_ally_blocks()):
        bphase = rng.random()
        # the north wing block at Y=300 closes its files (1.3 m) to open a lane for the cavalry wedge
        sy = 1.3 if (rule == "wing" and yc == 300.0) else SPACING
        yc_ = yc + (SPACING - sy) * 9.5 if sy != SPACING else yc
        jit = 0.3 if sy == SPACING else 0.2      # r3: +-0.3 m so the blocks stop reading as pin grids
        for r in range(20):
            for c in range(20):
                kind = INF
                if rule == "pike" or (rule == "wing" and r % 3 == 2):
                    kind = PIKE
                dx = xoff + r * SPACING + rng.uniform(-jit, jit)
                y = yc_ + (c - 9.5) * sy + rng.uniform(-jit, jit)
                rows.append((kind, dx, y, r, front, bphase, bi))
        cols = (3, 9, 15) if rule == "inf" else (5, 13)
        for c in cols:   # standard bearers in the grid gaps (40 in all)
            rows.append((STD, xoff + 3.5 * SPACING, yc_ + (c - 9.0) * sy, 3, False, bphase, bi))
    n = len(rows)
    g = Group(n)
    kind = np.array([r[0] for r in rows], np.int32)
    dx = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows])
    row = np.array([r[3] for r in rows])
    front = np.array([r[4] for r in rows])
    bph = np.array([r[5] for r in rows])
    g.kind[:] = kind
    x0 = clock.ALLY_FRONT0 - dx
    x1 = X_ALLY - dx
    # the inner corners of the two centre blocks face the gap the Faded pour into at (-347, 0)
    corner = (np.abs(y) < 30.0) & (row < 4) & (kind == INF)
    w_end = np.where(corner, -np.sign(y) * 0.55, 0.0)
    hj = np.radians(rng.uniform(-6.0, 6.0, n))          # r3: heading jitter +-6 deg
    for i in range(n):
        g.set_path(i, [-BIG, T_MARCH, T_STOP], [(x0[i], y[i], 0), (x0[i], y[i], 0), (x1[i], y[i], 0)],
                   [IDLE, WALK, IDLE], [hj[i], hj[i], w_end[i] + hj[i]], [True, True, True])
    # r3: pose phase offset per soldier (blocks march loosely in step, not as one stamped grid)
    g.phase[:] = (bph + rng.uniform(-0.3, 0.3, n)) % 1.0
    g.scale[:] = rng.uniform(0.96, 1.04, n)                # height +-4 %
    g.rnd[:] = rng.random(n)
    fr = front & (row < 2) & (kind != STD)
    g.t_cmb[fr] = t_contact(y[fr]) + rng.random(fr.sum()) * 1.2
    g.t_cmb[corner] = t_contact(0.0) + 0.6 + rng.random(corner.sum()) * 1.5
    g.r_cmb[:] = 1.0 + rng.normal(0, 0.12, n)
    g.t_halt[:] = t_halt(x1, y, "ally") + rng.random(n) * 0.3
    g.w_halt[:] = yaw_to_plaza(x1, y) + hj * 0.7
    # S02 shield raise, back rows first (0.15 s per row)
    t02 = tw_of_m(shots.SHOTS["S02"].m0)
    inf = kind == INF
    g.t_raise[inf] = t02 + 0.8 + (19 - row[inf]) * 0.15 + rng.random(inf.sum()) * 0.12
    # r3: overhead shield tilt 14 +- 4 deg toward the sun: three tilt sets in the pose bank (10/14/18 deg)
    g.var[:] = rng.integers(0, N_TILT, n)
    return g


def _cav_path():
    c = clock.CAVALRY
    W = [np.array(c["start"]), np.array(c["via"]), np.array(c["impact"])]
    d2 = (W[2] - W[1]) / np.linalg.norm(W[2] - W[1])
    W.append(W[2] + d2 * 60.0)
    L = np.cumsum([0.0] + [np.linalg.norm(W[i + 1] - W[i]) for i in range(3)])
    return W, L


def _path_at(W, L, s):
    s = np.asarray(s, float)
    i = np.clip(np.searchsorted(L, s, side="right") - 1, 0, len(W) - 2)
    a, b = np.array(W)[i], np.array(W)[i + 1]
    seg = (b - a) / np.linalg.norm(b - a, axis=-1, keepdims=True)
    p = a + seg * (s - L[i])[..., None]
    nrm = np.stack([-seg[..., 1], seg[..., 0]], -1)
    return p, nrm, seg


CAV_SPEED = clock.CAVALRY["speed"]
CAV_AFTER = (5.0, 5.5)        # after the impact: 5 s at 5.5 m/s average, then melee


def build_cavalry():
    rng = _rng("cavalry")
    W, L = _cav_path()
    s_imp = L[2]
    t_dep = T_IMPACT - s_imp / CAV_SPEED
    offs = []
    for w, a0 in enumerate((0.0, 118.0)):
        left, k = 200, 0
        while left > 0:
            m = min(k + 1, 7, left)
            for j in range(m):
                offs.append((w, a0 + k * 3.4, (j - (m - 1) / 2.0) * 2.5, k))
            left -= m
            k += 1
    n = len(offs)
    g = Group(n)
    g.kind[:] = CAV
    a = np.array([o[1] for o in offs]) + rng.normal(0, 0.3, n)
    b = np.array([o[2] for o in offs]) + rng.normal(0, 0.3, n)
    rowk = np.array([o[3] for o in offs])
    t_stop = T_IMPACT + CAV_AFTER[0]
    s_stop = s_imp + CAV_AFTER[0] * CAV_AFTER[1]

    def where(s):
        p, nrm, seg = _path_at(W, L, s)
        return p + nrm * b[:, None], np.arctan2(seg[:, 1], seg[:, 0])

    s0 = -a
    t_via = t_dep + (L[1] + a) / CAV_SPEED
    p0, y0 = where(s0)
    pv, yv = where(L[1] + 0.0 * a)
    pi_, yi = where(s_imp - a)
    ps, ys = where(s_stop - a)
    for i in range(n):
        g.set_path(i, [-BIG, t_dep, t_via[i], T_IMPACT, t_stop],
                   [(*p0[i], 0), (*p0[i], 0), (*pv[i], 0), (*pi_[i], 0), (*ps[i], 0)],
                   [IDLE, GALLOP, GALLOP, GALLOP, IDLE], [y0[i], y0[i], yi[i], yi[i], yi[i]], [True] * 5)
    g.phase[:] = rng.random(n)
    g.scale[:] = rng.normal(1.0, 0.03, n)
    g.rnd[:] = rng.random(n)
    front = rowk < 7
    g.t_cmb[front] = t_stop + rng.random(front.sum())
    g.r_cmb[:] = 1.0 + rng.normal(0, 0.15, n)
    g.t_halt[:] = t_halt(ps[:, 0], ps[:, 1], "ally") + rng.random(n) * 0.3
    g.w_halt[:] = yaw_to_plaza(ps[:, 0], ps[:, 1])
    return g


def build_crew():
    """72 dish crew on the Southspur: hands along the rear (south) lip and at the plateau's west and east
    ends, all outside the S04 camera's view cone (camera at (-150, -318) looks north between the dishes)."""
    rng = _rng("crew")
    sp = clock.SOUTHSPUR
    pts = []
    cand = np.linspace(sp["cx"] - sp["hx"] + 3, sp["cx"] + sp["hx"] - 3, 64)
    cand = cand[np.abs(cand + 150.0) > 16.0]
    cand = cand[np.round(np.linspace(0, len(cand) - 1, 36)).astype(int)]
    for x in cand:
        pts.append((x + rng.normal(0, 0.4), sp["cy"] - sp["hy"] + 2.5 + rng.random() * 1.5, math.pi / 2))
    for end in (-1.0, 1.0):
        for k in range(18):
            x = sp["cx"] + end * (sp["hx"] - 2.5 - rng.random() * 3.0)
            y = sp["cy"] - sp["hy"] + 4.0 + k * 2.3 + rng.normal(0, 0.3)
            pts.append((x, y, math.pi / 2 + end * 0.4))
    pts = np.array(pts)
    n = len(pts)
    g = Group(n)
    g.kind[:] = CREW
    for i in range(n):
        g.set_path(i, [-BIG], [(pts[i, 0], pts[i, 1], sp["top"])], [IDLE], [pts[i, 2] + rng.normal(0, 0.3)],
                   [False])
    g.phase[:] = rng.random(n)
    g.scale[:] = rng.normal(1.0, 0.035, n)
    g.rnd[:] = rng.random(n)
    g.t_halt[:] = t_halt(pts[:, 0], pts[:, 1], "ally")
    g.w_halt[:] = yaw_to_plaza(pts[:, 0], pts[:, 1])
    return g


def flags_for(g, idx, flag_kind, offset):
    """Flag agents riding on standard bearers (same path, yaw from the apparent wind, waving)."""
    f = Group(len(idx))
    f.kind[:] = flag_kind
    f.BT[:] = g.BT[idx]
    f.BP[:] = g.BP[idx]
    f.BP[:, :, 0] += offset[0]
    f.BP[:, :, 1] += offset[1]
    f.BG[:] = g.BG[idx]
    f.BS[:] = WAVE
    f.BW[:] = 0.0
    f.hidden_before[:] = g.hidden_before[idx]
    f.phase[:] = g.rnd[idx]
    f.rate[:] = 0.85 + 0.3 * g.phase[idx]
    f.rnd[:] = g.rnd[idx]
    return f


# ---------------------------------------------------------------------- the Faded
CANYON_C = np.array(clock.CASTLE_C)
R_RIM = clock.CANYON["r_out"]


def _rim(theta_deg, r):
    th = np.radians(theta_deg)
    return CANYON_C[0] + r * np.cos(th), CANYON_C[1] + r * np.sin(th)


CREST = (6.0, 1.6, -1.3)     # r3: climb 6 s up the wall, then 1.6 s hauling over the lip from z=-1.3 (head
                             # and arms above the edge) so the spill reads as figures climbing over it


def _crest_pts(theta, t_rim):
    xa, ya = _rim(theta, R_RIM - 0.9)
    xb, yb = _rim(theta, R_RIM - 0.4)
    return [t_rim - CREST[0], t_rim - CREST[1]], [(xa, ya, -9.0), (xb, yb, CREST[2])]


def _field2(x, y, wl, seed, n=7):
    """Smooth random field (sum of plane waves, wavelength ~wl m), roughly N(0, 0.5)."""
    r = np.random.default_rng(_seed(f"field{seed}"))
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    out = np.zeros(np.broadcast(x, y).shape)
    for _ in range(n):
        a = r.random() * TAU
        k = TAU / (wl * (0.7 + 0.6 * r.random()))
        out += np.cos(k * (np.cos(a) * x + np.sin(a) * y) + r.random() * TAU)
    return out * math.sqrt(2.0 / n) * 0.5


def _climb_path(theta, t_rim, t_end, p_end, end_state, end_yaw, run_state):
    """Breakpoints: climb up the canyon's outer wall, haul over the lip, run to p_end."""
    xc, yc = _rim(theta, R_RIM + 1.5)
    yaw_out = math.radians(theta)
    yaw_run = math.atan2(p_end[1] - yc, p_end[0] - xc)
    t_, p_ = _crest_pts(theta, t_rim)
    times = t_ + [t_rim, t_end]
    pts = p_ + [(xc, yc, 0.0), p_end]
    states = [CLIMB, CLIMB, run_state, end_state]
    yaws = [yaw_out, yaw_out, yaw_run, end_yaw]
    ground = [False, False, True, True]
    return times, pts, states, yaws, ground


def _run_state(kind, speed):
    if kind == HOUND:
        return GALLOP
    return RUN if speed > 2.6 else WALK


def _spur_box_dist(x, y, margin=0.0):
    sp = clock.SOUTHSPUR
    dx = np.maximum(np.abs(x - sp["cx"]) - sp["hx"], 0.0)
    dy = np.maximum(np.abs(y - sp["cy"]) - sp["hy"], 0.0)
    return np.hypot(dx, dy) - margin


def _seg_hits_spur(ax, ay, bx, by, margin=14.0):
    u = np.linspace(0.0, 1.0, 48)
    return bool((_spur_box_dist(ax + (bx - ax) * u, ay + (by - ay) * u) < margin).any())


def _spur_detour(ax, ay, bx, by, margin=3.0):
    sp = clock.SOUTHSPUR
    best = None
    for sx in (-1, 1):
        for sy in (-1, 1):
            wx = sp["cx"] + sx * (sp["hx"] + 12.0)
            wy = sp["cy"] + sy * (sp["hy"] + 12.0)
            if _seg_hits_spur(ax, ay, wx, wy, margin) or _seg_hits_spur(wx, wy, bx, by, margin):
                continue
            L = math.hypot(wx - ax, wy - ay) + math.hypot(bx - wx, by - wy)
            if best is None or L < best[0]:
                best = (L, wx, wy)
    return None if best is None else best[1:]


N_THRALL, N_HOUND = 6400, 400
N_VAN_T, N_VAN_H = 700, 120
N_SPUR = 600
N_MOUTH = 60
N_WALL = 480


def build_faded():
    rng = _rng("faded")
    groups = []

    # ---------------- vanguard: charges straight down the axis and is caught by the S04 sweep
    nv = N_VAN_T + N_VAN_H
    pts = []
    while len(pts) < nv:
        x = -12.0 - 290.0 * rng.random() ** 1.25
        y = rng.normal(0, 7.0)
        if abs(y) > 16.0 or _excluded(x, y):
            continue
        if abs(y) > clock.BURNT_PATH["half_w"] and -62.0 < x < -12.0:
            continue
        pts.append((x, y))
    pts = np.array(pts)
    g = Group(nv)
    g.kind[:N_VAN_T] = THRALL
    g.kind[N_VAN_T:] = HOUND
    tb = t_burn_at(pts[:, 0])
    for i in range(nv):
        th = 180.0 + rng.normal(0, 1.6)
        xc, yc = _rim(th, R_RIM + 1.5)
        dist = math.hypot(pts[i, 0] - xc, pts[i, 1] - yc)
        sp = (5.2 if g.kind[i] == HOUND else 4.4) + rng.random() * 1.2
        sp = max(sp, dist / max(1.0, tb[i] - (T_RIM0 - 2.0)))
        t_rim = tb[i] - dist / sp
        yaw_end = math.atan2(pts[i, 1] - yc, pts[i, 0] - xc)
        z = float(clock.ground_z(pts[i, 0], pts[i, 1]))
        g.set_path(i, *_climb_path(th, t_rim, tb[i], (pts[i, 0], pts[i, 1], z), STAGGER, yaw_end,
                                   _run_state(g.kind[i], sp)))
    g.hidden_before[:] = True
    g.t_burn[:] = tb
    husk = np.abs(pts[:, 1]) > clock.BURNT_PATH["half_w"]
    g.t_die[:] = tb                         # frozen at the hit; dissolve starts 1.5 s later (DL)
    g.ash_fix[husk] = 0.5                   # grazed by the beam edge: half-dissolved statues (R4)
    g.phase[:] = rng.random(nv)
    groups.append(g)

    # ---------------- Southspur ring: 600 cling below the cliffs
    sp_ = clock.SOUTHSPUR
    ring = []
    while len(ring) < N_SPUR:
        x = sp_["cx"] + (rng.random() * 2 - 1) * (sp_["hx"] + 16)
        y = sp_["cy"] + (rng.random() * 2 - 1) * (sp_["hy"] + 16)
        d = float(_spur_box_dist(x, y))
        if d < 0.2 or d > 13.0:
            continue
        if y < sp_["cy"] - sp_["hy"] + 1 and abs(x - sp_["cx"]) < 9.0:     # keep the ramp clear
            continue
        climber = len(ring) < 150
        if climber != (d < 5.3):
            continue
        ring.append((x, y, d))
    ring = np.array(ring)
    g = Group(N_SPUR)
    g.kind[:] = THRALL
    for i in range(N_SPUR):
        x, y, d = ring[i]
        qx = np.clip(x, sp_["cx"] - sp_["hx"], sp_["cx"] + sp_["hx"])
        qy = np.clip(y, sp_["cy"] - sp_["hy"], sp_["cy"] + sp_["hy"])
        face = math.atan2(qy - y, qx - x)
        if d < 5.3:                                      # on the cliff face, body 0.4 m off the rock
            z = sp_["top"] * (1.0 - max(0.0, d - 0.4) / sp_["cliff"])
            z = min(z, 13.0)
            st = CLIMB
        else:
            z = 0.0
            st = CLAW
        th = rng.uniform(200.0, 236.0)
        xc, yc = _rim(th, R_RIM + 1.5)
        # run target: the cliff foot (5.8 m out) for climbers, the clawing spot otherwise; the run keeps
        # off the cliff skirt (clock.ground_z rises within 5.3 m of the plateau box)
        if st == CLIMB:
            tx, ty = x - math.cos(face) * (5.8 - d), y - math.sin(face) * (5.8 - d)
        else:
            tx, ty = x, y
        dt_ = float(_spur_box_dist(tx, ty))
        mg = min(5.5, dt_ - 0.1)
        wp = None
        if _seg_hits_spur(xc, yc, tx, ty, margin=mg):
            wp = _spur_detour(xc, yc, tx, ty, margin=mg)
        dist = math.hypot(tx - xc, ty - yc) if wp is None else \
            math.hypot(wp[0] - xc, wp[1] - yc) + math.hypot(tx - wp[0], ty - wp[1])
        t_arr = rng.uniform(385.0, 428.0)
        climb_t = (z / 1.6 + 0.8) if st == CLIMB else 0.0
        t_end = t_arr - climb_t
        spd = max(3.2, dist / max(1.0, t_end - T_RIM0))
        t_rim = t_end - dist / spd
        times, pts_, states, yaws, ground = _climb_path(th, t_rim, t_end, (tx, ty, 0.0), st, face,
                                                        _run_state(THRALL, spd))
        if st == CLIMB:
            # climb from the foot to the cling height (raw z, no ground snap)
            states[3] = CLIMB
            ground[3] = False
            times.append(t_arr)
            pts_.append((x, y, z))
            states.append(CLIMB)
            yaws.append(face)
            ground.append(False)
        if wp is not None:
            tw = t_rim + math.hypot(wp[0] - xc, wp[1] - yc) / spd
            times.insert(3, tw)
            pts_.insert(3, (wp[0], wp[1], 0.0))
            states.insert(3, states[2])
            yaws[2] = math.atan2(wp[1] - yc, wp[0] - xc)
            yaws.insert(3, math.atan2(ty - wp[1], tx - wp[0]))
            ground.insert(3, True)
        g.set_path(i, times, pts_, states, yaws, ground)
        if st == CLIMB:
            g.s_halt[i] = CLIMB
            g.w_halt[i] = face
        else:
            g.w_halt[i] = float(yaw_to_plaza(x, y))
        g.t_halt[i] = float(t_halt(x, y, "faded"))
    g.hidden_before[:] = True
    g.phase[:] = rng.random(N_SPUR)
    groups.append(g)

    # ---------------- corridor mouth: the first contact at (-347, 0), S05 local f24 (global 529)
    g = Group(N_MOUTH)
    g.kind[:] = THRALL
    yf = rng.uniform(-23.0, 23.0, N_MOUTH)
    yf[:10] = np.linspace(-7.0, 7.0, 10)
    xf = X_ALLY + 0.7 + rng.random(N_MOUTH) * (1.5 + 3.5 * np.abs(yf) / 23.0)
    tcm = t_contact(yf) + rng.random(N_MOUTH) * 0.35
    for i in range(N_MOUTH):
        sgn = 1.0 if yf[i] >= 0 else -1.0
        th = 180.0 - sgn * rng.uniform(5.0, 9.0)
        xc, yc = _rim(th, R_RIM + 1.5)
        wx, wy = X_ALLY + 5.0 + rng.random() * 2.0, sgn * rng.uniform(17.0, 22.0)
        d2 = math.hypot(xf[i] - wx, yf[i] - wy)
        tw = tcm[i] - d2 / 4.6
        d1 = math.hypot(wx - xc, wy - yc)
        t_rim = max(T_RIM0 + 1.0, min(T_RIM1 - 1.0, tw - d1 / 3.6))
        yaw_f = math.atan2(sgn * 25.6 - yf[i], X_ALLY - 3.0 - xf[i])
        ct, cp = _crest_pts(th, t_rim)
        g.set_path(i, ct + [t_rim, tw, tcm[i]],
                   cp + [(xc, yc, 0.0),
                    (wx, wy, 0.0), (xf[i], yf[i], 0.0)],
                   [CLIMB, CLIMB, RUN, RUN, CLAW],
                   [math.radians(th), math.radians(th), math.atan2(wy - yc, wx - xc),
                    math.atan2(yf[i] - wy, xf[i] - wx), yaw_f],
                   [False, False, True, True, True])
    g.hidden_before[:] = True
    g.phase[:] = rng.random(N_MOUTH)
    g.t_halt[:] = t_halt(xf, yf, "faded")
    g.w_halt[:] = yaw_to_plaza(xf, yf)
    # all of them fall at the shield corners before S06 (the corridor holds no living Faded after that)
    g.t_die[:] = tcm + 4.0 + rng.random(N_MOUTH) * (T_S06 - 8.0 - tcm - 4.0)
    groups.append(g)

    # ---------------- corridor walls: thralls lining both edges of the burnt path, clawing at it (S06 gauntlet)
    g = Group(N_WALL)
    g.kind[:] = THRALL
    side = np.where(np.arange(N_WALL) % 2 == 0, 1.0, -1.0)
    xw = -340.0 + 225.0 * rng.random(N_WALL) ** 1.4
    yw = side * (12.9 + np.abs(rng.normal(0, 2.2, N_WALL)) + rng.random(N_WALL) * 5.0)
    keep_out = _excluded(xw, yw)
    yw = np.where(keep_out, yw + side * 6.0, yw)
    t_arr = rng.uniform(445.0, 600.0, N_WALL)
    for i in range(N_WALL):
        sgn = side[i]
        th = 180.0 - sgn * rng.uniform(6.0, 14.0)
        xc, yc = _rim(th, R_RIM + 1.5)
        lane = sgn * rng.uniform(19.0, 26.0)
        wx = min(xw[i] + 25.0, -20.0)
        d1 = math.hypot(wx - xc, lane - yc)
        d2 = math.hypot(xw[i] - wx, yw[i] - lane)
        spd = rng.uniform(2.4, 3.6)
        t_w = t_arr[i] - d2 / 1.2
        t_rim = max(T_RIM0 + 1.0, min(T_RIM1 - 1.0, t_w - d1 / spd))
        face = -sgn * math.pi / 2 + rng.normal(0, 0.3)
        ct, cp = _crest_pts(th, t_rim)
        g.set_path(i, ct + [t_rim, t_w, t_arr[i]],
                   cp + [(xc, yc, 0.0),
                    (wx, lane, 0.0), (xw[i], yw[i], 0.0)],
                   [CLIMB, CLIMB, _run_state(THRALL, d1 / max(1.0, t_w - t_rim)), WALK, CLAW],
                   [math.radians(th), math.radians(th), math.atan2(lane - yc, wx - xc),
                    math.atan2(yw[i] - lane, xw[i] - wx), face],
                   [False, False, True, True, True])
    g.hidden_before[:] = True
    g.phase[:] = rng.random(N_WALL)
    g.rate[:] = 0.7 + 0.5 * rng.random(N_WALL)
    g.t_halt[:] = t_halt(xw, yw, "faded") + rng.random(N_WALL) * 0.25
    g.w_halt[:] = yaw_to_plaza(xw, yw) + rng.normal(0, 0.08, N_WALL)
    groups.append(g)

    # ---------------- main body: slots behind a curved front that creeps into the shield wall
    nm_t = N_THRALL - N_VAN_T - N_SPUR - N_MOUTH - N_WALL
    nm_h = N_HOUND - N_VAN_H
    nm = nm_t + nm_h
    gy = np.arange(-600.0, 600.0 + 1e-6, 1.9)
    gd = np.arange(0.0, 150.0, 1.9)
    YY, DD = np.meshgrid(gy, gd, indexing="ij")
    YY = YY.ravel() + rng.uniform(-0.55, 0.55, YY.size)
    DD = DD.ravel() + rng.uniform(-0.5, 0.5, DD.size)
    DD = np.abs(DD)
    w = (1.0 + 1.3 * np.exp(-(YY / 260.0) ** 2)) * (np.exp(-DD / 24.0) + 0.03 * (DD < 140))
    # r3: clump the body with a noise mask (mobs and gaps instead of an even speckle); the front ranks
    # that creep into the shield wall stay continuous
    clump = np.clip(0.55 + 1.1 * _field2(YY, DD * 1.6, 38.0, "clump"), 0.05, 1.7) ** 2
    w = w * (1.0 + (clump - 1.0) * np.clip((DD - 3.0) / 10.0, 0.0, 1.0))
    ok = (np.abs(YY) > 16.5) & (_spur_box_dist(X_FADED + DD, YY) > 16.0)
    w = np.where(ok, w, 0.0)
    p = w / w.sum()
    pick = rng.choice(YY.size, size=nm, replace=False, p=p)
    ys, ds = YY[pick], DD[pick]
    order = np.argsort(ds + rng.normal(0, 3.0, nm))          # hounds take the front ranks
    kinds = np.full(nm, THRALL, np.int32)
    hound_slots = order[:int(nm_h * 3)]
    kinds[rng.choice(hound_slots, size=nm_h, replace=False)] = HOUND
    g = Group(nm)
    g.kind[:] = kinds
    tc = t_contact(ys)
    tg = tc - CREEP_GAP / CREEP_V
    # r3b: mobs. Crossing time is a smooth field of the slot position (plus a little jitter), so neighbours in
    # the body cross the rim together through the same channel and run at the same speed to neighbouring slots:
    # the horde moves as packs and streams with gaps between them instead of an even speckle (S03-S05)
    fT = _field2(ys, ds * 1.6, 42.0, "mobT")
    fS = _field2(ys, ds * 1.6, 55.0, "mobS")
    u = np.clip(0.36 + 0.95 * fT + rng.normal(0.0, 0.04, nm), 0.0, 1.0) ** 1.2
    # r3: the flood. ~60 % of the body crosses the rim in a surge centred on S03 (m=18.0), the rest before
    # and after it, so the rim is lined with figures hauling over the edge while S03 watches
    # r3c: ~75 % in the surge and a tighter one (sigma ~2.6 s instead of ~4.6 s), so about half of it hauls over
    # the lip inside S03's 4 s instead of a third
    t_flood = tw_of_m(shots.SHOTS["S03"].m0) + 2.0
    surge = (fS + rng.normal(0.0, 0.12, nm)) > -0.33
    t_surge = t_flood + 5.0 * fT + rng.normal(0.0, 0.9, nm)
    # pour channels: crossing points cluster into streams every ~4.5 deg of the arc (noise-weighted)
    ch = np.arange(121.0, 239.0, 4.5) + rng.uniform(-1.2, 1.2, len(np.arange(121.0, 239.0, 4.5)))
    edge = (np.abs(ys) < 30.0) & (ds > 6.0)                   # line the burnt corridor, clawing at it
    for i in range(nm):
        y, d = ys[i], ds[i]
        sgn = 1.0 if y > 0 else -1.0
        frac = (abs(y) - 16.0) / (600.0 - 16.0)
        th = 180.0 - sgn * (3.0 + frac * 56.0 + rng.normal(0, 2.5))
        c_ = ch[np.argmin(np.abs(ch - th))]
        th = c_ + (th - c_) * 0.35 + rng.normal(0, 0.45)
        th = float(np.clip(th, 121.0, 239.0))
        th = min(th, 177.0) if sgn > 0 else max(th, 183.0)
        xc, yc = _rim(th, R_RIM + 1.5)
        cx, cy = X_FADED + CREEP_GAP + d, y
        fx_, fy_ = X_FADED + d, y
        wp = _spur_detour(xc, yc, fx_, fy_, margin=12.0) if _seg_hits_spur(xc, yc, fx_, fy_, 12.0) else None
        if wp is None:
            dist = math.hypot(cx - xc, cy - yc)
            t_goal = tg[i]
        else:
            dist = math.hypot(wp[0] - xc, wp[1] - yc) + math.hypot(fx_ - wp[0], fy_ - wp[1])
            t_goal = tc[i]
        lo = max(T_RIM0, t_goal - dist / 2.0)
        hi = min(T_RIM1, t_goal - dist / 5.2)
        t_pref = t_surge[i] if surge[i] else T_RIM0 + (T_RIM1 - T_RIM0) * u[i]
        t_rim = float(np.clip(t_pref, lo, hi)) if lo <= hi else min(T_RIM1, max(T_RIM0, t_goal - dist / 3.5))
        spd = dist / max(1.0, t_goal - t_rim)
        rs = _run_state(kinds[i], spd)
        if wp is None:
            times, pts_, states, yaws, ground = _climb_path(th, t_rim, tg[i], (cx, cy, 0.0), WALK, math.pi, rs)
            # r3: the pour piles up at the rim: the first 12-30 m at a shamble, then the run (r3b: deeper pile,
            # 16-30 m where the run after it stays <= 4.8 m/s, else 12 m; r3c: 22-40 m, a denser band at the lip)
            for Ls in (float(rng.uniform(22.0, 40.0)), 12.0):
                bt = Ls / 1.35
                if (tg[i] - t_rim - bt) * 4.8 >= dist - Ls and tg[i] - t_rim - bt > 1.0:
                    ux, uy = (cx - xc) / dist, (cy - yc) / dist
                    times.insert(3, t_rim + bt)
                    pts_.insert(3, (xc + ux * Ls, yc + uy * Ls, 0.0))
                    states[2] = WALK
                    states.insert(3, _run_state(kinds[i], (dist - Ls) / (tg[i] - t_rim - bt)))
                    yaws.insert(3, yaws[2])
                    ground.insert(3, True)
                    break
        else:
            tw = t_rim + math.hypot(wp[0] - xc, wp[1] - yc) / spd
            times, pts_, states, yaws, ground = _climb_path(th, t_rim, tw, (wp[0], wp[1], 0.0), rs,
                                                            math.atan2(fy_ - wp[1], fx_ - wp[0]), rs)
            yaws[2] = math.atan2(wp[1] - yc, wp[0] - xc)
        times.append(tc[i])
        pts_.append((fx_, fy_, 0.0))
        if edge[i]:
            states.append(CLAW)
            yaws.append(-sgn * math.pi / 2 + rng.normal(0, 0.25))
        else:
            states.append(CLAW if d < 15.0 else IDLE)
            yaws.append(math.pi + rng.normal(0, 0.12))
        ground.append(True)
        g.set_path(i, times, pts_, states, yaws, ground)
    g.hidden_before[:] = True
    g.phase[:] = rng.random(nm)
    g.rate[:] = np.where((ds < 4.0) | edge, 1.0, 0.45) * (1.0 + rng.normal(0, 0.12, nm))
    g.t_halt[:] = t_halt(X_FADED + ds, ys, "faded") + rng.random(nm) * 0.25
    g.w_halt[:] = yaw_to_plaza(X_FADED + ds, ys) + rng.normal(0, 0.08, nm)
    th_ = g.t_halt
    pdie = np.where(ds < 4.0, 0.42, np.where(ds < 10.0, 0.12, 0.0))
    dies = rng.random(nm) < pdie
    td = tc + 1.5 + rng.random(nm) * (th_ - tc - 4.0)
    dies &= ~_excluded(X_FADED + ds, ys)
    g.t_die[dies] = td[dies]
    groups.append(g)

    G = Group.concat(groups)
    G.scale[:] = rng.normal(1.1, 0.05, G.n)                  # r3: +10 % so the horde reads at distance
    G.scale[G.kind == HOUND] = rng.normal(1.1, 0.06, (G.kind == HOUND).sum())
    G.rnd[:] = rng.random(G.n)
    return G


def cavalry_kills(F, C):
    """Faded overrun by the wedge die when a horse comes within 1.7 m (after the impact)."""
    ts = np.arange(T_IMPACT - 0.4, T_IMPACT + CAV_AFTER[0] + 0.05, 1.0 / 12.0)
    near = np.where(F.t_die >= BIG)[0]
    pf0 = F.pos(T_IMPACT)
    near = near[(np.hypot(pf0[near, 0] + 320, pf0[near, 1] - 262) < 140.0)]
    hit = np.full(near.size, BIG)
    for t in ts:
        pc = C.pos(t)[:, :2]
        pf = F.pos(t)[near, :2]
        vis = F.BT[near, 0] <= t
        d2 = ((pf[:, None, :] - pc[None, :, :]) ** 2).sum(-1).min(1)
        new = vis & (d2 < 1.7 ** 2) & (hit >= BIG)
        hit[new] = t
    killed = hit < BIG
    F.t_die[near[killed]] = hit[killed] + 0.15
    return int(killed.sum())


def build_model():
    os.makedirs(CACHE, exist_ok=True)
    pa = os.path.join(CACHE, f"model_v{VERSION}_A.npz")
    pf = os.path.join(CACHE, f"model_v{VERSION}_F.npz")
    if os.path.exists(pa) and os.path.exists(pf):
        return Group.load(pa), Group.load(pf)
    t0 = time.time()
    inf = build_allies()
    cav = build_cavalry()
    crew = build_crew()
    std = np.where(inf.kind == STD)[0]
    riders = np.concatenate([np.arange(0, 6), np.arange(200, 206)])[[0, 2, 4, 6, 8, 10]]
    A = Group.concat([inf, cav, crew, flags_for(inf, std, FLAG, (0.34, -0.05)),
                      flags_for(cav, riders, FLAGC, (0.0, 0.0))])
    F = build_faded()
    nk = cavalry_kills(F, cav)
    A.save(pa)
    F.save(pf)
    log(f"model v{VERSION} built in {time.time() - t0:.1f}s (cavalry kills {nk})")
    return A, F


def model_counts(A, F):
    return dict(allies=int(np.isin(A.kind, (INF, PIKE, CAV)).sum()), bearers=int((A.kind == STD).sum()),
                crew=int((A.kind == CREW).sum()), flags=int(np.isin(A.kind, (FLAG, FLAGC)).sum()),
                thralls=int((F.kind == THRALL).sum()), hounds=int((F.kind == HOUND).sum()))


# ====================================================================== per-shot cut
ATTRS_V = ("P0", "V1", "V2", "V3")
ATTRS_F = ("T1", "T2", "TA", "TZ", "TH", "TD", "TC", "TR", "TB", "DL", "AF",
           "W1", "W2", "W3", "WH", "G1", "G2", "G3", "B1", "B2", "B3", "N1", "N2", "N3",
           "R1", "R2", "R3", "Q1", "Q2", "Q3", "BC", "NC", "RC", "BH", "NH", "BB", "BR", "BO", "NO", "RW",
           "PH", "SC", "RN", "KO", "HT", "GR", "GA", "BU")


def _wrap(a):
    return (a + math.pi) % TAU - math.pi


def blank(n):
    d = {k: np.zeros((n, 3), np.float64) for k in ATTRS_V}
    d.update({k: np.zeros(n, np.float64) for k in ATTRS_F})
    for k in ("T1", "T2", "TZ", "TH", "TD", "TC", "TR", "TB"):
        d[k][:] = BIG
    d["TA"][:] = -BIG
    for k in ("AF", "N1", "N2", "N3", "NC", "NH", "NO", "SC", "HT", "GA"):
        d[k][:] = 1.0
    d["GR"][:] = 0.001
    d["kind"] = np.zeros(n, np.int32)
    return d


def cut_shot(G, shot):
    """Three-segment, shot-local description of every agent of G (dict of arrays)."""
    n = G.n
    idx = np.arange(n)
    T0 = tw_of_m(shot.m0)
    dur = (shot.f1 - shot.f0) / FPS
    T1w = T0 + dur
    BT = G.BT
    appear = np.where(G.hidden_before, BT[:, 0], -BIG)
    ts0 = np.maximum(T0, np.where(G.hidden_before, BT[:, 0], T0))
    ts0 = np.minimum(ts0, T1w)
    inner = (BT > ts0[:, None] + 1e-6) & (BT < T1w - 1e-6)
    cnt = inner.sum(1)
    first = np.where(cnt > 0, inner.argmax(1), 0)
    inner2 = inner.copy()
    inner2[idx, first] = False
    second = np.where(cnt > 1, inner2.argmax(1), 0)
    b1 = np.where(cnt > 0, BT[idx, first], T1w)
    b2 = np.where(cnt > 1, BT[idx, second], T1w)
    raw = lambda t: G.pos(t, ground=False)  # noqa: E731
    r0, r1, r2, r3 = raw(ts0), raw(b1), raw(b2), raw(np.full(n, T1w))

    def vel(pa, pb, ta, tb):
        dt = tb - ta
        return np.where((dt > 1e-4)[:, None], (pb - pa) / np.maximum(dt, 1e-4)[:, None], 0.0)

    v1 = vel(r0, r1, ts0, b1)
    v2 = vel(r1, r2, b1, b2)
    v3 = vel(r2, r3, b2, T1w)
    d = blank(n)
    d["kind"] = G.kind.copy()
    d["P0"][:] = r0 - v1 * (ts0 - T0)[:, None]
    d["V1"][:], d["V2"][:], d["V3"][:] = v1, v2, v3
    d["T1"][:] = np.where(cnt > 0, b1 - T0, BIG)
    d["T2"][:] = np.where(cnt > 1, b2 - T0, BIG)
    d["TA"][:] = np.where(G.hidden_before, appear - T0, -BIG)
    eps = 1e-3
    k1 = G.seg_index(ts0 + eps)
    k2 = G.seg_index(b1 + eps)
    k3 = G.seg_index(b2 + eps)
    for j, (kk, key) in enumerate(((k1, "1"), (k2, "2"), (k3, "3"))):
        d["W" + key][:] = G.BW[idx, kk]
        d["G" + key][:] = G.BG[idx, kk].astype(float)
    d["W2"][:] = d["W1"] + _wrap(d["W2"] - d["W1"])
    d["W3"][:] = d["W2"] + _wrap(d["W3"] - d["W2"])
    sp = [np.hypot(v[:, 0], v[:, 1]) for v in (v1, v2, v3)]
    st = [G.BS[idx, k1], G.BS[idx, k2], G.BS[idx, k3]]
    burned = G.t_burn < BIG
    for i in range(n):
        kd = int(G.kind[i])
        for j in range(3):
            b, c, cm, cs, loco = _state_params(kd, int(st[j][i]))
            r = (cm * sp[j][i] + cs) * G.rate[i]
            key = str(j + 1)
            d["B" + key][i], d["N" + key][i], d["R" + key][i] = b, c, r
            d["Q" + key][i] = 1.0 if (loco and r > 1e-4) else 0.0
        b, c, cm, cs, _ = _state_params(kd, int(G.s_cmb[i]))
        d["BC"][i], d["NC"][i], d["RC"][i] = b, c, (cs if cs else 1.0) * G.r_cmb[i]
        b, c, _, _, _ = _state_params(kd, int(G.s_halt[i]))
        d["BH"][i], d["NH"][i] = b, c
        if kd in (THRALL, HOUND):
            b, _, _, _, _ = _state_params(kd, STAGGER if burned[i] else FALL)
            d["BB"][i] = b
        else:
            d["BB"][i] = d["BH"][i]
        if kd == INF:
            d["BR"][i] = A_LAB[(INF, "raise")][0]
            d["BO"][i] = A_LAB[(INF, "over")][0] + N_OVER * int(G.var[i] % N_TILT)
            d["NO"][i] = N_OVER
        d["KO"][i] = _ko(kd)
        d["HT"][i] = HT[kd]
    # yaw at the halt, pre-wrapped
    th = G.t_halt
    kh = G.seg_index(np.minimum(th, T1w + 1e3))
    wth = G.BW[idx, kh]
    seg_w = np.where(th - T0 >= d["T2"], d["W3"], np.where(th - T0 >= d["T1"], d["W2"], d["W1"]))
    d["WH"][:] = seg_w + _wrap(G.w_halt - seg_w)
    d["TH"][:] = np.minimum(th - T0, BIG)
    d["TC"][:] = np.minimum(G.t_cmb - T0, BIG)
    d["TD"][:] = np.minimum(G.t_die - T0, BIG)
    d["TB"][:] = np.minimum(G.t_burn - T0, BIG)
    d["DL"][:] = np.where(burned, 1.5, 0.25)
    d["AF"][:] = G.ash_fix
    d["BU"][:] = burned.astype(float)
    d["TR"][:] = np.minimum(G.t_raise - T0, BIG)
    d["RW"][:] = ((G.kind == INF) & (G.t_raise < BIG) & (shot.id == "S02")).astype(float)
    d["PH"][:] = G.phase
    d["SC"][:] = G.scale
    d["RN"][:] = G.rnd
    # flags: yaw = apparent wind (world wind 6 m/s +X minus the bearer's velocity), never halt or fight
    fl = np.isin(G.kind, (FLAG, FLAGC))
    for key, v in (("1", v1), ("2", v2), ("3", v3)):
        d["W" + key][fl] = np.arctan2(-v[fl, 1], clock.WIND[0] - v[fl, 0])
    d["TH"][fl] = BIG
    d["TC"][fl] = BIG
    # never-values stay at BIG (float32-exact)
    for k in ("T1", "T2", "TH", "TD", "TC", "TR", "TB"):
        d[k][d[k] > BIG / 2] = BIG
    return d


def eval_cut(d, t):
    """numpy mirror of the GN position (no ground snap, no compensation) for self-checks."""
    ts = np.minimum(np.minimum(t, d["TH"]), d["TD"])
    a1 = np.minimum(ts, d["T1"])
    a2 = np.minimum(np.maximum(ts - d["T1"], 0), np.maximum(d["T2"] - d["T1"], 0))
    a3 = np.maximum(ts - d["T2"], 0)
    return d["P0"] + d["V1"] * a1[:, None] + d["V2"] * a2[:, None] + d["V3"] * a3[:, None]


def plain_z(x, y):
    """The plain term of clock.ground_z (what the GN rebuilds). Equal to clock.ground_z away from the
    canyon wall and the Southspur."""
    k = 2 * math.pi / 400.0
    r = np.hypot(x, y)
    A = np.clip((r - 150.0) / 450.0, 0.0, 1.0)
    rc = np.hypot(x - clock.CASTLE_C[0], y - clock.CASTLE_C[1])
    A = A * np.clip((rc - clock.CANYON["r_out"]) / 60.0, 0.0, 1.0)
    n = (0.5 * np.sin(k * (0.83 * x + 0.56 * y) + 1.3) * np.sin(0.9 * k * (-0.56 * x + 0.83 * y) + 0.4)
         + 0.3 * np.sin(1.13 * k * (0.31 * x - 0.95 * y) + 2.1)
         + 0.2 * np.sin(0.87 * k * (0.97 * x + 0.24 * y) + 4.0))
    return 0.85 * A * n


def deaths(F, shot):
    T0 = tw_of_m(shot.m0)
    T1 = T0 + (shot.f1 - shot.f0) / FPS
    dl = np.where(F.t_burn < BIG, 1.5, 0.25)
    gone = (F.t_die < BIG) & (F.ash_fix > 0.99) & (F.t_die + dl + 0.4 < T1 + 2.0)
    dead = np.where(gone)[0]
    pos = F.pos(np.where(F.t_die < BIG, F.t_die, 0.0))[dead]
    return dead, pos, F.t_die[dead] + dl[dead] - T0


def heaps_and_ash(F, shot):
    rng = _rng("ash_" + shot.id)
    dur = (shot.f1 - shot.f0) / FPS
    dead, pos, tend = deaths(F, shot)        # tend: shot-local time when the dissolve begins
    n = dead.size
    hr = np.random.default_rng(_seed("heapvar")).random((F.n, 4))[dead]   # fixed per agent (R4)
    H = blank(n)
    hp = pos.copy()
    hp[:, 0] += (hr[:, 0] - 0.5) * 0.4 + 0.2
    hp[:, 1] += (hr[:, 1] - 0.5) * 0.4
    hp[:, 2] = clock.ground_z(hp[:, 0], hp[:, 1])
    H["P0"][:] = hp
    H["TA"][:] = tend + 0.35
    H["GR"][:] = 0.45
    H["GA"][:] = 0.0
    H["W1"][:] = H["W2"][:] = H["W3"][:] = H["WH"][:] = hr[:, 2] * TAU
    H["B1"][:] = H["B2"][:] = H["B3"][:] = H["BH"][:] = H["BB"][:] = np.floor(hr[:, 3] * 2.999)
    H["G1"][:] = H["G2"][:] = H["G3"][:] = 0.0
    H["SC"][:] = (0.85 + 0.35 * hr[:, 0]) * np.where(F.kind[dead] == HOUND, 0.75, 1.0)
    H["RN"][:] = hr[:, 1]
    H["KO"][:] = F_KO[HEAP]
    H["HT"][:] = HT[HEAP]
    H["BU"][:] = (F.t_burn[dead] < BIG).astype(float)
    H["kind"] = np.full(n, HEAP, np.int32)
    # ash-burst cards: 3 per death whose dissolve happens inside the window (24 f each)
    live = (tend > -1.2) & (tend < dur)
    j = np.where(live)[0]
    m = j.size * 3
    A = blank(m)
    if m:
        rr = rng.random((m, 6))
        base = np.repeat(pos[j], 3, axis=0)
        t_b = np.repeat(tend[j], 3) + np.tile([0.05, 0.13, 0.21], j.size)
        hgt = np.tile([0.4, 1.0, 1.6], j.size)
        vel = np.stack([2.4 + 2.2 * rr[:, 0], (rr[:, 1] - 0.5) * 1.4, 0.5 + 0.9 * rr[:, 2]], 1)
        pb = base + np.stack([(rr[:, 3] - 0.5) * 0.5, (rr[:, 4] - 0.5) * 0.5, hgt], 1)
        A["P0"][:] = pb - vel * t_b[:, None]
        A["V1"][:] = vel
        A["TA"][:] = t_b
        A["TZ"][:] = t_b + 1.0
        A["GR"][:] = 0.6
        A["GA"][:] = 0.35
        A["G1"][:] = A["G2"][:] = A["G3"][:] = 0.0
        A["W1"][:] = A["W2"][:] = A["W3"][:] = A["WH"][:] = rr[:, 5] * TAU
        A["B1"][:] = A["B2"][:] = A["B3"][:] = A["BH"][:] = A["BB"][:] = np.floor(rr[:, 3] * 2.999)
        A["SC"][:] = 0.7 + 0.5 * rr[:, 5]
        A["RN"][:] = rr[:, 4]
        A["KO"][:] = F_KO[ASH]
        A["HT"][:] = HT[ASH]
        A["BU"][:] = np.repeat((F.t_burn[dead[j]] < BIG).astype(float), 3)
    A["kind"] = np.full(m, ASH, np.int32)
    return H, A


def _cat(ds):
    out = {}
    for k in ds[0]:
        out[k] = np.concatenate([d[k] for d in ds], axis=0)
    return out


def shot_clouds(shot):
    """{'A': attrs, 'F': attrs} for one shot, cached in build/cache/armies/<shot>_v<N>.npz."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{shot.id}_v{VERSION}.npz")
    if os.path.exists(path):
        z = np.load(path)
        out = {"A": {}, "F": {}}
        for k in z.files:
            side, name = k.split(":", 1)
            out[side][name] = z[k]
        return out, True
    A, F = build_model()
    ca = cut_shot(A, shot)
    cf = cut_shot(F, shot)
    H, S = heaps_and_ash(F, shot)
    cf = _cat([cf, H, S])
    np.savez_compressed(path, **{f"A:{k}": v for k, v in ca.items()}, **{f"F:{k}": v for k, v in cf.items()})
    return {"A": ca, "F": cf}, False


# ====================================================================== golems (track + rig)
GOLEM_H = 18.0
GOLEM_HUNCH = math.radians(15.0)             # r3: torso pitched forward
GOLEM_FR = math.sqrt(GOLEM_H / 1.8)          # Froude x3.16
GOLEM_SPEED = 2.8                            # m/s walking
GOLEM_STRIDE = 8.0                           # m per cycle
GOLEMS = {   # r3: heads come over the rim 353.5-356 s so all five are rising through S03 (m=18.0, T 360-364):
    # r3c: 2 s earlier than r3, so at S03 f340 head, shoulders and the arm over the lip clear the rim (12-17 m up)
    # instead of reading as rock piles sitting on the edge; G1-G3 haul out onto the plain by the cut
    1: dict(theta=188.0, t_head=353.5, via=None, station=(-15.0, 48.0), face=-2.2),
    2: dict(theta=196.0, t_head=354.5, via=None, station=(-230.0, -80.0), face=math.pi),
    3: dict(theta=204.0, t_head=355.0, via=None, station=(-170.0, -168.0), face=math.pi),
    4: dict(theta=212.0, t_head=355.5, via=(25.0, 20.0), station=(-200.0, 140.0), face=math.pi),
    5: dict(theta=220.0, t_head=356.0, via=(40.0, 25.0), station=(-130.0, 250.0), face=math.pi),
}
S07 = shots.SHOTS["S07"]
T_S07 = tw_of_m(S07.m0)
G1_YAW = math.radians(-135.0)                 # faces SW: the heart turns to Gorvan and the camera
G1_BREAK = S07.f0 + 114                       # global 955: chains break
G1_HIT = S07.f0 + 56                          # global 896: shield beam on the heart
# r4 (motion review): the slam lands inside S07's static framing (camera fixed until local 56), in front of the golem's
# right foot on the camera side (screen x ~0.21, y ~0.81), clear of its legs and of the party. Wind-up local 0-20
# (fist stays in frame), slam 22-34, fist planted 34-38, the golem rears up 38-56 into the beam hit.
G1_WINDUP = (0, 20)                           # S07 local frames
G1_SLAM = (22, 34)
G1_RISE = (38, 56)
G1_FIST_LAND = S07.f0 + G1_SLAM[1]            # global 875: the fist hits the ground (fx: impact dust)
G1_FIST_LAND_XYZ = (-33.74, 2.02, 0.0)       # ground contact under the fist at G1_FIST_LAND (z = clock.ground_z)
G1_WALK = (T_S07 - 20.0, T_S07 - 2.0)


def _golem_route(g):
    cfg = GOLEMS[g]
    rx, ry = _rim(cfg["theta"], R_RIM + 3.0)
    pts = [(rx, ry)]
    if cfg["via"]:
        pts.append(cfg["via"])
    pts.append(cfg["station"])
    return [np.array(p, float) for p in pts]


def golem_track(g, T):
    """(mode, x, y, z, yaw, phase, k) of golem g at world time T (golem G1's S07 spot excluded)."""
    cfg = GOLEMS[g]
    th = math.radians(cfg["theta"])
    t_head = cfg["t_head"]
    climb_end = t_head + 9.0
    step_end = climb_end + 2.5
    rin = _rim(cfg["theta"], R_RIM - 3.0)
    if T < t_head - 1.0:
        return ("hidden", rin[0], rin[1], -40.0, th, 0.0, 0.0)
    if T < climb_end:
        h = 2.0 * (T - t_head)
        return ("climb", rin[0], rin[1], h - GOLEM_H, th, (T - t_head) / 9.0, h)
    route = _golem_route(g)
    if T < step_end:
        k = (T - climb_end) / 2.5
        return ("step", rin[0] + (route[0][0] - rin[0]) * k, rin[1] + (route[0][1] - rin[1]) * k, 0.0, th, k, 0.0)
    seglen = [float(np.linalg.norm(route[i + 1] - route[i])) for i in range(len(route) - 1)]
    s = (T - step_end) * GOLEM_SPEED
    total = sum(seglen)
    if s < total:
        acc = 0.0
        for i, L in enumerate(seglen):
            if s <= acc + L:
                u = (s - acc) / L
                p = route[i] + (route[i + 1] - route[i]) * u
                d = route[i + 1] - route[i]
                return ("walk", p[0], p[1], 0.0, math.atan2(d[1], d[0]), (s / GOLEM_STRIDE) % 1.0, 0.0)
            acc += L
    t_arr = step_end + total / GOLEM_SPEED
    x, y = cfg["station"]
    d = route[-1] - route[-2]
    yaw_arr = math.atan2(d[1], d[0])
    face = cfg["face"]
    if g == 1 and T >= G1_WALK[0]:
        x1, y1 = g1_root_xy()
        k = min(1.0, (T - G1_WALK[0]) / (G1_WALK[1] - G1_WALK[0]))
        if k < 1.0:
            return ("walk", x + (x1 - x) * k, y + (y1 - y) * k, 0.0, math.atan2(y1 - y, x1 - x),
                    (k * math.hypot(x1 - x, y1 - y) / GOLEM_STRIDE) % 1.0, 0.0)
        return ("stand", x1, y1, 0.0, G1_YAW, 0.0, 0.0)
    turn = min(1.0, (T - t_arr) / (2.0 * GOLEM_FR))
    yaw = yaw_arr + _wrap(face - yaw_arr) * (turn * turn * (3 - 2 * turn))
    th_ = float(t_halt(x, y, "faded"))
    if T >= th_:
        kk = min(1.0, (T - th_) / (0.7 * GOLEM_FR))
        yp = float(yaw_to_plaza(x, y))
        yaw = yaw + _wrap(yp - yaw) * (kk * kk * (3 - 2 * kk))
    return ("stand", x, y, 0.0, yaw, (T * 0.07 + g * 0.31) % 1.0, 0.0)


def debris_layout():
    """r3 rubble field of G1 (deterministic): 30 shatter points (one per boulder), each a broken slab with chunks
    and chips around it, plus gravel. Pieces: (x, y, sx, sy, h, yaw, kind) with h = visible top height.
    kind 0 slab, 1 chunk, 2 chip/gravel, 3 chain link."""
    rng = np.random.default_rng(_seed("rubble_r3"))
    pieces, targets = [], []

    def fits(px, py, r):
        return bool(_in_debris(px, py)) and abs(py) - r >= DEBRIS_Y_IN

    for fi, (cx, cy) in enumerate(DEBRIS_FIELDS):
        pts = []
        tries = 0
        while len(pts) < 15 and tries < 20000:
            tries += 1
            x = cx + rng.uniform(-1, 1) * (DEBRIS_HALF[0] - 2.2)
            y = cy + rng.uniform(-1, 1) * (DEBRIS_HALF[1] - 2.0)
            if all(math.hypot(x - a, y - b) > 4.2 for a, b in pts):
                pts.append((x, y))
        for (x, y) in pts:
            targets.append((fi, x, y))
            hm = float(debris_hmax(x))
            pieces.append((x, y, rng.uniform(1.7, 2.7), rng.uniform(1.3, 2.1), rng.uniform(0.6, 0.95) * hm,
                           rng.random() * TAU, 0))
            for _ in range(int(rng.integers(4, 8))):
                a, r = rng.random() * TAU, rng.uniform(1.3, 3.4)
                px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.85
                s = rng.uniform(0.35, 0.95)
                if not fits(px, py, s * 0.7):
                    continue
                pieces.append((px, py, s * rng.uniform(0.9, 1.5), s, min(s * rng.uniform(0.55, 0.9),
                                                                         float(debris_hmax(px))),
                               rng.random() * TAU, 1))
            for _ in range(int(rng.integers(7, 13))):
                a, r = rng.random() * TAU, rng.uniform(0.8, 4.6)
                px, py = x + math.cos(a) * r, y + math.sin(a) * r * 0.85
                s = rng.uniform(0.12, 0.38)
                if not fits(px, py, s):
                    continue
                pieces.append((px, py, s * rng.uniform(0.9, 1.6), s, s * rng.uniform(0.5, 0.8), rng.random() * TAU, 2))
        for _ in range(170):                             # gravel strewn over the whole patch
            px = cx + rng.uniform(-1, 1) * DEBRIS_HALF[0]
            py = cy + rng.uniform(-1, 1) * DEBRIS_HALF[1]
            s = 0.08 + 0.22 * rng.random() ** 2
            if fits(px, py, s):
                pieces.append((px, py, s * 1.3, s, s * 0.6, rng.random() * TAU, 2))
        for _ in range(16):                              # broken chain links lying in the rubble
            px = cx + rng.uniform(-1, 1) * (DEBRIS_HALF[0] - 1.0)
            py = cy + rng.uniform(-1, 1) * (DEBRIS_HALF[1] - 1.0)
            if fits(px, py, 0.6):
                pieces.append((px, py, 1.0, 1.0, 0.15, rng.random() * TAU, 3))
    return pieces, targets


_G1_ROOT = None
_G1_DZ = [0.0]          # pelvis height correction so the heart is at z=12 at the beam hit


def g1_root_xy():
    """Root position that puts the chain heart exactly at clock.GOLEM_HEART at the beam hit (S07 f56)."""
    global _G1_ROOT
    if _G1_ROOT is None:
        if bpy is None:
            return clock.GOLEM_G1
        j = golem_joints(s07_pose(56))
        _G1_DZ[0] = clock.GOLEM_HEART[2] - j["heart"][2]
        j = golem_joints(s07_pose(56))
        hx, hy = j["heart"][0], j["heart"][1]
        c, s = math.cos(G1_YAW), math.sin(G1_YAW)
        wx, wy = c * hx - s * hy, s * hx + c * hy
        _G1_ROOT = (clock.GOLEM_HEART[0] - wx, clock.GOLEM_HEART[1] - wy)
    return _G1_ROOT


# ====================================================================== Blender side ================
if bpy is not None:

    # ------------------------------------------------------------------ small math
    def V(*a):
        return Vector(a[0]) if len(a) == 1 else Vector(a)

    def _ik2(root, target, a, b, pole):
        d = target - root
        L = d.length
        L = max(1e-4, min(L, (a + b) * 0.999))
        dn = d.normalized() if d.length > 1e-6 else Vector((0, 0, -1))
        x = (a * a - b * b + L * L) / (2 * L)
        h = math.sqrt(max(0.0, a * a - x * x))
        p = pole - dn * pole.dot(dn)
        if p.length < 1e-6:
            p = Vector((1, 0, 0)) - dn * dn.x
        p.normalize()
        return root + dn * x + p * h, root + dn * L

    def _frame(axis, ref):
        ax = axis.normalized()
        ref = ref - ax * ref.dot(ax)
        if ref.length < 1e-6:
            ref = Vector((1, 0, 0)) if abs(ax.x) < 0.9 else Vector((0, 1, 0))
            ref = ref - ax * ref.dot(ax)
        u = ref.normalized()
        w = ax.cross(u)
        return u, w, ax

    def _rz(a):
        return Matrix.Rotation(a, 3, "Z")

    def _ry(a):
        return Matrix.Rotation(a, 3, "Y")

    def _rx(a):
        return Matrix.Rotation(a, 3, "X")

    def _ss(t):
        t = min(1.0, max(0.0, t))
        return t * t * (3 - 2 * t)

    # ------------------------------------------------------------------ mesh builder
    class MB:
        def __init__(self):
            self.v, self.f, self.m, self.uv = [], [], [], {}

        def vert(self, p, uv=None):
            self.v.append((p[0], p[1], p[2]))
            if uv is not None:
                self.uv[len(self.v) - 1] = uv
            return len(self.v) - 1

        def face(self, idx, mat):
            self.f.append(tuple(idx))
            self.m.append(mat)

        def tris(self):
            return sum(len(f) - 2 for f in self.f)

        def ring(self, c, u, w, rx, ry, sides, rot=0.0):
            out = []
            for i in range(sides):
                a = rot + TAU * i / sides
                out.append(self.vert(c + u * (math.cos(a) * rx) + w * (math.sin(a) * ry)))
            return out

        def bridge(self, r0, r1, mat):
            n = len(r0)
            for i in range(n):
                j = (i + 1) % n
                self.face((r0[i], r0[j], r1[j], r1[i]), mat)

        def prism(self, p0, p1, r0, r1, sides, mat, caps=(True, True), ref=None, sx=1.0, rot=0.0):
            p0, p1 = Vector(p0), Vector(p1)
            ax = p1 - p0
            if ax.length < 1e-6:
                ax = Vector((0, 0, 1e-3))
            u, w, axn = _frame(ax, Vector(ref) if ref is not None else Vector((1, 0, 0)))
            a = self.ring(p0, u, w, r0 * sx, r0, sides, rot)
            b = self.ring(p1, u, w, r1 * sx, r1, sides, rot)
            self.bridge(a, b, mat)
            if caps[0] and r0 > 1e-4:
                self.face(tuple(reversed(a)), mat)
            if caps[1] and r1 > 1e-4:
                self.face(tuple(b), mat)
            return a, b

        def cone(self, p0, p1, r0, sides, mat, ref=None):
            p0, p1 = Vector(p0), Vector(p1)
            u, w, ax = _frame(p1 - p0, Vector(ref) if ref is not None else Vector((1, 0, 0)))
            a = self.ring(p0, u, w, r0, r0, sides)
            t = self.vert(p1)
            for i in range(sides):
                self.face((a[i], a[(i + 1) % sides], t), mat)
            self.face(tuple(reversed(a)), mat)

        def tube(self, rings, sides, mats, cap0=True, cap1=True):
            """rings: [(center, u, w, rx, ry)], mats: one per band."""
            rr = [self.ring(c, u, w, rx, ry, sides) for (c, u, w, rx, ry) in rings]
            for i in range(len(rr) - 1):
                self.bridge(rr[i], rr[i + 1], mats[min(i, len(mats) - 1)])
            if cap0:
                self.face(tuple(reversed(rr[0])), mats[0])
            if cap1:
                self.face(tuple(rr[-1]), mats[-1])
            return rr

        def ellipsoid(self, c, M, radii, segs, rings_, mat, lower=-1.0, upper=1.0, cap=True):
            """UV ellipsoid in frame M (3x3 columns = axes); lower/upper limit the latitude (sin)."""
            c = Vector(c)
            lat = [math.asin(lower) + (math.asin(upper) - math.asin(lower)) * k / rings_ for k in range(rings_ + 1)]
            rows = []
            for la in lat:
                cz, sz = math.cos(la), math.sin(la)
                if cz < 1e-4:
                    rows.append([self.vert(c + M @ Vector((0, 0, sz * radii[2])))])
                    continue
                row = []
                for i in range(segs):
                    a = TAU * i / segs
                    row.append(self.vert(c + M @ Vector((math.cos(a) * cz * radii[0], math.sin(a) * cz * radii[1],
                                                          sz * radii[2]))))
                rows.append(row)
            for k in range(len(rows) - 1):
                a, b = rows[k], rows[k + 1]
                if len(a) == 1:
                    for i in range(len(b)):
                        self.face((a[0], b[i], b[(i + 1) % len(b)]), mat)
                elif len(b) == 1:
                    for i in range(len(a)):
                        self.face((a[i], b[0], a[(i + 1) % len(a)]), mat)
                else:
                    self.bridge(a, b, mat)
            if cap and len(rows[0]) > 1:
                self.face(tuple(reversed(rows[0])), mat)
            if cap and len(rows[-1]) > 1:
                self.face(tuple(rows[-1]), mat)

        def box(self, c, M, size, mat):
            c = Vector(c)
            hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
            vs = [self.vert(c + M @ Vector((sx * hx, sy * hy, sz * hz)))
                  for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
            for f in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)):
                self.face(tuple(vs[i] for i in f), mat)

        def shield(self, c, n, R, mat_face, mat_rim, segs=12, h=0.11, lod=0):
            c, n = Vector(c), Vector(n).normalized()
            u, w, ax = _frame(n, Vector((0, 0, 1)) if abs(n.z) < 0.9 else Vector((1, 0, 0)))
            if lod:
                rim = self.ring(c, u, w, R, R, segs)
                self.face(tuple(rim), mat_face)
                self.face(tuple(reversed(rim)), mat_rim)
                return
            h = 0.17 if h == 0.11 else h
            apex = self.vert(c + ax * h)
            r1 = self.ring(c + ax * (h * 0.62), u, w, R * 0.6, R * 0.6, segs)
            r2 = self.ring(c + ax * 0.0, u, w, R, R, segs)
            r3 = self.ring(c - ax * 0.03, u, w, R * 0.97, R * 0.97, segs)
            for i in range(segs):
                self.face((apex, r1[i], r1[(i + 1) % segs]), mat_face)
            self.bridge(r1, r2, mat_face)
            self.bridge(r2, r3, mat_rim)
            self.face(tuple(reversed(r3)), mat_rim)

        def to_mesh(self, name, mats):
            me = bpy.data.meshes.new(name)
            me.from_pydata(self.v, [], self.f)
            for m in mats:
                me.materials.append(m)
            if self.m:
                me.polygons.foreach_set("material_index", self.m)
            if self.uv:
                uvl = me.uv_layers.new(name="UVMap")
                lv = [0] * len(me.loops)
                me.loops.foreach_get("vertex_index", lv)
                data = []
                for vi in lv:
                    data.extend(self.uv.get(vi, (0.0, 0.0)))
                uvl.data.foreach_set("uv", data)
            me.validate(clean_customdata=False)
            me.update()
            if self.f:
                me.shade_smooth()
                me.set_sharp_from_angle(angle=math.radians(52))
            return me

    # ------------------------------------------------------------------ materials
    FAR_GLOW = [0.06, 0.18]          # far-card emission (allies cream, Faded violet); build() may raise it per shot
    SHIELD_GLINT = float(os.environ.get("FILM_ARM_GLGAIN", "400"))   # peak of the sun-glint lobe in the shield mirror (x sun colour x bronze)

    def _attr(n, name, kind="INSTANCER"):
        a = n.new("ShaderNodeAttribute")
        a.attribute_type = kind
        a.attribute_name = name
        return a

    def _principled(n, base, rough, metal=0.0):
        b = n.new("ShaderNodeBsdfPrincipled")
        n.set(b, "Base Color", base if not isinstance(base, str) else core.hex_rgba(base))
        n.set(b, "Roughness", rough)
        n.set(b, "Metallic", metal)
        return b

    def _mix_rgb(n, fac, a, b):
        m = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MIX"})
        n._feed(m.inputs[0], fac)
        n._feed(m.inputs[6], a)
        n._feed(m.inputs[7], b)
        return m.outputs[2]

    def _cfeed(n, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            n.link(v, sock)
        else:
            sock.default_value = v

    class Mats:
        """All army materials (made once per build)."""

        def __init__(self, env=("#C9A27E", "#5B4A6E", "#B9B2A6", 1.0), sun=None):
            self.m = {}
            self.env = env
            self.sun = sun          # (to_sun unit vector, sun colour hex) for the shield glint lobe, or None

        def get(self, key):
            if key not in self.m:
                self.m[key] = getattr(self, "_" + key)()
            return self.m[key]

        def _new(self, name):
            mat = bpy.data.materials.new(name)
            mat.use_nodes = True
            n = core.Nodes(mat.node_tree, clear=True)
            out = n.new("ShaderNodeOutputMaterial")
            return mat, n, out

        def _cloth(self, name, col, dirt="#7D6E5C", rough=0.85, dirt_k=0.45):
            mat, n, out = self._new(name)
            tc = n.new("ShaderNodeTexCoord")
            rnd = _attr(n, "rnd")
            sep = n.new("ShaderNodeSeparateXYZ")
            n.link(tc.outputs["Object"], sep.inputs[0])
            nz = n.new("ShaderNodeTexNoise", Scale=9.0, Detail=4.0)
            n.link(tc.outputs["Object"], nz.inputs["Vector"])
            low = n.math("SUBTRACT", 1.0, n.math("MULTIPLY", sep.outputs["Z"], 1.6), clamp_=True)
            fac = n.math("MULTIPLY", n.math("ADD", low, n.math("MULTIPLY", nz.outputs["Fac"], 0.35)), dirt_k,
                         clamp_=True)
            tint = n.math("ADD", 0.86, n.math("MULTIPLY", rnd.outputs["Fac"], 0.22))
            base = _mix_rgb(n, fac, core.hex_rgba(col), core.hex_rgba(dirt))
            vm = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
            n.link(base, vm.inputs[0])
            n.link(tint, vm.inputs["Scale"])
            b = _principled(n, col, rough)
            n.link(vm.outputs[0], b.inputs["Base Color"])
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _a_cloth(self):
            return self._cloth("M_ARM_A_Cloth", "#EDE3CF")

        def _a_teal(self):
            return self._cloth("M_ARM_A_Teal", "#1F5C5A", dirt="#3E3A30", dirt_k=0.3)

        def _a_leather(self):
            return self._cloth("M_ARM_A_Leather", "#4A3528", dirt="#2E2620", rough=0.7, dirt_k=0.2)

        def _a_wood(self):
            return core.material("M_ARM_A_Wood", "#6B5136", rough=0.75)

        def _a_skin(self):
            return core.material("M_ARM_A_Skin", "#9C735A", rough=0.6)

        def _a_metal(self, name, col, rough, scale=40.0):
            mat, n, out = self._new(name)
            tc = n.new("ShaderNodeTexCoord")
            nz = n.new("ShaderNodeTexNoise", Scale=scale, Detail=3.0)
            n.link(tc.outputs["Object"], nz.inputs["Vector"])
            b = _principled(n, col, rough, 0.9)
            r = n.math("ADD", rough - 0.12, n.math("MULTIPLY", nz.outputs["Fac"], 0.25))
            n.link(r, b.inputs["Roughness"])
            geo = n.new("ShaderNodeNewGeometry")
            self._env_reflect(n, b, geo.outputs["Normal"], col, 0.55 if rough < 0.4 else 0.3)
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _a_mail(self):
            return self._a_metal("M_ARM_A_Mail", "#6A6A6E", 0.5, 60.0)

        def _a_steel(self):
            return self._a_metal("M_ARM_A_Steel", "#9A9A9E", 0.3, 20.0)

        def _a_bronze(self):
            """Mirror shield: convex bronze, metallic 1, roughness 0.04 (r3: was 0.12) so the low sun throws sharp
            glints off the domes, very faint hammer marks."""
            mat, n, out = self._new("M_ARM_A_Bronze")
            tc = n.new("ShaderNodeTexCoord")
            vor = n.new("ShaderNodeTexVoronoi", Scale=9.0)
            n.link(tc.outputs["Object"], vor.inputs["Vector"])
            bump = n.new("ShaderNodeBump", Strength=0.025, Distance=0.02)
            n.link(vor.outputs["Distance"], bump.inputs["Height"])
            rough, kenv = 0.04, 0.45
            if os.environ.get("FILM_ARM_BRONZE"):          # test override "rough,env_gain"
                rough, kenv = (float(v) for v in os.environ["FILM_ARM_BRONZE"].split(","))
            b = _principled(n, "#B07A3A", rough, 1.0)
            n.link(bump.outputs["Normal"], b.inputs["Normal"])
            self._env_reflect(n, b, bump.outputs["Normal"], "#B07A3A", kenv, glint=SHIELD_GLINT)
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _env_reflect(self, n, bsdf, normal, tint, k, glint=0.0):
            """The world gives metals almost no sky to reflect (indirect light is kept <= 0.05), so a mirror
            shield would read black. Add the visible sky / salt-plain radiance along the reflected ray as
            emission (horizon = the act's haze colour, zenith darker, ground = sunlit salt), tinted by the
            metal's colour: a reflection of what the camera itself sees."""
            hor, zen, gnd, gain = self.env
            geo = n.new("ShaderNodeNewGeometry")
            rv = n.new("ShaderNodeVectorMath", props={"operation": "REFLECT"})
            neg = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
            n.link(geo.outputs["Incoming"], neg.inputs[0])
            neg.inputs["Scale"].default_value = -1.0
            n.link(neg.outputs[0], rv.inputs[0])
            n.link(normal, rv.inputs[1])
            sep = n.new("ShaderNodeSeparateXYZ")
            n.link(rv.outputs[0], sep.inputs[0])
            up = n.math("POWER", n.math("MAXIMUM", sep.outputs["Z"], 0.0), 0.6)
            sky = _mix_rgb(n, up, core.hex_rgba(hor), core.hex_rgba(zen))
            below = n.math("LESS_THAN", sep.outputs["Z"], -0.02)
            env = _mix_rgb(n, below, sky, core.hex_rgba(gnd))
            tm = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
            tm.inputs[0].default_value = 1.0
            n.link(env, tm.inputs[6])
            tm.inputs[7].default_value = core.hex_rgba(tint)
            if not (glint > 0 and self.sun is not None and self.sun[0][2] > 0.0):
                n.link(tm.outputs[2], bsdf.inputs["Emission Color"])
                bsdf.inputs["Emission Strength"].default_value = gain * k
                return
            # r3: the sun disc itself, seen in the mirror. A real 0.53 deg sun on a convex 1.1 m dome makes a
            # highlight a few mm wide that 16 TAA samples miss at 40-100 % scale, so the disc and a ~2 deg
            # glare lobe are added to the reflected radiance (like the sky above, not occlusion-aware).
            ls, scol = self.sun
            dp = n.new("ShaderNodeVectorMath", props={"operation": "DOT_PRODUCT"})
            n.link(rv.outputs[0], dp.inputs[0])
            dp.inputs[1].default_value = ls
            # every convex dome holds a glint point; the marching bob sweeps it across the bronze, so each shield
            # flares white for ~0.3 s at its own moment (per-soldier rnd x world time) and glows dull between
            tw = _attr(n, "wc_tw", "VIEW_LAYER").outputs["Fac"]
            rnd = _attr(n, "rnd").outputs["Fac"]
            ph = n.math("ADD", n.math("MULTIPLY", tw, 0.7), n.math("MULTIPLY", rnd, 13.7))
            u = n.math("ADD", 0.5, n.math("MULTIPLY", n.math("SINE", n.math("MULTIPLY", ph, TAU)), 0.5))
            twk = n.math("DIVIDE", n.math("SUBTRACT", u, 0.86), 0.14, clamp_=True)
            twk = n.math("MULTIPLY", twk, twk)
            # a flare widens the lobe (exponent 160 -> 30): the tilted face, not just one point, takes the sun.
            # r3b: the steady lobe (160, weight 0.08) keeps a ~1 px sun point on every dome that faces the bisector,
            # so the crane in S02 sees the whole raised wall glitter, not a few twinkles
            # (r3c note: the low S02 hold looks into the sun, so a mirror can only send the sun into it at grazing
            # incidence (N.V ~0.05); raised shields are seen from below there. The glints belong to the crane-up,
            # where the camera passes ~25-40 deg above the wall = 2 x tilt + e.)
            lobe = n.math("POWER", n.math("MAXIMUM", dp.outputs["Value"], 0.0),
                          n.math("SUBTRACT", 160.0, n.math("MULTIPLY", twk, 130.0)))
            lobe = n.math("MULTIPLY", lobe, n.math("ADD", 0.08, n.math("MULTIPLY", twk, 0.92)))
            env_k = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
            n.link(tm.outputs[2], env_k.inputs[0])
            env_k.inputs["Scale"].default_value = gain * k
            sun_c = n.new("ShaderNodeMix", props={"data_type": "RGBA", "blend_type": "MULTIPLY"})
            sun_c.inputs[0].default_value = 1.0
            sun_c.inputs[6].default_value = core.hex_rgba(scol)
            sun_c.inputs[7].default_value = core.hex_rgba(tint)
            gl = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
            n.link(sun_c.outputs[2], gl.inputs[0])
            n.link(n.math("MULTIPLY", lobe, glint), gl.inputs["Scale"])
            add = n.new("ShaderNodeVectorMath", props={"operation": "ADD"})
            n.link(env_k.outputs[0], add.inputs[0])
            n.link(gl.outputs[0], add.inputs[1])
            n.link(add.outputs[0], bsdf.inputs["Emission Color"])
            bsdf.inputs["Emission Strength"].default_value = 1.0

        def _a_rim(self):
            return core.material("M_ARM_A_Rim", "#6E4A24", rough=0.35, metal=1.0)

        def _a_horse(self):
            mat, n, out = self._new("M_ARM_A_Horse")
            rnd = _attr(n, "rnd")
            ramp = n.ramp([(0.0, core.hex_rgba("#3E2A1E")), (0.4, core.hex_rgba("#5A3E2B")),
                           (0.7, core.hex_rgba("#7A7470")), (1.0, core.hex_rgba("#9A8466"))],
                          fac=rnd.outputs["Fac"], interpolation="CONSTANT")
            b = _principled(n, "#5A3E2B", 0.6)
            n.link(ramp.outputs["Color"], b.inputs["Base Color"])
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _a_banner(self):
            """Cream field, teal horizontal line, bronze half-sun sitting on the line (no rays)."""
            mat, n, out = self._new("M_ARM_A_Banner")
            uvn = n.new("ShaderNodeUVMap")
            uvn.uv_map = "UVMap"
            sep = n.new("ShaderNodeSeparateXYZ")
            n.link(uvn.outputs["UV"], sep.inputs[0])
            u, v = sep.outputs["X"], sep.outputs["Y"]
            line = n.math("MULTIPLY", n.math("GREATER_THAN", v, 0.33), n.math("LESS_THAN", v, 0.40))
            du = n.math("SUBTRACT", u, 0.5)
            dv = n.math("SUBTRACT", v, 0.40)
            r = n.math("SQRT", n.math("ADD", n.math("MULTIPLY", du, du), n.math("MULTIPLY", dv, dv)))
            disc = n.math("MULTIPLY", n.math("LESS_THAN", r, 0.25), n.math("GREATER_THAN", v, 0.40))
            fringe = n.math("LESS_THAN", v, 0.05)
            col = _mix_rgb(n, line, core.hex_rgba("#EDE3CF"), core.hex_rgba("#1F5C5A"))
            col = _mix_rgb(n, disc, col, core.hex_rgba("#B07A3A"))
            col = _mix_rgb(n, fringe, col, core.hex_rgba("#1F5C5A"))
            b = _principled(n, "#EDE3CF", 0.8)
            n.link(col, b.inputs["Base Color"])
            met = n.math("MULTIPLY", disc, 0.6)
            n.link(met, b.inputs["Metallic"])
            if "Sheen Weight" in b.inputs:
                b.inputs["Sheen Weight"].default_value = 0.3
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _a_card(self):
            # r3: a faint cream self-glow so the far allied band still reads after sunset (S16)
            return core.material("M_ARM_A_Card", "#D8CCB4", rough=0.8, metal=0.1, emission="#EDE3CF",
                                 strength=FAR_GLOW[0])

        def _a_cardflag(self):
            return core.material("M_ARM_A_CardFlag", "#E3D7BF", rough=0.8)

        # ----------------------------------------------------- the Faded: charcoal skin, violet cracks,
        # bottom-up dissolve with an ember edge, gold-white heat when the dish beam hits
        def _f_skin_like(self, name, base_hex, base2_hex, rough, crack_scale, crack_w, crack_str):
            mat, n, out = self._new(name)
            tc = n.new("ShaderNodeTexCoord")
            rnd = _attr(n, "rnd").outputs["Fac"]
            dis = _attr(n, "dis").outputs["Fac"]
            hot = _attr(n, "hot").outputs["Fac"]
            burn = _attr(n, "bu").outputs["Fac"]
            off = n.new("ShaderNodeVectorMath", props={"operation": "ADD"})
            n.link(tc.outputs["Object"], off.inputs[0])
            cv = n.new("ShaderNodeCombineXYZ")
            for s in ("X", "Y", "Z"):
                n.link(n.math("MULTIPLY", rnd, 13.7), cv.inputs[s])
            n.link(cv.outputs[0], off.inputs[1])
            vor = n.new("ShaderNodeTexVoronoi", Scale=crack_scale, props={"feature": "DISTANCE_TO_EDGE"})
            n.link(off.outputs[0], vor.inputs["Vector"])
            crack = n.math("SUBTRACT", 1.0, n.math("DIVIDE", vor.outputs["Distance"], crack_w), clamp_=True)
            cm = n.new("ShaderNodeTexNoise", Scale=1.6, Detail=2.0)
            n.link(off.outputs[0], cm.inputs["Vector"])
            crack = n.math("MULTIPLY", crack, n.math("DIVIDE", n.math("SUBTRACT", cm.outputs["Fac"], 0.48), 0.1,
                                                     clamp_=True))
            nz = n.new("ShaderNodeTexNoise", Scale=5.0, Detail=5.0)
            n.link(off.outputs[0], nz.inputs["Vector"])
            base = _mix_rgb(n, nz.outputs["Fac"], core.hex_rgba(base_hex), core.hex_rgba(base2_hex))
            base = _mix_rgb(n, n.math("MULTIPLY", hot, 0.6), base, core.hex_rgba("#5A4030"))
            # dissolve (object-space z, bottom-up, noisy front)
            sep = n.new("ShaderNodeSeparateXYZ")
            n.link(tc.outputs["Object"], sep.inputs[0])
            nd = n.new("ShaderNodeTexNoise", Scale=4.0, Detail=3.0)
            n.link(off.outputs[0], nd.inputs["Vector"])
            m = n.math("ADD", n.math("DIVIDE", sep.outputs["Z"], 2.1),
                       n.math("MULTIPLY", n.math("SUBTRACT", nd.outputs["Fac"], 0.5), 0.45))
            front = n.math("SUBTRACT", n.math("MULTIPLY", dis, 1.45), 0.27)
            keep = n.math("GREATER_THAN", m, front)
            edge = n.math("MULTIPLY", n.math("LESS_THAN", m, n.math("ADD", front, 0.07)), keep)
            edge = n.math("MULTIPLY", edge, n.math("GREATER_THAN", dis, 0.002))
            edge = n.math("MULTIPLY", edge, _attr(n, "emb").outputs["Fac"])
            ecol = _mix_rgb(n, burn, core.hex_rgba("#B48CFF"), core.hex_rgba("#FFE2A8"))
            ccol = _mix_rgb(n, hot, core.hex_rgba("#7A4BD1"), core.hex_rgba("#FFE2A8"))
            ccol = _mix_rgb(n, edge, ccol, ecol)
            stren = n.math("ADD", n.math("MULTIPLY", crack, n.math("ADD", crack_str, n.math("MULTIPLY", hot, 9.0))),
                           n.math("ADD", n.math("MULTIPLY", edge, 7.0), n.math("MULTIPLY", hot, 0.25)))
            b = _principled(n, base_hex, rough)
            if "Specular IOR Level" in b.inputs:
                b.inputs["Specular IOR Level"].default_value = 0.25
            n.link(base, b.inputs["Base Color"])
            n.link(ccol, b.inputs["Emission Color"])
            n.link(stren, b.inputs["Emission Strength"])
            n.link(n.math("ADD", rough - 0.1, n.math("MULTIPLY", nz.outputs["Fac"], 0.2)), b.inputs["Roughness"])
            n.link(keep, b.inputs["Alpha"])
            n.link(b.outputs[0], out.inputs["Surface"])
            mat.surface_render_method = "DITHERED"
            if hasattr(mat, "use_transparent_shadow"):
                mat.use_transparent_shadow = True
            return mat

        def _f_skin(self):
            return self._f_skin_like("M_ARM_F_Skin", "#131116", "#1E1A22", 0.6, 2.6, 0.014, 1.6)   # r3: darker

        def _f_slag(self):
            return self._f_skin_like("M_ARM_F_Slag", "#141218", "#2A2030", 0.35, 6.0, 0.03, 1.6)

        def _f_eye(self):
            mat, n, out = self._new("M_ARM_F_Eye")
            hot = _attr(n, "hot").outputs["Fac"]
            em = n.new("ShaderNodeEmission")
            col = _mix_rgb(n, hot, core.hex_rgba("#9B6BFF"), core.hex_rgba("#FFE2A8"))
            n.link(col, em.inputs["Color"])
            em.inputs["Strength"].default_value = 5.0
            n.link(em.outputs[0], out.inputs["Surface"])
            return mat

        def _f_heap(self):
            mat, n, out = self._new("M_ARM_F_Heap")
            tc = n.new("ShaderNodeTexCoord")
            age = _attr(n, "age").outputs["Fac"]
            burn = _attr(n, "bu").outputs["Fac"]
            nz = n.new("ShaderNodeTexNoise", Scale=7.0, Detail=6.0)
            n.link(tc.outputs["Object"], nz.inputs["Vector"])
            base = _mix_rgb(n, burn, core.hex_rgba("#76737A"), core.hex_rgba("#8E887E"))
            base = _mix_rgb(n, n.math("MULTIPLY", n.math("GREATER_THAN", nz.outputs["Fac"], 0.66), 0.7), base,
                            core.hex_rgba("#2A2628"))
            ember = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, n.math("DIVIDE", age, 1.6), clamp_=True),
                           n.math("GREATER_THAN", nz.outputs["Fac"], 0.55))
            b = _principled(n, "#A9A399", 0.95)
            n.link(base, b.inputs["Base Color"])
            n.set(b, "Emission Color", core.hex_rgba("#E2622B"))
            n.link(n.math("MULTIPLY", ember, 2.5), b.inputs["Emission Strength"])
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _f_ash(self):
            mat, n, out = self._new("M_ARM_F_Ash")
            uvn = n.new("ShaderNodeUVMap")
            uvn.uv_map = "UVMap"
            age = _attr(n, "age").outputs["Fac"]
            burn = _attr(n, "bu").outputs["Fac"]
            sep = n.new("ShaderNodeSeparateXYZ")
            n.link(uvn.outputs["UV"], sep.inputs[0])
            du = n.math("SUBTRACT", sep.outputs["X"], 0.5)
            dv = n.math("SUBTRACT", sep.outputs["Y"], 0.5)
            r = n.math("MULTIPLY", n.math("SQRT", n.math("ADD", n.math("MULTIPLY", du, du),
                                                         n.math("MULTIPLY", dv, dv))), 2.0)
            nz = n.new("ShaderNodeTexNoise", Scale=5.0, Detail=4.0)
            tc = n.new("ShaderNodeTexCoord")
            n.link(tc.outputs["Object"], nz.inputs["Vector"])
            puff = n.math("MULTIPLY", n.math("SUBTRACT", 1.0, r, clamp_=True), nz.outputs["Fac"])
            fade = n.math("POWER", n.math("SUBTRACT", 1.0, age, clamp_=True), 1.5)
            alpha = n.math("MULTIPLY", n.math("MULTIPLY", puff, fade), 1.6, clamp_=True)
            col = _mix_rgb(n, burn, core.hex_rgba("#8C8494"), core.hex_rgba("#E8DCC8"))
            b = _principled(n, "#C8C0B4", 1.0)
            n.link(col, b.inputs["Base Color"])
            n.link(col, b.inputs["Emission Color"])
            n.link(n.math("MULTIPLY", n.math("MULTIPLY", burn, fade), 1.5), b.inputs["Emission Strength"])
            n.link(alpha, b.inputs["Alpha"])
            n.link(b.outputs[0], out.inputs["Surface"])
            mat.surface_render_method = "DITHERED"
            return mat

        def _f_card(self):
            m = core.material("M_ARM_F_Card", "#1E1C22", rough=0.7, emission="#7A4BD1", strength=FAR_GLOW[1])
            return m

        # ----------------------------------------------------- golems
        def _g_rock(self):
            """r3: Faded-charcoal stone, roughness 0.9, low specular. A sun-facing face of the golem gets ~16x the
            plain's light at a 2-4 deg sun, so the albedo sits below #1E1C22 (mean ~#0E0D11) for the stone to
            read charcoal, not tan; per-boulder value spread, salt crust on up-facing faces, organic violet
            fissures glowing ~2.6 so they hold against the orange sun."""
            mat, n, out = self._new("M_ARM_G_Rock")
            tc = n.new("ShaderNodeTexCoord")
            geo = n.new("ShaderNodeNewGeometry")
            oi = n.new("ShaderNodeObjectInfo")
            vein = _attr(n, "vein", "OBJECT").outputs["Fac"]
            co = tc.outputs["Object"]
            # distorted coordinates: fissures wander instead of drawing a polygon lattice
            dn = n.new("ShaderNodeTexNoise", Scale=0.9, Detail=3.0)
            n.link(co, dn.inputs["Vector"])
            dv = n.new("ShaderNodeVectorMath", props={"operation": "MULTIPLY_ADD"})
            n.link(dn.outputs["Color"], dv.inputs[0])
            dv.inputs[1].default_value = (0.9, 0.9, 0.9)
            n.link(co, dv.inputs[2])
            dco = dv.outputs[0]
            n1 = n.new("ShaderNodeTexNoise", Scale=0.6, Detail=4.0, Roughness=0.55)
            n.link(co, n1.inputs["Vector"])
            n2 = n.new("ShaderNodeTexNoise", Scale=5.0, Detail=5.0, Roughness=0.6)
            n.link(co, n2.inputs["Vector"])
            n3 = n.new("ShaderNodeTexNoise", Scale=22.0, Detail=3.0)
            n.link(co, n3.inputs["Vector"])
            # r3b: sparse seams (~2.5 % of the surface instead of ~9 %): a dense web averaged to a lavender body
            # at S03/S05 distances ('little violet robots'); now the stone stays charcoal and the seams stay bright
            vor = n.new("ShaderNodeTexVoronoi", Scale=0.42, props={"feature": "DISTANCE_TO_EDGE"})
            n.link(dco, vor.inputs["Vector"])
            vor2 = n.new("ShaderNodeTexVoronoi", Scale=1.9, props={"feature": "DISTANCE_TO_EDGE"})
            n.link(dco, vor2.inputs["Vector"])
            fis1 = n.math("SUBTRACT", 1.0, n.math("DIVIDE", vor.outputs["Distance"], 0.024), clamp_=True)
            fis1 = n.math("MULTIPLY", fis1, n.math("GREATER_THAN", n1.outputs["Fac"], 0.5))
            fis2 = n.math("SUBTRACT", 1.0, n.math("DIVIDE", vor2.outputs["Distance"], 0.016), clamp_=True)
            fis2 = n.math("MULTIPLY", fis2, n.math("GREATER_THAN", n2.outputs["Fac"], 0.66))
            fis = n.math("MAXIMUM", fis1, n.math("MULTIPLY", fis2, 0.6))
            # value: per-boulder spread (x0.6-1.5) times blotches and grain
            per = n.math("ADD", 0.6, n.math("MULTIPLY", oi.outputs["Random"], 0.9))
            tone = n.math("ADD", n.math("MULTIPLY", n1.outputs["Fac"], 0.6), n.math("MULTIPLY", n3.outputs["Fac"], 0.5))
            # r3b: cool charcoal (blue ~2.4x red in linear) so the 2400-2700 K key lands near neutral grey on the
            # lit faces instead of olive / tan, and the sky-lit sides go blue-black
            base = _mix_rgb(n, n.math("SUBTRACT", tone, 0.2, clamp_=True), core.hex_rgba("#0A0B12"),
                            core.hex_rgba("#11131F"))
            vm = n.new("ShaderNodeVectorMath", props={"operation": "SCALE"})
            n.link(base, vm.inputs[0])
            n.link(per, vm.inputs["Scale"])
            base = vm.outputs[0]
            base = _mix_rgb(n, n.math("MULTIPLY", fis, 0.9), base, core.hex_rgba("#060507"))
            sepn = n.new("ShaderNodeSeparateXYZ")
            n.link(geo.outputs["Normal"], sepn.inputs[0])
            up = n.math("DIVIDE", n.math("SUBTRACT", sepn.outputs["Z"], 0.6), 0.25, clamp_=True)
            salt = n.math("MULTIPLY", up, n.math("DIVIDE", n.math("SUBTRACT", n2.outputs["Fac"], 0.45), 0.12,
                                                 clamp_=True))
            base = _mix_rgb(n, n.math("MULTIPLY", salt, 0.7), base, core.hex_rgba("#8E887E"))
            bump = n.new("ShaderNodeBump", Strength=0.3, Distance=0.05)
            h = n.math("SUBTRACT", n.math("MULTIPLY", n3.outputs["Fac"], 0.5), n.math("MULTIPLY", fis, 0.7))
            n.link(h, bump.inputs["Height"])
            b = _principled(n, "#141318", 0.9)
            if "Specular IOR Level" in b.inputs:
                b.inputs["Specular IOR Level"].default_value = 0.15
            n.link(base, b.inputs["Base Color"])
            n.link(n.math("ADD", 0.86, n.math("MULTIPLY", salt, 0.08)), b.inputs["Roughness"])
            n.link(bump.outputs["Normal"], b.inputs["Normal"])
            n.set(b, "Emission Color", core.hex_rgba("#7A4BD1"))
            # r3c: at S03-S05 / S12 distances (250-800 m) the sub-pixel seams average into a violet-blue body
            # ('little violet robots'); fade them to 40 % beyond ~150 m so far golems stay charcoal silhouettes
            # with a violet glint, while G1 in S07 (25-40 m) keeps the full 2.6
            cam = n.new("ShaderNodeCameraData")
            dfar = n.math("MINIMUM", 1.0, n.math("MAXIMUM", 0.4, n.math("DIVIDE", 150.0, n.math(
                "MAXIMUM", cam.outputs["View Distance"], 1.0))))
            n.link(n.math("MULTIPLY", fis, n.math("MULTIPLY", n.math("MULTIPLY", vein, 2.6), dfar)),
                   b.inputs["Emission Strength"])
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _g_chain(self):
            mat, n, out = self._new("M_ARM_G_Chain")
            glow = _attr(n, "glow", "OBJECT").outputs["Fac"]
            vein = _attr(n, "vein", "OBJECT").outputs["Fac"]
            b = _principled(n, "#2B2A2E", 0.42, 1.0)
            col = _mix_rgb(n, n.math("MINIMUM", glow, 1.0), core.hex_rgba("#7A4BD1"), core.hex_rgba("#FFE2A8"))
            n.link(col, b.inputs["Emission Color"])
            n.link(n.math("ADD", n.math("MULTIPLY", glow, 5.0), n.math("MULTIPLY", vein, 0.12)),
                   b.inputs["Emission Strength"])
            n.link(b.outputs[0], out.inputs["Surface"])
            return mat

        def _g_heart(self):
            mat, n, out = self._new("M_ARM_G_Heart")
            core_ = _attr(n, "core", "OBJECT").outputs["Fac"]
            tc = n.new("ShaderNodeTexCoord")
            nz = n.new("ShaderNodeTexNoise", Scale=3.0, Detail=3.0)
            n.link(tc.outputs["Object"], nz.inputs["Vector"])
            em = n.new("ShaderNodeEmission")
            col = _mix_rgb(n, n.math("MULTIPLY", nz.outputs["Fac"], 0.8), core.hex_rgba("#7A4BD1"),
                           core.hex_rgba("#C9B2FF"))
            n.link(col, em.inputs["Color"])
            n.link(n.math("MULTIPLY", core_, n.math("ADD", 0.8, n.math("MULTIPLY", nz.outputs["Fac"], 1.6))),
                   em.inputs["Strength"])
            n.link(em.outputs[0], out.inputs["Surface"])
            return mat

    # ------------------------------------------------------------------ humanoid FK
    DIM_ALLY = dict(hip=0.94, thigh=0.46, shin=0.46, ankle=0.07, hipw=0.10, spine=0.50, shw=0.21,
                    ua=0.30, fa=0.28, neck=0.09, head=0.12)
    DIM_THRALL = dict(hip=1.08, thigh=0.56, shin=0.57, ankle=0.06, hipw=0.11, spine=0.64, shw=0.25,
                      ua=0.47, fa=0.46, neck=0.14, head=0.13)

    def walk_feet(phi, L, beta, lift, width):
        out = []
        for side, ph in ((1.0, phi), (-1.0, phi + 0.5)):
            ph %= 1.0
            if ph < beta:
                x = beta * L / 2 - ph * L
                z = 0.0
            else:
                s = (ph - beta) / (1 - beta)
                x = -beta * L / 2 + beta * L * _ss(s)
                z = lift * math.sin(math.pi * s)
            out.append(Vector((x, side * width, z)))
        return out

    def hum_joints(D, P):
        """World-free joint positions (body frame, +X forward) for pose P."""
        J = {}
        pc = Vector((0.0, 0.0, D["hip"] + P.get("bob", 0.0)))
        twist = P.get("twist", 0.0)
        Mp = _rz(twist * 0.35) @ _ry(P.get("plean", 0.0))
        Mc = _rz(twist) @ _ry(P.get("lean", 0.0)) @ _rx(P.get("roll", 0.0))
        J["pc"], J["Mp"], J["Mc"] = pc, Mp, Mc
        top = pc + Mc @ Vector((0, 0, D["spine"]))
        J["top"] = top
        Mh = Mc @ _ry(P.get("head_pitch", 0.0)) @ _rz(P.get("head_yaw", 0.0))
        J["Mh"] = Mh
        J["head"] = top + Mh @ Vector((0.03, 0, D["neck"] + D["head"] * 0.95))
        for s, side in (("L", 1.0), ("R", -1.0)):
            sh = top + Mc @ Vector((0, side * D["shw"], -0.05))
            hip = pc + Mp @ Vector((0, side * D["hipw"], -0.03))
            foot = P["foot" + s]
            ank = foot + Vector((0, 0, D["ankle"]))
            knee, ank2 = _ik2(hip, ank, D["thigh"], D["shin"], Vector((1.0, side * 0.15, 0.0)))
            hand = P["hand" + s]
            pole = P.get("pole" + s, Vector((-0.6, side * 0.8, -0.4)))
            elb, hand2 = _ik2(sh, hand, D["ua"], D["fa"], pole)
            J["sh" + s], J["hip" + s], J["knee" + s], J["ank" + s] = sh, hip, knee, ank2
            J["elb" + s], J["hand" + s] = elb, hand2
            J["foot" + s] = foot
        return J

    def ally_body(mb, J, D, mat, lod, kind, P):
        """Sunward soldier: mail, cream (or teal) tabard, teal belt, steel helm with a teal crest."""
        cl = mat["teal"] if kind == PIKE else mat["cloth"]
        belt = mat["cloth"] if kind == PIKE else mat["teal"]
        pc, Mp, Mc, top = J["pc"], J["Mp"], J["Mc"], J["top"]
        X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        if lod == 0:
            rings = [
                (pc + Mp @ Vector((0.0, 0, -0.36)), Mp @ X, Mp @ Y, 0.25, 0.22),
                (pc + Mp @ Vector((0.0, 0, -0.05)), Mp @ X, Mp @ Y, 0.17, 0.19),
                (pc + Mc @ Vector((0.0, 0, 0.12)), Mc @ X, Mc @ Y, 0.15, 0.17),
                (pc + Mc @ Vector((0.02, 0, 0.34)), Mc @ X, Mc @ Y, 0.15, 0.21),
                (top + Mc @ Vector((0, 0, -0.03)), Mc @ X, Mc @ Y, 0.11, 0.21),
                (top + Mc @ Vector((0.01, 0, 0.07)), Mc @ X, Mc @ Y, 0.06, 0.06),
            ]
            mb.tube(rings, 8, [cl, belt, cl, mat["mail"], mat["mail"]], cap0=False, cap1=True)
            for s in ("L", "R"):
                mb.prism(J["hip" + s], J["knee" + s], 0.075, 0.058, 6, mat["mail"])
                mb.prism(J["knee" + s], J["ank" + s], 0.058, 0.046, 6, mat["leather"])
                a = J["ank" + s]
                mb.prism(a + Vector((-0.06, 0, -0.04)), a + Vector((0.18, 0, -0.04)), 0.05, 0.04, 4,
                         mat["leather"], ref=Z)
                mb.prism(J["sh" + s], J["elb" + s], 0.055, 0.047, 6, mat["mail"])
                mb.prism(J["elb" + s], J["hand" + s], 0.047, 0.038, 6, mat["leather"])
                mb.ellipsoid(J["hand" + s], Mc, (0.045, 0.04, 0.05), 4, 2, mat["leather"])
            h, Mh = J["head"], J["Mh"]
            mb.ellipsoid(h + Mh @ Vector((0.02, 0, -0.03)), Mh, (0.095, 0.085, 0.11), 6, 3, mat["skin"])
            mb.ellipsoid(h + Mh @ Vector((0, 0, 0.0)), Mh, (0.125, 0.12, 0.14), 8, 3, mat["steel"], lower=0.0)
            br = [h + Mh @ Vector((0, 0, 0.0)), Mh @ X, Mh @ Y]
            mb.tube([(br[0], br[1], br[2], 0.125, 0.12), (br[0] + Mh @ Vector((0, 0, -0.02)), br[1], br[2], 0.19, 0.18)],
                    8, [mat["steel"]], cap0=False, cap1=False)
            mb.box(h + Mh @ Vector((-0.01, 0, 0.13)), Mh, (0.24, 0.025, 0.06), mat["teal"])
        else:
            mb.tube([(pc + Mp @ Vector((0, 0, -0.34)), Mp @ X, Mp @ Y, 0.22, 0.2),
                     (pc + Mc @ Vector((0, 0, 0.15)), Mc @ X, Mc @ Y, 0.15, 0.18),
                     (top, Mc @ X, Mc @ Y, 0.11, 0.21)], 4, [cl, mat["mail"]], cap0=False, cap1=True)
            for s in ("L", "R"):
                mb.prism(J["hip" + s], J["ank" + s], 0.07, 0.05, 3, mat["leather"], caps=(False, False))
                mb.prism(J["sh" + s], J["hand" + s], 0.05, 0.04, 3, mat["mail"], caps=(False, False))
            mb.ellipsoid(J["head"], J["Mh"], (0.13, 0.12, 0.14), 4, 2, mat["steel"], cap=False)

    def ally_gear(mb, J, P, mat, lod):
        if P.get("shield"):
            c, nrm = P["shield"]
            mb.shield(c, nrm, 0.55, mat["bronze"], mat["rim"], segs=12 if lod == 0 else 6, lod=lod)
        if P.get("spear"):
            p0, p1, r, tip = P["spear"]
            p0, p1 = Vector(p0), Vector(p1)
            d = (p1 - p0).normalized()
            if lod == 0:
                mb.prism(p0, p1, r, r * 0.9, 4, mat["wood"], caps=(True, False))
                mb.cone(p1, p1 + d * tip, r * 2.2, 4, mat["steel"])
            else:
                mb.prism(p0, p1 + d * tip, r * 1.6, r * 0.8, 3, mat["wood"], caps=(False, False))

    # ---------------------------------------------------------- ally poses
    SHIELD_N_UP = Vector((-math.sin(math.radians(14.0)), 0.0, math.cos(math.radians(14.0))))

    def shield_up(tilt_deg, roll_deg=0.0):
        """Overhead shield face normal tilted tilt_deg toward the sun (-X, body frame) and rolled sideways."""
        t, r = math.radians(tilt_deg), math.radians(roll_deg)
        return Vector((-math.sin(t) * math.cos(r), math.sin(r), math.cos(t) * math.cos(r))).normalized()

    def ally_pose(kind, label, i, n):
        D = DIM_ALLY
        P = {}
        phi = i / n
        tilt_set = 1
        if label == "over":           # r3: N_TILT tilt sets of N_OVER walk poses each
            tilt_set, phi = divmod(i, N_OVER)
            phi = phi / N_OVER
        stand_feet = [Vector((0.05, 0.13, 0)), Vector((-0.08, -0.13, 0))]
        if label in ("march", "over"):
            fl, fr = walk_feet(phi, ALLY_STRIDE, 0.55, 0.09, 0.11)
            P["bob"] = -0.03 * math.cos(4 * math.pi * phi) - 0.02
            P["lean"] = 0.05
            P["twist"] = 0.08 * math.sin(TAU * phi)
            swing = math.sin(TAU * phi)
        elif label == "raise":
            fl, fr = walk_feet(0.25 + 0.5 * (i % 2), ALLY_STRIDE, 0.55, 0.0, 0.11)
            P["bob"] = -0.02
            P["lean"] = 0.02
            swing = 0.0
        elif label == "fight":
            fl, fr = Vector((0.32, 0.17, 0)), Vector((-0.35, -0.16, 0))
            P["bob"] = -0.09
            P["lean"] = 0.18 + 0.06 * math.sin(TAU * phi)
            P["twist"] = -0.15 + 0.2 * math.sin(TAU * phi)
            swing = 0.0
        else:   # halt / idle / stand
            fl, fr = stand_feet if i % 2 == 0 else [Vector((0.0, 0.14, 0)), Vector((0.02, -0.14, 0))]
            P["bob"] = -0.01
            P["lean"] = 0.02
            P["head_pitch"] = -0.05 * (i % 2)
            swing = 0.0
        P["footL"], P["footR"] = fl, fr
        hz = D["hip"] + P.get("bob", 0)
        # arms and gear
        if kind == INF:
            if label == "march":
                P["handL"] = Vector((0.16 - 0.06 * swing, 0.30, hz + 0.08))
                P["shield"] = (Vector((0.22 - 0.06 * swing, 0.36, hz + 0.18)), Vector((0.55, 0.85, 0.05)))
                P["handR"] = Vector((0.12 + 0.05 * swing, -0.28, hz + 0.22))
                sx_, sy_ = 0.07 + 0.09 * math.sin(TAU * phi + 0.7), 0.05 * math.cos(TAU * phi)   # r3: spear sway
                P["spear"] = (P["handR"] + Vector((-sx_ * 0.6, -sy_ * 0.6, -0.75)), P["handR"] + Vector((sx_, sy_, 1.25)),
                              0.016, 0.22)
            elif label in ("raise", "over"):
                k = (i + 1) / 4.0 if label == "raise" else 1.0
                c0 = Vector((0.22, 0.36, hz + 0.18))
                c1 = Vector((0.0, 0.16, hz + 1.12))
                c = c0.lerp(c1, _ss(k)) + Vector((0, 0, 0.25 * math.sin(math.pi * k)))
                n0 = Vector((0.55, 0.85, 0.05)).normalized()
                if label == "over":   # the tilt bobs +-1.2 deg and rolls +-2.5 deg with the step: glints twinkle
                    up = shield_up(SHIELD_TILTS[tilt_set % N_TILT] + 1.2 * math.sin(TAU * phi),
                                   2.5 * math.sin(TAU * phi + 1.3 * tilt_set))
                else:
                    up = SHIELD_N_UP
                nn = n0.lerp(up, _ss(k)).normalized()
                P["shield"] = (c, nn)
                P["handL"] = c - nn * 0.12
                P["poleL"] = Vector((0.2, 1.0, -0.4))
                P["handR"] = Vector((0.1 + 0.04 * swing, -0.36, hz + 0.22))
                P["spear"] = (P["handR"] + Vector((0.0, 0, -0.75)), P["handR"] + Vector((0.06, 0, 1.25)), 0.016, 0.22)
                P["head_pitch"] = -0.15 * _ss(k)
            elif label == "fight":
                P["handL"] = Vector((0.42, 0.18, hz + 0.32))
                P["shield"] = (Vector((0.5, 0.15, hz + 0.38)), Vector((1.0, 0.25, 0.1)))
                th = 0.5 + 0.5 * math.sin(TAU * phi)
                P["handR"] = Vector((0.05 + 0.45 * th, -0.24, hz + 0.55))
                P["poleR"] = Vector((-0.5, -1.0, -0.5))
                P["spear"] = (P["handR"] + Vector((-0.9, 0.0, -0.06)), P["handR"] + Vector((1.2, 0.03, 0.08)),
                              0.016, 0.22)
            else:
                P["handL"] = Vector((0.14, 0.30, hz + 0.05))
                P["shield"] = (Vector((0.2, 0.37, hz + 0.15)), Vector((0.5, 0.86, 0.05)))
                P["handR"] = Vector((0.1, -0.27, hz + 0.2))
                P["spear"] = (Vector((0.1, -0.27, 0.02)), Vector((0.1, -0.27, 2.02)), 0.016, 0.22)
        elif kind == PIKE:
            if label == "level":
                P["handL"] = Vector((0.35, 0.05, hz + 0.40))
                P["handR"] = Vector((-0.12, -0.18, hz + 0.32))
                P["poleR"] = Vector((-0.5, -1, -0.6))
                d = (P["handL"] - P["handR"]).normalized()
                P["spear"] = (P["handR"] - d * 1.2, P["handR"] + d * 3.05, 0.02, 0.25)
                P["lean"] = 0.15 + 0.04 * (i % 2)
            else:
                P["handR"] = Vector((0.14, -0.26, hz + 0.32 - 0.02 * swing))
                P["handL"] = Vector((0.16 - 0.08 * swing, 0.22, hz - 0.02))
                sx_, sy_ = 0.18 + 0.12 * math.sin(TAU * phi + 0.4), 0.09 * math.cos(TAU * phi + 1.1)   # r3: sway
                P["spear"] = (P["handR"] + Vector((-0.04 - sx_ * 0.3, -sy_ * 0.3, -1.1)),
                              P["handR"] + Vector((sx_, sy_, 3.15)), 0.02, 0.25)
        elif kind == STD:
            P["handL"] = Vector((0.34, -0.02, hz + 0.45))
            P["handR"] = Vector((0.34, -0.04, hz + 0.05))
            P["poleL"] = Vector((-0.3, 1.0, -0.3))
            P["poleR"] = Vector((-0.3, -1.0, -0.3))
        elif kind == CREW:
            if label == "work":
                P["handL"] = Vector((0.42, 0.18, hz + 0.25 + 0.08 * (i % 2)))
                P["handR"] = Vector((0.42, -0.18, hz + 0.33 - 0.08 * (i % 2)))
                P["lean"] = 0.25
            else:
                P["handL"] = Vector((0.04, 0.27, hz - 0.12))
                P["handR"] = Vector((0.2, -0.2, hz + 0.45))     # shading the eyes, looking at the field
                P["head_pitch"] = 0.05
        return P

    def build_ally_pose(kind, label, i, n, lod, mat):
        mb = MB()
        P = ally_pose(kind, label, i, n)
        J = hum_joints(DIM_ALLY, P)
        ally_body(mb, J, DIM_ALLY, mat, lod, kind, P)
        ally_gear(mb, J, P, mat, lod)
        return mb

    # ---------------------------------------------------------- cavalry
    def build_cav_pose(label, i, n, lod, mat):
        mb = MB()
        X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        phi = i / n
        if label == "gallop":
            pitch = 0.07 * math.sin(TAU * phi)
            lift = 0.06 * math.cos(TAU * phi)
            phases = {"FL": 0.45, "FR": 0.55, "HL": 0.0, "HR": 0.1}
        elif label == "melee":
            pitch = -0.12 - 0.08 * math.sin(TAU * phi)       # rearing slightly
            lift = 0.05
            phases = None
        else:
            pitch, lift, phases = 0.0, 0.0, None
        Mb = _ry(pitch)
        body_c = Vector((0, 0, 1.38 + lift))
        legs = {"FL": (0.62, 0.2), "FR": (0.62, -0.2), "HL": (-0.62, 0.2), "HR": (-0.62, -0.2)}
        joints = {}
        for k, (lx, ly) in legs.items():
            hipj = body_c + Mb @ Vector((lx, ly, -0.18))
            if phases:
                ph = (phi + phases[k]) % 1.0
                beta = 0.3
                if ph < beta:
                    fx = 0.45 - ph / beta * 0.9
                    fz = 0.0
                else:
                    s = (ph - beta) / (1 - beta)
                    fx = -0.45 + 0.9 * _ss(s)
                    fz = 0.3 * math.sin(math.pi * s)
                foot = Vector((lx + fx * 1.4, ly, fz))
            elif label == "melee" and k.startswith("F"):
                foot = Vector((lx + 0.35, ly, 0.35 + 0.25 * (i % 2 if k == "FL" else 1 - i % 2)))
            else:
                foot = Vector((lx + (0.05 if k.startswith("F") else -0.05), ly, 0.0))
            bend = Vector((-1, 0, 0)) if k.startswith("F") else Vector((1, 0, 0))
            knee, ank = _ik2(hipj, foot + Vector((0, 0, 0.06)), 0.62, 0.66, bend)
            joints[k] = (hipj, knee, ank)
        sides = 8 if lod == 0 else 4
        rings = [(body_c + Mb @ Vector((-0.95, 0, 0.02)), Mb @ Z, Mb @ Y, 0.0001, 0.0001),
                 (body_c + Mb @ Vector((-0.85, 0, 0.0)), Mb @ Z, Mb @ Y, 0.30, 0.25),
                 (body_c + Mb @ Vector((-0.3, 0, -0.02)), Mb @ Z, Mb @ Y, 0.38, 0.3),
                 (body_c + Mb @ Vector((0.35, 0, 0.0)), Mb @ Z, Mb @ Y, 0.38, 0.29),
                 (body_c + Mb @ Vector((0.85, 0, 0.12)), Mb @ Z, Mb @ Y, 0.27, 0.22)]
        if lod:
            rings = rings[1:]
        mb.tube([(c, u, w, rx, ry) for (c, u, w, rx, ry) in rings], sides, [mat["horse"]], cap0=bool(lod), cap1=True)
        # caparison (teal skirt with a cream band) hangs from the barrel
        cap_r = [(body_c + Mb @ Vector((-0.55, 0, 0.12)), Mb @ X, Mb @ Y, 0.46, 0.4),
                 (body_c + Mb @ Vector((-0.55, 0, -0.42)), Mb @ X, Mb @ Y, 0.62, 0.46)]
        if lod == 0:
            mb.tube([(c + Mb @ Vector((0.5, 0, 0)), Mb @ X, Mb @ Y, rx * 1.9, ry) for (c, u, w, rx, ry) in cap_r],
                    8, [mat["teal"]], cap0=False, cap1=False)
        neck0 = body_c + Mb @ Vector((0.8, 0, 0.18))
        head0 = body_c + Mb @ Vector((1.25, 0, 0.78 - (0.15 if label == "gallop" else 0)))
        mb.prism(neck0, head0, 0.2, 0.13, sides // 2 + 2, mat["horse"], ref=X)
        hd = Vector((0.55, 0, -0.32)).normalized()
        mb.prism(head0, head0 + hd * 0.6, 0.12, 0.075, 4 if lod == 0 else 3, mat["horse"], ref=Z)
        if lod == 0:
            mb.cone(head0 + Vector((-0.02, 0.06, 0.08)), head0 + Vector((-0.05, 0.07, 0.24)), 0.03, 3, mat["horse"])
            mb.cone(head0 + Vector((-0.02, -0.06, 0.08)), head0 + Vector((-0.05, -0.07, 0.24)), 0.03, 3, mat["horse"])
            tail0 = body_c + Mb @ Vector((-0.92, 0, 0.08))
            mb.prism(tail0, tail0 + Vector((-0.45, 0, -0.55)), 0.07, 0.03, 4, mat["leather"])
        for k, (hipj, knee, ank) in joints.items():
            mb.prism(hipj, knee, 0.11, 0.07, 6 if lod == 0 else 3, mat["horse"], caps=(lod == 0, False))
            mb.prism(knee, ank, 0.055, 0.045, 5 if lod == 0 else 3, mat["horse"], caps=(False, lod == 0))
            if lod == 0:
                mb.prism(ank, ank + Vector((0.03, 0, -0.07)), 0.06, 0.065, 5, mat["leather"])
        # rider
        D = DIM_ALLY
        seat = body_c + Mb @ Vector((-0.05, 0, 0.36))
        P = {"bob": 0.0, "lean": 0.12 + pitch * 0.5 + (0.15 if label == "melee" else 0.0)}
        R = {}
        Mc = _ry(P["lean"])
        top = seat + Mc @ Vector((0, 0, D["spine"]))
        R["pc"], R["Mp"], R["Mc"], R["top"] = seat, Mb, Mc, top
        R["Mh"] = Mc
        R["head"] = top + Mc @ Vector((0.03, 0, D["neck"] + D["head"] * 0.95))
        for s, side in (("L", 1.0), ("R", -1.0)):
            hip = seat + Vector((0, side * 0.1, 0))
            foot = body_c + Mb @ Vector((0.1, side * 0.42, -0.42))
            knee, ank = _ik2(hip, foot, 0.46, 0.46, Vector((1, side * 0.6, 0)))
            R["hip" + s], R["knee" + s], R["ank" + s] = hip, knee, ank
            R["sh" + s] = top + Mc @ Vector((0, side * D["shw"], -0.05))
        R["handL"] = R["shL"] + Vector((0.28, 0.12, -0.25))
        if label == "melee":
            R["handR"] = R["shR"] + Vector((0.25 + 0.2 * math.sin(TAU * phi), -0.15, 0.35))
        else:
            R["handR"] = R["shR"] + Vector((0.1, -0.08, -0.32))
        for s in ("L", "R"):
            R["elb" + s], R["hand" + s] = _ik2(R["sh" + s], R["hand" + s], D["ua"], D["fa"],
                                               Vector((-0.6, 0.8 if s == "L" else -0.8, -0.4)))
        rmat = dict(mat)
        ally_body(mb, R, D, rmat, lod, CAV, P)
        mb.shield(R["handL"] + Vector((0.05, 0.12, 0.05)), Vector((0.45, 0.85, 0.1)), 0.5, mat["bronze"], mat["rim"],
                  segs=12 if lod == 0 else 6, lod=lod)
        hr = R["handR"]
        if label == "melee":
            d = Vector((0.6, -0.2, 0.75)).normalized()
            p0, p1 = hr - d * 0.2, hr + d * 0.85
            mb.prism(p0, p1, 0.02, 0.012, 4 if lod == 0 else 3, mat["steel"])
        else:
            d = Vector((1.0, 0.0, -0.05)).normalized()
            p0, p1 = hr - d * 1.1, hr + d * 2.6
            if lod == 0:
                mb.prism(p0, p1, 0.025, 0.018, 4, mat["wood"])
                mb.cone(p1, p1 + d * 0.3, 0.035, 4, mat["steel"])
            else:
                mb.prism(p0, p1, 0.035, 0.02, 3, mat["wood"], caps=(False, False))
        return mb

    # ---------------------------------------------------------- flags (gonfalon on a crossbar, +X lean)
    def build_flag_pose(i, n, lod, mat):
        mb = MB()
        phi = i / n
        Z = Vector((0, 0, 1))
        top = 4.25
        mb.prism((0, 0, 0.15), (0, 0, top + 0.15), 0.025, 0.02, 4 if lod == 0 else 3, mat["wood"],
                 caps=(lod == 0, lod == 0))
        if lod == 0:
            mb.prism((0, -0.68, top), (0, 0.68, top), 0.018, 0.018, 4, mat["wood"], ref=Z)
            # finial: bronze half-disc facing +-X, no rays
            c = Vector((0, 0, top + 0.17))
            ring = [mb.vert(c + Vector((0, 0.11 * math.cos(a), 0.11 * math.sin(a))))
                    for a in np.linspace(0, math.pi, 7)]
            mb.face(tuple(ring), mat["bronze"])
        W, Lh = 1.25, 1.75
        nu, nv = (7, 9) if lod == 0 else (2, 3)
        grid = []
        for jv in range(nv):
            s = jv / (nv - 1)              # 0 at the bar, 1 at the hem
            row = []
            for ju in range(nu):
                u = ju / (nu - 1)
                y = (u - 0.5) * W
                lean = 0.55 * s * s + 0.18 * s
                wave = 0.16 * s * math.sin(TAU * (phi - 0.9 * s + 0.35 * u)) + 0.05 * math.sin(TAU * (2 * phi + u))
                x = lean + wave + 0.02
                z = top - 0.02 - s * Lh * (1.0 - 0.18 * s)
                row.append(mb.vert((x, y, z), uv=(u, 1.0 - s)))
            grid.append(row)
        for jv in range(nv - 1):
            for ju in range(nu - 1):
                mb.face((grid[jv][ju], grid[jv + 1][ju], grid[jv + 1][ju + 1], grid[jv][ju + 1]), mat["banner"])
        return mb

    # ---------------------------------------------------------- the Faded: thrall
    def thrall_pose(label, i, n):
        D = DIM_THRALL
        P = {}
        phi = i / n
        if label == "run":
            fl, fr = walk_feet(phi, THRALL_RUN, 0.38, 0.28, 0.12)
            P["bob"] = -0.10 + 0.05 * math.sin(4 * math.pi * phi)
            P["lean"] = 0.95
            P["plean"] = 0.25
            P["twist"] = 0.12 * math.sin(TAU * phi)
            P["head_pitch"] = -0.75
            sw = math.sin(TAU * phi)
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.25 - 0.55 * sw, 0.34, hz - 0.15 + 0.15 * abs(sw)))
            P["handR"] = Vector((0.25 + 0.55 * sw, -0.34, hz - 0.15 + 0.15 * abs(sw)))
        elif label == "walk":
            fl, fr = walk_feet(phi, THRALL_WALK, 0.6, 0.12, 0.13)
            P["bob"] = -0.08 - 0.03 * math.cos(4 * math.pi * phi)
            P["lean"] = 0.7
            P["plean"] = 0.15
            P["twist"] = 0.1 * math.sin(TAU * phi)
            P["head_pitch"] = -0.55
            sw = math.sin(TAU * phi)
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.2 - 0.3 * sw, 0.36, hz - 0.45))
            P["handR"] = Vector((0.2 + 0.3 * sw, -0.36, hz - 0.45))
        elif label == "climb":
            # facing the wall (+X), reaching up alternately
            a = math.sin(TAU * phi)
            fl = Vector((0.15, 0.16, 0.25 + 0.3 * max(0, a)))
            fr = Vector((0.15, -0.16, 0.25 + 0.3 * max(0, -a)))
            P["bob"] = 0.05
            P["lean"] = 0.12
            P["head_pitch"] = 0.35
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.3, 0.3, hz + 0.95 + 0.35 * a))
            P["handR"] = Vector((0.3, -0.3, hz + 0.95 - 0.35 * a))
            P["poleL"] = Vector((-0.3, 1, 0.2))
            P["poleR"] = Vector((-0.3, -1, 0.2))
        elif label == "claw":
            fl, fr = Vector((0.45, 0.2, 0)), Vector((-0.4, -0.18, 0))
            k = math.sin(TAU * phi)
            P["bob"] = -0.16
            P["lean"] = 0.6 + 0.2 * k
            P["twist"] = 0.35 * k
            P["head_pitch"] = -0.5
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.55 + 0.3 * k, 0.35, hz + 0.25 + 0.45 * max(0, k)))
            P["handR"] = Vector((0.55 - 0.3 * k, -0.35, hz + 0.25 + 0.45 * max(0, -k)))
            P["poleL"] = Vector((-0.5, 1, 0.3))
            P["poleR"] = Vector((-0.5, -1, 0.3))
        elif label == "halt":
            fl, fr = Vector((0.05, 0.16, 0)), Vector((-0.1, -0.15, 0))
            P["bob"] = -0.06
            P["lean"] = 0.35 + 0.1 * (i % 2)
            P["head_pitch"] = -0.6 + 0.2 * (i % 2)
            P["head_yaw"] = 0.15 * (1 - 2 * (i % 2))
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.3, 0.32, hz - 0.5))
            P["handR"] = Vector((0.25, -0.33, hz - 0.52))
        elif label == "stag":
            # recoil from the beam: arched back, arms flung up, head thrown back (husk statue pose)
            fl, fr = Vector((0.25, 0.2, 0)), Vector((-0.45, -0.17, 0))
            P["bob"] = -0.12
            P["lean"] = -0.35
            P["plean"] = -0.1
            P["twist"] = 0.25
            P["head_pitch"] = 0.55
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.15, 0.55, hz + 1.25))
            P["handR"] = Vector((0.45, -0.45, hz + 0.95))
            P["poleL"] = Vector((-0.4, 1, -0.2))
            P["poleR"] = Vector((-0.4, -1, -0.2))
        else:   # fall: kneeling collapse
            fl, fr = Vector((0.35, 0.2, 0)), Vector((-0.5, -0.18, 0.0))
            P["bob"] = -0.55
            P["lean"] = 1.05
            P["plean"] = 0.3
            P["head_pitch"] = -0.3
            hz = D["hip"] + P["bob"]
            P["handL"] = Vector((0.75, 0.35, 0.05))
            P["handR"] = Vector((0.6, -0.4, 0.15))
        P["footL"], P["footR"] = fl, fr
        return P

    def build_thrall_pose(label, i, n, lod, mat):
        mb = MB()
        D = DIM_THRALL
        P = thrall_pose(label, i, n)
        J = hum_joints(D, P)
        X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        pc, Mp, Mc, top = J["pc"], J["Mp"], J["Mc"], J["top"]
        sk, sl = mat["fskin"], mat["fslag"]
        if lod == 0:
            rings = [(pc + Mp @ Vector((0, 0, -0.1)), Mp @ X, Mp @ Y, 0.13, 0.17),
                     (pc + Mc @ Vector((0, 0, 0.18)), Mc @ X, Mc @ Y, 0.1, 0.13),
                     (pc + Mc @ Vector((0.03, 0, 0.42)), Mc @ X, Mc @ Y, 0.17, 0.22),
                     (top + Mc @ Vector((-0.02, 0, -0.04)), Mc @ X, Mc @ Y, 0.12, 0.26),
                     (top + Mc @ Vector((0.03, 0, 0.08)), Mc @ X, Mc @ Y, 0.06, 0.07)]
            mb.tube(rings, 7, [sk], cap0=True, cap1=True)
            for k, (zz, h) in enumerate(((0.22, 0.17), (0.38, 0.24), (0.55, 0.2))):
                base = pc + Mc @ Vector((-0.12, 0.0, zz))
                mb.cone(base, base + Mc @ Vector((-0.22 * h / 0.2, 0.0, h * 0.8)), 0.06, 4, sl)
            for s, side in (("L", 1.0), ("R", -1.0)):
                b0 = J["sh" + s] + Mc @ Vector((-0.04, 0, 0.03))
                mb.cone(b0, b0 + Mc @ Vector((-0.1, side * 0.12, 0.2)), 0.07, 4, sl)
                mb.prism(J["hip" + s], J["knee" + s], 0.085, 0.05, 6, sk)
                mb.prism(J["knee" + s], J["ank" + s], 0.05, 0.035, 6, sk)
                a = J["ank" + s]
                mb.prism(a, a + Vector((0.2, 0, -0.05)), 0.045, 0.02, 4, sk, ref=Z)
                mb.prism(J["sh" + s], J["elb" + s], 0.065, 0.045, 6, sk)
                mb.prism(J["elb" + s], J["hand" + s], 0.045, 0.03, 6, sk)
                h = J["hand" + s]
                dd = (J["hand" + s] - J["elb" + s]).normalized()
                for c in (-1, 0, 1):
                    off = Mc @ Vector((0, 0.035 * c, 0))
                    mb.cone(h + off, h + off + dd * 0.2 + Mc @ Vector((0.03, 0.02 * c, 0)), 0.015, 3, sl)
            hc, Mh = J["head"], J["Mh"]
            mb.ellipsoid(hc + Mh @ Vector((0.05, 0, -0.03)), Mh @ _ry(0.5), (0.11, 0.09, 0.17), 6, 4, sk)
            mb.box(hc + Mh @ Vector((0.13, 0, 0.0)), Mh, (0.05, 0.12, 0.022), mat["feye"])
            mb.cone(hc + Mh @ Vector((-0.05, 0, 0.06)), hc + Mh @ Vector((-0.22, 0, 0.18)), 0.05, 4, sl)
        else:
            mb.tube([(pc + Mp @ Vector((0, 0, -0.1)), Mp @ X, Mp @ Y, 0.13, 0.16),
                     (pc + Mc @ Vector((0, 0, 0.42)), Mc @ X, Mc @ Y, 0.16, 0.22),
                     (top, Mc @ X, Mc @ Y, 0.1, 0.24)], 4, [sk], cap0=False, cap1=True)
            for s in ("L", "R"):
                mb.prism(J["hip" + s], J["ank" + s], 0.07, 0.04, 3, sk, caps=(False, False))
                mb.prism(J["sh" + s], J["hand" + s], 0.06, 0.03, 3, sk, caps=(False, False))
            mb.ellipsoid(J["head"], J["Mh"] @ _ry(0.5), (0.11, 0.09, 0.17), 4, 2, sk, cap=False)
        return mb

    # ---------------------------------------------------------- slag hound
    def build_hound_pose(label, i, n, lod, mat):
        mb = MB()
        X, Y, Z = Vector((1, 0, 0)), Vector((0, 1, 0)), Vector((0, 0, 1))
        phi = i / n
        sk, sl = mat["fskin"], mat["fslag"]
        if label == "run":
            pitch = 0.12 * math.sin(TAU * phi)
            lift = 0.07 * math.cos(TAU * phi)
            phases = {"FL": 0.5, "FR": 0.6, "HL": 0.0, "HR": 0.1}
            head_up = 0.0
        elif label == "claw":
            pitch, lift, phases, head_up = -0.35 - 0.1 * (i % 2), 0.15, None, 0.2
        elif label == "stag":
            pitch, lift, phases, head_up = -0.55, 0.25, None, 0.6
        else:
            pitch, lift, phases, head_up = 0.05 * (i % 2), 0.0, None, (0.35 if label == "halt" else 0.0)
        Mb = _ry(pitch)
        bc = Vector((0, 0, 0.78 + lift))
        legs = {"FL": (0.45, 0.16), "FR": (0.45, -0.16), "HL": (-0.45, 0.15), "HR": (-0.45, -0.15)}
        sides = 6 if lod == 0 else 3
        rings = [(bc + Mb @ Vector((-0.62, 0, 0.02)), Mb @ Z, Mb @ Y, 0.15, 0.13),
                 (bc + Mb @ Vector((-0.2, 0, -0.02)), Mb @ Z, Mb @ Y, 0.17, 0.14),
                 (bc + Mb @ Vector((0.3, 0, 0.04)), Mb @ Z, Mb @ Y, 0.25, 0.18),
                 (bc + Mb @ Vector((0.62, 0, 0.1)), Mb @ Z, Mb @ Y, 0.18, 0.15)]
        mb.tube(rings if lod == 0 else [rings[0], rings[2], rings[3]], sides, [sk], cap0=True, cap1=True)
        neck0 = bc + Mb @ Vector((0.6, 0, 0.12))
        hd = Mb @ Vector((0.3, 0, 0.32 + head_up))
        head0 = neck0 + hd
        mb.prism(neck0, head0, 0.11, 0.09, sides, sk)
        jaw_d = (Mb @ Vector((1.0, 0, -0.35 + head_up))).normalized()
        mb.prism(head0, head0 + jaw_d * 0.42, 0.1, 0.04, 4 if lod == 0 else 3, sk, ref=Z)
        if lod == 0:
            mb.box(head0 + jaw_d * 0.12 + Vector((0, 0, 0.06)), _rz(0) @ Mb, (0.04, 0.14, 0.02), mat["feye"])
            for k in range(5):
                b0 = bc + Mb @ Vector((0.45 - k * 0.23, 0, 0.16 - 0.01 * k))
                mb.cone(b0, b0 + Mb @ Vector((-0.12, 0, 0.22 - 0.02 * k)), 0.05, 4, sl)
            t0 = bc + Mb @ Vector((-0.62, 0, 0.05))
            mb.prism(t0, t0 + Mb @ Vector((-0.45, 0, -0.18)), 0.05, 0.012, 4, sk)
        for k, (lx, ly) in legs.items():
            hipj = bc + Mb @ Vector((lx, ly, -0.08))
            if phases:
                ph = (phi + phases[k]) % 1.0
                beta = 0.35
                if ph < beta:
                    fx, fz = 0.35 - ph / beta * 0.7, 0.0
                else:
                    s = (ph - beta) / (1 - beta)
                    fx, fz = -0.35 + 0.7 * _ss(s), 0.2 * math.sin(math.pi * s)
                foot = Vector((lx + fx * 1.25, ly, fz))
            elif label in ("claw", "stag") and k.startswith("F"):
                foot = Vector((lx + 0.45, ly, 0.35 + 0.15 * (i % 2)))
            else:
                foot = Vector((lx, ly, 0))
            bend = Vector((-1, 0, 0)) if k.startswith("F") else Vector((1, 0, 0))
            knee, ank = _ik2(hipj, foot + Vector((0, 0, 0.04)), 0.4, 0.42, bend)
            mb.prism(hipj, knee, 0.08, 0.05, sides, sk, caps=(lod == 0, False))
            mb.prism(knee, ank, 0.045, 0.03, sides, sk, caps=(False, lod == 0))
        return mb

    # ---------------------------------------------------------- heaps, ash cards, far cards
    def build_heap(i, lod, mat):
        mb = MB()
        rng = np.random.default_rng(_seed(f"heap{i}"))
        segs, rings_ = (10, 4) if lod == 0 else (5, 2)
        c = Vector((0, 0, 0))
        base = len(mb.v)
        mb.ellipsoid(c, Matrix.Identity(3), (0.66, 0.56, 0.13 + 0.025 * i), segs, rings_, mat["heap"], lower=0.0,
                     cap=True)
        for vi in range(base, len(mb.v)):
            x, y, z = mb.v[vi]
            k = 1.0 + 0.3 * mnoise.noise(Vector((x * 2.7 + i * 3.1, y * 2.7, z * 2.7)))
            r = math.hypot(x, y)
            z = z * (1.0 - 0.35 * min(1.0, r / 0.5)) ** 2 * 1.3    # slumped cone: ash slides off
            mb.v[vi] = (x * k * (1.0 + 0.4 * max(0.0, x)), y * k, max(0.0, z * k))
        if lod == 0:
            # r3c: slumped ash clumps around the heap (were 0.2 m boxes that read as sugar cubes in S08's foreground)
            for j in range(4):
                a = rng.random() * TAU
                r = 0.45 + rng.random() * 0.35
                p = Vector((math.cos(a) * r, math.sin(a) * r, 0.0))
                b0 = len(mb.v)
                mb.ellipsoid(p, _rz(rng.random() * 3), (0.07 + 0.06 * rng.random(), 0.05 + 0.03 * rng.random(),
                                                        0.035 + 0.015 * rng.random()), 6, 2, mat["heap"], lower=0.0)
                for vi in range(b0, len(mb.v)):
                    x, y, z = mb.v[vi]
                    k = 1.0 + 0.35 * mnoise.noise(Vector((x * 9.0 + i + j * 2.3, y * 9.0, z * 9.0)))
                    mb.v[vi] = (p.x + (x - p.x) * k, p.y + (y - p.y) * k, max(0.0, z * k))
        return mb

    def build_ash(i, mat):
        mb = MB()
        w, h = 0.9 + 0.2 * i, 1.3
        for a in (0.0, math.pi / 2):
            ca, sa = math.cos(a), math.sin(a)
            q = [mb.vert((-w / 2 * ca, -w / 2 * sa, -h / 2), uv=(0, 0)), mb.vert((w / 2 * ca, w / 2 * sa, -h / 2), uv=(1, 0)),
                 mb.vert((w / 2 * ca, w / 2 * sa, h / 2), uv=(1, 1)), mb.vert((-w / 2 * ca, -w / 2 * sa, h / 2), uv=(0, 1))]
            mb.face(q, mat["fash"])
        return mb

    def build_card(w, h, mat, z0=0.0):
        mb = MB()
        for a in (0.0, math.pi / 2):
            ca, sa = math.cos(a), math.sin(a)
            q = [mb.vert((-w / 2 * ca, -w / 2 * sa, z0)), mb.vert((w / 2 * ca, w / 2 * sa, z0)),
                 mb.vert((w / 2 * ca, w / 2 * sa, z0 + h)), mb.vert((-w / 2 * ca, -w / 2 * sa, z0 + h))]
            mb.face(q, mat)
        return mb

    # ---------------------------------------------------------- the banks
    A_MATS = ("cloth", "teal", "mail", "bronze", "rim", "leather", "wood", "steel", "skin", "horse", "banner",
              "card", "cardflag")
    F_MATS = ("fskin", "fslag", "feye", "heap", "fash", "fcard")
    MAT_KEY = {"cloth": "a_cloth", "teal": "a_teal", "mail": "a_mail", "bronze": "a_bronze", "rim": "a_rim",
               "leather": "a_leather", "wood": "a_wood", "steel": "a_steel", "skin": "a_skin", "horse": "a_horse",
               "banner": "a_banner", "card": "a_card", "cardflag": "a_cardflag", "fskin": "f_skin",
               "fslag": "f_slag", "feye": "f_eye", "heap": "f_heap", "fash": "f_ash", "fcard": "f_card"}

    def build_banks(M):
        root = core.collection("ARMY_POSEBANK")
        cols = {}
        tri = {}
        t0 = time.time()
        for side, bank, names in (("A", ALLY_BANK, A_MATS), ("F", FADED_BANK, F_MATS)):
            mats = [M.get(MAT_KEY[k]) for k in names]
            mi = {k: i for i, k in enumerate(names)}
            card_cache = {}
            for lod, lname in enumerate(("near", "mid", "far")):
                col = core.collection(f"ARM_PB_{side}_{lname}", root)
                cols[(side, lod)] = col
                g = 0
                for kind, label, cnt in bank:
                    for i in range(cnt):
                        name = f"ARM_PB_{side}_{lname}_{g:03d}_{KIND_NAME[kind]}_{label}{i}"
                        me = None
                        if lod == 2:
                            key = (kind, label if kind == CAV else (_sil_key(label) if kind == THRALL else ""))
                            me = card_cache.get(key)
                            if me is None:
                                mb = _far_card(kind, label, mi)
                                me = mb.to_mesh(f"ARM_PB_{side}_card_{KIND_NAME[kind]}_{label}", mats)
                                card_cache[key] = me
                                tri[(side, kind, 2)] = mb.tris()
                        else:
                            if kind in (INF, PIKE, STD, CREW):
                                mb = build_ally_pose(kind, label, i, cnt, lod, mi)
                            elif kind == CAV:
                                mb = build_cav_pose(label, i, cnt, lod, mi)
                            elif kind == FLAG:
                                mb = build_flag_pose(i, cnt, lod, mi)
                            elif kind == THRALL:
                                mb = build_thrall_pose(label, i, cnt, lod, mi)
                            elif kind == HOUND:
                                mb = build_hound_pose(label, i, cnt, lod, mi)
                            elif kind == HEAP:
                                mb = build_heap(i, lod, mi)
                            else:
                                mb = build_ash(i, mi)
                            tri[(side, kind, lod)] = max(tri.get((side, kind, lod), 0), mb.tris())
                            me = mb.to_mesh(name, mats)
                        ob = bpy.data.objects.new(name, me)
                        col.objects.link(ob)
                        g += 1
        lc = bpy.context.view_layer.layer_collection.children.get("ARMY_POSEBANK")
        if lc:
            lc.exclude = True
        log("pose bank built in %.1fs; tris near/mid/far: %s" % (
            time.time() - t0, ", ".join(f"{KIND_NAME[k]} {tri.get((s, k, 0), 0)}/{tri.get((s, k, 1), 0)}/"
                                        f"{tri.get((s, k, 2), 0)}"
                                        for s, k in (("A", INF), ("A", PIKE), ("A", CAV), ("A", FLAG),
                                                     ("F", THRALL), ("F", HOUND), ("F", HEAP)))))
        return cols

    # r3: far impostors for the Faded: crossed silhouette planes (side profile in XZ, front profile in YZ) in three
    # poses instead of a 0.6 m card, so a far horde reads as stooped figures, not specks
    _SIL_FRONT = [((-0.20, 0.0), (-0.05, 0.0), (-0.06, 0.95), (-0.19, 0.95)),
                  ((0.05, 0.0), (0.20, 0.0), (0.19, 0.95), (0.06, 0.95)),
                  ((-0.19, 0.88), (0.19, 0.88), (0.30, 1.55), (-0.30, 1.55)),
                  ((-0.11, 1.50), (0.11, 1.50), (0.09, 1.74), (-0.09, 1.74))]
    _SIL = {
        "stoop": [((-0.35, 0.0), (-0.16, 0.0), (0.04, 1.0), (-0.16, 1.0)),
                  ((0.14, 0.0), (0.34, 0.0), (0.12, 1.0), (-0.08, 1.0)),
                  ((-0.16, 0.92), (0.20, 0.92), (0.70, 1.50), (0.36, 1.72)),
                  ((0.60, 1.42), (0.90, 1.44), (0.92, 1.66), (0.64, 1.70)),
                  ((0.44, 1.52), (0.62, 1.52), (0.64, 0.58), (0.50, 0.58)),
                  ((0.02, 1.40), (0.22, 1.56), (-0.06, 1.86))],
        "run": [((-0.70, 0.08), (-0.52, 0.0), (0.08, 0.92), (-0.10, 0.98)),
                ((0.40, 0.0), (0.60, 0.04), (0.18, 0.92), (0.0, 0.90)),
                ((-0.18, 0.86), (0.14, 0.80), (0.98, 1.20), (0.80, 1.48)),
                ((0.92, 1.18), (1.20, 1.22), (1.20, 1.44), (0.94, 1.48)),
                ((0.74, 1.30), (0.90, 1.24), (1.22, 0.62), (1.08, 0.58)),
                ((0.10, 1.10), (0.36, 1.26), (0.02, 1.52))],
        "up": [((-0.30, 0.0), (-0.12, 0.0), (0.04, 1.0), (-0.14, 1.0)),
               ((0.12, 0.0), (0.30, 0.0), (0.14, 1.0), (-0.04, 1.0)),
               ((-0.16, 0.94), (0.20, 0.94), (0.42, 1.68), (0.08, 1.80)),
               ((0.30, 1.70), (0.52, 1.72), (0.54, 1.94), (0.32, 1.96)),
               ((0.26, 1.62), (0.42, 1.58), (0.78, 2.30), (0.64, 2.36)),
               ((-0.02, 1.42), (0.14, 1.62), (-0.18, 1.86))],
    }
    _SIL_UP_FRONT = [((0.22, 1.50), (0.32, 1.46), (0.46, 2.25), (0.34, 2.28)),
                     ((-0.32, 1.46), (-0.22, 1.50), (-0.34, 2.28), (-0.46, 2.25))]
    _SIL_HANG_FRONT = [((0.26, 1.52), (0.36, 1.50), (0.40, 0.62), (0.30, 0.62)),
                       ((-0.36, 1.50), (-0.26, 1.52), (-0.30, 0.62), (-0.40, 0.62))]
    _SIL_HOUND = [((-0.62, 0.50), (0.55, 0.55), (0.62, 0.92), (-0.55, 0.88)),
                  ((0.55, 0.60), (0.95, 0.62), (0.98, 0.84), (0.58, 0.90)),
                  ((-0.55, 0.0), (-0.42, 0.0), (-0.40, 0.6), (-0.54, 0.6)),
                  ((-0.30, 0.0), (-0.18, 0.0), (-0.20, 0.6), (-0.32, 0.6)),
                  ((0.30, 0.0), (0.42, 0.0), (0.44, 0.62), (0.30, 0.62)),
                  ((0.50, 0.0), (0.62, 0.0), (0.60, 0.62), (0.46, 0.62))]
    _SIL_HOUND_FRONT = [((-0.20, 0.0), (0.20, 0.0), (0.24, 0.92), (-0.24, 0.92))]

    def build_silhouette(side, front, mat):
        mb = MB()
        for poly in side:            # XZ plane: seen from +-Y (profile)
            mb.face([mb.vert((u, 0.0, z)) for (u, z) in poly], mat)
        for poly in front:           # YZ plane: seen from +-X (front)
            mb.face([mb.vert((0.0, u, z)) for (u, z) in poly], mat)
        return mb

    def _sil_key(label):
        return {"climb": "up", "claw": "up", "stag": "up", "run": "run"}.get(label, "stoop")

    def _far_card(kind, label, mi):
        if kind == THRALL:
            v = _sil_key(label)
            front = _SIL_FRONT + (_SIL_UP_FRONT if v == "up" else _SIL_HANG_FRONT)
            return build_silhouette(_SIL[v], front, mi["fcard"])
        if kind == HOUND:
            return build_silhouette(_SIL_HOUND, _SIL_HOUND_FRONT, mi["fcard"])
        if kind == CAV:
            return build_card(2.0, 2.5, mi["card"])
        if kind == FLAG:
            mb = build_card(1.2, 1.7, mi["cardflag"], 2.5)
            mb2 = build_card(0.06, 2.5, mi["wood"])
            off = len(mb.v)
            mb.v.extend(mb2.v)
            mb.f.extend(tuple(i + off for i in f) for f in mb2.f)
            mb.m.extend(mb2.m)
            return mb
        if kind == HEAP:
            mb = MB()
            q = [mb.vert((0.55 * math.cos(a), 0.48 * math.sin(a), 0.05)) for a in np.linspace(0, TAU, 9)[:-1]]
            mb.face(q, mi["heap"])
            return mb
        if kind == ASH:
            return MB()
        return build_card(0.6, 1.85, mi["card"])

    # ------------------------------------------------------------------ geometry nodes: ARM_CrowdAgent
    class GB:
        def __init__(self, tree):
            self.t = tree
            self.N = tree.nodes
            self._attr = {}
            self.x = 0

        def node(self, idname, **props):
            nd = self.N.new(idname)
            nd.location = (self.x, 0)
            self.x += 30
            for k, v in props.items():
                setattr(nd, k, v)
            return nd

        def feed(self, sock, v):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, sock)
            else:
                sock.default_value = v

        def m(self, op, a, b=None, c=None, clamp=False):
            nd = self.node("ShaderNodeMath", operation=op, use_clamp=clamp)
            self.feed(nd.inputs[0], a)
            if b is not None:
                self.feed(nd.inputs[1], b)
            if c is not None:
                self.feed(nd.inputs[2], c)
            return nd.outputs[0]

        def add(self, a, b):
            return self.m("ADD", a, b)

        def sub(self, a, b):
            return self.m("SUBTRACT", a, b)

        def mul(self, a, b):
            return self.m("MULTIPLY", a, b)

        def div(self, a, b):
            return self.m("DIVIDE", a, b)

        def mn(self, a, b):
            return self.m("MINIMUM", a, b)

        def mx(self, a, b):
            return self.m("MAXIMUM", a, b)

        def ge(self, a, b):
            return self.m("SUBTRACT", 1.0, self.m("LESS_THAN", a, b))

        def lt(self, a, b):
            return self.m("LESS_THAN", a, b)

        def sel(self, f, a, b):
            """f in {0,1}: a*(1-f) + b*f."""
            return self.add(a, self.mul(f, self.sub(b, a)))

        def sstep(self, e0, e1, x):
            t = self.m("DIVIDE", self.sub(x, e0), self.sub(e1, e0) if isinstance(e1, bpy.types.NodeSocket)
                       or isinstance(e0, bpy.types.NodeSocket) else (e1 - e0), clamp=True)
            return self.mul(self.mul(t, t), self.sub(3.0, self.mul(2.0, t)))

        def v(self, op, a, b=None, scale=None):
            nd = self.node("ShaderNodeVectorMath", operation=op)
            self.feed(nd.inputs[0], a)
            if b is not None:
                self.feed(nd.inputs[1], b)
            if scale is not None:
                self.feed(nd.inputs["Scale"], scale)
            return nd.outputs["Value"] if op in ("DOT_PRODUCT", "LENGTH", "DISTANCE") else nd.outputs["Vector"]

        def attr(self, name, vec=False):
            key = (name, vec)
            if key not in self._attr:
                nd = self.node("GeometryNodeInputNamedAttribute", data_type="FLOAT_VECTOR" if vec else "FLOAT")
                nd.inputs["Name"].default_value = name
                self._attr[key] = nd.outputs["Attribute"]
            return self._attr[key]

        def xyz(self, x, y, z):
            nd = self.node("ShaderNodeCombineXYZ")
            self.feed(nd.inputs["X"], x)
            self.feed(nd.inputs["Y"], y)
            self.feed(nd.inputs["Z"], z)
            return nd.outputs[0]

        def sep(self, vec):
            nd = self.node("ShaderNodeSeparateXYZ")
            self.feed(nd.inputs[0], vec)
            return nd.outputs["X"], nd.outputs["Y"], nd.outputs["Z"]

        def store(self, geo, name, val, domain="POINT"):
            nd = self.node("GeometryNodeStoreNamedAttribute", data_type="FLOAT", domain=domain)
            self.feed(nd.inputs["Geometry"], geo)
            nd.inputs["Name"].default_value = name
            self.feed(nd.inputs["Value"], val)
            return nd.outputs["Geometry"]

    def _gn_ground(g, x, y):
        """clock.ground_z plain term (no canyon wall / Southspur) rebuilt in nodes."""
        k = 2 * math.pi / 400.0
        r = g.m("SQRT", g.add(g.mul(x, x), g.mul(y, y)))
        A = g.m("DIVIDE", g.sub(r, 150.0), 450.0, clamp=True)
        xc = g.sub(x, clock.CASTLE_C[0])
        rc = g.m("SQRT", g.add(g.mul(xc, xc), g.mul(y, y)))
        A = g.mul(A, g.m("DIVIDE", g.sub(rc, clock.CANYON["r_out"]), 60.0, clamp=True))

        def lin(a, b, kk, ph):
            return g.m("SINE", g.add(g.mul(g.add(g.mul(x, a), g.mul(y, b)), kk), ph))

        n1 = g.mul(g.mul(lin(0.83, 0.56, k, 1.3), lin(-0.56, 0.83, 0.9 * k, 0.4)), 0.5)
        n2 = g.mul(lin(0.31, -0.95, 1.13 * k, 2.1), 0.3)
        n3 = g.mul(lin(0.97, 0.24, 0.87 * k, 4.0), 0.2)
        return g.mul(g.mul(A, g.add(g.add(n1, n2), n3)), 0.85)

    def crowd_tree():
        """r4 (motion review): no camera-dependent culling or LOD selection in the nodes. Each object holds a fixed
        per-shot set of agents (frustum-culled and LOD-banded once per shot in Python, shot_lod()), and every
        instance carries a stable integer 'id' (the agent's index). EEVEE keys instances for motion blur by that id,
        so each agent is paired with itself at shutter open / close; with per-frame deletion the indices shifted
        and the blur paired agents with their neighbours (S05 ghosting). Time-based visibility (appear, fully
        dissolved) still deletes points; NoDel = 1 (heaps, ash cards) keeps every point and hides with scale 0."""
        tree, gi, go = core.gn_tree("ARM_CrowdAgent", [
            ("F0", "NodeSocketFloat"), ("Bank", "NodeSocketCollection"), ("NoDel", "NodeSocketFloat")])
        g = GB(tree)
        A = g.attr
        st = g.node("GeometryNodeInputSceneTime")
        t = g.div(g.sub(st.outputs["Frame"], gi.outputs["F0"]), float(FPS))
        TH, TD, T1, T2 = A("TH"), A("TD"), A("T1"), A("T2")
        ts = g.mn(g.mn(t, TH), TD)
        a1 = g.mn(ts, T1)
        a2 = g.mn(g.mx(g.sub(ts, T1), 0.0), g.mx(g.sub(T2, T1), 0.0))
        a3 = g.mx(g.sub(ts, T2), 0.0)
        P = g.v("ADD", A("P0", True), g.v("SCALE", A("V1", True), scale=a1))
        P = g.v("ADD", P, g.v("SCALE", A("V2", True), scale=a2))
        P = g.v("ADD", P, g.v("SCALE", A("V3", True), scale=a3))
        k1 = g.ge(ts, T1)
        k2 = g.ge(ts, T2)

        def pick(name):
            return g.sel(k2, g.sel(k1, A(name + "1"), A(name + "2")), A(name + "3"))

        Gk, Bk, Nk, Rk, Qk = pick("G"), pick("B"), pick("N"), pick("R"), pick("Q")
        Vk = g.node("GeometryNodeSwitch", input_type="VECTOR")
        Vk12 = g.node("GeometryNodeSwitch", input_type="VECTOR")
        cmp1 = g.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
        g.feed(cmp1.inputs["A"], k1)
        cmp1.inputs["B"].default_value = 0.5
        cmp2 = g.node("FunctionNodeCompare", data_type="FLOAT", operation="GREATER_THAN")
        g.feed(cmp2.inputs["A"], k2)
        cmp2.inputs["B"].default_value = 0.5
        g.feed(Vk12.inputs["Switch"], cmp1.outputs["Result"])
        g.feed(Vk12.inputs["False"], A("V1", True))
        g.feed(Vk12.inputs["True"], A("V2", True))
        g.feed(Vk.inputs["Switch"], cmp2.outputs["Result"])
        g.feed(Vk.inputs["False"], Vk12.outputs["Output"])
        g.feed(Vk.inputs["True"], A("V3", True))
        Px, Py, Pz = g.sep(P)
        zg = _gn_ground(g, Px, Py)
        z = g.sel(Gk, Pz, zg)
        # pose cycles
        cyc = g.add(A("PH"), g.add(g.add(g.mul(A("R1"), a1), g.mul(A("R2"), a2)), g.mul(A("R3"), a3)))
        fc = g.m("FRACT", cyc)
        fn = g.mul(fc, Nk)
        pidx = g.m("FLOOR", fn)
        phi = g.sub(fn, pidx)
        pose = g.add(Bk, pidx)
        loco = Qk
        # raise (S02): 4 raise poses over 0.6 s, then the overhead march cycle
        TR = A("TR")
        rr = g.mul(A("RW"), g.ge(t, TR))
        rise = g.add(A("BR"), g.mn(g.m("FLOOR", g.div(g.sub(t, TR), 0.15)), 3.0))
        over = g.add(A("BO"), g.m("FLOOR", g.mul(fc, A("NO"))))
        pr = g.sel(g.ge(t, g.add(TR, 0.6)), rise, over)
        pose = g.sel(rr, pose, pr)
        # combat
        TC = A("TC")
        cb = g.ge(t, TC)
        pc = g.add(A("BC"), g.m("FLOOR", g.mul(g.m("FRACT", g.add(A("PH"), g.mul(A("RC"), g.sub(t, TC)))), A("NC"))))
        pose = g.sel(cb, pose, pc)
        # halt
        hl = g.ge(t, TH)
        ph_ = g.add(A("BH"), g.m("FLOOR", g.mul(A("RN"), g.mx(A("NH"), 1.0))))
        pose = g.sel(hl, pose, g.mn(ph_, g.add(A("BH"), g.sub(A("NH"), 1.0))))
        # death / stagger
        dd = g.ge(t, TD)
        pose = g.sel(dd, pose, A("BB"))
        ovr = g.mx(g.mx(cb, hl), g.mx(dd, rr))
        loco = g.mul(loco, g.sub(1.0, ovr))
        # motion compensation: hold the instance where the current pose began, so a planted foot does not slide.
        # r4 (motion review): weighted per agent by CW (1 where the shot sees the agent >= ~96 px tall, 0 below ~48 px:
        # small agents glide at their true speed instead of advancing in pose-length jerks), and never held longer
        # than the current path segment has run, so a stop -> walk change or a speed / heading change at a path
        # breakpoint can never pull the root back against the travel direction.
        hold = g.div(phi, g.mx(g.mul(Nk, Rk), 1e-4))
        tseg = g.sel(k2, g.sel(k1, 1000.0, g.sub(ts, T1)), g.sub(ts, T2))
        hold = g.mx(g.mn(hold, tseg), 0.0)
        offs = g.v("SCALE", Vk.outputs["Output"], scale=g.mul(g.mul(g.mul(hold, loco), A("CW")), -1.0))
        ox, oy, _oz = g.sep(offs)
        Pw = g.xyz(g.add(Px, ox), g.add(Py, oy), z)
        # yaw
        y12 = g.add(A("W1"), g.mul(g.sub(A("W2"), A("W1")), g.sstep(g.sub(T1, 0.25), g.add(T1, 0.25), ts)))
        y23 = g.add(y12, g.mul(g.sub(A("W3"), A("W2")), g.sstep(g.sub(T2, 0.25), g.add(T2, 0.25), ts)))
        sway = g.mul(g.mul(cb, g.sub(1.0, hl)), g.mul(0.16, g.m("SINE", g.add(g.mul(t, 1.3), g.mul(A("RN"), 6.283)))))
        yaw = g.add(y23, sway)
        yaw = g.add(yaw, g.mul(g.sub(A("WH"), yaw), g.mul(g.sstep(TH, g.add(TH, 0.9), t), g.sub(1.0, dd))))
        # visibility, dissolve, growth
        TA, TZ = A("TA"), A("TZ")
        dstart = g.add(TD, A("DL"))
        dis = g.mn(g.m("DIVIDE", g.sub(t, dstart), 0.5, clamp=True), A("AF"))
        gone = g.mul(g.ge(A("AF"), 0.99), g.ge(t, g.add(dstart, 0.5)))
        vis = g.mul(g.mul(g.ge(t, TA), g.lt(t, TZ)), g.sub(1.0, gone))
        grow = g.add(A("GA"), g.mul(g.sub(1.0, A("GA")), g.sstep(TA, g.add(TA, A("GR")), t)))
        nodel = gi.outputs["NoDel"]
        scale = g.mul(g.mul(A("SC"), grow), g.sel(nodel, 1.0, vis))        # NoDel: hidden = scale 0
        TB = A("TB")
        hot = g.mul(g.sstep(TB, g.add(TB, 0.25), t), g.sub(1.0, g.mul(0.85, g.sstep(g.add(TB, 2.5), g.add(TB, 5.0), t))))
        age = g.sub(t, TA)
        age_n = g.sel(g.ge(TZ, BIG * 0.5), g.div(age, g.mx(g.sub(TZ, TA), 0.01)), age)
        # time-based visibility only (the per-shot instance set is fixed in Python): delete what is not visible,
        # unless NoDel (then the point stays and is scaled to 0 above)
        keep = g.mx(vis, nodel)
        cmpk = g.node("FunctionNodeCompare", data_type="FLOAT", operation="LESS_THAN")
        g.feed(cmpk.inputs["A"], keep)
        cmpk.inputs["B"].default_value = 0.5
        dele = g.node("GeometryNodeDeleteGeometry", domain="POINT")
        g.feed(dele.inputs["Geometry"], gi.outputs["Geometry"])
        g.feed(dele.inputs["Selection"], cmpk.outputs["Result"])
        geo = dele.outputs["Geometry"]
        spn = g.node("GeometryNodeSetPosition")
        g.feed(spn.inputs["Geometry"], geo)
        g.feed(spn.inputs["Position"], Pw)
        geo = spn.outputs["Geometry"]
        geo = g.store(geo, "dis", dis)
        geo = g.store(geo, "hot", hot)
        geo = g.store(geo, "rnd", A("RN"))
        geo = g.store(geo, "age", age_n)
        geo = g.store(geo, "bu", A("BU"))
        dend = g.add(dstart, g.mul(0.5, A("AF")))
        emb = g.sub(1.0, g.sstep(dend, g.add(dend, 1.2), t))
        geo = g.store(geo, "emb", emb)
        ci = g.node("GeometryNodeCollectionInfo")
        g.feed(ci.inputs["Collection"], gi.outputs["Bank"])
        ci.inputs["Separate Children"].default_value = True
        ci.inputs["Reset Children"].default_value = True
        f2i = g.node("FunctionNodeFloatToInt", rounding_mode="ROUND")
        g.feed(f2i.inputs[0], g.add(A("KO"), pose))
        e2r = g.node("FunctionNodeEulerToRotation")
        g.feed(e2r.inputs["Euler"], g.xyz(0.0, 0.0, yaw))
        iop = g.node("GeometryNodeInstanceOnPoints")
        g.feed(iop.inputs["Points"], geo)
        g.feed(iop.inputs["Instance"], ci.outputs[0])
        iop.inputs["Pick Instance"].default_value = True
        g.feed(iop.inputs["Instance Index"], f2i.outputs[0])
        g.feed(iop.inputs["Rotation"], e2r.outputs[0])
        g.feed(iop.inputs["Scale"], g.xyz(scale, scale, scale))
        # stable instance id = agent index ('aid', baked per point; point attributes propagate to the instances)
        # -> DupliObject.persistent_id, which EEVEE's motion blur uses to pair an instance across time steps
        f2id = g.node("FunctionNodeFloatToInt", rounding_mode="ROUND")
        g.feed(f2id.inputs[0], A("aid"))
        sid = g.node("GeometryNodeStoreNamedAttribute", data_type="INT", domain="INSTANCE")
        g.feed(sid.inputs["Geometry"], iop.outputs["Instances"])
        sid.inputs["Name"].default_value = "id"
        g.feed(sid.inputs["Value"], f2id.outputs[0])
        tree.links.new(sid.outputs["Geometry"], go.inputs[0])
        return tree

    # ------------------------------------------------------------------ camera replica (keys from shots.py)
    def _aim_lerp(la, ta, lb, tb, loc, t):
        da = (Vector(ta) - Vector(la)).normalized()
        db = (Vector(tb) - Vector(lb)).normalized()
        ya, pa = math.atan2(da.y, da.x), math.asin(max(-1.0, min(1.0, da.z)))
        yb, pb = math.atan2(db.y, db.x), math.asin(max(-1.0, min(1.0, db.z)))
        dy = (yb - ya + math.pi) % (2 * math.pi) - math.pi
        yaw, pitch = ya + dy * t, pa + (pb - pa) * t
        return loc + Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))) * 100.0

    def cam_pose(shot, f):
        lf = f - shot.f0
        if shot.orbit:
            o = shot.orbit
            tt = lf / max(1, shot.n - 1)
            th = math.radians(o["th0"] + (o["th1"] - o["th0"]) * tt)
            c = o["center"]
            loc = Vector((c[0] + o["radius"] * math.cos(th), c[1] + o["radius"] * math.sin(th), o["z"]))
            tgt = Vector(o["target"])
        else:
            keys = shot.keys
            loc, tgt = Vector(keys[-1][1]), keys[-1][2]
            if lf <= keys[0][0]:
                loc, tgt = Vector(keys[0][1]), keys[0][2]
            else:
                for (fa, la, ta), (fb, lb, tb) in zip(keys, keys[1:]):
                    if fa <= lf <= fb:
                        u = (lf - fa) / max(1, fb - fa)
                        if shot.interp == "smooth":
                            u = u * u * (3 - 2 * u)
                        loc = Vector(la).lerp(Vector(lb), u)
                        if ta is None:
                            tgt = None
                        elif shot.extra.get("aim") == "angles":     # as cameras.py: turn evenly in yaw / pitch
                            tgt = _aim_lerp(la, ta, lb, tb, loc, u)
                        else:
                            tgt = Vector(ta).lerp(Vector(tb), u)
                        break
            if tgt is None:
                pts = [clock.party_xy(nm, f) for nm in clock.PARTY_OFFSETS]
                cx = sum(p[0] for p in pts) / len(pts)
                cy = sum(p[1] for p in pts) / len(pts)
                tgt = Vector((cx, cy, float(clock.ground_z(cx, cy)) + shot.extra.get("target_z", 1.2)))
            tgt = Vector(tgt)
        if shot.topdown:
            q = Euler((0, 0, 0)).to_quaternion()
        else:
            q = (tgt - loc).to_track_quat("-Z", "Y")
        return loc, q

    def in_view(shot, pts, margin=0.15, frames=None):
        tanh = 18.0 / shot.lens + margin
        tanv = 18.0 / shot.lens * 804 / 1920 + margin
        for f in frames or (shot.f0, shot.mid, shot.f1):
            loc, q = cam_pose(shot, f)
            fw = q @ Vector((0, 0, -1))
            rt = q @ Vector((1, 0, 0))
            up = q @ Vector((0, 1, 0))
            for p in pts:
                d = Vector(p) - loc
                dep = d.dot(fw)
                if dep <= 0:
                    continue
                if abs(d.dot(rt)) < dep * tanh and abs(d.dot(up)) < dep * tanv:
                    return True
        return False

    # ------------------------------------------------------------------ crowd objects
    LOD_PX = ((24.0, 1.0e9), (5.5, 24.0), (0.9, 5.5))
    CW_PX = (48.0, 96.0)       # foot-plant compensation fades in between these projected heights (px, full res)
    VIEW_MARGIN = (7.0, 0.03)  # frustum margin: metres + tangent (the shot camera is replicated, its shake is not)

    def _np_pos(d, t):
        """numpy mirror of the GN agent position at shot seconds t (no compensation; z from the plain term where the
        segment is ground-snapped, as the nodes do)."""
        P = eval_cut(d, t)
        ts = np.minimum(np.minimum(t, d["TH"]), d["TD"])
        k1 = ts >= d["T1"]
        k2 = ts >= d["T2"]
        G = np.where(k2, d["G3"], np.where(k1, d["G2"], d["G1"]))
        P[:, 2] = np.where(G > 0.5, plain_z(P[:, 0], P[:, 1]), P[:, 2])
        return P

    def _np_vis(d, t):
        gone = (d["AF"] >= 0.99) & (t >= d["TD"] + d["DL"] + 0.5)
        return (t >= d["TA"]) & (t < d["TZ"]) & ~gone

    def shot_lod(shot, d, shadow_lods=(0,), shadow_len=0.0):
        """r4 (motion review): the per-shot instance set. Returns (lod, px): lod 0 near / 1 mid / 2 far / -1 culled
        per agent, from its largest projected height over every frame of the shot in which it is visible and inside
        the camera frustum (or, for the shadow-casting bands, its sun-shadow tip is), and that largest height in px.
        Computed once per shot, so no object's instance set changes from frame to frame."""
        n = len(d["kind"])
        px_b = np.zeros(n)
        px_t = np.zeros(n)
        if n == 0:
            return np.full(0, -1, np.int32), px_b
        mg, mt = VIEW_MARGIN
        tanh = 18.0 / shot.lens + mt
        tanv = 18.0 / shot.lens * 804.0 / 1920.0 + mt
        fpx = shot.lens * 1920.0 / 36.0
        ht = d["HT"]
        sh = np.array([shadow_len, 0.0, 0.0])
        for f in range(shot.f0, shot.f1 + 1):
            t = (f - shot.f0) / FPS
            P = _np_pos(d, t)
            vis = _np_vis(d, t)
            loc, q = cam_pose(shot, f)
            C = np.array(loc[:])
            fw = np.array((q @ Vector((0, 0, -1)))[:])
            rt = np.array((q @ Vector((1, 0, 0)))[:])
            up = np.array((q @ Vector((0, 1, 0)))[:])
            px = ht * fpx / np.maximum(np.linalg.norm(P - C, axis=1), 0.5)
            for pts, acc in ((P, px_b), (P + sh, px_t)):
                dv = pts - C
                dep = dv @ fw
                dz = np.maximum(dep, 0.0)
                ok = (np.abs(dv @ rt) < dz * tanh + mg) & (np.abs(dv @ up) < dz * tanv + mg) & (dep >= -mg) & vis
                np.maximum(acc, np.where(ok, px, 0.0), out=acc)

        def band(p):
            out = np.full(n, -1, np.int32)
            for lod, (p0, p1) in enumerate(LOD_PX):
                out[(p >= p0) & (p < p1)] = lod
            return out

        lb, lt = band(px_b), band(px_t)
        lod = lb.copy()
        if shadow_len > 0:
            pick = np.isin(lt, shadow_lods) & ((lod < 0) | ((lt >= 0) & (lt < lod)))
            lod[pick] = lt[pick]
        return lod, np.maximum(px_b, px_t)

    def point_object(name, attrs, col, sel=None, extra=None):
        """Point mesh of the agents `sel` (index array; all if None) with every cut attribute, plus 'aid' (the
        agent's index in the shot cloud: the stable instance id) and any `extra` per-point floats."""
        sel = np.arange(len(attrs["kind"])) if sel is None else sel
        n = len(sel)
        me = bpy.data.meshes.new(name)
        me.vertices.add(n)
        me.vertices.foreach_set("co", attrs["P0"][sel].astype(np.float32).ravel())
        for k in ATTRS_V:
            a = me.attributes.new(k, "FLOAT_VECTOR", "POINT")
            a.data.foreach_set("vector", attrs[k][sel].astype(np.float32).ravel())
        cols = {k: attrs[k][sel] for k in ATTRS_F}
        cols["aid"] = sel.astype(np.float64)
        for k, v in (extra or {}).items():
            cols[k] = v[sel]
        for k, v in cols.items():
            a = me.attributes.new(k, "FLOAT", "POINT")
            a.data.foreach_set("value", np.asarray(v, np.float32))
        me.update()
        ob = bpy.data.objects.new(name, me)
        col.objects.link(ob)
        return ob

    def crowd_objects(ctx, side, attrs, banks, tree, col, shadow_mid):
        """r4: one object per LOD band (and, on the Faded side, separate heap and ash-card objects), each holding a
        fixed per-shot set of agents with stable ids. Heaps and ash cards never delete points (scale 0 until they
        appear) and cast no shadow: the 0.2 m mounds self-shadowed differently from frame to frame under a moving
        camera (S06 / S08 flat-tan flicker)."""
        shot = ctx.shot
        sl = math.tan(math.radians(max(0.8, clock.e(shot.m0))))
        shadow_len = min(60.0, 2.0 / sl)
        shadow_lods = (0, 1) if shadow_mid else (0,)
        kind = attrs["kind"]
        groups = [("", kind < HEAP, False, shadow_lods)]
        if side == "F":
            groups += [("Heap", kind == HEAP, True, ()), ("Ash", kind == ASH, True, ())]
        lod_all = np.full(len(kind), -1, np.int32)
        px_all = np.zeros(len(kind))
        for _g, m, _nd, sls in groups:
            idx = np.where(m)[0]
            sub = {k: v[idx] for k, v in attrs.items()}
            lod, px = shot_lod(shot, sub, sls, shadow_len if sls else 0.0)
            lod_all[idx] = lod
            px_all[idx] = px
        cw = np.clip((px_all - CW_PX[0]) / (CW_PX[1] - CW_PX[0]), 0.0, 1.0)
        cw = cw * cw * (3.0 - 2.0 * cw)
        objs, counts = [], []
        for gname, m, nodel, sls in groups:
            for lod in range(3):
                sel = np.where(m & (lod_all == lod))[0]
                if sel.size == 0:
                    continue
                name = f"ARM_{side}_{gname}{('Near', 'Mid', 'Far')[lod]}"
                ob = point_object(name, attrs, col, sel, {"CW": cw})
                core.gn_modifier(ob, tree, F0=float(shot.f0), Bank=banks[(side, lod)], NoDel=1.0 if nodel else 0.0)
                ob.visible_shadow = (not nodel) and lod in sls
                objs.append(ob)
                counts.append(f"{gname or 'agents'}/{('near', 'mid', 'far')[lod]} {sel.size}")
        n_cw = int((cw > 0.0).sum())
        log(f"{shot.id}: side {side} fixed per-shot instance sets: {', '.join(counts) or 'none'} "
            f"(culled {int((lod_all < 0).sum())} of {len(kind)}; foot-plant hold on {n_cw})")
        return objs

    # ------------------------------------------------------------------ golems
    def golem_joints(P):
        """Joint positions of an 18 m cairn golem in its local frame (+X forward) for pose P."""
        J = {}
        pz = P.get("pz", 6.8)
        pc = Vector((0.0, 0.0, pz))
        Mp = _rz(P.get("twist", 0.0) * 0.3)
        hunch = P.get("hunch", GOLEM_HUNCH)          # r3: torso hunched forward, the shoulder mass leads
        Mc = _rz(P.get("twist", 0.0)) @ _ry(P.get("lean", 0.1) + hunch) @ _rx(P.get("roll", 0.0))
        J["pc"], J["Mp"], J["Mc"] = pc, Mp, Mc
        cb = pc + Mc @ Vector((0, 0, 3.4))
        J["cb"] = cb
        J["heart"] = cb + Mc @ Vector((1.7, 0.0, 2.6))
        Mh = Mc @ _ry(P.get("head_pitch", 0.25) - 0.7 * hunch)
        J["Mh"] = Mh
        J["head"] = cb + Mc @ Vector((1.9, 0, 4.7)) + Mh @ Vector((0.3, 0, 0.4))     # sunk between the shoulders
        for s, side in (("L", 1.0), ("R", -1.0)):
            sh = cb + Mc @ Vector((0.3, side * 4.0, 4.6))
            hip = pc + Mp @ Vector((0.0, side * 1.6, -0.3))
            foot = P["foot" + s]
            knee, ank = _ik2(hip, foot + Vector((0, 0, 0.6)), 3.4, 3.2, Vector((1.0, side * 0.2, 0.0)))
            hand = P["hand" + s]
            elb, hand2 = _ik2(sh, hand, 4.6, 4.4, P.get("pole" + s, Vector((-0.5, side * 1.0, -0.2))))
            J.update({"sh" + s: sh, "hip" + s: hip, "knee" + s: knee, "ank" + s: ank, "elb" + s: elb,
                      "hand" + s: hand2, "foot" + s: foot})
        return J

    def golem_pose_walk(phase, sway=0.0):
        fl, fr = walk_feet(phase, GOLEM_STRIDE, 0.62, 1.1, 1.7)
        sw = math.sin(TAU * phase)
        P = dict(pz=6.5 - 0.25 * math.cos(4 * math.pi * phase), lean=0.22, twist=0.12 * sw, roll=0.04 * sw,
                 head_pitch=0.2, footL=fl, footR=fr)
        # r3: long arms hang low and swing like an ape's, knuckles near the knees (no robot T-pose)
        P["handL"] = Vector((2.4 - 3.0 * sw, 3.9, 3.0 + 0.8 * abs(sw)))
        P["handR"] = Vector((2.4 + 3.0 * sw, -3.9, 3.0 + 0.8 * abs(sw)))
        return P

    def golem_pose_stand(phase):
        b = math.sin(TAU * phase)
        P = dict(pz=6.6 + 0.08 * b, lean=0.2 + 0.02 * b, twist=0.03 * b + 0.08, head_pitch=0.18,
                 footL=Vector((0.8, 2.0, 0)), footR=Vector((-0.6, -2.0, 0)))
        P["handL"] = Vector((2.6, 3.8, 3.4 + 0.2 * b))       # asymmetric: one fist near the ground
        P["handR"] = Vector((3.4, -3.6, 1.6 - 0.15 * b))
        return P

    def golem_pose_climb(h, phase):
        """Hanging on the canyon wall (+X = towards the wall/plain), hands over the lip."""
        rz = h - GOLEM_H                       # root z (feet level)
        a = math.sin(TAU * phase * 2.0)
        P = dict(pz=6.6, lean=0.05, head_pitch=-0.2, twist=0.18 + 0.06 * a, roll=0.1,
                 footL=Vector((1.6, 1.8, 2.0 + 1.0 * max(0, a))), footR=Vector((1.6, -1.8, 2.0 + 1.0 * max(0, -a))))
        lip = -rz + 0.4                        # hands at world z ~ 0.4 (local z = lip)
        P["handL"] = Vector((6.0, 2.4, lip + 0.3 + 0.8 * max(0, a)))      # r3: reaching far over the edge
        P["handR"] = Vector((3.4, -4.4, lip - 2.2 + 0.8 * max(0, -a)))   # clawing at the wall below the lip
        P["poleL"] = Vector((-0.6, 1.0, -0.3))
        P["poleR"] = Vector((-0.6, -1.0, -0.3))
        return P

    def _seg01(lf, ab):
        return min(1.0, max(0.0, (lf - ab[0]) / float(ab[1] - ab[0])))

    G1_SIDE = Vector((2.5, -5.0, 8.5))        # right fist at the shot start (already out to the side)
    G1_COCK = Vector((-1.0, -6.2, 13.0))      # top of the wind-up: pulled back and up, still inside the frame
    G1_LAND = Vector((6.5, -6.0, 1.5))        # fist joint on the ground (the fist boulder's radius is ~1.6 m)
    G1_HANG = Vector((3.0, -4.6, 4.6))        # right arm hanging while the heart burns

    def s07_pose(lf):
        """G1 in S07 (shot-local frame). r4 (motion review): wind-up 0-20 with the fist kept in frame, overhand slam
        22-34 (G1_FIST_LAND), fist planted 34-38, the golem rears up 38-56 so the heart is upright at z=12 for the
        beam hit at 56, then strains while the heart burns: a 2.4 / 3.7 Hz shudder (0.62 / 0.97 rad per frame; was
        10.3 / 8.3 Hz, which aliased into a per-frame buzz) on a slow 0.4 Hz strain lean.
        pz stays <= 6.8 + _G1_DZ (~0) so both feet stay planted (the legs reach 6.6 m)."""
        P = dict(footL=Vector((1.4, 2.2, 0)), footR=Vector((-1.0, -2.1, 0)), head_pitch=0.2)
        up = _ss(_seg01(lf, G1_WINDUP))
        s = _seg01(lf, G1_SLAM)
        s_e = s ** 1.7                                              # the fist accelerates all the way down
        sb = _ss(_seg01(lf, (G1_SLAM[0] - 4, G1_SLAM[1])))          # the body leads the arm into the slam
        r = _ss(_seg01(lf, G1_RISE))
        settle = 0.18 * math.sin(math.pi * _seg01(lf, (G1_SLAM[1], G1_SLAM[1] + 5)))
        lean = 0.12 - 0.20 * up
        lean = lean + (0.80 - lean) * sb
        lean = lean + (0.0 - lean) * r
        twist = -0.32 * up
        twist = twist + (0.40 - twist) * sb
        twist = twist + (0.08 - twist) * r
        pz = 6.6 + 0.1 * up
        pz = pz + (5.2 - pz) * sb - settle
        pz = pz + (6.62 - pz) * r
        P["lean"], P["twist"], P["pz"] = lean, twist, pz + _G1_DZ[0]
        hr = G1_SIDE.lerp(G1_COCK, up)
        if lf > G1_SLAM[0]:
            hr = G1_COCK.lerp(G1_LAND, s_e) + Vector((2.5 * math.sin(math.pi * s_e), 0.0,
                                                        2.0 * math.sin(math.pi * s_e)))
        if lf > G1_RISE[0]:
            hr = G1_LAND.lerp(G1_HANG, r) + Vector((0.0, 0.0, 1.5 * math.sin(math.pi * r)))
        P["handR"] = hr
        P["poleR"] = Vector((-0.8, -1.0, 0.4 if lf < G1_SLAM[0] else -0.6))
        P["handL"] = Vector((2.2, 5.0, 6.0)).lerp(Vector((4.2, 4.6, 3.0)), sb).lerp(Vector((2.6, 4.4, 4.6)), r)
        P["head_pitch"] = 0.2 + 0.25 * sb * (1.0 - r)
        if lf >= G1_HIT - S07.f0:   # heart burning: shudder at 2-4 Hz, slow strain lean, head thrown back
            k = min(1.0, (lf - 56) / 58.0)
            tr = 0.035 * k * math.sin(lf * 0.62) + 0.02 * k * math.sin(lf * 0.97 + 1.0)
            P["roll"] = tr
            P["lean"] += tr * 0.7 + 0.04 * k * math.sin(lf * 0.11)
            P["head_pitch"] = 0.2 - 0.55 * _ss((lf - 56) / 30.0)
        return P

    # boulder layout: (segment or frame, params) -> 30 boulders
    BOULDERS = [
        # (anchor, t/offset, radii)
        ("P", (0.0, 1.3, -0.1), (2.0, 1.7, 1.5)), ("P", (0.1, -1.3, -0.1), (1.9, 1.7, 1.5)),
        ("C", (0.4, 0.0, 0.6), (2.0, 2.4, 1.6)),
        ("C", (0.8, 2.6, 2.4), (2.0, 1.6, 2.1)), ("C", (0.8, -2.6, 2.4), (2.0, 1.6, 2.1)),
        ("C", (-1.6, 0.0, 2.8), (1.8, 3.0, 2.4)), ("C", (0.3, 0.0, 4.4), (1.9, 2.8, 1.3)),
        ("SL", (0.0, 0.3, 0.2), (2.0, 1.9, 1.8)), ("SR", (0.0, -0.3, 0.2), (2.0, 1.9, 1.8)),
        ("H", (0.0, 0.0, 0.0), (1.5, 1.4, 1.6)),
        ("UL", 0.35, (1.3, 1.3, 1.9)), ("UL", 0.78, (1.15, 1.15, 1.6)),
        ("UR", 0.35, (1.3, 1.3, 1.9)), ("UR", 0.78, (1.15, 1.15, 1.6)),
        ("FL", 0.3, (1.1, 1.1, 1.6)), ("FL", 0.72, (1.05, 1.05, 1.4)), ("XL", 0.0, (1.7, 1.6, 1.6)),
        ("FR", 0.3, (1.1, 1.1, 1.6)), ("FR", 0.72, (1.05, 1.05, 1.4)), ("XR", 0.0, (1.7, 1.6, 1.6)),
        ("TL", 0.3, (1.45, 1.45, 1.6)), ("TL", 0.75, (1.3, 1.3, 1.4)),
        ("TR", 0.3, (1.45, 1.45, 1.6)), ("TR", 0.75, (1.3, 1.3, 1.4)),
        ("NL", 0.3, (1.15, 1.15, 1.4)), ("NL", 0.75, (1.05, 1.05, 1.3)),
        ("NR", 0.3, (1.15, 1.15, 1.4)), ("NR", 0.75, (1.05, 1.05, 1.3)),
        ("KL", 0.0, (1.6, 1.1, 0.7)), ("KR", 0.0, (1.6, 1.1, 0.7)),
    ]

    def _seg_mat(a, b, ref):
        u, w, ax = _frame(b - a, ref)
        return Matrix((u, w, ax)).transposed()

    def boulder_mats(J, rot):
        """World-free 4x4 matrices of the 30 boulders for joints J (rot: per-boulder fixed rotations)."""
        out = []
        X = Vector((1, 0, 0))
        for i, (anc, prm, rad) in enumerate(BOULDERS):
            if anc == "P":
                M3, c = J["Mp"], J["pc"] + J["Mp"] @ Vector(prm)
            elif anc == "C":
                M3, c = J["Mc"], J["cb"] + J["Mc"] @ Vector(prm)
            elif anc in ("SL", "SR"):
                M3, c = J["Mc"], J["sh" + anc[1]] + J["Mc"] @ Vector(prm)
            elif anc == "H":
                M3, c = J["Mh"], J["head"] + J["Mh"] @ Vector(prm)
            elif anc[0] in "UFTN":
                s = anc[1]
                a, b = {"U": ("sh", "elb"), "F": ("elb", "hand"), "T": ("hip", "knee"), "N": ("knee", "ank")}[anc[0]]
                pa, pb = J[a + s], J[b + s]
                M3 = _seg_mat(pa, pb, X)
                c = pa.lerp(pb, prm)
            elif anc[0] == "X":
                s = anc[1]
                M3 = _seg_mat(J["elb" + s], J["hand" + s], X)
                c = J["hand" + s]
            else:   # feet
                s = anc[1]
                M3 = _rz(0.0)
                c = J["ank" + s] + Vector((0.5, 0, -0.25))
            m = Matrix.Translation(c) @ (M3 @ rot[i]).to_4x4()
            out.append(m)
        return out

    def hull_rock_bm(rng, size, npts=16, bevel=0.1, shear=0.25):
        """r3: an angular fractured block: convex hull of points on a jittered box surface (flat split faces),
        coplanar triangles merged, edges chamfered by `bevel` m. size = full (x, y, z) extents in metres."""
        pts = []
        for _ in range(npts):
            ax = int(rng.integers(0, 3))
            p = rng.uniform(-1.0, 1.0, 3)
            p[ax] = math.copysign(1.0, rng.random() - 0.5) * rng.uniform(0.75, 1.0)
            pts.append(p)
        for c in range(8):                                  # knock the corners off (the chipped look)
            if rng.random() < 0.7:
                s = np.array([(c >> k & 1) * 2 - 1 for k in range(3)], float)
                pts.append(s * rng.uniform(0.55, 0.8, 3))
        sh = np.eye(3) + rng.uniform(-shear, shear, (3, 3)) * (1 - np.eye(3))
        bm = bmesh.new()
        for p in pts:
            q = sh @ p
            bm.verts.new((q[0] * size[0] / 2, q[1] * size[1] / 2, q[2] * size[2] / 2))
        bm.verts.ensure_lookup_table()
        bmesh.ops.convex_hull(bm, input=list(bm.verts), use_existing_faces=False)
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
        try:
            bmesh.ops.dissolve_limit(bm, angle_limit=math.radians(4.0), verts=list(bm.verts), edges=list(bm.edges))
        except Exception:   # pragma: no cover
            pass
        if bevel > 0:
            try:
                bmesh.ops.bevel(bm, geom=list(bm.edges) + list(bm.verts), offset=bevel, offset_type="OFFSET",
                                segments=1, profile=0.5, affect="EDGES", clamp_overlap=True)
            except Exception:   # pragma: no cover
                pass
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        return bm

    def make_boulder_mesh(name, rad, seed, mat):
        rng = np.random.default_rng(seed)
        bm = hull_rock_bm(rng, (rad[0] * 1.75, rad[1] * 1.75, rad[2] * 1.75), npts=18, bevel=0.1)
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        me.materials.append(mat)
        me.shade_flat()
        return me

    def link_mesh(name, mat, R=0.34, r=0.075, stretch=1.45):
        mb = MB()          # torus built by hand: 8 x 5
        rings = []
        for i in range(8):
            a = TAU * i / 8
            c = Vector((math.cos(a) * R * stretch, math.sin(a) * R, 0))
            tdir = Vector((-math.sin(a) * stretch, math.cos(a), 0)).normalized()
            u, w, ax = _frame(tdir, Vector((0, 0, 1)))
            rings.append(mb.ring(c, u, w, r, r, 5))
        for i in range(8):
            mb.bridge(rings[i], rings[(i + 1) % 8], 0)
        me = mb.to_mesh(name, [mat])
        me.shade_smooth()
        return me

    def key_obj(ob, f, M, prev):
        loc, q, _s = M.decompose()
        e = q.to_euler("XYZ", prev) if prev is not None else q.to_euler("XYZ")
        ob.location = loc
        ob.rotation_euler = e
        if f is not None:
            ob.keyframe_insert("location", frame=f)
            ob.keyframe_insert("rotation_euler", frame=f)
        return e

    class Golem:
        def __init__(self, gid, col, M):
            self.gid = gid
            self.col = col
            rng = np.random.default_rng(_seed(f"golem{gid}"))
            self.rot = [Euler(tuple(rng.normal(0, 0.35, 3))).to_matrix() for _ in BOULDERS]
            self.rock = M.get("g_rock")
            self.chain = M.get("g_chain")
            self.heart_m = M.get("g_heart")
            self.boulders = []
            for i, (anc, prm, rad) in enumerate(BOULDERS):
                me = make_boulder_mesh(f"ARM_F_G{gid}_Rock{i:02d}", rad, _seed(f"g{gid}b{i}"), self.rock)
                ob = bpy.data.objects.new(f"ARM_F_G{gid}_Rock{i:02d}", me)
                ob["vein"] = 1.0
                col.objects.link(ob)
                self.boulders.append(ob)
            self.link_me = link_mesh(f"ARM_F_G{gid}_Link", self.chain)
            self.links = []
            self.heart = None
            self.rings = []
            self.prev = [None] * len(self.boulders)

        def rest_place(self, J):
            """Chains (parented to boulders at the rest pose) and the heart cluster."""
            mats = boulder_mats(J, self.rot)
            for ob, m in zip(self.boulders, mats):
                ob.matrix_world = m
            heart_parent = self.boulders[2]
            hp = J["heart"]
            # heart: core + 24 rings
            me = bpy.data.meshes.new(f"ARM_F_G{self.gid}_HeartCore")
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.95)
            bm.to_mesh(me)
            bm.free()
            me.materials.append(self.heart_m)
            core_ob = bpy.data.objects.new(f"ARM_F_G{self.gid}_HeartCore", me)
            core_ob["core"] = 0.15   # r3: no 'chest lamp' on the far golems (S07 keys G1's heart from 1.0 up)
            self.col.objects.link(core_ob)
            core_ob.matrix_world = Matrix.Translation(hp)
            self.heart = core_ob
            ring_me = link_mesh(f"ARM_F_G{self.gid}_Ring", self.chain, R=0.42, r=0.09, stretch=1.0)
            for i in range(24):
                z = 1.0 - 2.0 * (i + 0.5) / 24
                a = i * 2.39996
                rr = math.sqrt(max(0.0, 1 - z * z))
                d = Vector((rr * math.cos(a), rr * math.sin(a), z))
                ob = bpy.data.objects.new(f"ARM_F_G{self.gid}_Ring{i:02d}", ring_me)
                ob["glow"] = 0.0
                ob["vein"] = 1.0
                self.col.objects.link(ob)
                q = d.to_track_quat("Z", "X")
                ob.matrix_world = Matrix.Translation(hp + d * 1.25) @ q.to_matrix().to_4x4()
                self.rings.append(ob)
            # chain strands from the heart to shoulders, hips, head (rigid with the chest)
            anchors = [(J["shL"], 7), (J["shR"], 8), (J["pc"] + J["Mp"] @ Vector((0.6, 1.2, 0.3)), 0),
                       (J["pc"] + J["Mp"] @ Vector((0.6, -1.2, 0.3)), 1), (J["head"], 9)]
            for k, (p, bi) in enumerate(anchors):
                a, b = hp, p
                L = (b - a).length
                nl = max(3, int(L / 0.62))
                prev_q = None
                for j in range(nl):
                    u = (j + 0.5) / nl
                    pt = a.lerp(b, u) + Vector((0, 0, -0.35 * math.sin(math.pi * u)))
                    d = (b - a).normalized()
                    q = d.to_track_quat("X", "Z") @ Quaternion((1, 0, 0), (j % 2) * math.pi / 2)
                    ob = bpy.data.objects.new(f"ARM_F_G{self.gid}_Chain{k}_{j:02d}", self.link_me)
                    ob["glow"] = 0.0
                    ob["vein"] = 1.0
                    self.col.objects.link(ob)
                    W = Matrix.Translation(pt) @ q.to_matrix().to_4x4()
                    par = self.boulders[bi if u > 0.5 else 2]
                    ob.parent = par
                    ob.matrix_basis = par.matrix_world.inverted() @ W
                    self.links.append(ob)
            # bridge links at shoulders/elbows/hips/knees (follow the child segment)
            for s in ("L", "R"):
                for (ja, jb, bi) in (("sh", "elb", 10 if s == "L" else 12), ("elb", "hand", 14 if s == "L" else 17),
                                     ("hip", "knee", 20 if s == "L" else 22), ("knee", "ank", 24 if s == "L" else 26)):
                    pa, pb = J[ja + s], J[jb + s]
                    d = (pb - pa).normalized()
                    for j in range(3):
                        pt = pa + d * (0.4 + 0.55 * j) + Vector((0.9, 0, 0))
                        q = d.to_track_quat("X", "Z") @ Quaternion((1, 0, 0), (j % 2) * math.pi / 2)
                        ob = bpy.data.objects.new(f"ARM_F_G{self.gid}_Bridge{ja}{s}{j}", self.link_me)
                        ob["glow"] = 0.0
                        ob["vein"] = 1.0
                        self.col.objects.link(ob)
                        par = self.boulders[bi]
                        ob.parent = par
                        ob.matrix_basis = par.matrix_world.inverted() @ (Matrix.Translation(pt) @ q.to_matrix().to_4x4())
                        self.links.append(ob)
            # heart follows the chest boulder too
            for ob in [self.heart] + self.rings:
                W = ob.matrix_world.copy()
                ob.parent = heart_parent
                ob.matrix_basis = heart_parent.matrix_world.inverted() @ W

        def place(self, root, yaw, J, f=None):
            R = Matrix.Translation(Vector(root)) @ Matrix.Rotation(yaw, 4, "Z")
            mats = boulder_mats(J, self.rot)
            for i, (ob, m) in enumerate(zip(self.boulders, mats)):
                self.prev[i] = key_obj(ob, f, R @ m, self.prev[i])

    def golem_P(mode, phase, h):
        if mode == "climb":
            return golem_pose_climb(h, phase)
        if mode == "walk":
            return golem_pose_walk(phase)
        if mode == "step":
            P = golem_pose_walk(0.25 * phase)
            return P
        return golem_pose_stand(phase)

    def build_golem(ctx, gid, col, M, rest_J):
        go = Golem(gid, col, M)
        # rest placement at the origin, then chains are parented relative to it
        go.place((0, 0, 0), 0.0, rest_J)
        bpy.context.view_layer.update()
        go.rest_place(rest_J)
        return go

    def animate_golem(ctx, go, gid, step=2):
        shot = ctx.shot
        frames = list(range(shot.f0, shot.f1 + 1, step))
        if frames[-1] != shot.f1:
            frames.append(shot.f1)
        modes = set()
        for f in frames:
            T = tw_of_frame(f)
            mode, x, y, z, yaw, phase, h = golem_track(gid, T)
            modes.add(mode)
            J = golem_joints(golem_P(mode, phase, h))
            go.place((x, y, z), yaw, J, f)
        for ob in go.boulders:
            core.set_interp(ob, "LINEAR")
        return modes

    # ------------------------------------------------------------------ G1: S07 slam + burst, rubble field
    def debris_targets(m_break):
        """Shatter point (x, y) in the rubble field for each boulder (world matrices at the break): the 15
        northernmost boulders fly to the north patch, the rest south, matched in x order (no crossings)."""
        _pieces, targets = debris_layout()
        pos = [m.to_translation() for m in m_break]
        order = sorted(range(len(pos)), key=lambda i: pos[i].y)
        half = len(order) // 2
        out = [None] * len(pos)
        for grp, fi in ((order[half:], 0), (order[:half], 1)):
            tg = sorted([t for t in targets if t[0] == fi], key=lambda t: t[1])
            gb = sorted(grp, key=lambda i: pos[i].x)
            for k, i in enumerate(gb):
                if k < len(tg):
                    out[i] = (tg[k][1], tg[k][2])
                else:
                    cx, cy = DEBRIS_FIELDS[fi]
                    out[i] = (cx + (k / len(gb) - 0.5) * DEBRIS_HALF[0], cy)
        return out

    def _append_bm(mb, bm, M4, mat_idx):
        base = len(mb.v)
        bm.verts.index_update()
        for v in bm.verts:
            mb.v.append(tuple(M4 @ v.co))
        for f in bm.faces:
            mb.face([base + v.index for v in f.verts], mat_idx)

    def _link_into(mb, M4, mat_idx, R=0.34, r=0.075, stretch=1.45):
        rings = []
        for i in range(8):
            a = TAU * i / 8
            c = Vector((math.cos(a) * R * stretch, math.sin(a) * R, 0))
            tdir = Vector((-math.sin(a) * stretch, math.cos(a), 0)).normalized()
            u, w, ax = _frame(tdir, Vector((0, 0, 1)))
            rings.append([mb.vert(M4 @ (c + u * (math.cos(TAU * k / 5) * r) + w * (math.sin(TAU * k / 5) * r)))
                          for k in range(5)])
        for i in range(8):
            mb.bridge(rings[i], rings[(i + 1) % 8], mat_idx)

    def build_rubble(col, M):
        """r3: the permanent G1 rubble field (S08 on): ~800 angular broken pieces <= 1.2 m high in two patches
        (|y| 25.5-40.0, x -46..-15) + broken chain links. One mesh, dead stone (no vein glow)."""
        t0 = time.time()
        pieces, _targets = debris_layout()
        rng = np.random.default_rng(_seed("rubble_mesh"))
        mb = MB()
        for (x, y, sx, sy, h, yaw, kind) in pieces:
            gz = float(clock.ground_z(x, y))
            if kind == 3:
                M4 = (Matrix.Translation(Vector((x, y, gz + 0.06))) @ Matrix.Rotation(yaw, 4, "Z")
                      @ Matrix.Rotation(rng.normal(0, 0.25), 4, "X") @ Matrix.Scale(1.4, 4))
                _link_into(mb, M4, 1)
                continue
            npts = (16, 13, 10)[kind]
            bev = (0.07, 0.04, 0.0)[kind] if min(sx, sy) > 0.25 else 0.0
            bm = hull_rock_bm(rng, (sx, sy, max(h, 0.05) * 1.3), npts=npts, bevel=bev, shear=0.3)
            tilt = Matrix.Rotation(rng.normal(0, 0.12), 3, "X") @ Matrix.Rotation(rng.normal(0, 0.12), 3, "Y")
            R3 = Matrix.Rotation(yaw, 3, "Z") @ tilt
            zs = [(R3 @ v.co).z for v in bm.verts]
            top, bot = max(zs), min(zs)
            k = h / max(1e-3, top - bot) * 1.25           # 1/5 of the piece sits below the salt
            M3 = Matrix.Diagonal((1.0, 1.0, k)) @ R3
            dz = gz + h - top * k
            M4 = Matrix.Translation(Vector((x, y, dz))) @ M3.to_4x4()
            _append_bm(mb, bm, M4, 0)
            bm.free()
        me = mb.to_mesh("ARM_F_G1_Rubble", [M.get("g_rock"), M.get("g_chain")])
        me.shade_flat()
        ob = bpy.data.objects.new("ARM_F_G1_Rubble", me)
        ob["vein"] = 0.0
        ob["glow"] = 0.0
        col.objects.link(ob)
        co = np.zeros(len(me.vertices) * 3)
        me.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        rel = co[:, 2] - clock.ground_z(co[:, 0], co[:, 1])
        te = math.tan(math.radians(clock.e(shots.SHOTS["S12"].m0)))
        tip = (co[:, 0] + np.maximum(rel, 0.0) / te).max()
        log(f"G1 rubble: {len(pieces)} pieces, {len(me.polygons):,} faces, top {rel.max():.2f} m above ground, "
            f"S12 shadow tips end at x <= {tip:.1f} ({time.time() - t0:.1f}s); fields {DEBRIS_FIELDS} "
            f"+-{DEBRIS_HALF}")
        return ob

    def build_g1(ctx, col, M):
        """G1 for S07 (slam, burn, break, burst) and the permanent rubble field in later shots."""
        shot = ctx.shot
        if shot.f0 > S07.f1:
            build_rubble(col, M)
            return None, "rubble"
        rest = golem_joints(golem_pose_stand(0.0))
        go = build_golem(ctx, 1, col, M, rest)
        rx, ry = g1_root_xy()
        root = (rx, ry, 0.0)
        R = Matrix.Translation(Vector(root)) @ Matrix.Rotation(G1_YAW, 4, "Z")
        fist = R @ golem_joints(s07_pose(G1_FIST_LAND - S07.f0))["handR"]
        log(f"G1 fist slam lands at global f{G1_FIST_LAND} (S07 local {G1_FIST_LAND - S07.f0}); contact "
            f"G1_FIST_LAND_XYZ={G1_FIST_LAND_XYZ} (fist joint now ({fist.x:.2f}, {fist.y:.2f}, {fist.z:.2f}), "
            f"drift {math.hypot(fist.x - G1_FIST_LAND_XYZ[0], fist.y - G1_FIST_LAND_XYZ[1]):.2f} m); "
            f"root ({rx:.2f}, {ry:.2f}), pelvis dz {_G1_DZ[0]:.3f}")
        f_break = G1_BREAK
        if shot.f1 < f_break:
            for f in range(shot.f0, shot.f1 + 1):
                J = golem_joints(s07_pose(f - S07.f0))
                go.place(root, G1_YAW, J, f)
            _g1_heart_keys(go, shot)
            for ob in go.boulders:
                core.set_interp(ob, "LINEAR")
            return go, "slam"
        # S07 itself (contains the break): pose until f_break, then the heart bursts and flings the boulders
        # outward on ballistic arcs toward the two rubble patches (they shatter there, after the cut)
        J = golem_joints(s07_pose(f_break - S07.f0))
        m_break = [R @ m for m in boulder_mats(J, go.rot)]
        tg = debris_targets(m_break)
        tracks = []
        rng = np.random.default_rng(_seed("fall_r3"))
        for i, m0 in enumerate(m_break):
            p0 = m0.to_translation()
            tx, ty = tg[i]
            hm = float(debris_hmax(tx))
            p1 = Vector((tx, ty, float(clock.ground_z(tx, ty)) + 0.5 * hm))
            vz0 = 3.0 + 4.0 * rng.random()
            dz = max(0.2, p0.z - p1.z)
            D = (vz0 + math.sqrt(vz0 * vz0 + 2 * 9.81 * dz)) / 9.81
            vxy = Vector(((p1.x - p0.x) / D, (p1.y - p0.y) / D, 0.0))
            tracks.append((p0, vxy, vz0, D, m0.to_quaternion(), Vector(rng.normal(0, 1, 3)).normalized(),
                           2.0 + 3.0 * rng.random()))
        for f in range(shot.f0, shot.f1 + 1):
            lf = f - S07.f0
            if f <= f_break:
                go.place(root, G1_YAW, golem_joints(s07_pose(lf)), f)
                continue
            tt = (f - f_break) / FPS
            for i, ob in enumerate(go.boulders):
                p0, vxy, vz0, D, q0, ax, spin = tracks[i]
                t_ = min(tt, D)
                pos = p0 + vxy * t_
                pos.z = p0.z + vz0 * t_ - 4.905 * t_ * t_
                q = Quaternion(ax, spin * t_) @ q0
                M_ = Matrix.Translation(pos) @ q.to_matrix().to_4x4()
                go.prev[i] = key_obj(ob, f, M_, go.prev[i])
        for ob in go.boulders:
            core.set_interp(ob, "LINEAR")
        _g1_heart_keys(go, shot)
        return go, "break"

    def _g1_heart_keys(go, shot):
        """Rings ignite one by one from the beam hit (f896, 0.1 s apart) and burst at the break (f955)."""
        for i, ob in enumerate(go.rings):
            f_on = G1_HIT + 2.4 * i
            for f, val in ((shot.f0, 0.0), (int(f_on), 0.0), (int(f_on) + 3, 1.6), (int(f_on) + 8, 1.0),
                           (G1_BREAK - 1, 1.15), (G1_BREAK + 1, 1.5), (G1_BREAK + 12, 0.0)):
                if shot.f0 <= f <= shot.f1 + 20:
                    ob["glow"] = val
                    ob.keyframe_insert('["glow"]', frame=f)
        for f, val in ((shot.f0, 1.0), (G1_HIT - 1, 1.0), (G1_HIT + 2, 1.5), (G1_BREAK - 1, 1.8),
                       (G1_BREAK + 1, 2.0), (G1_BREAK + 6, 0.0)):
            go.heart["core"] = val
            go.heart.keyframe_insert('["core"]', frame=f)
        for ob in go.links:
            for f, val in ((shot.f0, 0.0), (G1_HIT + 20, 0.0), (G1_BREAK - 1, 0.6), (G1_BREAK + 4, 0.0)):
                ob["glow"] = val
                ob.keyframe_insert('["glow"]', frame=f)
        for ob in go.boulders:
            for f, val in ((shot.f0, 1.0), (G1_BREAK, 1.6), (G1_BREAK + 10, 0.0)):
                ob["vein"] = val
                ob.keyframe_insert('["vein"]', frame=f)
        # rings fly apart at the break (in the chest boulder's frame, which keeps falling)
        rng = np.random.default_rng(_seed("rings"))
        for ob in go.rings:
            base = ob.matrix_basis.copy()
            loc0 = base.to_translation()
            d = Vector(rng.normal(0, 1, 3)).normalized() * (4.0 + 3.0 * rng.random())
            for f in (G1_BREAK, G1_BREAK + 3, G1_BREAK + 6, G1_BREAK + 10):
                tt = (f - G1_BREAK) / FPS
                ob.location = loc0 + d * tt
                ob.keyframe_insert("location", frame=f)
                ob.scale = (1.0 - 0.6 * min(1.0, tt / 0.4),) * 3
                ob.keyframe_insert("scale", frame=f)
        for ob in go.rings + [go.heart] + go.links + go.boulders:
            core.set_interp(ob, "LINEAR")

    def build_golems(ctx, col, M):
        shot = ctx.shot
        T0 = tw_of_m(shot.m0)
        T1 = T0 + (shot.f1 - shot.f0) / FPS
        built = []
        rest = golem_joints(golem_pose_stand(0.0))
        for gid in (1, 2, 3, 4, 5):
            if gid == 1 and T1 >= T_S07 - 1.0:
                # r3b: the rubble's sun shadows (<= 1.2 m / tan e, ending west of x = +12) count too, so a shot
                # that sees only the shadows still builds the field (R4)
                sh_len = min(40.0, DEBRIS_HMAX / math.tan(math.radians(max(0.5, clock.e(shot.m0)))))
                if not in_view(shot, [(clock.GOLEM_G1[0], clock.GOLEM_G1[1], 0.0),
                                      (clock.GOLEM_G1[0], clock.GOLEM_G1[1], 18.0)] +
                               [(min(12.0, cx + sx * DEBRIS_HALF[0] + dsh), cy + sy * DEBRIS_HALF[1], 0.5)
                                for (cx, cy) in DEBRIS_FIELDS for sx in (-1, 0, 1) for sy in (-1, 0, 1)
                                for dsh in (0.0, sh_len)],
                               margin=0.25):
                    continue
                go, mode = build_g1(ctx, col, M)
                built.append(f"G1:{mode}")
                continue
            pts = []
            for T in (T0, (T0 + T1) / 2, T1):
                mode, x, y, z, yaw, ph, h = golem_track(gid, T)
                if mode != "hidden":
                    pts += [(x, y, z + 2.0), (x, y, z + 17.0)]
            if not pts or not in_view(shot, pts, margin=0.2):
                continue
            go = build_golem(ctx, gid, col, M, rest)
            modes = animate_golem(ctx, go, gid, step=2 if shot.lens < 60 else 3)
            built.append(f"G{gid}:{'/'.join(sorted(modes))}")
        return built

    # ------------------------------------------------------------------ build(ctx)
    def build(ctx):
        t0 = time.time()
        shot = ctx.shot
        A, F = build_model()
        c = model_counts(A, F)
        log(f"{shot.id}: allies {c['allies']:,} (+{c['bearers']} bearers +{c['crew']} crew, {c['flags']} flags) / "
            f"Faded {c['thralls'] + c['hounds']:,} ({c['thralls']:,} thralls + {c['hounds']} hounds) + 5 golems")
        clouds, cached = shot_clouds(shot)
        t1 = time.time()
        act = shot.act
        hor = ctx.reg.get("look", {}).get("fog", shots.ACTS[act]["fog"])
        zen = {"I": "#5B4A6E", "II": "#57486A", "III": "#4A3E48", "IV": "#3E3A5C", "V": "#14121F"}[act]
        gain = {"I": 0.75, "II": 0.7, "III": 0.5, "IV": 0.45, "V": 0.1}[act]
        sun = None
        if clock.e(shot.m0) > 0.3:
            sun = (tuple(clock.to_sun(shot.m0)), "#FFD9AE" if act == "I" else "#FFC48C")
        # r3b: after sunset (act V, S16) the far cards are the only way the two halted masses read at ~2 km:
        # the Faded keep their violet seams, the allies' backs catch the bright western twilight (a rim <= 0.15)
        FAR_GLOW[:] = [0.15, 0.45] if act == "V" else [0.06, 0.18]
        M = Mats(env=(hor, zen, "#B9B2A6", gain), sun=sun)
        for k in set(MAT_KEY.values()):
            M.get(k)
        banks = build_banks(M)
        t2 = time.time()
        tree = crowd_tree()
        ca = core.collection("ARMY_ALLY")
        cf = core.collection("ARMY_FADED")
        shadow_mid = shot.id in ("S05", "S03", "S04")
        crowd_objects(ctx, "A", clouds["A"], banks, tree, ca, shadow_mid)
        crowd_objects(ctx, "F", clouds["F"], banks, tree, cf, shadow_mid)
        nF = clouds["F"]
        log(f"{shot.id}: points allies {len(clouds['A']['kind']):,}, Faded {int((nF['kind'] < HEAP).sum()):,} + "
            f"heaps {int((nF['kind'] == HEAP).sum()):,} + ash cards {int((nF['kind'] == ASH).sum()):,}"
            f" (cut {'cached' if cached else 'built'} {t1 - t0:.1f}s)")
        t3 = time.time()
        built = build_golems(ctx, cf, M)
        log(f"{shot.id}: golems {built or 'none in view'} ({time.time() - t3:.1f}s)")
        log(f"{shot.id}: build {time.time() - t0:.1f}s (banks {t2 - t1:.1f}s)")
        reg = ctx.reg.setdefault("armies", {})
        reg["golems"] = built
        reg["g1_fist_land"] = (G1_FIST_LAND, G1_FIST_LAND_XYZ)
        if os.environ.get("FILM_ARM_DIAG"):
            _diag_ids(ctx, [int(v) for v in os.environ["FILM_ARM_DIAG"].split(",") if v.strip()])

    def _diag_ids(ctx, frames):
        """Test aid (FILM_ARM_DIAG=f1,f2,...): evaluate the crowd instances at the given frames and check that the
        persistent ids are unique and pair each agent with itself between consecutive frames."""
        sc = ctx.scene
        snaps = []
        for f in frames:
            sc.frame_set(f)
            dg = bpy.context.evaluated_depsgraph_get()
            cur, dup = {}, 0
            for inst in dg.object_instances:
                if not inst.is_instance or inst.parent is None or not inst.parent.name.startswith("ARM_"):
                    continue
                key = (inst.parent.name, int(inst.persistent_id[0]))
                dup += key in cur
                cur[key] = inst.matrix_world.translation.copy()
            snaps.append((f, cur, dup))
            ids = [k[1] for k in cur]
            log(f"diag f{f}: {len(cur)} crowd instances, {dup} duplicate ids, id range "
                f"{min(ids) if ids else '-'}..{max(ids) if ids else '-'}")
        for (fa, a, _), (fb, b, _) in zip(snaps, snaps[1:]):
            common = [k for k in a if k in b]
            dist = np.array([(a[k] - b[k]).length for k in common]) if common else np.zeros(1)
            log(f"diag f{fa}->f{fb}: {len(common)} ids in both ({len(a) - len(common)} gone, "
                f"{len(b) - len(common)} new); per-frame move median {np.median(dist):.2f} m, p99 "
                f"{np.percentile(dist, 99):.2f} m, max {dist.max():.2f} m")

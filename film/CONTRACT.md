# Module contract (read with BIBLE.md)

The film is **built and rendered one shot at a time**. `film/main.py` resets the scene, applies the shot's
render settings, keys the world-clock properties, then calls `build(ctx)` on each module the shot needs
(`shots.SHOTS[id].mods`; `world` always), then builds the shot camera and the compositor.

## Run

```
python tools/blend.py still --shot S10 --only castle --frames 1260 --scale 30      # world is always added
python tools/blend.py still --shot S10 --frames 1201,1260,1320 --scale 40           # every module the shot uses
python tools/blend.py still --shot S10 --only castle --cam 300,-600,120:395,0,200:35 --tag castle_far
python tools/blend.py build --shot S10                                              # writes build/S10.blend
python tools/sheet.py build/review/castle.jpg build/stills/castle_*.png --cols 3   # contact sheet
```

- Frames are **global** (1..2112). Shot-local frame = `f - shot.f0`. `--quality draft` (default for stills)
  uses 16 samples and coarse volumes; `--quality final` uses BIBLE §9 values.
- At most 2 Blender processes run at once (GPU slots in `build/locks`); a third caller waits. Keep test
  stills small (`--scale 25`–`40`) and few. Logs: `build/logs/`.
- Output: 1920×804. Camera per shot `CAM_<id>` (cameras.py, from shots.py).

## Module API

```python
def build(ctx) -> None
```

| ctx field | meaning |
|---|---|
| `ctx.scene` | the scene |
| `ctx.shot`, `ctx.shot_id` | `shots.Shot` (f0, f1, m0, lens, keys, act, vol_end, mods, castle_lod, ...) |
| `ctx.frames` | `range(shot.f0, shot.f1 + 1)` (global frames) |
| `ctx.only` | modules built in this run (others may be absent: never rely on them) |
| `ctx.quality` | `'draft'` / `'final'` |
| `ctx.reg` | dict for optional hand-offs. Only `world` writes `ctx.reg["look"]` (fog colour / mist hints) |

Allowed imports: `bpy`, `bmesh`, `mathutils`, `numpy`, `core` (helpers), `clock` (time, geometry,
choreography), `shots` (shot table). **Never import or read another film module or its objects.**
Build only what the current shot sees (use `ctx.shot_id`, the camera in `shots.py`, and `clock`).

## Shared truth lives in `clock.py`

- World time: `clock.m_at(f)`, `clock.t_world(m)`, `clock.sun_state(m)`, `clock.v(m)`, `clock.pulse(f, flame)`
  (`'gate' | 'spire' | 'head'`), `clock.charge_at(f)`, `clock.drain_at(f)`, `clock.seam_z(f)`,
  `clock.crack_z(f)`, `clock.terminator_h(m, X)`, `clock.halt_frame(x, y, side)`, `clock.beam_front_x(f)`,
  `clock.burned_frame(x, y)`, `clock.censer_angle(f)`, `clock.ward_on(f)`, `clock.gate_fire_level(f)`
  (gate flame envelope: off before S01 f134, sucked in / relit in S09), `clock.fire_stream_x(f)` (S09),
  `clock.king_presence(f)` (S09 condensation 0→1), `clock.seam_front(f)` / `clock.seam_z(f)`.
- Castle rib profile: `clock.RIB_BEZIER` / `clock.rib_point(t)` (r, z) — the 24 ribs are built on exactly this
  curve (azimuths 7.5°+15°·i measured from +X, like the buttresses, so no rib sits on the west gate axis), so the seam timing and crow perches match. Seam reaches z=70 at f133
  (≈98 m/s along the rib; at S01 f100 the front is at z≈202 — this replaces the BIBLE's 255 estimate).
- S15 clash point `clock.S15_CLASH` (blade meets the lowered staff at global f1921); Ria's dash `clock.ria_dash_x(f)`.
- Geometry: `clock.ground_z(x, y)` (floats or numpy arrays — use it for every placement; no raycasts),
  landmarks (`KING_ROOT`, `GATE_FIRE`, `DISHES`, `CANYON`, `SOUTHSPUR`, `BURNT_PATH`, `GOLEM_*`, `S07_*`,
  `S14_*`, `S15_*` ...), `clock.build_events()` for persistent traces (R4) with their global start frames.
- Party: `clock.ria_xy(f)`, `clock.party_xy(name, f)` (`RIA GOR SIE INE`), `clock.party_heading(f)`.
- Armies: `clock.ally_front_x(m)`, `CONTACT_M`, `contact_m_at(y)`, `CAVALRY`, `FADED_CROSS_M`.
- If you need a shared value that is missing, compute it locally (prefix `_`) **and report it** — do not
  edit `clock.py`, `shots.py`, `core.py`, `main.py`, `render.py`, `cameras.py`, `tools/` or `BIBLE.md`.

## Time-varying values (no frame_change handlers)

- Scene properties `wc_m, wc_tw, wc_sun_e, wc_sun_S, wc_sun_T, wc_v, wc_G, wc_pulse, wc_pulse_spire,
  wc_pulse_head, wc_fire_share, wc_charge, wc_drain_x, wc_seam_z, wc_crack_z, wc_terminator_h, wc_halt_t`
  are keyed every frame of the shot. In shaders read them with an **Attribute node, type `VIEW_LAYER`,
  name `wc_pulse`** (verified to update per frame in EEVEE renders).
- For object/light/node values use `clock.key_series(idblock, data_path, ctx.shot.f0, ctx.shot.f1, fn, index)`
  (one LINEAR key per frame). Drivers reading `scene["wc_*"]` also work; check them at two frames.
- Geometry Nodes cannot read scene props: pass the world time as a GN input
  (e.g. `T0 = clock.t_world(ctx.shot.m0)` and in-shot seconds from Scene Time minus `ctx.shot.f0/24`),
  or key a GN input with `core.gn_input_path(mod, name)`.

## Ownership

| module | owns (collection / prefix) | lights it owns |
|---|---|---|
| `world.py` | `WORLD` / `WLD_`: terrain (salt plain, canyon ring + mesa + purple cave glows), plaza paving, Southspur, ridge card, haze volume `WLD_FogBox`, gust field, world shader `W_Sky` (sky gradient, sun disc, Belt of Venus, cirrus) | `WLD_Sun` (energy/angle/temperature keyed from `clock.sun_state`) |
| `castle.py` | `CASTLE` / `VK_`: drum, buttresses, ribs, bands, needles, sky bridges, spire, lantern cage + flame, finial, gate + gate flame cards, bridge, slits, sentries, chains; seam / crack / sunband shaders | `VK_GateFire_Key`, `VK_LanternFire_Key`, interior area lights |
| `armies.py` | `ARMY_ALLY`, `ARMY_FADED`, `ARMY_POSEBANK` (render-excluded) / `ARM_A_`, `ARM_F_`: both armies, cavalry, banners, Faded thralls, slag hounds, 5 golems (G1 slam + collapse + permanent debris), deaths (dissolve + ash burst cards + permanent heaps) | none |
| `characters.py` | `PARTY` / `PTY_RIA_ PTY_GOR_ PTY_SIE_ PTY_INE_`: four bodies (MPFB CC0 base), rigid armour, capes (cloth), weapons (Dawnedge with charge glow from `wc_charge`, Gorvan's mirror shield, Siel's ring lens, Ine's bow), per-shot animation, S15 dash afterimages `PTY_RIA_Ghost_0..2` (copies of Ria's evaluated mesh) | none (sword glow is emission) |
| `demonking.py` | `KING` / `DK_`: body, mantle cage, head cage + flame, cloak (cloth) + 3,200 slate scales, staff, censer (pendulum), ward arcs `DK_Ward`, S09 condensation, S12 hand raise, S15 parry | `DK_HeadFire` |
| `fx.py` | `FX` / `FX_`: Southspur dishes `FX_Dish_00..11`, beams + spots, burnt path decal, dust (contact, impact ring), smoke column (S06), flare arrow + light, fire stream (S09, moving light), violet pulse (S12), drain strip, scorch (S14), relay beams (S07, S14), footprints (S15), strike flash, crows (perched on ribs, take off by `seam_z`) | flare-arrow light, `FX_FireStream` light |

Shadow-casting lights per shot ≤ 4 (sun, gate fire, head fire, + one of lantern/flare/stream).
Lights that do not need shadows must have `use_shadow = False`.

## Rules

- Z-up, 1 unit = 1 m, +X east (castle), sun in the west at elevation `clock.e(m)` ≈ 1.2–7°.
- Wind is (6, 0, 0) m/s in every shot: flags, capes, smoke and dust lean +X.
- R2 diegetic light: every light has a visible source. No unmotivated fill (one rim ≤ 0.15 allowed).
- Pure white-gold `#FFF3D6` is forbidden before S14 f1817 (only the charged blade and the S15 flash).
- Originality: no eye-shaped towers, no single black spike tower, no burning eye, no Gothic cathedral, no
  floating castle, no crown spires; no ray-burst sun emblem. Names: no kindle / cinder / ashen words.
- Expensive one-off assets (MPFB humans, pose banks, cloth bakes, crowd caches) go to
  `build/cache/<module>/...` with a version string in the file name, so a code change can invalidate them.
- Keep a module's build for one shot under ~90 s after caches exist, and VRAM modest (two renders share 8 GB
  during development).
- Use `print(f"[<module>] ...")` for log lines you want surfaced by tools/blend.py.

## Review r2 changes (2026-11-26)

- **Contact moved into S11**: `clock.contact_frame()` = 1512 = S11's last frame (side view shows the touch).
  S12 (m0 = m_c − 1 frame) opens on the reaction: the violet pulse starts at the contact and reaches each
  party member at `clock.pulse_arrival_frame(name)` (Ria ≈ 1544). Ria's cape flicker and flinch key to that.
  The King's hand raise and the halt wave stay at S12 local f24 (`clock.HALT_START`).
- S09–S12 stance: Siel stands at `clock.STANCE_S09_S12["SIE"]` = (−5.0, 1.6) (already in `clock.party_xy`);
  Gorvan kneels with the shield edge-on so only Ria's shadow reaches the hem first.
- S06 flare burst point `clock.S06_FLARE` at `clock.S06_FLARE_FRAME` (fx draws it, Ine aims at it).
- Dash afterimages belong to characters (`PTY_RIA_Ghost_*`); fx keeps the footprints.
- Cameras changed for S01, S02, S05, S08 (18 mm), S09, S10, S11, S12 (24 mm), S14 — see shots.py.
- render.py: compositor haze only on materials with the `haze_mask` AOV (castle, armies, party, King), height-aware.

## Round-3 integration notes (2026-11-27)

- Deliberate departure from BIBLE §2.5/§9: `WLD_Sun.angle` is 0.12° in S09–S12 (world.py `SUN_ANGLE_SHOT`) so the
  shadow fingers stay black to their tips; the visible sun disc keeps its 0.265° radius; other shots keep 0.53°.
  Ria's dark tip lands on the hem at f1512 partly because the shadow map trims ~1.8 m off the geometric tip
  (characters' `RIA_ShadowCap`): re-check S11 f1490/f1512 if sun angle, shadow filter or resolution change.
- The King has a shadow-only silhouette proxy (demonking `DK_ShadowProxy`) excluded from DK_HeadFire's blockers.
- render.py: per-shot CDL grade (`GRADE`), S10–S12 gold-band lift (`HUE_LIFT`), S16 cap lift (`CAP_LIFT`, now
  excluding castle's `vk_crack` AOV), S15 flash tint, mesa excluded from the gate key with a mesa-only fill.
- clock: `S06_FLARE` moved on screen (−280, 7, 5.5); `fire_stream_x` reaches the King at S09 local f96;
  `GOLEM_DEBRIS` is two low rubble fields (≤ 1.2 m). Armies now build in S09–S11 and S14 (R4 traces).

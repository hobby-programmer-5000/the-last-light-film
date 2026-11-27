export const meta = {
  name: 'demon-castle-world-design',
  description: 'Design a medieval-fantasy world + shot list for a procedural Blender film (3 proposals, 2 judges, synthesis)',
  phases: [
    { title: 'Propose', detail: '3 independent world+film proposals from different angles' },
    { title: 'Judge', detail: '2 judges with distinct lenses score all proposals' },
    { title: 'Synthesize', detail: 'merge winner + best grafts into the production bible' },
  ],
}

const BRIEF = `
USER REQUEST (Korean, paraphrased): "You ARE the world model. Imagine and build a medieval fantasy world, then make it into a video.
Write the objects in code and refine them with Blender. The protagonists: a standoff between the Demon King (마왕) and the Hero's party (용사 파티).
Setting: a battlefield around a huge Demon King's castle (규모가 큰 마왕성 주변의 전장)."

"You are the world model" means: the film should feel like the output of a coherent simulated world — consistent scale, light, weather,
physics-plausible motion, cause and effect (a spell is cast -> it lands -> ground reacts; armies move with intent). Lore should be invented, original.

HARD CONSTRAINTS
- Everything is built procedurally with Blender 5.3 Python (bpy, bmesh, modifiers, geometry nodes built from Python, shader node trees built from Python).
  No downloaded models, textures or HDRIs. Procedural textures/noise only. Built-in add-ons available: MPFB 2.0.18 (MakeHuman base human mesh + targets + rigs,
  base assets CC0; no clothes/hair packs installed), Rigify, node_wrangler.
- Hardware: RTX 2070 Max-Q 8 GB, i7-9750H 6c/12t, 32 GB RAM. Final render with EEVEE (engine id 'BLENDER_EEVEE'), 1920x1080, 24 fps.
  Budget: total render must finish in roughly 2-4 hours, so plan for ~3-6 s/frame. Cycles only for maybe a couple of hero stills, not the film.
- Target length 60-90 seconds (1440-2160 frames). Silent-film-safe (picture tells the story); a procedural soundtrack synthesized with numpy may be added later.
- Must be ORIGINAL: no recreation of any existing game/anime/film/novel's characters, castle, names, emblems or look
  (avoid e.g. Dragon Quest, Final Fantasy, Elden Ring, Dark Souls, Berserk, Frieren, Overlord, LOTR's Barad-dur/Minas Tirith look-alikes).
  Generic tropes (demon king, hero party, siege, dragons, golems, magic circles) are fine.
- Characters will be seen mostly in wide and medium shots; faces never in extreme close-up (procedural faces are weak). Silhouette, costume shape,
  colour coding, cloth/cape motion, glowing weapons and magic carry identity. Plan staging that hides weaknesses (backlight, fog, distance, rim light, smoke).
- Large scale: thousands of soldiers/monsters via instancing (geometry nodes or collection instances), a castle that reads as colossal (hundreds of meters),
  volumetric fog/smoke, embers, banners. EEVEE volumetrics are available (world volume and volume objects).

WHAT A PROPOSAL MUST CONTAIN (write in Korean prose; keep technical identifiers in English)
1. Title (Korean + English) and a one-line logline.
2. World lore in ~10 lines: name of the world/region, who the Demon King is and why this castle, why the hero's party is here now, the stakes. Original names.
3. Geography + battlefield layout in METERS with an XY map description (castle position, cliffs/chasm/river/bridge, army lines, where the party stands,
   where the Demon King appears). Sun/moon direction, time of day, weather. Colour script (dominant palette per act).
4. The castle: architecture concept (silhouette, distinctive features that are NOT look-alikes of famous castles), dimensions, materials, lights.
5. Factions/armies: human alliance army and the demon army — unit types, counts, how they're instanced and animated cheaply.
6. Characters: Hero party (3-5 members: role, silhouette, colours, weapon, signature magic/move) and the Demon King (scale vs humans, silhouette, motif).
   For each: a concrete procedural build recipe (MPFB base + procedural armor? Or stylized primitive/skin-modifier/metaball build?) and how it's animated.
7. Shot list: 10-18 shots with frame ranges at 24 fps, camera type (lens mm, move), what happens, the emotional beat, and the 'world model' causal detail in that shot.
   A clear arc: establish scale -> armies clash -> party pushes through -> standoff (the core: Demon King vs party face-off) -> a decisive exchange/cliffhanger.
8. Technical plan: module breakdown (terrain, castle, armies, characters, demon king, FX, sky/lighting, cameras, compositor), what each module outputs,
   the riskiest parts and how to de-risk them, rough per-shot EEVEE cost.
Be specific and buildable. Numbers over adjectives.
`

const ANGLES = [
  { key: 'spectacle', text: 'SPECTACLE-FIRST: maximise epic scale and awe — colossal castle, vast armies, sky phenomena, sweeping camera moves. Still respect every constraint.' },
  { key: 'drama', text: 'CONFRONTATION-FIRST: the heart is the face-off between the Demon King and the party — staging, silhouettes, tension, a memorable visual idea for the standoff and the decisive moment. Battle scale serves the confrontation.' },
  { key: 'craft', text: 'PRODUCTION-FIRST: you are a technical director who knows what procedural bpy + EEVEE on an RTX 2070 can make look GREAT versus what will look cheap. Choose a world, art direction and shots that play to procedural strengths (fog, light shafts, silhouettes, instanced crowds, emissive magic, stylized-painterly materials) and hide the weaknesses — while still being epic and original.' },
]

const PROPOSAL_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    markdown: { type: 'string', description: 'the full proposal, Korean prose, sections 1-8' },
  },
  required: ['title', 'markdown'],
}

phase('Propose')
const proposals = (await parallel(ANGLES.map((a, i) => () =>
  agent(`${BRIEF}\n\nYOUR ANGLE: ${a.text}\n\nWrite proposal #${i + 1}. Do not read or write any files; return the proposal only.`,
    { label: `propose:${a.key}`, phase: 'Propose', schema: PROPOSAL_SCHEMA })
))).filter(Boolean)
log(`${proposals.length} proposals: ${proposals.map(p => p.title).join(' | ')}`)

const ALL = proposals.map((p, i) => `===== PROPOSAL ${i + 1}: ${p.title} =====\n${p.markdown}`).join('\n\n')

const JUDGE_SCHEMA = {
  type: 'object',
  properties: {
    scores: { type: 'array', items: { type: 'object', properties: {
      proposal: { type: 'integer' }, score: { type: 'number', description: '0-10' },
      strengths: { type: 'string' }, weaknesses: { type: 'string' } }, required: ['proposal', 'score', 'strengths', 'weaknesses'] } },
    winner: { type: 'integer' },
    grafts: { type: 'array', items: { type: 'string' }, description: 'specific ideas from non-winning proposals worth grafting into the winner' },
    must_fix: { type: 'array', items: { type: 'string' }, description: 'problems the final bible must fix' },
  },
  required: ['scores', 'winner', 'grafts', 'must_fix'],
}

const LENSES = [
  { key: 'cinema', text: 'LENS: cinematic impact, clarity of the story in pictures alone, originality (flag anything that resembles an existing IP), strength of the standoff moment, and the "world model" coherence (scale, causality, light).' },
  { key: 'feasibility', text: 'LENS: production feasibility and final look quality with procedural Blender 5.3 bpy + EEVEE on an RTX 2070 Max-Q within a 2-4 h render budget. Which shots will look cheap? Which characters are unbuildable? Is the module plan sane? Penalise anything that will look worse than a good stylized indie cinematic.' },
]

phase('Judge')
const verdicts = (await parallel(LENSES.map(l => () =>
  agent(`${BRIEF}\n\nYou are a judge. ${l.text}\n\nScore each proposal 0-10, pick a winner, list grafts and must-fix items. Be concrete.\n\n${ALL}`,
    { label: `judge:${l.key}`, phase: 'Judge', schema: JUDGE_SCHEMA })
))).filter(Boolean)

phase('Synthesize')
const bible = await agent(`${BRIEF}

You are the director + technical director writing the PRODUCTION BIBLE that a team of Blender-Python module builders will implement exactly.
Start from the proposals and judges below. Take the judged winner (if judges disagree, choose the one with higher combined score and justify in one line),
graft the listed best ideas, and fix every must-fix item.

Output a single Markdown document in Korean (technical identifiers, file names, object names, numbers in English) with these sections:
# <Title>
## 0. 한 줄 / 결정 요약 (which proposal won and what was grafted)
## 1. 세계관 (lore, original names)
## 2. 전장 지도 (coordinate system: Blender Z-up, 1 unit = 1 m, origin at the party's standoff spot; list every landmark with XY(Z) coordinates and sizes; sun direction as Euler or vector; time/weather)
## 3. 컬러 스크립트 (per act: key light colour/temperature, fog colour/density, emissive accent colours as hex)
## 4. 마왕성 (architecture with dimensions, part list for the builder)
## 5. 군대 (unit types, counts, placement regions, animation approach)
## 6. 캐릭터 (each party member + Demon King: height, proportions, part list, colours hex, weapon, signature FX, animation beats)
## 7. 샷 리스트 (table: shot id S01.., frame start-end at 24 fps, duration s, lens mm, camera start/end position+target in world coords, move, action, causal detail, notes). Total 60-90 s.
## 8. 모듈 계약 (module files under film/: e.g. world.py terrain+sky, castle.py, armies.py, characters.py, demonking.py, fx.py, cameras.py, comp.py, main.py;
   for each: the function signature it must expose, the collection name it builds into, object naming prefix, what it may NOT touch, and its acceptance test (which test frames to render and what must be visible))
## 9. 렌더 설정 (EEVEE settings, volumetrics, shadows, AO/GI, motion blur, colour management view transform 'AgX' and look, compositor glare/vignette, per-shot cost budget)
## 10. 리스크와 대응

Be exhaustive on numbers: builders must not have to invent positions or sizes. Keep it buildable on the stated hardware.

JUDGES:
${JSON.stringify(verdicts, null, 1)}

PROPOSALS:
${ALL}`, { label: 'synthesize-bible', phase: 'Synthesize' })

return { titles: proposals.map(p => p.title), verdicts, bible }

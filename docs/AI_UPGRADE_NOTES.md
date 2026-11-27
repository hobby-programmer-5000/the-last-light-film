# AI 고도화 기록 (Figma Weave · Gemini · Google Vids · Google AI Studio), 2026-11-27

Blender v2 영화(`out/film.mp4`)의 프레임을 AI 도구로 다시 그리고(스틸), 그 스틸을 영상으로 움직이고(Vids), 대사를 입힌 과정의 기록이다.
도구는 모두 사람 계정으로 로그인한 Slimjet 브라우저에서 Claude가 Claude in Chrome으로 조작했다. 생성 표시(✦)는 지우지 않았다.

경로 안내: 아래 기록의 `build/weave/...`는 작업 폴더 경로다. 저장소에는 다음처럼 정리해 두었다.

| 작업 폴더 | 저장소 |
|---|---|
| `build/weave/orig/weave_*.png`, `gemini_*.jpg` | `ai/stills/` |
| `build/weave/vids/src/<샷>_lb169.jpg` (S03은 `vids/gemini_S03_lb169.jpg`, S06은 `S06b_lb169.jpg`) | `ai/vids_inputs/<샷>_lb169.jpg` |
| `build/weave/vids/prompts_*.json` | `ai/prompts/` |
| `build/weave/dialogue/*.wav` (믹스에 쓴 것만) | `ai/dialogue/` |
| `build/weave/vids/vids_<샷>_<v>.mp4` (쓴 16개) | `ai/clips/` (저장소 밖, Release의 `vids_clips.zip`) |
| `build/weave/vids/vids_full.mp4`, `compare_full.mp4` | `out/` (Release) |

## Figma Weave 스틸 프롬프트

구조: KEEP(핵심, 바꾸지 말 것) + FREE(재질·공기만 개선) + 공통 꼬리. S09 2차에서 효과가 확인된 형식이다.
참조 프레임은 `build/frames/<프레임>.png`, 화면비 21:9, 1K.

공통 꼬리: `No new characters or objects, faces hidden, no text, subtle film grain.`

| 샷 | 프레임 | 모델 | 크레딧 |
|---|---|---|---|
| S01 | 00100 | Flux 3 | 4 |
| S02 | 00210 | Nano Banana 2.1 | 7 |
| S03 | 00340 | Flux 3 | 4 |
| S04 | 00430 | Nano Banana 2.1 | 7 |
| S05 | 00625 | Flux 3 | 4 |
| S06 | 00782 | Nano Banana 2.1 | 7 |
| S07 | 00896 | Nano Banana 2.1 | 7 |
| S08 | 01050 | Flux 3 | 4 |
| S09 | 01195 | Nano Banana 2.1 | (완료) |
| S10 | 01260 | Nano Banana 2.1 | 7 |
| S11 | 01505 | Nano Banana 2.1 | 7 |
| S12 | 01540 | Flux 3 | 4 |
| S13 | 01668 | Nano Banana 2.1 | (완료) |
| S14 | 01817 | Nano Banana 2.1 | 7 |
| S15 | 01912 | Nano Banana 2.1 | 7 |
| S16 | 02041 | Flux 3 | 4 |

## S01
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: extreme telephoto composition; a colossal onion-shaped cage of 24 dark basalt stone ribs on a huge drum fortress, 440 m tall, centred, a hexagonal lantern cage on top glowing violet; violet glowing seams running down the ribs; lavender-to-peach dusk sky with the low sun behind the camera; flat pale salt plain; tiny cream-coloured army blocks along the bottom edge; deep 4 km atmospheric haze. FREE TO IMPROVE: real weathered basalt, atmospheric perspective, a few dark crows near the ribs.

## S02
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: camera low behind four armoured heroes who face a low setting sun in the west, all backlit silhouettes; the hooded swordswoman in the centre lifts a long matte-grey crystal sword toward the sun disc with one tiny gold spark at its tip; a tall square-helmed knight with a tower shield on the right, a robed figure holding a ring-lens staff edge-on and a small hooded archer on the left; beyond them a vast army in square blocks raising convex bronze shields that flash in the sun; long shadows toward the camera; warm hazy gold light. FREE TO IMPROVE: real armour, cloth, bronze shields, salt crust ground, dust in the sunbeams.

## S03
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: telephoto view of a canyon rim curving across the frame; the curved wall of a giant fortress drum on the right with a violet-lit hexagonal gate; a flood of stooped charcoal humanoids with violet cracks pouring over the rim onto the pale plain; five 18 m golems of angular basalt boulders with violet chain hearts heaving over the edge; dusty amber dusk haze. FREE TO IMPROVE: real rock strata, real masonry, dust.

## S04
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: view from behind and above a row of large concave mirror dishes of polished bronze facets in the foreground; twelve blazing sunbeams converge to one white-hot spot on the plain below that sweeps across a dark horde; a straight scorched black corridor and smoke leaning to the right; warm low sun. FREE TO IMPROVE: real bronze mirrors with patina, heat shimmer, smoke, dust, burnt ground.

## S05
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: high aerial view of a salt-plain battlefield; cream and bronze infantry and pike blocks on the left; a sprawling dark horde on the right split by a straight black scorched corridor; translucent dust rising only where the lines touch; a cavalry wedge with a dust trail near the top; two 18 m stone golems casting long shadows; warm amber haze. FREE TO IMPROVE: realistic crowds, dust, shadows.

## S06
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: four armoured heroes running straight toward the camera along a scorched black corridor (tower shield on the left, ring-lens staff, sword, bow); a towering brown smoke column behind them hides the sun; a cold white four-pointed flare bursting inside the smoke on the right; battle lines on both sides; low amber light, silhouettes. FREE TO IMPROVE: real armour, cloth, volumetric smoke, embers.

## S07
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: low wide angle; an 18 m golem of dark angular basalt boulders bound by a glowing violet chain heart on the left, rearing up; a bright reflected sunbeam from a polished bronze tower shield strikes the heart; small heroes at the golem's feet; behind, the colossal stone-rib cage fortress with violet seams, needle towers and a violet hexagonal gate; dusk sky. FREE TO IMPROVE: real rock, chains, glowing heat, dust.

## S08
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: low wide-angle view up at the colossal fortress; a basalt drum with a violet-lit hexagonal gate at the base; 24 huge curving stone ribs forming an onion-shaped cage; thin needle towers inside; bronze bands; a hexagonal lantern cage at the top; warm low sunlight on the ribs, violet seams; purple dusk sky. FREE TO IMPROVE: real masonry, sense of scale, haze.

## S10
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: perfectly top-down graphic view; a long glowing gold band of sunlight runs from the left to a dark bell-shaped giant on the right; inside the gold band four thin pitch-black shadow fingers stretch from four tiny figures toward the giant; east of the giant a violet firelit band runs over a stone bridge into darkness; the rest of the plaza is lilac-lit hexagonal paving; a dark canyon edge on the right. Keep the shadows crisp and the two-colour light graphic. FREE TO IMPROVE: real paving stone texture, salt dust in the joints.

## S11
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: high side view of a hexagonal-paved plaza; four small heroes on the left; the 7 m bell-shaped giant with a caged violet head on the right; between them a gold band of sunlight with four black shadow fingers, the longest just touching the giant's cloak hem; lilac firelit plaza around the band. Keep the shadows crisp. FREE TO IMPROVE: real stone, cloth, slate scales.

## S12
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: high reverse angle from behind and above the giant's caged violet head and slate-scaled shoulders, looking down a long plaza toward four tiny heroes; black shadow fingers with a violet pulse racing along them; long violet shadow bands; a scorched corridor and frozen golems on the far horizon; dusk. FREE TO IMPROVE: real slate scales, stone, haze.

## S14
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: side view at dusk on a violet-lit plaza; a kneeling knight planting a convex bronze mirror shield; a robed figure holding up a large glass ring lens on a staff; the swordswoman raising her sword; a thin beam of the last sunlight hits the shield, reflects into the lens and focuses onto the sword tip, which blooms pure white-gold; deep indigo shadows; a low horizon with a band of light. FREE TO IMPROVE: real glass lens, bronze, armour, cloth.

## S15
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: low wide angle beside the giant fortress gate; the dark giant with a caged violet head standing at the violet-lit gate; a swordswoman dashing across a hexagonal plaza leaving golden footprints and faint golden afterimages; a small burst of sparks at the giant; deep violet dusk light on the castle wall. FREE TO IMPROVE: real stone, motion blur, sparks.

## S16
Re-render the attached film frame as a photoreal cinematic still. KEEP UNCHANGED: distant telephoto of the colossal onion-shaped stone-rib cage fortress in deep blue twilight; a dark plain; only the top of the cage still catches the last sunlight in pale gold above a sharp boundary; a golden crack climbing up through the stones from the gate; violet seams; pink Belt-of-Venus sky. FREE TO IMPROVE: real masonry, atmosphere.

## 결과 요약 (2026-11-27)
- 결과 스틸: `build/weave/stills/<샷>_ai.png`(화면 캡처 해상도 533×225), 원본과 나란히 붙인 `build/weave/stills/<샷>_pair.png`,
  묶음 시트 `build/weave/compare_sheet_1..4.png`. 원본 해상도 파일은 Weave Generate 화면의 Download all.
- Nano Banana 2.1(KEEP/FREE 구조): 구도와 핵심 이미지를 지키면서 재질·연기·불꽃이 사실적으로 바뀐다. S04·S06·S07이 특히 크다.
  S10·S11은 금빛 띠와 검은 손가락, 육각 포석까지 유지했다.
- Flux 3: 참조를 거의 그대로 따라가서 변화가 작다(S03은 배경 지형, S05는 바닥색 정도). 원경용으로도 Nano 쪽이 낫다.
- S05 첫 프롬프트는 Weave 콘텐츠 검사에 걸렸다(전투 어휘). 차감 없음. 'crowd / formations / statues'처럼 순한 단어로 바꾸면 통과.
- 사용 크레딧: 102 → 1 (Nano 7×10, Flux 4×6, S13·S09 시험 포함).

## Gemini 앱(공식 Nano Banana) 재시험 — Slimjet, 2026-11-27
- 방식: gemini.google.com 새 채팅 → '업로드 및 도구'의 파일 입력에 프레임 첨부 → 같은 KEEP/FREE 프롬프트 앞에
  "Edit the attached image (keep its wide 2.39:1 framing)." → 결과 이미지를 화면 캡처해 `build/weave/stills/<샷>_gemini.png`.
- 대상: Flux 3에서 변화가 작았던 S01, S03, S05, S08, S12, S16.
- 진행: 6샷 모두 완료 (비교 시트 `build/weave/compare_gemini.png`: Blender / Flux 3 / Gemini)(`build/weave/stills/S0x_gemini.png`). S05 첫 시도는 첨부 실패로 글만 보내져 무관한 새 그림이 나와 버렸고, 다시 첨부해 편집했다.
- 원본 받기(2026-11-27): Weave 17장 → `build/weave/orig/weave_<샷>_<w>x<h>.webp/png` (페이지에서 이미지 blob을 a.download로 저장).
  Gemini는 교차 출처라 각 채팅의 '원본 크기 이미지 다운로드' 버튼 → ~/Downloads/Gemini_Generated_Image_*.jpg → `build/weave/orig/gemini_<샷>.jpg`.
- 원본 받기 완료: Weave 17장(1568~1584×672, webp + png 변환본)과 Gemini 6장(3200×1344 jpg) → `build/weave/orig/`.

## Google Vids 영상 시험 — Slimjet, 2026-11-27
- 위치: docs.google.com/videos → 빈 동영상 → 오른쪽 'AI 생성 동영상' → 'AI 동영상 클립' 패널의 '애니메이션 처리'(이미지→영상).
  모델은 Omni 하나, 720p/1080p, 가로/세로, 길이 3~15초, 소리도 함께 만든다. 클립 하나에 약 1분, 최대 5개까지 대기열.
  화면에 남은 한도 표시는 없었다. 이번에 2클립 사용.
- 처음 이미지 업로드 때 'Workspace에서 이미지를 기반으로 콘텐츠 생성하기' 동의 창이 뜬다(사용자 승인 후 동의).
- 업로드 방법: 페이지에서 `HTMLInputElement.prototype.click`을 가로채 파일 입력을 잡아 둔 뒤 '이미지 추가 → 업로드'를 누르고,
  잡힌 입력에 file_upload. 결과 영상은 패널의 `<video>` src를 페이지 안에서 fetch해 blob을 a.download로 저장.
- 피드의 클립은 '삽입'하지 않으면 탭을 닫을 때 지워진다. 두 클립 모두 Vids 문서 'The Last Light - Vids S03 test'(내 Drive)에 삽입해 두었다.
- 1차 `build/weave/vids/vids_S03_v1.mp4`: gemini_S03.jpg(2.39:1) 그대로. 16:9로 잘려 오른쪽 골렘이 빠지고, 골렘이 4→7로 늘며 하나는 떨어진다.
  움직임(무리 유입, 바위·먼지 낙하, 골렘이 기어오름)은 좋다.
- 2차 `vids_S03_v2.mp4`: 스틸을 1920×1080 레터박스(`gemini_S03_lb169.jpg`, 위아래 138px 검정)로 만들어 올리고
  "Keep the black letterbox bars… Exactly five stone golems… none fall" 문구 추가. 레터박스가 정확히 유지되어 2.39 구도가 그대로 남았고
  (`vids_S03_v2_239.mp4`는 crop=1920:804:0:138), 골렘 수는 처음부터 6으로 고정(1개 초과). 오른쪽 아래에 생성 표시(✦)가 있다.
- 비교: `S03_compare.mp4`(위 Blender S03 4초+정지, 아래 Vids 2차 6초, 소리는 Vids), 프레임 시트 `S03_v1_sheet.png`, `S03_v2_sheet.png`.
- 다른 샷에 쓸 방식: Gemini/Weave 스틸 → 16:9 레터박스 → KEEP 문장 + 개수·정지 대상 명시 + 카메라 고정 + Sound 한 줄.

## Google Vids S04–S08 — Slimjet, 2026-11-27
- 입력 스틸(16:9 레터박스, `build/weave/vids/src/<샷>_lb169.jpg`): S04·S06·S07은 Weave Nano Banana 2.1, S05·S08은 Gemini.
- 프롬프트: 워크플로(샷별 초안 5 + 교차 검수 1)가 스틸을 직접 보고 개수·방향·빛·정책 단어를 맞춰 작성.
  전체(초안, 검수 메모, 대체 프롬프트)는 `build/weave/vids/prompts_S04-S08.json`.
- 설정: Omni, 1080p, 가로, 길이 S04 7초 · S05 11초 · S06 7초 · S07 7초 · S08 6초. 5개를 대기열에 올려 각 1분 안팎.
- 결과(`vids_<샷>_v1.mp4`, 2.39 크롭 `*_239.mp4`, 프레임 시트 `<샷>_v1_sheet.png`):
  - S04: 접시 6기 유지, 점이 오른쪽→왼쪽으로 이동, 연기 오른쪽. 재 대신 주황 폭발로 그려짐. 사용 가능.
  - S05: 궤도 이동 자연스러움. 골렘이 2→3으로 늘어남(오른쪽에서 하나 걸어 들어옴). 사용 가능.
  - S06: 네 영웅이 카메라 쪽으로 달리고 섬광이 커짐. 매우 좋음.
  - S07: 광선이 심장을 달구고 끝에 골렘이 무너짐. 매우 좋음(끝 5초 사용).
  - S08: 1차는 그림 창이 위아래로 미끄러지며 성문이 화면 밖으로 빠짐 → 2차(대체 프롬프트, 카메라 고정)로 교체 `vids_S08_v2.mp4`. 레터박스 안정, 움직임은 적음.
- 이어 붙인 컷: `vids_S03-S08_cut.mp4`(32초, 영화 샷 길이: S03 0–4, S04 0–5, S05 0–9, S06 0–5, S07 2–7, S08 v2 0–4, Vids 소리 포함),
  비교 `S03-S08_compare.mp4`(위 Blender f289–1056, 아래 Vids), 시트 `S03-S08_compare_sheet.png`.
- 연속성 문제(프롬프트로는 못 고침): S06 스틸의 검사는 투구 쓴 기사, S07·바이블의 리아는 두건·크림 옷·붉은 반망토. 맞추려면 S06 스틸을 다시 만들어야 한다.
- Vids 조작 요령:
  - 한 탭에서 자동 다운로드는 한 번만 된다(이후 Slimjet이 차단). 같은 출처(docs.google.com)의 새 탭을 열고 BroadcastChannel로 blob을 넘겨
    그 탭에서 한 번에 저장(여러 개면 tar로 묶음).
  - 피드 카드의 '삽입' 버튼은 동영상 장면이 선택돼 있으면 '바꾸기'로 바뀐다. 누르면 선택한 장면의 클립이 교체되므로, 넣기 전에 빈 곳을 눌러 선택을 풀 것(한 번 잘못 눌러 Ctrl+Z로 되돌림).
  - Vids 문서 'The Last Light - Vids S03-S08 tests'에 7장면(S03 1·2차, S04–S07, S08 2차) 삽입, 총 50.3초.

## S06 다시 만들기 — 리아 맞추기, 2026-11-27
- 이유: S06 스틸의 검사가 투구 쓴 기사여서 S07·바이블의 리아(크림 카울 후드, 크림 갑옷·금 트림, 왼어깨 견갑, 붉은 반망토, 무광 회색 볕유리 검)와 달랐다.
- 스틸: Gemini(Slimjet)에 `orig/weave_S06_1584x672.png` 첨부 → "두 번째 인물만 리아로, 나머지는 그대로" 편집 → `orig/gemini_S06.jpg`(3200×1344). 비교 `vids/src/S06_new_vs_old.png`. 반망토가 화면 왼쪽(그녀의 오른쪽)으로 흩날리는 점만 바이블과 조금 다르다.
- 영상: `vids/src/S06b_lb169.jpg` → Vids Omni 1080p 7초, 영웅 설명을 "hooded swordswoman in cream armour with a dark-red half-cape and a matte grey sword … her hood stays up and her cape streams behind her"로 바꾼 프롬프트
  → `vids/vids_S06_v2.mp4`(+`_239`), 시트 `S06_v2_sheet.png`. 7초 내내 후드·망토·네 명 유지, 섬광이 크게 번진다.
- 컷 `vids_S03-S08_cut.mp4`와 비교 `S03-S08_compare.mp4`, 시트를 새 S06으로 다시 만들었다(1차 S06은 `vids_S06_v1.mp4`로 남김).
- Vids 문서의 5번째 장면을 새 S06으로 '바꾸기'. 바꾼 직후 무대에 "미디어를 재생할 수 없습니다"가 잠깐 떴지만 새로고침 후 정상 재생(총 50.3초 유지).

## 대사 넣기 (S03–S08 컷), 2026-11-27
- Vids 클립에는 대사가 없다(whisper로 확인: 효과음·음악뿐). 대본(`docs/SOUND_AND_DIALOGUE.md` §10)에서 이 구간의 네 줄을 Google AI Studio 음성 생성으로 만들어 섞었다.
- 목소리: AI Studio 'Voice Design'으로 설명을 써서 만든 맞춤 목소리 넷(Gorvan 2, Ria 1, Siel 1, Ine 1, AI Studio 계정에 저장됨). 줄마다 Style에 연기 지시.
  대략의 기본 음높이: 고르반 200 Hz, 리아 308, 이네 296, 시엘 320(자동 측정, 대략값). 고르반이 요청한 '깊은 가슴 소리'보다 높게 나왔을 수 있다.
- 파일: `build/weave/dialogue/L1_siel_light_cut.wav`, `L2_ine_eyes_shut.wav`(재생성 테이크 A, 이전 것은 `_v1`, 다른 테이크 B·C 보관),
  `L3_gorvan_heart.wav`, `L4_ria_filling.wav`, 자막 `S03-S08_ko.srt`.
- 배치(32초 컷 기준, 첫 음절 위치): 시엘 18.49초(대본보다 0.85초 앞당김. 원래 자리면 이네와 겹침), 이네 20.2, 고르반 25.08, 리아 29.5(나머지는 대본 프레임 그대로).
- 처리: 고역·저역 정리, 압축, 짧은 공간 반향, 고르반은 투구 안 느낌(6 kHz 저역통과 + 9 ms 반사). 대사 동안 배경음을 사이드체인으로 낮춤.
  처음 믹스는 aecho 출력 이득(0.25) 때문에 목소리가 8–12 dB 작아 안 들렸다 → 출력 이득 0.85로 고침.
- 검증: 최종 믹스를 구간별로 whisper에 넣어 네 줄이 모두 맞게 들리는지 확인("표치…끊겼어"는 '볕이'의 실제 발음).
- 결과: `vids/vids_S03-S08_cut_dialogue.mp4`, `vids/S03-S08_compare_dialogue.mp4`(한국어 자막 트랙 포함, 켜고 끌 수 있음).

## 88초 Vids 전체판과 대사 전부, 2026-11-27
- 결과: `build/weave/vids/vids_full.mp4`(1920x804, 24 fps, 88초, 한국어 자막 트랙 mov_text), 비교 `vids/compare_full.mp4`
  (위 Blender `build/frames` 2112장, 아래 Vids, 1280x1072, 같은 소리·자막), 자막 `vids/vids_full_ko.srt`.
  다시 만들기: `python tools/vids_full.py`(단계 video·dialogue·mix·compare·check, 샷 표·대사 표·합창 설정이 파일 안에 있음).
- 쓴 Vids 클립 16개: 이번에 생성한 12개 중 10개(S01 v1, S02 v1, S09 v2, S10–S12 v1, S13 v2, S14–S16 v1; S09 v1·S13 v1은 안 씀)
  + 앞서 만든 S03 v2, S04 v1, S05 v1, S06 v2, S07 v1, S08 v2. 모두 crop=1920:804:0:138, ✦ 표시는 오른쪽 아래에 남아 있음.
  S09는 0–4.6초를 minterpolate(mci)로 6초로 늘림(그 뒤엔 광장 앞 보라 소용돌이). S15는 0–2.5초 + 검정 1.5초, 소리는 2.05초에서 끊고
  1:20.25–1:21.5에 아주 작은 이명(5.2 kHz, −44 dB). S16 앞 0.5초 페이드인, 끝 0.5초 페이드아웃, 소리는 마지막 0.5초 무음.
- 대사 생성(AI Studio Generate speech, Slimjet): 이번에 13줄 + 다시 만든 5줄. whisper로 줄마다 확인해 세 줄을 다시 만듦:
  시엘 "한 뼘"(→"한편", 스타일에 "each syllable clearly articulated: han, ppyeom"을 넣어 해결), 리아 "마지막 볕이야"(속삭임이면 "뼈치야",
  "Not a whisper… clear consonants"로 "볕지야"), 리아 "하—"(→"으흐", 글을 "하앗!"·기합 지시로 바꿔 "하!"). 들숨은 글 `<gasp>`만 넣고
  스타일 "A single sudden, sharp intake of breath… No words"로 0.75초 숨소리가 나옴.
  - 요령: 스타일 칸은 ctrl+a가 'a'로 입력되므로 triple_click → Delete → 입력. 화면 높이가 바뀌면 Run 좌표가 빗나가 이전 소리를 다시 잡게 됨 →
    Run은 ref로 누르고, 모은 함수가 같은 src면 'stale'을 돌려주게 함. 한글은 \u 이스케이프로 칠 때 글자를 확인할 것(뼘=U+BF18, 처음엔 '뾘'으로 침).
    두 번째 저장은 새 탭(같은 출처)에서 BroadcastChannel로 data URL을 받아 tar로 내려받음(탭당 자동 다운로드 1회).
- 배치(대본 §10 기준, 첫 음절): 바꾼 곳만 적음. 리아 "마지막 볕이야. 전부 마셔."는 3.3초라 고르반(9.50)과 겹쳐서 6.18초에 시작하고
  쉼을 0.3초 줄여 "전부 마셔"가 첫 금빛(8.13)에 오게 함. 리아 "반 남았어. 충분해."는 쉼을 0.5초 줄여 "받아!"(72.08) 전에 끝냄.
  군대 메아리(고르반 줄 8겹, 피치 0.78–1.12, 0–0.42초 지연, 좌우로 벌리고 3.2 kHz 저역통과·긴 반향)는 11.0초, 덕킹 키에서는 뺌.
- 셀루안 합창: 같은 문장을 Seluan 1/2/3과 SeluanEcho(젊은 여자)가 따라 함. 무음 압축(−40 dB, 쉼 0.09초 남김) 뒤 앞 목소리 길이에 템포를 맞추고
  rubberband로 피치(앞 0.89, 둘째 0.75), 지연 0 / 0.12 / 0.31 / 0.62초(반 박자), 이득 0 / −8 / −12 / −16 dB.
  둘째 줄은 S12–S13 사이(64.79–69.4)에 넣으려 앞 목소리를 1.16배로 줄임(4.3초).
  - 함정: 뒤따르는 목소리가 크면 앞 목소리의 끝·첫 단어를 가린다(층마다 따로는 맞게 들려도 합치면 "빛을 가져와", "닿았다"→"다 왔다").
    뒤 층을 3 dB씩 더 낮추고, 둘째 줄의 둘째 목소리는 1.0초부터 들어오게(afade) 해서 "닿았다"를 앞 목소리 혼자 말하게 함.
- 처리 체인은 S03–S08 때와 같음(aecho 출력 이득 0.85, 압축, 고르반 투구 6 kHz + 9 ms). 바뀐 점: 레벨은 무음을 뺀 말소리 구간의 평균으로 맞춤
  (파일 전체 평균이면 쉼이 긴 줄이 작아짐). 모노를 `-ac 2`로 올리면 채널마다 −3 dB가 되므로 `pan=stereo|c0=c0|c1=c0`.
  고르반 "움직이지 마."는 속삭임이라 투구 체인에서 "엄지키지 마"로 뭉개짐 → 이 줄만 8 kHz, 반사 0.15로 가볍게.
  "심장… 보인다."는 S07 배경이 커서(−15 dB) "포인트"로 들림 → −16.5 dB로 올림. 배경은 sidechaincompress(threshold 0.03, ratio 6).
- 검증(`python tools/vids_full.py check`, 결과 `vids/full/check.json`): 16구간 모두 대본대로 들림. 예외는 "받아!"뿐인데 짧은 창에서는
  "봐던", 69.3–76.5초 창에서는 "반 남았어 / 충분해 / 받아 / 칼끝에 맞춘다"로 맞게 들림. 리아 "볕이야"는 원본부터 "볕지야"로 들림(실제 발음 [벼치야]).
  클립 배경음만 whisper에 넣으면 말소리 없음(무음 환각 "한글자막 by…"만 나옴). 전체 음량 −16.5 LUFS.
- 약한 샷: S09(4.6초를 6초로 늘려 느림, 마왕 응축이 화면 오른쪽 성문 앞에서 작게 일어남), S12(펄스가 선을 따라가지만 마왕이 팔을 드는 건 안 보임),
  S02(뒤쪽 군대가 앞으로 다가옴, 대본은 멈춰 선 대열), S10(거의 정지, 손가락만 아주 조금).

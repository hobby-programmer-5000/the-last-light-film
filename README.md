# 마지막 볕 / The Last Light

해가 능선 뒤로 넘어가기 전, 용사 파티는 오늘의 마지막 햇살을 볕유리 검에 모아 '색을 먹는 등불'의 심지가 된 마왕 셀루안에게 꽂아야 한다.
88초, 16샷, 2.39:1 중세 판타지 단편이다.

판본은 둘이다.

- **Blender v2**: 세계관부터 성·군대·인물·마왕·효과까지 전부 Python 코드로 만들어 Blender 5.3 EEVEE로 렌더한 원본(무음).
- **Google Vids 판**: Blender 프레임을 AI로 다시 그린 스틸을 Google Vids로 움직이고, Google AI Studio 목소리로 대사를 입힌 판(대사·한국어 자막).

![Blender v2, S10 대표 장면](docs/images/hero_blender_S10.jpg)

![Google Vids 판, S14 순백금](docs/images/hero_vids_S14.jpg)

<details open>
<summary>16샷 비교: 각 칸 위가 Blender v2, 아래가 Google Vids 판</summary>

![16샷 Blender 대 Vids](docs/images/compare_16shots.jpg)

</details>

## 영상 받기

영상은 [Release v1.0.0](https://github.com/hobby-programmer-5000/the-last-light-film/releases/tag/v1.0.0)에 있다.

| 파일 | 내용 |
|---|---|
| `the-last-light_blender-v2.mp4` | Blender v2 공유본 (1920×1080 레터박스, 무음, 26 MB) |
| `the-last-light_vids-dialogue.mp4` | Google Vids 판 88초 (1920×804, 대사 + 한국어 자막 트랙, 71 MB) |
| `the-last-light_compare.mp4` | 위 Blender v2, 아래 Vids 판 (1280×1072, Vids 소리·자막, 38 MB) |
| `vids_clips.zip` | Vids 판에 쓴 Vids 원본 클립 16개 (`ai/clips/`에 풀면 `tools/vids_full.py`로 다시 만들 수 있다) |

자막은 mov_text 트랙이라 플레이어에서 켜고 끌 수 있다(같은 내용이 `ai/dialogue/vids_full_ko.srt`에도 있다).

## 만든 과정 (Phase)

2026-11-25부터 11-27까지 Claude Code 대화 세션 세 개에 걸쳐 만들었다(대화가 길어져 두 번 새 세션으로 이어 감).
사람은 방향과 결정, 계정·크레딧 제공, 결과 판단을 맡았고 Claude는 설계·코드·렌더·검수·AI 도구 조작·편집·문서를 맡았다.
역할을 더 자세히 나눈 표는 [CONTRIBUTORS.md](CONTRIBUTORS.md)에 있다.

### Phase 1. 요청과 세계관 설계 (11-25 ~ 11-26)
- 요청(사람): "너가 월드모델이야. 중세 판타지 세계관을 상상해서 영상으로 짜 보자. 오브젝트는 코드로 짜고 블렌더로 다듬자. 주인공은 마왕과 용사 파티의 대치, 규모가 큰 마왕성 주변의 전장."
- 설계 패널(Claude): 관점이 다른 제안 세 개(스펙터클, 드라마, 제작, `docs/proposals/`)를 두 심사가 채점(`docs/verdicts.json`). 합계가 가장 높은 2안 "마지막 볕"에 다른 안의 장치를 옮겨 붙였다.
- 결과: `film/BIBLE.md`. 세계 하일른, 높이 440 m의 벨크라 등롱성, 해가 지기 전 마지막 24분, '그림자가 도화선'이라는 핵심 그림, 16샷 88초 샷 목록, 렌더 계획.

### Phase 2. 공용 뼈대 코드 (11-26)
- `film/clock.py`(765줄): 세계 시계. 해의 고도와 방위, 그림자 길이, 인물 안무, 접촉 프레임(f1512)을 한곳에서 계산하고 `python film/clock.py`로 자가 검사한다.
- `film/shots.py`, `main.py`(샷 하나씩 빌드), `render.py`(EEVEE 설정, 그레이딩, 원경 안개), `cameras.py`, `core.py`.
- `film/CONTRACT.md`: 모듈마다 파일 소유를 나눈 계약. `tools/blend.py`: Blender 실행과 GPU 슬롯 두 개 관리.

### Phase 3. 모듈 제작 (11-26)
- 병렬 작업으로 여섯 모듈을 만들었다: `world.py`(지형·하늘·광장), `castle.py`(등롱성), `armies.py`(두 군대와 골렘), `characters.py`(리아·고르반·시엘·이네), `demonking.py`(셀루안), `fx.py`(광선·섬광·불꽃·균열).
- 영화 코드는 Python 약 2만 줄. 모듈 검사 74개 중 68개 통과(`docs/module_reports.json`). 파티의 기본 인체는 MPFB 2(CC0 생성물).
- 사람은 사용량 한도에 맞춰 일시 중지와 재개 시점을 정했다.

### Phase 4. 검수와 수정 세 바퀴 (11-26 ~ 11-27)
- 16샷 통합 스틸로 1차 검수 → 2차 검수 문제 66개(`docs/review_r2.json`) → 수정 작업 41과제(32 완료, 9 부분, `docs/fix_r2.json`) → 3차 검수.
- 통합 수정의 예: 접촉을 S11 마지막 프레임(전역 1512)으로 옮김, S13 역광 실루엣을 위한 마왕 그림자 가림막, 원경 안개를 AOV 마스크로 교체, 샷별 그레이딩, 성 이음매 NaN 수정.

### Phase 5. 최종 렌더와 움직임 수정 (11-27)
- v1 전체 렌더(2112프레임, GPU 레인 두 개, 2–3시간) 뒤 연속 프레임으로 움직임 검수: 문제 23개(`docs/motion_review.json`).
- 수정 작업 18개 중 16개 완료(`docs/motion_fix.json`), `tools/motion_scan.py`로 S02 크레인, S04 광선 꺼짐, S16 페이드를 확인 → **v2 완성**.
- 사람이 20 MB 이하 공유본을 요청 → 2패스 1650 kbps 사본(17.9 MB).

### Phase 6. 라이선스 결정 (11-27)
- 사람: MIT, 상업적 재사용 허용으로 결정.
- Claude: 코드·문서·렌더 결과를 나눠 검토하고 MPFB 생성물(CC0)과 Blender(GPL, 포함하지 않음)의 관계를 확인해 `LICENSE`와 출처를 적었다.

### Phase 7. AI 스틸 고도화: Figma Weave, Gemini (11-27)
- 사람: 잘 맞는 외부 서비스를 물었고 Figma Weave 크레딧 102와 로그인된 브라우저를 준비했다. 첫 시험에 "변한 게 없잖아", 이어서 "핵심을 만지지 않게 진행해 봐"라는 방향을 줬다.
- Claude: 브라우저를 조작해 S13·S09로 시험한 뒤, 사람의 방향을 **KEEP(바꾸지 말 것) + FREE(재질·공기만 개선)** 프롬프트 구조로 정리해 16샷을 다시 그렸다(Nano Banana 2.1 10장, Flux 3 6장, 크레딧 102 → 1).
- Flux 3에서 변화가 작았던 6샷은 Slimjet의 Gemini 앱(공식 Nano Banana)으로 다시 그렸다. 원본 해상도는 `ai/stills/`.

### Phase 8. Google Vids 영상과 첫 대사 (11-27)
- 사람: Google Vids 한도를 쓰자고 제안했고, 처음 이미지를 올릴 때 뜬 Workspace 생성 동의를 승인했다. "Next 5 shots", "Remake S06", 그리고 "음성이 없네? 대사 말이야"로 다음 일을 정했다.
- Claude: S03 시험에서 2.39 스틸을 16:9 레터박스로 올려야 구도가 그대로 남는다는 것을 찾고, S04–S08을 만들었다. S06은 리아의 의상 연속성이 어긋나 Gemini로 스틸을 고쳐 다시 만들었다.
- Google AI Studio의 Voice Design으로 고르반·리아·시엘·이네 목소리를 설계해 S06–S08 대사 네 줄을 넣고, 줄마다 whisper로 들리는지 확인했다.

### Phase 9. 나머지 전부: 88초 Vids 판 (11-27)
- 사람: "Do the rest".
- Claude:
  - S14·S15 스틸의 리아를 바이블대로 고치고 남은 10샷의 움직임 프롬프트를 써서 Vids 클립 12개를 만들었다(10개 사용, `ai/prompts/`).
  - 마왕 셀루안의 목소리(Seluan 1–3, 낮은 합창풍)와 메아리(젊은 여자)를 설계하고 남은 대사를 만들었다. whisper에서 잘못 들린 세 줄은 다시 만들었다.
  - 같은 문장을 여러 목소리가 반 박자씩 늦게 따라 하는 셀루안 합창과, "방패, 들어라." 뒤에 군대가 따라 외치는 8겹 메아리를 합성했다.
  - `tools/vids_full.py`로 16샷을 영화 샷 길이대로 잇고(S09는 움직임 보간으로 늘림, S15는 섬광 뒤 무음), 대사 16줄과 군대 메아리를 사이드체인 덕킹으로 섞고, 한국어 자막 트랙과 Blender 대 Vids 비교 영상을 만들었다.
  - 최종 믹스를 대사 구간마다 whisper와 volumedetect로 확인했다(기록은 `docs/AI_UPGRADE_NOTES.md`).

### Phase 10. 정리와 공개 (11-27)
- 사람: 공개 범위를 정했다(다른 영상 모델에 넘긴 프롬프트 팩은 빼고, 공개 저장소, MIT).
- Claude: 세 세션의 기록을 정리하고, 작업 폴더의 개인 경로를 지우고, 이 저장소와 Release를 만들었다.

## 알려진 한계

- Blender v2: S02 칼이 칼집에서 0.36 m만 미끄러진 뒤 옆으로 빠진다. S08 첫 0.5초 망토가 흔들린다. S10 손가락 그림자 끝은 포석 보조 줄무늬로 안정시켰다.
- Vids 판의 약한 샷: S09(4.6초를 6초로 늘려 느리고 마왕 응축이 작게 보임), S12(펄스는 선을 따라가지만 마왕이 팔을 드는 모습이 없음), S02(뒤쪽 군대가 앞으로 다가옴, 대본은 멈춘 대열), S10(거의 정지).
- Vids 클립은 생성할 때마다 인물 수·소품이 조금씩 달라진다. 어긋난 것은 다시 만들거나 쓰는 구간을 잘랐다(자세한 내용은 `docs/AI_UPGRADE_NOTES.md`).

## 저장소 구성

```
film/        영화 코드와 설계: BIBLE.md, CONTRACT.md, clock.py, 모듈 여섯 개, main/shots/render/cameras/core.py
recipes/     MPFB 인체, 천 망토, 군중 지오메트리 노드 예제
tools/       렌더·검수·인코딩 도구, vids_full.py(Vids 판 조립·믹스·비교·검사)
docs/        검수와 수정 기록(json), 설계 제안과 심사, BLENDER_5_3_NOTES.md,
             SOUND_AND_DIALOGUE.md(소리 큐와 대사 대본), AI_UPGRADE_NOTES.md(AI 고도화 기록), images/
ai/          stills/(Weave·Gemini 스틸 원본), vids_inputs/(Vids에 넣은 16:9 스틸), prompts/(Vids 프롬프트),
             dialogue/(AI Studio 대사 원본과 자막)
```

## 다시 만들기

Blender v2에는 Blender 5.3(경로는 `tools/blend.py` 또는 `BLENDER`), 파티 기본 인체용 MPFB 2.0 확장, ffmpeg(`FFMPEG`)가 필요하다.

```
python film/clock.py                                              # 세계 시계 자가 검사
python tools/blend.py still --shot S13 --frames 1668 --scale 40    # 드래프트 스틸 한 장 -> build/stills/
python tools/review_stills.py --tag check                         # 모든 샷의 검수 스틸
python tools/render_all.py                                        # 전체 프레임, 최종 품질, 이어서 렌더 가능
python tools/blend.py encode                                      # out/film.mp4 (1920x1080 레터박스)
```

Vids 판에는 rubberband가 들어 있는 ffmpeg(예: gyan.dev 빌드)가 필요하다. Release의 `vids_clips.zip`을 `ai/clips/`에 풀고:

```
python tools/vids_full.py video dialogue mix      # out/vids_full.mp4 + ai/dialogue/vids_full_ko.srt
python tools/vids_full.py compare                 # out/compare_full.mp4 (Blender 프레임 build/frames/ 필요)
python tools/vids_full.py check                   # 대사 구간 whisper 확인 (WHISPER_CLI, WHISPER_MODEL 설정)
```

Vids 클립 자체는 Google Vids에서 생성한 것이라 다시 만들면 결과가 달라진다. 저장소에는 입력 스틸과 프롬프트를 남겼다.

## 사용한 도구와 출처

- [Blender](https://www.blender.org/) 5.3 (GPL): 렌더러. 이 저장소에는 Blender 코드가 들어 있지 않다.
- [MPFB 2 / MakeHuman](https://github.com/makehumancommunity/mpfb2): 파티의 기본 인체 메시와 웨이트(생성물은 CC0). MPFB(GPL-3.0)는 빌드할 때 생성기로만 쓰며 코드는 들어 있지 않다.
- AI 도구(사람의 계정으로 로그인한 브라우저에서 Claude가 조작):
  - [Figma Weave](https://weavy.ai/): Nano Banana 2.1, Flux 3 스틸
  - [Gemini 앱](https://gemini.google.com/): Nano Banana 스틸 편집
  - [Google Vids](https://workspace.google.com/products/vids/): Omni 이미지→영상, 클립의 효과음·음악
  - [Google AI Studio](https://aistudio.google.com/): Voice Design과 음성 생성(대사)
  - 생성 표시(✦)와 각 서비스가 넣는 워터마크는 지우지 않았다. AI가 만든 이미지·영상·음성은 저작권이 인정되지 않을 수 있고, 각 서비스의 약관을 따른다.
- [ffmpeg](https://ffmpeg.org/)(rubberband 포함), [whisper.cpp](https://github.com/ggml-org/whisper.cpp)(large-v3-turbo, 대사 확인용): 실행 도구로만 썼다.
- [Claude Code](https://claude.com/claude-code)와 Claude in Chrome.

## 라이선스

[MIT](LICENSE). 코드, 문서, 렌더한 영화와 스틸, 저장소와 Release의 AI 생성물(권리가 있는 범위에서)에 모두 적용한다. 상업적 이용과 재사용을 환영한다.

## 만든 사람

<p>
  <a href="https://github.com/hobby-programmer-5000"><img src="https://github.com/hobby-programmer-5000.png?size=64" width="32" height="32" alt="hobby-programmer-5000"></a>
  <a href="https://github.com/hobby-programmer-5000"><code>@hobby-programmer-5000</code></a>: 기획, 연출 방향, 결정, 계정·크레딧, 결과 판단
  <br>
  <a href="https://github.com/claude"><img src="https://github.com/claude.png?size=64" width="32" height="32" alt="claude"></a>
  <a href="https://github.com/claude"><code>@claude</code></a> (Claude Opus 5.5, Claude Code): 설계, 코드, 렌더, 검수, AI 도구 조작, 편집, 문서
</p>

자세한 역할 분담은 [CONTRIBUTORS.md](CONTRIBUTORS.md).

## 관련 저장소

- [the-last-light-cinema](https://github.com/hobby-programmer-5000/the-last-light-cinema): 같은 영화의 다른 리마스터.

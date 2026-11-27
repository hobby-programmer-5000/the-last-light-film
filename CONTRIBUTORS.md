# Contributors — 마지막 볕 / The Last Light

<table>
  <thead>
    <tr><th>기여자</th><th>역할</th><th>맡은 일</th></tr>
  </thead>
  <tbody>
    <tr>
      <td align="center">
        <a href="https://github.com/hobby-programmer-5000"><img src="https://github.com/hobby-programmer-5000.png?size=96" width="64" height="64" alt="hobby-programmer-5000"><br><code>@hobby-programmer-5000</code></a>
      </td>
      <td><strong>기획 · 연출 방향 · 결정</strong></td>
      <td>
        <ul>
          <li>작품의 출발점: "월드모델"로서 중세 판타지 세계를 상상하고, 오브젝트는 코드로 짜서 Blender로 다듬고, 마왕과 용사 파티가 거대한 마왕성 앞 전장에서 대치하는 영상을 만들자는 요청</li>
          <li>진행 결정: 사용량 한도에 맞춘 일시 중지와 재개, 20 MB 이하 공유본 요청</li>
          <li>라이선스 결정: MIT, 상업적 재사용 허용</li>
          <li>외부 도구 준비: Figma Weave 크레딧, Google 계정으로 로그인한 브라우저, Google Vids 사용 한도. 이미지 생성 동의 같은 약관 창은 직접 승인</li>
          <li>창작 방향: 첫 AI 스틸에 "변한 게 없다", 이어서 "핵심을 만지지 않게"(KEEP/FREE 프롬프트 구조의 출발점), "Next 5 shots", "Remake S06", "대사가 없다"(대사 작업의 출발점), "Do the rest"</li>
          <li>결과 판단과 공개 결정: 공개 범위(다른 영상 모델에 넘긴 프롬프트 팩 제외), 공개 저장소</li>
        </ul>
      </td>
    </tr>
    <tr>
      <td align="center">
        <a href="https://github.com/claude"><img src="https://github.com/claude.png?size=96" width="64" height="64" alt="claude"><br><code>@claude</code></a><br><sub>Claude Opus 5.5 · Claude Code</sub>
      </td>
      <td><strong>설계 · 코드 · 렌더 · 검수 · AI 도구 조작 · 편집 · 문서</strong></td>
      <td>
        <ul>
          <li>세계관과 영화 설계: 설계 패널(제안 3개, 심사 2명)을 돌려 <code>film/BIBLE.md</code> 작성</li>
          <li>코드: 세계 시계 <code>film/clock.py</code>와 공용 뼈대, 모듈 계약 <code>film/CONTRACT.md</code>, 여섯 모듈(병렬 하위 에이전트로 만들고 직접 통합), <code>tools/</code></li>
          <li>렌더와 검수: Blender 5.3 EEVEE 렌더, 스틸 검수 세 바퀴, 움직임 검수와 수정, v1·v2 인코딩</li>
          <li>AI 고도화: 사람이 준비한 브라우저에서 Figma Weave, Gemini 앱, Google Vids, Google AI Studio를 조작. KEEP/FREE 프롬프트, 샷별 움직임 프롬프트, 목소리 설계(셀루안 합창 포함)</li>
          <li>편집과 소리: 88초 Vids 판 조립, 대사 처리·합창·군대 메아리 합성, 사이드체인 믹스, 한국어 자막, Blender 대 Vids 비교, whisper·volumedetect 검증 (<code>tools/vids_full.py</code>)</li>
          <li>문서와 공개: README, 검수·수정 기록, <code>docs/AI_UPGRADE_NOTES.md</code>, 개인 정보 정리, 저장소와 Release</li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

## Phase별 역할

| Phase | 사람 (@hobby-programmer-5000) | Claude (@claude) |
|---|---|---|
| 1. 요청과 세계관 설계 | 주제와 방식 요청 | 제안 3개와 심사, `film/BIBLE.md` |
| 2. 공용 뼈대 코드 | — | `clock.py`, `shots/main/render/cameras/core.py`, `CONTRACT.md`, `tools/blend.py` |
| 3. 모듈 제작 | 일시 중지·재개 시점 결정 | 여섯 모듈 병렬 제작과 통합, 검사 68/74 |
| 4. 검수와 수정 세 바퀴 | — | 검수 스틸, 문제 66개, 수정 41과제, 통합 수정 |
| 5. 최종 렌더와 움직임 수정 | 20 MB 공유본 요청 | v1 렌더, 움직임 검수 23개와 수정, v2 |
| 6. 라이선스 결정 | MIT와 상업적 재사용 결정 | 부분별 검토, `LICENSE`와 출처 |
| 7. AI 스틸 고도화 | 서비스·크레딧 준비, "핵심을 만지지 않게" | Weave·Gemini 조작, KEEP/FREE 프롬프트, 16샷 스틸 |
| 8. Vids 영상과 첫 대사 | Vids 제안, 동의 승인, S06 다시, 대사 요청 | S03–S08 클립, 레터박스 방법, 목소리 설계, 대사 네 줄 |
| 9. 88초 Vids 판 | "Do the rest" | 클립 12개, 셀루안 합창, 대사, 조립·믹스·자막·비교·검증 |
| 10. 정리와 공개 | 공개 범위 결정 | 기록 정리, 개인 경로 제거, 저장소·Release |

## 기록 방식

커밋은 `@hobby-programmer-5000` 이름으로 올리고, 모든 커밋에 `Co-Authored-By: Claude` 줄을 붙였다. 그래서 GitHub의 Contributors에 두 계정이 함께 나온다.
Claude가 병렬로 돌린 하위 에이전트들(모듈 제작, 검수, 프롬프트 초안)도 Claude Code 안에서 실행된 Claude이므로 따로 적지 않았다.

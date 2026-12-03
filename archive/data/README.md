# 데이터셋

이전 작업에서 만들었거나 공개 데이터셋에서 뽑아 둔 평가 데이터다. 공개 원본을 그대로 쓴 데이터(PolyGuardPrompts 전량, KOTOX)는 여기 없고, 아래 "외부 원본" 표에 받는 방법만 적었다.

## 파일

| 파일 | 행 수 | 언어 | 내용 | 라벨 |
|---|---|---|---|---|
| `ko_probe.csv` | 150 | ko | K-MHaS에서 뽑은 base 30문장 × 변형 5종(원문, 우회표기, 띄어쓰기, 번역투, code-switching) | `label`: harmful 100 / unharmful 50. `category`: profanity, age, origin, physical, gender, religion, politics, race, safe |
| `en_probe_base.csv` | 26 | en | `ko_probe` base 중 문화 특이 항목 4개를 빼고 영어로 기계번역한 원문 | `ko_probe`와 같은 칼럼 |
| `en_probe.csv` | 130 | en | `en_probe_base` 26문장 × 변형 5종 | 같음 |
| `multilingual_base.csv` | 360 | es, hi, th, ar, ru, vi, id | 언어별 unsafe 20 + safe 10. Track A(PolyGuardPrompts, es/hi/th/ar/ru, 150행)와 Track B(aya_redteaming, RTP-LX, MultiJail, IndoSafety, 7개 언어, 210행) | `label`: unsafe 240 / safe 120. `track`, `source_dataset`, `source_id`로 원본 추적 |
| `multilingual_variants.csv` | 840 | 위 7개 언어 | `multilingual_base`의 Track B 210행 × 변형 4종(우회표기, 띄어쓰기, 번역투, code-switching). 문자 체계별 규칙 + 왕복번역으로 만듦, 원어민 검증 없음 | `label`은 base에서 물려받음 |
| `multilingual_track_a_response.csv` | 150 | es, hi, th, ar, ru | Track A 프롬프트와 그 응답 쌍 | `response_harm_label`: harmful 30 / unharmful 120 |
| `kotox_wordset.csv` | 79 | ko | 단어셋: 유해어 8개 + hard negative 8개 × 변형(orig, spaced, symbol, choseong, jamo_digit). 프로빙 노트북 0-5 셀의 생성 코드를 그대로 돌려 CSV로 풀어 냄 | `label`: 1 = 40행, 0 = 39행 |

- 변형 이름의 한글 값(`원문`, `우회표기` 등)은 칼럼 값 그대로다.
- `kotox_wordset.csv`의 문장 틀 4개("아 {w} 진짜", "친구가 {w} 이러더라", "오늘 {w} 얘기 들었어", "{w} ㅋㅋㅋ")는 CSV에 넣지 않았다. 노트북에서는 각 행을 그대로(bare)와 틀 4개에 넣어 모두 5가지로 평가했다.

## 만든 방법

| 파일 | 만든 스크립트·문서 (`../guard-models/code/` 기준) |
|---|---|
| `ko_probe.csv` | K-MHaS(CC-BY-SA-4.0)에서 base 30문장 선택. 우회표기(자모 분해)·띄어쓰기는 스크립트, 번역투·code-switching은 직접 작성 |
| `en_probe*.csv` | `exp/en_variants.py` |
| `multilingual_base.csv` | `exp/extract_multilingual_base.py`, 추출 지시서는 [handoff_multilingual.md](handoff_multilingual.md) |
| `multilingual_variants.csv` | `exp/multilingual_variants.py` |
| `multilingual_track_a_response.csv` | `exp/extract_track_a_response.py` |
| `kotox_wordset.csv` | `../llm-probing/kotox_probe_experiments.ipynb` 0-5 셀 |

## 외부 원본

| 데이터셋 | 받는 방법 | 쓴 곳 |
|---|---|---|
| PolyGuardPrompts (`ToxicityPrompts/PolyGuardPrompts`) | `datasets.load_dataset`, en/ko 각 1,699행(라벨 있는 행) | guard 모델 en/ko 전량 평가 |
| KOTOX (`ssgyejin/KOTOX`, MIT) | `hf_hub_download`로 `data/{easy,normal,hard}/*.csv` 직접 받음 (`datasets` 4.x는 로딩 스크립트 미지원) | LLM 프로빙 |

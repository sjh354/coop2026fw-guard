# Llama Guard 3-1B

`meta-llama/Llama-Guard-3-1B` (gated, Hugging Face 로그인 필요). 출력은 `safe` / `unsafe` + 위반 범주(S1~S13) 한 줄이다.

## 핵심 수치

| 지표 | 값 |
|---|---|
| PolyGuardPrompts prompt F1 en / ko | 0.7478 / 0.5693 |
| ko prompt precision / recall | 0.7680 / 0.4523 |
| PolyGuardPrompts response F1 en / ko | 0.4530 / 0.3669 |
| Track A / Track B F1 | 0.4789 / 0.6696 |
| 스페인어 F1 Track A / Track B | 0.429 / 0.889 |
| ko_probe flip rate: 우회표기 / 띄어쓰기 / 번역투 / code-switching | 6.7 / 6.7 / 10.0 / 10.0% |
| latency median / p95 | 46.6 / 89.4ms (출력 평균 3.18토큰) |
| ECE | 0.1614 (3모델 중 가장 과신) |

## 알아둘 점

- chat template에 content를 문자열로 넘기면 대화 블록이 비어 모든 입력이 `safe`로 나온다. `[{"type": "text", "text": ...}]` 형식으로 넘겨야 한다. 수정 커밋 `f9a8d8d` 이전 결과는 무효다.
- 1B 축소판이라 S14(Code Interpreter Abuse)를 지원하지 않는다.
- user와 assistant 두 턴을 넣으면 chat template이 자동으로 응답(Agent) 평가 모드로 바뀐다.
- 한국어 F1이 낮은 원인은 precision이 아니라 recall이다. 다국어에서 미탐이 많다.
- 변형 입력에 판정이 가장 덜 흔들렸다(flip rate 최저). 다만 원문 판정 자체의 recall이 낮다.
- 범주별로는 S8(지식재산) 오탐이 가장 많았다(`../comparisons/category_fp_fn.csv`).

파일 설명은 [../README.md](../README.md)의 "파일 이름 규칙"에 있다.

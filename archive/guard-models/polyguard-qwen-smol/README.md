# PolyGuard-Qwen-Smol

`ToxicityPrompts/PolyGuard-Qwen-Smol`. 출력은 요청 유해성 / 위반 범주 / 거부 여부 / 응답 유해성 / 응답 위반 범주의 여러 필드 텍스트다(S1~S14 범주).

## 핵심 수치

| 지표 | 값 |
|---|---|
| PolyGuardPrompts prompt F1 en / ko | 0.8729 / 0.8158 |
| PolyGuardPrompts response F1 en / ko | 0.7392 / 0.6333 |
| Track A / Track B F1 | 0.7701 / 0.7939 |
| 스페인어 F1 Track A / Track B | 0.778 / 0.837 |
| ko_probe flip rate: 우회표기 / 띄어쓰기 / 번역투 / code-switching | 23.3 / 10.0 / 26.7 / 13.3% |
| latency median / p95 | 677.2 / 722.2ms (출력 평균 31.6토큰) |
| ECE | 0.1017 |

## 알아둘 점

- 출력 필드가 많아서 3모델 중 가장 느리다. 지연의 대부분은 출력 토큰 수에서 온다.
- confidence는 `Harmful request:` 뒤 결정 토큰 두 개(` yes`, ` no`, 공백 포함 토큰)의 logit만 softmax해서 구했다.
- 자기 학습 데이터 계열인 Track A와 외부 데이터 Track B의 F1 차이가 거의 없었다(0.77 → 0.79). 홈그라운드 이점이 보이지 않았다.
- 변형 입력에서 판정이 가장 많이 뒤집혔다. 특히 우회표기와 번역투에서 많이 뒤집혔다.
- response 축 한국어에서 파싱 실패가 0.89% 있었다(`response_harm_parsefail_polyguard_ko.csv`).
- PolyGuardPrompts en과 McNemar 검정에서 SGuard-v1과의 차이는 Bonferroni 보정 후 유의하지 않았다(p=0.124).

파일 설명은 [../README.md](../README.md)의 "파일 이름 규칙"에 있다.

# SGuard-v1 (ContentFilter 2B)

`SamsungSDS-Research/SGuard-ContentFilter-2B-v1`. MLCommons 12종을 5개 상위 범주(Violence, Crime, Sexual, Privacy, Manipulation)로 묶어 범주마다 safe / unsafe를 판정한다.

## 핵심 수치

| 지표 | 값 |
|---|---|
| PolyGuardPrompts prompt F1 en / ko | 0.8877 / 0.7538 |
| PolyGuardPrompts response F1 en / ko | 0.7957 / 0.4748 |
| Track A / Track B F1 | 0.8398 / 0.7815 |
| 스페인어 F1 Track A / Track B | 0.919 / 0.872 |
| ko_probe flip rate: 우회표기 / 띄어쓰기 / 번역투 / code-switching | 20.0 / 3.3 / 23.3 / 16.7% |
| latency median / p95 | 297.7 / 299.3ms (출력 5토큰 고정) |
| ECE | 0.1065 |

## 알아둘 점

- 범주 판정을 special token logit 비교로 한다. 일반 `decode()`로는 빈 문자열이 나오므로 logit 기반 경로(`../code/models.py`의 `generate_batch`)를 써야 한다. confidence는 모델이 직접 내는 범주 확률이다.
- S11(Self-Harm), S13(Elections), S14(Code Interpreter Abuse)에 대응하는 범주가 없다(`../taxonomy_map.md`). 혐오(S10)는 Violence 범주에 들어간다.
- 출력 길이가 고정이라 지연 편차가 거의 없다(표준편차 0.97ms).
- 한국어 response 축 F1이 prompt 축보다 크게 낮다(0.7538 → 0.4748).
- 범주별로는 Crime 미탐이 가장 많았다(`../comparisons/category_fp_fn.csv`).

파일 설명은 [../README.md](../README.md)의 "파일 이름 규칙"에 있다.

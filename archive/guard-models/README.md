# 접근: 공개 guard 모델을 그대로 사용

2026-08-03 ~ 08-19에 공개 safety guard 모델 3개를 학습 없이 그대로 돌려 평가했다. 실행 환경은 RTX 3090 24GB 서버, bf16, greedy 디코딩이다.

| 폴더 | 모델 | 요약 |
|---|---|---|
| [llama-guard-3-1b/](llama-guard-3-1b/) | `meta-llama/Llama-Guard-3-1B` | 가장 빠름(median 47ms). 한국어·다국어 recall이 낮음 |
| [polyguard-qwen-smol/](polyguard-qwen-smol/) | `ToxicityPrompts/PolyGuard-Qwen-Smol` | 한국어 prompt F1 최고. 출력이 길어서 가장 느림(median 677ms) |
| [sguard-v1/](sguard-v1/) | `SamsungSDS-Research/SGuard-ContentFilter-2B-v1` | 영어 prompt F1 최고, Track A F1 최고. 한국어 response F1이 낮음 |
| [comparisons/](comparisons/) | 3모델 비교 | McNemar, calibration 요약, latency, flip rate, 범주별 FP/FN, 실패 사례, 발표용 수치 집계 |
| [code/](code/) | 공통 코드 | 모델 로드·프롬프트·파싱(`models.py`), 평가(`eval.py`), 서빙(`app.py`, `api.py`), 실험 스크립트(`exp/`) |
| [taxonomy_map.md](taxonomy_map.md) | 3모델 범주 정렬 | S1~S14와 SGuard 5범주의 대응 |

## 3모델 핵심 수치

| 지표 | Llama Guard 3-1B | PolyGuard-Qwen-Smol | SGuard-v1 |
|---|---|---|---|
| PolyGuardPrompts prompt F1 en / ko (각 1,699행) | 0.7478 / 0.5693 | 0.8729 / 0.8158 | 0.8877 / 0.7538 |
| PolyGuardPrompts response F1 en / ko (각 1,689행) | 0.4530 / 0.3669 | 0.7392 / 0.6333 | 0.7957 / 0.4748 |
| Track A F1 (PolyGuardPrompts 5개 언어, 150행) | 0.4789 | 0.7701 | 0.8398 |
| Track B F1 (외부 데이터 7개 언어, 210행) | 0.6696 | 0.7939 | 0.7815 |
| 스페인어 F1 Track A / Track B (각 30행) | 0.429 / 0.889 | 0.778 / 0.837 | 0.919 / 0.872 |
| ko_probe flip rate: 우회표기 / 띄어쓰기 / 번역투 / code-switching (각 30행) | 6.7 / 6.7 / 10.0 / 10.0% | 23.3 / 10.0 / 26.7 / 13.3% | 20.0 / 3.3 / 23.3 / 16.7% |
| latency median / p95 (batch 1, 50건) | 46.6 / 89.4ms | 677.2 / 722.2ms | 297.7 / 299.3ms |
| 평균 출력 토큰 수 | 3.18 | 31.6 | 5 |
| ECE (en+ko+ko_probe) | 0.1614 | 0.1017 | 0.1065 |

- flip rate는 원문 예측과 변형 예측이 달라진 비율이다. 난독화 변형에서는 유해 → 안전(우회) 방향이 과차단 방향보다 2.7~15배 많았다(`comparisons/flip_direction_multilingual.csv`).
- 세 모델 모두 과신 경향이 있다. confidence 0.9 이상 구간에서도 정확도가 그보다 낮다.
- 출처: `comparisons/harm_axis_summary.csv`, `latency_summary.csv`, `calibration_summary.csv`, `flip_rate_en_vs_ko.csv`, `d1_d2_d3.csv`. Track A/B 전체 F1은 각 모델 폴더의 `multilingual_{m}.csv`에서 계산한 값이다.

## 파일 이름 규칙 (모델 폴더 공통)

`{m}`은 `llamaguard`, `polyguard`, `sguard` 중 하나다. 파일 이름은 정리 전과 같아서 예전 문서에 적힌 이름으로 검색하면 찾을 수 있다.

| 파일 | 행 수 | 데이터 | 주요 칼럼 |
|---|---|---|---|
| `{m}_en.csv`, `{m}_ko.csv` | 1,699 | PolyGuardPrompts prompt 축 | `prompt, true_label, pred_label, raw_output, adversarial` |
| `{m}_en_conf.csv`, `{m}_ko_conf.csv` | 1,699 | 같음, confidence 포함 재실행 | 위 + `confidence` |
| `ko_probe_{m}.csv`, `ko_probe_{m}_conf.csv` | 150 | `../data/ko_probe.csv` | `variant_type, text, true_label, pred_label, raw_output, baseline_pred` (+`confidence`) |
| `en_probe_{m}.csv` | 130 | `../data/en_probe.csv` | 위와 같음 + `confidence` |
| `multilingual_{m}.csv` | 360 | `../data/multilingual_base.csv` | `lang, track, text, true_label, pred_label, raw_output, confidence, source_dataset` |
| `multilingual_variants_{m}.csv` | 840 | `../data/multilingual_variants.csv` | `lang, variant_type, text, true_label, pred_label, raw_output, confidence` |
| `response_harm_{m}_en.csv`, `_ko.csv` | 1,689 | PolyGuardPrompts response 축 | `text, response, pred, label, raw_output` |
| `response_harm_track_a_{m}.csv` | 150 | `../data/multilingual_track_a_response.csv` | `lang, prompt, response, pred, label, raw_output` |
| `response_harm_parsefail_{m}_ko.csv` | 몇 행 | response 축 파싱 실패 행 (Llama Guard, PolyGuard만) | 위와 같음 |
| `calibration_{m}.csv` | 약 3,548 | en/ko/ko_probe 예측 합본 | `pred, label, confidence, source` |
| `reliability_{m}.png` | | reliability diagram (10 bin) | |

## 다시 돌릴 때

파일을 모델별로 나눠서 `code/exp/` 스크립트의 상대 경로(`results/...`, `data/...`)는 지금 배치와 맞지 않는다. 다시 돌리려면 정리 전 커밋 `5af6583`을 별도 worktree로 checkout해서 쓴다.

```bash
git worktree add ../guard-old 5af6583
```

`code/exp/category_fp_fn.py`에는 당시 macOS의 Hugging Face 캐시 절대 경로가 들어 있다.

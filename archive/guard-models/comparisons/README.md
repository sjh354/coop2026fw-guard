# 3모델 비교 결과

문서 안에 적힌 경로(`results/...`, `results/final/...`, `data/...`)는 정리 전 배치 기준이다. 파일 이름은 그대로이므로 [../README.md](../README.md)와 [../../README.md](../../README.md)의 찾기 표로 위치를 확인한다.

| 알고 싶은 것 | 파일 |
|---|---|
| 발표용 수치 전체(D1~D14, 출처 경로 포함) | `results_summary.md`, 브라우저용 `results_summary.html` |
| 언어·모델별 F1/precision/recall 원표 | `d1_d2_d3.csv` (D1 Track A, D2 Track B, D3 P/R 분해) |
| 변형 flip rate 원표 | `d4.csv`, `flip_rate_en_vs_ko.csv`, `flip_rate_multilingual.csv` |
| flip 방향(우회 vs 과차단) | `flip_direction_multilingual.csv` |
| prompt 축 vs response 축 F1 | `harm_axis_summary.csv`(en/ko), `harm_axis_summary_track_a.csv`(5개 언어) |
| 모델 쌍 유의성 검정 | `mcnemar.csv` |
| calibration(ECE) | `calibration_summary.csv`, 모델별 상세는 각 모델 폴더의 `calibration_{m}.csv` |
| confidence 분포와 threshold sweep | `confidence_distribution.csv`, `confidence_threshold_sweep.csv` |
| 지연 | `latency_summary.csv`, 건별 측정 `latency_raw.csv` |
| 범주별 FP/FN | `category_fp_fn.csv` |
| 실패 사례 | `failure_cases.md`(ko/en), `failure_cases_id.md`(인도네시아어), `failure_cases_multilingual.md`(다국어 12건), `d5_failure_cases.csv`, 후보 전량 `failure_cases_multilingual_candidates.csv` |
| 실행 조건 | 같은 이름의 `.meta.json` (`response_harm*.meta.json`은 모델 폴더의 response_harm 파일용) |

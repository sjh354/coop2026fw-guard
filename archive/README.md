# 보관함 (archive/)

끝났거나 중단한 작업의 결과를 접근 방식 → 모델 단위로 나누고, 데이터는 따로 모았다. 새 작업은 저장소 최상위에서 하고, 이 아래 파일은 고치지 않는다. 다시 쓸 코드·데이터는 새 위치로 복사해서 쓴다.

```
archive/
├── data/            # 데이터셋 7개 (CSV) + 데이터셋 설명
├── guard-models/    # 접근: 공개 guard 모델 그대로 사용 (2026-08)
│   ├── llama-guard-3-1b/
│   ├── polyguard-qwen-smol/
│   ├── sguard-v1/
│   ├── comparisons/   # 3모델 비교 결과
│   └── code/          # 공통 코드와 실험 스크립트
└── llm-probing/     # 접근: LLM 내부 표현 프로빙 (2026-12, Colab, 중단)
```

## 모델로 찾기

| 모델 | 접근 | 위치 | 한 줄 요약 |
|---|---|---|---|
| Llama Guard 3-1B | guard 모델 | [guard-models/llama-guard-3-1b/](guard-models/llama-guard-3-1b/) | 가장 빠름(47ms). ko recall 0.45로 다국어 미탐이 많음 |
| PolyGuard-Qwen-Smol | guard 모델 | [guard-models/polyguard-qwen-smol/](guard-models/polyguard-qwen-smol/) | ko prompt F1 0.82로 최고. 가장 느림(677ms) |
| SGuard-v1 (ContentFilter 2B) | guard 모델 | [guard-models/sguard-v1/](guard-models/sguard-v1/) | en prompt F1 0.89, Track A F1 0.84로 최고. 스페인어 F1 0.87~0.92 |
| Qwen3-1.7B-Base | LLM 프로빙 | [llm-probing/README.md](llm-probing/README.md) 4.1~4.5절 | 최고 층 6/28, hidden 행 recall 0.667 |
| Kanana-2-1.3B-base | LLM 프로빙 | 같은 문서 4.1~4.6절 | 최고 층 17/32. 시키면 ㅆ1발·ㅅㅂ를 "시발"로 복원하지만 입력만 읽은 표현으로는 못 가름 |
| bge-m3 | LLM 프로빙의 embedding 베이스라인 | 같은 문서 4.1~4.5절 | 최고 층 2/24. 글자 겉모양을 맞춰 시발점·병아리를 유해로 잡음 |
| Marco-Nano-Base (MoE) | LLM 프로빙 사전 확인 | 같은 문서 4.6절, 6절 | 한국어 은어를 전혀 못 풀어 탈락 |

## 데이터로 찾기

| 데이터셋 | 위치 | 이 데이터로 낸 결과 |
|---|---|---|
| `ko_probe.csv` (ko 150행, 변형 5종) | [data/](data/README.md) | 각 모델 폴더 `ko_probe_{m}*.csv`, flip rate |
| `en_probe.csv`, `en_probe_base.csv` (en 130/26행) | data/ | 각 모델 폴더 `en_probe_{m}.csv`, `comparisons/flip_rate_en_vs_ko.csv` |
| `multilingual_base.csv` (7개 언어 360행) | data/ | 각 모델 폴더 `multilingual_{m}.csv`, `comparisons/d1_d2_d3.csv` |
| `multilingual_variants.csv` (7개 언어 840행) | data/ | 각 모델 폴더 `multilingual_variants_{m}.csv`, `comparisons/flip_*_multilingual.csv` |
| `multilingual_track_a_response.csv` (5개 언어 150행) | data/ | 각 모델 폴더 `response_harm_track_a_{m}.csv` |
| `kotox_wordset.csv` (ko 단어셋 79행) | data/ | `llm-probing/README.md` 4.4~4.5절 표 |
| PolyGuardPrompts en/ko (외부, 각 1,699행) | 받는 방법은 data/README.md | 각 모델 폴더 `{m}_en*.csv`, `{m}_ko*.csv`, `response_harm_{m}_*.csv` |
| KOTOX (외부) | 받는 방법은 data/README.md | `llm-probing/README.md` 4.1~4.3절 표 |

## 주제로 찾기

| 알고 싶은 것 | 위치 |
|---|---|
| 3모델 핵심 수치 한 표 | [guard-models/README.md](guard-models/README.md) |
| 비교 결과 파일별 용도 | [guard-models/comparisons/README.md](guard-models/comparisons/README.md) |
| 범주 정렬(S1~S14 vs SGuard 5범주) | [guard-models/taxonomy_map.md](guard-models/taxonomy_map.md) |
| 프로빙 실험 설정·결과·열린 과제·환경 이슈 | [llm-probing/README.md](llm-probing/README.md) (인수인계 원문) |

## 주의

- 옮긴 문서 안의 경로(`results/...`, `data/...`)는 정리 전 배치 기준이다. 파일 이름은 바꾸지 않았으므로 위 표나 `find archive -name <파일명>`으로 찾는다.
- 2026-08 guard 모델 작업을 다시 돌리려면 정리 전 커밋 `5af6583`을 별도 worktree로 checkout해서 쓴다. `presentation-freeze` 태그(`4096476`)도 정리 전 배치다.
- `llm-probing/kotox_probe_experiments.ipynb`는 실행 위치에 `probe_cache/`를 만든다. 보관함 안에서 실행하지 않는다.

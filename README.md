# guard

K-12 학생이 수업 중 온라인 브레인스토밍 활동에서 입력하는 단어~짧은 문장을 실시간으로 걸러 내는 **다국어 유해 텍스트 필터**를 연구한다. 판정 범위는 욕설·비속어, 비하·혐오, 성적·폭력·약물·자해, 괴롭힘·개인정보이고 난독화 변형(ㅆ1발, tlqkf, sh1t 등)을 포함한다.

1단계 목표는 공통 벤치마크(한국어·영어·스페인어 중심)를 만들고, 접근 방법을 계열별(사전·규칙, 전통 ML, 소형 encoder, guard 모델, 외부 API, LLM 판정, 내부 표현 프로빙)로 같은 기준에서 비교해 가장 유망한 계열을 고르는 것이다.

## 진행 상태

- [x] Phase 0: 실험 환경 세팅 (이 PC, lumiteach-237). 두 곳 모두 `guard` 환경(Python 3.12, torch 2.11.0+cu128, transformers 5.25.0)
- [ ] Phase 1: 공통 벤치마크 구축 (라벨 가이드, LLM 생성 + 사용자 표본 검수, dev/test 분할)
- [ ] Phase 2: 계열별 기준선 (계열마다 대표 후보 1~2개)
- [ ] Phase 3: 비교표와 결론

## 빠른 시작

```bash
source ~/miniconda3/etc/profile.d/conda.sh
conda create -n guard python=3.12 -y --override-channels -c conda-forge
conda activate guard
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## 구조

```
guard/
├── README.md
├── CLAUDE.md          # 작업 규칙
├── requirements.txt   # torch 외 의존성 버전 고정 (torch는 cu128 인덱스에서 따로 설치)
└── archive/           # 끝났거나 중단한 작업 보관함 (읽기 전용), 찾기 표는 archive/README.md
    ├── data/          # 이전 작업 데이터셋 7개
    ├── guard-models/  # Llama Guard·PolyGuard·SGuard 모델별 결과, 3모델 비교, 코드
    └── llm-probing/   # 난독화 욕설 LLM 내부 표현 프로빙 (Colab, 중단)
```

벤치마크·결과 폴더는 Phase 1에서 만들고 이 구조에 추가한다.

## 평가 규칙

- 모든 후보는 같은 벤치마크, 같은 지표(AUROC와 여러 threshold에서의 recall·오탐률)로 채점한다.
- threshold, 층, 프롬프트 같은 선택은 `dev` 분할에서만 한다. `test`는 최종 보고에만 쓴다.
- 결과는 언어별, 난독화 유형별, 범주별, hard negative, 입력 길이(단어 / 문장)로 나눠 보고한다. 전체 평균 하나만 보고하지 않는다.
- 벤치마크 행마다 출처(공개 데이터셋 / LLM 생성 / 규칙 변형)와 생성 모델을 기록한다. 생성에 쓴 LLM과 같은 계열의 후보는 비교표에 표시한다.
- 라벨은 단어 기준 엄격 정책을 따른다(욕설·비속어는 공격 대상이 없어도 유해, 교과 용어는 정상). 정책에 없는 경계 사례는 추정해서 라벨을 달지 말고 사용자에게 묻는다.
- 결과 파일은 덮어쓰지 않고 실행마다 구분해 남긴다. 결과마다 실행 조건(모델 id와 revision, dtype, 하드웨어, 벤치마크 버전, git commit, 날짜)을 같은 이름의 `.meta.json`에 기록한다.
- 지연은 측정한 하드웨어와 함께 p50/p95로 적는다.

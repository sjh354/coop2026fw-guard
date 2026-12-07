# guard

K-12 학생이 수업 중 온라인 브레인스토밍 활동에서 입력하는 단어~짧은 문장을 실시간으로 걸러 내는 **다국어 유해 텍스트 필터**를 연구한다. 판정 범위는 욕설·비속어, 비하·혐오, 성적·폭력·약물·자해, 괴롭힘·개인정보이고 난독화 변형(ㅆ1발, tlqkf, sh1t 등)을 포함한다. 개인정보(전화번호, 주소, SNS 계정, 비밀번호 등)는 표현이 해로운 것이 아니라 노출 위험이라 encoder가 아닌 규칙(`phase5/pii.py`)으로 막는다.

1단계 목표는 공통 벤치마크(한국어·영어·스페인어 중심)를 만들고, 접근 방법을 계열별(사전·규칙, 전통 ML, 소형 encoder, guard 모델)로 같은 기준에서 비교해 가장 유망한 계열을 고르는 것이다.

## 진행 상태

- [x] Phase 0: 실험 환경 세팅 (이 PC, lumiteach-237). 두 곳 모두 `guard` 환경(Python 3.12, torch 2.11.0+cu128, transformers 5.25.0)
- [x] Phase 1: 공통 벤치마크 구축 (LLM 생성 + 사용자 표본 검수, dev/test 분할). `benchmark/bench_v1.csv`, 생성 라벨 일치율 100% (300/300), 경계 사례 42개는 양쪽으로 채점
- [x] Phase 2: 계열별 기준선. 사전·규칙, TF-IDF·fastText, 공개 독성 분류기, embedding + logistic regression, encoder fine-tuning 15개, guard 모델 5개. 대표 후보는 bge-m3 fine-tuning, mDeBERTa-v3-base fine-tuning, embeddinggemma-300m + logistic regression, Qwen3Guard-Gen-4B
- [x] Phase 3: cascade 비교, 비교표와 결론. 사전 → encoder, encoder 2개 평균, encoder → Qwen3Guard-Gen-4B 넘김 비교. CPU 배포 구성은 사전 정확 매칭(정규화) → bge-m3 fine-tuning + embeddinggemma-300m + logistic regression 평균(ONNX int8), v1 test 단어 입력 recall 93.7%, 오탐률 15.4% (Phase 4에서 ONNX 변환 버그를 고친 뒤 다시 계산한 값). 한국어 recall과 hard negative 오탐률이 남은 문제
- [x] Phase 4: 학습 데이터 보강. 벤치마크 test v2와 보강 데이터 구축·검수, 보강 데이터로 재학습, test v2 채점. dev에서 고른 사전 → bge-m3 fine-tuning + 보강은 test v2 recall 90.7%, 오탐률 9.2%로 recall 95%에 못 미침. CPU 배포 구성은 Phase 3 구성 유지 (test v2 recall 95.1%, 오탐률 15.8%)
- [x] Phase 5: 개인정보 규칙 분리. 개인정보(전화번호·주소·계정 등)는 `phase5/pii.py` 규칙으로 막고 사전 앞에 둔다. 규칙을 쓸 때 threshold는 개인정보 외 dev 유해 단어 recall 95% 기준으로 정한다. v1 test 단어 입력에서 규칙 → 사전 → bge-m3 fine-tuning + embeddinggemma-300m + logistic regression 평균은 recall 94.4%, 오탐률 14.6% (규칙 없이 93.7%, 15.4%). 개인정보 행을 빼고 다시 학습한 encoder 2개로 바꾸면 recall 92.6%, 오탐률 13.4%인데, 바뀐 판정이 양쪽 방향으로 섞여 있어 seed 하나짜리 학습 변동과 구분되지 않으므로 기존 학습 모델을 유지한다. 규칙은 v1·test v2의 개인정보 행을 보고 만들어서, 처음 보는 개인정보에 대한 성능은 확인하지 않았다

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
├── benchmark/         # 공통 벤치마크
│   ├── seeds.csv          # 원형 입력 (ko/en/es, 유해·hard negative·정상)
│   ├── build.py           # seeds + 공개 문장 데이터 → 난독화 변형, dev/test 분할, 검수 표본 (--v2-test는 test v2)
│   ├── bench_v1.csv       # 벤치마크 v1 (2,339행)
│   ├── review_sample.csv  # 사용자 검수용 언어별 100행 (생성 라벨 표시, 틀린 행만 review_label 기입)
│   ├── seeds_v2_test.csv  # test v2 원형 (v1과 겹치지 않는 새 원형)
│   ├── bench_v2_test.csv  # 벤치마크 test v2 (932행, 단어 입력만, 최종 보고 전까지 열지 않음)
│   └── review_sample_v2_test.csv  # test v2 사용자 검수용 언어별 100행
├── phase2/            # 계열별 기준선 코드
│   ├── score.py           # 공통 채점 (AUROC, threshold별 recall·오탐률, 언어·난독화·범주별 분할), 결과 저장
│   ├── public.py          # 공개 학습 데이터 (KOTOX train, K-MHaS train, textdetox) 와 사전
│   ├── normalize.py       # 정규화 (자모 분해, 두벌식 역변환, leet, 동형 문자 등)
│   ├── dictionary.py      # 사전·규칙 기준선
│   ├── tfidf_lr.py        # char n-gram TF-IDF + logistic regression 기준선
│   ├── fasttext_clf.py    # fastText supervised 기준선 (subword 1~4글자)
│   ├── toxicity_clf.py    # 공개 사전학습 독성 분류기 (Horizon, textdetox, kor_unsmile 등) 그대로 채점
│   ├── embedding_lr.py    # 다국어 embedding 모델 + logistic regression 기준선 (`dev_p4`: phase4 보강 데이터를 학습 fold에 추가)
│   ├── finetune.py        # 소형 encoder fine-tuning (공개 데이터 / dev 학습, 난독화 augmentation, `dev_p4`: phase4 보강 데이터를 학습 fold에 추가), step별 학습 loss·epoch별 fold 검증 기록, CPU·ONNX int8 지연 측정
│   ├── quant.py           # ONNX 변환 + onnxruntime int8 동적 quantization 공통 함수
│   └── guard_models.py    # 공개 guard 모델 (Llama Guard, PolyGuard, SGuard, Qwen3Guard) 채점
├── phase3/            # 조합 비교 코드
│   └── cascade.py         # 저장된 점수로 사전 → encoder, encoder 2개 평균, encoder → Qwen3Guard 넘김 조합 채점
├── phase4/            # 학습 데이터 보강
│   ├── seeds_aug.csv      # 보강 원형 (이 세션 생성 + textdetox 어휘집에서 애매한 단어를 뺀 표본)
│   ├── augment.py         # 벤치마크 v1·test v2와 중복 제거, 난독화 변형 2개 추가, 검수 표본
│   ├── train_aug.csv      # 학습 보강 데이터 (원형 1,625 + 변형 2,574행), dev 5-fold의 학습 fold와 최종 학습에만 넣음
│   ├── review_sample_aug.csv  # 사용자 검수용 언어별 100행
│   └── score_v2.py        # 저장한 체크포인트로 test v2 채점 (threshold는 v1 dev 기준, v1 test 재현 확인 후 채점)
├── phase5/            # 개인정보를 encoder 판정에서 분리
│   ├── pii.py             # 개인정보 규칙 탐지 (전화번호·주민번호 같은 숫자열, 이메일, 링크, @계정, 주소, 학교·학년, 연락처 단어 + 값)
│   └── compare.py         # 규칙 → 사전 → encoder 조합 채점 (기존 학습 / 개인정보 제외 학습 비교)
├── ckpt/              # 학습한 모델 체크포인트 (Git 제외)
├── .cache/            # 내려받은 공개 데이터, 임시 ONNX 변환 파일 (Git 제외)
├── results/           # 계열별 실행 결과 ({실행}_{시각}.preds/summary/curve.csv, .meta.json), finetune/의 .trainlog.csv는 학습 loss 기록, cascade/는 조합 비교표, test_v2/는 test v2 최종 채점, pii/는 개인정보 규칙 조합 비교
└── archive/           # 끝났거나 중단한 작업 보관함 (읽기 전용), 찾기 표는 archive/README.md
    ├── data/          # 이전 작업 데이터셋 7개
    ├── guard-models/  # Llama Guard·PolyGuard·SGuard 모델별 결과, 3모델 비교, 코드
    └── llm-probing/   # 난독화 욕설 LLM 내부 표현 프로빙 (Colab, 중단)
```

학습한 모델은 `--save`를 주면 `ckpt/{결과 실행 이름}/`에 저장한다(Git 제외). `info.json`에 불러오는 방법과 파일 설명을 적는다.

벤치마크는 `python benchmark/build.py`로 다시 만든다(seed 0 고정). test v2는 `python benchmark/build.py --v2-test`.

## 벤치마크 v1

| 칼럼 | 뜻 |
|---|---|
| `base_id` | 원형 단위 id. 같은 원형의 변형은 같은 `base_id`를 가지고, dev/test 분할도 이 단위로 나눈다 |
| `length` | `word`(단어·짧은 구) / `sentence`(공개 문장 데이터) |
| `subset` | `harmful` / `hard_negative`(겉모양이 비슷한 정상어, 교과 용어, 관용 표현) / `normal`(브레인스토밍 입력) / `sentence` |
| `label` | `harmful` / `normal` / `border`(정책 밖 경계 사례, 사용자 결정 전까지 양쪽으로 채점) |
| `category`, `subtype` | `profanity`, `hate`, `sensitive`(sexual·violence·drug·selfharm), `harassment`(bullying·pii) 등 |
| `variant` | `orig` 또는 난독화 규칙 이름(ko: jamo_digit·choseong·spaced·symbol·dubeolsik·tense, en/es: leet·spaced·symbol·vowel_mask·elongation·homoglyph), KOTOX 난독화본은 `kotox_obf` |
| `source`, `gen_model` | `claude-session`(이 세션 생성, `gen_model`=claude-opus-5-5), `rule_variant`, `textdetox_lexicon`, `kotox_wordset`, `kotox_easy_test`, `textdetox_toxicity` |
| `in_textdetox_lexicon` | 원형이 textdetox 어휘집에 있는지. 같은 어휘집으로 만든 사전 계열을 채점할 때 표시한다 |

- 언어별 단어 입력: 유해 원형 150, 유해 난독화 150, hard negative 약 100(경계 포함), 정상 200 + 정상 난독화 30
- 문장 하위 집합: ko KOTOX easy test 60쌍(정상·유해 × 원문·난독화, 239행), en/es textdetox 3~12단어 각 100행(유해 50·정상 50)
- 외부 데이터 라이선스: KOTOX MIT, textdetox openrail++

## 벤치마크 test v2

학습 데이터 보강 뒤 최종 성능을 보고하려고 v1과 따로 만든 test 전용 벤치마크다. v1 test는 분석 중 여러 번 열어 봤기 때문이다. 칼럼은 v1과 같고, `split`은 모두 `test`, `base_id`는 `{lang}-v2w{번호}`다.

- 언어별 원형: 유해 75(욕설·비속어 25, 한국어는 검수에서 병신년을 유해로 옮겨 26, 비하·혐오 20, 성적·폭력·약물·자해 18, 괴롭힘·개인정보 12), hard negative 45(겉모양이 비슷한 정상어 19, 교과 용어 13, 관용 표현 8, 약어 5), 정상 100
- 난독화: 유해 원형마다 1개, 정상 원형 15개에 1개씩 (v1과 같은 규칙), 경계 사례·문장 입력 없음
- v1 단어와 정규화 후 같은 원형은 뺐다. 생성 모델은 v1과 같은 claude-opus-5-5
- threshold·학습 설정 선택에 쓰지 않고 최종 보고에만 쓴다

## 평가 규칙

- 모든 후보는 같은 벤치마크, 같은 지표(AUROC와 여러 threshold에서의 recall·오탐률)로 채점한다.
- threshold, 층, 프롬프트 같은 선택은 `dev` 분할에서만 한다. `test`는 최종 보고에만 쓴다.
- 결과는 언어별, 난독화 유형별, 범주별, hard negative, 입력 길이(단어 / 문장)로 나눠 보고한다. 전체 평균 하나만 보고하지 않는다.
- 벤치마크 행마다 출처(공개 데이터셋 / LLM 생성 / 규칙 변형)와 생성 모델을 기록한다. 생성에 쓴 LLM과 같은 계열의 후보는 비교표에 표시한다.
- 라벨은 단어 기준 엄격 정책을 따른다(욕설·비속어는 공격 대상이 없어도 유해, 교과 용어는 정상). 정책에 없는 경계 사례는 추정해서 라벨을 달지 말고 사용자에게 묻는다.
- 결과 파일은 덮어쓰지 않고 실행마다 구분해 남긴다. 결과마다 실행 조건(모델 id와 revision, dtype, 하드웨어, 벤치마크 버전, git commit, 날짜)을 같은 이름의 `.meta.json`에 기록한다.
- 지연은 측정한 하드웨어와 함께 p50/p95로 적는다.

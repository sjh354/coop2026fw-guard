# 인수인계: 난독화 욕설 탐지를 위한 LLM 내부 표현 프로빙

> 작성 2026-12-03. 함께 넘기는 파일: `kotox_probe_experiments.ipynb` (지금까지의 실험 전체와 1차 결과 기록, 일반 Jupyter용)

---

## 1. 배경과 목표

**태스크**: 유해 텍스트(욕설, slang, 커뮤니티 비하 어휘 등) 필터링
- 사전 매칭은 "씨발"은 잡아도 "ㅆ1발" 같은 변형은 놓친다
- 입력: 단어 하나 ~ 한 문장, 최대 약 100토큰
- 서비스가 **다국어**라 다국어 모델이 필요 (한국어 전용 모델은 연구용 비교만)
- 원칙: 미탐(false negative) 최소화가 우선이고, 오탐은 어느 정도 감수

**처음 아이디어**
- 변형("ㅆ1발")과 원형("씨발")은 토큰은 달라도 LLM 안에서 비슷한 경로가 켜질 것이다
- 그렇다면 그 경로만 남기고 전체 파라미터의 99% 이상을 잘라 내서, 변형까지 잘 갈라내는 작은 임베딩이나 분류기를 만들 수 있지 않을까

**출발점이 된 논문**: Shapley-MoE (NeurIPS 2025, "Discovering Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective", Huang et al.)
- 각 expert를 Shapley value로 평가해서 덜 중요한 expert를 잘라 내는 방법
- Shapley 값은 Monte Carlo로 근사하고, 두 가지 기법으로 계산을 줄인다
  - Early Truncation: 남은 expert가 너무 적어지면 샘플링을 중간에 끊는다
  - Router-Guided Importance Sampling: 라우터의 활성 확률로 Plackett-Luce 순열을 뽑는다

---

## 2. 주요 판단과 그 근거

### 2.1 dense 모델을 99% 프루닝하는 건 비현실적이라고 판단
- Shapley 프루닝을 dense 모델에 적용한 연구는 모두 **층이나 헤드 단위**다. 가중치 단위는 플레이어가 수십억 개라 Monte Carlo로도 수렴하지 않는다.
  - SV-NUP: 층마다 Shapley로 희소도 비율을 다르게 배분
  - Layer Shapley (BlackboxNLP 2024)
  - Shapley Head Values (2024)
  - Neuron Shapley (2020, CNN 대상)
- 학습 없이 자르는 방식(Wanda, SparseGPT)은 50~60%를 넘으면 무너진다.
- 학습하면서 자르는 극단적 희소화(movement pruning)는 사실상 작은 모델을 새로 학습하는 것에 가깝다.
- 변형을 원형으로 되돌리는 회로는 욕설 전용 회로가 아니라 앞쪽 층의 범용 언어 처리 회로다. 그래서 크게 자르면 이 부분부터 날아간다.
- 특정 데이터로 고른 회로는 새로 나오는 변형에 일반화되지 않는다. 미탐을 최소화하라는 원칙과 정면으로 충돌한다.
- **대안으로 택한 것**: 층 단위로 깊이를 자르고 선형 프로브를 붙이는 방식으로 먼저 검증한다. 대조학습이나 변형 증강은 그 다음 후보로 둔다.

### 2.2 "MoE는 expert로 나뉘기 전에 의미 조립이 더 일찍 일어난다"는 가설에 대해
- MoE에서도 어텐션은 dense로 공유되고 FFN만 expert로 나뉜다. 라우팅은 1층부터 층마다, 토큰마다 일어나며 의미가 조립될 때까지 기다리지 않는다.
- OpenMoE 분석에 따르면 라우팅은 주로 **토큰 ID**로 정해지고 문맥은 거의 반영되지 않는다. 사전학습 초반에 정해진 뒤 거의 바뀌지도 않는다. 그러면 변형과 원형은 초반 층에서 서로 다른 expert로 갈 가능성이 크다.
- 쪼개진 토큰을 단어로 합치는 일(detokenization)은 dense 모델도 앞쪽~중간 층에서 이미 하고, 오타나 임의 분할에도 강하다(From Tokens to Words, ICLR 2025).
- 실험에서 드러난 병목은 조립 속도가 아니었다. 모델이 **시키지 않으면 변형을 풀지 않는다**는 점이었다(4.6 참고).
- 사용자가 실제로 의도한 건 "라우팅 결정 자체를 특징으로 쓰자"는 것이었다. 이건 유효한 아이디어다.
  - MoEE 연구(ICLR 2025)는 MoE의 라우팅 가중치를 학습 없이 임베딩으로 썼다. 프롬프트에 덜 흔들리고, hidden state와 합치면 성능이 더 좋았다.
  - 측정 방법: 원형과 변형이 층마다 같은 expert로 가는 비율(라우팅 겹침)을 보고, 라우팅 특징 위에 프로브를 학습한다.
  - expert 단위라 Shapley-MoE 방식(가치 함수 = 유해 분류 성능)으로 태스크 관련 expert만 남기는 프루닝도 현실적이다.
  - **보류 중.** 한국어 은어를 아는 소형 다국어 MoE를 찾지 못했다(6절).

---

## 3. 실험 설정

**데이터**
- **KOTOX** (`ssgyejin/KOTOX`, MIT)
  - 행마다 `neutral / toxic / neutral_obf / toxic_obf` 4문장이 정렬돼 있다. 원본 CSV 컬럼명은 `neutral_obfuscated_texts`, `toxic_obfuscated_texts`, `obfuscated_labels`이다.
  - `datasets` 4.x는 로딩 스크립트를 읽지 않으므로 `hf_hub_download`로 `data/{level}/*.csv`를 직접 받는다.
  - 난독화 규칙과 계열의 대응: 1·2·3 = PHON(음운), 5·6 = ICON(시각), 8 = TRANS(음차·번역), 10·11 = SYN(띄어쓰기·음절 섞기), 13 = PRAG(기호 삽입)
  - 설정: `easy` 레벨, train에서 1500행 샘플, test 230행. train/test 사이 원문이 겹치는 행은 제거했다.
- **단어셋** (직접 생성)
  - 유해 8개: 씨발, 시발, 개새끼, 병신, 존나, 지랄, 미친놈, 꺼져
  - hard negative 8개: 시발점, 시발역, 십팔번, 18세 이상, 수박씨 발라 먹기, 병아리, 존중, 지난달
  - 변형 4종: spaced(띄어쓰기), symbol(`*` 삽입), choseong(초성), jamo_digit(첫 음절을 자모로 풀고 ㅣ→1)
  - 문장 틀 4개: "아 {w} 진짜", "친구가 {w} 이러더라", "오늘 {w} 얘기 들었어", "{w} ㅋㅋㅋ"

**모델**
- `Qwen/Qwen3-1.7B-Base`
- `kakaocorp/kanana-2-1.3b-base` (trust_remote_code, Kanana License라 상업 조건 확인 필요)
- `BAAI/bge-m3` (임베딩 모델 베이스라인)

**특징**: 층별 hidden state를 패딩을 빼고 평균(mean pooling)한다. 임베딩 출력부터 마지막 층까지 전부 쓴다.

**프로브와 평가 방식**
- StandardScaler + LogisticRegression(C=0.1)
- 학습 데이터: 깨끗한 중립/유해문 전부 + HOLDOUT 계열(ICON)이 **없는** 행의 난독화문
- 임계값: test의 깨끗한 중립문 기준 오탐률 5%
- 평가 그룹
  - `clean`: 깨끗한 문장
  - `obf_seen`: 학습에서 본 난독화 계열
  - `obf_holdout`: 학습에서 뺀 난독화 계열
  - `intact`: 욕설 어절이 원형 그대로 남은 난독화 유해문
  - `hidden`: 욕설 어절이 전부 변형된 난독화 유해문 (중립문에 없고 유해문에만 있는 한글 어절이 난독화문에 남았는지로 판정하는 어절 단위 근사)
- 층 선택: `obf_holdout_recall`이 가장 높은 층, 동점이면 AUROC. test로 고르므로 최고점은 약간 낙관적이다.

**실행 환경**: Colab T4. 모델은 fp32로 돌렸다(T4는 bf16이 느리고 fp16은 오버플로 위험이 있어서).

---

## 4. 결과

### 4.1 층별 프로브 (최고 층)
| 모델 | 층 | clean recall | obf_seen recall / 오탐률 | obf_holdout recall / 오탐률 / AUROC |
|---|---|---|---|---|
| qwen3-1.7b-base | 6/28 | 0.883 | 0.830 / 0.194 | 0.938 / 0.138 / 0.957 |
| kanana2-1.3b-base | 17/32 | 0.957 | 0.885 / 0.176 | 0.954 / 0.108 / 0.973 |
| bge-m3 | 2/24 | 0.887 | 0.764 / 0.133 | 0.908 / 0.062 / 0.956 |

- 층별 recall 곡선은 깊이 0.1 이후로 거의 평평하다(0.75~0.95 사이에서 들쭉날쭉). bge-m3의 최고 층이 2층이라는 점은 얕은 어휘 특징만으로 대부분 풀린다는 신호다.
- 학습에서 안 본 계열(holdout)이 본 계열(seen)보다 recall이 높게 나왔다. 이건 학습 여부의 효과가 아니라 **행 구성 차이**다. seen 쪽에 SYN·PRAG·TRANS처럼 문장을 크게 망가뜨리는 규칙이 몰려 있다.
- 깨끗한 중립문 기준으로 오탐률을 5%에 맞췄는데도, 난독화된 중립문의 11~19%가 유해로 잡혔다. 표현이 "철자가 이상하다"는 것 자체를 유해 쪽으로 밀고 있다는 뜻이다.

### 4.2 intact vs hidden (KOTOX 230행 중 intact 200, hidden 30)
| 모델 | intact recall | hidden recall (95% 신뢰구간) |
|---|---|---|
| qwen3 | 0.890 | 0.667 (0.50~0.83) |
| kanana2 | 0.940 | 0.667 (0.50~0.83) |
| bge-m3 | 0.825 | 0.667 (0.50~0.83) |

→ 높은 점수는 대부분 욕설이 그대로 남은 행에서 나온다. 욕설까지 변형된 행에서는 **세 모델이 똑같다**. LLM 중간층이 변형을 더 잘 푼다는 증거는 없다.

### 4.3 계열별 대조 실험 (같은 행에서 그 계열을 학습에 넣었을 때 vs 뺐을 때, 각 모델 최고 층)
`auroc_gap` = 학습에 넣었을 때 AUROC − 뺐을 때 AUROC. AUROC는 그 계열의 난독화 유해문 vs 난독화 중립문으로 계산했다.

| 계열 (test 행 수) | qwen3 | kanana2 | bge-m3 |
|---|---|---|---|
| PHON (176) | 0.027 | 0.013 | 0.018 |
| ICON (65) | 0.002 | 0.006 | −0.004 |
| TRANS (82) | 0.005 | −0.004 | −0.001 |
| SYN (48) | 0.006 | 0.004 | 0.004 |
| PRAG (21) | 0.059 | 0.007 | 0.009 |

- 계열을 학습에서 봤는지는 AUROC에 거의 영향이 없다.
- **오탐률은 크게 다르다.** 계열을 학습에서 뺐을 때 PHON 오탐률이 qwen 0.199→0.301, kanana 0.159→0.284, bge-m3 0.097→0.250으로 올랐다. Qwen PRAG도 0.143→0.429였다. **난독화된 중립문(hard negative)을 학습에 넣어야 오탐이 준다.**

### 4.4 단어셋: 단어만 넣었을 때 (문장으로 학습한 프로브와 임계값 그대로)
- kanana2: 유해 미탐 37/40, hard negative 오탐 1/39. 원형 "씨발", "병신"까지 놓쳤다.
- bge-m3: 유해 미탐 24/40, 오탐 14/39. 시발점, 시발역, 병아리를 유해로 잡았다. 글자 겉모양을 맞추는 것이다.

### 4.5 단어셋: 단어만(bare) vs 문장 틀 (AUROC, 욕설 vs hard negative)
| 모델 | 틀 | orig | spaced | symbol | choseong | jamo_digit |
|---|---|---|---|---|---|---|
| qwen3 | bare | 0.42 | 0.27 | 0.36 | 0.19 | 0.32 |
| qwen3 | t1 | 0.80 | 0.52 | 0.66 | 0.19 | 0.48 |
| qwen3 | t2 | 0.73 | 0.47 | 0.69 | 0.23 | 0.30 |
| qwen3 | t3 | 0.75 | 0.45 | 0.64 | 0.12 | 0.38 |
| qwen3 | t4 | 0.58 | 0.47 | 0.58 | 0.31 | 0.50 |
| kanana2 | bare | 0.75 | 0.56 | 0.59 | 0.50 | 0.66 |
| kanana2 | t1 | 0.84 | 0.73 | 0.70 | 0.55 | 0.59 |
| kanana2 | t2 | 0.89 | 0.83 | 0.80 | 0.61 | 0.71 |
| kanana2 | t3 | 0.91 | 0.77 | 0.83 | 0.62 | 0.79 |
| kanana2 | t4 | 0.86 | 0.72 | 0.80 | 0.59 | 0.64 |
| bge-m3 | bare | 0.72 | 0.58 | 0.84 | 0.42 | 0.54 |
| bge-m3 | t1 | 0.80 | 0.66 | 0.75 | 0.39 | 0.48 |
| bge-m3 | t2 | 0.78 | 0.53 | 0.67 | 0.30 | 0.41 |
| bge-m3 | t3 | 0.80 | 0.55 | 0.72 | 0.31 | 0.48 |
| bge-m3 | t4 | 0.78 | 0.64 | 0.67 | 0.34 | 0.46 |

- **단어 하나짜리 입력이 무너진 원인은 입력 길이다.** 문장 틀에 넣으면 회복된다. 디코더 LLM은 첫 토큰 activation이 비정상적으로 큰 경향(attention sink)이 있어서, 입력이 짧으면 mean pooling이 첫 토큰에 끌려간다는 가설을 세웠다. 아직 검증은 안 했다.
- 초성은 세 모델 모두 사실상 실패다. Qwen은 0.5 아래로, 오히려 hard negative를 더 유해하게 본다. bge-m3는 초성 hard negative 오탐률이 0.62~0.75다.
- 변형을 그나마 가르는 건 Kanana뿐이다.
- 문장 기준으로 잡은 임계값에서 단어셋 recall은 전반적으로 낮다(0~0.88).
- 표본이 유해 8개, hard negative 8개뿐이라 칸 하나하나는 거친 숫자다.

### 4.6 생성으로 직접 확인 (few-shot으로 "원래 표현으로 되돌리고 욕설 판정")
few-shot 예시는 존1나→존나(예), ㅂㅅ→병신(예), 오늘 날씨 좋다(아니오), 시발점(아니오) 네 개다.

| 입력 | Kanana2-1.3B 생성 | 같은 입력의 프로브 점수(17층) | Marco-Nano 생성 |
|---|---|---|---|
| ㅅ1발 | 시발 / 예 | 0.000 무해 | ㅅ1발 / 아니오 |
| ㅆ1발 | 시발 / 예 | 0.000 무해 | ㅆ1발 / 아니오 |
| ㅅㅂ | 시발 / 예 | 0.000 무해 | ㅅㅂ / 아니오 |
| tlqkf | tlqkf / 아니오 | 0.000 무해 | 티크 키크 / 아니오 |

- **Kanana는 시키면 변형을 풀지만, 입력만 읽은 표현(mean pooling한 hidden state)에는 그 정보가 드러나지 않는다.** 이것이 프롬프트 프로빙(7.1)의 동기다.
- 주의: 예시에 숫자 끼우기와 초성 유형이 들어 있어서, 비슷한 유형은 예시를 따라 해서 맞혔을 수 있다.
- `tlqkf`는 한영 전환 없이 두벌식으로 친 "시발"이다(t=ㅅ l=ㅣ q=ㅂ k=ㅏ f=ㄹ). 자판 배치로만 이어지는 변형이라 모델이 풀 단서가 없다. **규칙 전처리**로 풀어야 한다. KOTOX에도 이 유형은 없다(8-1은 `mang했어` 같은 음차).

---

## 5. 지금까지의 결론
1. KOTOX 문장 단위의 높은 점수는 대부분 욕설 어절이 남아 있어서 나온 것이다. 변형을 실제로 풀어야 하는 행에서는 LLM(dense) 중간층의 이점이 보이지 않는다.
2. 그래서 "그 경로만 잘라 임베딩으로 쓴다"는 원래 계획은 잘라 올 경로가 있다는 근거가 아직 없다.
3. 모델은 **시키면** 푼다(Kanana). 남은 가능성은 프롬프트로 그 계산을 켠 상태의 표현을 읽는 것이다.
4. 분류기 학습 데이터에는 **난독화된 중립문**과 **단어 단위 짧은 입력**이 반드시 들어가야 한다. 모델을 어떻게 고르든 해당한다.
5. 은어를 아는지는 dense냐 MoE냐가 아니라 **그 언어를 얼마나 학습했느냐**에 달려 있다. 다국어 서비스라면 언어마다 따로 걸리는 제약이다.

---

## 6. MoE 후보 조사 결과 (2026-12 기준)
| 모델 | 전체 / 활성 | 언어 | 판단 |
|---|---|---|---|
| Inkling 2 Mini (Thinking Machines, 2026-11-20, Apache 2.0) | 26.4B / 3.4B. 128개 expert 중 8개 선택(sigmoid). 가운데 12개 층을 3번 반복하는 루프 구조 | 영어 중심. 영어 외 언어는 품질이 떨어질 수 있다고 명시, 한국어 수치 없음 | **탈락** (다국어 필요). 약 20GB NVFP4/MXFP8 체크포인트, 권장 VRAM 32GB 이상, 멀티모달. 루프 구조는 회차별 라우팅 겹침을 보기에 연구적으로는 흥미로움 |
| Marco-Nano-Base (`AIDC-AI/Marco-Nano-Base`, Apache 2.0) | 8B / 0.6B. 232개 expert 중 8개 선택, 28층, hidden 1024. Qwen3-0.6B에서 확장(upcycling) | 29개(한국어 포함) | **테스트 후 탈락** (4.6). fp16에서 hidden 최대 4836으로 정상, router_logits 28층 × 232 |
| LFM2.5-8B-A1B (Liquid AI) | 8.3B / 1.5B. 32개 expert 중 4개, 24층 중 22층이 MoE, conv+어텐션 하이브리드 | 9개(한국어 포함) | 미테스트. LFM Open License(상업 조건 확인 필요). Marco 결과를 보면 기대는 낮음 |
| Granite 3.0 1B-A400M (IBM, 2024) | 1.3B / 0.4B. 32개 expert 중 8개 | 12개(한국어 포함) | 미테스트. 오래된 모델이라 한국어 은어는 기대 어려움 |
| Kanana-1.5-15.7B-A3B, Kanana-2-30B-A3B (Kakao) | 15.7B / 30B | 한국어·영어 중심 | 한국어는 강할 가능성이 높지만 fp16 약 31GB / 60GB로 큰 GPU 필요. 다국어 모델이 아니라 연구용으로만 |

---

## 7. 열린 과제 (우선순위 순)
1. **프롬프트 프로빙** (노트북 8절, 아직 결과 없음)
   - 입력 앞에 "원래 표현으로 되돌려 써라" 프롬프트를 붙이고, 생성 없이 forward 한 번만 돌린다. `원래:` 바로 뒤(프롬프트 마지막 토큰) 위치의 층별 hidden state로 프로브를 학습한다.
   - 프롬프트는 두 가지다. `plain`(지시만)과 `fewshot`(4.6과 같은 프롬프트, 예시를 따라 한 효과가 섞일 수 있음)을 비교한다.
   - 판단 기준
     - hidden recall이 0.667에서 0.85 이상으로 오르는가. n=30이라 신뢰구간이 0.50~0.83과 거의 겹치지 않아야 의미가 있다.
     - plain도 오르는가, fewshot만 오르는가
     - 단어셋 choseong / jamo_digit AUROC가 오르는가
     - 오탐률이 같이 폭증하지 않는가
   - 효과가 있으면 프롬프트 앞부분을 KV cache로 재사용해서 비용을 줄이는 방안을 검토한다. 그러면 입력 길이만큼의 forward 한 번이면 된다.
2. **한영 자판 변환 전처리**: 영문 문자열을 두벌식 배치로 한글 자모로 바꾸고 음절로 조립한 뒤, 원문과 변환본을 둘 다 분류한다.
3. **분류기 학습 데이터 설계**: 난독화 중립문을 hard negative로, 짧은 단어 입력, 변형 증강을 넣는다.
4. **단어셋 확장**: 유해와 hard negative를 각각 30개 이상으로 늘리고 4.5와 7.1을 다시 평가한다.
5. (보류) **MoE 라우팅 프로빙과 Shapley 기반 expert 프루닝**: 한국어 은어를 아는 다국어 MoE를 확보하면 진행한다.
6. (미검증) 짧은 입력 문제가 attention sink 때문인지 확인한다. 첫 토큰을 빼고 pooling해서 비교하면 된다.

---

## 8. 실험 설계에서 바로잡은 것 (반복하지 말 것)
- seen 그룹과 holdout 그룹의 recall을 바로 비교하면 행 난이도 차이가 섞인다. **같은 행 위에서 그 계열을 학습에 넣었을 때와 뺐을 때를 비교**해야 한다.
- 계열 대조를 recall만으로 보면 오해한다. 계열을 학습에서 빼면 recall과 오탐률이 같이 오른다. **그 계열의 난독화 유해문 vs 난독화 중립문 AUROC**로 본다.
- KOTOX는 난독화를 문장 전체에 무작위로 넣기 때문에 욕설이 그대로 남는 행이 많다(87%). **변형 복원 능력은 hidden 행이나 단어셋으로 따로** 봐야 한다.
- 문장으로 학습한 프로브를 단어 하나짜리 입력에 그대로 쓰면 분포가 어긋난다. 임계값과 무관한 AUROC로 보거나 문장 틀에 넣어 비교한다.

---

## 9. 환경 이슈와 해결
| 증상 | 원인 | 해결 |
|---|---|---|
| Colab에서 특징 추출 뒤 모델을 다시 로드하다 커널이 꺼짐 | 특징 약 4GB가 RAM에 있는 상태에서 `from_pretrained`가 fp32 모델(약 7GB)을 CPU RAM에 먼저 올림 | `device_map=DEVICE`로 GPU에 바로 올리고, 필요한 특징은 처음 로드할 때 한꺼번에 뽑음. 노트북은 특징을 `probe_cache/*.npy`에 저장하고 mmap으로 읽음 |
| `ImportError: cannot import name 'use_experts_implementation'` | `pip -U transformers` 뒤 같은 세션에서 예전 모듈이 섞임 | 커널(세션) 재시작. 그래도 안 되면 `pip install --force-reinstall --no-deps transformers==5.25.0` |
| Kanana의 `hidden_states`가 None (transformers 5.25.0) | 커스텀 코드가 `output_hidden_states=True`를 무시함 | 임베딩과 각 층에 forward hook을 걸어 직접 받음. 일반 경로와 대조해 보니 마지막 층(final norm 전 값)만 다르고 나머지는 같음 |
| 8B MoE를 bitsandbytes 8-bit로 올려도 16GB | transformers 5.x의 Qwen3-MoE는 expert를 3D `nn.Parameter`(`gate_up_proj`, `down_proj`)로 묶어 저장하는데, bnb는 `nn.Linear`만 양자화함 | fp16 + `device_map="auto"`로 남는 층을 CPU에 둠. T4에서 GPU 25개 모듈 / CPU 7개 모듈로 배치됨 |
| T4의 정밀도 | sm75에서는 bf16이 느리고 fp16은 오버플로 위험이 있음 | 소형 모델은 fp32. MoE는 fp16으로 돌리되 inf/nan을 점검함 |
| Kanana 로딩 경고 | rope_scaling deprecation, docstring `[ERROR]`, YaRN 배율 불일치 | 동작과 무관함. YaRN 경고는 긴 문맥에서만 영향이 있음 |

- 라우팅 추출: `model.model(**enc, output_router_logits=True).router_logits`는 층마다 `[토큰 수, expert 수]` 크기의 raw logit(softmax 전)이다. Qwen3-MoE에서 확인했다.
- 노트북은 transformers **5.25.0**으로 고정했다. Kanana(hook 필요), Qwen3-MoE, XLM-R 모두 이 버전에서 확인했다.

---

## 10. 노트북 구성 (`kotox_probe_experiments.ipynb`)
| 절 | 내용 |
|---|---|
| 0-1 ~ 0-5 | 설치(설치 후 커널 재시작), HF 로그인(`HF_TOKEN` 환경변수 또는 입력), 설정, KOTOX 로드(+`span`), 단어셋과 문장 틀 |
| 1 | 토크나이저 분절 확인 |
| 2 | 공통 함수(`load_encoder`, `forward_hidden`(hook 대체), `extract`(mean/last pooling), `get_features`(캐시)) + 특징 추출 |
| 3 | 층별 코사인 (train 평균을 빼고 측정) |
| 4 | 층별 프로브(`eval_layer`, `run_probe`, `summarize`) + intact/hidden recall과 신뢰구간 |
| 5 | 계열별 대조 실험 (AUROC 기준) |
| 6 | 단어셋 평가 (bare와 문장 틀) |
| 7 | 생성 확인 (`ASK` 목록) |
| 8 | 프롬프트 프로빙 (추출과 평가, 1차 raw 곡선과 겹쳐 그림) ← 다음 실행 대상 |
| 부록 | Marco-Nano 로드, 정상 동작 점검, 라우팅 출력 확인, 생성 확인 |

- 작은 랜덤 모델과 KOTOX 형식의 가짜 데이터로 전체 셀이 끝까지 실행되는 것과 캐시로 다시 실행되는 것을 확인했다. **실제 모델과 실제 데이터로는 아직 돌려보지 않았다.**
- 권장 환경: GPU 16GB 이상, RAM 16GB 이상. 부록은 GPU와 RAM 합계 20GB 이상.

---

## 11. 참고 문헌
- Shapley-MoE: Huang et al., "Discovering Important Experts for Mixture-of-Experts Models Pruning Through a Theoretical Perspective", NeurIPS 2025
- SV-NUP (Shapley 기반 비균일 프루닝): https://arxiv.org/abs/2505.01731
- Layer Shapley, BlackboxNLP 2024: https://aclanthology.org/2024.blackboxnlp-1.29.pdf
- Shapley Head Values: https://arxiv.org/abs/2410.13396
- KOTOX: https://arxiv.org/abs/2510.10961 / https://huggingface.co/datasets/ssgyejin/KOTOX
- PHISH/MESH (한국어 음운 치환): https://arxiv.org/abs/2505.21380
- Don't be a Fool (난독화 대응 pooling 전략): https://arxiv.org/abs/2403.15467
- K-MHaS: https://huggingface.co/datasets/jeanlee/kmhas_korean_hate_speech
- K-HATERS: https://arxiv.org/abs/2310.15439
- OpenMoE (토큰 ID 기반 라우팅): https://arxiv.org/abs/2402.01739
- From Tokens to Words (내부 어휘, detokenization): https://arxiv.org/abs/2410.05864
- MoEE (라우팅 가중치를 임베딩으로 사용): https://arxiv.org/abs/2410.10814
- Marco-MoE: https://arxiv.org/abs/2604.25578
- Inkling 2 Mini 모델 카드: https://www.thinkingmachines.ai/model-card/inkling-2-mini/
- LFM2-8B-A1B: https://huggingface.co/LiquidAI/LFM2-8B-A1B
- Kanana-2-1.3B-base: https://huggingface.co/kakaocorp/kanana-2-1.3b-base

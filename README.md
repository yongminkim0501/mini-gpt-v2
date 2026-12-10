# 과제 - mini GPT LLM 구현

PyTorch 기본 모듈로 작은 GPT 계열 언어 모델을 구현하며 대규모 언어 모델(LLM)의 기본 개념과 동작 원리를 이해하는 교육용 과제입니다.

목표는 자연스러운 문장 생성이나 분류 정확도 경쟁이 아닙니다. 다음 흐름을 코드와 실험으로 연결하고, 각 구성 요소가 왜 필요한지 설명하는 것이 목표입니다.

```text
text -> BPE token -> next-token Dataset -> embedding
     -> causal self-attention -> TransformerBlock x N -> logits -> loss / generation
     -> out_head 교체 -> 마지막 non-pad 위치 -> 감성 분류
```

세부 과제 안내는 함께 배포된 과제 문서 「과제 - GPT LLM 구현」을 먼저 읽으세요.

## 빠른 시작

```bash
conda create -n gpt-lab python=3.12 -y
conda activate gpt-lab
pip install -r requirements.txt
python download_data.py

python tools/selfcheck.py --day 1
```

Day 1은 코드 없이 LLM과 GPT의 기본 개념을 공부하는 날입니다. TODO 구현은 Day 2의 BPE부터 시작합니다. 처음에는 전체 테스트가 실패하는 것이 정상입니다. 현재 Day의 TODO를 직접 구현하고 해당 테스트부터 통과시키세요.

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### Mac

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Apple Silicon은 `arm64`, Intel Mac은 `x86_64` 설치 파일을 선택합니다.
2. 터미널을 새로 열고 위 "빠른 시작" 명령을 순서대로 실행합니다.

### Windows

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html) Windows 설치 파일을 설치합니다.
2. 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 열고 프로젝트 폴더로 이동합니다.
   ```bat
   cd C:\path\to\gpt-lab-v2
   ```
3. 위 "빠른 시작" 명령을 순서대로 실행합니다. PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell` 실행 후 터미널을 다시 엽니다.

### Colab

모델 학습에는 GPU 런타임을 권장합니다. `gpt-lab.ipynb`를 Colab에서 열고 **런타임 -> 런타임 유형 변경**에서 GPU를 선택한 뒤 맨 위 환경설정 셀을 실행하면 저장소 URL과 GitHub token을 묻습니다. 저장소 URL은 `https://github.com/USERNAME/gpt-lab-v2`처럼 입력하고, 공개 저장소라면 token 입력란에서 Enter를 누릅니다.

### 데이터

`python download_data.py`가 NSMC 원본을 내려받아 다음 파일을 `data/`에 만듭니다. 노트북은 파일이 없으면 자동으로 실행합니다. 생성된 데이터와 checkpoint는 `.gitignore`에 포함되어 있으므로 commit하지 않습니다.

| 파일 | 용도 |
| --- | --- |
| `data/nsmc_lm_train.txt`, `data/nsmc_lm_val.txt` | next-token 사전 학습 텍스트 |
| `data/nsmc_sentiment_{train,val,test}.jsonl` | 감성 분류 데이터 |
| `data/nsmc_bpe_vocab_smoke.json`, `data/nsmc_bpe_vocab_light.json` | 제공 BPE vocabulary |

## 직접 구현하는 범위

| Day | 파일 | 구현 대상 |
| ---: | --- | --- |
| 2 | `src/bpe.py` | `get_pair_counts`, `merge_pair`, `BPETokenizer.train`의 병합 루프 |
| 3 | `src/dataset.py` | `GPTDatasetV1.__init__`의 슬라이딩 윈도 루프 |
| 4 | `src/attention_practice.py` | `scaled_dot_product_attention` (Day 5에서 재사용) |
| 5 | `src/attention.py` | `MultiHeadAttention.forward` |
| 6 | `src/model.py` | `LayerNorm.forward`, `FeedForward.__init__`의 `self.layers`, `TransformerBlock.forward` |
| 7 | `src/model.py` | `GPTModel.forward`, `generate_text_simple` |
| 7 | `src/train.py` | `calc_loss_batch` |
| 8 | `src/finetune.py` | `prepare_for_classification`, `last_token_logits` |

이름과 구조는 교재 코드(`GPTDatasetV1`, `MultiHeadAttention`, `GPTModel`, `train_model_simple`, `train_classifier_simple` 등)를 따릅니다. BPE의 특수 token·encode·decode·save·load, `create_dataloader_v1`, 각 모듈의 생성자, GELU, `train_model_simple`·평가·checkpoint·sampling(`src/train.py`), 감성 데이터셋과 `train_classifier_simple`(`src/finetune.py`), 실행 규모별 설정(`src/configs.py`)은 제공됩니다. 제공 코드를 다시 작성할 필요는 없지만 핵심 함수가 어디서 호출되는지는 읽어야 합니다.

TODO의 docstring에는 입력·출력 shape, 지켜야 할 조건, 자주 하는 실수가 있습니다. 그것만으로 막히면 `HINTS.md`의 힌트를 1단계부터 하나씩 여세요. 몇 단계 힌트를 사용했는지 `REPORT.md`의 "참고와 AI 사용"에 기록합니다.

## Day별 진행

Day는 학습 순서를 구분하는 이름입니다. 현재 Day의 테스트와 개념 질문을 확인했다면 날짜를 기다리지 말고 다음 Day로 진행하세요.

각 Day의 TODO를 작성하기 전에 교재 『밑바닥부터 만들면서 배우는 LLM』의 해당 범위를 먼저 읽습니다. 읽을 범위와 교재와 다른 점은 과제 문서의 각 Day 절에 있습니다.

| Day | 주제 | 먼저 읽을 교재 | 확인 명령 |
| ---: | --- | --- | --- |
| 1 | LLM과 GPT 기본 개념 (코드 없음) | 1장 전체(1.1~1.8) | `python tools/selfcheck.py --day 1` |
| 2 | byte-level BPE | 2.1~2.5 | `python tools/selfcheck.py --day 2` |
| 3 | Next-token Dataset과 Embedding | 2.6~2.8 | `python tools/selfcheck.py --day 3` |
| 4 | Single-head Attention | 3.1~3.4, 3.5.1 | `python tools/selfcheck.py --day 4` |
| 5 | Causal Multi-Head Attention | 3.5.2~3.5.3, 3.6 | `python tools/selfcheck.py --day 5` |
| 6 | LayerNorm, FeedForward, TransformerBlock | 4.1~4.5 | `python tools/selfcheck.py --day 6` |
| 7 | GPTModel, loss, greedy generation, Smoke 실행 | 4.6~4.7, 5.1.1~5.1.3, 5.2, 5.4 | `python tools/selfcheck.py --day 7 --trace` |
| 8 | 감성 분류 head, Light 실행, 여건에 따른 Basic 확장 | 6.1~6.3, 6.5~6.7 | `python tools/selfcheck.py --day 8` |

Day 1의 교재 1장 읽기 안내와 참고 자료(영상, 인터랙티브 시각화, 한국어 자료)는 과제 문서 7.1절에 있습니다. 모든 Day를 마치면 `python tools/selfcheck.py --all`로 전체 테스트를 확인하고 `REPORT.md`를 완성합니다.

실행 규모는 Unit -> Smoke -> Light -> Basic 순서로 넓힙니다. 설정은 `src/configs.py`에 있으며, tokenizer와 모델의 vocabulary 크기가 같은지 `assert_vocab_match`로 확인합니다.

| 규모 | 데이터·설정 | 진행 기준 |
| --- | --- | --- |
| Smoke | 5천 자, vocab 300, context 32 | 반드시 실행 |
| Light | 10만 자, vocab 1000, context 64 | Smoke 통과 후 이어서 실행 |
| Basic | 사전 학습 텍스트 전체(약 140만 자), vocab 3000, context 128 | 여건이 허락하는 범위까지 실행 |

## AI 활용

AI는 개념 이해, PyTorch API 확인, 자신이 작성한 코드의 오류 메시지 해석에 사용할 수 있습니다. TODO 함수 전체 구현이나 테스트 정답 코드를 생성해 붙여 넣는 용도로 사용하지 않습니다. 받은 설명은 작은 tensor, 테스트, PyTorch 공식 동작 중 하나로 직접 검증하고 `REPORT.md`에 기록합니다.

## 완료 기준

```bash
python tools/selfcheck.py --all
```

- 직접 구현 대상 TODO 완성과 전체 테스트 통과
- Smoke 실행 후 Light, 가능한 범위의 Basic 실행과 결과 기록
- BPE, embedding, causal self-attention, TransformerBlock, next-token loss, autoregressive generation, classification의 역할을 코드 없이 설명
- `REPORT.md`와 AI·참고 기록 작성

자연스러운 생성 결과, 높은 분류 정확도, 하이퍼파라미터 탐색 결과는 완료 기준이 아닙니다.

---

## 선택 심화 — LoRA (Low-Rank Adaptation) (`feat/LoRA-sk`)

이 브랜치는 `feat/day-8-sk` 기준에서 **기존 Day 1~8 코드와 테스트를 그대로 유지**한 채, **LoRA(Low-Rank Adaptation)** 미세 튜닝만 독립적으로 구현한 선택 심화 브랜치입니다.

### 1. 핵심 아이디어와 전체 흐름

사전 학습된 모델의 원본 가중치(`W_0`)는 끝까지 동결해 둔 채, 원하는 `nn.Linear` 층(기본: 모든 블록의 `W_query`, `W_value`) 옆에 작은 저랭크 우회 길(`A → B`)만 붙여 변화량(`ΔW`)을 학습합니다.

```text
[1단계: 장착 & 잠금]  기존 W_0 전체 동결 + out_head 교체 + W_query/W_value에 LoRA(A=랜덤, B=0) 부착
       ↓
[2단계: 순전파]       원래 Linear(x) [윗길, 잠김]  +  (x @ A @ B) * (alpha / r) [아랫길, 학습]
       ↓              ※ Step 0에서는 B=0이라 아랫길=0 → 사전 학습 모델 실력을 100% 보존한 채 출발
[3단계: 역전파]       Step 1에서 B가 먼저 0에서 깨어나고, Step 2부터 A와 B가 함께 학습 (W_0는 불변)
       ↓
[4단계: 학습 반복]    적은 파라미터(A, B)에 감성 분류용 보정값이 쌓임
       ↓
[5단계: 저장 & 병합]  ① A, B(+ out_head)만 초경량 저장 (피트 스톱 타이어 교체처럼 어댑터만 보관)
                      ② merge()로 W_0 += (alpha / r) * (A @ B).T 합산 → 추론 속도 손실 0
                         (중간에 ReLU/GELU 같은 비선형 함수가 없어 분배법칙으로 병합 가능)
```

- **`rank (r)`**: `A`가 입력을 압축하는 요약 줄 수 (예: `128 → 4 → 128`). 클수록 표현력이 늘지만 파라미터도 증가합니다.
- **`alpha / r`**: 어댑터 출력에 곱하는 스케일링 배율(볼륨 노브). `r`을 바꿔 실험해도 출력 크기가 일정하게 유지됩니다.

### 2. Day 8 방식 vs LoRA 비교

| 구분 | Day 8 (`prepare_for_classification`) | LoRA (`prepare_for_lora_classification`) |
| --- | --- | --- |
| **학습 대상** | 앞쪽 블록 동결 + **마지막 블록 1개 전체**·`final_norm`·`out_head` 해동 | **원본 가중치 전체 동결** + 모든 블록 `W_query, W_value`의 `A, B`·`out_head`만 학습 |
| **특징** | 마지막 층만 크게 수정 | 아주 적은 파라미터로 **처음부터 끝 블록까지 골고루** 미세 조정 |
| **저장·추론** | 모델 전체 체크포인트 저장 | 작은 어댑터 파일만 저장 가능 + 추론 시 `merge()`로 추가 지연 0 |

### 3. 추가·변경 파일

| 파일 | 구분 | 역할 |
| --- | --- | --- |
| `src/lora.py` | 신규 | `LoRALayer`, `LinearWithLoRA`, `apply_lora`, `merge_lora_weights` / `unmerge_lora_weights`, `save_lora_weights` / `load_lora_weights` |
| `src/finetune.py` | 추가 | 기존 Day 8 함수는 유지하고 `prepare_for_lora_classification` 추가 |
| `tests/test_lora.py` | 신규 | 5단계 핵심 불변조건(출발점 보존, Step 1→2 역전파, 병합 일치, 분류 연동, 초경량 저장) 단위 테스트 10개 |
| `tools/compare_lora.py` | 신규 | 5단계 원리 실시간 출력 + Day 8 vs LoRA(`r=4`, `r=8`, `all`) 비교 실행 스크립트 |
| `docs/LORA_STUDY.md` | 신규 | 1~5단계 순서대로 코드를 따라 읽는 학습 가이드 |

### 4. 실행 및 검증 명령어

```bash
# 전체 테스트 (기존 Day 1~8 84개 + LoRA 10개 = 총 94개)
python tools/selfcheck.py --all

# LoRA 핵심 원리 단위 테스트만 실행
pytest tests/test_lora.py -v

# 5단계 원리 실시간 확인 + Day 8 vs LoRA 비교 실행
python tools/compare_lora.py
python tools/compare_lora.py --scale light --epochs 2
```

### 5. 관찰 결과 요약 (`LIGHT_CONFIG`, `emb_dim=128`)

- **5단계 불변조건 확인 (`tools/compare_lora.py --scale light`)**:
  - Step 0 원본 vs LoRA 최대 출력 차이: **`0.00000000`** (`B=0` 출발점 보존)
  - Step 1 → Step 2: `A grad norm` `0.000000 → 0.000772`, 원본 `W_0` 변화량 **`0.00000000`**
  - `merge()` 전/후 최대 출력 차이: **`0.00000072`** (추론 60회 시간 `144.8ms → 99.3ms`)
  - 파일 크기: 전체 모델 **`2,639.2 KB`** vs 어댑터만 **`19.5 KB`** (전체의 `0.7%`)

- **Day 8 방식 vs LoRA 감성 분류 비교**:

| 방식 | 학습 파라미터 / 전체 | 비율 | 저장 용량 |
| --- | ---: | ---: | ---: |
| Day 8 (마지막 블록 해동) | `198,402 / 532,482` | `37.26%` | `2,123.6 KB` |
| LoRA (`W_query, W_value`, `r=4`) | `4,354 / 536,578` | `0.81%` | `20.4 KB` |
| LoRA (`W_query, W_value`, `r=8`) | `8,450 / 540,674` | `1.56%` | `36.4 KB` |
| LoRA (`all`, `r=4`) | `18,690 / 550,914` | `3.39%` | `80.9 KB` |

---

## 발표 자료 — 멀티헤드 어텐션 인사이드 아웃 (`presentation/`)

> 한 문장을 여러 head 가 각자 다른 기준으로 동시에 보고, 그 결과를 모아 하나의 표현을 만든다.

| | |
| --- | --- |
| 발표 시간 | 4분 (목표 3분 25초) |
| 다루는 코드 | `src/attention_practice.py`의 `scaled_dot_product_attention` (Day 4), `src/attention.py`의 `MultiHeadAttention.forward` (Day 5) |
| 기준 설정 | `LIGHT_CONFIG`: emb_dim 128, n_heads 4, n_layers 2 |
| 전체 자료 · 대본 | [presentation/README.md](presentation/README.md) · [presentation/SCRIPT.md](presentation/SCRIPT.md) |

### 0. 들어가며 (0:00–0:30)

멀티헤드 어텐션의 일부만 〈인사이드 아웃〉에 비유한다. head 마다 Q·K·V 가 새로 생기면 같은 문장을 보는 관점이 하나 더 생긴다. 새 감정이 생겨 같은 장면을 다르게 보는 것과 같다. → [자세히](presentation/README.md#0-들어가며-왜-인사이드-아웃인가)

### 1. attention 한 번이 하는 일 (0:30–1:00)

Q·K 내적으로 점수를 매기고, softmax 로 합이 1인 가중치 한 줄을 만들어 V 를 가중합한다. head 가 하나면 여러 단어를 봐도 결과는 하나로 섞인다. → [자세히](presentation/README.md#1-attention-한-번이-하는-일)

### 2. head 를 여러 개 두면 (1:00–1:40)

Light 모델은 128칸을 32칸씩 나눠 head 4개를 만든다. 토큰 하나가 가중치를 4줄 가지고, V 도 head 마다 따로 섞는다. 원래 칸을 나눠 쓰므로 파라미터 수는 660,224로 같다. → [자세히](presentation/README.md#2-head-를-여러-개-두면)

### 3. 코드로 보기: 나누기 → 계산 → 합치기 (1:40–2:20)

![MultiHeadAttention.forward 나누기 → 계산 → 합치기](presentation/images/mha_code_flow.png)

- `view(B, T, H, D)` → `transpose(1, 2)` 순서로 나눠야 토큰과 head 가 섞이지 않는다.
- Day 4 함수는 마지막 두 축만 쓰므로 head 4개를 한 번에 계산한다.
- 합칠 때는 `transpose` 뒤 `contiguous()` 를 해야 `view` 가 된다.

→ [자세히](presentation/README.md#3-코드로-보기-나누기--계산--합치기)

### 4. head 는 몇 개가 좋을까 (2:20–2:50)

![head 수에 따른 BLEU](presentation/images/heads_vs_bleu.png)

전체 칸 수가 그대로라 head 가 늘수록 head 하나가 쓰는 칸은 줄어든다. 원 논문 기준 BLEU 는 head 1개 24.9, 8개 25.8, 32개 25.4로, 너무 적어도 많아도 낮다. → [자세히](presentation/README.md#4-head-는-몇-개가-좋을까)

### 5. 한계 (2:50–3:15)

- 4장의 숫자는 원 논문 번역 모델의 결과이고, 우리 Light 모델에서 잰 값이 아니다.
- 차이가 최대 0.9로 작고, 반복 측정 정보가 없다.
- attention 가중치가 크다고 그 단어가 판단 근거라는 뜻은 아니다.

→ [자세히](presentation/README.md#5-한계)

### 6. 마무리 (3:15–3:25)

멀티헤드 어텐션은 attention 을 head 수만큼 나눠 동시에 하고, 결과를 이어 붙여 `out_proj` 로 섞는 구조다. head 수는 많을수록 좋은 게 아니라 알맞은 값이 있다. → [자세히](presentation/README.md#6-마무리)

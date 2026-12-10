# 선택 심화 — RoPE (Rotary Position Embedding)

기본 GPTModel은 **학습되는 위치 임베딩(`pos_emb`)** 을 token embedding에 더해 위치 정보를 넣습니다.
이 확장은 그 대신 **attention 안에서 Q·K 벡터를 위치만큼 회전**시켜 위치 정보를 넣는 RoPE를 선택 옵션으로 추가합니다.

- 기본값은 꺼져 있습니다(`use_rope=False`). 기존 Day 1~8 코드·테스트·설정의 동작은 바뀌지 않습니다.
- 켜려면 config에 `"use_rope": True`를 넣습니다. Light 비교용으로 `LIGHT_ROPE_CONFIG`를 제공합니다.

## 1. 핵심 아이디어

```text
[기본]  x = tok_emb(ids) + pos_emb(0..T-1)       -> 위치를 "더해서" 입력에 섞음
        q, k = W_q x, W_k x

[RoPE]  x = tok_emb(ids)                          -> 입력에는 위치를 넣지 않음
        q, k = W_q x, W_k x
        q, k = rotate(q, pos), rotate(k, pos)     -> head마다 2차원 쌍을 위치 * 주파수 각도만큼 회전
        score(i, j) = q_i · k_j                   -> 회전 각의 차이(i - j)만 남음 = 상대 위치
```

- 위치 `m`의 벡터를 각도 `m·θ`만큼, 위치 `n`의 벡터를 `n·θ`만큼 돌리면 내적에는 `(m - n)·θ`만 남습니다. 그래서 attention score가 **절대 위치가 아닌 상대 거리**에 의존합니다.
- 주파수 `θ_k = base^(-2k/D)` (base 10000)는 차원 쌍마다 다릅니다. 앞쪽 차원은 빠르게, 뒤쪽 차원은 느리게 돕니다.
- V는 회전하지 않습니다. 위치는 "누구를 볼지"(score)에만 영향을 줍니다.
- 학습할 파라미터가 없습니다. cos·sin 표는 생성할 때 한 번 계산해 buffer로 둡니다.

## 2. 구현 위치

| 파일 | 변경 |
| --- | --- |
| `src/attention.py` | `precompute_rope(head_dim, context_length)` — `(context_length, head_dim)` cos·sin 표 계산 |
| | `apply_rope(x, cos, sin)` — `(B, H, T, D)`를 앞 절반·뒤 절반으로 나눠 `x·cos + rotate_half(x)·sin` |
| | `MultiHeadAttention(use_rope=False)` — head 분리 직후 Q·K에만 `apply_rope` 적용. cos·sin은 `register_buffer(persistent=False)`라 checkpoint에 저장되지 않음 |
| `src/model.py` | `TransformerBlock`이 `cfg.get("use_rope", False)`를 전달, `GPTModel.forward`는 `use_rope`일 때 `pos_emb`를 더하지 않음 |
| `src/configs.py` | `LIGHT_ROPE_CONFIG = {**LIGHT_CONFIG, "use_rope": True}` |

구현 시 확인한 조건:
- `head_dim`이 짝수여야 합니다 (`assert`). Light는 128 / 4 = 32.
- `apply_rope`는 `cos[:T]`로 현재 길이만큼 잘라 씁니다. 생성 중 T가 바뀌어도 동작합니다.
- causal mask와 `scaled_dot_product_attention`(Day 4)은 그대로 재사용합니다.

## 3. 사용법

```python
from configs import LIGHT_ROPE_CONFIG
from model import GPTModel

model = GPTModel(LIGHT_ROPE_CONFIG)   # pos_emb 대신 RoPE
```

## 4. Light 비교 결과

노트북 Light 셀과 같은 절차(10만 자, vocab 1000, context 64, `LIGHT_TRAIN` 5 epoch, seed 42)로 위치 방식만 바꿔 학습했습니다.
`pos_emb` 쪽 결과는 `gpt_lab.ipynb`의 Light 실행 결과(train 5.459 / val 5.632)와 일치합니다.

| 위치 방식 | step | train loss (처음 → 마지막) | val loss (처음 → 마지막, 5 batch) | 최종 val loss (전체) |
| --- | ---: | --- | --- | ---: |
| 학습되는 `pos_emb` | 800 | 7.094 → 5.458 | 7.063 → 5.633 | **5.410** |
| RoPE | 800 | 7.085 → 4.843 | 7.074 → 5.084 | **4.910** |

- 환경: 로컬 Apple Silicon(MPS), torch 2.15.0
- 같은 step에서 RoPE의 최종 val loss가 약 0.5 낮았습니다.
- 생성 예시(`이 영화는`, greedy)는 둘 다 아직 자연스럽지 않습니다. RoPE 쪽은 `있는건가`가 반복되는 형태가 더 뚜렷했습니다.

**한계**
- seed 1개, 1회 실행 결과입니다. 반복 실행에서 차이가 유지되는지는 확인하지 않았습니다.
- 파라미터 수는 둘 다 660,224로 표시됩니다. RoPE 모드에서도 `pos_emb`(64 × 128 = 8,192개)는 생성만 되고 쓰이지 않습니다.
- 학습 길이(context 64)보다 긴 입력에 대한 외삽 성능은 비교하지 않았습니다 (`context_length`로 mask·cos 표 크기가 고정됨).

## 5. 참고

- Su et al., 2021, *RoFormer: Enhanced Transformer with Rotary Position Embedding* — https://arxiv.org/abs/2104.09864
- 교재 2.8 (위치 임베딩), 3.5~3.6 (causal multi-head attention)

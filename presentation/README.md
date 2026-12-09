# 멀티헤드 어텐션 인사이드 아웃

> 라일리 머릿속 감정들이 한 장면을 각자 다르게 보듯,
> GPT 안의 attention head 들은 한 문장을 각자 다르게 본다.

| | |
|---|---|
| 발표 시간 | 4분 (목표 3분 40초) |
| 다루는 코드 | `src/attention_practice.py` 의 `scaled_dot_product_attention` (Day 4), `src/attention.py` 의 `MultiHeadAttention.forward` (Day 5) |
| 기준 설정 | `LIGHT_CONFIG`: emb_dim 128, n_heads 4, n_layers 2 |
| 발표 대본 | [SCRIPT.md](SCRIPT.md) |

## 한 장 요약

| 〈인사이드 아웃〉 | 멀티헤드 어텐션 | 코드 · shape (Light 기준) |
|---|---|---|
| 라일리가 겪는 한 장면 | 입력 문장 | `x` (B, T, 128) |
| 본부 | attention 층 하나 | `MultiHeadAttention` |
| 감정 한 명 | head 하나 | 128칸 중 32칸 담당 |
| 감정마다 다른 반응 | head 마다 다른 attention 가중치 | `attn_weights` (B, 4, T, T) |
| 감정들이 같은 장면을 동시에 봄 | head 4개를 한 번에 계산 | Day 4 함수를 (B, 4, T, 32) 로 호출 |
| 반응을 모아 하나의 행동 | head 결과를 이어 붙이고 섞음 | `view(B, T, 128)` → `out_proj` |
| 2편: 감정이 늘어남 | `n_heads` 를 늘림 | 본부(128칸)는 그대로, 한 명 몫은 128 / n_heads 칸 |

## 발표 흐름

| 시간 | 장 | 한 줄 메시지 |
|---|---|---|
| 0:00–0:20 | 0. 오프닝 | GPT 머릿속에도 본부가 있다 |
| 0:20–0:55 | 1. 감정이 하나뿐인 본부 | attention 가중치 한 줄 = 관점 하나 |
| 0:55–1:40 | 2. 감정이 넷인 본부 | head 4개가 같은 문장을 동시에, 다르게 본다 |
| 1:40–2:25 | 3. 코드로 보면 | 나누고 → Day 4 함수 → 합친다 |
| 2:25–2:50 | 4. 감정이 늘어나면 (2편) | head 는 많을수록 좋은 게 아니다 |
| 2:50–3:20 | 5. 영화와 다른 점 | 역할은 정해 주지 않는다. 학습하면서 생긴다 |
| 3:20–3:40 | 6. 마무리 | 한 문장, 여러 관점, 하나의 표현 |

장마다 말할 내용은 [SCRIPT.md](SCRIPT.md) 에 있다.

---

## 0. 오프닝: GPT 머릿속의 본부

〈인사이드 아웃〉(디즈니·픽사, 2015)에서 11살 라일리의 머릿속에는 **본부**가 있다.
본부에는 기쁨이, 슬픔이, 버럭이, 까칠이, 소심이 다섯 감정이 있다.
라일리가 무언가를 겪으면 다섯 감정이 **같은 장면을 동시에 보고 각자 다르게 반응**한다. 그 반응이 모여 라일리의 행동이 된다.

GPT 의 attention 층도 같은 일을 한다.
문장 하나를 여러 head 가 동시에 보고, 각자 다른 단어에 주목한 뒤, 결과를 모아 하나의 표현을 만든다.

## 1. 감정이 하나뿐인 본부 = single-head attention

attention 이 하는 일은 세 단계다.

1. 각 토큰이 **Q** (query, 내가 찾는 것), **K** (key, 다른 토큰이 나를 찾을 때 보는 이름표), **V** (value, 내가 실제로 건네줄 내용) 를 만든다.
2. Q 와 K 의 내적으로 "이 토큰을 얼마나 참고할지" 점수를 매기고, softmax 로 **합이 1인 가중치**로 바꾼다.
3. 그 가중치로 V 를 섞는다.

```python
# src/attention_practice.py (Day 4) — 내가 작성한 코드 (if 문은 생략)
attn_scores = queries @ keys.transpose(-2, -1)                             # Q·Kᵀ: 얼마나 관련 있나
attn_scores = attn_scores.masked_fill(mask, -torch.inf)                    # 미래 토큰 가리기
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)  # 한 줄의 합 = 1
context_vec = weight_s @ values                                            # 가중치로 V 섞기
```

핵심은 **토큰 하나가 가진 가중치가 한 줄(합 1)뿐**이라는 점이다. 감정이 하나뿐인 본부와 같다.

예문: `스토리는 별로인데 배우 연기는 최고다`

"최고다"를 이해하려면 여러 관계를 동시에 봐야 한다.

- 무엇이 최고인가 → "연기"
- 누구의 연기인가 → "배우"
- 앞 내용과 어떤 관계인가 → "별로인데" (반대)

head 가 하나면 이 셋에 합 1인 가중치를 나눠 줘야 한다.
셋을 조금씩 보면 섞인 결과가 평균처럼 흐려지고, 하나에 몰아 주면 나머지를 놓친다.
(이 예문의 관계 구분은 설명을 위한 예시다. 실제 head 가 이렇게 나뉜다고 측정한 것은 아니다.)

## 2. 감정이 넷인 본부 = multi-head attention

```mermaid
flowchart LR
    A["장면 = 문장<br/>x (B, T, 128)"] --> B["W_query · W_key · W_value<br/>q, k, v (B, T, 128)"]
    B --> C["128칸을 32칸씩 4명에게<br/>(B, 4, T, 32)"]
    C --> H0["head 0<br/>감정 ①"]
    C --> H1["head 1<br/>감정 ②"]
    C --> H2["head 2<br/>감정 ③"]
    C --> H3["head 3<br/>감정 ④"]
    H0 --> D["이어 붙이기<br/>(B, T, 128)"]
    H1 --> D
    H2 --> D
    H3 --> D
    D --> E["out_proj<br/>하나의 행동"]
```

| 본부에서 | 멀티헤드 어텐션에서 |
|---|---|
| 감정마다 **자기 눈**으로 장면을 본다 | head 마다 `W_query` · `W_key` · `W_value` 출력의 서로 다른 32칸을 쓴다. 같은 토큰에서 head 마다 다른 Q, K, V 가 나온다 |
| 감정마다 **자기 반응**이 있다 | head 마다 합 1인 가중치 줄을 따로 가진다. 토큰 하나가 이제 줄 4개를 가진다 |
| 감정들이 **동시에** 본다 | head 4개는 차례로가 아니라 한 번의 행렬 연산으로 함께 계산된다 |
| 반응이 모여 **하나의 행동**이 된다 | 4개의 결과(32칸씩)를 이어 붙여 128칸으로 만들고, `out_proj` 가 섞어서 다음 단계로 넘긴다 |

이제 "최고다"는 한 head 에서는 "연기"를, 다른 head 에서는 "별로인데"를 따로 볼 수 있다.

## 3. 코드로 보면: 나누고, 계산하고, 합친다

```python
# src/attention.py — MultiHeadAttention.forward (Day 5), 내가 작성한 코드 중 head 를 다루는 줄
q = q.view(B, T, H, D)          # 128칸 → 4명 × 32칸                     (B, T, 4, 32)
q = q.transpose(1, 2)           # head(감정) 축을 앞으로                    (B, 4, T, 32)
                                # k, v 도 같은 방법으로 나눈다
contxt_vec,attn_weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
                                # Day 4 함수 그대로, 4명을 한 번에            (B, 4, T, 32), (B, 4, T, T)
contxt_vec = contxt_vec.transpose(1,2).contiguous().view(B, T, self.d_out)
                                # 4명의 결과를 다시 128칸으로                (B, T, 128)
contxt_vec = self.out_proj(contxt_vec)
                                # 섞어서 하나의 행동                          (B, T, 128)
```

1. **Day 4 함수는 고치지 않았다.** 이 함수는 마지막 두 축 (T, D) 만 쓴다. 그래서 앞에 head 축 4가 붙어도 4명 몫을 한 번에 계산한다.
2. **감정을 늘려도 본부 크기는 같다.** `W_query` 는 head 수와 상관없이 (128 × 128) 이다. head 는 그 출력 128칸을 나눠 쓸 뿐이라 head 1개든 16개든 파라미터 수가 같다 (Light 모델 전체 660,224개).
3. **`view` 로 바로 (B, 4, T, 32) 를 만들면 안 된다.** shape 는 맞아도 토큰과 head 가 섞인다. (B, T, 4, 32) 로 나눈 뒤 `transpose` 해야 한다. 합칠 때는 `transpose` 뒤에 `contiguous()` 를 해야 `view` 가 된다.

## 4. 감정이 늘어나면? — 〈인사이드 아웃 2〉

2편(2024)에서 13살이 된 라일리의 본부에 불안이, 부럽이, 따분이, 당황이가 새로 들어온다.
`n_heads` 를 늘리는 것과 같다. 단, 본부 크기(`emb_dim` 128)는 그대로다.

| n_heads | 한 명 몫 (head_dim) | 토큰 하나가 가진 가중치 줄 수 |
|---|---|---|
| 1 | 128 | 1 |
| 4 (Light) | 32 | 4 |
| 8 | 16 | 8 |
| 16 | 8 | 16 |

관점은 많아지지만 한 명이 쓰는 칸은 줄어든다. 그래서 head 수는 많을수록 좋은 게 아니라 알맞은 값이 있다.

Transformer 원 논문(Vaswani et al., 2017)의 Table 3 (A) 가 이걸 실험했다.
모델 폭 `d_model` 512 는 고정하고 head 수만 바꿨다.
영어→독일어 번역 개발 세트(newstest2013)에서 측정했고, BLEU 는 높을수록 좋다.

| head 수 | head 하나의 차원 | BLEU |
|---|---|---|
| 1 | 512 | 24.9 |
| 4 | 128 | 25.5 |
| 8 (기본) | 64 | 25.8 |
| 16 | 32 | 25.8 |
| 32 | 16 | 25.4 |

head 1개는 가장 좋은 설정보다 BLEU 가 0.9 낮았고, 32개로 너무 늘려도 다시 떨어졌다.

## 5. 영화와 다른 점

| 영화 | 멀티헤드 어텐션 |
|---|---|
| 감정마다 이름과 역할이 처음부터 정해져 있다 | head 는 모두 무작위 값에서 시작한다. 역할은 학습하면서 생긴다 |
| 감정들이 콘솔을 번갈아 잡는다 | head 는 동시에 계산되고, 모두 결과에 들어간다 |
| 감정(기쁨, 슬픔 …)을 맡는다 | "어느 단어가 어느 단어를 볼지"라는 관계를 맡는다 |
| 기쁨이와 슬픔이가 본부를 떠나자 라일리가 무너진다 | head 상당수를 빼도 성능이 크게 떨어지지 않는다. 대신 중요한 일을 맡은 몇몇 head 를 빼면 크게 떨어진다 |

학습된 모델을 들여다본 연구에서 관찰된 head 역할의 예:

- 바로 앞 단어나 바로 뒤 단어를 보는 head, 구분 기호를 보는 head (Clark et al., 2019)
- 동사가 자기 목적어를 보거나, 대명사가 가리키는 대상을 보는 head (Clark et al., 2019)
- 위치·문법·드문 단어 같은 일을 맡은 소수의 head 가 대부분의 일을 하고, 나머지는 빼도 성능 손실이 작음 (Voita et al., 2019; Michel et al., 2019)

## 6. 마무리

> 멀티헤드 어텐션은 한 문장을 여러 head 가 **동시에**, 각자 **다른 단어에 주목해서** 보고,
> `out_proj` 가 그 반응들을 모아 **하나의 표현**으로 만드는 구조다.
>
> 코드로는 `view → transpose → Day 4 함수 → transpose → view → out_proj`.

---

## 예상 질문

**Q1. head 가 감정처럼 "긍정" "부정"을 맡나요?**
아니요. 역할을 정해 주지 않습니다. head 는 단어 사이의 관계(누가 누구를 볼지)를 맡습니다. 리뷰가 긍정인지 부정인지는 Day 8 처럼 모델 전체 위에 분류 head 를 붙여 학습해서 판단합니다.

**Q2. head 마다 `W_query` 가 따로 있나요?**
코드에는 `W_query` 가 하나(128 × 128)입니다. 출력 128칸 중 head 0 은 0~31칸, head 1 은 32~63칸을 씁니다. 결과적으로 head 마다 (128 × 32) 짜리 자기 행렬을 가진 것과 같습니다.

**Q3. 왜 `sqrt(D)` 로 나누나요?**
D 가 클수록 Q·K 내적 값이 커져서 softmax 가 한 칸에 쏠리고 학습이 어려워집니다. 우리 코드는 `keys.shape[-1] ** 0.5` 로 나누므로 head 하나의 차원에 맞춰 자동으로 바뀝니다 (Light: √32 ≈ 5.66).

**Q4. causal mask 는 head 마다 따로 있나요?**
하나를 같이 씁니다. `self.mask.bool()[:T, :T]` (T, T) 가 (B, 4, T, T) 점수에 브로드캐스팅됩니다. 다음 토큰을 맞히는 모델이라, 미래 토큰을 보면 정답을 미리 보는 셈이기 때문에 모든 head 가 미래를 못 보게 막습니다.

**Q5. head 끼리 정보를 주고받나요?**
attention 을 계산하는 동안에는 서로 독립입니다. `out_proj` 에서 처음 섞이고, 다음 층에서 다시 섞입니다.

**Q6. 합칠 때 왜 `contiguous()` 가 필요한가요?**
`transpose` 는 데이터를 옮기지 않고 읽는 순서만 바꿉니다. 그래서 메모리가 연속이 아니게 되고, `view` 를 바로 쓰면 RuntimeError 가 납니다. `contiguous()` 로 메모리를 다시 정렬한 뒤 `view` 합니다.

## 참고

- 내 코드: `src/attention_practice.py` (Day 4), `src/attention.py` (Day 5), `src/model.py` (`TransformerBlock` 이 `MultiHeadAttention` 을 사용), `src/configs.py` (`LIGHT_CONFIG`)
- 교재 3.6 (multi-head attention)
- Vaswani et al., 2017, *Attention Is All You Need*, Table 3 (A) · Section 6.2 — https://arxiv.org/abs/1706.03762
- Clark et al., 2019, *What Does BERT Look At? An Analysis of BERT's Attention* — https://arxiv.org/abs/1906.04341
- Voita et al., 2019, *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned* — https://arxiv.org/abs/1905.09418
- Michel et al., 2019, *Are Sixteen Heads Really Better than One?* — https://arxiv.org/abs/1905.10650

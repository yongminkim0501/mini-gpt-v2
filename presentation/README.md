# 멀티헤드 어텐션 인사이드 아웃

> 한 문장을 여러 head 가 각자 다른 기준으로 동시에 보고, 그 결과를 모아 하나의 표현을 만든다.

| | |
|---|---|
| 발표 시간 | 4분 (목표 3분 40초) |
| 다루는 코드 | `src/attention_practice.py` 의 `scaled_dot_product_attention` (Day 4), `src/attention.py` 의 `MultiHeadAttention.forward` (Day 5) |
| 기준 설정 | `LIGHT_CONFIG`: emb_dim 128, n_heads 4, n_layers 2 |
| 발표 대본 | [SCRIPT.md](SCRIPT.md) |

## 발표 흐름

| 시간 | 장 | 한 줄 메시지 |
|---|---|---|
| 0:00–0:15 | 0. 들어가며 | 한 장면을 여럿이 동시에 본다 |
| 0:15–0:50 | 1. attention 한 번이 하는 일 | 토큰마다 가중치 한 줄을 만들어 V 를 섞는다 |
| 0:50–1:20 | 2. head 를 여러 개 두면 | 같은 일을 head 수만큼 따로, 동시에 한다 |
| 1:20–2:05 | 3. 코드를 그림으로 | 나누기 → 계산 → 합치기 |
| 2:05–2:35 | 4. head 는 몇 개가 좋을까 | 1개도, 너무 많아도 성능이 낮다 |
| 2:35–3:05 | 5. 어떤 head 가 중요한가 | 껐을 때 성능이 많이 떨어지는 head |
| 3:05–3:30 | 6. 한계 | 숫자의 출처, 측정의 한계, 해석의 한계 |
| 3:30–3:40 | 7. 마무리 | |

장마다 말할 내용은 [SCRIPT.md](SCRIPT.md) 에 있다.

---

## 0. 들어가며

〈인사이드 아웃〉(디즈니·픽사, 2015)의 머릿속 본부에서는 여러 감정이 같은 장면을 동시에 보고 각자 반응한다.
멀티헤드 어텐션도 여러 head 가 한 문장을 동시에 보고, 각자 다른 단어에 가중치를 준다.

| 영화 | 멀티헤드 어텐션 |
|---|---|
| 같은 장면 | 같은 입력 문장 `x` |
| 여러 감정이 동시에 반응 | 여러 head 가 각자 attention 가중치를 만듦 |
| 반응을 모아 하나의 행동 | head 결과를 이어 붙이고 `out_proj` 로 섞음 |

비유는 여기까지만 쓰고, 나머지는 코드와 숫자로 설명한다.

## 1. attention 한 번이 하는 일

1. 각 토큰이 **Q** (query, 내가 찾는 것), **K** (key, 다른 토큰이 나를 찾을 때 보는 이름표), **V** (value, 내가 실제로 건네줄 내용) 를 만든다.
2. Q 와 K 의 내적으로 "이 토큰을 얼마나 참고할지" 점수를 매기고, softmax 로 **합이 1인 가중치 한 줄**로 바꾼다.
3. 그 가중치로 여러 토큰의 V 를 **한 번에 가중합**해서 결과 벡터 하나를 만든다.

```python
# src/attention_practice.py (Day 4) — 내가 작성한 코드 (if 문은 생략)
attn_scores = queries @ keys.transpose(-2, -1)                             # Q·Kᵀ: 얼마나 관련 있나
attn_scores = attn_scores.masked_fill(mask, -torch.inf)                    # 미래 토큰 가리기
attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)  # 한 줄의 합 = 1
context_vec = weight_s @ values                                            # 가중치로 V 섞기
```

head 가 하나여도 여러 단어를 볼 수 있다. 가중치를 여러 단어에 나눠 주면 된다.
다만 본 단어들의 V 는 한 번의 가중합으로 섞여 **결과 하나**가 된다.

## 2. head 를 여러 개 두면

멀티헤드는 1장의 과정을 **head 수만큼 따로, 동시에** 한다.

| | head 1개 | head 4개 (Light) |
|---|---|---|
| Q·K·V 에서 쓰는 칸 | 128칸 전체 | head 마다 32칸씩 |
| 토큰 하나의 가중치 | 1줄 | 4줄 (head 마다 1줄) |
| V 를 섞는 횟수 | 1번 | 4번 (head 마다 따로) |
| 결과 | 128칸 하나 | 32칸 4개를 이어 붙인 뒤 `out_proj` 로 섞음 |
| 파라미터 수 (Light 모델 전체) | 660,224 | 660,224 |

예: `스토리는 별로인데 배우 연기는 최고다` 에서 "최고다"는 가중치가 4줄이다.
그래서 한 head 는 "연기"에, 다른 head 는 "별로인데"에 가중치를 크게 줄 수 있고, 섞은 결과도 head 마다 따로 남는다.
(이 역할 구분은 설명을 위한 예시다. 실제 head 가 이렇게 나뉜다고 측정한 것은 아니다.)

Transformer 원 논문(Vaswani et al., 2017, 3.2.2절)도 같은 이유를 든다.
여러 head 는 서로 다른 부분 공간에서 서로 다른 위치의 정보를 함께 볼 수 있고, head 가 하나면 이 정보가 평균으로 합쳐진다.

## 3. 코드를 그림으로: 나누기 → 계산 → 합치기

![MultiHeadAttention.forward 의 텐서 모양 변화](images/mha_code_flow.png)

```python
# src/attention.py — MultiHeadAttention.forward (Day 5), 내가 작성한 코드. 번호는 위 그림과 같다
q = self.W_query(x)             # ① q 만들기                     (B, T, 128)
q = q.view(B, T, H, D)          # ② 128칸을 32칸씩 4조각          (B, T, 4, 32)
q = q.transpose(1, 2)           # ③ head 별로 묶기                (B, 4, T, 32)
                                #    k, v 도 같은 방법으로 만든다
contxt_vec,attn_weights = scaled_dot_product_attention(q, k, v, mask, self.dropout)
                                # ④ Day 4 함수로 4개 head 를 한 번에 계산
contxt_vec = contxt_vec.transpose(1,2).contiguous().view(B, T, self.d_out)
                                # ⑤ 다시 128칸으로 이어 붙이기      (B, T, 128)
contxt_vec = self.out_proj(contxt_vec)
                                # ⑥ 섞기                          (B, T, 128)
```

1. **Day 4 함수는 고치지 않았다.** 이 함수는 마지막 두 축 (T, D) 만 쓴다. 그래서 앞에 head 축 4가 붙어도 4개 head 를 한 번에 계산한다.
2. **head 를 늘려도 파라미터 수는 같다.** `W_query` 는 head 수와 상관없이 (128 × 128) 이다. head 는 그 출력 128칸을 나눠 쓸 뿐이다.
3. **`view` 로 바로 (B, 4, T, 32) 를 만들면 안 된다.** shape 는 맞아도 토큰과 head 가 섞인다. (B, T, 4, 32) 로 나눈 뒤 `transpose` 해야 한다. 합칠 때는 `transpose` 뒤에 `contiguous()` 를 해야 `view` 가 된다.

## 4. head 는 몇 개가 좋을까

**결론: head 는 많을수록 좋은 게 아니다. 1개도, 너무 많아도 성능이 낮고, 중간이 가장 좋았다.**

이유는 전체 칸 수가 고정이기 때문이다. head 를 늘리면 가중치 줄은 늘지만, head 하나가 쓰는 칸은 줄어든다.
(Light 모델은 128칸을 head 4개가 32칸씩 쓴다.)

![head 수에 따른 BLEU](images/heads_vs_bleu.png)

- **무엇을 쟀나:** Transformer 원 논문 Table 3 (A). 모델 크기(전체 512칸)는 그대로 두고 head 수만 바꿔서 영어→독일어 번역 품질을 쟀다.
- **BLEU:** 기계 번역 결과가 사람이 한 번역과 단어·구절이 얼마나 겹치는지를 0~100 점으로 매긴 점수다. 높을수록 사람 번역에 가깝다.
- **읽는 법:** head 1개(한 head 가 512칸 전부)는 24.9 이다. 8개(64칸씩)에서 25.8 로 가장 높고, 32개(16칸씩)에서 25.4 로 다시 내려간다.

## 5. 어떤 head 가 중요한가

**기준: 그 head 를 껐을 때 성능이 얼마나 떨어지는가.** 많이 떨어지면 중요한 head 다.

| 방법 | 어떻게 재나 | 출처 |
|---|---|---|
| 직접 꺼 보기 | head 하나의 출력을 0으로 바꾸고 성능 변화를 잰다 | Michel et al., 2019 |
| 민감도 점수 | head 출력마다 스위치 ξ (1 = 켬, 0 = 끔) 를 곱해 둔다. loss 가 ξ 에 얼마나 민감한지 (∂L/∂ξ 의 절댓값을 데이터 전체에서 평균) 를 점수로 쓴다. 하나씩 꺼 보는 대신 역전파로 한 번에 근사한다 | Michel et al., 2019 |
| 기여도 · 확신도 | 예측에 대한 head 의 기여도 (LRP), head 가 준 가장 큰 가중치의 평균 (확신도) 을 잰다 | Voita et al., 2019 |
| 학습으로 끄기 | head 마다 0~1 게이트를 곱하고, 켜진 head 수에 벌점을 주며 학습한다. 필요 없는 head 는 게이트가 0 이 된다 | Voita et al., 2019 |

이 기준으로 잰 결과:

- 영어→러시아어 번역 모델(WMT)에서 encoder head 48개 중 38개를 꺼도 BLEU 가 0.15 만 떨어졌다 (Voita et al., 2019).
- 영어→프랑스어 번역 모델의 encoder self-attention head 96개를 하나씩 꺼 봤을 때, BLEU 가 통계적으로 의미 있게 바뀐 head 는 8개뿐이었다 (Michel et al., 2019).
- 끝까지 남은 중요한 head 는 역할이 뚜렷했다 (Voita et al., 2019).
  - 위치 head: 바로 앞이나 바로 뒤 토큰을 본다
  - 문법 head: 주어 · 목적어 · 수식어 같은 문법 관계를 따라간다
  - 드문 단어 head: 문장에서 가장 드문 단어를 본다

## 6. 한계

1. **4장 · 5장의 숫자는 우리 모델에서 잰 값이 아니다.** 원 논문의 번역 모델(전체 512칸, 6층)과 분석 논문의 번역 모델 결과다. 2층 · 128칸인 Light 모델에서 같은 결과가 나온다는 보장은 없다.
2. **4장의 차이는 작고, 반복 측정 정보가 없다.** 가장 큰 차이가 BLEU 0.9 다. 표에는 설정마다 숫자가 하나뿐이라, 다시 학습했을 때 얼마나 흔들리는지 알 수 없다.
3. **attention 가중치가 크다고 그 단어가 판단의 이유라는 뜻은 아니다.** 가중치와 실제 판단 근거가 어긋날 수 있다는 연구가 있다 (Jain & Wallace, 2019, RNN 기반 분류 모델 대상).
4. **head 의 역할은 정해 주는 것이 아니다.** 역할은 학습하면서 생기고, 모든 head 가 뚜렷한 역할을 갖지도 않는다 (5장: 상당수는 꺼도 차이가 작다). 2장 예문의 역할 구분은 설명용 가정이다.
5. **head 수에 비례해 늘어나는 비용이 있다.** 파라미터 수는 같지만, attention 가중치 (B, H, T, T) 는 head 수에 비례하고 문장 길이의 제곱에 비례해 메모리를 쓴다.
6. **비유의 한계.** 영화 속 감정은 역할이 처음부터 정해져 있고 감정을 다룬다. head 는 무작위 값에서 시작해 "어느 토큰을 볼지"를 다룬다.

## 7. 마무리

> 멀티헤드 어텐션은 attention 을 head 수만큼 나눠 동시에 하고, 그 결과를 이어 붙여 `out_proj` 로 섞는 구조다.
> head 수는 많을수록 좋은 게 아니라 알맞은 값이 있고, 그중 일부 head 가 중요한 일을 맡는다.

---

## 예상 질문

**Q1. head 가 하나여도 여러 단어를 볼 수 있지 않나요?**
볼 수 있습니다. 가중치를 여러 단어에 나눠 주면 됩니다. 차이는 섞는 방식입니다. head 하나는 본 단어들의 V 를 한 번의 가중합으로 섞어 결과 하나를 만듭니다. head 여럿은 서로 다른 칸에서 따로 섞어 이어 붙이므로, 서로 다른 단어에서 가져온 정보가 따로 남은 채 `out_proj` 로 넘어갑니다.

**Q2. head 마다 `W_query` 가 따로 있나요?**
코드에는 `W_query` 가 하나(128 × 128)입니다. 출력 128칸 중 head 0 은 0~31칸, head 1 은 32~63칸을 씁니다. 결과적으로 head 마다 (128 × 32) 짜리 자기 행렬을 가진 것과 같습니다.

**Q3. 왜 `sqrt(D)` 로 나누나요?**
D 가 클수록 Q·K 내적 값이 커져서 softmax 가 한 칸에 쏠리고 학습이 어려워집니다. 우리 코드는 `keys.shape[-1] ** 0.5` 로 나누므로 head 하나의 칸 수에 맞춰 자동으로 바뀝니다 (Light: √32 ≈ 5.66).

**Q4. causal mask 는 head 마다 따로 있나요?**
하나를 같이 씁니다. `self.mask.bool()[:T, :T]` (T, T) 가 (B, 4, T, T) 점수에 브로드캐스팅됩니다. 다음 토큰을 맞히는 모델이라, 미래 토큰을 보면 정답을 미리 보는 셈이기 때문에 모든 head 가 미래를 못 보게 막습니다.

**Q5. head 끼리 정보를 주고받나요?**
attention 을 계산하는 동안에는 서로 독립입니다. `out_proj` 에서 처음 섞이고, 다음 층에서 다시 섞입니다.

**Q6. 합칠 때 왜 `contiguous()` 가 필요한가요?**
`transpose` 는 데이터를 옮기지 않고 읽는 순서만 바꿉니다. 그래서 메모리가 연속이 아니게 되고, `view` 를 바로 쓰면 RuntimeError 가 납니다. `contiguous()` 로 메모리를 다시 정렬한 뒤 `view` 합니다.

## 참고

- 내 코드: `src/attention_practice.py` (Day 4), `src/attention.py` (Day 5), `src/model.py` (`TransformerBlock` 이 `MultiHeadAttention` 을 사용), `src/configs.py` (`LIGHT_CONFIG`)
- 교재 3.6 (multi-head attention)
- Vaswani et al., 2017, *Attention Is All You Need*, 3.2.2절 · Table 3 (A) · 6.2절 — https://arxiv.org/abs/1706.03762
- Michel et al., 2019, *Are Sixteen Heads Really Better than One?*, 3.2절 · 4.1절 — https://arxiv.org/abs/1905.10650
- Voita et al., 2019, *Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting, the Rest Can Be Pruned* — https://arxiv.org/abs/1905.09418
- Jain & Wallace, 2019, *Attention is not Explanation* — https://arxiv.org/abs/1902.10186
- 그림 `images/mha_code_flow.png`, `images/heads_vs_bleu.png` 은 위 코드와 논문 숫자로 직접 그렸다.

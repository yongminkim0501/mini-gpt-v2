# 선택 심화 — LoRA 코드 공부 가이드 (`feat/LoRA-sk`)

이 브랜치는 `feat/day-8-sk` 기준에서 **LoRA(Low-Rank Adaptation)**만 독립적으로 추가한 브랜치입니다.
기존 Day 1~8 코드와 테스트 84개는 전혀 건드리지 않았습니다.

---

## 1. 어떤 파일이 바뀌었나요?

| 파일 | 역할 | 공부할 때 볼 포인트 |
| --- | --- | --- |
| `src/lora.py` *(신규)* | LoRA 핵심 구현 | `LoRALayer`, `LinearWithLoRA`, `apply_lora`, `merge`, `save_lora_weights` |
| `src/finetune.py` *(추가)* | LoRA 감성 분류 준비 | 기존 `prepare_for_classification`과 바로 아래의 `prepare_for_lora_classification` 1:1 비교 |
| `tests/test_lora.py` *(신규)* | 5단계 원리 검증 테스트 | `B=0` 출발점, Step 1→2 역전파, `merge()` 일치, 초경량 저장을 코드로 확인 |
| `tools/compare_lora.py` *(신규)* | Day 8 vs LoRA 비교 실행기 | 터미널에서 실행해 파라미터 수·정확도·파일 크기 차이를 눈으로 확인 |

---

## 2. 실행 흐름(1단계 → 5단계) 순서대로 코드 읽기

### 1단계. 장착 & 잠금 — `src/lora.py` (`apply_lora`), `src/finetune.py` (`prepare_for_lora_classification`)
- 기존 Day 8 (`prepare_for_classification`): 전체 동결 → `out_head` 교체 → **마지막 블록 + `final_norm` 해동**
- LoRA (`prepare_for_lora_classification`): 전체 동결 → `out_head` 교체 → **모든 블록의 `W_query`, `W_value`를 `LinearWithLoRA`로 교체**
- 이때 `LoRALayer.__init__`에서 `A`는 작은 랜덤값, `B`는 전부 `0`으로 초기화됩니다.

### 2단계. 순전파(Forward) — `src/lora.py` (`LinearWithLoRA.forward`, `LoRALayer.forward`)
- `self.linear(x)` (윗길, 잠긴 원본 `W_0`) + `self.lora(x)` (아랫길, `(x @ A @ B) * (alpha / rank)`)
- 출발 시점(Step 0)에는 `B=0`이므로 `self.lora(x)`가 정확히 `0` → **원래 사전 학습 모델 출력 100% 보존**

### 3단계. 역전파(Backward) & 수정 — `tests/test_lora.py` (`test_step1_wakes_B_and_step2_updates_both_A_and_B`)
- 기존 `train_classifier_simple` 루프를 한 줄도 바꾸지 않고 그대로 씁니다.
- `Step 1`: `A`가 `0`이 아니므로 `B`의 기울기가 먼저 살아나 `0`에서 벗어납니다.
- `Step 2`부터: 이제 `B`도 `0`이 아니므로 `A`와 `B`가 함께 학습됩니다. 원본 `W_0`는 끝까지 불변입니다.

### 4단계. 반복 학습 & 비교 — `tools/compare_lora.py`
- `r=4`, `r=8`, `target_modules="all"` 설정에 따라 학습 파라미터 수와 정확도가 어떻게 달라지는지 확인합니다.

### 5단계. 저장 & 병합(`merge`) — `src/lora.py` (`merge`, `save_lora_weights`, `load_lora_weights`)
- **병합**: `self.linear.weight.data += (self.lora.A @ self.lora.B).T * self.lora.scaling`
  - 비선형 함수(ReLU/GELU)가 중간에 없기 때문에 덧셈 한 번으로 합칠 수 있고, 이후 `self.linear(x)`만 1번 실행해 **추론 지연 0**!
- **초경량 저장**: 원본 `W_0`는 빼고 `.lora.`(`A, B`)와 `out_head`만 저장해 파일 크기를 크게 줄입니다.

---

## 3. 직접 실행해 보기

```bash
# 1) 기존 Day 1~8 테스트 + LoRA 테스트 전체 실행
pytest tests/ -v

# 2) LoRA 5단계 핵심 원리만 집중 테스트
pytest tests/test_lora.py -v

# 3) Day 8 방식 vs LoRA 비교 실행 (빠른 Smoke 기준)
python tools/compare_lora.py

# 4) Light 규모(emb_dim=128)로 비교 실행
python tools/compare_lora.py --scale light --epochs 3
```

# -*- coding: utf-8 -*-
"""
선택 심화 — LoRA (Low-Rank Adaptation).  (교재 부록 E / Hu et al., 2021)

사전 학습된 가중치 W_0는 그대로 동결(Freeze)해 둔 채,
지정한 nn.Linear 층 옆에 작은 저랭크 우회 길(A -> B)만 붙여 미세 튜닝합니다.

전체 실행 흐름 (1단계 -> 5단계):
  1단계 [장착 & 잠금] apply_lora()
      - 기존 모델 가중치(W_0)를 전부 동결 (requires_grad=False)
      - W_query, W_value 등 지정한 nn.Linear를 LinearWithLoRA로 교체
      - A는 작은 랜덤값, B는 전부 0으로 초기화 (출발 시점 출력 = 0)
  2단계 [순전파] LinearWithLoRA.forward()
      - 윗길: 원래 Linear(x)         (잠김, 사전 학습 지식 유지)
      - 아랫길: (x @ A @ B) * (alpha / r)   (여기만 학습!)
      - 합류: 윗길 + 아랫길
  3단계 [역전파 & 수정] 기존 학습 루프 그대로 사용
      - Step 1: A가 0이 아니므로 B가 먼저 업데이트되어 0에서 벗어남
      - Step 2+: 이제 B도 0이 아니므로 A와 B가 함께 학습됨 (W_0는 불변)
  4단계 [학습 반복] 아랫길(A, B)에 과제 적응 보정값이 쌓임
  5단계 [저장 & 병합]
      - save_lora_weights(): 전체 모델 대신 작은 A, B 어댑터만 초경량 저장
      - merge_lora_weights(): W_0 += (alpha / r) * (A @ B).T 로 합쳐 추론 속도 손실 0
"""
import math
from pathlib import Path

import torch
import torch.nn as nn

# LoRA 원 논문(Hu et al., 2021)에서 파라미터 대비 효율이 가장 높았던 기본 부착 대상
DEFAULT_TARGET_MODULES = ("W_query", "W_value")


class LoRALayer(nn.Module):
    """
    저랭크 우회 경로 (아랫길): 입력을 rank(r) 차원으로 압축(A)했다가 원래 차원으로 복원(B)합니다.

        x (..., in_dim)
        -> @ A (in_dim, rank)       -> (..., rank)     # 핵심 요약 r줄로 압축
        -> @ B (rank, out_dim)      -> (..., out_dim)  # 원래 출력 차원으로 복원
        -> * (alpha / rank)                            # 볼륨 노브(스케일링) 적용

    참고:
        교재 부록 E는 단순화를 위해 `alpha * (x @ A @ B)`를 쓰기도 하지만,
        LoRA 원 논문과 HuggingFace PEFT 표준은 `alpha / rank`로 나누어
        rank(r)를 바꿔 실험해도 출력 크기가 일정하게 유지되도록 합니다.
    """

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if rank < 1:
            raise ValueError(f"rank는 1 이상의 정수여야 합니다. (받은 값: {rank})")
        if alpha < 0:
            raise ValueError(f"alpha는 0 이상이어야 합니다. (받은 값: {alpha})")

        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = float(alpha)
        # 볼륨 노브: rank(r)를 키워도 어댑터 출력 크기가 일정하게 유지되도록 r로 나눔
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # 1) A (in_dim, rank): 작은 랜덤값(Kaiming uniform)으로 초기화
        #    -> A까지 0이면 역전파 때 A, B 둘 다 기울기가 0에 갇혀 학습이 멈춤
        self.A = nn.Parameter(torch.empty(in_dim, rank))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

        # 2) B (rank, out_dim): 전부 0으로 초기화
        #    -> 학습 시작 직전(Step 0)에는 A @ B = 0이므로 사전 학습 모델의 출력을 100% 보존
        self.B = nn.Parameter(torch.zeros(rank, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 2단계 [순전파 - 아랫길]
        # (..., in_dim) -> (..., rank) -> (..., out_dim)
        x = self.dropout(x)
        return (x @ self.A @ self.B) * self.scaling

    def delta_weight(self) -> torch.Tensor:
        """
        5단계 [병합용 변화량 ΔW] 계산.

        nn.Linear.weight의 모양은 (out_dim, in_dim)이고,
        A @ B의 모양은 (in_dim, out_dim)이므로 전치(.T)해서 모양을 맞춥니다.
        """
        return (self.A @ self.B).T * self.scaling


class LinearWithLoRA(nn.Module):
    """
    기존 nn.Linear(윗길, 동결)에 LoRALayer(아랫길, 학습)를 병렬로 붙인 래퍼 모듈.

    학습 중(merged=False):
        out = self.linear(x) + self.lora(x)
    병합 후(merged=True):
        self.linear.weight에 ΔW를 한 번 더해두고 self.linear(x)만 1번 계산 (추론 지연 0)
    """

    def __init__(self, linear: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if not isinstance(linear, nn.Linear):
            raise TypeError(f"nn.Linear만 감쌀 수 있습니다. (받은 타입: {type(linear).__name__})")

        # 윗길: 원본 Linear 저장 및 가중치 동결 (W_0는 학습 중에 절대 변하지 않음)
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False

        # 아랫길: 원본 Linear와 같은 device / dtype으로 LoRA 어댑터 생성
        self.lora = LoRALayer(
            in_dim=linear.in_features,
            out_dim=linear.out_features,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
        ).to(device=linear.weight.device, dtype=linear.weight.dtype)

        self.merged = False

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 5단계 [병합 후 추론]: 이미 W_0에 ΔW가 합쳐졌으므로 원래 Linear 1번만 계산 (추가 연산 0)
        if self.merged:
            return self.linear(x)

        # 2단계 [순전파]: 윗길(원본 W_0) + 아랫길(LoRA 어댑터)
        # ReLU/GELU 같은 비선형 함수가 중간에 없기 때문에 나중에 분배법칙으로 합칠 수 있음
        return self.linear(x) + self.lora(x)

    def merge(self) -> "LinearWithLoRA":
        """5단계 [병합]: ΔW = (alpha/r) * (A @ B).T 를 원본 가중치 W_0에 한 번에 더합니다."""
        if self.merged:
            return self
        with torch.no_grad():
            self.linear.weight.data += self.lora.delta_weight()
        self.merged = True
        return self

    def unmerge(self) -> "LinearWithLoRA":
        """병합 해제: W_0에서 ΔW를 빼서 다시 원본 가중치 상태로 되돌립니다."""
        if not self.merged:
            return self
        with torch.no_grad():
            self.linear.weight.data -= self.lora.delta_weight()
        self.merged = False
        return self


def apply_lora(
    model: nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    target_modules=DEFAULT_TARGET_MODULES,
    dropout: float = 0.0,
    freeze_base: bool = True,
    exclude_modules=("out_head",),
) -> nn.Module:
    """
    1단계 [장착 & 잠금]: 모델 내부를 순회하며 지정한 nn.Linear를 LinearWithLoRA로 교체합니다.

    Args:
        model:           LoRA를 부착할 모델 (예: GPTModel)
        rank:            저랭크 병목 차원 r (예: 4, 8)
        alpha:           스케일링 계수 (실제 배율 = alpha / rank)
        target_modules:  부착할 Linear 이름 목록 또는 "all"
                         - 기본값 ("W_query", "W_value"): Attention의 Q, V에만 부착 (논문 표준)
                         - ("W_query", "W_key", "W_value", "out_proj"): Attention 전체
                         - "all": exclude_modules를 제외한 모든 nn.Linear (FFN 포함)
        dropout:         LoRA 입력 dropout 비율 (기본 0.0)
        freeze_base:     True이면 부착 전에 모델 전체 파라미터를 먼저 동결
        exclude_modules: "all" 사용 시에도 LoRA로 감싸지 않을 모듈 이름 (기본: out_head)

    Returns:
        LinearWithLoRA가 부착된 model (in-place 수정 후 반환)
    """
    # 1) 기본 모델 파라미터 동결 (freeze_base=True일 때)
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    exclude_set = set(exclude_modules or ())
    match_all = target_modules == "all"
    target_set = set() if match_all else set(target_modules)

    replaced = 0

    def _replace_recursive(module: nn.Module) -> None:
        nonlocal replaced
        for name, child in list(module.named_children()):
            # 이미 LinearWithLoRA로 감싸진 모듈은 중복 래핑 방지
            if isinstance(child, LinearWithLoRA):
                continue
            if name in exclude_set:
                continue

            if isinstance(child, nn.Linear) and (match_all or name in target_set):
                wrapped = LinearWithLoRA(child, rank=rank, alpha=alpha, dropout=dropout)
                setattr(module, name, wrapped)
                replaced += 1
            else:
                _replace_recursive(child)

    _replace_recursive(model)

    if replaced == 0:
        raise ValueError(
            f"target_modules={target_modules!r}에 해당하는 nn.Linear를 찾지 못했습니다. "
            f"모듈 이름(예: 'W_query', 'W_value', 'all')을 확인하세요."
        )

    return model


def merge_lora_weights(model: nn.Module) -> nn.Module:
    """5단계 [병합]: 모델 안의 모든 LinearWithLoRA를 원본 Linear 가중치에 합칩니다."""
    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.merge()
    return model


def unmerge_lora_weights(model: nn.Module) -> nn.Module:
    """병합 해제: 모델 안의 모든 LinearWithLoRA를 병합 전 상태로 되돌립니다."""
    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.unmerge()
    return model


def get_lora_state_dict(model: nn.Module, include_out_head: bool = True) -> dict[str, torch.Tensor]:
    """
    5단계 [초경량 저장용]: 원본 W_0는 제외하고 LoRA 어댑터(A, B) 가중치만 뽑아냅니다.

    감성 분류 모델처럼 새로 교체한 out_head도 함께 저장해야 할 때는 include_out_head=True를 씁니다.
    """
    lora_state = {}
    for name, param in model.state_dict().items():
        if ".lora." in name:
            lora_state[name] = param.detach().clone()
        elif include_out_head and name.startswith("out_head."):
            lora_state[name] = param.detach().clone()
    return lora_state


def save_lora_weights(model: nn.Module, path, include_out_head: bool = True) -> Path:
    """5단계 [초경량 저장]: LoRA 어댑터 가중치만 파일로 저장합니다 (피트 스톱 타이어 보관)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"lora_state_dict": get_lora_state_dict(model, include_out_head=include_out_head)}
    torch.save(payload, path)
    return path


def load_lora_weights(model: nn.Module, path, device="cpu") -> nn.Module:
    """저장해 둔 LoRA 어댑터 가중치를 같은 구조의 LoRA 장착 모델에 불러옵니다."""
    # 이미 병합된 상태라면 먼저 풀어서 W_0가 이중으로 더해지지 않게 보호
    unmerge_lora_weights(model)
    payload = torch.load(path, map_location=device, weights_only=True)
    lora_state = payload["lora_state_dict"]
    incompatible = model.load_state_dict(lora_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"모델 구조와 맞지 않는 어댑터 키가 있습니다: {incompatible.unexpected_keys}"
        )
    return model


def lora_parameter_summary(model: nn.Module) -> dict[str, float | int]:
    """전체 파라미터 중 학습 대상(LoRA + head)이 얼마나 차지하는지 요약해 반환합니다."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    lora_only = sum(
        p.numel()
        for name, p in model.named_parameters()
        if ".lora." in name and p.requires_grad
    )
    num_adapters = sum(1 for m in model.modules() if isinstance(m, LinearWithLoRA))
    return {
        "total": total,
        "trainable": trainable,
        "lora_only": lora_only,
        "ratio": trainable / max(total, 1),
        "num_adapters": num_adapters,
    }

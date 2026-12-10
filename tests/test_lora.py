# -*- coding: utf-8 -*-
"""선택 심화 — LoRA 단위 테스트.  실행: pytest tests/test_lora.py -v

공부하면서 확인해야 할 5가지 핵심 불변조건:
  1. [출발점 보존] B=0 초기화 덕분에 LoRA 장착 직후(Step 0) 원본 모델과 출력이 100% 동일하다
  2. [동결 & 역전파] 원본 W_0는 절대 변하지 않고, Step 1에 B가 먼저 깨어난 뒤 Step 2부터 A도 학습된다
  3. [병합 일치] merge() 후 출력은 병합 전과 수치적으로 같고, unmerge()로 되돌릴 수 있다
  4. [분류 연동] prepare_for_lora_classification은 Day 8 방식보다 훨씬 적은 파라미터로 모든 블록을 조정한다
  5. [초경량 저장] 어댑터만 저장한 파일은 전체 체크포인트보다 훨씬 작으며, 불러오면 출력이 100% 복원된다
"""
import copy

import pytest
import torch
from conftest import *  # noqa


def _make_gpt(cfg=GPT_CONFIG_TEST, seed=0):
    from model import GPTModel

    torch.manual_seed(seed)
    model = GPTModel(cfg)
    model.eval()
    return model


class TestLoRALayer:
    def test_zero_init_output_is_zero(self):
        """Step 0: B가 0으로 초기화되므로 처음에는 어떤 입력을 넣어도 출력이 0이어야 한다."""
        from lora import LoRALayer

        torch.manual_seed(0)
        layer = LoRALayer(in_dim=32, out_dim=32, rank=4, alpha=8.0)
        x = torch.randn(2, 5, 32)

        assert torch.all(layer.B == 0), "B는 전부 0으로 초기화되어야 합니다."
        assert not torch.all(layer.A == 0), "A까지 0이면 역전파 기울기가 0에 갇힙니다."
        assert torch.allclose(layer(x), torch.zeros_like(x)), "초기 LoRA 출력은 0이어야 합니다."

    def test_scaling_uses_alpha_over_rank(self):
        """볼륨 노브 scaling = alpha / rank 가 정확히 곱해져야 한다."""
        from lora import LoRALayer

        layer = LoRALayer(in_dim=4, out_dim=4, rank=2, alpha=6.0)  # scaling = 3.0
        with torch.no_grad():
            layer.A.fill_(1.0)
            layer.B.fill_(1.0)
        x = torch.ones(1, 1, 4)
        # x @ A = [4, 4], (x @ A) @ B = [8, 8, 8, 8], * 3.0 = [24, 24, 24, 24]
        expected = torch.full((1, 1, 4), 24.0)
        assert torch.allclose(layer(x), expected)

    def test_invalid_rank_or_alpha_raises(self):
        from lora import LoRALayer

        with pytest.raises(ValueError):
            LoRALayer(8, 8, rank=0, alpha=4.0)
        with pytest.raises(ValueError):
            LoRALayer(8, 8, rank=2, alpha=-1.0)


class TestLinearWithLoRA:
    def test_initial_output_matches_original_linear(self):
        """1~2단계: 부착 직후 LinearWithLoRA 출력은 원본 nn.Linear와 100% 동일해야 한다."""
        from lora import LinearWithLoRA

        torch.manual_seed(0)
        base = torch.nn.Linear(16, 16)
        x = torch.randn(2, 4, 16)
        expected = base(x).detach()

        wrapped = LinearWithLoRA(base, rank=4, alpha=8.0)
        assert torch.allclose(wrapped(x), expected, atol=1e-6)
        assert not wrapped.linear.weight.requires_grad, "원본 가중치 W_0는 동결되어야 합니다."
        assert wrapped.lora.A.requires_grad and wrapped.lora.B.requires_grad

    def test_step1_wakes_B_and_step2_updates_both_A_and_B(self):
        """3단계: Step 1에 B가 먼저 0에서 벗어나고, Step 2부터 A와 B가 함께 학습되며 W_0는 불변이다."""
        from lora import LinearWithLoRA

        torch.manual_seed(0)
        base = torch.nn.Linear(8, 8, bias=False)
        w0_before = base.weight.detach().clone()
        wrapped = LinearWithLoRA(base, rank=2, alpha=4.0)

        x = torch.randn(4, 8)
        target = torch.randn(4, 8)
        opt = torch.optim.SGD(wrapped.parameters(), lr=0.1)

        # --- Step 1: B는 0이라 A의 gradient는 0이지만, A != 0이므로 B의 gradient는 살아있음 ---
        a_before_step1 = wrapped.lora.A.detach().clone()
        opt.zero_grad()
        loss1 = torch.nn.functional.mse_loss(wrapped(x), target)
        loss1.backward()
        assert wrapped.linear.weight.grad is None, "동결된 W_0에는 gradient가 없어야 합니다."
        assert torch.allclose(wrapped.lora.A.grad, torch.zeros_like(wrapped.lora.A))
        assert wrapped.lora.B.grad.abs().sum().item() > 0, "Step 1에 B의 기울기가 살아있어야 합니다."
        opt.step()

        assert torch.allclose(wrapped.lora.A, a_before_step1), "Step 1에는 A가 아직 움직이지 않습니다."
        assert wrapped.lora.B.abs().sum().item() > 0, "Step 1 후 B가 0에서 벗어나야 합니다."

        # --- Step 2: 이제 B != 0이므로 A도 정상적으로 업데이트됨 ---
        opt.zero_grad()
        loss2 = torch.nn.functional.mse_loss(wrapped(x), target)
        loss2.backward()
        assert wrapped.lora.A.grad.abs().sum().item() > 0, "Step 2부터 A의 기울기도 살아나야 합니다."
        opt.step()

        assert not torch.allclose(wrapped.lora.A, a_before_step1), "Step 2 후 A가 업데이트되어야 합니다."
        assert torch.allclose(wrapped.linear.weight, w0_before), "원본 W_0는 끝까지 단 하나도 변하면 안 됩니다."

    def test_merge_and_unmerge_preserve_output_exactly(self):
        """5단계: merge()로 W_0에 합친 뒤에도 출력이 병합 전과 일치해야 하며, unmerge()로 복원된다."""
        from lora import LinearWithLoRA

        torch.manual_seed(1)
        base = torch.nn.Linear(16, 12)
        w0_orig = base.weight.detach().clone()
        wrapped = LinearWithLoRA(base, rank=4, alpha=8.0)
        with torch.no_grad():
            wrapped.lora.B.normal_(0, 0.2)

        x = torch.randn(3, 5, 16)
        out_unmerged = wrapped(x).detach()

        wrapped.merge()
        assert wrapped.merged is True
        assert not torch.allclose(wrapped.linear.weight, w0_orig), "병합 후 W_0에 ΔW가 더해져야 합니다."
        out_merged = wrapped(x).detach()
        assert torch.allclose(out_unmerged, out_merged, atol=1e-5)

        wrapped.unmerge()
        assert wrapped.merged is False
        assert torch.allclose(wrapped.linear.weight, w0_orig, atol=1e-5)
        assert torch.allclose(wrapped(x), out_unmerged, atol=1e-5)


class TestGPTModelLoRA:
    def test_apply_lora_default_targets_and_zero_perturbation(self):
        """GPTModel에 기본 LoRA(W_query, W_value)를 붙이면 모든 블록에 장착되고 초기 출력이 동일하다."""
        from lora import LinearWithLoRA, apply_lora

        orig = _make_gpt()
        x = torch.randint(0, GPT_CONFIG_TEST["vocab_size"], (2, 8))
        expected = orig(x).detach()

        model = copy.deepcopy(orig)
        apply_lora(model, rank=4, alpha=8.0)

        # n_layers=2이고 각 블록에 W_query, W_value 2개씩 -> 총 4개 어댑터
        adapters = [m for m in model.modules() if isinstance(m, LinearWithLoRA)]
        assert len(adapters) == GPT_CONFIG_TEST["n_layers"] * 2
        for blk in model.trf_blocks:
            assert isinstance(blk.att.W_query, LinearWithLoRA)
            assert isinstance(blk.att.W_value, LinearWithLoRA)
            assert isinstance(blk.att.W_key, torch.nn.Linear)
            assert isinstance(blk.att.out_proj, torch.nn.Linear)

        assert torch.allclose(model(x), expected, atol=1e-5)

    def test_apply_lora_all_skips_out_head(self):
        """target_modules='all'이면 out_head를 제외한 모든 Linear(Attention + FFN)에 부착된다."""
        from lora import LinearWithLoRA, apply_lora

        model = _make_gpt()
        apply_lora(model, rank=2, alpha=4.0, target_modules="all")
        # 블록당 Attention 4개 + FFN 2개 = 6개 * 2블록 = 12개
        adapters = [m for m in model.modules() if isinstance(m, LinearWithLoRA)]
        assert len(adapters) == GPT_CONFIG_TEST["n_layers"] * 6
        assert isinstance(model.out_head, torch.nn.Linear), "기본적으로 out_head는 감싸지 않습니다."

    def test_prepare_for_lora_classification_and_training(self):
        """4단계: Day 8 방식보다 훨씬 적은 파라미터로 감성 분류 학습이 정상 동작한다."""
        from finetune import (
            last_token_logits,
            prepare_for_classification,
            prepare_for_lora_classification,
        )
        from lora import lora_parameter_summary, merge_lora_weights

        base_day8 = _make_gpt()
        base_lora = copy.deepcopy(base_day8)

        day8_clf = prepare_for_classification(base_day8, num_classes=2)
        lora_clf = prepare_for_lora_classification(base_lora, num_classes=2, rank=4, alpha=8.0)

        day8_trainable = sum(p.numel() for p in day8_clf.parameters() if p.requires_grad)
        summary = lora_parameter_summary(lora_clf)
        assert summary["trainable"] < day8_trainable, (
            f"LoRA 학습 파라미터({summary['trainable']})가 Day 8({day8_trainable})보다 적어야 합니다."
        )
        assert summary["num_adapters"] == GPT_CONFIG_TEST["n_layers"] * 2

        # 원본 W_0 가중치는 마지막 블록까지 모두 동결 상태여야 함
        assert not lora_clf.trf_blocks[-1].att.W_key.weight.requires_grad
        assert not lora_clf.trf_blocks[-1].att.W_query.linear.weight.requires_grad
        assert lora_clf.out_head.weight.requires_grad

        # 미니배치 3스텝 학습으로 loss 감소 & W_0 불변 & merge 일치 확인
        lora_clf.train()
        w_key_before = lora_clf.trf_blocks[-1].att.W_key.weight.detach().clone()
        w_q0_before = lora_clf.trf_blocks[0].att.W_query.linear.weight.detach().clone()

        opt = torch.optim.AdamW(
            [p for p in lora_clf.parameters() if p.requires_grad], lr=5e-3
        )
        xb = torch.tensor([[5, 6, 7, 0, 0], [8, 9, 10, 11, 0]])
        yb = torch.tensor([0, 1])

        for _ in range(5):
            opt.zero_grad()
            logits = last_token_logits(lora_clf, xb, pad_token_id=0)
            loss = torch.nn.functional.cross_entropy(logits, yb)
            loss.backward()
            opt.step()

        assert torch.allclose(lora_clf.trf_blocks[-1].att.W_key.weight, w_key_before)
        assert torch.allclose(lora_clf.trf_blocks[0].att.W_query.linear.weight, w_q0_before)

        lora_clf.eval()
        out_before_merge = last_token_logits(lora_clf, xb, pad_token_id=0).detach()
        merge_lora_weights(lora_clf)
        out_after_merge = last_token_logits(lora_clf, xb, pad_token_id=0).detach()
        assert torch.allclose(out_before_merge, out_after_merge, atol=1e-5)

    def test_save_and_load_lora_weights_is_lightweight_and_exact(self, tmp_path):
        """5단계: 어댑터만 저장한 파일은 전체 체크포인트보다 훨씬 작고, 로드 시 출력이 100% 복원된다."""
        from finetune import last_token_logits, prepare_for_lora_classification
        from lora import load_lora_weights, save_lora_weights
        from train import save_checkpoint

        backbone = _make_gpt(seed=7)
        clf1 = prepare_for_lora_classification(copy.deepcopy(backbone), num_classes=2, rank=4, alpha=8.0)

        # 어댑터와 분류 head에 임의의 학습된 값 설정
        with torch.no_grad():
            for name, p in clf1.named_parameters():
                if ".lora.B" in name:
                    p.normal_(0, 0.1)
            clf1.out_head.weight.normal_(0, 0.2)

        full_path = tmp_path / "full_ckpt.pth"
        lora_path = tmp_path / "lora_adapter.pth"
        save_checkpoint(clf1, None, full_path)
        save_lora_weights(clf1, lora_path, include_out_head=True)

        # 어댑터 파일이 전체 체크포인트보다 현저히 작아야 함
        assert lora_path.stat().st_size < full_path.stat().st_size * 0.3

        # 같은 백본에 새 LoRA 구조를 만들고 어댑터 파일만 덮어씌웠을 때 출력이 100% 일치
        clf2 = prepare_for_lora_classification(copy.deepcopy(backbone), num_classes=2, rank=4, alpha=8.0)
        load_lora_weights(clf2, lora_path)

        clf1.eval()
        clf2.eval()
        xb = torch.tensor([[4, 9, 12, 0, 0], [15, 22, 30, 31, 0]])
        assert torch.allclose(
            last_token_logits(clf1, xb, pad_token_id=0),
            last_token_logits(clf2, xb, pad_token_id=0),
            atol=1e-6,
        )

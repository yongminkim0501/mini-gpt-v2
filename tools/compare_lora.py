# -*- coding: utf-8 -*-
"""
선택 심화 — LoRA 원리 검증 & Day 8 감성 분류 비교 실행 스크립트.

실행 예시:
    python tools/compare_lora.py                    # 빠른 비교 (기본 SMOKE 설정)
    python tools/compare_lora.py --scale light      # LIGHT 설정 (emb_dim=128)
    python tools/compare_lora.py --epochs 3         # epoch 수 조절

출력 내용:
  [파트 1] LoRA 5단계 핵심 불변조건 실시간 확인
           - Step 0 출발점 보존 (B=0)
           - Step 1 -> Step 2 (B 먼저 깨어나고 A 따라옴, W_0 불변)
           - merge() 전/후 출력 일치 & 추론 시간 비교
           - 전체 체크포인트 vs LoRA 어댑터 파일 크기 비교
  [파트 2] Day 8 방식(마지막 블록 해동) vs LoRA(r=4, r=8, all) 감성 분류 비교표
           - data/nsmc_sentiment_*.jsonl이 있으면 실제 NSMC 리뷰 데이터 사용
           - 없으면 바로 실행 가능한 미니 한국어 감성 샘플로 자동 대체
"""
import argparse
import copy
import sys
import tempfile
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from bpe import BPETokenizer
from configs import LIGHT_CONFIG, LIGHT_DATA, SMOKE_CONFIG, SMOKE_DATA
from finetune import (
    NSMCDataset,
    calc_accuracy_loader,
    last_token_logits,
    load_sentiment_jsonl,
    prepare_for_classification,
    prepare_for_lora_classification,
    train_classifier_simple,
)
from lora import (
    LinearWithLoRA,
    apply_lora,
    load_lora_weights,
    lora_parameter_summary,
    merge_lora_weights,
    save_lora_weights,
)
from model import GPTModel
from train import load_checkpoint, save_checkpoint
from utils import get_device, set_seed


def make_fallback_sentiment_rows(n_train: int = 240, n_val: int = 80):
    """NSMC 원본 파일이 아직 다운로드되지 않았을 때 바로 돌려볼 수 있는 미니 한국어 리뷰 셋."""
    pos_templates = [
        "이 영화 정말 재미있고 감동적이다",
        "연기도 최고고 스토리도 훌륭한 명작",
        "시간 가는 줄 모르고 봤어요 강추",
        "영상미 음악 연출 모두 완벽했다",
        "다시 보고 싶은 인생 영화 추천합니다",
        "배우들 연기가 미쳤다 진짜 좋음",
    ]
    neg_templates = [
        "시간 아깝고 너무 지루한 최악의 영화",
        "스토리가 엉망이고 개연성이 하나도 없다",
        "연기도 어색하고 끝까지 보기 힘들었다",
        "돈 주고 보기 아까움 완전 실망",
        "별점 하나도 아까운 노잼 영화 비추",
        "중간에 껐어요 진짜 재미없다",
    ]
    suffixes = ["", "!", " ㅋㅋ", " ㅠㅠ", " 정말로", " 진짜", " 솔직히", " 추천", " 별로"]

    rows = []
    for i in range((n_train + n_val) // 2):
        p = pos_templates[i % len(pos_templates)] + suffixes[(i // len(pos_templates)) % len(suffixes)]
        n = neg_templates[i % len(neg_templates)] + suffixes[(i // len(neg_templates)) % len(suffixes)]
        rows.append({"text": p, "label": 1})
        rows.append({"text": n, "label": 0})
    return rows[:n_train], rows[n_train : n_train + n_val]


def demo_five_stages(cfg: dict, device: torch.device):
    """파트 1: LoRA 1~5단계 핵심 원리를 숫자로 직접 확인합니다."""
    print("=" * 72)
    print("[파트 1] LoRA 5단계 핵심 원리 실시간 확인")
    print("=" * 72)

    set_seed(42)
    base_model = GPTModel(cfg).to(device)
    base_model.eval()
    sample_x = torch.randint(4, cfg["vocab_size"], (2, 16), device=device)
    with torch.no_grad():
        base_out = base_model(sample_x)

    # 1~2단계: 장착 직후(Step 0) 출력 비교
    lora_model = copy.deepcopy(base_model)
    apply_lora(lora_model, rank=4, alpha=8.0)
    lora_model.eval()
    with torch.no_grad():
        lora_out_step0 = lora_model(sample_x)

    diff_step0 = (base_out - lora_out_step0).abs().max().item()
    summary = lora_parameter_summary(lora_model)
    print(f"1~2단계 [장착 & Step 0 출발점 보존]")
    print(f"  - 부착된 LoRA 어댑터 수: {summary['num_adapters']}개 (W_query, W_value)")
    print(f"  - 학습 파라미터: {summary['trainable']:,} / 전체 {summary['total']:,} ({summary['ratio']*100:.2f}%)")
    print(f"  - 원본 vs LoRA(Step 0) 최대 출력 차이: {diff_step0:.8f}  <- B=0이므로 정확히 0.0!")

    # 3단계: Step 1 -> Step 2 역전파 확인 (B가 먼저 깨어나고, Step 2부터 A도 학습, W_0는 불변)
    first_adapter = lora_model.trf_blocks[0].att.W_query
    assert isinstance(first_adapter, LinearWithLoRA)
    w0_before = first_adapter.linear.weight.detach().clone()
    a_before = first_adapter.lora.A.detach().clone()

    lora_model.train()
    opt = torch.optim.SGD([p for p in lora_model.parameters() if p.requires_grad], lr=0.5)
    target = torch.randint(4, cfg["vocab_size"], (2, 16), device=device)

    for step in (1, 2):
        opt.zero_grad()
        logits = lora_model(sample_x)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten())
        loss.backward()
        a_grad_norm = first_adapter.lora.A.grad.norm().item()
        b_grad_norm = first_adapter.lora.B.grad.norm().item()
        opt.step()
        print(f"3단계 [Step {step} 역전파] A grad norm = {a_grad_norm:.6f} | B grad norm = {b_grad_norm:.6f}")

    w0_diff = (first_adapter.linear.weight - w0_before).abs().max().item()
    a_diff = (first_adapter.lora.A - a_before).abs().max().item()
    print(f"  - 2스텝 후 원본 W_0 변화량: {w0_diff:.8f} (동결 유지) | A 변화량: {a_diff:.6f} (학습됨!)")

    # 5단계: merge() 전/후 출력 일치 & 추론 시간 비교 + 파일 크기 비교
    lora_model.eval()
    with torch.no_grad():
        out_before_merge = lora_model(sample_x)

    # 추론 반복 시간 측정 (병합 전)
    n_runs = 60
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = lora_model(sample_x)
    t_unmerged = (time.perf_counter() - t0) * 1000

    # 병합 수행
    merge_lora_weights(lora_model)
    with torch.no_grad():
        out_after_merge = lora_model(sample_x)
    diff_merge = (out_before_merge - out_after_merge).abs().max().item()

    # 추론 반복 시간 측정 (병합 후)
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(n_runs):
            _ = lora_model(sample_x)
    t_merged = (time.perf_counter() - t0) * 1000

    print(f"5단계 [병합 & 초경량 저장]")
    print(f"  - merge() 전 vs 후 최대 출력 차이: {diff_merge:.8f}  <- 분배법칙으로 수치 일치!")
    print(f"  - 추론 {n_runs}회 시간: 병합 전 {t_unmerged:.1f}ms -> 병합 후 {t_merged:.1f}ms")

    with tempfile.TemporaryDirectory() as tmpdir:
        full_p = Path(tmpdir) / "full.pth"
        lora_p = Path(tmpdir) / "lora_only.pth"
        save_checkpoint(lora_model, None, full_p)
        save_lora_weights(lora_model, lora_p, include_out_head=False)
        full_kb = full_p.stat().st_size / 1024
        lora_kb = lora_p.stat().st_size / 1024
        print(
            f"  - 파일 크기: 전체 모델 {full_kb:.1f} KB vs 어댑터만 {lora_kb:.1f} KB "
            f"(전체의 {lora_kb / full_kb * 100:.1f}%)"
        )


def run_comparison(scale: str, epochs: int, n_train: int, n_val: int, lr: float):
    """파트 2: 같은 백본으로 Day 8 방식 vs LoRA 방식 감성 분류를 비교합니다."""
    device = get_device()
    cfg = LIGHT_CONFIG if scale == "light" else SMOKE_CONFIG
    data_cfg = LIGHT_DATA if scale == "light" else SMOKE_DATA
    ckpt_path = ROOT / ("data/light_ckpt.pth" if scale == "light" else "data/smoke_ckpt.pth")

    demo_five_stages(cfg, device)

    print("\n" + "=" * 72)
    print(f"[파트 2] Day 8 방식 vs LoRA 감성 분류 비교 (scale={scale}, emb_dim={cfg['emb_dim']})")
    print("=" * 72)

    tok = BPETokenizer(vocab_size=data_cfg["vocab_size"]).load(ROOT / data_cfg["vocab_path"])
    pad_id = tok.get_pad_id()

    train_jsonl = ROOT / "data/nsmc_sentiment_train.jsonl"
    val_jsonl = ROOT / "data/nsmc_sentiment_val.jsonl"
    if train_jsonl.exists() and val_jsonl.exists():
        train_rows = load_sentiment_jsonl(train_jsonl, limit=n_train)
        val_rows = load_sentiment_jsonl(val_jsonl, limit=n_val)
        data_source = f"NSMC 실제 데이터 (train={len(train_rows)}, val={len(val_rows)})"
    else:
        train_rows, val_rows = make_fallback_sentiment_rows(n_train=min(n_train, 240), n_val=min(n_val, 80))
        data_source = f"미니 한국어 내장 샘플 (train={len(train_rows)}, val={len(val_rows)})"
    print(f"데이터: {data_source}")

    tr_ds = NSMCDataset(train_rows, tok, max_length=cfg["context_length"], pad_token_id=pad_id)
    va_ds = NSMCDataset(val_rows, tok, max_length=cfg["context_length"], pad_token_id=pad_id)

    # 공통 백본 로드 (체크포인트가 있으면 불러오고, 없으면 동일 시드 초기 백본 사용)
    set_seed(42)
    backbone = GPTModel(cfg).to(device)
    if ckpt_path.exists():
        load_checkpoint(backbone, None, ckpt_path, device)
        print(f"백본: 사전 학습 체크포인트 로드 ({ckpt_path.name})")
    else:
        print("백본: 체크포인트 파일이 없어 동일 시드(42) 초기화 백본으로 공정 비교")

    experiments = [
        ("Day 8 (마지막 블록 해동)", lambda m: prepare_for_classification(m, num_classes=2), False),
        ("LoRA (Q,V / r=4)", lambda m: prepare_for_lora_classification(m, num_classes=2, rank=4, alpha=8.0), True),
        ("LoRA (Q,V / r=8)", lambda m: prepare_for_lora_classification(m, num_classes=2, rank=8, alpha=16.0), True),
        (
            "LoRA (all / r=4)",
            lambda m: prepare_for_lora_classification(m, num_classes=2, rank=4, alpha=8.0, target_modules="all"),
            True,
        ),
    ]

    results = []
    for name, builder, is_lora in experiments:
        set_seed(42)
        tr_dl = DataLoader(tr_ds, batch_size=16, shuffle=True, drop_last=True)
        va_dl = DataLoader(va_ds, batch_size=32, shuffle=False)

        model = builder(copy.deepcopy(backbone)).to(device)
        total_p = sum(p.numel() for p in model.parameters())
        train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)

        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
            weight_decay=0.01,
        )

        print(f"\n--- {name} ---")
        t0 = time.perf_counter()
        train_classifier_simple(
            model,
            tr_dl,
            va_dl,
            opt,
            device,
            num_epochs=epochs,
            eval_freq=max(len(tr_dl), 1),
            eval_iter=5,
            pad_token_id=pad_id,
        )
        elapsed = time.perf_counter() - t0
        val_acc = calc_accuracy_loader(va_dl, model, device, pad_token_id=pad_id)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "weights.pth"
            if is_lora:
                save_lora_weights(model, p, include_out_head=True)
            else:
                save_checkpoint(model, None, p)
            saved_kb = p.stat().st_size / 1024

        results.append((name, train_p, total_p, val_acc * 100, elapsed, saved_kb))

    print("\n" + "=" * 72)
    print("비교 요약표")
    print("=" * 72)
    print(f"{'방식':<24} {'학습 파라미터':>16} {'비율':>7} {'Val Acc':>9} {'시간':>7} {'저장 용량':>10}")
    print("-" * 72)
    for name, tr_p, tot_p, acc, sec, kb in results:
        print(f"{name:<24} {tr_p:>8,} / {tot_p:>7,} {tr_p/tot_p*100:>6.2f}% {acc:>8.2f}% {sec:>6.2f}s {kb:>8.1f}KB")


def main():
    ap = argparse.ArgumentParser(description="LoRA 원리 확인 및 Day 8 감성 분류 비교")
    ap.add_argument("--scale", choices=["smoke", "light"], default="smoke")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--n-train", type=int, default=400)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()
    run_comparison(args.scale, args.epochs, args.n_train, args.n_val, args.lr)


if __name__ == "__main__":
    main()

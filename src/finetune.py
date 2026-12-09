"""
NSMC 감성 분류 미세 튜닝.  (교재 6장)

[학생 구현] prepare_for_classification, last_token_logits   (TODO 2개)
[제공]     데이터 준비, NSMCDataset, calc_accuracy_loader, calc_loss_batch, calc_loss_loader,
           evaluate_model, train_classifier_simple, classify_review

교재와 같은 흐름입니다. 사전 학습한 GPTModel의 out_head를 2개 class용 Linear로 바꾸고,
마지막 token 위치의 출력으로 리뷰의 감성을 분류합니다.
교재는 마지막 위치 [:, -1, :]를 쓰지만, 이 과제는 padding을 건너뛴 마지막 유효 token을 사용합니다.

NSMCDataset의 max_length는 backbone의 context_length 이하로 두세요.
position embedding은 context_length개 위치만 가지고 있습니다.
"""
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

try:
    from .lora import DEFAULT_TARGET_MODULES, apply_lora
except ImportError:
    from lora import DEFAULT_TARGET_MODULES, apply_lora


def make_sentiment_dataset(train_tsv_path, test_tsv_path=None, val_ratio=0.08,
                           seed=42, output_dir=None):
    def read(p):
        rows = []
        for line in Path(p).read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            text, label = parts[1].strip(), parts[2].strip()
            if not text or label not in ("0", "1"):
                continue
            rows.append({"text": text, "label": int(label)})
        return rows
    data = read(train_tsv_path)
    random.Random(seed).shuffle(data)
    n_val = int(len(data) * val_ratio)
    val, train = data[:n_val], data[n_val:]
    test = read(test_tsv_path) if test_tsv_path else []
    if output_dir:
        d = Path(output_dir); d.mkdir(parents=True, exist_ok=True)
        for name, rows in [("train", train), ("val", val), ("test", test)]:
            (d / f"nsmc_sentiment_{name}.jsonl").write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return train, val, test


def load_sentiment_jsonl(path, limit=None):
    """download_data.py가 만든 data/nsmc_sentiment_*.jsonl을 읽습니다."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


class NSMCDataset(Dataset):
    """교재 6.3의 SpamDataset과 같은 구조. rows는 {"text", "label"} dict의 리스트입니다."""

    def __init__(self, rows, tokenizer, max_length=None, pad_token_id=0):
        self.rows = rows
        self.encoded_texts = [tokenizer.encode(r["text"]) for r in rows]
        if max_length is None:
            self.max_length = self._longest_encoded_length()
        else:
            self.max_length = max_length
            self.encoded_texts = [t[:self.max_length] for t in self.encoded_texts]
        self.encoded_texts = [t + [pad_token_id] * (self.max_length - len(t))
                              for t in self.encoded_texts]

    def __getitem__(self, index):
        return (torch.tensor(self.encoded_texts[index], dtype=torch.long),
                torch.tensor(self.rows[index]["label"], dtype=torch.long))

    def __len__(self):
        return len(self.rows)

    def _longest_encoded_length(self):
        return max((len(t) for t in self.encoded_texts), default=1)


def prepare_for_classification(model, num_classes=2):
    """
    TODO 1 (약 6줄): 사전 학습한 GPTModel을 분류 모델로 바꿉니다.  (교재 6.5)

    1) 모든 parameter를 동결합니다 (requires_grad=False).
    2) out_head를 (emb_dim -> num_classes) Linear로 교체합니다.
       emb_dim은 기존 out_head의 입력 크기에서 얻을 수 있습니다.
       새로 만든 Linear는 기본적으로 학습 가능합니다.
    3) 마지막 TransformerBlock과 final_norm은 다시 학습 가능하게 합니다.
    4) 바뀐 model을 반환합니다.

    out_head를 교체하면 이 model로는 더 이상 다음 token을 생성할 수 없습니다.
    """
    # 1) 사전 학습된 표현을 보존하기 위해 모델의 모든 파라미터 동결
    for p in model.parameters():
        p.requires_grad = False

    # 2) out_head를 분류용 Linear(emb_dim -> num_classes)로 교체
    #    (새로 생성한 nn.Linear는 기본적으로 requires_grad=True)
    model.out_head = nn.Linear(model.out_head.in_features, num_classes)

    # 3) 분류 과제에 맞게 적응시킬 마지막 TransformerBlock만 해동
    for p in model.trf_blocks[-1].parameters():
        p.requires_grad = True

    # 4) 마지막 정규화 층(final_norm)도 함께 해동
    for p in model.final_norm.parameters():
        p.requires_grad = True

    # 5) 분류용으로 전환된 모델 반환
    return model


def prepare_for_lora_classification(
    model,
    num_classes=2,
    rank=4,
    alpha=8.0,
    target_modules=DEFAULT_TARGET_MODULES,
    dropout=0.0,
    train_final_norm=False,
):
    """
    [선택 심화 — LoRA] 사전 학습한 GPTModel을 LoRA 기반 분류 모델로 바꿉니다.

    Day 8의 prepare_for_classification()과의 차이:
      - Day 8 방식: 전체 동결 -> out_head 교체 -> 마지막 TransformerBlock + final_norm 해동
      - LoRA 방식 : 전체 동결 -> out_head 교체 -> 모든 블록의 지정 Linear(기본 W_query, W_value)에
                    작은 우회 길(A, B)을 부착해 어댑터 + out_head만 학습

    Args:
        model:            사전 학습된 GPTModel
        num_classes:      분류 클래스 수 (NSMC 감성 분류는 2)
        rank:             LoRA 저랭크 차원 r (기본 4)
        alpha:            LoRA 스케일링 계수 (실제 배율 = alpha / rank, 기본 8.0)
        target_modules:   어댑터를 붙일 Linear 이름 목록 또는 "all"
        dropout:          LoRA 입력 dropout 비율 (기본 0.0)
        train_final_norm: True이면 final_norm도 함께 학습 가능하게 해동 (기본 False)

    Returns:
        LoRA와 분류용 out_head가 장착된 model
    """
    # 1) 사전 학습된 원본 가중치(W_0)를 마지막 블록까지 전부 동결
    for p in model.parameters():
        p.requires_grad = False

    # 2) out_head를 분류용 Linear(emb_dim -> num_classes)로 교체 (기존 device/dtype 유지)
    #    새로 생성한 nn.Linear는 기본적으로 requires_grad=True
    old_head = model.out_head
    model.out_head = nn.Linear(old_head.in_features, num_classes).to(
        device=old_head.weight.device, dtype=old_head.weight.dtype
    )

    # 3) 모든 블록의 지정된 Linear(기본: W_query, W_value) 옆에 LoRA 어댑터(A, B) 부착
    #    이미 1)에서 원본을 동결했고 2)의 out_head는 학습 가능 상태로 유지해야 하므로 freeze_base=False
    apply_lora(
        model,
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
        dropout=dropout,
        freeze_base=False,
        exclude_modules=("out_head",),
    )

    # 4) 선택 옵션: 필요 시 마지막 정규화 층(final_norm)도 함께 해동
    if train_final_norm:
        for p in model.final_norm.parameters():
            p.requires_grad = True

    return model


def last_token_logits(model, input_batch, pad_token_id=0):
    """
    TODO 2 (약 4줄): 각 샘플의 마지막 유효(non-pad) 위치의 logits를 반환합니다.

            단계                                          기대 shape
        1) model 출력                                    logits  (B, T, num_classes)
        2) 샘플마다 padding이 아닌 마지막 유효 위치        last    (B,)
           padding은 문장 오른쪽에 붙어 있습니다.
           모든 token이 pad인 샘플은 위치 0을 사용합니다.
        3) 샘플마다 last 위치의 logits만 선택             (B, num_classes)

    왜 "마지막" 위치인가:
        GPT는 causal이라 위치 i는 0..i만 봅니다.
        따라서 문장 전체를 본 유일한 위치가 마지막 유효 token입니다.

    왜 교재의 [:, -1, :]를 쓰지 않는가:
        뒤쪽이 <pad>로 채워져 있으면 padding 자리를 읽게 됩니다.
        같은 문장인데 padding 길이만 달라도 결과가 바뀝니다. 테스트가 이걸 잡습니다.
    """

    # 1) 모델 순전파: 각 토큰 위치별 클래스 점수 산출 (B, T, num_classes)
    logits = model(input_batch)

    # 2) 샘플마다 padding이 아닌 유효 토큰 개수 계산 (오른쪽 padding 가정) (B,)
    lengths = (input_batch != pad_token_id).sum(dim=1)

    # 3) 마지막 유효 토큰의 인덱스 계산 (모든 토큰이 pad면 -1 대신 0 사용) (B,)
    last = (lengths - 1).clamp(min=0)

    # 4) 배치 인덱싱용 행 번호 [0, 1, ..., B-1]을 logits와 같은 device에 생성 (B,)
    B = logits.shape[0]
    batch_idx = torch.arange(B, device=logits.device)

    # 5) 각 샘플의 마지막 유효 위치 logits만 선택해 반환 (B, num_classes)
    return logits[batch_idx, last]


def calc_accuracy_loader(data_loader, model, device, num_batches=None, pad_token_id=0):
    model.eval()
    correct_predictions, num_examples = 0, 0
    if num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            input_batch, target_batch = input_batch.to(device), target_batch.to(device)
            with torch.no_grad():
                logits = last_token_logits(model, input_batch, pad_token_id)
            predicted_labels = torch.argmax(logits, dim=-1)
            num_examples += predicted_labels.shape[0]
            correct_predictions += (predicted_labels == target_batch).sum().item()
        else:
            break
    return correct_predictions / max(num_examples, 1)


def calc_loss_batch(input_batch, target_batch, model, device, pad_token_id=0):
    input_batch, target_batch = input_batch.to(device), target_batch.to(device)
    logits = last_token_logits(model, input_batch, pad_token_id)
    return torch.nn.functional.cross_entropy(logits, target_batch)


def calc_loss_loader(data_loader, model, device, num_batches=None, pad_token_id=0):
    total_loss = 0.0
    if len(data_loader) == 0:
        return float("nan")
    elif num_batches is None:
        num_batches = len(data_loader)
    else:
        num_batches = min(num_batches, len(data_loader))
    for i, (input_batch, target_batch) in enumerate(data_loader):
        if i < num_batches:
            loss = calc_loss_batch(input_batch, target_batch, model, device, pad_token_id)
            total_loss += loss.item()
        else:
            break
    return total_loss / num_batches


def evaluate_model(model, train_loader, val_loader, device, eval_iter, pad_token_id=0):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, eval_iter, pad_token_id)
        val_loss = calc_loss_loader(val_loader, model, device, eval_iter, pad_token_id)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(model, train_loader, val_loader, optimizer, device, num_epochs,
                            eval_freq, eval_iter, pad_token_id=0):
    """교재 6.7의 분류 미세 튜닝 루프.
    반환: (train_losses, val_losses, train_accs, val_accs, examples_seen)"""
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    examples_seen, global_step = 0, -1

    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device, pad_token_id)
            loss.backward()
            optimizer.step()
            examples_seen += input_batch.shape[0]
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter, pad_token_id)
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, Val loss {val_loss:.3f}")

        train_accuracy = calc_accuracy_loader(train_loader, model, device, eval_iter, pad_token_id)
        val_accuracy = calc_accuracy_loader(val_loader, model, device, eval_iter, pad_token_id)
        print(f"Training accuracy: {train_accuracy*100:.2f}% | "
              f"Validation accuracy: {val_accuracy*100:.2f}%")
        train_accs.append(train_accuracy)
        val_accs.append(val_accuracy)

    return train_losses, val_losses, train_accs, val_accs, examples_seen


def classify_review(text, model, tokenizer, device, max_length=None, pad_token_id=0):
    """교재 6.8. 리뷰 하나를 "긍정" 또는 "부정"으로 분류합니다."""
    model.eval()
    input_ids = tokenizer.encode(text)
    supported_context_length = model.pos_emb.weight.shape[0]
    if max_length is None:
        max_length = supported_context_length
    input_ids = input_ids[:min(max_length, supported_context_length)]
    input_ids += [pad_token_id] * (max_length - len(input_ids))
    input_tensor = torch.tensor(input_ids, device=device).unsqueeze(0)
    with torch.no_grad():
        logits = last_token_logits(model, input_tensor, pad_token_id)
    predicted_label = torch.argmax(logits, dim=-1).item()
    return "긍정" if predicted_label == 1 else "부정"

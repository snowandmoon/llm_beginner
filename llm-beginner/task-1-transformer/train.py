import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import json
from pathlib import Path
from src.model import TransformerClassifier, build_tokenizer, tokenize_fn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 数据集封装
class ChnSentiDataset(Dataset):
    def __init__(self, parquet_path, tokenizer, max_len=128):
        self.df = pd.read_parquet(parquet_path)
        self.tok = tokenizer
        self.max_len = max_len
    def __len__(self):
        return len(self.df)
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        text = row["text"]
        label = int(row["label"])
        ids = tokenize_fn(text, self.tok, self.max_len)
        pad_mask = (ids == 0) # True=PAD
        return ids, pad_mask, torch.tensor(label)

def train():
    # 超参
    d_model=256; n_heads=8; n_layers=4; lr=5e-4; batch=32; epochs=5; max_len=128
    # 构建分词器
    tok = build_tokenizer("data/train.parquet", vocab_size=8000)
    vocab_size = tok.get_vocab_size()
    # 数据集
    train_ds = ChnSentiDataset("data/train.parquet", tok, max_len)
    dev_ds = ChnSentiDataset("data/validation.parquet", tok, max_len)
    train_loader = DataLoader(train_ds, batch_size=batch, shuffle=True)
    dev_loader = DataLoader(dev_ds, batch_size=batch, shuffle=False)
    # 模型
    model = TransformerClassifier(vocab_size, d_model, n_heads, n_layers, ff_hidden=256).to(DEVICE)
    loss_fn = nn.CrossEntropyLoss()
    opt = AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    scheduler = CosineAnnealingLR(opt, T_max=epochs)
    best_acc = 0.0
    # 训练循环
    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for ids, pad_mask, lab in train_loader:
            ids, pad_mask, lab = ids.to(DEVICE), pad_mask.to(DEVICE), lab.to(DEVICE)
            logits, _ = model(ids, pad_mask)
            loss = loss_fn(logits, lab)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        scheduler.step()
        # 验证
        model.eval()
        correct = 0; total = 0
        with torch.no_grad():
            for ids, pad_mask, lab in dev_loader:
                ids, pad_mask, lab = ids.to(DEVICE), pad_mask.to(DEVICE), lab.to(DEVICE)
                logits, _ = model(ids, pad_mask)
                pred = torch.argmax(logits, dim=-1)
                correct += (pred == lab).sum().item()
                total += lab.size(0)
        dev_acc = correct / total
        print(f"Epoch{ep+1} loss:{total_loss/len(train_loader):.4f} dev_acc:{dev_acc:.4f}")
        # 保存最优权重 ckpt/best.pt
        if dev_acc > best_acc:
            best_acc = dev_acc
            torch.save({
                "state_dict": model.state_dict(),
                "config":{"d_model":d_model,"n_heads":n_heads,"n_layers":n_layers},
                "best_acc": best_acc
            }, "ckpt/best.pt")
    # 输出自检结果 result.json
    res = {"classifier_accuracy": float(best_acc)}
    with open("eval/result.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"训练完成，最优dev acc={best_acc:.4f}，结果写入eval/result.json")

if __name__ == "__main__":
    train()

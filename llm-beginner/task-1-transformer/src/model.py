import torch
import torch.nn as nn
import torch.nn.functional as F
from src.block import TransformerBlock
from tokenizers import Tokenizer, trainers, models, pre_tokenizers
from pathlib import Path

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 绝对位置编码
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=512, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pos = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        T = x.size(1)
        x = x + self.pe[:T, :].unsqueeze(0)
        return self.dropout(x)

class TransformerClassifier(nn.Module):
    def __init__(
        self, vocab_size, d_model=256, n_heads=8, n_layers=4,
        ff_hidden=256, num_classes=2, max_len=512, dropout=0.1
    ):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, max_len, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_hidden, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.cls_head = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, padding_mask):
        B, T = input_ids.shape
        # d_model是普通int，直接算数运算，不生成tensor
        scale = self.d_model ** 0.5
        x = self.emb(input_ids) * scale
        x = self.pe(x)
        # 构建自注意力mask (B,T,T)
        attn_mask = None
        if padding_mask is not None:
            attn_mask = padding_mask.unsqueeze(1).unsqueeze(2) # (B,1,1,T) 广播 (B,H,T,T)
        attn_weights_list = []
        for blk in self.blocks:
            x, attn_w = blk(x, attn_mask)
            attn_weights_list.append(attn_w)
        x = self.norm(x)
        # CLS 池化：取第0位token
        cls_feat = x[:, 0, :]
        logits = self.cls_head(cls_feat)
        return logits, attn_weights_list

# 训练分词器 & tokenize_fn
def build_tokenizer(data_path="data/train.parquet", vocab_size=8000):
    import pandas as pd
    df = pd.read_parquet(data_path)
    texts = df["text"].tolist()
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=["[PAD]", "[CLS]", "[SEP]"])
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.save("eval/tokenizer.json")
    return tokenizer

def tokenize_fn(text, tokenizer, max_len=128):
    """输入单句str，输出一维LongTensor (T,)，带[CLS]前缀"""
    enc = tokenizer.encode("[CLS] " + text)
    ids = enc.ids[:max_len]
    if len(ids) < max_len:
        ids += [0]*(max_len - len(ids))
    return torch.LongTensor(ids)

# 任务约定工厂函数 load_for_eval
def load_for_eval(ckpt_path, device):
    import torch
    from .model import TransformerClassifier
    ckpt = torch.load(ckpt_path, map_location=device)
    # ⚠️必须和训练时词表大小一致，报错看出是8000，不是21128
    VOCAB_SIZE = 8000
    model = TransformerClassifier(
        vocab_size=VOCAB_SIZE,
        d_model=256,
        n_heads=8,
        n_layers=4
    )
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()
    return model

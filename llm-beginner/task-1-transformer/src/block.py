import torch
import torch.nn as nn
from src.attention import MultiHeadAttention

class FeedForward(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(d_model, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x):
        return self.fc2(self.dropout(self.act(self.fc1(x))))

class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, ff_hidden, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = FeedForward(d_model, ff_hidden, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # 多头自注意力 + 残差
        attn_x, attn_weight = self.attn(q_in=self.norm1(x), k_in=self.norm1(x), v_in=self.norm1(x), mask=mask)
        x = x + self.drop1(attn_x)
        # FFN + 残差
        ffn_x = self.ffn(self.norm2(x))
        x = x + self.drop2(ffn_x)
        return x, attn_weight

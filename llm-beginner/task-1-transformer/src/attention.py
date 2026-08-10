import torch
import torch.nn as nn
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    输入形状: Q/K/V = (B, H, T, d_k)
    mask: 广播至(B,H,T,T), True代表需要mask掉的位置
    返回: attn_out (B,H,T,d_k), attn_weight (B,H,T,T)
    """
    d_k = Q.size(-1)
    # 关键：构造与Q同设备、同dtype的张量，再做sqrt
    dk_tensor = torch.tensor(d_k, dtype=Q.dtype, device=Q.device)
    attn_score = torch.matmul(Q, K.transpose(-2, -1)) / torch.sqrt(dk_tensor)
    
    if mask is not None:
        # fp16安全mask填充值，非原地masked_fill
        attn_score = attn_score.masked_fill(mask, -1e9)
    attn_weight = F.softmax(attn_score, dim=-1)
    attn_out = torch.matmul(attn_weight, V)
    return attn_out, attn_weight

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model必须能被头数整除"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        # QKV 投影
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        # 输出融合投影
        self.w_o = nn.Linear(d_model, d_model)

    def forward(self, q_in, k_in, v_in, mask=None):
        B, T_q, _ = q_in.shape
        B, T_k, _ = k_in.shape
        # 投影 + 分头 (B,T,d_model) -> (B,H,T,d_k)
        Q = self.w_q(q_in).view(B, T_q, self.n_heads, self.d_k).permute(0, 2, 1, 3).contiguous()
        K = self.w_k(k_in).view(B, T_k, self.n_heads, self.d_k).permute(0, 2, 1, 3).contiguous()
        V = self.w_v(v_in).view(B, T_k, self.n_heads, self.d_k).permute(0, 2, 1, 3).contiguous()
        # 缩放点积注意力
        attn_out, attn_weight = scaled_dot_product_attention(Q, K, V, mask)
        # 拼接多头 (B,H,T,d_k) -> (B,T,d_model)
        attn_out = attn_out.permute(0, 2, 1, 3).contiguous().view(B, T_q, self.d_model)
        out = self.w_o(attn_out)
        return out, attn_weight

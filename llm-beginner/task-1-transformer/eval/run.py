# eval/run.py 文件最顶部添加下面三行
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent)) # 把/kaggle/working加入python路径

# 再写原来的导入语句
from src.attention import scaled_dot_product_attention

import torch
import torch.nn.functional as F
from src.attention import scaled_dot_product_attention
from src.model import load_for_eval
import json
import numpy as np

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def test_attention_correctness():
    """M1：和官方F.scaled_dot_product_attention误差<1e-5"""
    B, H, T, dk = 2, 4, 16, 32
    Q = torch.randn(B,H,T,dk)
    K = torch.randn(B,H,T,dk)
    V = torch.randn(B,H,T,dk)
    mask = torch.zeros(B,1,T,T, dtype=torch.bool)
    mask[:,:,10:,:] = True
    my_out, _ = scaled_dot_product_attention(Q,K,V,mask)
    # 官方实现
    mask_flat =(~mask).expand(B,H,T,T)
    
    official_out = F.scaled_dot_product_attention(
    Q, K, V, 
    attn_mask=mask_flat,
    dropout_p=0.0,        # 关键！显式关闭dropout
    is_causal=False
    )
    
    # --------修复维度问题--------
    # valid_attn_mask [B,H,T,T]，在T×T维度标记哪些位置有效
    valid_attn_mask = (~mask).expand(B, H, T, T)
    # 对每个token行，只要该行至少有1个有效key，这一行输出就参与误差计算
    row_valid = valid_attn_mask.any(dim=-1)   # [B,H,T]
    # 把行有效标记扩展到dk特征维度
    valid_mask = row_valid.unsqueeze(-1).expand_as(my_out) # [B,H,T,dk]

    diff = torch.abs(my_out - official_out)
    err = torch.max(diff[valid_mask]).item()
    
    print(f"attention_correctness max error: {err:.8f}")
    print("my_out",my_out[0,0,0,:10])
    print("official_out",official_out[0,0,0,:10])
    return err < 1e-5

def test_causal_mask():
    """M4：因果mask，修改未来V不影响历史输出"""
    B,H,T,dk = 1,1,8,16
    Q=torch.randn(B,H,T,dk)
    K=torch.randn(B,H,T,dk)
    V=torch.randn(B,H,T,dk)
    # 上三角causal mask
    causal_mask = torch.triu(torch.ones(T,T, dtype=torch.bool), diagonal=1).unsqueeze(0).unsqueeze(0)
    out1, _ = scaled_dot_product_attention(Q,K,V,causal_mask)
    # 修改未来位置V
    V2 = V.clone()
    V2[:,:,4:,:] += 100.0
    out2, _ = scaled_dot_product_attention(Q,K,V2,causal_mask)
    # 前4位输出必须完全一致
    diff = torch.max(torch.abs(out1[:,:,:4,:] - out2[:,:,:4,:])).item()
    print(f"causal_mask history diff: {diff:.8f}")
    return diff < 1e-6

def test_classifier_acc():
    """M3 读取训练生成的result.json"""
    with open("eval/result.json","r",encoding="utf-8") as f:
        data = json.load(f)
    acc = data["classifier_accuracy"]
    print(f"classifier dev acc: {acc:.4f}")
    return acc >= 0.80

if __name__ == "__main__":
    res = {}
    res["attention_correctness"] = test_attention_correctness()
    res["causal_mask"] = test_causal_mask()
    res["classifier_accuracy"] = test_classifier_acc()
    print("\n==== 自检汇总 ====")
    for k,v in res.items():
        print(f"{k}: {'PASS' if v else 'FAIL'}")
    with open("eval/result.json","w",encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

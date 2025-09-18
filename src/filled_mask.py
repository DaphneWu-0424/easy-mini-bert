import torch
from pathlib import Path
from glob import glob
from typing import List
from .config import Config
from .tokenizer_wp import WPTokenizer, ID_MASK
from .model import MiniBertForMLM

@torch.no_grad()
def fill_mask(text:str, top_k:int = 5, ckpt_path:str | None  = None):
    cfg = Config()
    device = "cuda" if (torch.cuda.is_available() and cfg.device == "cuda") else "cpu"
    tok = WPTokenizer(cfg.tok_path)
    cfg.vocab_size = tok.vocab_size

    if ckpt_path is None:
        cands = glob("tb_logs/**/checkpoints/*.ckpt", recursive=True)
        assert cands, "no ckpt found"
        ckpt_path = max(cands, key = lambda s:Path(s).stat().st_mtime)
    sd = torch.load(ckpt_path, map_location=device)["state_dict"]

    model = MiniBertForMLM(cfg).to(device).eval()
    model.load_state_dict(sd, strict=True)

    ids = tok.encode_ids(text, add_specials=True)
    x = torch.tensor(ids, dtype = torch.long, device=device).unsqueeze(0)
    attn = (x != tok.id_pad).long()
    seg = torch.zeros_like(x)
    logits = model(x, attn, seg)[0]

    masks = (x[0] == tok.id_mask).nonzero(as_tuple = False).view(-1).tolist()
    # x[0]取出第一个样本，即唯一的句子序列，形状为(seq_len,)
    # x[0] == tok.id_mask将序列中的每个token ID与[MASK]的ID（tok.id_mask）进行比较
    # nonzero() 返回所有非零（即True）元素的索引
    # 获取输入文本中所有[MASK] token的位置索引
    out = []
    for pos in masks:
        scores = logits[pos]
        topk = torch.topk(scores, k = min(top_k, scores.size(0)))
        tokens = [tok.tok.id_to_token(i) for i in topk.indices.tolist()]
        out.append((pos, list(zip(tokens, topk.values.tolist()))))
    return out

if __name__ == "__main__":
    for pos, cand in fill_mask("The future of [MASK] will be bright."):
        print(f"[pos={pos}]", ", ".join([f"{t}:{s:.2f}" for t,s in cand]))


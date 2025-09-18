import pytorch_lightning as pl
import torch
from pathlib import Path
from glob import glob
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from .config import Config
from .tokenizer_wp import WPTokenizer, train_wordpiece
from .data_cls import ClsDataModule
from .model_cls import MiniBertForSequenceClassification

def _find_mlm_ckpt() -> Path | None:
    '''
    自动寻找一个包含 MLM 头键（mlm_dense）的 ckpt，基本可认为是预训练权重。
    '''
    base = Path("tb_logs/minibert/version_10/checkpoints")
    if not base.exists():
        print(f"[warn]{base}不存在")
        return None
    
    cands = sorted(base.glob("*.ckpt"), key=lambda p: p.stat().st_mtime, reverse=True)
    for p in cands:
        try:
            try:
                sd = torch.load(p, map_location="cpu", weights_only=True)
            except TypeError:
                sd = torch.load(p, map_location="cpu")
            state = sd.get("state_dict", sd)

            # 以是否含有 MLM 头判断是不是预训练权重
            has_mlm = any(k.startswith("mlm_dense") or ".mlm_dense." in k for k in state.keys())

            if has_mlm:
                print(f"[ok] found MLM ckpt: {p}")
                return p
        except Exception as e:
            print(f"[skip] 读取 {p} 失败：{e}")
    
    print(f"[warn] {base} 下未找到带 mlm_dense 的 ckpt")
    return None


def load_mlm_encoder_into_classifier(cls_model, mlm_ckpt:str):
    """
    只迁移编码器参数：
    - state_dict 里MLM 模型里编码器前缀是 'bert.'
    - 分类模型里编码器前缀是 'encoder.'
    其余（MLM 头/分类头）不加载
    """
    device = next(cls_model.parameters()).device
    
    sd = torch.load(mlm_ckpt, map_location=device)
    state = sd.get("state_dict", sd)


    # 先收集分类模型当前形状
    cur = cls_model.state_dict()

    def maybe_copy(key_src, key_dst, allow_shape_mismatch=False):
        if key_src not in state:
            return False, f"miss {key_src}"
        
        src = state[key_src]
        if key_dst not in cur:
            return False, f"skip {key_dst} (not in cls model)"
        
        dst = cur[key_dst]
        if src.shape == dst.shape:
            cur[key_dst] = src
            return True, "ok"
        
        if allow_shape_mismatch:
            # 仅支持 [vocab, d] 或 [1, T, d] 这种易处理的嵌入
            if src.ndim == 2 and dst.ndim == 2 and src.shape[1] == dst.shape[1]:
                # 词表大小不同：取公共部分
                n = min(src.shape[0], dst.shape[0])
                buf = dst.clone()
                buf[:n] = src[:n]
                cur[key_dst] = buf
                return True, f"partial copy {n}/{dst.shape[0]}"
            if src.ndim == 3 and dst.ndim == 3 and src.shape[0] == dst.shape[0] and src.shape[2] == dst.shape[2]:
                # 位置嵌入：[1, T, d]；按长度裁剪/补零
                T = min(src.shape[1], dst.shape[1])
                buf = dst.clone()
                buf[:, :T] = src[:, :T]
                # 如果目标更长，剩余部分保持初始化（也可重复/插值，这里从简）
                cur[key_dst] = buf
                return True, f"pos-emb copy {T}/{dst.shape[1]}"
        return False, f"shape mismatch {tuple(src.shape)} -> {tuple(dst.shape)}"
    
    loaded, notes = 0, []

    # 1) 逐个把 'bert.' → 'encoder.' 的键搬过来
    for k, v in state.items():
        if k.startswith("bert."):
            k_dst = k.replace("bert.", "encoder.", 1)
        elif k.startswith("encoder."):
            k_dst = k  # 兼容你可能已经用 'encoder.' 保存
        else:
            continue

        allow = False

        # 对嵌入层放宽限制：tok_emb.weight / pos_emb.weight / seg_emb.weight
        if any(s in k_dst for s in ["tok_emb.weight", "pos_emb.weight", "seg_emb.weight"]):
            allow = True
        ok, msg = maybe_copy(k, k_dst, allow_shape_mismatch=allow)
        if ok:
            loaded += 1
        else:
            notes.append(f"[skip] {k} -> {k_dst}: {msg}")
    
    # 2) load_state_dict（strict=False，保留分类头随机初始化）
    missing, unexpected = cls_model.load_state_dict(cur, strict=False)

    print(f"[init] encoder loaded from MLM: {mlm_ckpt}  (copied {loaded} tensors)")
    if notes:     print("\n".join(notes[:6] + (["..."] if len(notes) > 6 else [])))
    if missing:   print("[init] missing keys:", missing[:6], "..." if len(missing) > 6 else "")
    if unexpected:print("[init] unexpected keys:", unexpected[:6], "..." if len(unexpected) > 6 else "")




def main():
    cfg = Config()
    pl.seed_everything(cfg.seed, workers=True)

    if not Path(cfg.tok_path).exists():
        print("[WP] training tokenizer for CLS task...")
        train_wordpiece(cfg.data_path, cfg.tok_path, vocab_size=cfg.vocab_size, lowercase=cfg.lower_case)
    tok = WPTokenizer(cfg.tok_path)
    cfg.vocab_size = tok.vocab_size # 用实际的词汇表大小更新

    train_csv = "data/cls_train.csv"
    val_csv = "data/cls_val.csv"
    dm = ClsDataModule(tok, cfg, train_csv, val_csv)

    # 创建分类模型实例

    model = MiniBertForSequenceClassification(cfg, num_labels=2, cls_dropout=0.3, freeze_encoder=True)

    mlm_ckpt = Path(r"C:\Users\yitia\Desktop\academic\ai\mini_bert\tb_logs\minibert\version_10\checkpoints\last.ckpt")
    assert mlm_ckpt is not None, "没有找到 MLM 预训练 ckpt，请先跑一次 minibert 预训练。"
    load_mlm_encoder_into_classifier(model, str(mlm_ckpt))


    # 模型检查点回调
    ckpt_cb = ModelCheckpoint(save_last=True, save_top_k=1, monitor="val_acc", mode = "max",
                              filename="best-{val_acc:.3f}-{step}") # 最大化监控指标
    lr_cb = LearningRateMonitor(logging_interval="step")
    tb = TensorBoardLogger("tb_logs", "minibert_cls")
    
    model.hparams.cfg.lr = 1e-3  #  第一阶段 lr 调大
    trainer1 = pl.Trainer(
        max_steps=2000,
        accelerator="gpu" if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else None,
        gradient_clip_val= cfg.max_grad_norm,
        log_every_n_steps=10,
        check_val_every_n_epoch=1, # 每个epoch验证一次
        num_sanity_val_steps=0, # 跳过初始验证检查
        callbacks=[ckpt_cb, lr_cb], # 使用的回调函数
        logger=tb, # 使用的日志记录器
    )
    trainer1.fit(model, datamodule=dm)
    

    # 第二阶段：解冻 + 小 lr 微调 
    for p in model.encoder.parameters():
        p.requires_grad = True
    model.hparams.cfg.lr = 1e-5 # 小学习率

    trainer2 = pl.Trainer(max_steps=cfg.steps,
                         accelerator="gpu" if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu",
                         devices=1,
                         precision="16-mixed" if torch.cuda.is_available() else None,
                         gradient_clip_val= cfg.max_grad_norm,
                         log_every_n_steps=10,
                         check_val_every_n_epoch=1, # 每个epoch验证一次
                         num_sanity_val_steps=0, # 跳过初始验证检查
                         callbacks=[ckpt_cb, lr_cb], # 使用的回调函数
                         logger=tb, # 使用的日志记录器
        )
    trainer2.fit(model, datamodule=dm)

if __name__ == "__main__":
    main()
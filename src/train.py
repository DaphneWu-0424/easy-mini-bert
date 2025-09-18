from pathlib import Path
from glob import glob
import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import LearningRateMonitor
from .config import Config
from .tokenizer_wp import WPTokenizer, train_wordpiece
from .data_mlm import MLMDataModule
from .model import MiniBertForMLM

def _auto_find_ckpt():
    last = glob("lightning_logs/**/checkpoints/last.ckpt", recursive=True)
    if last:
        last = sorted(last, key=lambda s:Path(s).stat().st_time)[-1]
        return Path(last)
    any_ckpt = glob("lightning_logs/**/checkpoints/*.ckpt", recursive=True)
    if any_ckpt:
        any_ckpt = sorted(any_ckpt, key=lambda s: Path(s).stat().st_mtime)[-1]
        return Path(any_ckpt)
    return None

def main():
    cfg = Config()
    pl.seed_everything(cfg.seed, workers=True)

    # tokenizer
    if not Path(cfg.tok_path).exists():
        print("[WP] training tokenizer...")
        train_wordpiece(cfg.data_path, cfg.tok_path, vocab_size=cfg.vocab_size, lowercase=cfg.lower_case)
    tok = WPTokenizer(cfg.tok_path)
    cfg.vocab_size = tok.vocab_size  # 以实际 vocab_size 覆盖

    
    dm = MLMDataModule(cfg.tok_path, cfg)
    model = MiniBertForMLM(cfg)

    ckpt_cb = ModelCheckpoint(
        save_last=True, save_top_k=1, monitor="val_loss", mode = "min",
        filename="best-{val_loss:.3f}-{step}", every_n_train_steps=2000
    )

    tb_logger = TensorBoardLogger(save_dir="tb_logs", name = "minibert")
    lr_cb = LearningRateMonitor(logging_interval="step")
    tb_logger.log_hyperparams(cfg.__dict__)

    trainer = pl.Trainer(
        max_steps=cfg.steps,
        accelerator="gpu" if (cfg.device=="cuda" and torch.cuda.is_available())else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else None,
        gradient_clip_val=cfg.max_grad_norm,
        log_every_n_steps=10,
        val_check_interval=cfg.eval_every,
        num_sanity_val_steps=0,
        limit_val_batches=200,
        callbacks=[ckpt_cb, lr_cb],
        logger=tb_logger,
    )

    ckpt_path = _auto_find_ckpt() if cfg.auto_resume else None
    trainer.fit(model, datamodule=dm, ckpt_path=str(ckpt_path)if ckpt_path else None)

if __name__ == "__main__":
    main()
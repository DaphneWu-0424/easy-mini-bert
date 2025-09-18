import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import Config
from .tokenizer_wp import ID_PAD
import pytorch_lightning as pl

class MiniBertEncoder(nn.Module):
    def __init__(self, cfg:Config):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model, padding_idx=ID_PAD)
        self.pos_emb = nn.Embedding(cfg.max_seq_len, cfg.d_model)
        self.seg_emb = nn.Embedding(2, cfg.d_model) # token_type_ids: 0/1
        enc_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_mlp,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_layers)
        self.ln = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, input_ids:torch.Tensor, attention_mask:torch.Tensor, token_type_ids:torch.Tensor):
        batch_size, seq_len = input_ids.shape
        pos = torch.arange(seq_len, device=input_ids.device)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)[None, :, :] + self.seg_emb(token_type_ids)
        x = self.drop(x)
        # 将 attention_mask 转成 Transformer 需要的 key_padding_mask / attn_mask
        # 这里使用 key_padding_mask：True 表示需要 mask 的位置
        key_padding_mask = ~attention_mask.bool() # ~表示取反运算，此时原来[PAD]位置的0转换为1，再经过转Bool这一道变成True，表示需要被遮住的部分
        x = self.encoder(x, src_key_padding_mask = key_padding_mask)
        x = self.ln(x)
        return x # (batch_size, seq_len, d_model)
    

class MiniBertForMLM(pl.LightningModule):
    def __init__(self, cfg:Config):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.bert = MiniBertEncoder(cfg) # bert是一个Encoder实例对象
        # MLM 头（权重共享）：dense+gelu+LayerNorm 然后投影到词表
        self.mlm_dense = nn.Linear(cfg.d_model, cfg.d_model)
        self.mlm_ln = nn.LayerNorm(cfg.d_model)
        self.tie_weight = True
        self.cls_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
    
    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.bert(input_ids, attention_mask, token_type_ids)
        z = self.mlm_ln(F.gelu(self.mlm_dense(h)))
        if self.tie_weight:
            logits = F.linear(z, self.bert.tok_emb.weight)
        else:
            logits = self.cls_head(z)
        return logits
    
    def training_step(self, batch, _):
        x, attn, seg, y = batch # 大小都是(batch_size, seq_len)
        '''
        在 MLM 中，只有被掩码的位置在 y 中有真实的 token ID，其他位置被标记为 -100（表示忽略）
        y.ne(-100) 返回一个布尔张量，其中 True 表示该位置是被掩码的位置
        '''
        logits = self(x, attn, seg) # 对应forward里面的三个参数, logits形状为(batch_size, seq_len, vocab_size)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        # 计算masked位置的预测准确率
        with torch.no_grad():
            mask = y.ne(-100)
            if mask.any():
                pred = logits.argmax(-1) # preds形状为(batch_size, seq_len)，包含batch里面每个序列，每个序列上每个位置的token ID
                correct = (pred[mask] == y[mask]).float().mean()
                self.log("train_mlm_acc", correct, prog_bar=True, on_step=True, on_epoch=False)
        return loss
    
    def validation_step(self, batch, _):
        x, attn, seg, y = batch
        logits = self(x, attn, seg)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        self.log("val_loss", loss, prog_bar=True)
        mask = y.ne(-100)
        if mask.any():
            pred = logits.argmax(-1)
            correct = (pred[mask] == y[mask]).float().mean()
            self.log("val_mlm_acc", correct, prog_bar=True)
    
    # 线性warmup和线性衰减
    def _lr_lambda(self, step):
        if step < self.cfg.warmup_steps:
            return (step + 1) / max(1, self.cfg.warmup_steps)
        total = max(1, self.cfg.steps)
        p = (total - step) / total
        return max(0.0, p)


    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr = self.cfg.lr, weight_decay=self.cfg.weight_decay)
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=self._lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
    
        
        
    
    def on_train_batch_end(self, outputs, batch, batch_idx):
        '''
        记录当前学习率到tensorboard
        '''
        if self.trainer is None or not self.trainer.logger:
            return 
        
        opt = self.trainer.optimizers[0] if self.trainer.optimizers else None
        if opt is not None and "lr" in opt.param_groups[0]:
            lr = opt.param_groups[0]["lr"]

            tb = getattr(self.logger, "experiment", None)
            if tb is not None:
                tb.add_scalar("lr", lr, self.global_step)
    

    def on_after_backward(self):
        '''
        每隔 N 步记录一次梯度与权重直方图
        '''
        N = 500
        if self.trainer is not None or not self.trainer.logger:
            return
        if self.global_step % N != 0 or self.global_step == 0:
            return
        tb = getattr(self.logger, "experiment", None)
        if tb is None:
            return
        
        for name, p in self.named_parameters():
            if p is None:
                continue

            # 权重直方图
            tb.add_histogram(f"weights/{name}", p.detach(), self.global_step)
            # 梯度直方图（有梯度时再写）
            if p.grad is not None:
                tb.add_histogram(f"grads/{name}", p.grad.detach(), self.global_step)
            
    

        
    

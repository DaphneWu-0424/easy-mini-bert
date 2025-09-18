import torch
import torch.nn as nn
import torch.nn.functional as F
from .config import Config
from .tokenizer_wp import WPTokenizer, ID_PAD
from .data_cls import ClsDataModule
from .model import MiniBertEncoder
import pytorch_lightning as pl



'''
CLS（classification） token 是我们在每个序列最开头人工添加的一个特殊标记。input_ids 的第一个ID就是这个CLS token。
在模型前向传播之后，编码器 self.encoder 会为输入序列中的每一个token（包括CLS）都输出一个高维向量。
这个向量的长度就是模型配置中的 d_model
这个向量不是一个单一的分数，而是一个高维的、密集的数值数组，它编码了丰富的语义信息。

和所有其他单词token一样，[CLS] token在模型的嵌入表（Embedding Table） 中也有一个对应的向量。
这个向量在训练开始时是随机初始化的。初始时，这个向量没有任何实际语义含义，它只是一组随机的数字。

在计算第一层注意力时：
[CLS] token 会去“关注”（计算注意力分数）序列中的所有token，包括它自己和其他单词token。
同样，每个单词token（如 "I", "love"）也会去关注所有其他token，包括开头的 [CLS] token
通过这种双向的、全连接的注意力计算，[CLS] token在第一层就初步收集到了所有token的一点点信息。
这个过程会经过多层（比如您的cfg.n_layers层）Transformer。在每一层，信息都会再次混合和提炼。
经过所有层之后，最终输出端的 [CLS] token 的向量表示，已经不再是当初那个随机初始化的向量了。
它已经包含了从序列所有其他token那里聚合、提炼而来的全局信息。


最终 [CLS] 的向量会被送入分类器，产生一个预测结果（比如“正面情感”）。
这个预测会与真实标签（比如“正面情感”）计算损失（Loss）。
在反向传播过程中，这个损失梯度会一路回溯，告诉模型（包括 [CLS] 对应的 embedding 和所有参数）：“你这次总结得好不好？下次应该更关注哪个单词？”
经过大量数据和多次迭代，[CLS] token 的表示方式（以及整个模型）就被调整得越来越好，最终学会如何生成一个对分类任务最有用的序列摘要。
'''
class MiniBertForSequenceClassification(pl.LightningModule):
    def __init__(self, cfg:Config, num_labels:int = 2, cls_dropout:float = 0.1, freeze_encoder:bool = False):
        super().__init__()
        self.save_hyperparameters()
        self.cfg = cfg
        self.encoder = MiniBertEncoder(cfg)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.drop = nn.Dropout(cls_dropout)
        self.head = nn.Linear(cfg.d_model, num_labels) # [CLS] -> logits
        self.num_labels = num_labels
    
    def forward(self, input_ids, attention_mask, token_type_ids):
        h = self.encoder(input_ids, attention_mask, token_type_ids) # (batch_size, seq_len, d_model)
        cls_h = h[:, 0, :] # 取[CLS],大小为(batch_size, d_model)
        cls_h = self.drop(cls_h)
        logits = self.head(cls_h)
        return logits
    
    def training_step(self, batch, _):
        x, attn, seg, y = batch
        logits = self(x, attn, seg)
        loss = F.cross_entropy(logits, y, label_smoothing=0.1)
        pred = logits.argmax(-1)
        acc = (pred == y).float().mean()
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        self.log("train_acc",  acc,  prog_bar=True, on_step=True, on_epoch=False)
        return loss
    
    def validation_step(self, batch, _):
        x, attn, seg, y = batch
        logits = self(x, attn, seg)
        loss = F.cross_entropy(logits, y, label_smoothing=0.1)
        pred = logits.argmax(-1)
        acc = (pred == y).float().mean()
        self.log("val_loss", loss, prog_bar=True)
        self.log("val_acc",  acc,  prog_bar=True)
        return {"val_loss": loss, "val_acc": acc}
    
    def test_step(self, batch, _):
        x, attn, seg, y = batch
        logits = self(x, attn, seg)
        pred = logits.argmax(-1)
        acc = (pred == y).float().mean()
        self.log("test_acc", acc, prog_bar=True)

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), 
                                lr = self.cfg.lr, 
                                betas=(0.9, 0.98),
                                eps=1e-8,
                                weight_decay=self.cfg.weight_decay)
        
        total_steps = max(1, int(self.cfg.steps))
        warm = int(self.cfg.warmup_steps) if getattr(self.cfg, "warmup_steps", 0) not in (None, 0) else max(1, int(0.05 * total_steps))

        def lr_lambda(step):
            if step < warm:
                return float(step + 1) / float(max(1, warm))
            return 1.0
        
        warmup = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps - warm), eta_min=1e-6)
        
        return [opt], [
        {"scheduler": warmup, "interval": "step"},
        {"scheduler": cosine, "interval": "step"},
    ]

    def lr_lambda(self, step):
        if step < self.cfg.warmup_steps:
            return (step + 1) / max(1, self.cfg.warmup_steps)
        total = max(1, self.cfg.steps)
        p = (total - step) / total
        return max(0.0, p)
        

        

import math, random
import torch
from torch.utils.data import DataLoader, Dataset
import pytorch_lightning as pl
from typing import List, Tuple
from pathlib import Path
from .config import Config
from .tokenizer_wp import WPTokenizer, ID_MASK, ID_CLS, ID_PAD,ID_SEP


def collate(batch): # 对应LineDataset类里的__getitem__()返回值
        x, attn, seg, y = zip(*batch)
        '''
        x是经过掩码操作，比如随机替换掉TOKEN的处理后的原始序列，大小为max_seq_len
        attn是填充序列，大小为max_seq_len
        seg是代表分句的序列，大小为max_seq_len
        y是未被处理的原始序列里面，被进行了mask操作的词还是原始序列的词在tokenizer词汇表里索引值，其他位置全为-100的序列
        y的大小也为max_seq_len
        '''
        return (
            torch.stack(x), torch.stack(attn), torch.stack(seg), torch.stack(y)
        )




# 在面向对象编程种，继承的一个重要特性是子类可以被当作父类使用
# 由于LineDataset继承自Dataset，所以任何期望Dataset类型参数的地方都可以接受LineDataset实例

# 由于python遵循鸭子类型原则，这意味着PyTorch的DataLoader并不严格检查参数是否是Dataset类的确切实例，而是检查它是否具有DataSet所需的方法
# DataLoader需要它的第一个参数有两个关键方法：
# __len__()返回数据集的大小
# __getitem__(idx)根据索引返回一个样本
# 只要类实现了这两个方法，它就可以与 DataLoader 一起工作，无论它是否显式继承自 Dataset
class LineDataset(Dataset):
    '''
    将文本按行读取，逐行编码为[CLS]tokens[SEP]，并在__getitem__动态做MLM掩码
    '''
    def __init__(self, lines:List[str], tok_path:str, cfg:Config):
        self.lines = lines
        self.tok_path = tok_path
        self._tok = None # 不在主进程传对象；子进程里惰性创建
        self.cfg = cfg
    

    def _get_tok(self) -> WPTokenizer:
        if self._tok is None:
            self._tok  = WPTokenizer(self.tok_path)
        return self._tok
    

    def _pack(self, ids:List[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        '''
        在一句话里面，从PAD开始到max_seq_len，生成attention_mask与Token_type_ids（单句全为0）
        '''
        L = self.cfg.max_seq_len
        ids = ids[:L] # 一个L长的容器，但只有前len(ids)个位置有内容
        attn = [1] * len(ids)
        while len(ids) < L:
            ids.append(ID_PAD)
            attn.append(0)
        token_type = [0] * L
        return torch.tensor(ids, dtype=torch.long), torch.tensor(attn, dtype=torch.long), torch.tensor(token_type, dtype=torch.long)
    
    def _mlm(self, input_ids:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        '''
        生成动态掩码：15%采样，80%用[MASK]，10%随机替换，10%保留不变；其他位置用-100
        '''
        tok = self._get_tok()
        cfg = self.cfg
        vocab_size = tok.vocab_size

        input_ids = input_ids.clone()
        labels = torch.full_like(input_ids, -100)
        L = input_ids.size(0)
        n_mask = max(1, int(math.floor(L * cfg.mlm_prob)))

        # 可被mask的位置: 排除PAD/CLS/SEP
        candidate = [i for i in range(L) if input_ids[i] not in (ID_PAD, ID_SEP, ID_CLS)]
        if not candidate:
            return input_ids, labels
        random.shuffle(candidate)
        # 随机打乱后的前n_mask个位置对应的词的索引，也相当于是在正确序列里随机选
        # 此时的candidate是[0,1,2,...,max_seq_len-1]这个序列被打乱后的
        mask_pos = candidate[:n_mask]
        
        for i in mask_pos:
            # mask_pos可能是[2,5]，也就对应着原输入序列的第二个和第五个位置
            # 所以i不需要进行任何变换操作，可以直接从input_ids映射到labels这里
            labels[i] = input_ids[i]
            p = random.random()
            if p < cfg.replace_prob_mask:
                input_ids[i] = ID_MASK
            elif p < cfg.replace_prob_mask + cfg.replace_prob_rand:
                input_ids[i] = random.randint(0, vocab_size-1)
            else:
                pass
        
        return input_ids, labels
    
    def __len__(self):
        return len(self.lines)
    
    def __getitem__(self, index): # idx是行索引
        tok = self._get_tok()
        text = self.lines[index].strip()
        ids = tok.encode_ids(text, add_specials=True)
        x, attn, seg = self._pack(ids)
        x_mlm, y = self._mlm(x)
        return x_mlm, attn, seg, y 

class MLMDataModule(pl.LightningDataModule):
    def __init__(self, tok_path:str, cfg:Config):
        super().__init__()
        self.tok_path = tok_path
        self.cfg = cfg
        all_lines = [ln for ln in Path(cfg.data_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        n = int(0.9 * len(all_lines))
        self.train_lines = all_lines[:n]
        self.val_lines = all_lines[n:]
    
    

        
    def train_dataloader(self):# 在lightning框架要求下要返回一个DataLoader对象
        ds = LineDataset(self.train_lines, self.tok_path, self.cfg) # ds是一个LineDataset实例，而且本身LIneDataset就继承自Dataset
        return DataLoader(
            ds, batch_size=self.cfg.batch_size, shuffle=True, num_workers=self.cfg.num_workers,
            pin_memory=torch.cuda.is_available(), persistent_workers=True, collate_fn=collate,
            drop_last=True
        )
    
    def val_dataloader(self): # 在lightning框架要求下要返回一个DataLoader对象
        
        ds = LineDataset(self.val_lines, self.tok_path, self.cfg)
        return DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False,
                          num_workers=self.cfg.num_workers, pin_memory=torch.cuda.is_available(),
                          persistent_workers=True, collate_fn=collate)
    

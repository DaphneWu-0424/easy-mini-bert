import csv
import torch
from pathlib import Path
from typing import List, Optional
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from .tokenizer_wp import WPTokenizer, ID_PAD
from .config import Config

class ClsDataset(Dataset):
    def __init__(self, path:str, tok:WPTokenizer, cfg:Config, has_header:bool = True):
        self.tok = tok
        self.cfg = cfg
        rows = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            r = csv.reader(f)
            if has_header:
                next(r, None)
            for row in r:
                if not row:
                    continue
                text, label = row[0].strip(), int(row[1])
                if text:
                    rows.append((text, label))
        self.rows = rows
    
    def __len__(self):
        return (len(self.rows))
    
    def _pack(self, ids:List[int]):
        L = self.cfg.max_seq_len
        ids = ids[:]
        attn = [1] * len(ids)
        while len(ids) < L:
            ids.append(ID_PAD)
            attn.append(0)
        seg = [0] * L
        return (torch.tensor(ids, dtype=torch.long),
                torch.tensor(attn, dtype=torch.long),
                torch.tensor(seg, dtype=torch.long))



    def __getitem__(self, index):
        text, label = self.rows[index]
        ids = self.tok.encode_ids(text, add_specials=True)
        x, attn, seg = self._pack(ids)
        y = torch.tensor(label, dtype=torch.long)
        return x, attn, seg, y


class ClsDataModule(pl.LightningDataModule):
    def __init__(self, tok:WPTokenizer, cfg:Config,
                 train_path:str, val_path:str, test_path:Optional[str] = None):
        super().__init__()
        self.tok = tok
        self.cfg = cfg
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
    
    def setup(self, stage = None):
        self.ds_train = ClsDataset(self.train_path, self.tok, self.cfg)
        self.ds_val = ClsDataset(self.val_path, self.tok, self.cfg)
        self.ds_test = ClsDataset(self.test_path, self.tok, self.cfg) if self.test_path else None

    def train_dataloader(self):
        return DataLoader(self.ds_train, batch_size=self.cfg.batch_size, shuffle=True,
                          num_workers=self.cfg.num_workers, pin_memory=torch.cuda.is_available(),
                          persistent_workers=True, drop_last=True
        )
    
    def val_dataloader(self):
        return DataLoader(self.ds_val, batch_size=self.cfg.batch_size, shuffle=False,
                          num_workers = self.cfg.num_workers, pin_memory=torch.cuda.is_available(),
                          persistent_workers=True)
    
    def test_dataloader(self):
        if self.test_path is None:
            return None
        return DataLoader(self.ds_test, batch_size=self.cfg.batch_size, shuffle=False,
                          num_workers=self.cfg.num_workers, pin_memory=torch.cuda.is_available(),
                          persistent_workers=True)

            
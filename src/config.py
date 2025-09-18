from dataclasses import dataclass

@dataclass
class Config:
    # data
    data_path:str = "data/corpus.txt"
    tok_path:str = "wp_tokenizer.json"
    lower_case:bool = True

    # sequence
    max_seq_len: int = 128

    # model
    vocab_size:int = 30522 # 初始的占位值，在训练开始时会被自动重写
    d_model:int = 256
    n_layers:int = 6 # encoder的层数
    n_heads:int = 8
    d_mlp:int = 4*256 # FFN的隐藏层维度，4*d_model
    dropout:float = 0.1

    # train
    seed:int = 1337
    batch_size:int = 64
    steps:int = 50000
    lr:float = 3e-4
    weight_decay:float = 0.01
    warmup_steps:int = 2500
    max_grad_norm:float = 1.0
    eval_every:int = 500
    device:str = "cuda"

    # dataloader
    num_workers: int = 8
    train_stride:int = 0 # 处理长文本时的策略, 0:动态打包。
                         # 每个样本都是一整行/段文本，长度不一，
                         # 最后通过 padding 成 max_seq_len。
                         # >0：滑窗处理,对长于 max_seq_len 的文本，
                         # 按此步长进行滑动窗口切割，以充分利用所有文本信息。
    
    # mlm
    mlm_prob: float = 0.15 # 随机选择多少比例的token进行掩码
    replace_prob_mask: float = 0.8 # 在被选中的token中，有多大比例真正被替换成mask token
    replace_prob_rand: float = 0.1 # 在被选中的token中，有多大比例被替换为词表中的随机一个token
    replace_prob_keep: float = 0.1 # 在被选中的token中，有多大比例保持原样不变

    # checkpoint
    auto_resume:bool = True
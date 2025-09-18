from pathlib import Path
from typing import List
from tokenizers import Tokenizer
from tokenizers.trainers import WordPieceTrainer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.normalizers import Lowercase, Strip, NFKC, Sequence
from tokenizers.processors import TemplateProcessing

# 这些特殊标记不是自然语言的一部分，而是为了让模型理解任务结构，处理不同情况而人工引入的元语言
'''
[PAD]:padding token 填充标记
      保证batch内的所有序列长度一致。神经网络计算需要规整的张量形状，但原始文本长度各不相同，
      因此需要用 [PAD] 将较短的序列填充到批次的最大长度（或预先设定的 max_seq_len）。
      数据加载方法里：对编码后的序列进行填充。
                     一个长度为100的序列在 max_seq_len=128 的设定下，会被在末尾添加28个 [PAD] token。
      模型计算：模型需要知道哪些位置是填充的，以免它们参与计算并影响结果。
                Attention Mask：在数据加载时，会生成一个与 input_ids 同形的 attention_mask 张量。
                                真实 token 的位置为 1，[PAD] 的位置为 0。
                屏蔽计算：在 Transformer 的 Self-Attention 机制中，会使用 key_padding_mask 参数（由 attention_mask 转换而来）。
                         对于 [PAD] 位置，Attention 权重会被设置为一个极小的负数（如 -1e9）
                         经过 softmax 后权重变为 0。这意味着模型在计算每个 token 的表征时，会完全忽略所有 [PAD] token 的影响。
      损失计算：在计算 MLM 损失时，使用 ignore_index=-100 参数。
                所有标签为 -100 的位置（包括 [PAD] 位置和未被掩码的位置）都不会贡献损失梯度。
                这确保了模型不会去学习预测 [PAD]，也不会从无关 token 上获得梯度。

[UNK]:unknown token 未知标记
      代表词表中不存在的 token。
      当分词器遇到一个从未在训练语料中出现过的词或子词时，就会使用 [UNK] 来代替。
      分词阶段：在 WPTokenizer.encode_ids() 调用时，如果文本中的某个片段无法被分词器分解为已知的子词，它就会被映射到 [UNK] 的 ID。
      训练与推理：一旦一个词被替换为 [UNK]，它就被当作一个普通的、已知的特殊 token 来处理。
                 模型会学习到一个固定的 [UNK] embedding。

[CLS]:classification token 分类标记
      作为整个序列的聚合表征，用于序列级别的分类任务（如情感分析、句子分类）。在BERT的设计中，序列最后的 [CLS] token 的隐藏状态被用作整个句子的表示。
      数据构建：在分词器后处理阶段，[CLS] 被自动添加到每个输入序列的开头。
      模型计算：[CLS] token 会和其他 token 一起流过所有 Transformer 层。
                由于 Self-Attention 机制，它聚合了序列中所有其他 token 的信息（因为它可以 attend to 所有位置）。
      预训练环节：在本项目（MLM-only）中，[CLS] 并未被直接用于计算损失。
                 它的表征是在MLM任务的间接监督下学习的。原始的BERT通过Next Sentence Prediction (NSP) 任务来显式地训练 [CLS] 的表征，
                 但本项目没有NSP。
      下游任务：当你在预训练模型上加一个分类器做下游任务时，你会取最后一层 [CLS] token 的隐藏状态，然后喂给分类器。
      [CLS] 是一个为下游任务准备的“汇总之位”。即使在MLM预训练中没有直接监督信号，模型也能学到如何将全局信息压缩到这个 token 中。

[SEP]:seperator token 分隔标记
      分隔两个不同的句子或文本段。
      数据构建：被添加到每个序列的末尾，以及句对任务中两个句子之间（模板：[CLS] SentenceA [SEP] SentenceB [SEP]）。
      Segment Embeddings：在模型中，有一个 seg_emb (Token Type Embeddings)。
                          [SEP] 标记帮助模型明确地知道句子边界。在句对任务中，第一个句子的所有 token（包括第一个 [SEP]）的 token_type_id 为 0，
                          第二个句子的所有 token（包括第二个 [SEP]）的 token_type_id 为 1。
      在本项目（单句MLM）中：虽然模板包含了 [SEP]，但由于所有输入都是单句，token_type_id 全部为 0，
                            所以 [SEP] 主要起标记序列结束的作用。

[MASK]:mask token 掩码标记
       Masked Language Model (MLM) 任务的核心。用于在输入中随机替换原始 token，让模型去预测这些被掩盖的位置原本是什么。
       动态掩码：对于每个序列，在每次 __getitem__ 被调用时（即每个epoch），都会动态地：
       以 mlm_prob=15% 的概率随机选择一些 token。对于这些选中的 token，以 80% 的概率将其 input_id 替换为 [MASK] 的 ID。
       另外 10% 替换为随机 token，10% 保持不变）。同时，生成 labels 张量，只有这些被选中的位置的值是原始 token ID，其他位置为 -100（被忽略）。

       模型输入：被 [MASK] 替换后的序列 x_mlm 作为模型的输入。
       模型预测与损失计算：模型对序列中的每一个位置输出一个概率分布。损失函数只计算 labels 不为 -100 的位置（即被掩码的位置）。
       模型的目标就是最大化预测被掩码位置原始 token 的概率。


      
'''
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
ID_PAD, ID_UNK, ID_CLS, ID_SEP, ID_MASK = range(5)

def train_wordpiece(corpus_path:str, save_json:str, vocab_size:int = 30522, lowercase:bool = True):
    tok = Tokenizer(WordPiece(unk_token="[UNK]"))
    # 在 tokenizers 库中，| 操作符并不是表示逻辑"或"关系，而是表示管道（pipeline）操作或组合（composition）操作。
    # 先用NFKC规范化，再用Strip去除空白，最后转化为小写
    if lowercase:
        tok.normalizer = Sequence([NFKC(), Strip(), Lowercase()])
    else:
        tok.normalizer = Sequence([NFKC(), Strip()])
    tok.pre_tokenizer = Whitespace()
    trainer = WordPieceTrainer(vocab_size=vocab_size, special_tokens=SPECIALS)
    tok.train([corpus_path], trainer=trainer)

    # 配置分词器之后的后处理器post processor, 在分词完成后，自动为编码后的序列添加特殊标记
    # $A 是一个占位符，表示原始句子的分词结果
    # :1 表示这部分对应的 token type ID（也称为 segment ID）
    tok.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair = "[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", ID_CLS), ("[SEP]", ID_SEP)] # 告诉后处理器 [CLS] 标记和[SEP] 标记应该使用哪个 ID
    )
    tok.save(save_json)

class WPTokenizer:
    def __init__(self, json_path:str):
        self.json_path = json_path
        self.tok = Tokenizer.from_file(json_path)
        self.id_pad = self.tok.token_to_id("[PAD]")
        self.id_unk = self.tok.token_to_id("[UNK]")
        self.id_cls = self.tok.token_to_id("[CLS]")
        self.id_sep = self.tok.token_to_id("[SEP]")
        self.id_mask = self.tok.token_to_id("[MASK]")
        self.vocab_size = self.tok.get_vocab_size()
    
    def encode_ids(self, text:str, add_specials:bool = True) -> List[int]:
        # encode方法返回一个Encoding对象，这个对象包含多个属性，如ids、tokens、attention_mask等。
        # .ids是Encoding对象的一个属性，它返回编码后的token ID列表。
        if add_specials:
            return self.tok.encode(text).ids
        else:
            return self.tok.encode(text, add_specials_tokens = False).ids
    
    def decode_ids(self, ids:List[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens = True)
    
    def __getstate__(self):
        # 序列化时只保存路径，不保存tokenizer对象
        state = self.__dict__.copy()
        del state['tok']
        return state
    
    def __setstate__(self, state):
        self.__dict__.update(state)
        # 反序列化时重新加载tokenizer
        self.tok = Tokenizer.from_file(self.json_path)

Tokenizer 类：
这是分词器的主要类，代表了整个分词流程。它可以加载、训练、编码和解码文本。
创建 WordPiece 分词器：tok = Tokenizer(WordPiece(unk_token="[UNK]"))
训练分词器：tok.train([corpus_path], trainer=trainer)
保存和加载分词器：tok.save(save_json) 和 Tokenizer.from_file(json_path)
编码和解码文本：tok.encode(text) 和 tok.decode(ids)


WordPiece 类：
实现了 WordPiece 分词算法模型，这是 BERT 使用的分词方法。它将单词分解为子词单元（subwords），例如 "playing" 可能被分解为 "play" 和 "##ing"
作为 Tokenizer 的模型参数：Tokenizer(WordPiece(unk_token="[UNK]"))


WordPieceTrainer 类：
用于训练 WordPiece 模型的训练器，指定训练参数如词表大小和特殊标记。
trainer = WordPieceTrainer(vocab_size=vocab_size, special_tokens=SPECIALS)
tok.train([corpus_path], trainer=trainer)


Whitespace 类：
预分词器（pre-tokenizer），在正式分词之前，按空白字符（空格、制表符、换行符等）将文本初步拆分成单词。
tok.pre_tokenizer = Whitespace()


Lowercase, Strip, NFKC 类：
这些是规范化器（normalizers），用于在分词前对文本进行标准化处理：
NFKC: Unicode 规范化，确保文本表示的一致性
Strip: 去除文本两端的空白字符
Lowercase: 将文本转换为小写（如果配置中 lowercase=True）
if lowercase:
    tok.normalizer = NFKC() | Strip() | Lowercase()
else:
    tok.normalizer = NFKC() | Strip()


TemplateProcessing 类：
后处理器（post-processor），用于在编码后添加特殊标记，如 [CLS] 和 [SEP]，这是 BERT 输入格式的要求。
tok.post_processor = TemplateProcessing(
    single="[CLS] $A [SEP]",  # 单句模板
    pair="[CLS] $A [SEP] $B:1 [SEP]:1",  # 句对模板（本项目中未使用）
    special_tokens=[("[CLS]", ID_CLS), ("[SEP]", ID_SEP)]
)

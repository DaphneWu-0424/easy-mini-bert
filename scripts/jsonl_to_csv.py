import json, csv
from pathlib import Path

root = Path("data/cls/sst2")
root.mkdir(parents=True, exist_ok=True)

def convert(split):
    # 使用path对象的除法操作符 / 来构建路径
    src = root / f"{split}.jsonl"
    dst = root / f"sst2_{split}.csv"
    assert src.exists(), f"missing{src}" # 断点检查

    # 使用with语句同时打开两个文件，确保文件正确关闭
    # src.open()：以读模式打开源文件，指定UTF-8编码
    # dst.open()：以写模式打开目标文件，指定UTF-8编码，防止CSV写入时产生空行
    with src.open("r", encoding="utf-8") as fin, dst.open("w", encoding="utf-8", newline="") as fout:
        w = csv.writer(fout) # 创建CSV写入器对象
        w.writerow(["text", "label"]) # 写入CSV文件的表头行
        n = 0

        # 处理JSONL文件
        for line in fin: # 遍历源文件的每一行
            line = line.strip() # 去除首尾空白字符
            if not line:
                continue # 跳过空行
            obj = json.loads(line) # 解析字符串为python对象
            w.writerow([obj["text"], int(obj["label"])]) # 将标签转化为整数类型
            n += 1

    print(f"[ok] {split}: {n} rows -> {dst}")

for sp in ["train","dev","test"]:
    convert(sp) # 遍历三种数据集划分（训练集、开发集、测试集）对每种划分调用convert函数
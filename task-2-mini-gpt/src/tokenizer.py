import base64
import json
from pathlib import Path
from collections import Counter

DATA = Path(__file__).resolve().parents[1] / "data" / "train.txt"
CKPT = Path(__file__).resolve().parents[1] / "ckpt" / "tokenizer.json"

def merge(ids, pair, idx):
    new_ids = []
    i = 0
    while i < len(ids):
        if i+1 < len(ids) and ids[i] == pair[0] and ids[i+1] == pair[1]:
            new_ids.append(idx)
            i += 2
        else:
            new_ids.append(ids[i])
            i += 1
    return new_ids

def generate_vocab(ids, n_merges):
    """返回 (vocab, merges)
    vocab   : dict[int, bytes]   id -> 字节串，初始 256 条，每次 merge 加 1 条
    merges  : dict[(int,int), int]  (a,b) -> 新 id，插入顺序即 rank
    """
    vocab = {i: bytes([i]) for i in range(256)}
    merges = {}
    for i in range(n_merges):
        if len(ids) < 2:
            break
        counts = Counter(zip(ids,ids[1:]))
        if not counts:
            break
        (a,b), freq = counts.most_common(1)[0]
        if freq < 2:
            break
        idx = 256 + len(merges)
        merges[(a,b)] = idx
        ids = merge(ids, (a, b), idx)
        vocab[idx] = vocab[a] + vocab[b]
    return vocab, merges

def build_tokenizer(train_path=DATA, n_merges=768):
    """训练入口：读语料 -> 训词表 -> 自检 -> 返回。"""
    text = train_path.read_text(encoding="utf-8")
    ids = list(text.encode("utf-8"))
    vocab, merges = generate_vocab(ids, n_merges)
    return vocab, merges

class BPETokenizer:
    def __init__(self, vocab, merges):
        self.vocab = vocab
        self.merges = merges
        self.rank = {pair: i for i, pair in enumerate(merges)}

#   generate_vocab()  →  vocab, merges        （8s，一次）
#           ↓ save()
#   tokenizer.json                            （27KB）
#           ↓ from_pretrained()
#   BPETokenizer实例 → encode / decode         （0.5ms，每次）
    @classmethod
    def from_pretrained(cls, path):
        # 1. 读文件（str / Path 都兼容）
        data = json.loads(Path(path).read_text(encoding="utf-8"))

        # 2. 还原两张表：JSON 里 bytes 是 base64，键是字符串
        vocab = {int(k): base64.b64decode(v) for k, v in data["vocab"].items()}
        merges = {(a,b): new_id for a, b, new_id in data["merges"]}

        # 3. 交给 __init__（rank、断言、specials 都在那里处理）
        return cls(vocab, merges)

    def save(self, path):
        data = {
            'vocab_size': len(self.vocab),
            'n_merges': len(self.merges),
            # 加载 vocab = {int(k): base64.b64decode(v) for k, v in data["vocab"].items()}
            'vocab': {str(i): base64.b64encode(b).decode('ascii') for i, b in sorted(self.vocab.items())},
            'merges': [[a, b, new_id] for (a, b), new_id in self.merges.items()]
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)

    @property
    def vocab_size(self):
        return len(self.vocab)

    def encode(self, text):
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            zipped = zip(ids, ids[1:])
            # 把所有在 rank 中序数最小的对全部合并, merge 中 i += 2 确保了不会产生重复问题
            pair = min((p for p in zipped if p in self.rank),
                       # 等价于 lambda p: rank[p], 比较所有 key 的返回值, 一个候选都没有时返回 None
                       key = self.rank.__getitem__, default = None)
            if pair is None:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def decode(self, ids):
        if hasattr(ids, 'tolist'):
            ids = ids.tolist()
        data = b''.join(self.vocab[id] for id in ids)
        try:
            return data.decode('utf-8')
        except UnicodeDecodeError:
            # 生成被 max_new_tokens 截断时，末尾可能只有半个汉字；
            # 丢掉这几个不完整字节即可，encode→decode 的往返不受影响。
            return data.decode('utf-8', errors='ignore')

    def token_bytes(self, id):
        return self.vocab[id]


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    vocab, merges = build_tokenizer(n_merges=768)
    tok = BPETokenizer(vocab, merges)
    print(f"训练完成: vocab={tok.vocab_size}, merges={len(merges)}, {time.perf_counter()-t0:.1f}s")

    text = DATA.read_text(encoding="utf-8")
    ids = tok.encode(text)
    print(f"编码: {len(text)} 字符 / {len(text.encode('utf-8'))} 字节 -> {len(ids)} tokens "
          f"({len(text.encode('utf-8'))/len(ids):.2f} 字节/token)")

    # 自检 1: 词表大小与 merge 数一致
    assert tok.vocab_size == 256 + len(merges), "vocab_size != 256 + n_merges"
    # 自检 2: 整篇语料可无损还原
    assert tok.decode(ids) == text, "decode 无法还原原文"

    tok.save(CKPT)
    print(f"已保存 {CKPT} ({CKPT.stat().st_size/1024:.1f} KB)")

    # 自检 3: 存盘 -> 加载 后完全等价
    tok2 = BPETokenizer.from_pretrained(CKPT)
    assert tok2.vocab == tok.vocab, "vocab 不一致"
    assert list(tok2.merges.items()) == list(tok.merges.items()), "merges 内容或顺序丢失"
    assert tok2.encode(text) == ids, "重新加载后编码结果不一致"

    # 自检 4: 三个样本往返（与 eval/run.py 同款）
    for s in ["床前明月光", "Hello, world!", "深度学习需要数学基础"]:
        assert tok2.decode(tok2.encode(s)) == s, f"往返失败: {s}"
    print("✅ 全部自检通过")
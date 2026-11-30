"""
① 原始一行（MOSS 原生格式）
   {"chat": {"turn_1": {"Human": "<|Human|>: 如何保障…<eoh>\n",
                        "MOSS":  "<|MOSS|>: 为了保障…<eom>\n", …}},
    "meta_instruction": "You are an AI assistant whose name is MOSS.…"}
                    │
                    │  src/data.py :: moss_to_messages()   ← 剥标记、改 role
                    ▼
② 统一消息列表
   [{"role": "user", "content": "如何保障…"},
    {"role": "assistant", "content": "为了保障…"}]
                    │
                    │  src/chat.py :: format_messages()   ← 只套模板
                    ▼
③ ChatML 文本
   "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    <|im_start|>user\n如何保障…<|im_end|>\n
    <|im_start|>assistant\n为了保障…<|im_end|>\n"
                    │
                    │  tokenizer
                    ▼
④ input_ids  →  build_labels(input_ids, msgs)  →  labels
"""

import json

from .chat import format_messages
from .config import MOSS_TOTAL_LINES

# 切掉前缀和后缀
def strip_moss(field: str, prefix: str):
    if field.startswith(prefix):
        field = field[len(prefix):]
    for suf in ('<eoh>\n', '<eom>\n', '<eot>\n', '<eoc>\n', '<eor>\n'):
        if field.endswith(suf):
            field = field[:-len(suf)]
    return field

def moss_to_messages(chat: dict):
    messages = []
    # 保持 turn 的顺序才能保持语义正确
    for k in sorted(chat, key=lambda x: int(x.split('_')[1])): # 'turn_n'
        turn = chat[k]
        user = strip_moss(turn['Human'], '<|Human|>: ')
        asst = strip_moss(turn['MOSS'], '<|MOSS|>: ')
        messages.append({'role': 'user', 'content': user})
        messages.append({'role': 'assistant', 'content': asst})
    return messages

def iter_moss_conversations(path, limit=None, min_turns=1, max_chars=None, spread=True):
    stride = max(1, MOSS_TOTAL_LINES // limit) if (spread and limit) else 1
    n_yielded = 0
    with open(path, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx % stride != 0:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            msgs = moss_to_messages(json.loads(line)['chat'])
            asst_turns = n_chars = 0
            for m in msgs:
                if m['role'] == 'assistant':
                    asst_turns += 1
                n_chars += len(m['content'])
            if (max_chars and n_chars > max_chars) or asst_turns < min_turns:
                continue
            yield msgs
            n_yielded += 1
            if limit and n_yielded >= limit:
                return
    return

""" 接收 json 数组, 单个元素
{
  "conversations": [
      {"from": "system", "value": "你是一个AI助理。提供详细的答案…"},
      {"from": "human",  "value": "问题：围绕这个情节构建一个电影情节…"}
  ],
  "chosen":   {"from": "gpt", "value": "标题：爱与欺骗的艺术\n\n类型：浪漫惊悚片…"},
  "rejected": {"from": "gpt", "value": "当然，我很乐意帮你围绕哈里…"}
}
"""
def iter_dpo_pairs(path, tok, max_len, limit=None):
    with open(path, encoding='utf-8') as f:
        data = json.load(f)

    n = 0
    for item in data:
        prompt = []
        for part in item['conversations']:
            if part['from'] == 'system':
                prompt.append({'role': 'system', 'content': part['value']})
            elif part['from'] == 'human':
                prompt.append({'role': 'user', 'content': part['value']})

        chosen = item['chosen']['value']
        rejected = item['rejected']['value']
        if not chosen or not rejected or chosen == rejected:
            continue

        p = tok(format_messages(prompt, add_generation_prompt=True), add_special_tokens=False).input_ids
        c = tok(chosen + '<|im_end|>\n', add_special_tokens=False).input_ids
        r = tok(rejected + '<|im_end|>\n', add_special_tokens=False).input_ids
        if max(len(p) + len(c), len(p) + len(r)) > max_len:
            continue
        yield p, c, r
        n += 1
        if limit and n >= limit:
            return
    return
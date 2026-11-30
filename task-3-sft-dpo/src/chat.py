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

import torch

from .config import DEFAULT_SYSTEM, IM_START, IM_END, ROLE_ASSISTANT

NL = 198

def format_messages(messages: list[dict], system: str | None = DEFAULT_SYSTEM, add_generation_prompt: bool = False):
    out = ""

    if messages and messages[0]['role'] == 'system':
        out = f"<|im_start|>system\n{messages[0]['content']}<|im_end|>\n"
        messages = messages[1:]
    elif system is not None:
        out = f"<|im_start|>system\n{system}<|im_end|>\n"

    for message in messages:
        out += f"<|im_start|>{message['role']}\n{message["content"]}<|im_end|>\n"

    if add_generation_prompt:
        out += "<|im_start|>assistant\n"

    return out

def build_labels(input_ids, messages, include_im_end: bool = False): # input_ids = tokenizer(format_messages(messages))
    ids = input_ids.tolist()
    T = len(ids)
    labels = torch.full_like(input_ids, -100)

    """
    <|im_start|>system\nYou are a helpful assistant.<|im_end|>\n
    <|im_start|>user\n如何保障…<|im_end|>\n
    <|im_start|>assistant\n为了保障…<|im_end|>\n
    """
    i = 0
    n_found = 0
    while i < T:
        if ids[i] != IM_START:
            i += 1
            continue
        if i + 2 >= T:
            break

        role = ids[i + 1]
        body = i + 3 if ids[i + 2] == NL else i + 2
        try:
            j = ids.index(IM_END, body)
        except ValueError:
            break

        if j + 1 < T and ids[j + 1] != NL:
            raise ValueError(f"下标 {j} 的 <|im_end|> 后面不是换行，可能撞到了正文里的控制符")

        if role == ROLE_ASSISTANT:
            end = j + 1 if include_im_end else j
            labels[body: end] = input_ids[body: end]
            n_found += 1
        i = j + 1

    n_expect = sum(1 for m in messages if m['role'] == 'assistant')
    if n_found != n_expect:
        raise ValueError(f"找到 {n_found} 段 assistant，messages 里是 {n_expect} 段")

    return labels
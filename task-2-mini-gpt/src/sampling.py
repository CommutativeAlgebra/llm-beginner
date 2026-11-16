import torch

def sample(logits, temperature=1.0, top_k=None, top_p=None):
    if temperature <= 0:
        return logits.argmax(-1)

    logits = logits / temperature

    if top_k is not None:
        kth = logits.topk(top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float('-inf'))

    if top_p is not None:
        sorted_logits, idx = logits.sort(dim=-1, descending=True)
        probs = sorted_logits.softmax(dim=-1).cumsum(dim=-1)

        remove = probs > top_p
        # 右移一位：位置 i 的值 = 前 i 个 token 的累积概率
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(remove, float('-inf'))
        logits = sorted_logits.scatter(-1, idx, sorted_logits)

    probs = logits.softmax(dim=-1)
    return torch.multinomial(probs, 1).squeeze(-1)
"""Model plumbing shared by train.py, infer.py and eval.py.

- load_causal_lm: transformers (+ bitsandbytes 4-bit on GPU) loader
- tokenize_row:   type A rows -> loss on every token; type B rows -> prompt masked with -100
- eval_losses:    mean loss per token, overall / by type / by speaker
- generate_lines: sampling that stops at the first newline (one chat message)
"""
from __future__ import annotations

import math
import re
from collections import defaultdict

IGNORE = -100


# ------------------------------------------------------------------ loading
def has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def compute_dtype():
    import torch
    if not has_cuda():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load_causal_lm(path: str, load_in_4bit: bool = True):
    """Load a causal LM + tokenizer. 4-bit (nf4) only when a GPU is present."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kw = {"dtype": compute_dtype()}
    if has_cuda():
        kw["device_map"] = {"": 0}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype())
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    return model, tok


# ------------------------------------------------------------------ data
def tokenize_row(row: dict, tok, max_len: int) -> dict:
    if row.get("type", "A") == "A":
        ids = tok(row["text"], add_special_tokens=False)["input_ids"][:max_len]
        labels = list(ids)
    else:
        p = tok(row["prompt"], add_special_tokens=False)["input_ids"]
        c = tok(row["completion"], add_special_tokens=False)["input_ids"][: max_len // 2]
        p = p[-(max_len - len(c)):]  # drop the oldest context if needed
        ids = p + c
        labels = [IGNORE] * len(p) + c
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}


def to_dataset(rows: list[dict], tok, max_len: int):
    from datasets import Dataset
    toks = [tokenize_row(r, tok, max_len) for r in rows]
    return Dataset.from_dict({k: [t[k] for t in toks] for k in ("input_ids", "attention_mask", "labels")})


# ------------------------------------------------------------------ losses
def eval_losses(model, tok, rows: list[dict], max_len: int, tokens_per_batch: int = 2048,
                pos_chunk: int = 256) -> dict:
    """Mean per-token loss on loss-bearing tokens: overall, per type (A/B) and per speaker (B rows).

    Memory-safe: batches are capped at `tokens_per_batch` padded tokens and logits are upcast to
    float32 in position chunks (float32 logits for 4 x 2048 tokens x 152k vocab would be ~5 GB).
    """
    import torch
    toks = [tokenize_row(r, tok, max_len) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(toks[i]["input_ids"]))
    batches, cur = [], []
    for i in order:
        L = len(toks[i]["input_ids"])
        if cur and L * (len(cur) + 1) > tokens_per_batch:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)

    sums, cnts = defaultdict(float), defaultdict(int)
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    pad = tok.pad_token_id
    with torch.no_grad():
        for idx in batches:
            L = max(len(toks[i]["input_ids"]) for i in idx)
            ids = torch.tensor([toks[i]["input_ids"] + [pad] * (L - len(toks[i]["input_ids"])) for i in idx], device=dev)
            att = torch.tensor([toks[i]["attention_mask"] + [0] * (L - len(toks[i]["input_ids"])) for i in idx], device=dev)
            lab = torch.tensor([toks[i]["labels"] + [IGNORE] * (L - len(toks[i]["labels"])) for i in idx], device=dev)
            all_logits = model(input_ids=ids, attention_mask=att).logits
            tgt = lab[:, 1:]
            per_sum = torch.zeros(len(idx), device=dev)
            for p0 in range(0, L - 1, pos_chunk):
                p1 = min(p0 + pos_chunk, L - 1)
                t = tgt[:, p0:p1]
                logits = all_logits[:, p0:p1].float()
                ce = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), t.reshape(-1), ignore_index=IGNORE, reduction="none"
                ).view(t.shape)
                per_sum += (ce * (t != IGNORE)).sum(1)
            del all_logits
            per_n = (tgt != IGNORE).sum(1).tolist()
            for j, i in enumerate(idx):
                r = rows[i]
                keys = ["all", r.get("type", "A")]
                if r.get("type") == "B":
                    keys.append("spk:" + r["speaker"])
                for k in keys:
                    sums[k] += per_sum[j].item()
                    cnts[k] += per_n[j]
    if was_training:
        model.train()
    mean = {k: sums[k] / cnts[k] for k in sums if cnts[k]}
    return {
        "all": mean.get("all"), "A": mean.get("A"), "B": mean.get("B"),
        "speakers": {k[4:]: v for k, v in mean.items() if k.startswith("spk:")},
        "n_tokens": {k: v for k, v in cnts.items() if not k.startswith("spk:")},
    }


def ppl(loss: float | None) -> float | None:
    return math.exp(loss) if loss is not None else None


# ------------------------------------------------------------------ generation
_NL_CACHE: dict = {}


def _newline_ids(tok):
    import torch
    key = id(tok)
    if key not in _NL_CACHE:
        _NL_CACHE[key] = torch.tensor([i for i in range(len(tok)) if "\n" in tok.decode([i])])
    return _NL_CACHE[key]


def generate_lines(model, tok, prompt: str, n: int = 1, temperature: float = 0.8, top_p: float = 0.95,
                   repetition_penalty: float = 1.05, max_new_tokens: int = 120) -> list[str]:
    """Sample n continuations of `prompt`, each cut at the first newline (= one message)."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList

    dev = next(model.parameters()).device
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
    plen = enc["input_ids"].shape[1]
    nl = _newline_ids(tok).to(dev)

    class StopAtNewline(StoppingCriteria):
        def __call__(self, input_ids, scores, **kw):
            return torch.isin(input_ids[:, plen:], nl).any(dim=1)

    with torch.no_grad():
        out = model.generate(
            **enc, do_sample=True, temperature=temperature, top_p=top_p,
            repetition_penalty=repetition_penalty, num_return_sequences=n, max_new_tokens=max_new_tokens,
            stopping_criteria=StoppingCriteriaList([StopAtNewline()]),
            pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        )
    res = []
    for row in out[:, plen:]:
        t = tok.decode(row, skip_special_tokens=True)
        if "\n" in t:
            t = t.split("\n", 1)[0]
        elif (row != (tok.pad_token_id or -1)).sum().item() >= max_new_tokens:
            t = t.rstrip() + "…"  # hit the length cap mid-message: strip the partial tail marker
        res.append(t.strip())
    return res


# ------------------------------------------------------------------ memorization
def words(t: str) -> list[str]:
    return re.findall(r"[\w']+", t.lower())


def shingles(texts, n: int) -> set:
    out = set()
    for t in texts:
        w = words(t)
        out.update(tuple(w[j:j + n]) for j in range(len(w) - n + 1))
    return out


def is_copy(text: str, sh: set, n: int) -> bool:
    w = words(text)
    return any(tuple(w[j:j + n]) in sh for j in range(len(w) - n + 1))

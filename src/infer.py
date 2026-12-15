"""Stage 5: inference on group-base (spec §8).

    from infer import ChatModel
    cm = ChatModel()                                   # group-base, 4-bit on GPU
    ctx = cm.context_before("2024-04-12 23:00", n=40)  # or any pasted "Name: text" transcript
    cm.predict_next(ctx, "Some Member")                # in that member's voice (from "Name:" in the prompt)
    cm.next_speaker(ctx)
    cm.simulate(ctx, opener="Another Member: guys I just quit my job")

The model is a base LM trained on transcripts: prompts are always the rendered transcript
(render.py, the same code that built the training data), ending where the model should continue.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, read_jsonl, rpath  # noqa: E402
from lm import generate_lines, load_causal_lm  # noqa: E402
from parse import BIDI, HDR  # noqa: E402
from render import NL, render_transcript, reply_prompt, session_header  # noqa: E402

MODES = {"typical": 0.5, "normal": 0.8, "wild": 1.0}


class ChatModel:
    def __init__(self, config: str | None = None, model=None, tokenizer=None):
        self.cfg = load_config(config)
        P, dc, ic = self.cfg["paths"], self.cfg["dataset"], self.cfg["infer"]
        self.ic = ic
        self.render_kw = dict(session_gap_h=dc["session_gap_hours"], marker_min=dc["gap_marker_minutes"],
                              max_words=dc["max_transcript_words"])
        self.messages = [m for m in read_jsonl(rpath(P["messages"])) if not m["deleted"]]
        self.media = {r["file"]: r for r in read_jsonl(rpath(P["media_text"]))}
        counts = Counter(m["sender"] for m in self.messages)
        # next_speaker / simulate rank the eligible members (same threshold as the reply targets)
        self.members = [s for s, c in counts.most_common() if c >= dc["min_msgs_for_target"]]
        self.all_members = [s for s, _ in counts.most_common()]

        man_path = rpath(P["adapters"]) / "manifest.json"
        self.manifest = json.loads(man_path.read_text()) if man_path.exists() else {}

        if model is None:
            gb = rpath(self.manifest.get("group_base") or P["group_base"])
            if not gb.exists():
                raise FileNotFoundError(f"{gb} not found: run `python src/train.py stage1` first")
            model, tokenizer = load_causal_lm(str(gb), self.cfg["train"]["load_in_4bit"])
        self.model, self.tok = model, tokenizer
        self.model.eval()
        self.max_ctx = self.cfg["train"]["max_seq_length"] - ic["max_new_tokens"] - 16
        print("group-base loaded")

    # ------------------------------------------------------------ context
    def render(self, msgs: list[dict]) -> str:
        return render_transcript(msgs, self.media, **self.render_kw)

    def context_before(self, when: str | datetime, n: int | None = None) -> str:
        """Rendered transcript of the n messages up to `when` ('YYYY-MM-DD' means end of that day)."""
        return self.context_between(None, when, n)

    def context_between(self, start, end, n: int | None = None) -> str:
        n = n or self.ic["context_messages"]

        def parse(x, end_of_day):
            if x is None or isinstance(x, datetime):
                return x
            x = x.strip().replace("T", " ")
            if not x:
                return None
            return datetime.fromisoformat(x + (" 23:59:59" if end_of_day and len(x) == 10 else ""))

        s, e = parse(start, False), parse(end, True)
        sel = [m for m in self.messages
               if (s is None or datetime.fromisoformat(m["ts"]) >= s) and (e is None or datetime.fromisoformat(m["ts"]) <= e)]
        return self.render(sel[-n:])

    def normalize_context(self, ctx) -> str:
        """Accept parsed message dicts, rendered transcript text, or lines pasted from a WhatsApp export."""
        if isinstance(ctx, list):
            return self.render(ctx)
        lines, cur = [], None
        for raw in (ctx or "").splitlines():
            m = HDR.match(raw.rstrip())
            if m:
                rest = m.group(4)
                if ": " in rest:
                    s, t = rest.split(": ", 1)
                    lines.append(f"{BIDI.sub('', s).strip()}: {t.strip()}")
                    cur = len(lines) - 1
                continue
            if not raw.strip():
                continue
            if cur is not None and not re.match(r"^(---|\[\d+[mh] later\]|[^:\n]{1,40}: )", raw):
                lines[cur] += NL + raw.strip()  # continuation of a multi-line pasted message
            else:
                lines.append(raw.rstrip())
                cur = len(lines) - 1
        if not lines or not lines[0].startswith("---"):
            lines.insert(0, session_header(datetime.now()))
        return "\n".join(lines)

    def _fit(self, text: str) -> str:
        """Left-truncate whole lines to fit the context window, keeping the session header first."""
        lines = text.split("\n")
        head = lines[:1] if lines and lines[0].startswith("---") else []
        body = lines[len(head):]
        while len(body) > 1 and len(self.tok("\n".join(head + body), add_special_tokens=False)["input_ids"]) > self.max_ctx:
            body = body[max(1, len(body) // 8):]
        return "\n".join(head + body)

    # ------------------------------------------------------------ the three functions
    def predict_next(self, context, speaker: str, n: int = 5, temperature: float | None = None,
                     top_p: float | None = None) -> list[str]:
        """n candidate next messages from `speaker` (bodies, without the 'Name:' prefix)."""
        prompt = reply_prompt(self._fit(self.normalize_context(context)), speaker)
        outs = generate_lines(self.model, self.tok, prompt, n=n,
                              temperature=temperature or self.ic["temperature"], top_p=top_p or self.ic["top_p"],
                              repetition_penalty=self.ic["repetition_penalty"],
                              max_new_tokens=self.ic["max_new_tokens"])
        seen, uniq = set(), []
        for o in outs:
            if o and o not in seen:
                seen.add(o)
                uniq.append(o)
        return uniq

    def next_speaker(self, context, top_k: int = 5, members: list[str] | None = None) -> list[tuple[str, float]]:
        """P(next speaker) over members: log-prob of 'Name:' after the context, softmaxed."""
        import torch
        members = members or self.members
        prompt = self._fit(self.normalize_context(context)) + "\n"
        dev = next(self.model.parameters()).device
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        scores = []
        with torch.no_grad():
            out = self.model(**enc, use_cache=True)
            last = torch.log_softmax(out.logits[0, -1].float(), -1)
            for name in members:
                ids = self.tok(f"{name}:", add_special_tokens=False)["input_ids"]
                lp = last[ids[0]].item()
                if len(ids) > 1:
                    cand = torch.tensor([ids[:-1]], device=dev)
                    try:  # reuse the prompt's KV cache: only the name tokens are run
                        logits = self.model(input_ids=cand, use_cache=True,
                                            past_key_values=copy.deepcopy(out.past_key_values)).logits[0]
                    except Exception:  # backend can't reuse the cache: full forward
                        full = torch.cat([enc["input_ids"], cand], 1)
                        logits = self.model(input_ids=full).logits[0, -(len(ids) - 1):]
                    logp = torch.log_softmax(logits.float(), -1)
                    lp += sum(logp[i, ids[i + 1]].item() for i in range(len(ids) - 1))
                scores.append(lp)
        mx = max(scores)
        exps = [math.exp(s - mx) for s in scores]
        z = sum(exps)
        return sorted(zip(members, (e / z for e in exps)), key=lambda x: -x[1])[:top_k]

    def simulate_detailed(self, context=None, opener: str | None = None, turns: int = 15,
                          temperature: float | None = None, seed: int | None = None) -> list[dict]:
        """Each turn: sample the speaker from next_speaker (temp 0.7), then generate their message."""
        rng = random.Random(seed)
        text = self.normalize_context(context) if context else session_header(datetime.now())
        if opener:
            text += "\n" + opener.strip()
        st = self.ic["speaker_sampling_temperature"]
        out = []
        for _ in range(turns):
            ranked = self.next_speaker(text, top_k=len(self.members))
            w = [p ** (1 / st) for _, p in ranked]
            speaker = rng.choices([s for s, _ in ranked], weights=w)[0]
            body = self.predict_next(text, speaker, n=1, temperature=temperature)
            body = body[0] if body else ""
            if not body or body.startswith("---"):
                continue
            line = f"{speaker}: {body}"
            out.append({"speaker": speaker, "text": body, "line": line, "p_speaker": dict(ranked)[speaker]})
            text += "\n" + line
        return out

    def simulate(self, context=None, opener: str | None = None, turns: int = 15,
                 temperature: float | None = None) -> list[str]:
        return [t["line"] for t in self.simulate_detailed(context, opener, turns, temperature)]

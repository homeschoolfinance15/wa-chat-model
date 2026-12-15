"""Stage 3: build the training data.

Two example types (spec 6.4):
  A  transcript chunks (packed sessions, 25% overlap), loss on every token -> group flow + who speaks next
  B  per-speaker replies: prompt = session context + "Name:", loss only on the reply -> each person's voice,
     balanced so every eligible member gets about the same number of examples

Writes:
  train.jsonl          A chunks + balanced B replies, shuffled          (stage 1 training)
  val.jsonl            A chunks + all B replies from the val period      (stage 1 validation)
  balance_report.md    the speaker-balancing table

Usage:  python src/build_dataset.py [--config config.yaml] [--preview 30]
Works without media_text.jsonl (media then renders as bare tags like [photo]).
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, read_jsonl, rpath, write_jsonl  # noqa: E402
from render import reply_prompt, to_units, val_start  # noqa: E402


def load_media(path) -> dict:
    return {r["file"]: r for r in read_jsonl(path)}


def chunk(units: list[dict], ntok: list[int], max_tokens: int, overlap: float) -> list[str]:
    """Greedy pack units into <= max_tokens chunks at unit boundaries, with token overlap.

    A chunk that starts mid-session gets that session's header repeated at the top.
    A single unit longer than the budget is kept whole (it can't be split cleanly).
    """
    header_of = {u["session"]: k for k, u in enumerate(units) if u["kind"] == "header"}
    chunks, start, n = [], 0, len(units)
    while start < n:
        idx = []
        used = 0
        if units[start]["kind"] != "header":
            h = header_of[units[start]["session"]]
            idx.append(h)
            used += ntok[h]
        end = start
        while end < n and (used + ntok[end] <= max_tokens or end == start):
            idx.append(end)
            used += ntok[end]
            end += 1
        chunks.append("\n".join(units[k]["text"] for k in idx))
        if end >= n:
            break
        # next chunk re-includes the last ~overlap fraction of this one's tokens
        nxt, back = end, 0
        while overlap > 0 and nxt - 1 > start and back + ntok[nxt - 1] <= overlap * used:
            nxt -= 1
            back += ntok[nxt]
        start = max(nxt, start + 1)
    return chunks


def reply_rows(units: list[dict], ntok: list[int], msgs: list[dict], eligible: set[str], ctx_n: int,
               max_tokens: int, tok) -> list[dict]:
    """One type-B example per message from an eligible speaker that has an earlier message in its session."""
    rows, header, prev = [], None, []
    for k, u in enumerate(units):
        if u["kind"] == "header":
            header, prev = k, []
            continue
        if prev and u["sender"] in eligible and u["body"].strip():
            completion = f" {u['body']}\n"
            budget = max_tokens - len(tok(completion, add_special_tokens=False)["input_ids"]) - 16
            used = ntok[header] + len(tok(u["marker"])["input_ids"]) + 8
            ctx = []
            for j in reversed(prev[-ctx_n:]):  # newest first, stop when the budget is full
                if used + ntok[j] > budget:
                    break
                ctx.insert(0, j)
                used += ntok[j]
            text = "\n".join([units[header]["text"]] + [units[j]["text"] for j in ctx]
                             + ([u["marker"]] if u["marker"] else []))
            m = msgs[u["msg_idx"]]
            rows.append({"type": "B", "speaker": u["sender"], "msg_id": m["id"], "ts": m["ts"],
                         "prompt": reply_prompt(text, u["sender"]), "completion": completion})
        prev.append(k)
    return rows


def balance(rows: list[dict], eligible: list[str], max_oversample: float, rng) -> tuple[list[dict], list[dict], int]:
    """Equal share per person: subsample heavy posters, oversample quiet ones (capped at max_oversample x)."""
    by = {s: [r for r in rows if r["speaker"] == s] for s in eligible}
    counts = sorted(len(v) for v in by.values() if v)
    target = counts[len(counts) // 2] if len(counts) % 2 else (counts[len(counts) // 2 - 1] + counts[len(counts) // 2]) // 2
    out, table = [], []
    for s in eligible:
        raw = by[s]
        if not raw:
            continue
        if len(raw) >= target:
            pick = rng.sample(raw, target)
        else:
            n = min(target, int(max_oversample * len(raw)))
            pick = raw * (n // len(raw)) + rng.sample(raw, n % len(raw))
        out += pick
        table.append({"speaker": s, "raw": len(raw), "examples": len(pick), "factor": len(pick) / len(raw)})
    return out, table, target


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--preview", type=int, default=0, help="print N lines of a random A chunk and one B example")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, dc = cfg["paths"], cfg["dataset"]
    rng = random.Random(dc.get("seed", 42))

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(dc["tokenizer"])

    msgs = [m for m in read_jsonl(rpath(P["messages"])) if not m["deleted"]]
    media = load_media(rpath(P["media_text"]))
    have = sum(1 for m in msgs if m.get("file") in media)
    with_file = sum(1 for m in msgs if m.get("file"))
    print(f"messages: {len(msgs)}   media described: {have}/{with_file}"
          + ("   (run stage 2 for richer media tags)" if have < with_file else ""))

    units = to_units(msgs, media, dc["session_gap_hours"], dc["gap_marker_minutes"], dc["max_transcript_words"])
    ntok = [len(tok(u["text"], add_special_tokens=False)["input_ids"]) + 1 for u in units]  # +1: joining newline

    # ---- time split: last val_fraction of messages, snapped forward to a session start
    cut_msg = val_start(msgs, dc["val_fraction"], dc["session_gap_hours"])
    cut = next(k for k, u in enumerate(units) if u["kind"] == "msg" and u["msg_idx"] == cut_msg) - 1
    assert units[cut]["kind"] == "header"
    val_ts = msgs[cut_msg]["ts"]

    # ---- A: transcript chunks
    budget = dc["max_tokens"] - 8
    a_train = chunk(units[:cut], ntok[:cut], budget, dc["overlap"])
    a_val = chunk(units[cut:], ntok[cut:], budget, 0.0)  # no overlap: each val token counted once

    # ---- B: per-speaker replies
    counts = Counter(m["sender"] for m in msgs)
    eligible = [s for s, c in counts.most_common() if c >= dc["min_msgs_for_target"]]
    quiet = [(s, c) for s, c in counts.most_common() if c < dc["min_msgs_for_target"]]
    b_all = reply_rows(units, ntok, msgs, set(eligible), dc["reply_context_messages"], dc["max_tokens"], tok)
    b_train = [r for r in b_all if r["ts"] < val_ts]
    b_val = [r for r in b_all if r["ts"] >= val_ts]
    b_bal, table, target = balance(b_train, eligible, dc["max_oversample"], rng)

    # ---- mix A and B ~ mix_ratio by loss-bearing tokens (A: every token, B: reply tokens only)
    def ntoks(t):
        return len(tok(t, add_special_tokens=False)["input_ids"])

    a_tok = [ntoks(c) for c in a_train]
    for r in b_bal:
        r.setdefault("_n", ntoks(r["completion"]))
    b_loss = sum(r["_n"] for r in b_bal)
    ratio = dc["mix_ratio"]  # target share of B by loss tokens
    note = ""
    # A stays unchanged (it carries the real who-speaks-next frequencies), so the mix can
    # only be reached by trimming B when B is over its share. Reply targets are short, so B
    # usually falls *under* its share; that is reported, not forced.
    if b_loss / (b_loss + sum(a_tok)) > ratio + 0.05:
        keep_frac = sum(a_tok) * ratio / (1 - ratio) / b_loss
        b_bal = [r for r in b_bal if rng.random() < keep_frac]
        b_loss = sum(r["_n"] for r in b_bal)
        for row in table:
            row["examples"] = sum(1 for r in b_bal if r["speaker"] == row["speaker"])
            row["factor"] = row["examples"] / row["raw"]
        note = f" (trimmed B uniformly to x{keep_frac:.2f} to reach the mix)"
    elif b_loss / (b_loss + sum(a_tok)) < ratio - 0.05:
        note = " (B under target: replies are short; A is kept unchanged by design)"
    a_loss = sum(a_tok)
    b_compute = sum(ntoks(r["prompt"]) for r in b_bal) + b_loss

    train = [{"type": "A", "text": c} for c in a_train] + [{k: v for k, v in r.items() if k != "_n"} for r in b_bal]
    rng.shuffle(train)
    val = [{"type": "A", "text": c} for c in a_val] + b_val
    write_jsonl(rpath(P["train"]), train)
    write_jsonl(rpath(P["val"]), val)

    # ---- report
    val_counts = Counter(r["speaker"] for r in b_val)
    lines = ["| speaker | raw msgs | train replies | balanced examples | repetition | val replies |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in table:
        lines.append(f"| {row['speaker']} | {counts[row['speaker']]} | {row['raw']} | {row['examples']} "
                     f"| {row['factor']:.2f}x | {val_counts[row['speaker']]} |")
    report = "\n".join([
        "# Speaker balancing", "",
        f"Eligible: >= {dc['min_msgs_for_target']} messages ({len(eligible)} members). per_speaker_target = "
        f"{target} (median of eligible train replies); max_oversample = {dc['max_oversample']}x.", "",
        *lines, "",
        "Too few messages for a reply target (they still appear in context): "
        + (", ".join(f"{s} ({c})" for s, c in quiet) or "none"), "",
    ])
    rpath(P["balance_report"]).write_text(report, encoding="utf-8")

    sess = Counter(u["session"] for u in units if u["kind"] == "msg")
    print(f"sessions: {len(sess)}  (median {sorted(sess.values())[len(sess) // 2]} msgs, max {max(sess.values())})")
    print(f"val period starts {val_ts[:10]}  ({len(msgs) - cut_msg} msgs)")
    print(f"\n{report}")
    print(f"A train: {len(a_train)} chunks, {a_loss:,} loss tokens (max {max(a_tok)})")
    print(f"B train: {len(b_bal)} replies, {b_loss:,} loss tokens, {b_compute:,} tokens incl. prompts")
    print(f"mix by loss tokens: A {a_loss / (a_loss + b_loss):.0%} / B {b_loss / (a_loss + b_loss):.0%}"
          f" (target B {ratio:.0%}){note}")
    print(f"TOTAL train loss tokens: {a_loss + b_loss:,}   examples: {len(train)}")
    print(f"val: {len(a_val)} A chunks ({sum(ntoks(c) for c in a_val):,} tokens) + {len(b_val)} B replies")
    for k in ("train", "val", "balance_report"):
        print(f"-> {rpath(P[k])}")

    if args.preview:
        c = next(r["text"] for r in train if r["type"] == "A").split("\n")
        print("\n--- A preview ---\n" + "\n".join(c[: args.preview]))
        b = next(r for r in train if r["type"] == "B" and r["prompt"].count("\n") >= 4)
        print("\n--- B preview (prompt tail | completion) ---")
        print("\n".join(b["prompt"].split("\n")[-6:]) + " ⟨" + b["completion"].rstrip("\n") + "⟩")


if __name__ == "__main__":
    main()

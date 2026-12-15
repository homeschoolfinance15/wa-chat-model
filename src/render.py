"""Render parsed messages (+ media text) into the one-line transcript format.

Shared by build_dataset.py (training text) and infer.py (prompts), so the model
always sees the exact same format at train and inference time.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from urllib.parse import urlparse

NL = " ⏎ "
URL = re.compile(r"https?://\S+")


def _link(m: re.Match) -> str:
    host = urlparse(m.group(0)).netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    host = {"youtu.be": "youtube.com", "m.youtube.com": "youtube.com"}.get(host, host)
    return f"[link: {host}]" if host else "[link]"


def clean_text(t: str | None) -> str:
    if not t:
        return ""
    t = URL.sub(_link, t)
    lines = [l.strip() for l in t.split("\n")]
    return NL.join(l for l in lines if l)


def mmss(sec) -> str | None:
    if sec is None:
        return None
    sec = int(round(sec))
    return f"{sec // 60}:{sec % 60:02d}"


def truncate_words(t: str | None, max_words: int) -> str:
    if not t:
        return ""
    t = " ".join(t.split())
    w = t.split(" ")
    return t if len(w) <= max_words else " ".join(w[:max_words]) + "…"


def render_body(m: dict, media: dict, max_words: int = 120) -> str:
    """Everything after 'Name: '."""
    typ, cap = m["type"], clean_text(m.get("text"))
    md = media.get(m.get("file") or "", {})
    desc = (md.get("desc") or "").strip()
    tr = truncate_words(md.get("transcript"), max_words)
    dur = mmss(md.get("duration_s"))

    def with_cap(tag: str) -> str:
        return f"{tag} {cap}".strip()

    if typ == "text":
        return cap
    if typ in ("voice", "audio"):
        label = "voice note" if typ == "voice" else "audio"
        tag = f"[{label} {dur}]" if dur else f"[{label}]"
        return " ".join(x for x in (tag, tr, cap) if x)
    if typ == "image":
        return with_cap(f"[photo: {desc}]" if desc else "[photo]")
    if typ == "video":
        inner = ["video" + (f" {dur}" if dur else "")]
        head = inner[0] + (f": {desc}" if desc else "")
        tag = f"[{head} | audio: {tr}]" if tr else f"[{head}]"
        return with_cap(tag)
    if typ == "sticker":
        return with_cap(f"[sticker: {desc}]" if desc else "[sticker]")
    if typ == "poll":
        p = m.get("poll") or {}
        opts = " / ".join(o["text"] for o in p.get("options", []))
        return f"[poll: {clean_text(p.get('question'))} | {opts}]"
    if typ == "media_unknown":
        return with_cap("[media]")
    if typ == "video_note":
        return with_cap("[video note]")
    if typ == "contact":
        return with_cap("[contact card]")
    if typ == "document":
        name = desc or (m.get("file") or m.get("missing_file") or "").rsplit(".", 1)[0]
        return with_cap(f"[document: {name}]" if name else "[document]")
    return with_cap("[file]")


def render_line(m: dict, media: dict, max_words: int = 120) -> str:
    return f"{m['sender']}: {render_body(m, media, max_words)}"


def session_header(ts: datetime) -> str:
    return f"--- {ts.strftime('%a %Y-%m-%d %H:%M')} ---"


def gap_marker(delta: timedelta) -> str:
    mins = delta.total_seconds() / 60
    return f"[{int(round(mins))}m later]" if mins < 60 else f"[{int(round(mins / 60))}h later]"


def to_units(messages: list[dict], media: dict, session_gap_h: float = 6, marker_min: float = 45,
             max_words: int = 120) -> list[dict]:
    """Flatten messages into units: session headers and message lines (with any gap marker).

    Each unit: {"kind": "header"|"msg", "text": str, "session": int, "msg_idx": int|None}
    msg units also carry "sender", "body" (text after "Name: ") and "marker" (gap marker or "").
    """
    units, prev, sess = [], None, -1
    for i, m in enumerate(messages):
        ts = datetime.fromisoformat(m["ts"])
        body = render_body(m, media, max_words)
        line, marker = f"{m['sender']}: {body}", ""
        if prev is None or ts - prev > timedelta(hours=session_gap_h):
            sess += 1
            units.append({"kind": "header", "text": session_header(ts), "session": sess, "msg_idx": None})
        elif ts - prev > timedelta(minutes=marker_min):
            marker = gap_marker(ts - prev)
        units.append({"kind": "msg", "text": f"{marker}\n{line}" if marker else line, "session": sess,
                      "msg_idx": i, "sender": m["sender"], "body": body, "marker": marker})
        prev = ts
    return units


def reply_prompt(context_text: str, speaker: str) -> str:
    """Prompt for one speaker's next message. Training (type B) and inference both use this.
    The model continues with ' <body>' and a newline."""
    return f"{context_text}\n{speaker}:"


def val_start(messages: list[dict], val_fraction: float, session_gap_h: float) -> int:
    """Index of the first validation message: the last `val_fraction` of messages,
    moved forward to the next session start so no session straddles train/val."""
    i = int(len(messages) * (1 - val_fraction))
    gap = timedelta(hours=session_gap_h)
    while 0 < i < len(messages) and (
        datetime.fromisoformat(messages[i]["ts"]) - datetime.fromisoformat(messages[i - 1]["ts"])
    ) <= gap:
        i += 1
    return i


def render_transcript(messages: list[dict], media: dict, **kw) -> str:
    return "\n".join(u["text"] for u in to_units(messages, media, **kw))

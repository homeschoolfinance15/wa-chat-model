"""Stage 1: parse a WhatsApp Android export into data/interim/messages.jsonl.

Usage:  python src/parse.py [--config config.yaml] [--zip path/to/WhatsApp.zip]
"""
from __future__ import annotations

import argparse
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_config, rpath, write_jsonl  # noqa: E402

# Header: "M/D/YY, H:MM<U+202F>AM - rest". Also tolerates 24h exports (no AM/PM).
HDR = re.compile(
    r"^(\d{1,2}/\d{1,2}/\d{2,4}), (\d{1,2}:\d{2})(?:[\s  ]([AaPp]\.?[Mm]\.?))? - (.*)$"
)
# Bidi / invisible marks WhatsApp sprinkles around filenames and mentions.
BIDI = re.compile(r"[‎‏‪-‮⁦-⁩﻿]")
ATTACH = re.compile(r"^(?P<file>.+?\.(?P<ext>[A-Za-z0-9]{2,5})) \(file attached\)\s*(?P<rest>.*)$", re.S)
EDITED = re.compile(r"\s*<This message was edited>\s*$")
DELETED = {"This message was deleted", "You deleted this message",
           "Waiting for this message"}  # last one: a message that never decrypted on the exporting phone
OMITTED = {
    "<Media omitted>": "media_unknown",
    "<Video note omitted>": "video_note",
    "Video note omitted": "video_note",
    "<View once voice message omitted>": "voice",
    "View once voice message omitted": "voice",
}
PREFIX_TYPE = {"IMG": "image", "PTT": "voice", "VID": "video", "STK": "sticker", "AUD": "audio"}
EXT_TYPE = {"vcf": "contact", "pdf": "document"}
OPTION = re.compile(r"^OPTION:\s*(?P<opt>.*?)(?:\s*\((?P<votes>\d+) votes?\))?\s*$")


def classify_file(fname: str) -> str:
    prefix = fname.split("-", 1)[0]
    if prefix in PREFIX_TYPE:
        return PREFIX_TYPE[prefix]
    ext = fname.rsplit(".", 1)[-1].lower()
    return EXT_TYPE.get(ext, "file")


def parse_poll(text: str) -> dict:
    lines = [l for l in text.split("\n")[1:]]
    question_lines, options = [], []
    for l in lines:
        m = OPTION.match(l.strip())
        if m:
            options.append({"text": m["opt"], "votes": int(m["votes"]) if m["votes"] else None})
        elif l.strip() and not options:
            question_lines.append(l.strip())
    return {"question": " ".join(question_lines), "options": options}


def extract_zip(zip_path: Path, dest: Path) -> None:
    """Extract flat, fixing UTF-8 names that zipfile decodes as cp437 (no UTF-8 flag)."""
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not info.flag_bits & 0x800:
                try:
                    name = name.encode("cp437").decode("utf-8")
                except UnicodeError:
                    pass
            name = Path(name).name  # flat folder; also blocks path traversal
            with z.open(info) as src, open(dest / name, "wb") as dst:
                dst.write(src.read())


def norm_name(s: str) -> str:
    return BIDI.sub("", s).strip()


PHONE = re.compile(r"^\+?[\d\s()\-]{7,}$")


def find_chat_file(raw_dir: Path, glob: str) -> Path:
    hits = sorted(raw_dir.glob(glob)) or sorted(raw_dir.glob("*.txt"))
    if not hits:
        sys.exit(f"No chat .txt found in {raw_dir}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--zip", help="unzip this export into raw_dir first")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, pc = cfg["paths"], cfg["parse"]
    raw_dir = rpath(P["raw_dir"])

    zip_path = rpath(args.zip) if args.zip else None
    if zip_path or not any(raw_dir.glob("*.txt")):
        zip_path = zip_path or rpath(P["zip"])
        print(f"Unzipping {zip_path} -> {raw_dir}")
        raw_dir.mkdir(parents=True, exist_ok=True)
        extract_zip(zip_path, raw_dir)

    chat = find_chat_file(raw_dir, P["chat_glob"])
    aliases = {}
    sp = rpath(pc.get("speakers_file") or "speakers.yaml")
    if sp.exists():
        aliases = yaml.safe_load(sp.read_text(encoding="utf-8")) or {}

    fmt_date, fmt_time = pc["date_format"], pc["time_format"]
    records, system_lines, headers = [], 0, 0
    phone_ids: dict[str, str] = {}
    cur = None
    with open(chat, encoding="utf-8-sig") as f:
        for raw in f:
            line = raw.rstrip("\n").rstrip("\r")
            m = HDR.match(line)
            if not m:
                if cur is not None:
                    cur["raw"] += "\n" + line
                continue
            headers += 1
            date_s, time_s, ampm, rest = m.groups()
            if ": " not in rest:
                system_lines += 1
                cur = None  # continuation lines of a system line are dropped too
                continue
            sender, text = rest.split(": ", 1)
            ts_str = f"{date_s} {time_s}" + (f" {ampm.replace('.', '').upper()}" if ampm else "")
            fmt = f"{fmt_date} {fmt_time}" if ampm else f"{fmt_date} %H:%M"
            if len(date_s.split("/")[-1]) == 4:
                fmt = fmt.replace("%y", "%Y")
            ts = datetime.strptime(ts_str, fmt)
            sender = BIDI.sub("", sender).strip()
            if sender in aliases:
                sender = aliases[sender]
            elif pc.get("anonymize_phone_numbers", True) and PHONE.match(sender):
                sender = phone_ids.setdefault(sender, f"Guest {len(phone_ids) + 1}")
            cur = {"ts": ts, "sender": sender, "raw": text}
            records.append(cur)

    present_map = {norm_name(p.name): p.name for p in raw_dir.iterdir() if p.is_file() and p != chat}
    present = set(present_map.values())
    referenced, missing = set(), []
    out = []
    for i, r in enumerate(records):
        text = r["raw"]
        clean = BIDI.sub("", text)
        msg = {"id": i, "ts": r["ts"].isoformat(), "sender": r["sender"], "type": "text",
               "text": "", "file": None, "poll": None, "deleted": False}
        if clean.strip() in DELETED:
            msg["deleted"] = True
            out.append(msg)
            continue
        clean = EDITED.sub("", clean)
        first, _, after = clean.partition("\n")
        if first.strip() in OMITTED:
            msg["type"] = OMITTED[first.strip()]
            msg["text"] = after.strip()  # caption sent with the omitted media
        elif clean.startswith("POLL:"):
            msg["type"] = "poll"
            msg["poll"] = parse_poll(clean)
        elif (a := ATTACH.match(clean)):
            fname = a["file"].strip()
            msg["type"] = classify_file(fname)
            msg["text"] = a["rest"].strip()
            if fname in present_map:
                msg["file"] = present_map[fname]
                referenced.add(present_map[fname])
            else:
                # keep the name for the report, but render as generic tag
                msg["file"] = None
                msg["missing_file"] = fname
                missing.append((msg["id"], fname))
        else:
            msg["text"] = clean.strip()
        out.append(msg)

    write_jsonl(rpath(P["messages"]), out)

    unreferenced = sorted(present - referenced)
    report = rpath(P["missing_report"])
    with open(report, "w", encoding="utf-8") as f:
        f.write(f"# Referenced but missing from export ({len(missing)})\n")
        f.writelines(f"{mid}\t{fn}\n" for mid, fn in missing)
        f.write(f"\n# In export but never referenced ({len(unreferenced)})\n")
        f.writelines(f"{fn}\n" for fn in unreferenced)

    # ---- checks ----
    kept = [m for m in out if not m["deleted"]]
    print(f"chat file:         {chat.name}")
    print(f"headers:           {headers}")
    print(f"system lines:      {system_lines} (dropped)")
    print(f"messages:          {len(out)}  (deleted {len(out) - len(kept)}, kept {len(kept)})")
    print(f"empty senders:     {sum(1 for m in out if not m['sender'])}")
    print(f"date range:        {out[0]['ts'][:10]} .. {out[-1]['ts'][:10]}")
    print(f"edited tags strip: {sum(1 for r in records if '<This message was edited>' in r['raw'])}")
    print(f"multi-line msgs:   {sum(1 for r in records if chr(10) in r['raw'])}")
    print("\nby type:")
    for t, c in Counter(m["type"] for m in kept).most_common():
        print(f"  {t:14s} {c}")
    captions = sum(1 for m in kept if (m["file"] or m.get("missing_file")) and m["text"])
    print(f"  attachments w/ caption: {captions}")
    print(f"  links: {sum(1 for m in kept if 'https://' in m['text'] or 'http://' in m['text'])}")
    print(f"\nmissing files:     {len(missing)}   unreferenced files: {len(unreferenced)}  -> {report}")
    senders = Counter(m["sender"] for m in kept)
    print(f"\nsenders ({len(senders)}):")
    for s, c in senders.most_common():
        print(f"  {c:5d}  {s}")


if __name__ == "__main__":
    main()

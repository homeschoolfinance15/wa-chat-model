"""Stage 2: convert every present media file into text -> data/interim/media_text.jsonl.

Resumable: one JSON line per file is appended as soon as it is done; files already
in the output are skipped. Run on a GPU (Colab) for speed; CPU works but is slow.

Usage:
  python src/media_to_text.py                  # process everything not yet done
  python src/media_to_text.py --only voice     # one kind (voice|audio|image|video|sticker|contact|document)
  python src/media_to_text.py --spot-check 15  # print N random results per kind and exit
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import append_jsonl, load_config, read_jsonl, rpath  # noqa: E402

IMAGE_PROMPT = (
    "Describe this image in at most 20 words, the way a friend would summarize it in a "
    "group chat. Say whether it is a photo, screenshot, meme, or document. If it contains "
    "readable text, give its gist in a few words. Do not identify real people."
)
VIDEO_PROMPT = (
    "These are 3 frames from one short video (start, middle, end). Describe the whole video "
    "in at most 20 words, the way a friend would summarize it in a group chat. If it shows "
    "readable text, give its gist in a few words. Do not identify real people."
)
STICKER_PROMPT = (
    "This is a chat sticker. Describe it in at most 6 words, e.g. 'skull laughing' or "
    "'thumbs up'. Do not identify real people. Reply with the description only."
)
AUDIO_KINDS = {"voice", "audio"}
ORDER = ["contact", "document", "voice", "audio", "video", "image", "sticker"]


# ---------------------------------------------------------------- helpers
def ffprobe_duration(path: Path) -> float | None:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)],
            capture_output=True, text=True, timeout=60,
        ).stdout.strip()
        return round(float(out), 1)
    except Exception:
        return None


def decode_audio(path: Path):
    """Decode any audio/video file to 16 kHz mono float32 with ffmpeg (avoids PyAV version issues)."""
    import numpy as np
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
        capture_output=True,
    )
    return np.frombuffer(r.stdout, dtype=np.float32) if r.returncode == 0 else np.zeros(0, np.float32)


def extract_frames(video: Path, duration: float | None, outdir: Path) -> list[Path]:
    frames = []
    d = duration or 1.0
    for i, frac in enumerate((0.1, 0.5, 0.9)):
        out = outdir / f"f{i}.jpg"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-ss", f"{d * frac:.2f}", "-i", str(video),
             "-frames:v", "1", "-vf", "scale='min(768,iw)':-2", str(out)],
            capture_output=True,
        )
        if out.exists() and out.stat().st_size > 0:
            frames.append(out)
    return frames


def load_image(path: Path):
    from PIL import Image
    im = Image.open(path)
    try:
        im.seek(0)  # first frame of animated webp
    except Exception:
        pass
    im = im.convert("RGBA")
    bg = Image.new("RGBA", im.size, (255, 255, 255, 255))  # stickers are transparent
    im = Image.alpha_composite(bg, im).convert("RGB")
    im.thumbnail((1024, 1024))
    return im


def build_whisper_prompt(messages: list[dict], top_n: int) -> str:
    """Member first names + the most frequent chat words that aren't common English."""
    try:
        from wordfreq import top_n_list
        common = set(top_n_list("en", 40000))
    except ImportError:
        dict_path = Path("/usr/share/dict/words")
        common = set(dict_path.read_text().lower().split()) if dict_path.exists() else set()
    words = Counter()
    for m in messages:
        text = re.sub(r"https?://\S+", " ", m.get("text") or "")
        for w in re.findall(r"[A-Za-z][A-Za-z']{2,}", text):
            lw = w.lower().split("'")[0]
            # skip common English and stretched words like "yooooo"
            if len(lw) > 2 and lw not in common and not re.search(r"(.)\1\1", lw):
                words[lw] += 1
    names = sorted({m["sender"].split()[0] for m in messages if not m["sender"].startswith("Guest")})
    vocab = [w for w, _ in words.most_common(top_n)]
    # faster-whisper keeps the *last* ~224 prompt tokens, so put the most important words last.
    return "Friends chatting. Words and names that come up: " + ", ".join(list(reversed(vocab)) + names) + "."


# ---------------------------------------------------------------- models
class Whisper:
    def __init__(self, cfg: dict, prompt: str):
        import ctranslate2
        from faster_whisper import WhisperModel
        dev = cfg["whisper_device"]
        if dev == "auto":
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        ct = cfg["whisper_compute_type"]
        if ct == "auto":
            ct = "float16" if dev == "cuda" else "int8"
        print(f"[whisper] {cfg['whisper_model']} on {dev}/{ct}")
        self.model = WhisperModel(cfg["whisper_model"], device=dev, compute_type=ct)
        self.prompt = prompt
        self.languages = cfg.get("whisper_languages") or []

    def __call__(self, path: Path) -> tuple[str, str | None]:
        audio = decode_audio(path)
        if audio.size < 16000 * 0.3:  # no / too little audio track
            return "", None
        lang = None
        if self.languages:
            # Auto-detect, but only among the chat's languages: short accented notes
            # otherwise get detected as Dutch/German and come out as gibberish.
            _, _, probs = self.model.detect_language(audio, vad_filter=True)
            allowed = [(l, p) for l, p in probs if l in self.languages]
            lang = max(allowed, key=lambda x: x[1])[0] if allowed else self.languages[0]
        segs, info = self.model.transcribe(
            audio, vad_filter=True, language=lang, beam_size=5,
            initial_prompt=self.prompt, condition_on_previous_text=False,
        )
        text = " ".join(s.text.strip() for s in segs).strip()
        return text, info.language


class VLM:
    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        name = cfg["vlm_model"]
        print(f"[vlm] {name}")
        self.processor = AutoProcessor.from_pretrained(name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            name, device_map="auto",
            dtype=(torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
            if torch.cuda.is_available() else torch.float32,
        ).eval()
        self.max_new = cfg["vlm_max_new_tokens"]

    def __call__(self, images: list, prompt: str) -> str:
        import torch
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return " ".join(text.split()).strip().strip('"').rstrip(".")


def free(obj):
    del obj
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# ---------------------------------------------------------------- main
def spot_check(out_path: Path, n: int):
    rows = read_jsonl(out_path)
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    rng = random.Random(0)
    for kind in ORDER:
        if kind not in by:
            continue
        sample = rng.sample(by[kind], min(n, len(by[kind])))
        print(f"\n=== {kind} ({len(by[kind])} total, showing {len(sample)}) ===")
        for r in sample:
            parts = []
            if r.get("duration_s") is not None:
                parts.append(f"{r['duration_s']:.0f}s")
            if r.get("lang"):
                parts.append(r["lang"])
            meta = f" [{', '.join(parts)}]" if parts else ""
            print(f"- {r['file']}{meta}")
            if r.get("desc"):
                print(f"    desc: {r['desc']}")
            if r.get("transcript"):
                t = r["transcript"]
                print(f"    transcript: {t[:300]}{'…' if len(t) > 300 else ''}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--only", nargs="*", choices=ORDER)
    ap.add_argument("--spot-check", type=int, metavar="N")
    args = ap.parse_args()
    cfg = load_config(args.config)
    P, mc = cfg["paths"], cfg["media"]
    out_path = rpath(P["media_text"])

    if args.spot_check:
        spot_check(out_path, args.spot_check)
        return
    if mc.get("use_api"):
        sys.exit("use_api: true is set, but no cloud backend is wired in. "
                 "This pipeline only runs local models; set use_api: false.")

    messages = [m for m in read_jsonl(rpath(P["messages"])) if not m["deleted"]]
    raw_dir = rpath(P["raw_dir"])
    done = {r["file"] for r in read_jsonl(out_path)}
    todo = defaultdict(list)
    for m in messages:
        f = m.get("file")
        if f and f not in done and m["type"] in ORDER and f not in todo[m["type"]]:
            todo[m["type"]].append(f)
    kinds = [k for k in ORDER if todo[k] and (not args.only or k in args.only)]
    print(f"{len(done)} already done; to do: " + ", ".join(f"{k}={len(todo[k])}" for k in kinds))
    if not kinds:
        return

    # -- no-model kinds
    for kind in ("contact", "document"):
        for f in todo.get(kind, []) if kind in kinds else []:
            desc = "contact card" if kind == "contact" else re.sub(r"[\u200e\u200f\u2066-\u2069]", "", Path(f).stem)
            append_jsonl(out_path, {"file": f, "kind": kind, "desc": desc, "transcript": None, "duration_s": None})

    # -- audio: voice notes, audio files, video soundtracks
    need_audio = [k for k in ("voice", "audio", "video") if k in kinds]
    transcripts: dict[str, tuple[str, str | None, float | None]] = {}
    if need_audio:
        prompt = build_whisper_prompt(messages, mc["prompt_vocab_size"])
        vp = rpath(P["vocab_prompt"])
        vp.write_text(prompt, encoding="utf-8")
        print(f"[whisper] initial_prompt ({len(prompt.split())} words) -> {vp}")
        asr = Whisper(mc, prompt)
        for kind in need_audio:
            for i, f in enumerate(todo[kind], 1):
                path = raw_dir / f
                dur = ffprobe_duration(path)
                text, lang = "", None
                try:
                    text, lang = asr(path)
                except Exception as e:
                    print(f"  ! {f}: {e}")
                print(f"  [{kind} {i}/{len(todo[kind])}] {f} {dur}s {lang}: {text[:80]}")
                if kind == "video":
                    transcripts[f] = (text, lang, dur)  # finished after captioning
                else:
                    append_jsonl(out_path, {"file": f, "kind": kind, "desc": None, "transcript": text,
                                            "duration_s": dur, "lang": lang})
        free(asr)

    # -- vision: videos (frames), images, stickers
    need_vision = [k for k in ("video", "image", "sticker") if k in kinds]
    if need_vision:
        vlm = VLM(mc)
        for kind in need_vision:
            for i, f in enumerate(todo[kind], 1):
                path = raw_dir / f
                desc, row = "", {"file": f, "kind": kind}
                try:
                    if kind == "video":
                        text, lang, dur = transcripts.get(f, ("", None, ffprobe_duration(path)))
                        with tempfile.TemporaryDirectory() as td:
                            frames = extract_frames(path, dur, Path(td))
                            if frames:
                                desc = vlm([load_image(p) for p in frames], VIDEO_PROMPT)
                        row.update(transcript=text, duration_s=dur, lang=lang)
                    elif kind == "image":
                        desc = vlm([load_image(path)], IMAGE_PROMPT)
                        row.update(transcript=None, duration_s=None)
                    else:
                        desc = vlm([load_image(path)], STICKER_PROMPT)
                        desc = " ".join(desc.split()[:6]).lower()
                        row.update(transcript=None, duration_s=None)
                except Exception as e:
                    print(f"  ! {f}: {e}")
                    if kind == "video":
                        row.setdefault("transcript", transcripts.get(f, ("",))[0])
                        row.setdefault("duration_s", ffprobe_duration(path))
                row["desc"] = desc
                print(f"  [{kind} {i}/{len(todo[kind])}] {f}: {desc}")
                append_jsonl(out_path, row)
        free(vlm)

    rows = read_jsonl(out_path)
    print(f"\nDone. {len(rows)} media files described: {dict(Counter(r['kind'] for r in rows))}")
    print(f"Review a sample with:  python src/media_to_text.py --spot-check 15")


if __name__ == "__main__":
    main()

"""Pre-record every word, definition and sentence in words.js with the Kokoro voice.

Usage: python make_audio.py <models_dir> [--only N] [--voice af_heart]
Writes audio/w/<slug>.m4a (word), audio/d/<slug>.m4a (definition), audio/s/<slug>.m4a (sentence).
Existing files are skipped, so it can be stopped and resumed.
"""
import json, re, subprocess, sys, tempfile, time, unicodedata
from pathlib import Path

import soundfile as sf
from kokoro_onnx import Kokoro

ROOT = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
models = Path(args[0])
only = int(args[args.index("--only") + 1]) if "--only" in args else None
voice = args[args.index("--voice") + 1] if "--voice" in args else "af_heart"


def slug(word):
    """Must match audioSlug() in index.html."""
    s = unicodedata.normalize("NFD", word)
    s = "".join(c for c in s if not unicodedata.combining(c)).strip().lower()
    s = s.replace("‘", "'").replace("’", "'")
    return re.sub(r"[^a-z0-9]+", "-", s).strip("-")


src = (ROOT / "words.js").read_text(encoding="utf-8")
lists = json.loads(src[src.index("[", src.index("WORD_LISTS")): src.rstrip().rstrip(";").rindex("]") + 1])

jobs, seen = [], {}
for l in lists:
    for e in l["words"]:
        w, d, s = (e if isinstance(e, list) else [e, "", ""])
        k = slug(w)
        if k in seen and seen[k] != w.lower():
            print(f"WARNING slug clash: {w!r} vs {seen[k]!r}")
        seen[k] = w.lower()
        jobs.append(("w", k, w, 0.9))
        if d: jobs.append(("d", k, d[0].upper() + d[1:] + ".", 1.0))
        if s: jobs.append(("s", k, s, 1.0))

uniq, done_keys = [], set()
for j in jobs:
    if (j[0], j[1]) not in done_keys:
        done_keys.add((j[0], j[1])); uniq.append(j)
jobs = uniq[:only] if only else uniq
print(f"{len(jobs)} clips to make")

kokoro = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))
tmp = Path(tempfile.mkdtemp())
t0, made = time.time(), 0
for i, (kind, k, text, speed) in enumerate(jobs, 1):
    out = ROOT / "audio" / kind / f"{k}.m4a"
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    samples, sr = kokoro.create(text, voice=voice, speed=speed, lang="en-us")
    wav = tmp / "clip.wav"
    sf.write(wav, samples, sr)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "48000", "-c", "1", str(wav), str(out)], check=True)
    made += 1
    if made % 100 == 0:
        print(f"{i}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
print(f"done: made {made} clips in {time.time() - t0:.0f}s")

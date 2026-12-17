"""Record every word and its own.js example sentence with the built-in Kokoro voice, polished.

Each word is spoken from its checked American pronunciation in own.js (the ipa field), so the voice
doesn't guess unusual words; in the sentence, the word is replaced by that same pronunciation.
The voice is Kokoro's "Michael" with a touch of the British "George" and "Fable" blended in (VOICE_MIX),
polished by tools/polish.py (warm EQ, softer "s" sounds, gentle compression, a small natural room).
Usage: <kokoro venv>/bin/python -I tools/record_voice.py <dir with kokoro-v1.0.onnx + voices-v1.0.bin>
         [--force] [--part i/n] [--only word,word]
Writes audio/w/<slug>.m4a (word) and audio/o/<slug>.m4a (sentence). Existing files are kept unless --force.
"""
import json, re, subprocess, sys, tempfile, time, unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

sys.path.insert(0, str(Path(__file__).resolve().parent))
from polish import polish   # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
models = Path(args[0])
force = "--force" in args
only = set(args[args.index("--only") + 1].lower().split(",")) if "--only" in args else None
VOICE_MIX = {"am_michael": 0.7, "bm_george": 0.15, "bm_fable": 0.15}
WORD_SPEED, SENT_SPEED, POLISH = 0.93, 1.0, 3   # natural talking speed


def slug(word):
    """Must match audioSlug() in index.html."""
    s = unicodedata.normalize("NFD", word)
    s = "".join(c for c in s if not unicodedata.combining(c)).strip().lower()
    return re.sub(r"[^a-z0-9]+", "-", s.replace("‘", "'").replace("’", "'")).strip("-")


kokoro = Kokoro(str(models / "kokoro-v1.0.onnx"), str(models / "voices-v1.0.bin"))
VOICE = sum(kokoro.get_voice_style(n) * x for n, x in VOICE_MIX.items())


def sentence_phonemes(sent, word, ipa):
    """American phonemes for the sentence, with the word itself from its checked pronunciation."""
    m = re.search(r"(?<![\w'-])" + re.escape(word) + r"(?![\w'-])", sent)
    assert m, (word, sent)
    before, after = sent[:m.start()], sent[m.end():]
    p = re.match(r"^[,.;:!?]*", after).group(0)
    ph = lambda t: kokoro.tokenizer.phonemize(t, "en-us").strip() if t.strip() else ""
    return " ".join(x for x in [ph(before), ipa + p, ph(after[len(p):])] if x)


o = (ROOT / "own.js").read_text(encoding="utf-8")
own = json.loads(o[o.index("{", o.index("OWN")): o.rstrip().rstrip(";").rindex("}") + 1])
src = (ROOT / "words.js").read_text(encoding="utf-8")
lists = json.loads(src[src.index("[", src.index("WORD_LISTS")): src.index(";\n", src.index("WORD_LISTS"))])
words = {}
for l in lists:
    for e in l["words"]:
        w = e[0] if isinstance(e, list) else e
        words.setdefault(w.lower(), w)

jobs = []
for k, w in words.items():
    if only and k not in only:
        continue
    if k not in own:
        print("no own.js entry yet:", w); continue
    _pos, _d, sent, ipa, _say = own[k]
    jobs.append(("w", slug(w), w, ipa, WORD_SPEED, None))
    jobs.append(("o", slug(w), w, ipa, SENT_SPEED, sent))
if "--part" in args:   # e.g. --part 2/3 records every third clip, so several copies can run at once
    i, n = map(int, args[args.index("--part") + 1].split("/"))
    jobs = jobs[i - 1::n]
print(f"{len(jobs)} clips", flush=True)

tmp = Path(tempfile.mkdtemp())
t0, made = time.time(), 0
for kind, k, w, ipa, speed, sent in jobs:
    out = ROOT / "audio" / kind / f"{k}.m4a"
    if out.exists() and not force:
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    text = ipa if sent is None else sentence_phonemes(sent, w, ipa)
    a, sr = kokoro.create(text, voice=VOICE, speed=speed, is_phonemes=True)
    wav = tmp / "clip.wav"
    sf.write(wav, polish(a, sr, POLISH), sr)
    subprocess.run(["afconvert", "-f", "m4af", "-d", "aac", "-b", "64000", "-c", "1", str(wav), str(out)], check=True)
    made += 1
    if made % 100 == 0:
        print(f"{made}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)
print(f"done: made {made} clips in {time.time() - t0:.0f}s")

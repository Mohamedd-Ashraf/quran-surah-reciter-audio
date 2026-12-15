"""Run the v2 phoneme engine over a reference set (eval/fetch_gold.py output).

Usage:
    python eval/run_v2.py --gold eval_data/6 --out pred_v2/ar.husary [--limit N]
then:
    python eval/evaluate.py --gold eval_data/6 --pred pred_v2/ar.husary
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from align.phoneme_engine import SAMPLE_RATE, PhonemeEngine  # noqa: E402
from align.v2_schema import to_v2_json, write_v2_json  # noqa: E402
from text.load_quran import ayah_entry  # noqa: E402
from text.phonetize import phonetize_ayah  # noqa: E402
from text.tokenize import api_words_from_text  # noqa: E402


def load_mp3(path: Path):
    import miniaudio
    import numpy as np

    d = miniaudio.decode_file(str(path), nchannels=1, sample_rate=SAMPLE_RATE,
                              output_format=miniaudio.SampleFormat.FLOAT32)
    return np.asarray(d.samples, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    gold = json.loads((args.gold / "gold.json").read_text(encoding="utf-8"))
    engine = PhonemeEngine()
    keys = list(gold["segments"])
    if args.limit:
        keys = keys[: args.limit]
    audio_s = 0.0
    t0 = time.time()
    fails = []
    for key in keys:
        s, a = (int(x) for x in key.split(":"))
        mp3 = args.gold / f"{s:03d}{a:03d}.mp3"
        words = api_words_from_text(ayah_entry(s, a)["aya_text"])
        try:
            ref = phonetize_ayah(s, a, words)
            if ref is None:
                raise ValueError("word_map")
            wave = load_mp3(mp3)
            audio_s += len(wave) / SAMPLE_RATE
            out = engine.align(wave, ref, words)
            data = to_v2_json(reciter_id=gold["reciterId"], surah=s, ayah=a,
                              audio_file=mp3.name, out=out)
            write_v2_json(data, args.out / str(s) / f"{a}.json")
        except Exception as exc:  # noqa: BLE001
            fails.append((key, repr(exc)[:120]))
    wall = time.time() - t0
    print(json.dumps({"ayahs": len(keys), "fails": fails, "audioS": round(audio_s, 1),
                      "wallS": round(wall, 1),
                      "rtf": round(wall / audio_s, 3) if audio_s else None}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

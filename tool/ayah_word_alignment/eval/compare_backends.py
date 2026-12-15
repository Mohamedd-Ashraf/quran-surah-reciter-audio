"""E8: torch vs ONNX (int8) acoustic model on a reference set.

Runs both backends over the ayahs of a gold dir (eval/fetch_gold.py output,
mp3s next to gold.json), scores each with :func:`evaluate.score`, and reports
the real-time factor. Prints SWITCH or KEEP-TORCH by the E8 rule: switch only
if start-within-100 ms drops by less than 1 point.

    python eval/compare_backends.py --gold eval_data/6 --onnx build/muaalem_int8.onnx \\
        --out build/cmp [--limit 40]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))

from align.phoneme_engine import SAMPLE_RATE, PhonemeEngine  # noqa: E402
from align.v2_schema import to_v2_json, write_v2_json  # noqa: E402
from evaluate import score  # noqa: E402
from runner.run_shard_v2 import load_mp3  # noqa: E402
from text.load_quran import ayah_entry  # noqa: E402
from text.phonetize import phonetize_ayah  # noqa: E402
from text.tokenize import api_words_from_text  # noqa: E402

MAX_DROP = 1.0


def run(engine: PhonemeEngine, gold: Path, out: Path, keys: list[str]) -> float:
    audio = wall = 0.0
    for key in keys:
        s, a = (int(x) for x in key.split(":"))
        words = api_words_from_text(ayah_entry(s, a)["aya_text"])
        ref = phonetize_ayah(s, a, words)
        if ref is None:
            continue
        wave = load_mp3(gold / f"{s:03d}{a:03d}.mp3")
        t = time.time()
        res = engine.align(wave, ref, words)
        wall += time.time() - t
        audio += len(wave) / SAMPLE_RATE
        write_v2_json(to_v2_json(reciter_id="cmp", surah=s, ayah=a,
                                 audio_file=f"{s:03d}{a:03d}.mp3", out=res),
                      out / str(s) / f"{a}.json")
    return wall / audio if audio else 0.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    keys = list(json.loads((args.gold / "gold.json").read_text(encoding="utf-8"))["segments"])
    if args.limit:
        keys = keys[: args.limit]
    rtf_t = run(PhonemeEngine(), args.gold, args.out / "torch", keys)
    rtf_o = run(PhonemeEngine(onnx_path=str(args.onnx)), args.gold, args.out / "onnx", keys)
    st, so = score(args.gold, args.out / "torch"), score(args.gold, args.out / "onnx")
    drop = st["startWithin100"] - so["startWithin100"]
    rep = {"ayahs": len(keys), "rtfTorch": round(rtf_t, 3), "rtfOnnx": round(rtf_o, 3),
           "speedup": round(rtf_t / rtf_o, 2) if rtf_o else None,
           "torch": st, "onnx": so, "startWithin100Drop": round(drop, 1),
           "decision": "SWITCH" if drop < MAX_DROP else "KEEP-TORCH"}
    print(json.dumps(rep, indent=2))
    (args.out / "compare.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

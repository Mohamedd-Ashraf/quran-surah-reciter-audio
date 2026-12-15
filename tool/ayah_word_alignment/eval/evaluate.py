"""Score word-alignment JSON against the quran.com reference set.

Predictions are any tree laid out as ``<pred>/<surah>/<ayah>.json`` (v1 or v2
schema; only ``words[].startMs/endMs`` and ``durationMs`` are read, plus
``speechStartMs/speechEndMs`` when present — v2's speech-only edges).

Ayahs are skipped (and counted) when the word count differs from the gold or
when the prediction's audio duration differs from the gold audio by more than
``--max-duration-delta-ms`` (different file / trimming → not comparable).

Usage:
    python eval/evaluate.py --gold eval_data/6 --pred <tree> [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hand_labels import HAND_DIR, load_labels, score_hand  # noqa: E402


def audio_duration_ms(path: Path) -> int | None:
    try:
        import miniaudio

        info = miniaudio.mp3_get_file_info(str(path))
        return int(round(info.duration * 1000))
    except Exception:  # noqa: BLE001
        return None


def _edges(word: dict, speech: bool) -> tuple[int, int]:
    if speech and "speechStartMs" in word and "speechEndMs" in word:
        return int(word["speechStartMs"]), int(word["speechEndMs"])
    return int(word["startMs"]), int(word["endMs"])


def score(gold_dir: Path, pred_root: Path, *, speech: bool = True,
          max_duration_delta_ms: int = 120) -> dict:
    gold = json.loads((gold_dir / "gold.json").read_text(encoding="utf-8"))
    start_err: list[int] = []
    end_err: list[int] = []
    skipped = {"missing": 0, "word_count": 0, "duration": 0}
    ayahs = 0
    worst: list[tuple[int, str]] = []
    for key, segs in gold["segments"].items():
        s, a = (int(x) for x in key.split(":"))
        pred_path = pred_root / str(s) / f"{a}.json"
        if not pred_path.is_file():
            skipped["missing"] += 1
            continue
        pred = json.loads(pred_path.read_text(encoding="utf-8"))
        words = pred.get("words") or []
        gold_words = {int(w): (int(st), int(en)) for w, st, en in segs}
        if len(words) != max(gold_words) or len(gold_words) != len(words):
            skipped["word_count"] += 1
            continue
        mp3 = gold_dir / f"{s:03d}{a:03d}.mp3"
        gdur = audio_duration_ms(mp3)
        pdur = int(pred.get("durationMs") or 0)
        if gdur is not None and pdur and abs(gdur - pdur) > max_duration_delta_ms:
            skipped["duration"] += 1
            continue
        ayahs += 1
        a_err = []
        for w in words:
            gs, ge = gold_words[int(w["index"])]
            ps, pe = _edges(w, speech)
            start_err.append(abs(ps - gs))
            end_err.append(abs(pe - ge))
            a_err.append(abs(ps - gs))
        worst.append((max(a_err), key))

    def pct(errs: list[int], ms: int) -> float:
        return round(100.0 * sum(1 for e in errs if e <= ms) / len(errs), 1) if errs else 0.0

    worst.sort(reverse=True)
    return {
        "ayahs": ayahs,
        "words": len(start_err),
        "skipped": skipped,
        "startMedianMs": statistics.median(start_err) if start_err else None,
        "startMeanMs": round(statistics.mean(start_err), 1) if start_err else None,
        "endMedianMs": statistics.median(end_err) if end_err else None,
        "endMeanMs": round(statistics.mean(end_err), 1) if end_err else None,
        "startWithin50": pct(start_err, 50),
        "startWithin100": pct(start_err, 100),
        "startWithin200": pct(start_err, 200),
        "endWithin100": pct(end_err, 100),
        "endWithin200": pct(end_err, 200),
        "worstAyahs": [k for _, k in worst[:5]],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, help="quran.com reference dir (gold.json)")
    ap.add_argument("--hand", type=Path, nargs="?", const=HAND_DIR,
                    help="E3: score against verified hand labels (default "
                         "eval/hand_labels); --pred is then <root>/<reciterId>/...")
    ap.add_argument("--include-drafts", action="store_true",
                    help="with --hand: also score unverified drafts (debug only)")
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--no-speech-edges", action="store_true")
    ap.add_argument("--max-duration-delta-ms", type=int, default=120)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.hand is not None:
        labels = load_labels(args.hand, include_drafts=args.include_drafts)
        res = score_hand(labels, args.pred)
    elif args.gold is not None:
        res = score(args.gold, args.pred, speech=not args.no_speech_edges,
                    max_duration_delta_ms=args.max_duration_delta_ms)
    else:
        ap.error("give --gold or --hand")
    print(json.dumps(res, indent=2))
    if args.json:
        args.json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

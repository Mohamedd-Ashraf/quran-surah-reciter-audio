"""Release gate (E3): may a candidate engine output be published?

Prefers verified hand labels (eval/hand_labels); falls back to the quran.com
reference timings only while fewer than ``--min-verified`` labels exist, and
says so. Exit code 0 = pass, 1 = fail.

    python eval/release_gate.py --candidate pred_v2 --baseline pred_v1 \\
        [--gold-dir eval_data/6 --gold-reciter ar.husary]

Trees are laid out ``<root>/<reciterId>/<surah>/<ayah>.json``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import score  # noqa: E402
from hand_labels import HAND_DIR, load_labels, score_hand  # noqa: E402

# Candidate must not be worse than baseline by more than this many points.
MAX_START100_DROP = 1.0
# Absolute floors on hand labels (madd analysis has no v1 baseline).
MIN_MADD_TYPE_ACCURACY = 90.0
MIN_MADD_HARAKAT_WITHIN1 = 75.0


def decide(cand: dict, base: dict | None, *, hand: bool) -> list[str]:
    problems = []
    if base is not None:
        if cand["startWithin100"] < base["startWithin100"] - MAX_START100_DROP:
            problems.append(f"startWithin100 {cand['startWithin100']} < baseline "
                            f"{base['startWithin100']} - {MAX_START100_DROP}")
        if (cand.get("startMeanMs") or 0) > (base.get("startMeanMs") or 0) * 1.05:
            problems.append(f"startMeanMs {cand['startMeanMs']} > baseline "
                            f"{base['startMeanMs']} * 1.05")
    if hand:
        ta = cand.get("maddTypeAccuracy")
        hw = cand.get("maddHarakatWithin1")
        if ta is not None and ta < MIN_MADD_TYPE_ACCURACY:
            problems.append(f"maddTypeAccuracy {ta} < {MIN_MADD_TYPE_ACCURACY}")
        if hw is not None and hw < MIN_MADD_HARAKAT_WITHIN1:
            problems.append(f"maddHarakatWithin1 {hw} < {MIN_MADD_HARAKAT_WITHIN1}")
        if cand.get("missingPred"):
            problems.append(f"{cand['missingPred']} labelled ayahs have no prediction")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--hand", type=Path, default=HAND_DIR)
    ap.add_argument("--min-verified", type=int, default=30)
    ap.add_argument("--gold-dir", type=Path, help="fallback quran.com reference")
    ap.add_argument("--gold-reciter", help="reciter id of --gold-dir")
    args = ap.parse_args(argv)

    labels = load_labels(args.hand)
    if len(labels) >= args.min_verified:
        cand = score_hand(labels, args.candidate)
        base = score_hand(labels, args.baseline) if args.baseline else None
        source, hand = f"hand labels ({len(labels)} verified)", True
    elif args.gold_dir and args.gold_reciter:
        print(f"only {len(labels)} verified hand labels (< {args.min_verified}); "
              "FALLING BACK to quran.com reference timings")
        cand = score(args.gold_dir, args.candidate / args.gold_reciter)
        base = (score(args.gold_dir, args.baseline / args.gold_reciter)
                if args.baseline else None)
        source, hand = "quran.com reference", False
    else:
        print(f"only {len(labels)} verified hand labels and no --gold-dir: cannot gate")
        return 1
    problems = decide(cand, base, hand=hand)
    print(json.dumps({"source": source, "candidate": cand, "baseline": base,
                      "pass": not problems, "problems": problems}, indent=2,
                     ensure_ascii=False))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())

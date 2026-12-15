"""Reciter consistency profile (tasweyah) over a reciter's v2 tree (E6).

A reciter should give every madd of one type the same length throughout a
recitation (e.g. munfasil always 4, or always 2). This scans
``word-alignment-v2/{rid}/**/*.json``, takes the trusted measurements per madd
type, and writes ``word-alignment-v2/{rid}/_profile.json``:

    {
      "schemaVersion": 1, "reciterId": "ar.husary", "ayahs": 6236,
      "harakaMs": 118.0,
      "maddTypes": {
        "munfasil": {"medianHarakat": 4, "trusted": 2010, "total": 2431,
                      "consistency": 0.91, "distribution": {"2": 12, "4": 1830, ...}},
        ...
      },
      "inconsistent": [{"surah": 2, "ayah": 4, "word": 3, "type": "munfasil",
                        "measuredHarakat": 2, "medianHarakat": 4}, ...]
    }

The app uses ``medianHarakat`` as the tatweel length for madds whose own
measurement is uncertain.

    python runner/reciter_profile.py --tree word-alignment-v2 --reciter-id ar.husary
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

PROFILE_NAME = "_profile.json"
TRUSTED_VERDICTS = ("ok", "long", "short")
MIN_CONFIDENCE = 0.6
# Types whose length is the reciter's choice and must stay consistent.
CHOICE_TYPES = ("munfasil", "muttasil", "arid", "lin", "badal")
# |measured - median| at or above this is flagged as inconsistent.
INCONSISTENT_DELTA = 2
MAX_FLAGGED = 1000


def is_trusted(m: dict[str, Any]) -> bool:
    return (
        m.get("verdict") in TRUSTED_VERDICTS
        and float(m.get("confidence") or 0) >= MIN_CONFIDENCE
        and int(m.get("measuredHarakat") or 0) > 0
    )


def iter_ayahs(root: Path) -> Iterable[dict[str, Any]]:
    for f in sorted(root.rglob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if data.get("schemaVersion") == 2:
            yield data


def build_profile(reciter_id: str, ayahs: Iterable[dict[str, Any]]) -> dict[str, Any]:
    measured: dict[str, list[int]] = defaultdict(list)
    totals: Counter[str] = Counter()
    instances: list[tuple[int, int, int, str, int]] = []
    haraka: list[float] = []
    n = 0
    for data in ayahs:
        n += 1
        h = (data.get("meta") or {}).get("harakaMs")
        if isinstance(h, (int, float)) and h > 0:
            haraka.append(float(h))
        for w in data.get("words") or []:
            for m in w.get("madd") or []:
                t = str(m.get("type") or "")
                totals[t] += 1
                if not is_trusted(m):
                    continue
                c = int(m["measuredHarakat"])
                measured[t].append(c)
                instances.append((int(data["surah"]), int(data["ayah"]),
                                  int(w.get("index", 0)), t, c))

    types: dict[str, Any] = {}
    medians: dict[str, int] = {}
    for t in sorted(totals):
        vals = measured.get(t, [])
        entry: dict[str, Any] = {"trusted": len(vals), "total": totals[t]}
        if vals:
            med = int(round(statistics.median(vals)))
            medians[t] = med
            near = sum(1 for v in vals if abs(v - med) < INCONSISTENT_DELTA)
            entry.update(
                medianHarakat=med,
                consistency=round(near / len(vals), 3),
                distribution={str(k): v for k, v in sorted(Counter(vals).items())},
            )
        types[t] = entry

    flagged = [
        {"surah": s, "ayah": a, "word": w, "type": t, "measuredHarakat": c,
         "medianHarakat": medians[t]}
        for s, a, w, t, c in instances
        if t in CHOICE_TYPES and t in medians and abs(c - medians[t]) >= INCONSISTENT_DELTA
    ]
    return {
        "schemaVersion": 1,
        "reciterId": reciter_id,
        "ayahs": n,
        "harakaMs": round(statistics.median(haraka), 1) if haraka else None,
        "maddTypes": types,
        "inconsistentCount": len(flagged),
        "inconsistent": flagged[:MAX_FLAGGED],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=Path("word-alignment-v2"))
    ap.add_argument("--reciter-id", required=True)
    args = ap.parse_args(argv)
    root = args.tree / args.reciter_id
    if not root.is_dir():
        print(f"no tree at {root}", file=sys.stderr)
        return 1
    prof = build_profile(args.reciter_id, iter_ayahs(root))
    (root / PROFILE_NAME).write_text(
        json.dumps(prof, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    summary = {t: (v.get("medianHarakat"), v.get("consistency"))
               for t, v in prof["maddTypes"].items()}
    print(f"{args.reciter_id}: ayahs={prof['ayahs']} medians={summary} "
          f"inconsistent={prof['inconsistentCount']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

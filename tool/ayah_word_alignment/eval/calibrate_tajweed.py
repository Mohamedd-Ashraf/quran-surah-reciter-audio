"""Calibrate ghunnah / qalqala verdicts on expert data (E7 production tuning).

There are no verified human labels yet (E3), so calibration uses the published
v2 trees of ~47 professional reciters: an expert reciter is assumed to apply
ghunnah and qalqala correctly, so any "short", "long" or "missing" on their
audio is counted as an engine false alarm.

What the data shows (2026-12, ~590k ghunnah, ~166k qalqala events):
  * absolute ghunnah length in harakat is NOT comparable across reciters
    (mushaddad median 3.3 harakat for one reciter, 10 for another) because the
    haraka unit and the measured nasal span depend on style and on the model's
    spike quantisation;
  * relative to the reciter's own median the spread is much tighter, so the
    verdict is made on ``ratio = durationHarakat / reciterMedian[subtype]``;
  * even so, a few reciters stay multimodal, so outside the calibrated band the
    verdict is "uncertain", never "short"/"long": on reciter audio we never
    claim an error we cannot back.

Input: the tajweed CSV written by the tree scan (one row per event):
    reciter,surah,ayah,word,kind,subtype,dh,prob,verdict,spanMs,harakaMs

Outputs (``--out`` directory):
    tajweed_calibration.json     table used by the engine and the app
    tajweed_calibration.md       human report
    tajweed_calibration.g.dart   const table for lib/core/audio/word_alignment/

    python eval/calibrate_tajweed.py --csv scan/tajweed.csv --out eval/ \
        --dart ../../lib/core/audio/word_alignment/tajweed_calibration.g.dart
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Iterable

SUBTYPES = ("ikhfa", "mushaddad")
# Band quantiles of the pooled ratio distribution.
BAND_LO_Q = 0.01
BAND_HI_Q = 0.99
# A reciter needs at least this many events for its own median.
MIN_EVENTS = 200
# Production gate: mean held-out out-of-band rate must stay at or below this.
MAX_MEAN_HELD_OUT = 0.03
CONFIDENCE_CAP = 0.95


def quantile(sorted_xs: list[float], q: float) -> float:
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_xs:
        raise ValueError("empty")
    if len(sorted_xs) == 1:
        return sorted_xs[0]
    pos = q * (len(sorted_xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_xs) - 1)
    frac = pos - lo
    return sorted_xs[lo] * (1 - frac) + sorted_xs[hi] * frac


def read_rows(path: Path) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def _float(v: str | None) -> float | None:
    try:
        return float(v) if v not in (None, "") else None
    except ValueError:
        return None


def calibrate(rows: Iterable[dict[str, str]]) -> dict:
    ghunnah: dict[str, dict[str, list[float]]] = {s: defaultdict(list) for s in SUBTYPES}
    qal_total: dict[str, int] = defaultdict(int)
    qal_missing: dict[str, int] = defaultdict(int)
    qal_ok_probs: list[float] = []
    for r in rows:
        kind = r.get("kind")
        rid = r.get("reciter") or ""
        if kind == "ghunnah":
            st = r.get("subtype")
            dh = _float(r.get("dh"))
            if st in ghunnah and dh is not None and dh > 0:
                ghunnah[st][rid].append(dh)
        elif kind == "qalqalah":
            qal_total[rid] += 1
            if r.get("verdict") == "missing":
                qal_missing[rid] += 1
            else:
                p = _float(r.get("prob"))
                if p is not None:
                    qal_ok_probs.append(p)

    out: dict = {"schemaVersion": 1, "ghunnah": {}, "qalqalah": {}}
    for st in SUBTYPES:
        per = {rid: xs for rid, xs in ghunnah[st].items() if len(xs) >= MIN_EVENTS}
        if not per:
            continue
        medians = {rid: statistics.median(xs) for rid, xs in per.items()}
        ratios = {rid: sorted(x / medians[rid] for x in xs) for rid, xs in per.items()}
        pooled = sorted(x for xs in ratios.values() for x in xs)
        lo, hi = quantile(pooled, BAND_LO_Q), quantile(pooled, BAND_HI_Q)
        held = {}
        for rid in ratios:
            rest = sorted(x for k, xs in ratios.items() if k != rid for x in xs)
            if not rest:
                continue
            hlo, hhi = quantile(rest, BAND_LO_Q), quantile(rest, BAND_HI_Q)
            te = ratios[rid]
            held[rid] = sum(1 for x in te if x < hlo or x > hhi) / len(te)
        mean_held = statistics.fmean(held.values()) if held else 1.0
        production = mean_held <= MAX_MEAN_HELD_OUT
        out["ghunnah"][st] = {
            "ratioBand": [round(lo, 3), round(hi, 3)],
            "pooledMedianHarakat": round(statistics.median(
                [x for xs in per.values() for x in xs]), 2),
            "reciterMedianHarakat": {k: round(v, 2) for k, v in sorted(medians.items())},
            "heldOutOutOfBand": {k: round(v, 4) for k, v in sorted(held.items())},
            "meanHeldOutOutOfBand": round(mean_held, 4),
            "production": production,
            "okConfidence": round(min(CONFIDENCE_CAP, 1 - mean_held), 2)
            if production else 0.6,
            "events": len(pooled),
        }
    total = sum(qal_total.values())
    missing = sum(qal_missing.values())
    ok_probs = sorted(qal_ok_probs)
    out["qalqalah"] = {
        "events": total,
        "expertMissingRate": round(missing / total, 4) if total else None,
        "perReciterMissingRate": {
            k: round(qal_missing[k] / v, 4) for k, v in sorted(qal_total.items()) if v
        },
        # An expert "missing" is a false alarm far more often than not, so it
        # is reported as uncertain on reciter audio.
        "missingOnReciterAudio": "uncertain",
        "okProbabilityP05": round(quantile(ok_probs, 0.05), 3) if ok_probs else None,
        "okConfidence": round(min(CONFIDENCE_CAP, 1 - missing / total), 2) if total else 0.6,
    }
    return out


def render_md(cal: dict) -> str:
    lines = ["# Tajweed calibration (E7)", "",
             "Expert-data calibration: an expert reciter flagged short/long/missing "
             "counts as an engine false alarm.", ""]
    for st, g in cal["ghunnah"].items():
        lines += [f"## Ghunnah: {st}", "",
                  f"- events: {g['events']}",
                  f"- ratio band (event / reciter median): {g['ratioBand']}",
                  f"- pooled median: {g['pooledMedianHarakat']} harakat",
                  f"- mean held-out out-of-band rate: {g['meanHeldOutOutOfBand']:.2%}",
                  f"- production: {'yes' if g['production'] else 'no (shown as uncertain)'}"
                  f", ok confidence {g['okConfidence']}", "",
                  "| reciter | median harakat | held-out out-of-band |", "|---|---|---|"]
        for rid, m in g["reciterMedianHarakat"].items():
            lines.append(f"| {rid} | {m} | {g['heldOutOutOfBand'].get(rid, 0):.1%} |")
        lines.append("")
    q = cal["qalqalah"]
    lines += ["## Qalqala", "", f"- events: {q['events']}",
              f"- expert 'missing' rate: {q['expertMissingRate']:.2%} (shown as uncertain)",
              f"- ok confidence: {q['okConfidence']}", ""]
    return "\n".join(lines)


def render_dart(cal: dict) -> str:
    def dmap(d: dict) -> str:
        return "{" + ", ".join(f"'{k}': {float(v)}" for k, v in d.items()) + "}"

    parts = ["// GENERATED by tool/ayah_word_alignment/eval/calibrate_tajweed.py.",
             "// Do not edit by hand: re-run the script on a fresh tree scan.",
             "",
             "/// Calibrated band for one ghunnah subtype (see TajweedVerdictPolicy).",
             "class GhunnahCalibration {",
             "  final double ratioLo;",
             "  final double ratioHi;",
             "  final double pooledMedianHarakat;",
             "  final bool production;",
             "  final double okConfidence;",
             "  final Map<String, double> reciterMedianHarakat;",
             "  const GhunnahCalibration({required this.ratioLo, required this.ratioHi,",
             "      required this.pooledMedianHarakat, required this.production,",
             "      required this.okConfidence, required this.reciterMedianHarakat});",
             "}",
             "",
             "const Map<String, GhunnahCalibration> kGhunnahCalibration = {"]
    for st, g in cal["ghunnah"].items():
        parts += [f"  '{st}': GhunnahCalibration(",
                  f"    ratioLo: {g['ratioBand'][0]},",
                  f"    ratioHi: {g['ratioBand'][1]},",
                  f"    pooledMedianHarakat: {float(g['pooledMedianHarakat'])},",
                  f"    production: {'true' if g['production'] else 'false'},",
                  f"    okConfidence: {float(g['okConfidence'])},",
                  f"    reciterMedianHarakat: {dmap(g['reciterMedianHarakat'])},",
                  "  ),"]
    parts += ["};", "",
              f"const double kQalqalaOkConfidence = {float(cal['qalqalah']['okConfidence'])};",
              ""]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dart", type=Path)
    a = ap.parse_args(argv)
    cal = calibrate(read_rows(a.csv))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tajweed_calibration.json").write_text(
        json.dumps(cal, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "tajweed_calibration.md").write_text(render_md(cal), encoding="utf-8")
    if a.dart:
        a.dart.write_text(render_dart(cal), encoding="utf-8", newline="\n")
    for st, g in cal["ghunnah"].items():
        print(st, g["ratioBand"], "held-out", g["meanHeldOutOutOfBand"],
              "production", g["production"])
    print("qalqalah missing", cal["qalqalah"]["expertMissingRate"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

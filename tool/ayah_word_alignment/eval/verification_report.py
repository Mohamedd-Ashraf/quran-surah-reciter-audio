"""Aggregate E3 automated-review records into reports.

    python eval/verification_report.py <run_dir> --out <report_dir> [--label drafts]

Writes (into ``--out``):
  E3_VERIFICATION_RESULTS.json   summary + every record (machine-readable)
  E3_VERIFICATION_SUMMARY.csv    one row per reviewed event
  E3_FLAGGED_CASES.md            every flagged event, grouped, with reasons
  E3_PROPOSED_CORRECTIONS.json   draft corrections the evidence supports

Two kinds of numbers are kept apart:
  * *anchored* disagreement: a source vs an acoustic onset/offset measured from
    the signal alone (independent of every source);
  * *consensus* disagreement: a source vs the agreement of the others. This is
    agreement, not accuracy: no ground truth exists until humans verify labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from verification_schema import AUTO_STATUSES, FLAGGED, check_record  # noqa: E402


def load_records(run_dir: Path) -> list[dict]:
    recs = []
    for p in sorted((Path(run_dir) / "records").rglob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        check_record(r)
        recs.append(r)
    return recs


def dist(vals: list[float]) -> dict | None:
    v = sorted(abs(x) for x in vals)
    if not v:
        return None

    def q(p):
        k = min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))
        return v[k]

    return {"n": len(v), "meanAbsMs": round(statistics.mean(v), 1),
            "medianAbsMs": statistics.median(v), "p90": q(90), "p95": q(95),
            "p99": q(99) if len(v) >= 100 else None, "max": v[-1],
            "within40": round(100 * sum(1 for x in v if x <= 40) / len(v), 1),
            "within100": round(100 * sum(1 for x in v if x <= 100) / len(v), 1)}


def summarize(recs: list[dict]) -> dict:
    by_status = Counter()
    by_type = defaultdict(Counter)
    by_reciter = defaultdict(Counter)
    by_madd = defaultdict(Counter)
    by_context = defaultdict(Counter)
    anchored = defaultdict(list)  # source -> deltas vs acoustic onset
    anchored_by_rec = defaultdict(lambda: defaultdict(list))
    ends_anchored = defaultdict(list)
    consensus = defaultdict(list)
    loo = defaultdict(list)  # leave-one-out: source vs median of the other two
    madd_h = defaultdict(list)
    label_status = Counter()
    correction_n = 0
    for r in recs:
        label_status[r["status"]] += 1
        for e in r["events"]:
            st = e["status"]
            by_status[st] += 1
            by_type[e["eventType"]][st] += 1
            by_reciter[r["reciterId"]][st] += 1
            if e["eventType"] == "madd":
                by_madd[e.get("maddType")][st] += 1
                if e.get("harakatDelta") is not None:
                    madd_h[e.get("maddType")].append(e["harakatDelta"])
            if e["eventType"] == "word_start":
                by_context[e.get("context")][st] += 1
                d = e.get("deltaMs") or {}
                if e.get("context") in ("ayah_onset", "after_pause") and \
                        (e.get("acoustic") or {}).get("riseDb", 0) >= 10:
                    for k, v in d.items():
                        anchored[k].append(v)
                        anchored_by_rec[r["reciterId"]][k].append(v)
                elif e.get("context") == "continuous":
                    for k, v in d.items():
                        consensus[k].append(v)
                    refs = {k: v for k, v in (e.get("references") or {}).items() if v is not None}
                    if len(refs) == 3:
                        for k in refs:
                            others = [refs[o] for o in refs if o != k]
                            loo[k].append(refs[k] - statistics.median(others))
                if e.get("correctionProposed"):
                    correction_n += 1
            if e["eventType"] == "word_end":
                for k, v in (e.get("deltaMs") or {}).items():
                    ends_anchored[k].append(v)
                if e.get("correctionProposed"):
                    correction_n += 1

    def signed_median(vals):
        return statistics.median(vals) if vals else None

    return {
        "labels": len(recs),
        "labelStatus": dict(label_status),
        "events": sum(by_status.values()),
        "eventStatus": dict(by_status),
        "byEventType": {k: dict(v) for k, v in sorted(by_type.items())},
        "byReciter": {k: dict(v) for k, v in sorted(by_reciter.items())},
        "byMaddType": {k: dict(v) for k, v in sorted(by_madd.items(), key=lambda x: str(x[0]))},
        "byWordStartContext": {k: dict(v) for k, v in sorted(by_context.items(), key=str)},
        "anchoredStartDisagreement": {k: {**(dist(v) or {}), "signedMedianMs": signed_median(v)}
                                      for k, v in sorted(anchored.items())},
        "anchoredStartByReciter": {r: {k: {**(dist(v) or {}), "signedMedianMs": signed_median(v)}
                                       for k, v in sorted(d.items())}
                                   for r, d in sorted(anchored_by_rec.items())},
        "anchoredEndDistanceToOffsetRange": {k: dist(v) for k, v in sorted(ends_anchored.items())},
        "consensusStartDisagreement": {k: dist(v) for k, v in sorted(consensus.items())},
        "leaveOneOutContinuousStart": {k: {**(dist(v) or {}), "signedMedianMs": signed_median(v)}
                                       for k, v in sorted(loo.items())},
        "maddHarakatDelta": {k: {"n": len(v), "medianAbs": statistics.median([abs(x) for x in v]),
                                 "within1": round(100 * sum(1 for x in v if abs(x) <= 1) / len(v), 1)}
                             for k, v in sorted(madd_h.items(), key=lambda x: str(x[0])) if v},
        "proposedTimestampCorrections": correction_n,
        "note": ("Anchored = vs an acoustic onset/offset measured from the signal alone. "
                 "Consensus / leave-one-out = agreement between sources, not accuracy."),
    }


CSV_FIELDS = ["key", "reciterId", "surah", "ayah", "eventType", "wordIndex", "context",
              "status", "original", "proposed", "draftDeltaMs", "v2DeltaMs", "refDraft",
              "refV2", "refV1", "acousticOnsetMs", "maddType", "draftHarakat",
              "acousticHarakat", "typeCheck", "conventionDependent", "reasons", "audioSha256"]


def write_csv(recs, path: Path):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in recs:
            for e in r["events"]:
                refs = e.get("references") or {}
                ac = e.get("acoustic") or {}
                orig = e.get("original")
                w.writerow({
                    "key": r["key"], "reciterId": r["reciterId"], "surah": r["surah"],
                    "ayah": r["ayah"], "eventType": e["eventType"],
                    "wordIndex": e.get("wordIndex"), "context": e.get("context"),
                    "status": e["status"],
                    "original": json.dumps(orig, ensure_ascii=False) if isinstance(orig, (dict, list)) else orig,
                    "proposed": json.dumps(e.get("proposed")) if isinstance(e.get("proposed"), (dict, list)) else e.get("proposed"),
                    "draftDeltaMs": e.get("draftDeltaMs"), "v2DeltaMs": e.get("v2DeltaMs"),
                    "refDraft": refs.get("draft"), "refV2": refs.get("v2"), "refV1": refs.get("v1"),
                    "acousticOnsetMs": ac.get("onsetMs") if isinstance(ac, dict) else None,
                    "maddType": e.get("maddType"),
                    "draftHarakat": (orig or {}).get("harakat") if isinstance(orig, dict) else None,
                    "acousticHarakat": ac.get("harakat") if isinstance(ac, dict) else None,
                    "typeCheck": (e.get("typeCheck") or {}).get("result"),
                    "conventionDependent": e.get("conventionDependent", False),
                    "reasons": " | ".join(e.get("reasons") or []),
                    "audioSha256": (r.get("audio") or {}).get("sha256", "")[:16],
                })


def corrections(recs) -> list[dict]:
    out = []
    for r in recs:
        for e in r["events"]:
            if e["eventType"] in ("word_start", "word_end") and e.get("correctionProposed"):
                out.append({"key": r["key"], "eventType": e["eventType"],
                            "wordIndex": e["wordIndex"], "draftMs": e.get("original"),
                            "proposedMs": e["proposed"], "deltaMs": e.get("draftDeltaMs"),
                            "band": e.get("draftBand"), "status": e["status"],
                            "context": e.get("context"), "reasons": e.get("reasons"),
                            "kind": "automated-proposal (not a human correction)"})
            elif e["eventType"] == "madd" and e.get("proposed"):
                out.append({"key": r["key"], "eventType": "madd", "wordIndex": e["wordIndex"],
                            "clusterIndex": e.get("clusterIndex"), "draft": e.get("original"),
                            "maddType": e.get("maddType"), "proposed": e["proposed"],
                            "status": e["status"], "reasons": e.get("reasons"),
                            "kind": "automated-proposal (not a human correction)"})
    return out


def flagged_md(recs, summary) -> str:
    lines = ["# E3 flagged cases (automated review)", "",
             "Every event the automated review could not support. These are where a human "
             "listener is worth the most. Times are ms in the EveryAyah file.", ""]
    groups = defaultdict(list)
    for r in recs:
        for e in r["events"]:
            if e["status"] == FLAGGED:
                groups[e["eventType"]].append((r, e))
    for et in sorted(groups):
        lines += [f"## {et} ({len(groups[et])})", "",
                  "| ayah | word | refs / original | proposed | reasons | plot |",
                  "|---|---|---|---|---|---|"]
        for r, e in groups[et]:
            refs = e.get("references") or e.get("original")
            lines.append(f"| {r['key']} | {e.get('wordIndex')} | "
                         f"`{json.dumps(refs, ensure_ascii=False)[:90]}` | "
                         f"`{json.dumps(e.get('proposed'))[:40]}` | "
                         f"{'; '.join(e.get('reasons') or [])[:220]} | "
                         f"{Path(e['plot']).name if e.get('plot') else ''} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    recs = load_records(args.run_dir)
    s = summarize(recs)
    args.out.mkdir(parents=True, exist_ok=True)
    ck = json.loads((args.run_dir / "_checkpoint.json").read_text()) \
        if (args.run_dir / "_checkpoint.json").is_file() else {}
    (args.out / "E3_VERIFICATION_RESULTS.json").write_text(json.dumps(
        {"label": args.label, "statuses": list(AUTO_STATUSES), "summary": s,
         "checkpoint": ck, "records": recs}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8")
    write_csv(recs, args.out / "E3_VERIFICATION_SUMMARY.csv")
    (args.out / "E3_FLAGGED_CASES.md").write_text(flagged_md(recs, s), encoding="utf-8")
    (args.out / "E3_PROPOSED_CORRECTIONS.json").write_text(
        json.dumps(corrections(recs), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(s, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

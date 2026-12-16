"""Hand-labelled reference set (E3): label format, drafting, Audacity round-trip,
and scoring (word edges + madd type + harakat).

Label file ``eval/hand_labels/{reciterId}/{surah}_{ayah}.json``::

    {
      "reciterId": "ar.husary", "surah": 2, "ayah": 14,
      "status": "draft" | "verified",
      "labeller": "", "audioUrl": "https://everyayah.com/data/...",
      "tags": ["repeat", "midStop", "munfasil", ...],
      "words": [{"index": 1, "startMs": 0, "endMs": 640}, ...],
      "timeline": [[word, startMs, endMs], ...],          # only if repeated
      "madd": [{"word": 3, "clusterIndex": 2, "type": "munfasil",
                "harakat": 4, "startMs": 1200, "endMs": 1650}, ...],
      "notes": ""
    }

Only ``verified`` labels count in a release gate. A draft is pre-filled from
quran.com word timings + v2 output and must be checked by ear, e.g.:

    python eval/hand_labels.py export eval/hand_labels/ar.husary/2_14.json out/
    # open the mp3 in Audacity, File > Import > Labels: out/2_14_words.txt and
    # out/2_14_madd.txt, fix the boundaries / labels, export both label tracks
    python eval/hand_labels.py import eval/hand_labels/ar.husary/2_14.json \\
        out/2_14_words.txt out/2_14_madd.txt --labeller "name"

Audacity label lines: ``start_s<TAB>end_s<TAB>label`` with word labels
``w<index>`` (``w3`` again for a repeat) and madd labels
``<word>.<cluster>:<type>:<harakat>``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

HAND_DIR = Path(__file__).resolve().parent / "hand_labels"
MADD_TYPES = ("tabii", "badal", "munfasil", "muttasil", "arid", "lin", "lazim")


# ── load ────────────────────────────────────────────────────────────────────
def load_labels(root: Path = HAND_DIR, *, include_drafts: bool = False) -> list[dict]:
    out = []
    for f in sorted(root.rglob("*.json")):
        try:
            lab = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(lab, dict) or "words" not in lab:
            continue
        if lab.get("status") != "verified" and not include_drafts:
            continue
        out.append(lab)
    return out


def label_path(root: Path, reciter_id: str, surah: int, ayah: int) -> Path:
    return root / reciter_id / f"{surah}_{ayah}.json"


# ── draft ───────────────────────────────────────────────────────────────────
def draft_label(pred: dict, gold_segments: list | None, *, audio_url: str = "") -> dict:
    """Pre-fill a label from a v2 prediction and (optional) quran.com segments."""
    gold = {int(w): (int(s), int(e)) for w, s, e in (gold_segments or [])}
    words = []
    for w in pred.get("words") or []:
        i = int(w["index"])
        s, e = gold.get(i, (int(w.get("speechStartMs", w["startMs"])),
                            int(w.get("speechEndMs", w["endMs"]))))
        words.append({"index": i, "startMs": s, "endMs": e})
    madd = []
    tags: set[str] = set()
    for w in pred.get("words") or []:
        for m in w.get("madd") or []:
            madd.append({
                "word": int(w["index"]), "clusterIndex": int(m["clusterIndex"]),
                "type": m["type"], "harakat": int(m.get("measuredHarakat") or 0),
                "startMs": int(m["startMs"]), "endMs": int(m["endMs"]),
            })
            tags.add(m["type"])
    if pred.get("timeline"):
        tags.add("repeat")
    if any(p.get("afterWord", 0) < len(words) for p in pred.get("pauses") or []):
        tags.add("midStop")
    if pred.get("extraSpeech"):
        tags.add("extraSpeech")
    lab = {
        "reciterId": pred.get("reciterId", ""), "surah": int(pred["surah"]),
        "ayah": int(pred["ayah"]), "status": "draft", "labeller": "",
        "audioUrl": audio_url, "tags": sorted(tags), "words": words, "madd": madd,
        "notes": "draft: word edges from quran.com, madd from v2; verify by ear",
    }
    if pred.get("timeline"):
        lab["timeline"] = [list(map(int, x)) for x in pred["timeline"]]
    return lab


def select_for_coverage(preds: list[dict], n: int) -> list[dict]:
    """Pick ``n`` ayahs: all repeats and mid-ayah stops first, then ayahs that
    add the rarest missing madd types, then the rest in order."""
    def types(p):
        return {m["type"] for w in p.get("words") or [] for m in w.get("madd") or []}

    chosen: list[dict] = []
    seen_keys: set[tuple[int, int]] = set()

    def take(p):
        k = (int(p["surah"]), int(p["ayah"]))
        if k not in seen_keys and len(chosen) < n:
            seen_keys.add(k)
            chosen.append(p)

    for p in preds:
        if p.get("timeline"):
            take(p)
    for p in preds:
        if any(x.get("afterWord", 0) < len(p.get("words") or []) for x in p.get("pauses") or []):
            if sum(1 for c in chosen if not c.get("timeline")) < n // 3:
                take(p)
    covered = set().union(*(types(c) for c in chosen)) if chosen else set()
    for t in MADD_TYPES:
        if t in covered:
            continue
        for p in preds:
            if t in types(p):
                take(p)
                covered |= types(p)
                break
    for p in preds:
        take(p)
    return chosen


# ── Audacity round-trip ─────────────────────────────────────────────────────
def to_audacity(lab: dict) -> tuple[str, str]:
    spans = lab.get("timeline") or [[w["index"], w["startMs"], w["endMs"]]
                                    for w in lab["words"]]
    words = "".join(f"{s / 1000:.3f}\t{e / 1000:.3f}\tw{w}\n" for w, s, e in spans)
    madd = "".join(
        f"{m['startMs'] / 1000:.3f}\t{m['endMs'] / 1000:.3f}\t"
        f"{m['word']}.{m['clusterIndex']}:{m['type']}:{m['harakat']}\n"
        for m in lab.get("madd") or []
    )
    return words, madd


def _rows(text: str) -> list[tuple[int, int, str]]:
    out = []
    for line in text.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 3 or parts[0].startswith("\\"):
            continue
        out.append((int(round(float(parts[0]) * 1000)), int(round(float(parts[1]) * 1000)),
                    parts[2].strip()))
    return sorted(out)


def from_audacity(lab: dict, words_txt: str, madd_txt: str, *, labeller: str) -> dict:
    """Apply corrected Audacity tracks; marks the label verified."""
    rows = [(s, e, int(lbl[1:])) for s, e, lbl in _rows(words_txt) if lbl.startswith("w")]
    n = len(lab["words"])
    if {w for _, _, w in rows} != set(range(1, n + 1)):
        raise ValueError(f"word track must label every word w1..w{n}")
    timeline = [[w, s, e] for s, e, w in rows]
    # Word span = first instance start .. last instance end before next word.
    words = []
    for i in range(1, n + 1):
        inst = [(s, e) for w, s, e in timeline if w == i]
        words.append({"index": i, "startMs": inst[0][0], "endMs": inst[-1][1]})
    madd = []
    for s, e, lbl in _rows(madd_txt):
        pos, mtype, h = lbl.split(":")
        wi, ci = pos.split(".")
        if mtype not in MADD_TYPES:
            raise ValueError(f"unknown madd type {mtype!r}")
        madd.append({"word": int(wi), "clusterIndex": int(ci), "type": mtype,
                     "harakat": int(h), "startMs": s, "endMs": e})
    out = {**lab, "words": words, "madd": madd, "status": "verified",
           "labeller": labeller}
    repeated = len(timeline) != n or [w for w, _, _ in timeline] != list(range(1, n + 1))
    if repeated:
        out["timeline"] = timeline
    else:
        out.pop("timeline", None)
    return out


# ── score ───────────────────────────────────────────────────────────────────
def _edges(word: dict) -> tuple[int, int]:
    return (int(word.get("speechStartMs", word["startMs"])),
            int(word.get("speechEndMs", word["endMs"])))


def score_hand(labels: list[dict], pred_root: Path) -> dict[str, Any]:
    """Score predictions under ``pred_root/{reciterId}/{surah}/{ayah}.json``."""
    start_err: list[int] = []
    end_err: list[int] = []
    madd_total = type_ok = harakat_ok = madd_missing = 0
    rep_total = rep_ok = 0
    missing = 0
    per_type: dict[str, list[int]] = {}
    for lab in labels:
        p = pred_root / lab["reciterId"] / str(lab["surah"]) / f"{lab['ayah']}.json"
        if not p.is_file():
            missing += 1
            continue
        pred = json.loads(p.read_text(encoding="utf-8"))
        pw = {int(w["index"]): w for w in pred.get("words") or []}
        for w in lab["words"]:
            q = pw.get(int(w["index"]))
            if q is None:
                continue
            ps, pe = _edges(q)
            start_err.append(abs(ps - int(w["startMs"])))
            end_err.append(abs(pe - int(w["endMs"])))
        pm = {(int(w["index"]), int(m["clusterIndex"])): m
              for w in pred.get("words") or [] for m in w.get("madd") or []}
        for m in lab.get("madd") or []:
            madd_total += 1
            q = pm.get((int(m["word"]), int(m["clusterIndex"])))
            if q is None:
                madd_missing += 1
                continue
            type_ok += int(q.get("type") == m["type"])
            ok = abs(int(q.get("measuredHarakat") or 0) - int(m["harakat"])) <= 1
            harakat_ok += int(ok)
            per_type.setdefault(m["type"], []).append(int(ok))
        if lab.get("timeline"):
            rep_total += 1
            got = [int(x[0]) for x in pred.get("timeline") or []]
            rep_ok += int(got == [int(x[0]) for x in lab["timeline"]])

    def pct(errs, ms):
        return round(100.0 * sum(1 for e in errs if e <= ms) / len(errs), 1) if errs else 0.0

    def ratio(a, b):
        return round(100.0 * a / b, 1) if b else None

    return {
        "labels": len(labels), "missingPred": missing, "words": len(start_err),
        "startMeanMs": round(statistics.mean(start_err), 1) if start_err else None,
        "startWithin50": pct(start_err, 50), "startWithin100": pct(start_err, 100),
        "startWithin200": pct(start_err, 200),
        "endMeanMs": round(statistics.mean(end_err), 1) if end_err else None,
        "endWithin100": pct(end_err, 100),
        "madd": madd_total, "maddMissing": madd_missing,
        "maddTypeAccuracy": ratio(type_ok, madd_total),
        "maddHarakatWithin1": ratio(harakat_ok, madd_total),
        "maddHarakatWithin1ByType": {t: ratio(sum(v), len(v)) for t, v in sorted(per_type.items())},
        "repeatAyahs": rep_total, "repeatTimelineExact": ratio(rep_ok, rep_total),
    }


# ── in-app checker export (E3) ─────────────────────────────────────────────
APP_EXPORT_SCHEMA = "noor-hand-labels/1"


def validate_label(lab: dict) -> list[str]:
    """Schema problems of one label (empty when it is usable)."""
    errs: list[str] = []
    for k in ("reciterId", "surah", "ayah", "status", "words"):
        if k not in lab:
            errs.append(f"missing {k}")
    if errs:
        return errs
    if lab["status"] not in ("draft", "verified"):
        errs.append(f"bad status {lab['status']!r}")
    if lab["status"] == "verified" and not str(lab.get("labeller") or "").strip():
        errs.append("verified label needs a labeller")
    words = lab.get("words") or []
    if not words:
        errs.append("no words")
    prev_end = -1
    for i, w in enumerate(words, 1):
        if int(w.get("index", -1)) != i:
            errs.append(f"word {i}: index {w.get('index')}")
            break
        s, e = int(w.get("startMs", -1)), int(w.get("endMs", -1))
        if s < 0 or e <= s:
            errs.append(f"word {i}: span {s}-{e}")
        if s < prev_end:
            errs.append(f"word {i}: starts before word {i - 1} ends")
        prev_end = e
    for m in lab.get("madd") or []:
        if m.get("type") not in MADD_TYPES:
            errs.append(f"madd type {m.get('type')!r}")
        if not 1 <= int(m.get("harakat", 0)) <= 6:
            errs.append(f"madd harakat {m.get('harakat')}")
        if not 1 <= int(m.get("word", 0)) <= len(words):
            errs.append(f"madd word {m.get('word')}")
        if int(m.get("endMs", 0)) <= int(m.get("startMs", 0)):
            errs.append(f"madd span {m.get('startMs')}-{m.get('endMs')}")
    for row in lab.get("timeline") or []:
        if len(row) != 3 or not 1 <= int(row[0]) <= len(words) or row[2] <= row[1]:
            errs.append(f"timeline row {row}")
            break
    return errs


INDEX_NAME = "_index.json"


def write_index(root: Path = HAND_DIR) -> dict:
    """``_index.json``: every label key with its status, for the app's checker
    (it cannot list a folder over the CDN)."""
    items = []
    for f in sorted(root.rglob("*.json")):
        if f.name.startswith("_"):
            continue
        try:
            lab = json.loads(f.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not isinstance(lab, dict) or "words" not in lab:
            continue
        items.append({"key": f"{lab['reciterId']}/{lab['surah']}_{lab['ayah']}",
                      "status": lab.get("status", "draft"),
                      "tags": lab.get("tags", [])})
    items.sort(key=lambda x: x["key"])
    idx = {"schemaVersion": 1, "labels": items}
    root.mkdir(parents=True, exist_ok=True)
    (root / INDEX_NAME).write_text(json.dumps(idx, ensure_ascii=False, indent=1) + "\n",
                                   encoding="utf-8")
    return idx


def import_app(export: dict, root: Path = HAND_DIR) -> dict[str, list]:
    """Merges an in-app checker export into ``root``. Verified labels are
    written; drafts only where no verified file exists. Invalid labels are
    reported and skipped."""
    if export.get("schema") != APP_EXPORT_SCHEMA:
        raise ValueError(f"not a {APP_EXPORT_SCHEMA} export: {export.get('schema')!r}")
    out: dict[str, list] = {"written": [], "skipped": [], "invalid": []}
    keep = ("reciterId", "surah", "ayah", "status", "labeller", "audioUrl", "tags",
            "words", "timeline", "madd", "notes")
    for lab in export.get("labels") or []:
        errs = validate_label(lab)
        key = f"{lab.get('reciterId')}/{lab.get('surah')}_{lab.get('ayah')}"
        if errs:
            out["invalid"].append((key, errs))
            continue
        dest = label_path(root, lab["reciterId"], int(lab["surah"]), int(lab["ayah"]))
        if dest.is_file() and lab["status"] != "verified":
            old = json.loads(dest.read_text(encoding="utf-8"))
            if old.get("status") == "verified":
                out["skipped"].append((key, "would overwrite a verified label"))
                continue
        clean = {k: lab[k] for k in keep if k in lab and lab[k] is not None}
        if not clean.get("timeline"):
            clean.pop("timeline", None)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(clean, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        out["written"].append(key)
    if out["written"]:
        write_index(root)
    return out


# ── CLI ─────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draft", help="draft labels from a v2 tree + quran.com gold")
    d.add_argument("--reciter-id", required=True)
    d.add_argument("--pred", type=Path, required=True, help="<pred>/<surah>/<ayah>.json")
    d.add_argument("--gold", type=Path, help="eval_data dir with gold.json")
    d.add_argument("--folder", default="", help="EveryAyah folder for audioUrl")
    d.add_argument("--count", type=int, default=17)
    d.add_argument("--out", type=Path, default=HAND_DIR)
    e = sub.add_parser("export", help="write Audacity label tracks")
    e.add_argument("label", type=Path)
    e.add_argument("outdir", type=Path)
    i = sub.add_parser("import", help="apply corrected Audacity tracks (verifies)")
    i.add_argument("label", type=Path)
    i.add_argument("words_txt", type=Path)
    i.add_argument("madd_txt", type=Path)
    i.add_argument("--labeller", required=True)
    ia = sub.add_parser("import-app", help="merge an in-app label checker export")
    ia.add_argument("export", type=Path)
    ia.add_argument("--root", type=Path, default=HAND_DIR)
    ix = sub.add_parser("index", help="rewrite _index.json")
    ix.add_argument("--root", type=Path, default=HAND_DIR)
    args = ap.parse_args(argv)

    if args.cmd == "draft":
        gold = {}
        if args.gold:
            gold = json.loads((args.gold / "gold.json").read_text(encoding="utf-8"))["segments"]
        preds = []
        for f in sorted(args.pred.rglob("*.json")):
            if f.name.startswith(("_", "summary")):
                continue
            p = json.loads(f.read_text(encoding="utf-8"))
            if p.get("schemaVersion") == 2:
                p.setdefault("reciterId", args.reciter_id)
                preds.append(p)
        preds.sort(key=lambda p: (int(p["surah"]), int(p["ayah"])))
        n = 0
        for p in select_for_coverage(preds, args.count):
            s, a = int(p["surah"]), int(p["ayah"])
            url = (f"https://everyayah.com/data/{args.folder}/{s:03d}{a:03d}.mp3"
                   if args.folder else "")
            lab = draft_label({**p, "reciterId": args.reciter_id}, gold.get(f"{s}:{a}"),
                              audio_url=url)
            dest = label_path(args.out, args.reciter_id, s, a)
            if dest.is_file() and json.loads(dest.read_text(encoding="utf-8")).get(
                    "status") == "verified":
                continue  # never overwrite human work
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(lab, ensure_ascii=False, indent=1) + "\n",
                            encoding="utf-8")
            n += 1
        write_index(args.out)
        print(f"wrote {n} draft labels for {args.reciter_id}")
    elif args.cmd == "export":
        lab = json.loads(args.label.read_text(encoding="utf-8"))
        w, m = to_audacity(lab)
        args.outdir.mkdir(parents=True, exist_ok=True)
        stem = args.label.stem
        (args.outdir / f"{stem}_words.txt").write_text(w, encoding="utf-8")
        (args.outdir / f"{stem}_madd.txt").write_text(m, encoding="utf-8")
        print(f"audio: {lab.get('audioUrl')}")
    elif args.cmd == "import":
        lab = json.loads(args.label.read_text(encoding="utf-8"))
        out = from_audacity(lab, args.words_txt.read_text(encoding="utf-8"),
                            args.madd_txt.read_text(encoding="utf-8"),
                            labeller=args.labeller)
        args.label.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                              encoding="utf-8")
        print(f"verified {args.label}")
    elif args.cmd == "import-app":
        res = import_app(json.loads(args.export.read_text(encoding="utf-8")), args.root)
        for k in res["written"]:
            print(f"wrote {k}")
        for k, why in res["skipped"]:
            print(f"skipped {k}: {why}")
        for k, errs in res["invalid"]:
            print(f"INVALID {k}: {'; '.join(errs)}")
        return 1 if res["invalid"] else 0
    elif args.cmd == "index":
        idx = write_index(args.root)
        print(f"indexed {len(idx['labels'])} labels")
    return 0


if __name__ == "__main__":
    sys.exit(main())

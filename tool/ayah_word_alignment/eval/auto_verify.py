"""E3 automated review: check draft labels (or any v2 output) against the audio.

For every ayah this compares up to four sources of a boundary:

* ``draft``  the E3 draft label. Its word edges are quran.com segments, its
             madd and timeline are copied from v2 (see ``provenance`` below);
* ``v2``     the published v2 file (Muaalem phoneme CTC, the system under test);
* ``v1``     the published v1 file (MMS-300m forced aligner, a different model,
             architecture and training set);
* ``acoustic`` model-free signal evidence (``acoustic_analysis``).

It writes one JSON record per ayah under ``--out`` (checkpointed: a rerun skips
ayahs whose record exists and whose inputs hash the same), and never touches
``eval/hand_labels``. Statuses: see ``verification_schema``. An automated
record is never a human verification and never counts toward the release
gate's verified-label minimum.

    python eval/auto_verify.py --out eval/auto_review/drafts           # 51 drafts
    python eval/auto_verify.py --out ... --reciter ar.husary --only 2:17
    python eval/auto_verify.py --sample sample.txt --out eval/auto_review/sample
    python eval/verification_report.py eval/auto_review/drafts

Thresholds below are provisional *diagnostic* ranges (0-40 ms agreement,
40-100 inspect, 100-250 investigate, >250 high priority). They were not
fitted to make any engine look better and they are not acceptance criteria
for production.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
import traceback
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import acoustic_analysis as aa  # noqa: E402
import warnings  # noqa: E402

warnings.filterwarnings("ignore", message="No artists with labels")
from madd_text_rules import check_type, cross_word_assimilation  # noqa: E402
from verification_schema import (  # noqa: E402
    AUTO_VERIFIED, FLAGGED, INSUFFICIENT, PROVISIONAL, SCHEMA, check_record, roll_up,
)

TOOL_VERSION = "e3-auto-verify/1.0"
HAND_DIR = HERE / "hand_labels"

AGREE_MS = 40
INSPECT_MS = 100
INVESTIGATE_MS = 250
ONSET_SHARP_DB = 10.0
GAP_MIN_MS = 150
PAUSE_MIN_MS = 250
AFTER_PAUSE_MIN_MS = 200
MADD_AGREE_H = 0.75
MADD_PROVISIONAL_H = 1.5
REPEAT_VERIFY_RATIO = 0.70
REPEAT_PROVISIONAL_RATIO = 0.85

# quran.com recitation used for each reciter's draft word edges.
QURANCOM_RECITATION = {"ar.husary": 6, "ar.alafasy": 7, "ar.minshawi": 9, "ar.abdulsamad": 2}


def _band(ms: float | None) -> str | None:
    if ms is None:
        return None
    a = abs(ms)
    if a <= AGREE_MS:
        return "0-40"
    if a <= INSPECT_MS:
        return "40-100"
    if a <= INVESTIGATE_MS:
        return "100-250"
    return ">250"


def _load_json(p: Path) -> dict | None:
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def _hash_obj(o) -> str:
    return hashlib.sha256(json.dumps(o, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


# ── audio ───────────────────────────────────────────────────────────────────
def audio_path(cache: Path, reciter: str, s: int, a: int) -> Path:
    return cache / reciter / f"{s:03d}{a:03d}.mp3"


def fetch_audio(url: str, dest: Path, timeout: int = 60) -> Path:
    if dest.is_file() and dest.stat().st_size > 256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "ayah-eval/1.0"})
    data = urllib.request.urlopen(req, timeout=timeout).read()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


# ── reference offsets (quran.com audio vs EveryAyah audio) ───────────────────
def qurancom_offset(y_ea, gold_dir: Path | None, s: int, a: int) -> dict:
    """Lag of quran.com's own file vs the EveryAyah file the label points to.
    Draft word edges were measured on quran.com's file, so they are shifted
    by ``-lagMs`` to land on the EveryAyah file."""
    if gold_dir is None:
        return {"lagMs": 0, "measured": False, "why": "no quran.com audio available"}
    p = Path(gold_dir) / f"{s:03d}{a:03d}.mp3"
    if not p.is_file():
        return {"lagMs": 0, "measured": False, "why": "quran.com audio not cached"}
    try:
        y_qc = aa.load_audio(p)
    except aa.AudioError as exc:
        return {"lagMs": 0, "measured": False, "why": str(exc)}
    lag, corr = aa.xcorr_lag_ms(y_ea, y_qc)
    return {"lagMs": lag, "corr": round(corr, 4), "measured": True,
            "sameRecording": corr >= 0.9, "qcSha256": aa.sha256_file(p)[:16]}


# ── helpers ─────────────────────────────────────────────────────────────────
def _gaps(f: aa.Features) -> list[tuple[int, int]]:
    """Silence or breath gaps (>= GAP_MIN_MS), merged."""
    runs = sorted(aa.silence_runs(f, GAP_MIN_MS) + aa.quiet_runs(f, GAP_MIN_MS))
    out: list[list[int]] = []
    for s, e in runs:
        if out and s <= out[-1][1] + 20:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def _median(vals):
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else None


def _event(etype: str, **kw) -> dict:
    ev = {"eventType": etype}
    ev.update(kw)
    return ev


# ── word starts ─────────────────────────────────────────────────────────────
def review_word_start(f, gaps, idx: int, refs: dict, *, repeated: bool, total_ms: int,
                      timeline: list | None = None) -> dict:
    vals = {k: v for k, v in refs.items() if v is not None}
    models = {k: vals[k] for k in ("v2", "v1") if k in vals}
    m = _median(vals.values())
    ev = _event("word_start", wordIndex=idx, original=refs.get("draft"),
                references=refs, context=None, acoustic={})
    if m is None:
        ev.update(status=INSUFFICIENT, reasons=["no reference timestamps"])
        return ev
    # Is this start right after a silence / breath gap?
    gap = None
    for gs, ge in gaps:
        if ge - gs < AFTER_PAUSE_MIN_MS and gs > 0:
            continue
        if m - INVESTIGATE_MS <= ge <= m + 150 and ge < total_ms - 60:
            gap = (gs, ge)
            break
    if gap is not None and timeline:
        # After a re-read the sound that resumes may be another word's
        # occurrence (the reciter restarts earlier): then this onset is not
        # this word's start.
        other = [x for x in timeline if abs(int(x[1]) - gap[1]) <= 250 and int(x[0]) != idx]
        own = [x for x in timeline if int(x[0]) == idx and abs(int(x[1]) - gap[1]) <= 250]
        if other and not own:
            gap = None
    if gap is None and idx == 1:
        vs = aa.voice_span(f)
        if vs and abs(vs[0] - m) <= INVESTIGATE_MS:
            gap = (0, vs[0])
    reasons: list[str] = []
    if gap is not None:
        on = aa.refine_onset(f, gap[1])
        sharp = aa.onset_sharpness_db(f, on)
        ctx = "ayah_onset" if idx == 1 else "after_pause"
        ev["context"] = ctx
        ev["acoustic"] = {"onsetMs": on, "gapMs": [gap[0], gap[1]],
                          "riseDb": round(sharp, 1)}
        diffs = {k: v - on for k, v in vals.items()}
        ev["deltaMs"] = diffs
        mdl = [abs(diffs[k]) for k in models]
        best = min(mdl) if mdl else None
        clean = sharp >= ONSET_SHARP_DB and gap[1] - gap[0] >= GAP_MIN_MS
        if not clean:
            reasons.append(f"onset not sharp ({sharp:.1f} dB rise)")
        if best is None:
            status = PROVISIONAL if clean else INSUFFICIENT
            reasons.append("no model reference")
        elif clean and best <= AGREE_MS:
            status = AUTO_VERIFIED
            reasons.append("acoustic onset after a gap; an independent model agrees "
                           f"within {AGREE_MS} ms")
        elif clean and best <= INSPECT_MS:
            status = PROVISIONAL
            reasons.append(f"acoustic onset clean; nearest model {best} ms away")
        elif clean:
            status = FLAGGED
            reasons.append(f"acoustic onset clean but no model within {INSPECT_MS} ms "
                           f"(nearest {best} ms)")
        else:
            status = PROVISIONAL if best <= AGREE_MS else INSUFFICIENT
        proposed = on
    else:
        ev["context"] = "continuous"
        keys = list(vals)
        spread = max(vals.values()) - min(vals.values())
        consensus = None
        agreeing: list[str] = []
        if len(vals) >= 3 and all(abs(v - m) <= AGREE_MS for v in vals.values()):
            consensus, agreeing = m, keys
        else:
            pairs = sorted(((abs(vals[a] - vals[b]), a, b) for i, a in enumerate(keys)
                            for b in keys[i + 1:]))
            if pairs and pairs[0][0] <= 60:
                _, a, b = pairs[0]
                consensus, agreeing = (vals[a] + vals[b]) / 2, [a, b]
        lm = aa.nearest_landmark(f, int(consensus if consensus is not None else m), AGREE_MS)
        ev["acoustic"] = {"landmark": None if lm is None else
                          {"tMs": lm.tMs, "kind": lm.kind, "strength": lm.strength}}
        ev["spreadMs"] = spread
        ev["agreeing"] = agreeing
        strong = {}
        for k, v in vals.items():
            lk = aa.nearest_landmark(f, v, 25)
            if lk is not None and ((lk.kind == "valley" and lk.strength >= 6)
                                   or (lk.kind == "flux" and lk.strength >= 3)):
                strong[k] = lk
        if consensus is None and len(strong) == 1:
            k = next(iter(strong))
            status = PROVISIONAL
            proposed = vals[k]
            ev["deltaMs"] = {kk: v - proposed for kk, v in vals.items()}
            ev["acoustic"]["tieBreak"] = {"source": k, "tMs": strong[k].tMs,
                                          "kind": strong[k].kind,
                                          "strength": strong[k].strength}
            reasons.append(f"sources disagree (spread {spread} ms); only {k} sits on a "
                           f"strong acoustic seam ({strong[k].kind} {strong[k].strength})")
        elif consensus is None:
            status = FLAGGED
            proposed = int(m)
            reasons.append(f"no two sources within 60 ms (spread {spread} ms)")
        else:
            proposed = int(round(consensus))
            ev["deltaMs"] = {k: v - proposed for k, v in vals.items()}
            if len(agreeing) >= 3 and lm is not None:
                status = AUTO_VERIFIED
                reasons.append("all three sources within 40 ms and an acoustic landmark "
                               "within 40 ms")
            else:
                status = PROVISIONAL
                if len(agreeing) < 3:
                    out = [k for k in keys if k not in agreeing]
                    reasons.append(f"{'+'.join(agreeing)} agree; {', '.join(out)} differ")
                if lm is None:
                    reasons.append("no acoustic landmark within 40 ms (connected speech)")
            if "v2" not in agreeing and "v2" in vals and "v1" in agreeing and \
                    "draft" in agreeing:
                reasons.append("v2 is the outlier")
    if repeated and status == AUTO_VERIFIED:
        status = PROVISIONAL
        reasons.append("word is re-read; sources may pick different instances")
    ev["proposed"] = int(round(proposed / 5) * 5)
    if refs.get("draft") is not None:
        d = refs["draft"] - ev["proposed"]
        ev["draftDeltaMs"] = d
        ev["draftBand"] = _band(d)
        ev["correctionProposed"] = abs(d) > AGREE_MS and status in (AUTO_VERIFIED, PROVISIONAL)
    if "v2" in vals:
        ev["v2DeltaMs"] = vals["v2"] - ev["proposed"]
    ev["status"] = status
    ev["reasons"] = reasons
    return ev


# ── word ends before a gap ─────────────────────────────────────────────────
def offset_range(f, gap: tuple[int, int]) -> tuple[int, int]:
    """Acoustic end of the speech before a gap, as a range: from the last
    clearly voiced frame to the first frame at silence level. Reverb and
    breath make anything inside the range defensible."""
    gs, ge = gap
    hi = f.i(gs)
    lo = f.i(max(0, gs - 600))
    voiced_end = gs
    for i in range(hi, lo, -1):
        if f.harmonicity[i] >= 0.6 and f.rms25[i] >= f.peak_db - 25:
            voiced_end = f.t(i + 1)
            break
    # Upper end: the decay reaches 40 dB under the peak (reverberant rooms
    # decay slowly; any fixed silence threshold between -30 and -40 dB is
    # equally defensible). If it never does inside the gap, the gap end.
    deep = max(f.peak_db - 40.0, f.floor_db + 3.0)
    energy_end = ge
    for i in range(f.i(voiced_end), f.i(ge) + 1):
        if f.rms25[i] < deep:
            energy_end = f.t(i)
            break
    voiced_end = min(voiced_end, energy_end)
    return voiced_end, max(energy_end, voiced_end)


def review_word_end(f, gap, idx: int, refs: dict) -> dict:
    lo, hi = offset_range(f, gap)
    vals = {k: v for k, v in refs.items() if v is not None}

    def dist(v):
        return 0 if lo <= v <= hi else (lo - v if v < lo else v - hi)

    diffs = {k: dist(v) * (1 if v > hi else -1) for k, v in vals.items()}
    mdl = {k: abs(diffs[k]) for k in ("v2", "v1") if k in diffs}
    best_k = min(mdl, key=mdl.get) if mdl else None
    best = mdl[best_k] if best_k else None
    reasons = []
    if best is None:
        status = PROVISIONAL
        proposed = lo
    elif best <= AGREE_MS:
        status = AUTO_VERIFIED if hi - lo <= 150 else PROVISIONAL
        reasons.append(f"{best_k} lies within 40 ms of the acoustic offset range "
                       f"[{lo}, {hi}]" + ("" if hi - lo <= 150 else " (wide: reverb/breath)"))
        proposed = min(max(vals[best_k], lo), hi)
    elif best <= INSPECT_MS:
        status = PROVISIONAL
        reasons.append(f"nearest model {best} ms outside the offset range [{lo}, {hi}]")
        proposed = min(max(vals[best_k], lo), hi)
    else:
        status = FLAGGED
        reasons.append(f"no model within {INSPECT_MS} ms of the offset range [{lo}, {hi}]")
        proposed = lo
    ev = _event("word_end", wordIndex=idx, original=refs.get("draft"), references=refs,
                context="before_gap", acoustic={"offsetRangeMs": [lo, hi],
                                                "gapMs": [gap[0], gap[1]]},
                deltaMs=diffs, proposed=int(round(proposed / 5) * 5), status=status,
                reasons=reasons)
    if refs.get("draft") is not None:
        d = refs["draft"] - ev["proposed"]
        ev["draftDeltaMs"] = d
        ev["draftBand"] = _band(d)
        ev["correctionProposed"] = abs(diffs.get("draft", 0)) > AGREE_MS and status != FLAGGED
        if diffs.get("draft", 0) > AGREE_MS:
            reasons.append("draft end runs into the gap (quran.com segments are "
                           "contiguous, they include the silence)")
        elif diffs.get("draft", 0) < -AGREE_MS:
            reasons.append("draft end stops before the voice does")
    return ev


# ── pauses ──────────────────────────────────────────────────────────────────
def review_pauses(f, v2: dict, gaps, speech: tuple[int, int]) -> list[dict]:
    out = []
    claimed = [(int(p["startMs"]), int(p["endMs"]), int(p["afterWord"]))
               for p in v2.get("pauses") or []]
    for s, e, w in claimed:
        pe = aa.pause_evidence(f, s, e)
        q = pe["quietShare"]
        status = AUTO_VERIFIED if q >= 0.7 else PROVISIONAL if q >= 0.4 else FLAGGED
        out.append(_event("pause", wordIndex=w, original=[s, e], acoustic=pe,
                          status=status, proposed=[s, e],
                          reasons=[f"{round(q * 100)}% of the pause is quiet and unvoiced"]))
    for gs, ge in gaps:
        if gs <= speech[0] + 50 or ge >= speech[1] - 50 or ge - gs < 250:
            continue
        cover = sum(max(0, min(ge, e) - max(gs, s)) for s, e, _ in claimed)
        if cover >= 0.5 * (ge - gs):
            continue
        pe = aa.pause_evidence(f, gs, ge)
        strong = pe["quietShare"] >= 0.9 and (pe["medianDbBelowPeak"] or 0) >= 25
        out.append(_event(
            "missed_pause", wordIndex=None, original=None, acoustic=pe,
            proposed=[gs, ge], status=FLAGGED if strong else PROVISIONAL,
            reasons=[f"{ge - gs} ms quiet gap inside the ayah that v2 does not list as a pause"
                     + ("" if strong else " (weak: breath/reverb)")]))
    return out


# ── madd ────────────────────────────────────────────────────────────────────
def review_madds(f, lab_madd: list[dict], v2: dict, reciter_unit: float | None) -> list[dict]:
    words = v2.get("words") or []
    stops = {int(p["afterWord"]) for p in v2.get("pauses") or []}
    v2m = {(int(w["index"]), int(m["clusterIndex"])): m for w in words for m in w.get("madd") or []}
    measured = []
    for m in lab_madd:
        run = aa.stable_voiced_run(f, int(m["startMs"]), int(m["endMs"]))
        measured.append(run)
    tabii = [(r[1] - r[0]) / 2.0 for m, r in zip(lab_madd, measured)
             if r is not None and m["type"] == "tabii" and int(m["harakat"]) == 2]
    # The unit must come from the same acoustic measure (a steady long vowel
    # is the whole vowel, not the engine's madd span), so the v2 profile's
    # harakaMs is never used here.
    if len(tabii) >= 2:
        unit, unit_src = statistics.median(tabii), f"local ({len(tabii)} natural madds)"
    elif reciter_unit:
        unit, unit_src = float(reciter_unit), "reciter (pooled acoustic natural madds)"
    else:
        unit, unit_src = None, None
    out = []
    for m, run in zip(lab_madd, measured):
        wi = int(m["word"])
        w = words[wi - 1] if 0 < wi <= len(words) else None
        q = v2m.get((wi, int(m["clusterIndex"])), {})
        allowed = q.get("allowedHarakat") or []
        reasons = []
        if w is None:
            out.append(_event("madd", wordIndex=wi, status=INSUFFICIENT, original=m,
                              reasons=["word not in v2 file"]))
            continue
        nxt = words[wi]["text"] if wi < len(words) else None
        at_stop = wi == len(words) or wi in stops
        tres, texp = check_type(m["type"], w["text"], int(m["clusterIndex"]), nxt,
                                at_stop=at_stop)
        ev = _event("madd", wordIndex=wi, clusterIndex=int(m["clusterIndex"]),
                    maddType=m["type"], original={"harakat": m["harakat"],
                                                  "startMs": m["startMs"], "endMs": m["endMs"]},
                    allowedHarakat=allowed, typeCheck={"result": tres, "textRuleType": texp,
                                                       "atStop": at_stop},
                    harakaUnitSource=unit_src)
        ev["harakaUnitMs"] = None if unit is None else round(unit, 1)
        if run is not None:
            dur = run[1] - run[0]
            ev["acoustic"] = {"stableVowelMs": [run[0], run[1]], "durationMs": dur}
            if unit:
                h = dur / unit
                ev["acoustic"]["harakat"] = round(h, 2)
                ev["harakatDelta"] = round(h - int(m["harakat"]), 2)
                if allowed:
                    ev["nearestAllowed"] = min(allowed, key=lambda x: abs(x - h))
        if tres == "disagree":
            status = FLAGGED
            reasons.append(f"spelling implies {texp}, engine says {m['type']}")
        elif run is None or unit is None:
            status = INSUFFICIENT
            reasons.append("no steady voiced vowel found" if run is None
                           else "no haraka unit (too few natural madds, no profile)")
        else:
            d = abs(ev["harakatDelta"])
            if d <= MADD_AGREE_H:
                status = AUTO_VERIFIED if (tres == "agree" and unit_src.startswith("local")
                                           and int(m["harakat"]) in allowed) else PROVISIONAL
                reasons.append(f"acoustic length {ev['acoustic']['harakat']} harakat vs "
                               f"draft {m['harakat']}")
            elif d <= MADD_PROVISIONAL_H:
                status = PROVISIONAL
                reasons.append(f"acoustic length {ev['acoustic']['harakat']} vs draft "
                               f"{m['harakat']} (within 1.5)")
            else:
                status = FLAGGED
                reasons.append(f"acoustic length {ev['acoustic']['harakat']} vs draft "
                               f"{m['harakat']} (>1.5 apart)")
            if m["type"] == "tabii" and unit_src.startswith("local"):
                reasons.append("natural madds set the local unit: this check is relative")
        if tres == "undetermined":
            reasons.append("spelling does not settle the type")
        if int(m["harakat"]) == 0:
            reasons.append("engine counted 0 harakat")
        if allowed and int(m["harakat"]) not in allowed:
            reasons.append(f"draft harakat {m['harakat']} not in allowed {allowed}")
        ev["proposed"] = ({"harakat": ev["nearestAllowed"]}
                          if status == FLAGGED and "nearestAllowed" in ev and tres != "disagree"
                          else {"type": texp} if tres == "disagree" and texp else None)
        ev["status"] = status
        ev["reasons"] = reasons
        out.append(ev)
    return out


# ── repeats ─────────────────────────────────────────────────────────────────
def _instances(timeline, rep) -> tuple[tuple[int, int], tuple[int, int]] | None:
    at = int(rep["atMs"])
    fw, tw = int(rep["fromWord"]), int(rep["toWord"])
    first = [x for x in timeline if fw <= x[0] <= tw and x[2] <= at]
    second = [x for x in timeline if fw <= x[0] <= tw and x[1] >= at]
    if not first or not second:
        return None
    # Last contiguous first-instance block before ``at``.
    s1 = max(x[1] for x in first if x[0] == fw)
    e1 = max(x[2] for x in first if x[0] == tw and x[1] >= s1) if any(
        x[0] == tw and x[1] >= s1 for x in first) else None
    s2 = min(x[1] for x in second if x[0] == fw)
    e2 = min(x[2] for x in second if x[0] == tw and x[1] >= s2) if any(
        x[0] == tw and x[1] >= s2 for x in second) else None
    if e1 is None or e2 is None:
        return None
    return (s1, e1), (s2, e2)


def repeat_similarity(f, a: tuple[int, int], b: tuple[int, int], total_ms: int) -> dict:
    """DTW cost between the two readings, against a control with the same
    sounds in the wrong order (the second reading reversed in time)."""
    step = 2 if max(a[1] - a[0], b[1] - b[0]) <= 3000 else 4
    fa = aa.span_features(f, *a, step=step)
    fb = aa.span_features(f, *b, step=step)
    rep = aa.dtw_cost(fa, fb)
    ctrl = aa.dtw_cost(fa, fb[::-1])
    return {"dtwCost": round(rep, 3), "controlCost": round(ctrl, 3),
            "control": "second reading reversed in time",
            "ratio": round(rep / ctrl, 3) if ctrl > 0 else None}


def review_repeats(f, v2: dict, total_ms: int) -> list[dict]:
    out = []
    tl = v2.get("timeline") or []
    for rep in v2.get("repeats") or []:
        inst = _instances(tl, rep)
        if inst is None:
            out.append(_event("repeat", wordIndex=int(rep["fromWord"]), original=rep,
                              status=INSUFFICIENT, reasons=["cannot locate both instances"]))
            continue
        sim = repeat_similarity(f, inst[0], inst[1], total_ms)
        r = sim["ratio"]
        if r is None:
            status, why = INSUFFICIENT, "no control span available"
        elif r <= REPEAT_VERIFY_RATIO:
            status, why = AUTO_VERIFIED, "the two instances sound alike (DTW) far more than a control span"
        elif r <= REPEAT_PROVISIONAL_RATIO:
            status, why = PROVISIONAL, "instances are similar, margin over control is small"
        else:
            status, why = FLAGGED, "instances are not more alike than a control span"
        out.append(_event("repeat", wordIndex=int(rep["fromWord"]), original=rep,
                          instancesMs=[list(inst[0]), list(inst[1])], acoustic=sim,
                          status=status, proposed=None, reasons=[why]))
    return out


# ── extra speech ────────────────────────────────────────────────────────────
def review_extra_speech(f, v2: dict, first_start: int, last_end: int, total_ms: int) -> list[dict]:
    out = []
    vs = aa.voice_span(f)
    if vs is None:
        return out
    lead = [e for e in v2.get("extraSpeech") or [] if e.get("where") == "lead"]
    tail = [e for e in v2.get("extraSpeech") or [] if e.get("where") == "tail"]
    voiced = (f.harmonicity >= 0.6) & (f.rms25 >= f.peak_db - 25)
    if first_start - vs[0] > 600:
        lo, hi = f.i(vs[0]), f.i(first_start)
        vms = int(voiced[lo:hi].sum()) * aa.HOP_MS
        if vms >= 300:
            covered = any(int(e["startMs"]) < first_start and int(e["endMs"]) > vs[0]
                          for e in lead)
            out.append(_event("extra_speech", wordIndex=1, where="lead",
                              original=lead or None, acoustic={"voicedMs": vms,
                                                               "voiceOnsetMs": vs[0]},
                              proposed=[vs[0], first_start],
                              status=PROVISIONAL if covered else FLAGGED,
                              reasons=["voiced speech before word 1" +
                                       (" (v2 marks it as extraSpeech)" if covered
                                        else " that v2 does not mark")]))
    if vs[1] - last_end > 600:
        lo, hi = f.i(last_end), f.i(vs[1])
        vms = int(voiced[lo:hi].sum()) * aa.HOP_MS
        if vms >= 300:
            covered = bool(tail)
            out.append(_event("extra_speech", wordIndex=None, where="tail",
                              original=tail or None, acoustic={"voicedMs": vms,
                                                               "voiceOffsetMs": vs[1]},
                              proposed=[last_end, vs[1]],
                              status=PROVISIONAL if covered else FLAGGED,
                              reasons=["voiced speech after the last word" +
                                       (" (v2 marks it)" if covered else " that v2 does not mark")]))
    return out


# ── ghunnah / qalqala correlates ────────────────────────────────────────────
def review_tajweed(f, v2: dict, harakaMs: float | None) -> list[dict]:
    """Acoustic correlates only; never auto_verified (needs an expert)."""
    out = []
    for w in v2.get("words") or []:
        for t in w.get("tajweed") or []:
            kind = t.get("kind") or t.get("type")
            s, e = int(t.get("startMs", 0)), int(t.get("endMs", 0))
            if e <= s:
                continue
            if kind == "ghunnah":
                nm = aa.nasal_murmur(f, s, e)
                h = (nm["murmurMs"] / harakaMs) if harakaMs else None
                consistent = nm["murmurMs"] >= 60
                out.append(_event("ghunnah", wordIndex=int(w["index"]), original=t,
                                  acoustic={**nm, "murmurHarakat": None if h is None else round(h, 2)},
                                  status=PROVISIONAL if consistent else INSUFFICIENT,
                                  proposed=None,
                                  reasons=["low-band murmur present (acoustic correlate only)"
                                           if consistent else "no clear nasal murmur measured"]))
            elif kind in ("qalqala", "qalqalah"):
                rb = aa.release_burst(f, s, e)
                present = rb["burstZ"] is not None
                out.append(_event("qalqala", wordIndex=int(w["index"]), original=t,
                                  acoustic=rb, proposed=None,
                                  status=PROVISIONAL if present else INSUFFICIENT,
                                  reasons=["closure + release burst found (correlate only)"
                                           if present else "no closure/burst pattern measured"]))
    return out


# ── one ayah ────────────────────────────────────────────────────────────────
def review_ayah(job: dict) -> dict:
    t0 = time.time()
    r, s, a = job["reciterId"], int(job["surah"]), int(job["ayah"])
    lab = job.get("label")
    rec = {
        "schema": SCHEMA, "reviewKind": "automated", "countsTowardHumanGate": False,
        "toolVersion": TOOL_VERSION, "key": f"{r}/{s}_{a}", "reciterId": r,
        "surah": s, "ayah": a, "mode": "draft" if lab else "v2-only",
        "inputsHash": job["inputsHash"], "reciterUnitMs": job.get("reciterUnitMs"),
    }
    v2 = _load_json(Path(job["v2Path"])) if job.get("v2Path") else None
    v1 = _load_json(Path(job["v1Path"])) if job.get("v1Path") else None
    rec["provenance"] = {
        "draftWordEdges": ("quran.com API segments, recitation "
                           f"{QURANCOM_RECITATION.get(r)} (measured on quran.com's own file)"
                           if lab else None),
        "draftMaddAndTimeline": "copied from the v2 engine output (circular for v2)" if lab else None,
        "v2": {"path": job.get("v2Path"), "engine": (v2 or {}).get("meta", {}).get("engine"),
               "model": (v2 or {}).get("meta", {}).get("model")},
        "v1": {"path": job.get("v1Path"),
               "strategy": (v1 or {}).get("meta", {}).get("strategy"),
               "model": "MahmoudAshraf/mms-300m-1130-forced-aligner" if v1 else None},
        "acoustic": "numpy signal processing (eval/acoustic_analysis.py), no model",
    }
    try:
        ap = Path(job["audioPath"])
        if not ap.is_file() and job.get("audioUrl"):
            fetch_audio(job["audioUrl"], ap)
        y = aa.load_audio(ap)
    except Exception as exc:  # noqa: BLE001
        rec.update(status=INSUFFICIENT, events=[], error=f"audio: {exc}")
        check_record(rec)
        return rec
    if v2 is None:
        rec.update(status=INSUFFICIENT, events=[], error="no v2 file")
        check_record(rec)
        return rec
    f = aa.compute_features(y)
    total = int(len(y) * 1000 / aa.SR)
    rec["audio"] = {"path": str(ap), "sha256": aa.sha256_file(ap), "durationMs": total,
                    "decoder": "miniaudio", "snrDb": f.meta["snrDb"],
                    "v2DurationMs": v2.get("durationMs"),
                    "v1DurationMs": (v1 or {}).get("durationMs")}
    warnings = []
    if v2.get("durationMs") and abs(int(v2["durationMs"]) - total) > 120:
        warnings.append(f"v2 durationMs {v2['durationMs']} differs from audio {total} ms")
    if v1 and v1.get("durationMs") and abs(int(v1["durationMs"]) - total) > 120:
        warnings.append(f"v1 durationMs {v1['durationMs']} differs from audio {total} ms")
        v1 = None
    if f.meta["snrDb"] < 20:
        warnings.append(f"low dynamic range ({f.meta['snrDb']} dB): acoustic evidence weak")
    off = qurancom_offset(y, Path(job["goldDir"]) if job.get("goldDir") else None, s, a) \
        if lab else {"lagMs": 0, "measured": False, "why": "no draft"}
    rec["qurancomOffset"] = off
    lag = off["lagMs"] if off.get("measured") and off.get("sameRecording", True) else 0
    if off.get("measured") and not off.get("sameRecording", True):
        warnings.append("quran.com audio is not the same recording: draft edges not comparable")

    v2w = {int(w["index"]): w for w in v2.get("words") or []}
    v1w = {int(w["index"]): w for w in (v1 or {}).get("words") or []}
    labw = {int(w["index"]): w for w in (lab or {}).get("words") or []}
    n = len(v2w)
    if lab and len(labw) != n:
        warnings.append(f"draft has {len(labw)} words, v2 has {n}")
    if v1 and len(v1w) != n:
        warnings.append(f"v1 has {len(v1w)} words, v2 has {n}: v1 ignored")
        v1w = {}
    tl = v2.get("timeline") or []
    repeated = {x[0] for x in tl if sum(1 for y2 in tl if y2[0] == x[0]) > 1}
    gaps = _gaps(f)
    events: list[dict] = []
    inst_starts: dict[int, list[int]] = {}
    for x in tl:
        inst_starts.setdefault(int(x[0]), []).append(int(x[1]))
    for i in range(1, n + 1):
        refs = {
            "draft": (int(labw[i]["startMs"]) - lag) if i in labw else None,
            "v2": int(v2w[i].get("speechStartMs", v2w[i]["startMs"])),
            "v1": int(v1w[i]["startMs"]) if i in v1w else None,
        }
        other = {}
        if i in repeated and len(inst_starts.get(i, [])) > 1:
            first_i = refs["v2"]
            for k in ("draft", "v1"):
                v = refs.get(k)
                if v is None:
                    continue
                near = min(inst_starts[i], key=lambda t: abs(t - v))
                if near != min(inst_starts[i]) and abs(near - v) < abs(first_i - v):
                    other[k] = v
                    refs[k] = None
        tl1 = [[int(x[0]), int(x[1]), int(x[2])] for x in tl]  # 1-based words
        ev = review_word_start(f, gaps, i, refs, repeated=i in repeated, total_ms=total,
                               timeline=tl1)
        assim = cross_word_assimilation(v2w[i - 1]["text"] if i > 1 else None, v2w[i]["text"])
        if assim and ev.get("context") == "continuous":
            ev["context"] = "cross_word_" + assim
            ev["conventionDependent"] = True
            if ev["status"] in (AUTO_VERIFIED, FLAGGED):
                ev["reasons"].append(f"{assim} across the word boundary: the merged sound "
                                     "belongs to both words, so the start is a convention")
                ev["status"] = PROVISIONAL
                ev["correctionProposed"] = False
        if other:
            ev["otherInstanceRefs"] = other
            ev["reasons"].append("excluded (points at a later reading of the word): "
                                 + ", ".join(other))
        events.append(ev)
    # Word ends that meet a gap (pause or ayah end).
    speech = aa.voice_span(f) or (0, total)
    for gs, ge in gaps:
        if gs <= speech[0] + 50:
            continue
        if ge - gs < PAUSE_MIN_MS and ge < total - 60:
            continue  # closure / reverb dip, not a stop
        # Which word ends here? the v2 occurrence whose end is nearest gs.
        occ = tl or [[int(w["index"]), int(w.get("speechStartMs", w["startMs"])),
                      int(w.get("speechEndMs", w["endMs"]))] for w in v2.get("words") or []]
        cand = min(occ, key=lambda x: abs(x[2] - gs))
        if abs(cand[2] - gs) > 600:
            continue
        i = int(cand[0])
        refs = {
            "draft": (int(labw[i]["endMs"]) - lag) if i in labw and i not in repeated else None,
            "v2": int(cand[2]),
            "v1": int(v1w[i]["endMs"]) if i in v1w and i not in repeated else None,
        }
        events.append(review_word_end(f, (gs, ge), i, refs))
    events += review_pauses(f, v2, gaps, speech)
    harakaMs = job.get("reciterUnitMs")
    if lab:
        events += review_madds(f, lab.get("madd") or [], v2, job.get("reciterUnitMs"))
    else:
        lm = [{"word": int(w["index"]), "clusterIndex": int(m["clusterIndex"]),
               "type": m["type"], "harakat": int(m.get("measuredHarakat") or 0),
               "startMs": int(m["startMs"]), "endMs": int(m["endMs"])}
              for w in v2.get("words") or [] for m in w.get("madd") or []]
        events += review_madds(f, lm, v2, job.get("reciterUnitMs"))
    events += review_repeats(f, v2, total)
    first = int(v2w[1].get("speechStartMs", v2w[1]["startMs"])) if n else 0
    last = int(v2w[n].get("speechEndMs", v2w[n]["endMs"])) if n else total
    events += review_extra_speech(f, v2, first, last, total)
    events += review_tajweed(f, v2, harakaMs)
    rec["warnings"] = warnings
    rec["events"] = events
    core = [e["status"] for e in events if e["eventType"] not in ("ghunnah", "qalqala")]
    rec["status"] = roll_up(core)
    rec["counts"] = {st: sum(1 for e in events if e["status"] == st)
                     for st in (AUTO_VERIFIED, PROVISIONAL, FLAGGED, INSUFFICIENT)}
    rec["elapsedS"] = round(time.time() - t0, 2)
    if job.get("plotDir"):
        rec["plots"] = _plots(f, rec, v2, lab, lag, Path(job["plotDir"]))
    check_record(rec)
    return rec


def _plots(f, rec, v2, lab, lag, plot_dir: Path) -> list[str]:
    """Evidence plots for flagged events (at most 6 per ayah)."""
    paths = []
    v2s = [int(w.get("speechStartMs", w["startMs"])) for w in v2.get("words") or []]
    dr = [int(w["startMs"]) - lag for w in (lab or {}).get("words") or []]
    for ev in [e for e in rec["events"] if e["status"] == FLAGGED][:6]:
        if ev["eventType"] == "madd":
            c = (ev["original"]["startMs"] + ev["original"]["endMs"]) // 2
        elif isinstance(ev.get("proposed"), list):
            c = sum(ev["proposed"]) // 2
        elif isinstance(ev.get("proposed"), int):
            c = ev["proposed"]
        elif ev.get("instancesMs"):
            c = ev["instancesMs"][1][0]
        else:
            continue
        lo, hi = max(0, c - 1500), c + 1500
        name = f"{rec['reciterId']}_{rec['surah']}_{rec['ayah']}_{ev['eventType']}_{ev.get('wordIndex')}_{c}.png"
        spans = {}
        if ev["eventType"] == "madd" and ev.get("acoustic", {}).get("stableVowelMs"):
            spans["steady vowel"] = [tuple(ev["acoustic"]["stableVowelMs"])]
            spans["v2 madd"] = [(ev["original"]["startMs"], ev["original"]["endMs"])]
        if ev.get("instancesMs"):
            spans["instances"] = [tuple(x) for x in ev["instancesMs"]]
        spans["v2 pause"] = [(int(p["startMs"]), int(p["endMs"])) for p in v2.get("pauses") or []]
        p = aa.plot_evidence(f, lo, hi, plot_dir / name,
                             title=f"{rec['key']} {ev['eventType']} w{ev.get('wordIndex')}: "
                                   f"{'; '.join(ev.get('reasons') or [])[:110]}",
                             marks={"v2 start": v2s, "draft (offset-corrected)": dr},
                             spans=spans)
        paths.append(str(p))
        ev["plot"] = str(p)
    return paths


# ── jobs ────────────────────────────────────────────────────────────────────
def build_jobs(args) -> list[dict]:
    jobs = []
    gold_dirs = {}
    if args.gold_root:
        for rid, recid in QURANCOM_RECITATION.items():
            d = Path(args.gold_root) / str(recid)
            if d.is_dir():
                gold_dirs[rid] = d
    profiles: dict[str, float | None] = {}

    def prof(rid):
        if rid not in profiles:
            pj = _load_json(Path(args.v2_root) / rid / "_profile.json") or {}
            profiles[rid] = pj.get("harakaMs")
        return profiles[rid]

    only = set()
    for tok in (args.only or "").split(","):
        tok = tok.strip()
        if tok:
            s, a = tok.split(":")
            only.add((int(s), int(a)))
    items = []
    if args.sample:
        for line in Path(args.sample).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            rid, sa = line.split()[:2]
            s, a = sa.split(":")
            items.append((rid, int(s), int(a), None))
    else:
        for fp in sorted(Path(args.labels).rglob("*.json")):
            if fp.name.startswith("_"):
                continue
            lab = _load_json(fp)
            if not lab or "words" not in lab:
                continue
            items.append((lab["reciterId"], int(lab["surah"]), int(lab["ayah"]), lab))
    for rid, s, a, lab in items:
        if args.reciter and rid != args.reciter:
            continue
        if only and (s, a) not in only:
            continue
        v2p = Path(args.v2_root) / rid / str(s) / f"{a}.json"
        v1p = Path(args.v1_root) / rid / str(s) / f"{a}.json"
        url = (lab or {}).get("audioUrl") or ""
        if not url and args.folders:
            folder = args.folders.get(rid)
            if folder:
                url = f"https://everyayah.com/data/{folder}/{s:03d}{a:03d}.mp3"
        job = {
            "reciterId": rid, "surah": s, "ayah": a, "label": lab,
            "v2Path": str(v2p) if v2p.is_file() else None,
            "v1Path": str(v1p) if v1p.is_file() else None,
            "audioPath": str(audio_path(Path(args.audio_cache), rid, s, a)),
            "audioUrl": url, "goldDir": str(gold_dirs[rid]) if rid in gold_dirs else None,
            "profileHarakaMs": prof(rid),
            "plotDir": str(Path(args.out) / "plots") if args.plots else None,
        }
        h_in = {"label": lab, "v2": _file_hash(v2p), "v1": _file_hash(v1p), "tool": TOOL_VERSION}
        job["inputsHash"] = _hash_obj(h_in)
        jobs.append(job)
    return jobs


def _file_hash(p: Path) -> str | None:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _madd_list(job: dict, v2: dict) -> list[dict]:
    lab = job.get("label")
    if lab:
        return lab.get("madd") or []
    return [{"word": int(w["index"]), "clusterIndex": int(m["clusterIndex"]),
             "type": m["type"], "harakat": int(m.get("measuredHarakat") or 0),
             "startMs": int(m["startMs"]), "endMs": int(m["endMs"])}
            for w in v2.get("words") or [] for m in w.get("madd") or []]


def tabii_vowel_ms(job: dict) -> list[int]:
    """Pre-pass: acoustic length of every 2-count natural madd of an ayah."""
    v2 = _load_json(Path(job["v2Path"])) if job.get("v2Path") else None
    if v2 is None:
        return []
    try:
        ap = Path(job["audioPath"])
        if not ap.is_file() and job.get("audioUrl"):
            fetch_audio(job["audioUrl"], ap)
        f = aa.compute_features(aa.load_audio(ap))
    except Exception:  # noqa: BLE001
        return []
    out = []
    for m in _madd_list(job, v2):
        if m["type"] == "tabii" and int(m["harakat"]) == 2:
            r = aa.stable_voiced_run(f, int(m["startMs"]), int(m["endMs"]))
            if r is not None:
                out.append(r[1] - r[0])
    return out


def attach_reciter_units(jobs: list[dict], out: Path, workers: int = 1, log=print) -> dict:
    """Median natural-madd vowel length / 2 per reciter (cached by inputsHash)."""
    cache_p = out / "_tabii_cache.json"
    cache = _load_json(cache_p) or {}
    todo = [j for j in jobs if j["inputsHash"] not in cache]
    if todo:
        log(f"pre-pass: measuring natural madds in {len(todo)} ayahs")
        if workers <= 1:
            for j in todo:
                cache[j["inputsHash"]] = tabii_vowel_ms(j)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for j, v in zip(todo, ex.map(tabii_vowel_ms, todo)):
                    cache[j["inputsHash"]] = v
        out.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(cache), encoding="utf-8")
    pooled: dict[str, list[int]] = {}
    for j in jobs:
        pooled.setdefault(j["reciterId"], []).extend(cache.get(j["inputsHash"]) or [])
    units = {r: (statistics.median(v) / 2.0 if len(v) >= 5 else None)
             for r, v in pooled.items()}
    for j in jobs:
        j["reciterUnitMs"] = units.get(j["reciterId"])
    return {r: {"unitMs": None if u is None else round(u, 1), "n": len(pooled[r])}
            for r, u in units.items()}


def record_path(out: Path, job: dict) -> Path:
    return out / "records" / job["reciterId"] / f"{job['surah']}_{job['ayah']}.json"


def run(jobs: list[dict], out: Path, *, workers: int = 1, resume: bool = True,
        log=print) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    todo = []
    skipped = 0
    for j in jobs:
        rp = record_path(out, j)
        old = _load_json(rp) if resume else None
        if old and old.get("inputsHash") == j["inputsHash"] and "error" not in old \
                and old.get("reciterUnitMs") == j.get("reciterUnitMs"):
            skipped += 1
            continue
        todo.append(j)
    log(f"{len(jobs)} jobs, {skipped} already done, {len(todo)} to run, workers={workers}")
    failures = []

    def save(j, rec):
        rp = record_path(out, j)
        rp.parent.mkdir(parents=True, exist_ok=True)
        tmp = rp.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(rp)

    if workers <= 1:
        for k, j in enumerate(todo, 1):
            try:
                rec = review_ayah(j)
            except Exception as exc:  # noqa: BLE001
                failures.append((j["reciterId"], j["surah"], j["ayah"], repr(exc)))
                log(traceback.format_exc())
                continue
            save(j, rec)
            log(f"[{k}/{len(todo)}] {rec['key']} {rec['status']} {rec.get('counts')}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(review_ayah, j): j for j in todo}
            for k, fu in enumerate(as_completed(futs), 1):
                j = futs[fu]
                try:
                    rec = fu.result()
                except Exception as exc:  # noqa: BLE001
                    failures.append((j["reciterId"], j["surah"], j["ayah"], repr(exc)))
                    continue
                save(j, rec)
                if k % 10 == 0 or k == len(todo):
                    log(f"[{k}/{len(todo)}] last {rec['key']} {rec['status']}")
    state = {"jobs": len(jobs), "skipped": skipped, "ran": len(todo) - len(failures),
             "failures": failures, "toolVersion": TOOL_VERSION}
    (out / "_checkpoint.json").write_text(json.dumps(state, indent=1), encoding="utf-8")
    return state


def main(argv=None) -> int:
    pub = Path("E:/E-partation/Quraan/quran-surah-reciter-audio")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", type=Path, default=HAND_DIR)
    ap.add_argument("--sample", type=Path, help="lines '<reciterId> <s>:<a>' (v2-only mode)")
    ap.add_argument("--v2-root", type=Path, default=pub / "word-alignment-v2")
    ap.add_argument("--v1-root", type=Path, default=pub / "word-alignment")
    ap.add_argument("--gold-root", type=Path, help="fetch_gold.py output (quran.com audio)")
    ap.add_argument("--audio-cache", type=Path, required=True)
    ap.add_argument("--reciters-yaml", type=Path, default=ROOT / "reciters.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reciter")
    ap.add_argument("--only", help="e.g. 2:17,1:1")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--plots", action="store_true")
    args = ap.parse_args(argv)
    args.folders = _folders(args.reciters_yaml)
    jobs = build_jobs(args)
    units = attach_reciter_units(jobs, args.out, workers=args.workers)
    print("reciter acoustic haraka units:", json.dumps(units))
    state = run(jobs, args.out, workers=args.workers, resume=not args.no_resume)
    print(json.dumps({k: v for k, v in state.items() if k != "failures"}),
          f"failures={len(state['failures'])}")
    for f in state["failures"]:
        print("FAILED", *f)
    return 1 if state["failures"] else 0


def _folders(path: Path) -> dict[str, str]:
    out = {}
    cur = None
    try:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            st = line.strip()
            if line.startswith("  ") and not line.startswith("    ") and st.endswith(":"):
                cur = st[:-1]
            elif cur and st.startswith("everyayah_folder:"):
                out[cur] = st.split(":", 1)[1].strip()
    except OSError:
        pass
    return out


if __name__ == "__main__":
    raise SystemExit(main())

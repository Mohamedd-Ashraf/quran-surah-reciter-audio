"""Validate a schemaVersion 2 ayah JSON before publish.

Unlike v1, long silences between words are **legal** (they are published as
``pauses``), and repeats are legal (published as ``timeline``/``repeats``).
What must hold: every word present once in order, monotonic non-overlapping
spans inside the audio, speech edges inside the karaoke span, pauses and
timeline consistent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str]

    def __bool__(self) -> bool:
        return self.ok


def validate_v2(data: dict[str, Any], *, expected_words: list[str] | None = None,
                max_word_ms: int = 30000) -> ValidationResult:
    errors: list[str] = []
    for key in ("schemaVersion", "reciterId", "surah", "ayah", "durationMs", "words"):
        if key not in data:
            errors.append(f"missing_field:{key}")
    if errors:
        return ValidationResult(False, errors)
    if data["schemaVersion"] != 2:
        errors.append("schema_version")
    duration = int(data["durationMs"])
    words = data["words"]
    if not isinstance(words, list) or not words:
        return ValidationResult(False, ["empty_words"])
    if expected_words is not None:
        if len(words) != len(expected_words):
            errors.append(f"word_count expected={len(expected_words)} got={len(words)}")
        else:
            for i, w in enumerate(words):
                if w.get("text") != expected_words[i]:
                    errors.append(f"text_mismatch at {i + 1}")
                    break

    prev_end = 0
    for i, w in enumerate(words):
        idx = int(w.get("index", -1))
        if idx != i + 1:
            errors.append(f"index_order at {i}")
        s, e = int(w["startMs"]), int(w["endMs"])
        ss = int(w.get("speechStartMs", s))
        se = int(w.get("speechEndMs", e))
        if s < 0 or e <= s:
            errors.append(f"bad_span at {idx}")
        if e > duration + 50:
            errors.append(f"end_past_duration at {idx}")
        if s < prev_end - 30:
            errors.append(f"overlap at {idx}")
        if not (s <= ss < se <= max(e, se)) or se > duration + 50:
            errors.append(f"speech_edges at {idx}")
        if e - s > max_word_ms:
            errors.append(f"too_long at {idx}: {e - s}ms")
        for m in w.get("madd") or []:
            if m.get("verdict") not in ("ok", "short", "long", "uncertain"):
                errors.append(f"madd_verdict at {idx}")
        for t in w.get("tajweed") or []:
            if t.get("kind") not in ("ghunnah", "qalqalah") or t.get("verdict") not in (
                    "ok", "short", "long", "missing", "uncertain"):
                errors.append(f"tajweed at {idx}")
        prev_end = e

    for p in data.get("pauses") or []:
        if not (0 <= int(p["startMs"]) < int(p["endMs"]) <= duration + 50):
            errors.append("bad_pause")
            break
        if not (1 <= int(p["afterWord"]) <= len(words)):
            errors.append("bad_pause_word")
            break

    first_start = int(words[0]["startMs"])
    last_end = int(words[-1]["endMs"])
    for x in data.get("extraSpeech") or []:
        xs, xe, where = int(x.get("startMs", -1)), int(x.get("endMs", -1)), x.get("where")
        if where not in ("lead", "tail") or not (0 <= xs < xe <= duration + 50):
            errors.append("bad_extra_speech")
            break
        if where == "lead" and xe > first_start + 30:
            errors.append("word1_inside_lead_extra")
            break
        if where == "tail" and xs < last_end - 30:
            errors.append("last_word_inside_tail_extra")
            break

    tl = data.get("timeline")
    if tl is not None:
        last = -1
        seen: set[int] = set()
        for w, s, e in tl:
            if s < last - 30 or e <= s or not (1 <= w <= len(words)):
                errors.append("bad_timeline")
                break
            seen.add(int(w))
            last = e
        if len(seen) != len(words):
            errors.append("timeline_missing_words")

    return ValidationResult(len(errors) == 0, errors)

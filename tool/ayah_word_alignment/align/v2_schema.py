"""schemaVersion 2 JSON for ``word-alignment-v2/{reciterId}/{surah}/{ayah}.json``.

Additive over v1 field names so the same Dart parser can read both:
``words[].startMs/endMs`` keep the karaoke meaning (contiguous unless a real
pause); new fields carry the audible edges, real pauses, and per-madd data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .phoneme_engine import AyahOut

SCHEMA_VERSION = 2


def to_v2_json(
    *, reciter_id: str, surah: int, ayah: int, audio_file: str, out: AyahOut
) -> dict[str, Any]:
    madd_by_word: dict[int, list[dict[str, Any]]] = {}
    for m in out.madds:
        madd_by_word.setdefault(m.word, []).append(
            {
                "clusterIndex": m.cluster_index,
                "type": m.type,
                "allowedHarakat": list(m.allowed),
                "measuredHarakat": m.measured_harakat,
                **(
                    {"durationHarakat": m.duration_harakat}
                    if m.duration_harakat is not None
                    else {}
                ),
                "startMs": m.start_ms,
                "endMs": m.end_ms,
                "verdict": m.verdict,
                "confidence": round(m.confidence, 2),
            }
        )
    taj_by_word: dict[int, list[dict[str, Any]]] = {}
    for t in getattr(out, "tajweed", None) or []:
        item = {"kind": t.kind, "clusterIndex": t.cluster_index,
                "startMs": t.start_ms, "endMs": t.end_ms,
                "verdict": t.verdict, "confidence": round(t.confidence, 2)}
        if t.duration_harakat is not None:
            item["durationHarakat"] = t.duration_harakat
        if t.probability is not None:
            item["probability"] = t.probability
        if getattr(t, "subtype", None):
            item["subtype"] = t.subtype
        taj_by_word.setdefault(t.word, []).append(item)
    words = []
    for w in out.words:
        item: dict[str, Any] = {
            "index": w.index,
            "text": w.text,
            "startMs": w.start_ms,
            "endMs": w.end_ms,
            "speechStartMs": w.speech_start_ms,
            "speechEndMs": w.speech_end_ms,
            "confidence": w.confidence,
        }
        if w.index in madd_by_word:
            item["madd"] = madd_by_word[w.index]
        # E7 (optional, additive): ghunnah length / qalqala presence.
        if w.index in taj_by_word:
            item["tajweed"] = taj_by_word[w.index]
        words.append(item)
    data: dict[str, Any] = {
        "schemaVersion": SCHEMA_VERSION,
        "reciterId": reciter_id,
        "surah": surah,
        "ayah": ayah,
        "audioFile": audio_file,
        "durationMs": out.duration_ms,
        "words": words,
        "pauses": out.pauses,
        "meta": {**out.meta, "harakaMs": out.haraka_ms},
    }
    # Only when the reciter repeated something: every spoken occurrence
    # [word(1-based), startMs, endMs] in time order, plus the jumps.
    if out.repeats:
        data["timeline"] = [[w + 1, s, e] for w, s, e in out.timeline]
        data["repeats"] = out.repeats
    # Speech outside the ayah text (basmala before ayah 1, takbir, ...). Word 1
    # never starts inside a lead span.
    if out.extra_speech:
        data["extraSpeech"] = out.extra_speech
    if out.voice_onset_ms is not None:
        data["voiceOnsetMs"] = out.voice_onset_ms
        data["voiceReleaseMs"] = out.voice_release_ms
        data["voiceEnvelopeSource"] = "v2-phoneme"
    return data


def write_v2_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

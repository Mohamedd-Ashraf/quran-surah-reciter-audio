"""Download a word-timing reference set from the public quran.com API.

quran.com publishes per-word segments for its own ayah-by-ayah audio
(``https://verses.quran.com/{url}``). Both engines are evaluated on **that same
audio**, so the comparison does not depend on EveryAyah file offsets.

Output (local only, never published):
    <out>/<recitationId>/<SSSAAA>.mp3
    <out>/<recitationId>/gold.json   {"S:A": [[word, startMs, endMs], ...]}

Usage:
    python eval/fetch_gold.py --out eval_data
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

API = "https://api.quran.com/api/v4/recitations/{rid}/by_chapter/{surah}?per_page=300&fields=segments"
AUDIO = "https://verses.quran.com/{url}"

# quran.com recitation id -> our reciterId (for reporting only).
RECITATIONS = {
    7: "ar.alafasy",
    6: "ar.husary",
    9: "ar.minshawi",
    2: "ar.abdulsamad",
}

# (surah, first_ayah, last_ayah) — mix of short/long ayahs, waqf, lazim, muttasil.
SAMPLE = [
    (1, 1, 7),
    (2, 1, 20),
    (2, 255, 255),
    (2, 282, 282),
    (18, 1, 10),
    (36, 1, 20),
    (55, 1, 20),
    (67, 1, 15),
    (69, 1, 3),
    (112, 1, 4),
    (113, 1, 5),
    (114, 1, 6),
]

_UA = {"User-Agent": "ayah-word-alignment-eval/1.0"}


def _get(url: str) -> bytes:
    last: Exception | None = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=_UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


def fetch(out: Path, recitations: dict[int, str] | None = None) -> None:
    recitations = recitations or RECITATIONS
    for rid in recitations:
        rdir = out / str(rid)
        rdir.mkdir(parents=True, exist_ok=True)
        gold: dict[str, list[list[int]]] = {}
        for surah in sorted({s for s, _, _ in SAMPLE}):
            data = json.loads(_get(API.format(rid=rid, surah=surah)))
            wanted = {
                a
                for s, a0, a1 in SAMPLE
                if s == surah
                for a in range(a0, a1 + 1)
            }
            for f in data.get("audio_files", []):
                s, a = (int(x) for x in f["verse_key"].split(":"))
                if a not in wanted or not f.get("segments"):
                    continue
                segs = [
                    [int(seg[1]), int(seg[2]), int(seg[3])]
                    for seg in f["segments"]
                    if len(seg) >= 4
                ]
                if not segs:
                    continue
                mp3 = rdir / f"{s:03d}{a:03d}.mp3"
                if not mp3.is_file():
                    url = f["url"]
                    if url.startswith("//"):
                        url = "https:" + url
                    elif not url.startswith("http"):
                        url = AUDIO.format(url=url.lstrip("/"))
                    try:
                        mp3.write_bytes(_get(url))
                    except RuntimeError as exc:
                        print(f"skip {s}:{a}: {exc}")
                        continue
                gold[f"{s}:{a}"] = segs
        (rdir / "gold.json").write_text(
            json.dumps({"recitationId": rid, "reciterId": recitations[rid],
                        "segments": gold}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"recitation {rid}: {len(gold)} ayahs")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    fetch(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

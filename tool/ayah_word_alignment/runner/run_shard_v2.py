"""Align one shard of a reciter's ayahs with the v2 phoneme engine.

Writes ``<output-root>/<reciterId>/<surah>/<ayah>.json`` (schemaVersion 2) and
``<failed-root>/summary_shard<N>.json``. Resumes: valid existing v2 files are
skipped unless ``--force-rebuild``.

    python runner/run_shard_v2.py --reciter-id ar.husary --surahs 1-114 \
        --shard-index 0 --shard-count 20 --output-root out --failed-root failed \
        --tmp-dir tmp [--only-ayahs 2:255,1:1-7]
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from align.phoneme_engine import SAMPLE_RATE, PhonemeEngine  # noqa: E402
from align.v2_schema import to_v2_json, write_v2_json  # noqa: E402
from runner.audio_fetch import download, everyayah_url, looks_like_mp3  # noqa: E402
from text.ayah_counts import AYAH_COUNTS  # noqa: E402
from text.load_quran import ayah_entry  # noqa: E402
from text.phonetize import phonetize_ayah  # noqa: E402
from text.tokenize import api_words_from_text  # noqa: E402
from validate.validate_v2 import validate_v2  # noqa: E402

logger = logging.getLogger("run_shard_v2")


def parse_surahs(spec: str) -> list[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
            out.update(range(a, b + 1))
        else:
            out.add(int(part))
    return sorted(s for s in out if 1 <= s <= 114)


def parse_only(spec: str) -> list[tuple[int, int]]:
    """``2:255,1:1-7`` → [(2,255),(1,1)...(1,7)]."""
    out: list[tuple[int, int]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        s, a = part.split(":", 1)
        if "-" in a:
            a0, a1 = (int(x) for x in a.split("-", 1))
            out.extend((int(s), x) for x in range(a0, a1 + 1))
        else:
            out.append((int(s), int(a)))
    return out


def load_mp3(path: Path):
    import miniaudio
    import numpy as np

    d = miniaudio.decode_file(
        str(path), nchannels=1, sample_rate=SAMPLE_RATE,
        output_format=miniaudio.SampleFormat.FLOAT32,
    )
    return np.asarray(d.samples, dtype=np.float32)


def existing_ok(path: Path, words: list[str]) -> bool:
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    return data.get("schemaVersion") == 2 and bool(validate_v2(data, expected_words=words))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reciter-id", required=True)
    ap.add_argument("--surahs", default="1-114")
    ap.add_argument("--only-ayahs", default="")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--failed-root", type=Path, required=True)
    ap.add_argument("--tmp-dir", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "reciters.yaml")
    ap.add_argument("--force-rebuild", action="store_true")
    ap.add_argument("--max-ayahs", type=int, default=0)
    ap.add_argument("--onnx", default="",
                    help="E8: run the acoustic model from this ONNX file "
                         "(align/onnx_backend.py) instead of torch")
    ap.add_argument("--sweep-jump-penalties", default="",
                    help="Diagnostics only (E2): comma list, e.g. -6,-9,-12,-16,-20. "
                         "Writes <failed-root>/sweep_shard<N>.json, no ayah JSON.")
    ap.add_argument("--deadline-minutes", type=float, default=0,
                    help="Stop cleanly after this wall time (resume on rerun)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    rec = (cfg.get("reciters") or {}).get(args.reciter_id)
    if not rec:
        logger.error("unknown reciter %s", args.reciter_id)
        return 2
    folder = rec["everyayah_folder"]
    # E13: the v2 phonetic reference (quran-transcript) and the acoustic model
    # are Hafs-only; Warsh reciters stay on v1 until a Warsh phonetizer exists
    # (docs/planning/word_alignment_v2_warsh.md).
    if rec.get("rewaya", "hafs") != "hafs" or args.reciter_id.startswith("ar.warsh"):
        logger.error("v2 supports Hafs only; %s stays on v1", args.reciter_id)
        return 3

    if args.only_ayahs:
        items = parse_only(args.only_ayahs)
    else:
        items = [
            (s, a)
            for s in parse_surahs(args.surahs)
            for a in range(1, AYAH_COUNTS[s - 1] + 1)
        ]
    # Interleave so shards get a similar mix of long and short ayahs.
    items = items[args.shard_index :: max(1, args.shard_count)]
    if args.max_ayahs:
        items = items[: args.max_ayahs]

    out_root = args.output_root / args.reciter_id
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    args.failed_root.mkdir(parents=True, exist_ok=True)

    sweep_pen = [float(x) for x in args.sweep_jump_penalties.split(",") if x.strip()]
    sweep: dict[str, dict] = {}
    engine: PhonemeEngine | None = None
    done = skipped = 0
    failures: list[dict] = []
    audio_s = 0.0
    t0 = time.time()
    stopped_early = False
    for s, a in items:
        if args.deadline_minutes and time.time() - t0 > args.deadline_minutes * 60:
            stopped_early = True
            logger.warning("deadline reached; stopping (rerun resumes)")
            break
        words = api_words_from_text(ayah_entry(s, a)["aya_text"])
        dest = out_root / str(s) / f"{a}.json"
        if not sweep_pen and not args.force_rebuild and existing_ok(dest, words):
            skipped += 1
            continue
        mp3 = args.tmp_dir / f"{s:03d}{a:03d}.mp3"
        try:
            if not looks_like_mp3(mp3):
                download(everyayah_url(folder, s, a), mp3)
            ref = phonetize_ayah(s, a, words)
            if ref is None:
                raise ValueError("phonetic_word_map")
            if engine is None:
                engine = PhonemeEngine(onnx_path=args.onnx or None)
            wave = load_mp3(mp3)
            audio_s += len(wave) / SAMPLE_RATE
            if sweep_pen:
                sweep[f"{s}:{a}"] = engine.sweep(wave, ref, sweep_pen)
                done += 1
                continue
            out = engine.align(wave, ref, words)
            data = to_v2_json(reciter_id=args.reciter_id, surah=s, ayah=a,
                              audio_file=mp3.name, out=out)
            res = validate_v2(data, expected_words=words)
            if not res:
                raise ValueError("invalid:" + ";".join(res.errors[:3]))
            write_v2_json(data, dest)
            done += 1
        except Exception as exc:  # noqa: BLE001
            logger.warning("fail %s:%s %s", s, a, exc)
            failures.append({"surah": s, "ayah": a, "reason": str(exc)[:300]})
        finally:
            mp3.unlink(missing_ok=True)
        if (done + len(failures)) % 25 == 0 and done:
            logger.info("progress done=%d fail=%d skip=%d rtf=%.2f", done,
                        len(failures), skipped,
                        (time.time() - t0) / audio_s if audio_s else 0)

    summary = {
        "reciterId": args.reciter_id,
        "shardIndex": args.shard_index,
        "shardCount": args.shard_count,
        "planned": len(items),
        "done": done,
        "skipped": skipped,
        "failed": len(failures),
        "stoppedEarly": stopped_early,
        "failures": failures,
        "audioSeconds": round(audio_s, 1),
        "wallSeconds": round(time.time() - t0, 1),
    }
    (args.failed_root / f"summary_shard{args.shard_index}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if sweep_pen:
        (args.failed_root / f"sweep_shard{args.shard_index}.json").write_text(
            json.dumps({"reciterId": args.reciter_id, "penalties": sweep_pen,
                        "ayahs": sweep}, ensure_ascii=False), encoding="utf-8")
    logger.info("summary %s", {k: v for k, v in summary.items() if k != "failures"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

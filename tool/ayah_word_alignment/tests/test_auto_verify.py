"""E3 automated review: acoustic toolkit, decision logic, provenance guards.

Synthetic audio only (written to a temp dir), so these run without the model
or network. Real-audio perturbation results live in eval/auto_review/.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

import acoustic_analysis as aa  # noqa: E402
import auto_verify as av  # noqa: E402
import hand_labels  # noqa: E402
import release_gate  # noqa: E402
from madd_text_rules import check_type, cross_word_assimilation, expected_type  # noqa: E402
from verification_schema import (  # noqa: E402
    AUTO_REVIEW_DIR, AUTO_VERIFIED, FLAGGED, HUMAN_VERIFIED, INSUFFICIENT, PROVISIONAL,
    SCHEMA, ProvenanceError, check_record, roll_up,
)

SR = aa.SR


def tone(ms, f0=180.0, amp=0.3, vowel=True):
    t = np.arange(int(SR * ms / 1000)) / SR
    y = sum(amp / k * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 8))
    if not vowel:
        y = y * (1 + 0.5 * np.sin(2 * np.pi * 7 * t))
    return y.astype(np.float32)


def sil(ms, level=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.standard_normal(int(SR * ms / 1000)) * level).astype(np.float32)


def word(ms, f0):
    """A 'word': two vowels separated by a short closure (energy dip)."""
    a = ms // 2 - 30
    return np.concatenate([tone(a, f0), sil(60, 3e-3), tone(ms - a - 60, f0 * 1.2)])


def write_wav(path: Path, y: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    y16 = np.clip(y * 32767, -32768, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(y16.tobytes())
    return path


def build_ayah(tmp: Path, *, lead_ms=500, shift_draft=0, lead_speech_ms=0, noise=0.0,
               pause_after=2, pause_ms=600, v2_pause=True):
    """Three words; a real pause after word ``pause_after``. Returns job dict."""
    parts, starts, ends = [], [], []
    t = 0

    def add(y):
        nonlocal t
        parts.append(y)
        t += int(len(y) * 1000 / SR)

    if lead_speech_ms:
        add(tone(lead_speech_ms, 140))
        add(sil(400))
    add(sil(lead_ms))
    for i, (ms, f0) in enumerate([(700, 170), (600, 200), (800, 150)], 1):
        starts.append(t)
        add(word(ms, f0))
        ends.append(t)
        if i == pause_after:
            add(sil(pause_ms))
    add(sil(400))
    y = np.concatenate(parts)
    if noise:
        y = y + np.random.default_rng(1).standard_normal(len(y)).astype(np.float32) * noise
    wav = write_wav(tmp / "audio" / "ar.test" / "001001.wav", y)
    total = int(len(y) * 1000 / SR)
    v2 = {"schemaVersion": 2, "reciterId": "ar.test", "surah": 1, "ayah": 1,
          "durationMs": total, "meta": {"engine": "v2-phoneme", "model": "x"},
          "pauses": ([{"afterWord": pause_after, "startMs": ends[pause_after - 1],
                       "endMs": starts[pause_after]}] if v2_pause else []),
          "words": [{"index": i + 1, "text": "كَتَبَ", "startMs": s, "endMs": e,
                     "speechStartMs": s, "speechEndMs": e, "madd": []}
                    for i, (s, e) in enumerate(zip(starts, ends))]}
    v2p = tmp / "v2" / "ar.test" / "1" / "1.json"
    v2p.parent.mkdir(parents=True, exist_ok=True)
    v2p.write_text(json.dumps(v2, ensure_ascii=False), encoding="utf-8")
    lab = {"reciterId": "ar.test", "surah": 1, "ayah": 1, "status": "draft",
           "labeller": "", "words": [{"index": i + 1, "startMs": s + shift_draft,
                                      "endMs": e + shift_draft}
                                     for i, (s, e) in enumerate(zip(starts, ends))],
           "madd": []}
    job = {"reciterId": "ar.test", "surah": 1, "ayah": 1, "label": lab,
           "v2Path": str(v2p), "v1Path": None, "audioPath": str(wav), "audioUrl": "",
           "goldDir": None, "inputsHash": "t", "reciterUnitMs": None}
    return job, starts, ends


def starts_of(rec):
    return {e["wordIndex"]: e for e in rec["events"] if e["eventType"] == "word_start"}


class AcousticTest(unittest.TestCase):
    def test_onset_and_silence(self):
        y = np.concatenate([sil(500), tone(400), sil(300), tone(400), sil(200)])
        f = aa.compute_features(y)
        on, off = aa.voice_span(f)
        self.assertLessEqual(abs(on - 500), 20)
        self.assertLessEqual(abs(off - 1600), 30)
        runs = aa.silence_runs(f, 150)
        self.assertTrue(any(abs(s - 900) <= 30 and abs(e - 1200) <= 30 for s, e in runs))

    def test_stable_vowel_length(self):
        y = np.concatenate([sil(200), tone(150, 120), tone(600, 200), tone(150, 300), sil(200)])
        f = aa.compute_features(y)
        r = aa.stable_voiced_run(f, 500, 800)
        self.assertIsNotNone(r)
        self.assertLessEqual(abs((r[1] - r[0]) - 600), 80)

    def test_xcorr_lag(self):
        y = np.concatenate([sil(100), tone(300), sil(100), tone(200, 250)])
        z = np.concatenate([np.zeros(int(SR * 0.026), dtype=np.float32), y])
        lag, corr = aa.xcorr_lag_ms(y, z)
        self.assertEqual(lag, 26)
        self.assertGreater(corr, 0.9)

    def test_missing_and_corrupt_audio(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(aa.AudioError):
                aa.load_audio(Path(d) / "nope.mp3")
            bad = Path(d) / "bad.mp3"
            bad.write_bytes(b"\x00garbage" * 100)
            with self.assertRaises(aa.AudioError):
                aa.load_audio(bad)

    def test_dtw_prefers_true_repeat(self):
        f = aa.compute_features(np.concatenate(
            [word(600, 170), word(500, 240), sil(300), word(600, 170), word(500, 240)]))
        a, b = (0, 1100), (1400, 2500)
        sim = av.repeat_similarity(f, a, b, 2500)
        self.assertLess(sim["ratio"], av.REPEAT_VERIFY_RATIO)


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_correct_boundaries_verify(self):
        job, starts, _ = build_ayah(self.d)
        rec = av.review_ayah(job)
        ws = starts_of(rec)
        self.assertEqual(ws[1]["context"], "ayah_onset")
        self.assertEqual(ws[3]["context"], "after_pause")
        for i in (1, 3):
            self.assertLessEqual(abs(ws[i]["proposed"] - starts[i - 1]), 20)
            self.assertFalse(ws[i]["correctionProposed"])
        check_record(rec)

    def test_shifted_draft_gets_correction(self):
        job, starts, _ = build_ayah(self.d, shift_draft=-180)
        ws = starts_of(av.review_ayah(job))
        self.assertTrue(ws[1]["correctionProposed"])
        self.assertLessEqual(abs(ws[1]["draftDeltaMs"] + 180), 25)
        self.assertEqual(ws[1]["draftBand"], "100-250")

    def test_leading_silence_shifts_onset(self):
        job, starts, _ = build_ayah(self.d, lead_ms=1500)
        ws = starts_of(av.review_ayah(job))
        self.assertLessEqual(abs(ws[1]["acoustic"]["onsetMs"] - starts[0]), 20)

    def test_trailing_silence_word_end(self):
        job, _, ends = build_ayah(self.d)
        rec = av.review_ayah(job)
        we = [e for e in rec["events"] if e["eventType"] == "word_end"]
        self.assertTrue(we)
        last = [e for e in we if e["wordIndex"] == 3][0]
        lo, hi = last["acoustic"]["offsetRangeMs"]
        self.assertLessEqual(lo - 40, ends[2])
        self.assertGreaterEqual(hi + 40, ends[2])

    def test_basmala_like_lead_speech_flagged(self):
        job, _, _ = build_ayah(self.d, lead_speech_ms=1200)
        rec = av.review_ayah(job)
        ex = [e for e in rec["events"] if e["eventType"] == "extra_speech"]
        self.assertEqual(len(ex), 1)
        self.assertEqual(ex[0]["status"], FLAGGED)

    def test_mid_stop_pause_verified_and_missed_pause_found(self):
        job, _, _ = build_ayah(self.d)
        rec = av.review_ayah(job)
        p = [e for e in rec["events"] if e["eventType"] == "pause"]
        self.assertEqual([e["status"] for e in p], [AUTO_VERIFIED])
        job2, _, _ = build_ayah(self.d / "b", v2_pause=False)
        rec2 = av.review_ayah(job2)
        self.assertTrue([e for e in rec2["events"] if e["eventType"] == "missed_pause"])

    def test_low_quality_audio_warns(self):
        job, _, _ = build_ayah(self.d, noise=0.05)
        rec = av.review_ayah(job)
        self.assertTrue(any("dynamic range" in w for w in rec["warnings"]))

    def test_missing_audio_is_insufficient(self):
        job, _, _ = build_ayah(self.d)
        job["audioPath"] = str(self.d / "missing.mp3")
        rec = av.review_ayah(job)
        self.assertEqual(rec["status"], INSUFFICIENT)
        self.assertIn("audio", rec["error"])

    def test_reference_mismatch_duration_warns(self):
        job, _, _ = build_ayah(self.d)
        v2 = json.loads(Path(job["v2Path"]).read_text(encoding="utf-8"))
        v2["durationMs"] += 5000  # a different recording / version
        Path(job["v2Path"]).write_text(json.dumps(v2), encoding="utf-8")
        rec = av.review_ayah(job)
        self.assertTrue(any("differs from audio" in w for w in rec["warnings"]))

    def test_ambiguous_continuous_boundary_not_auto_verified(self):
        f = aa.compute_features(tone(2000))  # one steady vowel: no seam anywhere
        ev = av.review_word_start(f, [], 2, {"draft": 1000, "v2": 1010, "v1": 1020},
                                  repeated=False, total_ms=2000)
        self.assertEqual(ev["context"], "continuous")
        self.assertEqual(ev["status"], PROVISIONAL)  # agree, but no acoustic seam
        ev = av.review_word_start(f, [], 2, {"draft": 600, "v2": 1000, "v1": 1500},
                                  repeated=False, total_ms=2000)
        self.assertEqual(ev["status"], FLAGGED)

    def test_resume_skips_done(self):
        job, _, _ = build_ayah(self.d)
        out = self.d / "run"
        s1 = av.run([job], out, workers=1, log=lambda *_: None)
        s2 = av.run([job], out, workers=1, log=lambda *_: None)
        self.assertEqual((s1["ran"], s2["skipped"], s2["ran"]), (1, 1, 0))
        job["inputsHash"] = "changed"
        s3 = av.run([job], out, workers=1, log=lambda *_: None)
        self.assertEqual(s3["ran"], 1)


class ProvenanceTest(unittest.TestCase):
    def _rec(self, **kw):
        r = {"schema": SCHEMA, "reviewKind": "automated", "countsTowardHumanGate": False,
             "status": PROVISIONAL, "events": []}
        r.update(kw)
        return r

    def test_never_human_verified(self):
        check_record(self._rec())
        for bad in (self._rec(status=HUMAN_VERIFIED), self._rec(status="verified"),
                    self._rec(labeller="bot"), self._rec(verifiedAt="2026"),
                    self._rec(countsTowardHumanGate=True), self._rec(reviewKind="human"),
                    self._rec(events=[{"eventType": "word_start", "status": HUMAN_VERIFIED}])):
            with self.assertRaises(ProvenanceError):
                check_record(bad)

    def test_auto_review_dir_is_outside_hand_labels(self):
        self.assertNotIn(hand_labels.HAND_DIR, AUTO_REVIEW_DIR.parents)
        self.assertNotEqual(AUTO_REVIEW_DIR, hand_labels.HAND_DIR)

    def test_auto_records_do_not_count_in_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "hand"
            (root / "ar.x").mkdir(parents=True)
            draft = {"reciterId": "ar.x", "surah": 1, "ayah": 1, "status": "draft",
                     "labeller": "", "words": [{"index": 1, "startMs": 0, "endMs": 10}]}
            (root / "ar.x" / "1_1.json").write_text(json.dumps(draft), encoding="utf-8")
            # An automated record, even if someone copies it into the folder,
            # has no "verified" status and is not loaded as a label.
            auto = self._rec(status=AUTO_VERIFIED, words=[])
            (root / "ar.x" / "1_2.json").write_text(json.dumps(auto), encoding="utf-8")
            self.assertEqual(hand_labels.load_labels(root), [])
            self.assertEqual(release_gate.main(["--candidate", d, "--hand", str(root)]), 1)

    def test_roll_up(self):
        self.assertEqual(roll_up([]), INSUFFICIENT)
        self.assertEqual(roll_up([AUTO_VERIFIED, AUTO_VERIFIED]), AUTO_VERIFIED)
        self.assertEqual(roll_up([AUTO_VERIFIED, PROVISIONAL]), PROVISIONAL)
        self.assertEqual(roll_up([AUTO_VERIFIED, FLAGGED]), FLAGGED)

    def test_release_gate_thresholds_unchanged(self):
        self.assertEqual(release_gate.MAX_START100_DROP, 1.0)
        self.assertEqual(release_gate.MIN_MADD_TYPE_ACCURACY, 90.0)
        self.assertEqual(release_gate.MIN_MADD_HARAKAT_WITHIN1, 75.0)


class TextRuleTest(unittest.TestCase):
    def test_types(self):
        cases = [
            ("جَآءَ", 1, None, False, "muttasil"),
            ("قَالُوٓاْ", 3, "إِنَّا", False, "munfasil"),
            ("يَٰٓأَيُّهَا", 0, None, False, "munfasil"),  # vocative joined in writing
            ("ءَامَنُوٓاْ", 1, None, False, "badal"),
            ("ٱلضَّآلِّينَ", 3, None, False, "lazim"),
            ("فِيهِۛ", 1, "هُدٗى", True, "arid"),
            ("حِفۡظُهُمَاۚ", 5, None, True, "tabii"),
            ("رَشَدٗا", 2, None, True, "iwad"),
            ("بِإِذۡنِهِۦۚ", 4, "يَعۡلَمُ", True, "none"),
        ]
        for w, c, nxt, stop, exp in cases:
            self.assertEqual(expected_type(w, c, nxt, at_stop=stop), exp, w)

    def test_check_type_compatibility(self):
        self.assertEqual(check_type("arid", "رَشَدٗا", 2, None, at_stop=True)[0], "agree")
        self.assertEqual(check_type("tabii", "فِيهِۛ", 1, "هُدٗى", at_stop=True)[0], "disagree")

    def test_cross_word_assimilation(self):
        self.assertEqual(cross_word_assimilation("كَصَيِّبٖ", "مِّنَ"), "idgham")
        self.assertEqual(cross_word_assimilation("ظُلُمَٰتٞ", "وَرَعۡدٞ"), "idgham")
        self.assertEqual(cross_word_assimilation("مِنۢ", "بَعۡدِ"), "iqlab")
        self.assertIsNone(cross_word_assimilation("خَلَقَ", "سَبۡعَ"))
        self.assertIsNone(cross_word_assimilation("عَذَابٌ", "عَظِيمٞ"))


if __name__ == "__main__":
    unittest.main()

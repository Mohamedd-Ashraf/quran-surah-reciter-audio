"""E7: ghunnah / qalqala references and their JSON (backward compatible)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.phoneme_engine import AyahOut, TajweedOut, WordOut  # noqa: E402
from align.v2_schema import to_v2_json  # noqa: E402
from text.load_quran import ayah_entry  # noqa: E402
from text.phonetize import phonetize_ayah  # noqa: E402
from text.tokenize import api_words_from_text  # noqa: E402
from validate.validate_v2 import validate_v2  # noqa: E402


def ref(s, a):
    words = api_words_from_text(ayah_entry(s, a)["aya_text"])
    return words, phonetize_ayah(s, a, words)


class TajweedRefTest(unittest.TestCase):
    def test_ghunnah_and_qalqala_positions(self):
        words, r = ref(113, 4)
        got = [(t.kind, t.word, t.cluster_index) for t in r.tajweed]
        # وَمِن (ikhfa' before ش), ٱلنَّفَّٰثَٰتِ (noon mushaddad), ٱلۡعُقَدِ (qalqala on د).
        self.assertEqual(got, [("ghunnah", 1, 2), ("ghunnah", 3, 2), ("qalqalah", 5, 4)])

    def test_qalqala_at_waqf(self):
        _, r = ref(112, 1)
        self.assertEqual([(t.kind, t.word, t.cluster_index) for t in r.tajweed],
                         [("qalqalah", 4, 2)])

    def test_plain_shadda_is_not_ghunnah(self):
        # صصَ (saad mushaddad) and لل in ٱللَّهُ have no ghunnah.
        _, r = ref(112, 2)
        self.assertNotIn("ghunnah", [t.kind for t in r.tajweed])


class TajweedJsonTest(unittest.TestCase):
    def out(self, taj):
        return AyahOut(
            duration_ms=2000,
            words=[WordOut(1, "a", 0, 1000, 0, 900, 0.9), WordOut(2, "b", 1000, 2000, 1000, 1900, 0.9)],
            pauses=[], madds=[], haraka_ms=120.0, voice_onset_ms=0, voice_release_ms=1900,
            tajweed=taj,
        )

    def test_tajweed_is_per_word_and_valid(self):
        d = to_v2_json(reciter_id="x", surah=1, ayah=1, audio_file="f", out=self.out([
            TajweedOut(2, 1, "ghunnah", 1100, 1400, "ok", 0.6, duration_harakat=2.5,
                       probability=0.98, subtype="ikhfa"),
            TajweedOut(2, 3, "qalqalah", 1700, 1800, "missing", 0.7, probability=0.1),
        ]))
        self.assertNotIn("tajweed", d["words"][0])
        t = d["words"][1]["tajweed"]
        self.assertEqual(t[0]["subtype"], "ikhfa")
        self.assertEqual(t[1]["verdict"], "missing")
        self.assertTrue(validate_v2(d).ok)

    def test_absent_tajweed_keeps_old_shape(self):
        d = to_v2_json(reciter_id="x", surah=1, ayah=1, audio_file="f", out=self.out([]))
        self.assertTrue(all("tajweed" not in w for w in d["words"]))

    def test_bad_tajweed_verdict_is_rejected(self):
        d = to_v2_json(reciter_id="x", surah=1, ayah=1, audio_file="f", out=self.out([
            TajweedOut(1, 1, "ghunnah", 100, 200, "weird", 0.6)]))
        self.assertFalse(validate_v2(d).ok)


if __name__ == "__main__":
    unittest.main()

"""validate_v2: extraSpeech (E1) rules."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validate.validate_v2 import validate_v2  # noqa: E402


def doc(**extra):
    d = {
        "schemaVersion": 2, "reciterId": "x", "surah": 112, "ayah": 1,
        "durationMs": 8000,
        "words": [
            {"index": 1, "text": "a", "startMs": 4400, "endMs": 5000,
             "speechStartMs": 4400, "speechEndMs": 4950},
            {"index": 2, "text": "b", "startMs": 5000, "endMs": 6000,
             "speechStartMs": 5000, "speechEndMs": 5900},
        ],
    }
    d.update(extra)
    return d


class ValidateExtraSpeechTest(unittest.TestCase):
    def test_lead_before_word1_is_valid(self):
        r = validate_v2(doc(extraSpeech=[{"startMs": 600, "endMs": 3800, "where": "lead"}]))
        self.assertTrue(r.ok, r.errors)

    def test_word1_inside_lead_is_rejected(self):
        r = validate_v2(doc(extraSpeech=[{"startMs": 600, "endMs": 4700, "where": "lead"}]))
        self.assertIn("word1_inside_lead_extra", r.errors)

    def test_tail_after_last_word_is_valid(self):
        r = validate_v2(doc(extraSpeech=[{"startMs": 6200, "endMs": 7900, "where": "tail"}]))
        self.assertTrue(r.ok, r.errors)

    def test_tail_overlapping_last_word_is_rejected(self):
        r = validate_v2(doc(extraSpeech=[{"startMs": 5500, "endMs": 7900, "where": "tail"}]))
        self.assertIn("last_word_inside_tail_extra", r.errors)

    def test_bad_where_is_rejected(self):
        r = validate_v2(doc(extraSpeech=[{"startMs": 1, "endMs": 2, "where": "mid"}]))
        self.assertIn("bad_extra_speech", r.errors)


if __name__ == "__main__":
    unittest.main()

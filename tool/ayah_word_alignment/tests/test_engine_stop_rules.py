"""v2 engine: behaviour at the reciter's stops (found by the E3 automated review).

* a word never straddles a real silence (wasl-only sounds such as a tanween
  merged into the next word must not drag that word's start before the stop);
* a natural madd one consonant before a stop becomes 'arid (فِيهِۛ, ٱكۡتُبُوهُۚ);
* a word-final madd letter stays natural (حِفۡظُهُمَاۚ);
* the pronoun silah is dropped at a stop (بِإِذۡنِهِۦۚ).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from align.phoneme_engine import (  # noqa: E402
        _is_silah, _madd_at_stop, _split_straddled_silences,
    )
    from align.repeat_viterbi import Occurrence  # noqa: E402
    HAVE = True
except ImportError:  # torch missing in a light environment
    HAVE = False


def _rms(segments, ms=20):
    """RMS dB frames from (duration_ms, level_db) segments."""
    out = []
    for dur, db in segments:
        out += [db] * (dur // ms)
    return np.array(out, dtype=float), float(ms)


@unittest.skipUnless(HAVE, "torch not installed")
class StopRulesTest(unittest.TestCase):
    def test_madd_at_stop(self):
        self.assertEqual(_madd_at_stop(list("\u0647\u0650")), "arid")          # فِۦۦ|هِ
        self.assertEqual(_madd_at_stop(list("\u0647\u064F")), "arid")          # بُۥۥ|هُ
        self.assertEqual(_madd_at_stop([]), "keep")                           # هُمَاا|
        self.assertEqual(_madd_at_stop(list("\u0648\u064E\u062A\u064F")), "keep")  # اا|وَتُ
        self.assertEqual(_madd_at_stop(list("\u0645\u0650\u06E6\u06E6")), "arid")

    def test_silah(self):
        ph = "\u0628\u0650\u0621\u0650\u0630\u0646\u0650\u0647\u0650\u06E6\u06E6"  # بِءِذنِهِۦۦ
        self.assertTrue(_is_silah(ph, 9, "\u06E6"))
        ph2 = "\u0641\u0650\u06E6\u06E6\u0647\u0650"  # فِۦۦهِ
        self.assertFalse(_is_silah(ph2, 2, "\u06E6"))
        ph3 = "\u0647\u064F\u0645\u064E\u0627\u0627"  # هُمَاا (alif, not silah)
        self.assertFalse(_is_silah(ph3, 4, "\u0627"))

    def test_word_after_stop_starts_after_silence(self):
        # w9 speech 0-1000 ms, silence 1000-2000, w10 speech 2000-3000.
        # The decoder put w10's first (wasl-only) token at 900 ms.
        rms, ms = _rms([(1000, -20), (1000, -70), (1000, -20)])
        fms = 40.0
        occs = [Occurrence(word=8, tok_spans=[(0, 0, 5), (1, 5, 20)]),
                Occurrence(word=9, tok_spans=[(2, 22, 23), (3, 50, 55), (4, 55, 60),
                                              (5, 60, 74)])]
        tl = [[8, 0, 880], [9, 880, 3000]]
        n = _split_straddled_silences(tl, occs, fms, rms, ms, silence_db=-45)
        self.assertEqual(n, 1)
        self.assertEqual(tl[1][1], 2000)          # w10 starts after the silence
        self.assertEqual(tl[0][2], 1000)          # w9 keeps its tail up to the stop
        self.assertGreaterEqual(tl[1][1] - tl[0][2], 200)  # a pause now exists

    def test_word_before_stop_ends_at_silence(self):
        # w5 speech 0-1000, silence 1000-2000, w6 speech 2000-3000. The decoder
        # put w5's wasl-only final vowel at 2000-2400 (w6's real speech).
        rms, ms = _rms([(1000, -20), (1000, -70), (1000, -20)])
        fms = 40.0
        occs = [Occurrence(word=4, tok_spans=[(0, 0, 5), (1, 5, 10), (2, 10, 25),
                                              (3, 50, 60)]),
                Occurrence(word=5, tok_spans=[(4, 60, 74)])]
        tl = [[4, 0, 2400], [5, 2400, 3000]]
        _split_straddled_silences(tl, occs, fms, rms, ms, silence_db=-45)
        self.assertEqual(tl[0][2], 1000)
        self.assertEqual(tl[1][1], 2000)

    def test_quiet_consonant_inside_a_word_is_not_a_stop(self):
        # 105:5 مَّأۡكُولِۭ / 12:30 نَّفۡسِهِۦ: a 400 ms quiet hamza closure or
        # fricative with 3 tokens on each side must not split the word.
        rms, ms = _rms([(1000, -20), (400, -50), (1000, -20)])
        occs = [Occurrence(word=0, tok_spans=[(0, 0, 8), (1, 8, 16), (2, 16, 24),
                                              (3, 35, 43), (4, 43, 51), (5, 51, 59)])]
        tl = [[0, 0, 2400]]
        self.assertEqual(_split_straddled_silences(tl, occs, 40.0, rms, ms, -45), 0)
        self.assertEqual(tl, [[0, 0, 2400]])

    def test_no_waqf_needs_the_strict_level(self):
        # A stray token across a 28-dB-deep (not 32) quiet: split only at a waqf.
        def run(waqf):
            rms, ms = _rms([(1000, -20), (1000, -50), (1000, -20)])
            occs = [Occurrence(word=0, tok_spans=[(0, 0, 5), (1, 5, 20)]),
                    Occurrence(word=1, tok_spans=[(2, 22, 23), (3, 50, 55), (4, 55, 60),
                                                  (5, 60, 74)])]
            tl = [[0, 0, 880], [1, 880, 3000]]
            n = _split_straddled_silences(tl, occs, 40.0, rms, ms, -48 + 0.0 + 3,
                                          strict_db=-52, waqf_after=waqf)
            return n, tl
        self.assertEqual(run(set())[0], 0)
        n, tl = run({0})
        self.assertEqual(n, 1)
        self.assertEqual(tl[1][1], 2000)

    def test_short_dip_is_not_a_stop(self):
        rms, ms = _rms([(1000, -20), (120, -70), (1000, -20)])
        occs = [Occurrence(word=0, tok_spans=[(0, 0, 10), (1, 30, 50)])]
        tl = [[0, 0, 2120]]
        self.assertEqual(_split_straddled_silences(tl, occs, 40.0, rms, ms, -45), 0)
        self.assertEqual(tl, [[0, 0, 2120]])


if __name__ == "__main__":
    unittest.main()

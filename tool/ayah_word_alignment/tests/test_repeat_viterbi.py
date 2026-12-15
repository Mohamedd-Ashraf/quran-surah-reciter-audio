"""Repeat-tolerant CTC Viterbi: repeated words/phrases and silent gaps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.repeat_viterbi import viterbi_with_repeats  # noqa: E402

C = 6
TOKENS = [1, 2, 3, 4, 5]
# word 0 = tokens 1,2 ; word 1 = token 3 ; word 2 = tokens 4,5
RANGES = [(0, 2), (2, 3), (3, 5)]


def frames(seq, n=4):
    out = []
    for tok in seq:
        out += [tok] * n + [0] * 2
    return out


def log_probs(seq):
    lp = np.full((len(seq), C), np.log(0.01))
    for t, k in enumerate(seq):
        lp[t, k] = np.log(0.95)
    return lp


def run(seq):
    occ, jumps = viterbi_with_repeats(log_probs(seq), TOKENS, RANGES)
    return [(o.word, o.start, o.end) for o in occ], jumps


class RepeatViterbiTest(unittest.TestCase):
    def test_plain_reading_has_no_jumps(self):
        occ, jumps = run(frames([1, 2, 3, 4, 5]))
        self.assertEqual(jumps, 0)
        self.assertEqual([w for w, _, _ in occ], [0, 1, 2])

    def test_repeated_phrase_is_detected_in_order(self):
        # w0 w1 | w0 w1 w2 — reciter restarts from the first word.
        occ, jumps = run(frames([1, 2, 3, 1, 2, 3, 4, 5]))
        self.assertEqual(jumps, 1)
        self.assertEqual([w for w, _, _ in occ], [0, 1, 0, 1, 2])
        starts = [s for _, s, _ in occ]
        self.assertEqual(starts, sorted(starts))

    def test_same_word_said_twice(self):
        occ, _ = run(frames([1, 2, 3, 3, 4, 5]))
        words = [w for w, _, _ in occ]
        self.assertEqual(words[0], 0)
        self.assertEqual(words[-1], 2)
        self.assertEqual(set(words), {0, 1, 2})

    def test_silence_between_words_is_not_absorbed(self):
        seq = frames([1, 2, 3]) + [0] * 50 + frames([4, 5])
        occ, jumps = run(seq)
        self.assertEqual(jumps, 0)
        (_, _, end1), (_, start2, _) = occ[1], occ[2]
        # The 50 silent frames stay between word 1 and word 2.
        self.assertGreaterEqual(start2 - end1, 50)

    def test_every_word_is_reached(self):
        # Noisy emissions still yield all words once, in order.
        rng = np.random.default_rng(0)
        lp = log_probs(frames([1, 2, 3, 4, 5])) + rng.normal(0, 0.5, (30, C))
        occ, _ = viterbi_with_repeats(lp, TOKENS, RANGES)
        self.assertEqual(sorted({o.word for o in occ}), [0, 1, 2])
        self.assertEqual(occ[-1].word, 2)


if __name__ == "__main__":
    unittest.main()

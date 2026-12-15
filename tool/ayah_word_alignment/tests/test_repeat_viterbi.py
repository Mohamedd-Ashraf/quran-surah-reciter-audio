"""Repeat-tolerant CTC Viterbi: repeated words/phrases and silent gaps."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from align.repeat_viterbi import (  # noqa: E402
    DEFAULT_JUMP_PENALTY,
    viterbi_with_repeats,
)

C = 6
TOKENS = [1, 2, 3, 4, 5]
# word 0 = tokens 1,2 ; word 1 = token 3 ; word 2 = tokens 4,5
RANGES = [(0, 2), (2, 3), (3, 5)]


def frames(seq, n=4):
    out = []
    for tok in seq:
        out += [tok] * n + [0] * 2
    return out


FLOOR = 0.01


def log_probs(seq):
    lp = np.full((len(seq), C), np.log(FLOOR))
    for t, k in enumerate(seq):
        lp[t, k] = np.log(0.95)
    return lp


def run(seq, **kw):
    occ, jumps, _ = viterbi_with_repeats(log_probs(seq), TOKENS, RANGES, **kw)
    return [(o.word, o.start, o.end) for o in occ], jumps


def run_fill(seq, **kw):
    occ, jumps, extras = viterbi_with_repeats(
        log_probs(seq), TOKENS, RANGES, fillers=True, **kw
    )
    return [(o.word, o.start, o.end) for o in occ], jumps, extras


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
        occ, _, _ = viterbi_with_repeats(lp, TOKENS, RANGES)
        self.assertEqual(sorted({o.word for o in occ}), [0, 1, 2])
        self.assertEqual(occ[-1].word, 2)


# Tokens 6/7/8 = phonemes that are not in the ayah text (e.g. the basmala).
# Real CTC models put about -14 on a wrong class, hence the 1e-6 floor.
class FillerTest(unittest.TestCase):
    def setUp(self):
        global C, FLOOR
        self._saved = (C, FLOOR)
        C, FLOOR = 9, 1e-6

    def tearDown(self):
        global C, FLOOR
        C, FLOOR = self._saved

    def test_plain_reading_absorbs_nothing(self):
        occ, jumps, extras = run_fill(frames([1, 2, 3, 4, 5]))
        self.assertEqual(extras, [])
        self.assertEqual(jumps, 0)
        self.assertEqual([w for w, _, _ in occ], [0, 1, 2])
        self.assertEqual(occ[0][1], 0)

    def test_leading_silence_is_not_extra_speech(self):
        occ, _, extras = run_fill([0] * 30 + frames([1, 2, 3, 4, 5]))
        self.assertEqual(extras, [])
        self.assertEqual(occ[0][1], 30)

    def test_lead_basmala_is_absorbed_and_word1_starts_after_it(self):
        lead = frames([6, 7, 8, 6, 7, 8])  # 36 frames of unknown speech
        seq = lead + [0] * 10 + frames([1, 2, 3, 4, 5])
        occ, jumps, extras = run_fill(seq)
        self.assertEqual(jumps, 0)
        self.assertEqual([x.where for x in extras], ["lead"])
        self.assertEqual(extras[0].start, 0)
        self.assertLessEqual(extras[0].end, len(lead))
        self.assertEqual(occ[0][0], 0)
        self.assertEqual(occ[0][1], len(lead) + 10)  # first word = real onset
        self.assertGreaterEqual(occ[0][1], extras[0].end)

    def test_lead_that_sounds_like_word1_still_starts_at_real_word(self):
        # Basmala-like lead ending with the same phonemes as word 1
        # (e.g. 55:1 ar-rahman after "...ar-rahman ar-raheem").
        lead = frames([6, 7, 1, 2, 8])
        seq = lead + [0] * 10 + frames([1, 2, 3, 4, 5])
        occ, _, extras = run_fill(seq)
        self.assertEqual([x.where for x in extras], ["lead"])
        self.assertEqual(occ[0][1], len(lead) + 10)
        self.assertEqual(occ[-1][0], 2)

    def test_tail_takbir_is_absorbed(self):
        body = frames([1, 2, 3, 4, 5])
        seq = body + [0] * 10 + frames([6, 7, 8, 6, 7, 8])
        occ, _, extras = run_fill(seq)
        self.assertEqual([x.where for x in extras], ["tail"])
        self.assertGreaterEqual(extras[0].start, len(body))
        self.assertLessEqual(occ[-1][2], extras[0].start)
        self.assertEqual(occ[-1][0], 2)

    def test_short_noise_is_not_reported(self):
        occ, _, extras = run_fill([6, 6] + [0] * 6 + frames([1, 2, 3, 4, 5]))
        self.assertEqual(extras, [])
        self.assertEqual(occ[0][0], 0)


class JumpPenaltyTuningTest(unittest.TestCase):
    """E2: the default penalty must keep the margins measured on real audio
    (see DEFAULT_JUMP_PENALTY). Phonemes span ~10 frames (400 ms) here, like
    real recitation."""

    def setUp(self):
        global C, FLOOR
        self._saved = (C, FLOOR)
        C, FLOOR = 9, 1e-6

    def tearDown(self):
        global C, FLOOR
        C, FLOOR = self._saved

    def test_chosen_value(self):
        self.assertEqual(DEFAULT_JUMP_PENALTY, -25.0)

    def test_teacher_style_whole_phrase_reread_is_caught(self):
        seq = frames([1, 2, 3, 4, 5], n=10) + [0] * 20 + frames([1, 2, 3, 4, 5], n=10)
        occ, jumps, extras = run_fill(seq)
        self.assertEqual(jumps, 1)
        self.assertEqual([w for w, _, _ in occ], [0, 1, 2, 0, 1, 2])
        self.assertEqual(extras, [])

    def test_mid_ayah_single_word_repeat_is_caught(self):
        occ, jumps, _ = run_fill(frames([1, 2, 3, 3, 4, 5], n=10))
        self.assertEqual(jumps, 1)
        self.assertEqual([w for w, _, _ in occ], [0, 1, 1, 2])

    def test_reread_of_previous_ayah_is_lead_extra_not_repeats(self):
        # Other phonemes with a few shared ones (like 1:4 after 1:2-1:3).
        lead = frames([6, 1, 7, 3, 8, 1, 6, 3, 7, 8], n=10)
        occ, jumps, extras = run_fill(lead + [0] * 10 + frames([1, 2, 3, 4, 5], n=10))
        self.assertEqual(jumps, 0)
        self.assertEqual([x.where for x in extras], ["lead"])
        self.assertEqual(occ[0][1], len(lead) + 10)

    def test_plain_reading_never_jumps_even_with_noise(self):
        rng = np.random.default_rng(1)
        seq = frames([1, 2, 3, 4, 5], n=10)
        lp = log_probs(seq) + rng.normal(0, 1.0, (len(seq), C))
        occ, jumps, _ = viterbi_with_repeats(lp, TOKENS, RANGES, fillers=True)
        self.assertEqual(jumps, 0)
        self.assertEqual([o.word for o in occ], [0, 1, 2])


if __name__ == "__main__":
    unittest.main()

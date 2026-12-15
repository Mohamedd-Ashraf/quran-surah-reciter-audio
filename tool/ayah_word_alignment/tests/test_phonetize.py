"""Phonetic reference + madd type tests (needs quran-transcript)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    import quran_transcript  # noqa: F401

    HAVE_QT = True
except ImportError:  # pragma: no cover
    HAVE_QT = False

from text.load_quran import ayah_entry  # noqa: E402
from text.tokenize import api_words_from_text  # noqa: E402


def _ref(surah: int, ayah: int):
    from text.phonetize import phonetize_ayah

    words = api_words_from_text(ayah_entry(surah, ayah)["aya_text"])
    ref = phonetize_ayah(surah, ayah, words)
    assert ref is not None
    return words, ref


def _types(ref, words):
    return [(words[m.word - 1], m.type) for m in ref.madds]


@unittest.skipUnless(HAVE_QT, "quran-transcript not installed")
class PhonetizeTest(unittest.TestCase):
    def test_word_spans_cover_every_word(self):
        words, ref = _ref(2, 255)
        self.assertEqual(len(ref.word_spans), len(words))
        prev = 0
        for s, e in ref.word_spans:
            self.assertGreaterEqual(s, prev)
            self.assertGreater(e, s)
            prev = s

    def test_munfasil_la_ilaha(self):
        words, ref = _ref(2, 255)
        la = [m for m in ref.madds if m.word == 2]
        self.assertEqual([m.type for m in la], ["munfasil"])
        self.assertEqual(la[0].allowed, (2, 3, 4, 5))

    def test_dalleen_lazim_and_arid(self):
        words, ref = _ref(1, 7)
        last = len(words)
        kinds = sorted(m.type for m in ref.madds if m.word == last)
        self.assertEqual(kinds, ["arid", "lazim"])
        lazim = next(m for m in ref.madds if m.type == "lazim")
        self.assertEqual(lazim.cluster_index, 3)  # آ in ٱلضَّآلِّينَ

    def test_haqqah_lazim(self):
        _, ref = _ref(69, 1)
        self.assertIn("lazim", [m.type for m in ref.madds])

    def test_huroof_muqattaa_lazim(self):
        _, ref = _ref(2, 1)
        self.assertEqual([m.type for m in ref.madds].count("lazim"), 2)

    def test_muttasil(self):
        _, ref = _ref(2, 19)
        # word 4 = ٱلسَّمَآءِ
        self.assertIn((4, "muttasil"), [(m.word, m.type) for m in ref.madds])

    def test_badal(self):
        _, ref = _ref(2, 9)
        # word 4 = ءَامَنُواْ
        self.assertIn((4, "badal"), [(m.word, m.type) for m in ref.madds])

    def test_lin_at_waqf(self):
        words, ref = _ref(106, 1)
        last = ref.madds[-1]
        self.assertEqual((last.word, last.type), (len(words), "lin"))

    def test_fused_words_merge(self):
        for key in [(15, 7), (27, 20), (36, 22)]:
            words, ref = _ref(*key)
            self.assertEqual(len(ref.word_spans), len(words))

    def test_dagger_alif_maps_to_host_letter(self):
        _, ref = _ref(1, 1)
        rahman = [m for m in ref.madds if m.word == 3]  # ٱلرَّحۡمَٰنِ
        self.assertEqual(rahman[0].cluster_index, 4)  # مَٰ


if __name__ == "__main__":
    unittest.main()

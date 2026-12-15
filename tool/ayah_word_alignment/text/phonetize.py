"""Tajweed-aware phonetic reference per ayah (quran-transcript, MIT).

``quran_phonetizer`` turns Uthmani text into the Quran Phonetic Script where a
madd is written as its madd symbol repeated once per haraka, with tajweed
context already applied (waqf at ayah end, cross-word munfasil, sila, lazim
harfi, 'iwad...).

Type detection trick: we phonetize with **sentinel lengths** that are unique per
madd type (munfasil=3, muttasil=5, 'arid=4, lazim=6, natural=2), so the run
length identifies the type without re-implementing tajweed rules. Real allowed
lengths are attached afterwards from :data:`ALLOWED_HARAKAT`.

Word indexes are mapped to the pipeline's canonical words
(``text.tokenize.api_words_from_text``); three ayahs split one of our words in
two (لوما / ما لي / ومالي) and are merged by base-letter skeleton.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

from timing.clusters import clusterize

# Phonetic-script symbols (quran-transcript alphabet).
ALIF = "ا"  # ا  half-madd alif
YAA_MADD = "ۦ"  # ۦ  half-madd yaa
WAW_MADD = "ۥ"  # ۥ  half-madd waw
HAMZA = "ء"  # ء
YAA = "ي"
WAW = "و"
FATHA = "َ"
MADD_SYMBOLS = frozenset({ALIF, YAA_MADD, WAW_MADD})
# E7 tajweed qualities.
NOON_MOKHFAH = "\u06ba"  # ں  ikhfa' / iqlab noon (nasalised)
MEEM_MOKHFAH = "\u06fe"  # ۾  ikhfa' shafawi meem
NOON = "\u0646"
MEEM = "\u0645"
QALQALA = "\u0687"  # ڇ  qalqala release after a sakin qalqala letter
GHUNNAH_HARAKAT = 2

# Sentinel lengths → unique per type (see module doc).
SENTINEL = {
    "madd_monfasel_len": 3,
    "madd_mottasel_len": 5,
    "madd_mottasel_waqf": 5,
    "madd_aared_len": 4,
    "madd_alleen_len": 4,
    "madd_yaa_alayn_alharfy": 6,
}

# Hafs 'an 'Asim (Shatibiyya) permitted lengths in harakat.
ALLOWED_HARAKAT: dict[str, tuple[int, ...]] = {
    "tabii": (2,),
    "badal": (2,),
    "munfasil": (2, 3, 4, 5),
    "muttasil": (4, 5, 6),
    "arid": (2, 4, 6),
    "lin": (2, 4, 6),
    "lazim": (6,),
}

_TYPE_BY_LEN = {2: "tabii", 3: "munfasil", 4: "arid", 5: "muttasil", 6: "lazim"}


@dataclass
class MaddRef:
    word: int  # 1-based, pipeline word index
    cluster_index: int  # 0-based grapheme cluster in the pipeline word text
    type: str
    allowed: tuple[int, ...]
    symbol: str
    ph_start: int  # slice into PhoneticAyah.phonemes (start of the madd run)
    ph_end: int


@dataclass
class TajweedRef:
    """E7: a ghunnah (nasal held ~2 harakat) or a qalqala release."""

    word: int  # 1-based, pipeline word index
    cluster_index: int
    kind: str  # "ghunnah" | "qalqalah"
    symbol: str
    ph_start: int
    ph_end: int


@dataclass
class PhoneticAyah:
    surah: int
    ayah: int
    phonemes: str
    word_spans: list[tuple[int, int]]  # per pipeline word: phoneme slice
    madds: list[MaddRef] = field(default_factory=list)
    tajweed: list[TajweedRef] = field(default_factory=list)


def _moshaf():
    from quran_transcript import MoshafAttributes

    return MoshafAttributes(rewaya="hafs", **SENTINEL)


@lru_cache(maxsize=1)
def _cached_moshaf():
    return _moshaf()


def _base_skeleton(word: str) -> list[int]:
    """Indexes of base-letter clusters (tatweel/marks excluded)."""
    return [c.index for c in clusterize(word) if c.kind == "base"]


_SKELETON_FOLD = str.maketrans(
    {"ى": "ي", "ٱ": "ا", "أ": "ا", "إ": "ا", "آ": "ا", "ة": "ه"}
)


def _skeleton_text(word: str) -> str:
    raw = "".join(c.base for c in clusterize(word) if c.kind == "base")
    return raw.translate(_SKELETON_FOLD)


def map_words(ours: list[str], theirs: list[str]) -> list[int] | None:
    """For each *their* word, the 0-based index of our word it belongs to."""
    if len(ours) == len(theirs):
        return list(range(len(ours)))
    out: list[int] = []
    j = 0
    for i, w in enumerate(ours):
        target = _skeleton_text(w)
        acc = ""
        start = j
        while j < len(theirs):
            acc += _skeleton_text(theirs[j])
            out.append(i)
            j += 1
            if acc == target:
                break
            if len(acc) >= len(target):
                return None
        if acc != target or j == start:
            return None
    return out if j == len(theirs) else None


def _char_cluster_index(word: str, char_offset: int) -> int:
    """Cluster index (0-based) containing ``word[char_offset]``."""
    best = 0
    for c in clusterize(word):
        if c.start <= char_offset:
            best = c.index
        else:
            break
    return best


def _map_cluster(their_word: str, their_cluster: int, our_word: str) -> int:
    """Map a cluster of their spelling onto ours via the base-letter skeleton."""
    t_clusters = clusterize(their_word)
    # A dagger alif written on tatweel (ـٰ) belongs to the previous base letter.
    while (
        0 < their_cluster < len(t_clusters)
        and t_clusters[their_cluster].kind != "base"
    ):
        their_cluster -= 1
    t_bases = _base_skeleton(their_word)
    o_bases = _base_skeleton(our_word)
    if their_cluster in t_bases:
        k = t_bases.index(their_cluster)
    else:
        k = 0
    if not o_bases:
        return 0
    return o_bases[min(k, len(o_bases) - 1)]


def phonetize_ayah(surah: int, ayah: int, our_words: list[str]) -> PhoneticAyah | None:
    """Phonetic reference + madd events mapped onto ``our_words``."""
    from quran_transcript import Aya, quran_phonetizer

    uth = Aya(surah, ayah).get().uthmani
    out = quran_phonetizer(uth, _cached_moshaf(), sura_idx=surah)
    phon = out.phonemes
    theirs = uth.split(" ")
    wmap = map_words(our_words, theirs)
    if wmap is None:
        return None

    # Per their-word char ranges in `uth` and phoneme spans.
    n_ours = len(our_words)
    spans: list[list[int]] = [[10**9, -1] for _ in range(n_ours)]
    char_word: list[int] = []  # their word index per uth char (-1 = space)
    char_off: list[int] = []  # char offset within their word
    tw, off = 0, 0
    for ch in uth:
        if ch == " ":
            char_word.append(-1)
            char_off.append(-1)
            tw += 1
            off = 0
            continue
        char_word.append(tw)
        char_off.append(off)
        off += 1

    ph_owner: list[int] = [-1] * len(phon)  # their-word index per phoneme
    for ci, mp in enumerate(out.mappings):
        t = char_word[ci]
        a, b = mp.pos
        if t < 0 or mp.deleted or b <= a:
            continue
        ow = wmap[t]
        spans[ow][0] = min(spans[ow][0], a)
        spans[ow][1] = max(spans[ow][1], b)
        for p in range(a, b):
            ph_owner[p] = t

    word_spans: list[tuple[int, int]] = []
    prev_end = 0
    for s, e in spans:
        if e < 0:  # word fully assimilated: zero-width at previous end
            word_spans.append((prev_end, prev_end))
            continue
        word_spans.append((s, e))
        prev_end = e

    madds = _find_madds(phon, ph_owner, out.mappings, char_word, char_off,
                        theirs, our_words, wmap, last_word=len(theirs) - 1)
    tajweed = _find_tajweed(phon, ph_owner, out.mappings, char_off, theirs,
                            our_words, wmap)
    return PhoneticAyah(surah, ayah, phon, word_spans, madds, tajweed)


def _find_tajweed(phon, ph_owner, mappings, char_off, theirs, ours,
                  wmap) -> list[TajweedRef]:
    """Ghunnah runs and qalqala releases in the phonetic script.

    * ghunnah: a run of ں / ۾ (ikhfa', iqlab, ikhfa' shafawi), or a run of 3+
      ن / م (mushaddad, idgham with ghunnah): a plain shadda is only 2.
    * qalqalah: the ڇ release phoneme, attributed to the letter before it.
    """
    ph_char = [-1] * len(phon)
    for ci, mp in enumerate(mappings):
        a, b = mp.pos
        for p in range(a, b):
            ph_char[p] = ci
    found: list[TajweedRef] = []

    def add(kind: str, i: int, j: int, anchor: int) -> None:
        if ph_owner[anchor] < 0 or ph_char[anchor] < 0:
            return
        t = ph_owner[anchor]
        ow = wmap[t]
        their_cl = _char_cluster_index(theirs[t], char_off[ph_char[anchor]])
        found.append(TajweedRef(
            word=ow + 1, cluster_index=_map_cluster(theirs[t], their_cl, ours[ow]),
            kind=kind, symbol=phon[i], ph_start=i, ph_end=j,
        ))

    i, n = 0, len(phon)
    while i < n:
        ch = phon[i]
        j = i
        while j < n and phon[j] == ch:
            j += 1
        if ch in (NOON_MOKHFAH, MEEM_MOKHFAH) or (ch in (NOON, MEEM) and j - i >= 3):
            add("ghunnah", i, j, i)
        elif ch == QALQALA:
            k = i - 1
            while k >= 0 and phon[k] == " ":
                k -= 1
            add("qalqalah", i, j, k if k >= 0 else i)
        i = j
    return found


def _find_madds(phon, ph_owner, mappings, char_word, char_off, theirs,
                ours, wmap, *, last_word: int) -> list[MaddRef]:
    # phoneme index -> uth char index that produced it
    ph_char = [-1] * len(phon)
    for ci, mp in enumerate(mappings):
        a, b = mp.pos
        for p in range(a, b):
            ph_char[p] = ci

    found: list[MaddRef] = []
    i = 0
    n = len(phon)
    while i < n:
        ch = phon[i]
        j = i
        while j < n and phon[j] == ch:
            j += 1
        run = j - i
        madd_type: str | None = None
        if ch in MADD_SYMBOLS and run >= 2:
            madd_type = _TYPE_BY_LEN.get(run)
            if madd_type == "tabii" and _preceded_by_hamza(phon, i):
                madd_type = "badal"
        elif ch in (YAA, WAW) and run >= 3 and j >= n - 2:
            # Lin at waqf: fatha + sakin waw/yaa stretched before final letter.
            if i > 0 and phon[i - 1] == FATHA and ph_owner[i] == last_word:
                madd_type = "lin"
        if madd_type and ph_owner[i] >= 0 and ph_char[i] >= 0:
            t = ph_owner[i]
            ow = wmap[t]
            ci = ph_char[i]
            their_cl = _char_cluster_index(theirs[t], char_off[ci])
            found.append(
                MaddRef(
                    word=ow + 1,
                    cluster_index=_map_cluster(theirs[t], their_cl, ours[ow]),
                    type=madd_type,
                    allowed=ALLOWED_HARAKAT[madd_type],
                    symbol=ch,
                    ph_start=i,
                    ph_end=j,
                )
            )
        i = j
    return found


def _preceded_by_hamza(phon: str, i: int) -> bool:
    k = i - 1
    while k >= 0 and phon[k] in (FATHA, "ُ", "ِ"):
        k -= 1
    return k >= 0 and phon[k] == HAMZA

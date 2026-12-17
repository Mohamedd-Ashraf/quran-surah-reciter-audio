"""Independent madd-type check from the Uthmani (Hafs) orthography alone.

The v2 engine gets each madd's type from ``quran-transcript``'s phonetiser (it
reads how long the madd symbol is repeated). This module re-derives the type
from the printed mushaf marks with a few textbook Hafs rules, so the two can be
compared. It is deliberately small and conservative: when the spelling does not
settle the question it answers ``None`` (undetermined) instead of guessing.

Rules (Hafs 'an 'Asim, as written in the Madina mushaf):
  * maddah sign (U+0653) on the madd letter
      - next letter in the same word is a hamza     -> muttasil
      - next letter carries shadda or sukun          -> lazim (kalimi)
      - last letter of the word, next word starts
        with a hamza (not hamzat al-wasl)            -> munfasil
  * maddah on a base letter that is not a madd letter -> lazim (harfi,
    the disjoined letters such as الٓمٓ)
  * no maddah
      - preceded by a hamza                          -> badal
      - waw/ya with sukun after fatha, one letter
        before a stop                                -> lin
      - long vowel one letter before a stop          -> arid
      - otherwise                                    -> tabii
A *stop* is the end of the ayah or a pause the reciter actually made.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from timing.clusters import clusterize  # noqa: E402

MADDAH = "ٓ"
SHADDA = "ّ"
SUKUNS = {"ْ", "ۡ"}
FATHA = "َ"
DAGGER = "ٰ"
SMALL_WAW = "ۥ"
SMALL_YA = "ۦ"
HAMZA_BASES = {"ء", "أ", "إ", "ؤ", "ئ", "آ"}
HAMZA_MARKS = {"ٔ", "ٕ"}
MADD_LETTERS = {"ا", "و", "ي", "ى"}
ALIF_WASLA = "ٱ"
# Letters whose names are read with a 6-count madd when written with maddah
# (نقص عسلكم) or 2 counts (حي طهر); either way the maddah marks lazim harfi.
MUQATTAAT = set("نقصعسلكمحيطهر")


def _clusters(word: str):
    return [c for c in clusterize(word) if c.kind == "base"]


def _marks(c) -> str:
    return c.marks or ""


def _is_hamza(c) -> bool:
    return c.base in HAMZA_BASES or any(m in _marks(c) for m in HAMZA_MARKS)


def _starts_with_hamza(word: str) -> bool:
    cl = _clusters(word)
    if not cl:
        return False
    first = cl[0]
    if first.base == ALIF_WASLA:
        return False
    return _is_hamza(first)


def _cluster_by_index(word: str, index: int):
    for c in clusterize(word):
        if c.index == index:
            return c
    return None


SILENT_ALIF_MARKS = {"\u06DF", "\u0652"}  # small high rounded zero / sukun-shaped zero
TANWEEN_FATH = {"\u064B", "\u08F0", "\u0657"}  # fathatan; open fathatan (U+08F0, and U+0657 in this text)
HAMZA_SILAH_MARKS = {SMALL_WAW, SMALL_YA}


def _silent_alif(c) -> bool:
    return c.base == "\u0627" and not (set(_marks(c)) - SILENT_ALIF_MARKS)


def expected_type(word: str, cluster_index: int, next_word: str | None, *,
                  at_stop: bool) -> str | None:
    """Madd type implied by the spelling, or None when undetermined.

    Also returns ``"iwad"`` (alif replacing tanween fath at a stop, 2 counts)
    and ``"none"`` (a silah madd that disappears at a stop)."""
    allc = clusterize(word)
    base = [c for c in allc if c.kind == "base"]
    cur = _cluster_by_index(word, cluster_index)
    if cur is None or cur.kind != "base":
        return None
    pos = base.index(cur)
    marks = _marks(cur)
    # Pronounced letters after the madd (a silent alif is skipped).
    rest = [c for c in base[pos + 1:] if not _silent_alif(c)]
    after = base[pos + 1:]
    nxt = rest[0] if rest else None
    word_final = not rest
    has_maddah = MADDAH in marks or "\u06E4" in marks
    small_madd = any(m in marks for m in (DAGGER, SMALL_WAW, SMALL_YA))
    # The letter that carries the vowel being lengthened: the cluster itself
    # for small (dagger) letters, the cluster before for full madd letters.
    i_all = allc.index(cur)
    if small_madd:
        carrier = cur
    else:
        carrier = next((c for c in reversed(allc[:i_all]) if c.kind in ("base", "tatweel")),
                       None)

    if at_stop and word_final and any(m in marks for m in HAMZA_SILAH_MARKS) \
            and cur.base == "\u0647":
        return "none"  # silah of the pronoun ha is dropped at a stop
    if at_stop and word_final and cur.base == "\u0627" and pos > 0 \
            and TANWEEN_FATH & set(_marks(base[pos - 1])):
        return "iwad"
    # The engine anchors the 'iwad madd on the letter that carries the tanween.
    if at_stop and TANWEEN_FATH & set(marks) and len(after) == 1 \
            and after[0].base in ("\u0627", "\u0649"):
        return "iwad"
    if cur.base == "\u0622":  # precomposed alif-maddah
        if pos == 0:
            return "badal"
        has_maddah = True
    if has_maddah:
        if cur.base == "\u0623":
            return "badal"  # أٓ: hamza followed by alif
        if nxt is not None and _is_hamza(nxt):
            # يَٰٓأَيُّهَا / هَٰٓأَنتُمۡ: the particle is joined in writing only.
            if pos == 0 and small_madd and cur.base in {"\u064A", "\u0647"}:
                return "munfasil"
            return "muttasil"
        if nxt is not None and (SHADDA in _marks(nxt) or SUKUNS & set(_marks(nxt))):
            return "lazim"
        if not (cur.base in MADD_LETTERS or small_madd) and cur.base in MUQATTAAT:
            return "lazim"
        if word_final and next_word and _starts_with_hamza(next_word):
            return "munfasil"
        return None
    if carrier is not None and _is_hamza(carrier) and not (SUKUNS & set(_marks(carrier))):
        return "badal"
    if cur.base == "\u0622":
        return "badal"
    if at_stop and len(rest) == 1:
        if (cur.base in {"\u0648", "\u064A"} and SUKUNS & set(marks)
                and carrier is not None and FATHA in _marks(carrier)):
            return "lin"
        return "arid"
    return "tabii"


# Types the engine may legitimately assign when the text rule says X.
COMPATIBLE = {
    "tabii": {"tabii"},
    "iwad": {"tabii", "arid"},  # 2 counts either way; no separate engine type
    "badal": {"badal", "arid"},  # badal one letter before a stop reads as arid
    "arid": {"arid", "lin"},
    "lin": {"lin", "arid"},
    "munfasil": {"munfasil"},
    "muttasil": {"muttasil"},
    "lazim": {"lazim"},
}


def check_type(engine_type: str, word: str, cluster_index: int, next_word: str | None, *,
               at_stop: bool) -> tuple[str, str | None]:
    """('agree' | 'disagree' | 'undetermined', expected type)."""
    exp = expected_type(word, cluster_index, next_word, at_stop=at_stop)
    if exp is None:
        return "undetermined", None
    if engine_type in COMPATIBLE.get(exp, {exp}):
        return "agree", exp
    return "disagree", exp


TANWEENS = {"\u064B", "\u064C", "\u064D", "\u08F0", "\u08F1", "\u08F2",
            "\u0657", "\u065E", "\u0656"}
SMALL_MEEM = {"\u06E2", "\u06ED"}  # iqlab marks


def cross_word_assimilation(prev_word: str | None, word: str) -> str | None:
    """'idgham' / 'iqlab' when the end of ``prev_word`` merges into the first
    letter of ``word`` in connected reading, else None. At such a boundary
    the merged sound belongs to both words: where the next word "starts" is a
    convention (v2: at the merged sound; quran.com: usually after it)."""
    if not prev_word:
        return None
    pb = _clusters(prev_word)
    cb = _clusters(word)
    if not pb or not cb:
        return None
    last = pb[-1]
    # Skip a final silent alif (tanween fath written on the letter before it).
    if last.base == "\u0627" and len(pb) > 1 and not (set(_marks(last)) - SILENT_ALIF_MARKS):
        last = pb[-2]
    if last.base == "\u0649" and len(pb) > 1:  # tanween on the letter before alif maqsura
        last = pb[-2] if TANWEENS & set(_marks(pb[-2])) else last
    nunation = bool(TANWEENS & set(_marks(last))) or (
        last.base == "\u0646" and not (set(_marks(last)) & {"\u064E", "\u064F", "\u0650", SHADDA}))
    first = cb[0]
    if SHADDA in _marks(first) and first.base not in ("\u0671",):
        return "idgham"
    if first.base == "\u0628" and (nunation or SMALL_MEEM & set(_marks(last))):
        return "iqlab"
    # Open (sequential) tanween or a bare noon before يرملون: idgham (the
    # mushaf puts no shadda on و / ي in idgham with ghunnah).
    open_tanween = bool(set(_marks(last)) & (TANWEENS - {"\u064B", "\u064C", "\u064D"}))
    bare_noon = last.base == "\u0646" and not (set(_marks(last)) - {"\u06E1"} - SUKUNS) \
        and not (SUKUNS & set(_marks(last)))
    if (open_tanween or bare_noon) and first.base in set("\u064A\u0631\u0645\u0644\u0648\u0646"):
        return "idgham"
    return None

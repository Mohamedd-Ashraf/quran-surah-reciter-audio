"""CTC Viterbi alignment that tolerates repeated words / phrases.

Reciters sometimes stop and restart from an earlier word (ibtida' after waqf,
or repeating a phrase in mujawwad). A plain forced alignment assumes the text
is read exactly once and smears timings across the repeat.

This decoder runs the standard CTC topology (blank, t1, blank, t2, ..., blank)
plus **back-jumps**: from the end of any word j to the start of any word i <= j,
at a log-probability ``jump_penalty``. The penalty keeps jumps rare: one is only
taken when the audio really re-says earlier tokens. Reaching the final state
still requires every word to have been recited in order at least once.

Optional **filler** states absorb speech that is not part of the ayah text:
a *lead* filler before the first word (basmala, isti'adha, takbir) and a
*tail* filler after the last one. A filler frame scores the best emission of
that frame plus a per-frame penalty, so it never beats a reference token that
matches the audio; entering a filler costs a one-off penalty. The lead filler
only connects to the first blank / first token, so word 1 can never start
inside the absorbed span.

Returns word occurrences, the jump count and the absorbed extra-speech spans.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG = -1e30

# Back-jump penalty (log-prob). A jump is taken only when it buys more than
# |penalty| of emission log-prob over the best alternative (no repeat, or lead
# filler). Tuned on real audio (E2 sweep, 2026-12-15; 5 reciters x 22-27 ayahs):
#   * ar.husary (control): 0 jumps at every penalty from -4 to -25.
#   * ar.minshawiteacher: every ayah read twice; caught in 22/22, gain/jump
#     38..275 at every penalty.
#   * ar.minshawimujawwad 1:7, 112:3: real phrase repeats, gain 280 / 126.
#   * ar.minshawimujawwad 1:4: the reciter re-reads 1:2-1:3 first. At -12 the
#     decoder invented 3 false "maliki yawmi" repeats (gain only 16.8/jump);
#     from -20 it correctly absorbs them as lead extra speech.
# -25 sits between the false (16.8) and the weakest real (38) gain.
DEFAULT_JUMP_PENALTY = -25.0

# Filler penalties (log-prob). The tail is costlier than the lead (entry and per
# frame): trailing extra speech is rare in per-ayah files, and a cheap tail
# would let the decoder map the ayah's words onto look-alike basmala words
# (55:1 "ar-rahman") and dump the real recitation into the tail. It must not be
# much costlier per frame, or the lead would swallow the recitation instead.
LEAD_ENTRY_PENALTY = -5.0
LEAD_FRAME_PENALTY = -1.0
TAIL_ENTRY_PENALTY = -15.0
TAIL_FRAME_PENALTY = -1.5
# Absorbed spans with fewer non-blank frames than this are noise (~200 ms).
MIN_EXTRA_FRAMES = 5


@dataclass
class Occurrence:
    word: int  # 0-based word index
    tok_spans: list[tuple[int, int, int]]  # (token index, start frame, end frame)

    @property
    def start(self) -> int:
        return self.tok_spans[0][1]

    @property
    def end(self) -> int:
        return self.tok_spans[-1][2]


@dataclass
class ExtraSpan:
    start: int  # frame, inclusive
    end: int  # frame, exclusive
    where: str  # "lead" | "tail"


@dataclass
class DecodeResult:
    occurrences: list[Occurrence]
    jumps: int
    extras: list[ExtraSpan]
    score: float  # log-prob of the best path (penalties included)


def viterbi_with_repeats(
    log_probs: np.ndarray,
    tokens: list[int],
    word_tok_ranges: list[tuple[int, int]],
    **kw,
) -> tuple[list[Occurrence], int, list[ExtraSpan]]:
    """Best path: word occurrences in time order, jump count, extra speech."""
    r = decode(log_probs, tokens, word_tok_ranges, **kw)
    return r.occurrences, r.jumps, r.extras


def decode(
    log_probs: np.ndarray,  # [T, C]
    tokens: list[int],  # L token ids (no blanks)
    word_tok_ranges: list[tuple[int, int]],  # per word [a, b) in token indexes
    *,
    blank: int = 0,
    jump_penalty: float = DEFAULT_JUMP_PENALTY,
    allow_repeats: bool = True,
    fillers: bool = False,
) -> DecodeResult:
    """Best-path decode. Internally states are shifted by one: ext 0 = lead filler, ext 1..S = the
    CTC states 0..S-1, ext S+1 = tail filler.
    """
    T = log_probs.shape[0]
    L = len(tokens)
    S = 2 * L + 1
    E = S + 2
    labels = np.full(S, blank, dtype=np.int64)
    labels[1::2] = tokens
    # skip transition e-2 -> e for non-blank states whose label differs.
    can_skip = np.zeros(E, dtype=bool)
    for s in range(3, S, 2):
        can_skip[s + 1] = labels[s] != labels[s - 2]
    if fillers:
        can_skip[2] = True  # lead -> first token
        can_skip[S + 1] = True  # last token -> tail (skipping the final blank)

    words = [(a, b) for a, b in word_tok_ranges if b > a]
    w_ids = [i for i, (a, b) in enumerate(word_tok_ranges) if b > a]
    # end states of word j: last token 2b-1 and the blank after it 2b (ext +1).
    end_states = np.array([[2 * b, 2 * b + 1] for _, b in words], dtype=np.int64)
    # jump target of word i: the blank just before its first token (2a, ext +1).
    start_states = np.array([2 * a + 1 for a, _ in words], dtype=np.int64)
    use_jumps = allow_repeats and len(words) > 0

    filler_em = log_probs.max(axis=1)  # best emission per frame
    # Entering the tail (from either last CTC state) costs the entry penalty.
    entry = np.zeros(E)
    entry[S + 1] = TAIL_ENTRY_PENALTY

    delta = np.full(E, NEG)
    delta[1] = log_probs[0, blank]
    if S > 1:
        delta[2] = log_probs[0, labels[1]]
    if fillers:
        delta[0] = filler_em[0] + LEAD_ENTRY_PENALTY + LEAD_FRAME_PENALTY
    back = np.zeros((T, E), dtype=np.int32)  # predecessor state
    back[0] = np.arange(E)
    idx = np.arange(E)

    for t in range(1, T):
        stay = delta
        prev1 = np.concatenate(([NEG], delta[:-1])) + entry
        prev2 = np.concatenate(([NEG, NEG], delta[:-2])) + entry
        prev2 = np.where(can_skip, prev2, NEG)
        best = stay
        arg = idx.copy()
        m1 = prev1 > best
        best = np.where(m1, prev1, best)
        arg = np.where(m1, idx - 1, arg)
        m2 = prev2 > best
        best = np.where(m2, prev2, best)
        arg = np.where(m2, idx - 2, arg)

        if use_jumps:
            # Best end-of-word score for each word j, then suffix max over j>=i.
            ends = delta[end_states]  # [W, 2]
            end_arg = end_states[np.arange(len(words)), ends.argmax(axis=1)]
            end_best = ends.max(axis=1)
            suf_val = np.maximum.accumulate(end_best[::-1])[::-1]
            suf_idx = np.empty(len(words), dtype=np.int64)
            cur_v, cur_s = NEG, -1
            for j in range(len(words) - 1, -1, -1):
                if end_best[j] > cur_v:
                    cur_v, cur_s = end_best[j], end_arg[j]
                suf_idx[j] = cur_s
            cand = suf_val + jump_penalty
            tgt = start_states
            better = cand > best[tgt]
            if better.any():
                bt = tgt[better]
                best = best.copy()
                best[bt] = cand[better]
                arg[bt] = suf_idx[better]

        back[t] = arg
        em = np.empty(E)
        em[1 : S + 1] = log_probs[t, labels]
        em[0] = filler_em[t] + LEAD_FRAME_PENALTY
        em[S + 1] = filler_em[t] + TAIL_FRAME_PENALTY
        delta = best + em
        if not fillers:
            delta[0] = NEG
            delta[S + 1] = NEG

    cands = [S, S - 1] + ([S + 1] if fillers else [])
    final = max(cands, key=lambda e: delta[e])
    path = np.empty(T, dtype=np.int64)
    path[-1] = final
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    extras = _extras(path, log_probs, blank, S) if fillers else []
    states = path - 1  # lead -> -1, tail -> S
    return DecodeResult(
        _occurrences(states, w_ids, words), _count_jumps(states, S), extras,
        float(delta[final]),
    )


def _extras(path: np.ndarray, log_probs: np.ndarray, blank: int, S: int) -> list[ExtraSpan]:
    """Speech (non-blank argmax) frames inside the lead / tail filler runs."""
    greedy = log_probs.argmax(axis=1)
    out: list[ExtraSpan] = []
    for ext, where in ((0, "lead"), (S + 1, "tail")):
        fr = np.nonzero((path == ext) & (greedy != blank))[0]
        if len(fr) >= MIN_EXTRA_FRAMES:
            out.append(ExtraSpan(int(fr[0]), int(fr[-1]) + 1, where))
    return out


def _count_jumps(states: np.ndarray, S: int) -> int:
    p = states[(states >= 0) & (states < S)]
    return int(np.sum(p[1:] < p[:-1]))


def _occurrences(path: np.ndarray, w_ids: list[int], words) -> list[Occurrence]:
    """Group visited token states into word occurrences (time order)."""
    tok_to_word = {}
    for wi, (a, b) in zip(w_ids, words):
        for k in range(a, b):
            tok_to_word[k] = wi
    occs: list[Occurrence] = []
    cur: Occurrence | None = None
    prev_state = -1
    t = 0
    T = len(path)
    while t < T:
        s = int(path[t])
        u = t
        while u < T and path[u] == s:
            u += 1
        jumped_back = s < prev_state
        k = (s - 1) // 2
        if s >= 0 and s % 2 == 1 and k in tok_to_word:  # token state
            w = tok_to_word[k]
            new_occ = (
                cur is None
                or cur.word != w
                or jumped_back
                or k <= cur.tok_spans[-1][0]
            )
            if new_occ:
                cur = Occurrence(word=w, tok_spans=[])
                occs.append(cur)
            cur.tok_spans.append((k, t, u))
        prev_state = s
        t = u
    return occs

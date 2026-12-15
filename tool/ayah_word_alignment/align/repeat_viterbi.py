"""CTC Viterbi alignment that tolerates repeated words / phrases.

Reciters sometimes stop and restart from an earlier word (ibtida' after waqf,
or repeating a phrase in mujawwad). A plain forced alignment assumes the text
is read exactly once and smears timings across the repeat.

This decoder runs the standard CTC topology (blank, t1, blank, t2, ..., blank)
plus **back-jumps**: from the end of any word j to the start of any word i <= j,
at a log-probability ``jump_penalty``. The penalty keeps jumps rare: one is only
taken when the audio really re-says earlier tokens. Reaching the final state
still requires every word to have been recited in order at least once.

Returns the frame-level path as (state, frame) runs that the engine turns into
word occurrences.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

NEG = -1e30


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


def viterbi_with_repeats(
    log_probs: np.ndarray,  # [T, C]
    tokens: list[int],  # L token ids (no blanks)
    word_tok_ranges: list[tuple[int, int]],  # per word [a, b) in token indexes
    *,
    blank: int = 0,
    jump_penalty: float = -12.0,
    allow_repeats: bool = True,
) -> tuple[list[Occurrence], int]:
    """Best path; returns word occurrences in time order and jump count."""
    T = log_probs.shape[0]
    L = len(tokens)
    S = 2 * L + 1
    labels = np.full(S, blank, dtype=np.int64)
    labels[1::2] = tokens
    # skip transition s-2 -> s allowed for non-blank s whose label differs.
    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        can_skip[s] = labels[s] != labels[s - 2]

    words = [(a, b) for a, b in word_tok_ranges if b > a]
    w_ids = [i for i, (a, b) in enumerate(word_tok_ranges) if b > a]
    # end states of word j: last token 2b-1 and the blank after it 2b.
    end_states = np.array([[2 * b - 1, 2 * b] for _, b in words], dtype=np.int64)
    # jump target of word i: the blank just before its first token (2a).
    start_states = np.array([2 * a for a, _ in words], dtype=np.int64)
    use_jumps = allow_repeats and len(words) > 0

    delta = np.full(S, NEG)
    delta[0] = log_probs[0, blank]
    if S > 1:
        delta[1] = log_probs[0, labels[1]]
    back = np.zeros((T, S), dtype=np.int32)  # predecessor state
    back[0] = np.arange(S)
    idx = np.arange(S)

    for t in range(1, T):
        stay = delta
        prev1 = np.concatenate(([NEG], delta[:-1]))
        prev2 = np.concatenate(([NEG, NEG], delta[:-2]))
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
            # suffix max (and its argmax state) over j >= i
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
        delta = best + log_probs[t, labels]

    final = S - 1 if delta[S - 1] >= delta[S - 2] else S - 2
    path = np.empty(T, dtype=np.int64)
    path[-1] = final
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]

    return _occurrences(path, w_ids, words), _count_jumps(path)


def _count_jumps(path: np.ndarray) -> int:
    return int(np.sum(path[1:] < path[:-1]))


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
        if s % 2 == 1:  # token state
            k = (s - 1) // 2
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

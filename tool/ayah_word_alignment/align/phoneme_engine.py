"""v2 engine: phoneme-level CTC forced alignment with madd measurement.

Acoustics: ``obadx/muaalem-model-v3_2`` (Wav2Vec2-BERT, multi-level CTC, Quran
Muaalem License 1.0) — only the ``phonemes`` head is used. One emission pass per
ayah (long ayahs in overlapping windows), no strategy search.

Reference: :mod:`text.phonetize` (quran-transcript, MIT) — tajweed-aware phonemes
whose madd runs carry sentinel lengths that identify the madd type.

Outputs per ayah:
* words: ``startMs/endMs`` (karaoke: contiguous between words unless a real
  pause) + ``speechStartMs/speechEndMs`` (audible edges) + ``confidence``.
* pauses: real silences between words (never absorbed into a word).
* madd: type, allowed harakat, ``measuredMs``, ``measuredHarakat`` (count of
  madd-symbol spikes the model heard — it emits one per haraka), duration-based
  ``durationHarakat`` (``measuredMs`` / per-ayah haraka unit), verdict.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from text.phonetize import PhoneticAyah

from .repeat_viterbi import viterbi_with_repeats

logger = logging.getLogger(__name__)

MODEL_NAME = "obadx/muaalem-model-v3_2"
SAMPLE_RATE = 16000
BLANK = 0

# Long-ayah windowing (seconds). w2v-BERT attention is quadratic in length.
WINDOW_S = 30.0
OVERLAP_S = 4.0

# Pause detection.
MIN_PAUSE_MS = 200
RMS_WIN_MS = 20
SILENCE_DB_BELOW_PEAK = 32.0


@dataclass
class WordOut:
    index: int
    text: str
    start_ms: int
    end_ms: int
    speech_start_ms: int
    speech_end_ms: int
    confidence: float


@dataclass
class MaddOut:
    word: int
    cluster_index: int
    type: str
    allowed: tuple[int, ...]
    start_ms: int
    end_ms: int
    measured_harakat: int
    duration_harakat: float | None
    verdict: str
    confidence: float


@dataclass
class AyahOut:
    duration_ms: int
    words: list[WordOut]
    pauses: list[dict[str, int]]
    madds: list[MaddOut]
    haraka_ms: float | None
    voice_onset_ms: int | None
    voice_release_ms: int | None
    meta: dict[str, Any] = field(default_factory=dict)
    # Every spoken occurrence in time order: [word0, startMs, endMs].
    timeline: list[list[int]] = field(default_factory=list)
    # Jumps back: {fromWord, toWord, atMs} (1-based words).
    repeats: list[dict[str, int]] = field(default_factory=list)


class PhonemeEngine:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu") -> None:
        from quran_muaalem.modeling.modeling_multi_level_ctc import (
            Wav2Vec2BertForMultilevelCTC,
        )
        from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
        from transformers import AutoFeatureExtractor

        self.device = device
        self.model = Wav2Vec2BertForMultilevelCTC.from_pretrained(model_name)
        self.model.to(device, dtype=torch.float32).eval()
        self.processor = AutoFeatureExtractor.from_pretrained(model_name)
        tok = MultiLevelTokenizer(model_name)
        id_to_vocab: dict[int, str] = tok.id_to_vocab["phonemes"]
        self.vocab = {v: k for k, v in id_to_vocab.items()}
        self.id_to_vocab = id_to_vocab
        self.model_name = model_name

    # ── acoustics ────────────────────────────────────────────────────────
    @torch.no_grad()
    def _logits(self, wave: np.ndarray) -> torch.Tensor:
        feats = self.processor([wave], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        feats = {k: v.to(self.device) for k, v in feats.items()}
        out = self.model(**feats, return_dict=False)[0]["phonemes"][0]
        return torch.log_softmax(out.float(), dim=-1).cpu()

    def emissions(self, wave: np.ndarray) -> tuple[torch.Tensor, float]:
        """Log-probs [T, C] and ms per frame; windows long audio."""
        n = len(wave)
        total_s = n / SAMPLE_RATE
        if total_s <= WINDOW_S + 1:
            lp = self._logits(wave)
            return lp, (n / SAMPLE_RATE * 1000.0) / lp.shape[0]
        win = int(WINDOW_S * SAMPLE_RATE)
        hop = int((WINDOW_S - OVERLAP_S) * SAMPLE_RATE)
        pieces: list[torch.Tensor] = []
        frame_ms = None
        start = 0
        while start < n:
            end = min(n, start + win)
            lp = self._logits(wave[start:end])
            fm = ((end - start) / SAMPLE_RATE * 1000.0) / lp.shape[0]
            frame_ms = frame_ms or fm
            keep0 = 0 if start == 0 else int(OVERLAP_S * 500 / fm)
            keep1 = lp.shape[0] if end >= n else lp.shape[0] - int(OVERLAP_S * 500 / fm)
            pieces.append(lp[keep0:keep1])
            if end >= n:
                break
            start += hop
        lp = torch.cat(pieces, dim=0)
        return lp, (n / SAMPLE_RATE * 1000.0) / lp.shape[0]

    # ── alignment ────────────────────────────────────────────────────────
    def align(self, wave: np.ndarray, ref: PhoneticAyah, words: list[str]) -> AyahOut:
        duration_ms = int(round(len(wave) / SAMPLE_RATE * 1000))
        lp, fms = self.emissions(wave)
        lp_np = lp.numpy()
        T = lp_np.shape[0]

        # Reference tokens (spaces dropped) with back-map to phoneme index.
        tok_ids: list[int] = []
        tok_ph: list[int] = []
        for pi, ch in enumerate(ref.phonemes):
            if ch == " ":
                continue
            tid = self.vocab.get(ch)
            if tid is None:
                raise ValueError(f"phoneme not in vocab: {ch!r}")
            tok_ids.append(tid)
            tok_ph.append(pi)
        if 2 * len(tok_ids) + 1 > 4 * T:
            raise ValueError(f"too_many_tokens:{len(tok_ids)} frames={T}")

        # Token range [a, b) per word.
        word_tok: list[tuple[int, int]] = []
        k = 0
        for ps, pe in ref.word_spans:
            a = k
            while k < len(tok_ph) and tok_ph[k] < pe:
                k += 1
            word_tok.append((a, k))

        occs, jumps = viterbi_with_repeats(lp_np, tok_ids, word_tok, blank=BLANK)
        if not occs:
            raise ValueError("empty_path")

        rms_db, rms_ms = _rms_db(wave)
        silence_db = float(np.max(rms_db)) - SILENCE_DB_BELOW_PEAK

        def is_silent_ms(ms: int) -> bool:
            i = min(len(rms_db) - 1, max(0, int(ms / rms_ms)))
            return bool(rms_db[i] < silence_db)

        # Timeline of every spoken occurrence (audible tail included).
        timeline: list[list[int]] = []
        for oi, o in enumerate(occs):
            s_ms = int(o.start * fms)
            limit = int(occs[oi + 1].start * fms) if oi + 1 < len(occs) else duration_ms
            end = int(o.end * fms)
            while end + RMS_WIN_MS <= limit and not is_silent_ms(end):
                end += RMS_WIN_MS
            timeline.append([o.word, s_ms, max(s_ms + 1, min(end, limit))])

        # Pauses: silence between any two consecutive occurrences.
        pauses: list[dict[str, int]] = []
        for i in range(len(timeline) - 1):
            gap0, gap1 = timeline[i][2], timeline[i + 1][1]
            if gap1 - gap0 >= MIN_PAUSE_MS:
                pauses.append(
                    {"afterWord": timeline[i][0] + 1, "startMs": gap0, "endMs": gap1}
                )
        repeats = [
            {
                "fromWord": occs[i + 1].word + 1,
                "toWord": occs[i].word + 1,
                "atMs": timeline[i + 1][1],
            }
            for i in range(len(occs) - 1)
            if occs[i + 1].word <= occs[i].word
        ]

        n = len(words)
        first: dict[int, int] = {}  # word -> timeline idx of first occurrence
        last: dict[int, int] = {}
        for ti, (w, _, _) in enumerate(timeline):
            first.setdefault(w, ti)
            last[w] = ti

        def tok_prob(o) -> float:
            vals = [
                float(np.mean(np.exp(lp_np[s:e, tok_ids[kk]])))
                for kk, s, e in o.tok_spans
                if e > s
            ]
            return float(np.mean(vals)) if vals else 0.0

        words_out: list[WordOut] = []
        for i in range(n):
            if i not in first:  # assimilated / no tokens: zero-width at prev end
                prev_end = words_out[-1].end_ms if words_out else 0
                words_out.append(WordOut(i + 1, words[i], prev_end, prev_end + 1,
                                         prev_end, prev_end + 1, 0.0))
                continue
            fi = first[i]
            start = timeline[fi][1]
            nxt = next((first[j] for j in range(i + 1, n) if j in first), None)
            nxt_ms = timeline[nxt][1] if nxt is not None else duration_ms
            # Last audible ms before the next *new* word: repeats belong here.
            stop = nxt if nxt is not None else len(timeline)
            speech_end = max(timeline[t][2] for t in range(fi, stop))
            end = speech_end if (nxt is None or nxt_ms - speech_end >= MIN_PAUSE_MS) else nxt_ms
            words_out.append(
                WordOut(
                    index=i + 1,
                    text=words[i],
                    start_ms=start,
                    end_ms=max(start + 1, end),
                    speech_start_ms=start,
                    speech_end_ms=max(start + 1, speech_end),
                    confidence=round(tok_prob(occs[last[i]]), 3),
                )
            )

        greedy = lp_np.argmax(-1).tolist()
        madds = self._measure_madds(ref, occs, last, timeline, tok_ph, greedy, fms,
                                    word_tok)
        haraka_ms = _haraka_unit(madds)
        for m in madds:
            dur = m.end_ms - m.start_ms
            m.duration_harakat = round(dur / haraka_ms, 1) if haraka_ms else None
            m.verdict, m.confidence = _verdict(m)

        return AyahOut(
            duration_ms=duration_ms,
            words=words_out,
            pauses=pauses,
            madds=madds,
            haraka_ms=round(haraka_ms, 1) if haraka_ms else None,
            voice_onset_ms=timeline[0][1],
            voice_release_ms=timeline[-1][2],
            meta={"engine": "v2-phoneme", "model": self.model_name,
                  "frameMs": round(fms, 2), "jumps": jumps},
            timeline=timeline,
            repeats=repeats,
        )

    def _measure_madds(self, ref, occs, last, timeline, tok_ph, greedy, fms, word_tok):
        """Measure each madd on the word's last (final) occurrence."""
        ph_to_tok = {p: kk for kk, p in enumerate(tok_ph)}
        out: list[MaddOut] = []
        for m in ref.madds:
            wi = m.word - 1
            if wi not in last:
                continue
            ti = last[wi]
            o = occs[ti]
            spans = {kk: (s, e) for kk, s, e in o.tok_spans}
            run = [ph_to_tok[p] for p in range(m.ph_start, m.ph_end) if p in ph_to_tok]
            run = [kk for kk in run if kk in spans]
            if not run:
                continue
            f0 = spans[run[0]][0]
            after = [kk for kk in sorted(spans) if kk > run[-1]]
            occ_end_f = int(timeline[ti][2] / fms)
            f1 = spans[after[0]][0] if after else max(occ_end_f, spans[run[-1]][1])
            sym_id = self.vocab[m.symbol]
            count, last_spike = _count_spikes(greedy, f0, max(f0 + 1, f1), sym_id)
            mtype, allowed = m.type, m.allowed
            if mtype == "lin":
                count = max(0, count - 1)  # lin run carries the letter itself
            # Mid-ayah stop on this word: a word-final natural madd becomes
            # 'arid lil-sukun (2/4/6) — not a mistake.
            _, b = word_tok[wi]
            stops_here = ti + 1 >= len(timeline) or (
                timeline[ti + 1][1] - timeline[ti][2] >= MIN_PAUSE_MS
            )
            if mtype in ("tabii", "badal") and stops_here and run[-1] >= b - 2:
                mtype, allowed = "arid", (2, 4, 6)
            end_f = last_spike + 1 if last_spike is not None else f1
            out.append(
                MaddOut(
                    word=m.word,
                    cluster_index=m.cluster_index,
                    type=mtype,
                    allowed=allowed,
                    start_ms=int(f0 * fms),
                    end_ms=int(max(f0 + 1, end_f) * fms),
                    measured_harakat=count,
                    duration_harakat=None,
                    verdict="uncertain",
                    confidence=0.0,
                )
            )
        return out


def _token_spans(path: list[int], tok_ids: list[int]) -> list[tuple[int, int]]:
    """Map a CTC path to [start, end) frames per reference token."""
    spans: list[tuple[int, int]] = []
    k = -1
    prev = BLANK
    for f, t in enumerate(path):
        if t == BLANK:
            prev = BLANK
            continue
        if t != prev or k < 0:
            k += 1
            spans.append((f, f + 1))
        else:
            s, _ = spans[k]
            spans[k] = (s, f + 1)
        prev = t
    if len(spans) != len(tok_ids):
        raise ValueError(f"span_count {len(spans)} != tokens {len(tok_ids)}")
    return spans


def _count_spikes(
    greedy: list[int], f0: int, f1: int, sym: int
) -> tuple[int, int | None]:
    """Number of separate ``sym`` emissions in [f0, f1) and the last one's frame."""
    count = 0
    prev = None
    last: int | None = None
    for f in range(f0, min(f1, len(greedy))):
        g = greedy[f]
        if g == sym:
            if prev != sym:
                count += 1
            last = f
        prev = g
    return count, last


def _rms_db(wave: np.ndarray) -> tuple[np.ndarray, float]:
    win = int(SAMPLE_RATE * RMS_WIN_MS / 1000)
    n = max(1, len(wave) // win)
    frames = np.asarray(wave[: n * win], dtype=np.float32).reshape(n, win)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return 20.0 * np.log10(rms + 1e-9), float(RMS_WIN_MS)


def _haraka_unit(madds: list[MaddOut]) -> float | None:
    """Per-ayah haraka length: median ms per counted haraka of natural madds."""
    vals = [
        (m.end_ms - m.start_ms) / m.measured_harakat
        for m in madds
        if m.type in ("tabii", "badal") and m.measured_harakat >= 1
        and m.end_ms > m.start_ms
    ]
    if len(vals) < 2:
        return None
    return float(statistics.median(vals))


def _verdict(m: MaddOut) -> tuple[str, float]:
    lo, hi = min(m.allowed), max(m.allowed)
    c = m.measured_harakat
    d = m.duration_harakat
    agree = d is not None and abs(d - c) <= 1.5
    conf = 0.85 if agree else (0.6 if d is None else 0.4)
    if c == 0:
        return "uncertain", 0.2
    if lo <= c <= hi:
        return "ok", conf
    if c < lo:
        return ("short", conf) if agree or d is None or d < lo else ("uncertain", 0.3)
    return ("long", conf) if agree or d is None or d > hi else ("uncertain", 0.3)

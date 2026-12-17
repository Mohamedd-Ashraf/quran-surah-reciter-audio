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

from .repeat_viterbi import DEFAULT_JUMP_PENALTY, decode, viterbi_with_repeats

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
# A word must not straddle a stop: quieter than this for at least this long.
SPLIT_DB_BELOW_PEAK = 28.0
SPLIT_MIN_MS = 300
# At most this many of a word's CTC tokens may sit on the far side of the
# silence: a straddle moves a wasl-only sound (tanween idgham, final vowel),
# never half a word. A quiet consonant inside a word (fa, sin, a hamza or
# qalqala closure) leaves several tokens on each side and is not a stop.
SPLIT_MAX_STRAY_TOKENS = 2
# Waqf signs (sala, qala, jim, lazim, mu'anaqa, la): a stop is expected after.
WAQF_MARKS = frozenset("\u06D6\u06D7\u06D8\u06D9\u06DA\u06DB\u06DC")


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
class TajweedOut:
    """E7: ghunnah length / qalqala presence on one letter."""

    word: int
    cluster_index: int
    kind: str  # "ghunnah" | "qalqalah"
    start_ms: int
    end_ms: int
    verdict: str  # ok | short | long | missing | uncertain
    confidence: float
    duration_harakat: float | None = None  # ghunnah only
    probability: float | None = None  # sifat-head P(quality present)
    subtype: str | None = None  # ghunnah: "ikhfa" | "mushaddad"


# Sifat heads used for E7 (label ids from the model's multi-level tokenizer).
AUX_LEVELS = ("ghonna", "qalqla")
# Ghunnah "ok" ranges in harakat (time / the ayah's haraka unit), by subtype.
# ikhfa' (ں ۾): the nasal alone, rule = 2. mushaddad / idgham (نن مم): the
# span also holds the doubled letter, so it measures longer. Uncalibrated
# until verified hand labels exist (E3): verdicts carry confidence <= 0.6 and
# mostly flag shortening, the common mistake.
GHUNNAH_OK_H = {"ikhfa": (1.4, 5.0), "mushaddad": (3.0, 12.0)}
GHUNNAH_CONFIDENCE = 0.6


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
    # Speech outside the ayah text (basmala / isti'adha / takbir):
    # {startMs, endMs, where: "lead"|"tail"}.
    extra_speech: list[dict[str, Any]] = field(default_factory=list)
    tajweed: list[TajweedOut] = field(default_factory=list)


class PhonemeEngine:
    def __init__(self, model_name: str = MODEL_NAME, device: str = "cpu",
                 onnx_path: str | None = None) -> None:
        """``onnx_path``: run the acoustic model with onnxruntime (E8, see
        :mod:`align.onnx_backend`) instead of torch; same outputs."""
        from quran_muaalem.modeling.modeling_multi_level_ctc import (
            Wav2Vec2BertForMultilevelCTC,
        )
        from quran_muaalem.modeling.multi_level_tokenizer import MultiLevelTokenizer
        from transformers import AutoFeatureExtractor

        self.device = device
        self.onnx = None
        if onnx_path:
            from .onnx_backend import OnnxHeads

            self.onnx = OnnxHeads(onnx_path)
            self.model = None
        else:
            self.model = Wav2Vec2BertForMultilevelCTC.from_pretrained(model_name)
            self.model.to(device, dtype=torch.float32).eval()
        self.processor = AutoFeatureExtractor.from_pretrained(model_name)
        tok = MultiLevelTokenizer(model_name)
        # Positive-class id per sifat head, e.g. ghonna "[مغن]", qalqla "[مقلقل]".
        self.aux_positive: dict[str, int] = {}
        for lvl, pos in (("ghonna", "[مغن]"), ("qalqla", "[مقلقل]")):
            ids = {v: k for k, v in tok.id_to_vocab.get(lvl, {}).items()}
            if pos in ids:
                self.aux_positive[lvl] = ids[pos]
        self.last_aux: dict[str, np.ndarray] = {}
        id_to_vocab: dict[int, str] = tok.id_to_vocab["phonemes"]
        self.vocab = {v: k for k, v in id_to_vocab.items()}
        self.id_to_vocab = id_to_vocab
        self.model_name = model_name

    # ── acoustics ────────────────────────────────────────────────────────
    @torch.no_grad()
    def _logits_levels(self, wave: np.ndarray) -> dict[str, torch.Tensor]:
        """Log-probs per head: phonemes + the E7 sifat heads (one forward)."""
        if self.onnx is not None:
            f = self.processor([wave], sampling_rate=SAMPLE_RATE, return_tensors="np")
            heads_np = self.onnx(f["input_features"], f["attention_mask"])
            out = {}
            for lvl in ("phonemes", *AUX_LEVELS):
                if lvl in heads_np and (lvl == "phonemes" or lvl in self.aux_positive):
                    out[lvl] = torch.log_softmax(torch.from_numpy(heads_np[lvl]).float(),
                                                 dim=-1)
            return out
        feats = self.processor([wave], sampling_rate=SAMPLE_RATE, return_tensors="pt")
        feats = {k: v.to(self.device) for k, v in feats.items()}
        heads = self.model(**feats, return_dict=False)[0]
        out = {"phonemes": torch.log_softmax(heads["phonemes"][0].float(), dim=-1).cpu()}
        for lvl in AUX_LEVELS:
            if lvl in heads and lvl in self.aux_positive:
                out[lvl] = torch.log_softmax(heads[lvl][0].float(), dim=-1).cpu()
        return out

    def _logits(self, wave: np.ndarray) -> torch.Tensor:
        return self._logits_levels(wave)["phonemes"]

    def emissions(self, wave: np.ndarray) -> tuple[torch.Tensor, float]:
        """Phoneme log-probs [T, C] and ms per frame; windows long audio.

        The sifat heads of the same pass are kept in :attr:`last_aux`."""
        n = len(wave)
        total_s = n / SAMPLE_RATE
        if total_s <= WINDOW_S + 1:
            lv = self._logits_levels(wave)
            self.last_aux = {k: v.numpy() for k, v in lv.items() if k != "phonemes"}
            lp = lv["phonemes"]
            return lp, (n / SAMPLE_RATE * 1000.0) / lp.shape[0]
        win = int(WINDOW_S * SAMPLE_RATE)
        hop = int((WINDOW_S - OVERLAP_S) * SAMPLE_RATE)
        pieces: dict[str, list[torch.Tensor]] = {}
        start = 0
        while start < n:
            end = min(n, start + win)
            lv = self._logits_levels(wave[start:end])
            T = lv["phonemes"].shape[0]
            fm = ((end - start) / SAMPLE_RATE * 1000.0) / T
            keep0 = 0 if start == 0 else int(OVERLAP_S * 500 / fm)
            keep1 = T if end >= n else T - int(OVERLAP_S * 500 / fm)
            for k, v in lv.items():
                pieces.setdefault(k, []).append(v[keep0:keep1])
            if end >= n:
                break
            start += hop
        lp = torch.cat(pieces.pop("phonemes"), dim=0)
        self.last_aux = {k: torch.cat(v, dim=0).numpy() for k, v in pieces.items()
                         if sum(x.shape[0] for x in v) == lp.shape[0]}
        return lp, (n / SAMPLE_RATE * 1000.0) / lp.shape[0]

    # ── alignment ────────────────────────────────────────────────────────
    def _reference_tokens(self, ref: PhoneticAyah):
        """Token ids (spaces dropped), token->phoneme map, per-word token range."""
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
        word_tok: list[tuple[int, int]] = []
        k = 0
        for _ps, pe in ref.word_spans:
            a = k
            while k < len(tok_ph) and tok_ph[k] < pe:
                k += 1
            word_tok.append((a, k))
        return tok_ids, tok_ph, word_tok

    def sweep(self, wave: np.ndarray, ref: PhoneticAyah,
              penalties: list[float]) -> dict[str, Any]:
        """Diagnostics for tuning the jump penalty (E2): one emission pass,
        one decode per penalty. ``gainPerJump`` is the emission log-prob the
        jumps buy over the best no-repeat path, per jump: real repeats gain far
        more than any sane penalty, spurious ones barely clear it."""
        lp, fms = self.emissions(wave)
        lp_np = lp.numpy()
        tok_ids, _, word_tok = self._reference_tokens(ref)
        base = decode(lp_np, tok_ids, word_tok, blank=BLANK, allow_repeats=False,
                      fillers=True)
        out: dict[str, Any] = {"durationMs": int(len(wave) / SAMPLE_RATE * 1000),
                               "words": len(word_tok), "baseScore": round(base.score, 2),
                               "extraSpeech": [[x.where, int(x.start * fms), int(x.end * fms)]
                                               for x in base.extras],
                               "runs": []}
        for p in penalties:
            r = decode(lp_np, tok_ids, word_tok, blank=BLANK, jump_penalty=p,
                       fillers=True)
            occ = r.occurrences
            reps = [[occ[i + 1].word + 1, occ[i].word + 1, int(occ[i + 1].start * fms)]
                    for i in range(len(occ) - 1) if occ[i + 1].word <= occ[i].word]
            gain = ((r.score - base.score) - r.jumps * p) / r.jumps if r.jumps else 0.0
            out["runs"].append({"penalty": p, "jumps": r.jumps,
                                "gainPerJump": round(gain, 2),
                                "repeats": reps,
                                "extraSpeech": [[x.where, int(x.start * fms),
                                                 int(x.end * fms)] for x in r.extras]})
        return out

    def align(self, wave: np.ndarray, ref: PhoneticAyah, words: list[str],
              *, jump_penalty: float = DEFAULT_JUMP_PENALTY,
              fillers: bool = True) -> AyahOut:
        duration_ms = int(round(len(wave) / SAMPLE_RATE * 1000))
        lp, fms = self.emissions(wave)
        lp_np = lp.numpy()
        T = lp_np.shape[0]

        # Reference tokens (spaces dropped) with back-map to phoneme index.
        tok_ids, tok_ph, word_tok = self._reference_tokens(ref)
        if 2 * len(tok_ids) + 1 > 4 * T:
            raise ValueError(f"too_many_tokens:{len(tok_ids)} frames={T}")

        occs, jumps, extras = viterbi_with_repeats(
            lp_np, tok_ids, word_tok, blank=BLANK, jump_penalty=jump_penalty,
            fillers=fillers,
        )
        if not occs:
            raise ValueError("empty_path")
        extra_speech = [
            {"startMs": int(x.start * fms), "endMs": int(x.end * fms), "where": x.where}
            for x in extras
        ]
        # Audio after the recitation proper ends where tail extra speech starts.
        speech_limit_ms = next(
            (x["startMs"] for x in extra_speech if x["where"] == "tail"), duration_ms
        )

        rms_db, rms_ms = _rms_db(wave)
        silence_db = float(np.max(rms_db)) - SILENCE_DB_BELOW_PEAK

        def is_silent_ms(ms: int) -> bool:
            i = min(len(rms_db) - 1, max(0, int(ms / rms_ms)))
            return bool(rms_db[i] < silence_db)

        # Timeline of every spoken occurrence (audible tail included).
        timeline: list[list[int]] = []
        for oi, o in enumerate(occs):
            s_ms = int(o.start * fms)
            limit = int(occs[oi + 1].start * fms) if oi + 1 < len(occs) else speech_limit_ms
            end = int(o.end * fms)
            while end + RMS_WIN_MS <= limit and not is_silent_ms(end):
                end += RMS_WIN_MS
            # CTC may park the last token inside the following silence: the
            # audible end is where the sound stops, so trim silent frames.
            while end - RMS_WIN_MS > s_ms + RMS_WIN_MS and is_silent_ms(end - RMS_WIN_MS):
                end -= RMS_WIN_MS
            timeline.append([o.word, s_ms, max(s_ms + 1, min(end, limit))])
        # Split rule only: breath pauses in loud / reverberant recordings sit
        # 26-30 dB under the peak, above the 32 dB pause threshold.
        waqf_after = {i for i, w in enumerate(words) if WAQF_MARKS & set(w)}
        _split_straddled_silences(timeline, occs, fms, rms_db, rms_ms,
                                  float(np.max(rms_db)) - SPLIT_DB_BELOW_PEAK,
                                  min_ms=SPLIT_MIN_MS, strict_db=silence_db,
                                  waqf_after=waqf_after)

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
            nxt_ms = timeline[nxt][1] if nxt is not None else speech_limit_ms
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
        tajweed = self._measure_tajweed(ref, occs, last, timeline, tok_ph, tok_ids,
                                        lp_np, fms, haraka_ms, greedy)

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
            extra_speech=extra_speech,
            tajweed=tajweed,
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
            if stops_here and mtype in ("tabii", "badal"):
                tail = [ref.phonemes[tok_ph[kk]] for kk in range(run[-1] + 1, b)
                        if kk < len(tok_ph)]
                stop_kind = _madd_at_stop(tail)
                if not tail and _is_silah(ref.phonemes, m.ph_start, m.symbol):
                    stop_kind = "drop"
                if stop_kind == "drop":
                    continue  # silah / wasl-only madd: not pronounced at a stop
                if stop_kind == "arid":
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


    def _measure_tajweed(self, ref, occs, last, timeline, tok_ph, tok_ids, lp_np,
                         fms, haraka_ms, greedy) -> list[TajweedOut]:
        """E7: ghunnah duration (expect 2 harakat) and qalqala presence, on the
        word's last occurrence, from the forced path + the sifat heads."""
        refs = getattr(ref, "tajweed", None) or []
        if not refs:
            return []
        ph_to_tok = {p: kk for kk, p in enumerate(tok_ph)}
        out: list[TajweedOut] = []
        for t in refs:
            wi = t.word - 1
            if wi not in last:
                continue
            ti = last[wi]
            spans = {kk: (s, e) for kk, s, e in occs[ti].tok_spans}
            run = [ph_to_tok[p] for p in range(t.ph_start, t.ph_end) if p in ph_to_tok]
            run = [kk for kk in run if kk in spans]
            if not run:
                continue
            if t.kind == "ghunnah":
                f0 = spans[run[0]][0]
                after = [kk for kk in sorted(spans) if kk > run[-1]]
                f1 = spans[after[0]][0] if after else max(int(timeline[ti][2] / fms),
                                                          spans[run[-1]][1])
                f1 = max(f0 + 1, f1)
                prob = self._aux_presence("ghonna", f0, f1)
                # Same rule as madd: the nasal lasts until the model's last
                # spike of the ghunnah symbol (one spike per haraka-ish unit).
                sym = self.vocab.get(t.symbol)
                count, last_spike = (_count_spikes(greedy, f0, f1, sym)
                                     if sym is not None else (0, None))
                if last_spike is not None:
                    f1 = last_spike + 1
                dh = round((f1 - f0) * fms / haraka_ms, 1) if haraka_ms else None
                if dh is None and count:
                    # No haraka unit in this ayah: the spike count over the
                    # reference run (2 for the shadda part) estimates it.
                    dh = float(max(0, count - (2 if t.symbol in "نم" else 1)) or count)
                subtype = "mushaddad" if t.symbol in "نم" else "ikhfa"
                lo, hi = GHUNNAH_OK_H[subtype]
                if dh is None:
                    verdict, conf = "uncertain", 0.3
                elif dh < lo:
                    verdict, conf = "short", GHUNNAH_CONFIDENCE
                elif dh > hi:
                    verdict, conf = "long", 0.4
                else:
                    verdict, conf = "ok", GHUNNAH_CONFIDENCE
                if prob is not None and prob < 0.5 and verdict == "ok":
                    verdict, conf = "uncertain", 0.4
                out.append(TajweedOut(t.word, t.cluster_index, "ghunnah",
                                      int(f0 * fms), int(f1 * fms), verdict, conf,
                                      duration_harakat=dh, probability=prob,
                                      subtype=subtype))
            else:  # qalqalah: the release token plus the letter before it
                kk = run[0]
                f0, f1 = spans[kk]
                prev = [k2 for k2 in sorted(spans) if k2 < kk]
                g0 = spans[prev[-1]][0] if prev else f0
                head = self._aux_presence("qalqla", g0, max(f1, g0 + 1))
                tok_p = float(np.max(np.exp(lp_np[f0:max(f1, f0 + 1), tok_ids[kk]])))
                prob = head if head is not None else tok_p
                present = prob >= 0.5 or tok_p >= 0.5
                conf = round(min(1.0, abs(max(prob, tok_p) - 0.5) * 2), 2)
                out.append(TajweedOut(t.word, t.cluster_index, "qalqalah",
                                      int(g0 * fms), int(max(f1, g0 + 1) * fms),
                                      "ok" if present else "missing", conf,
                                      probability=round(prob, 3)))
        return out

    def _aux_presence(self, level: str, f0: int, f1: int) -> float | None:
        """P(quality) at the most confident non-blank frame of a sifat head."""
        lp = self.last_aux.get(level)
        pos = self.aux_positive.get(level)
        if lp is None or pos is None or f0 >= min(f1, lp.shape[0]):
            return None
        seg = np.exp(lp[f0:f1])  # [n, C]; 0 = blank/pad
        f = int(np.argmin(seg[:, 0]))
        row = seg[f]
        others = [c for c in range(1, row.shape[0]) if c != pos]
        denom = row[pos] + sum(row[c] for c in others)
        if denom <= 1e-6:
            return None
        return round(float(row[pos] / denom), 3)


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


_PH_VOWELS = frozenset("\u064E\u064F\u0650")  # short vowels in the phonetic script
_PH_MADD = frozenset("\u0627\u06E5\u06E6")  # alif, small waw, small ya (madd runs)


def _madd_at_stop(tail: list[str]) -> str:
    """How a natural madd reads when the reciter stops on its word.

    ``tail`` is the phonetic text after the madd run up to the word end (the
    wasl reading). At a stop the final short vowel, tanween and silah drop:
      * exactly one consonant left after the madd  -> ``arid`` (2/4/6);
      * nothing after the madd (word-final madd letter) -> ``keep`` (tabii);
      * (the caller drops a word-final silah, see ``_is_silah``);
      * two or more consonants -> ``keep``.
    """
    cons = [c for c in tail if c not in _PH_VOWELS and c not in _PH_MADD and c.strip()]
    if not tail:
        return "keep"
    if len(cons) == 1:
        return "arid"
    return "keep"


def _is_silah(phonemes: str, ph_start: int, symbol: str) -> bool:
    """A word-final waw/ya madd right after the pronoun ``ha`` (هُۥ / هِۦ):
    the silah, read only in wasl and dropped at a stop."""
    if symbol not in ("\u06E5", "\u06E6") or ph_start < 2:
        return False
    return phonemes[ph_start - 1] in _PH_VOWELS and phonemes[ph_start - 2] == "\u0647"


def _silent_runs(rms_db: np.ndarray, rms_ms: float, silence_db: float,
                 lo_ms: int, hi_ms: int, min_ms: int) -> list[tuple[int, int]]:
    """Runs of silent RMS frames (>= ``min_ms``) strictly inside (lo, hi)."""
    out = []
    i = int(lo_ms // rms_ms) + 1
    end = min(len(rms_db), int(hi_ms // rms_ms))
    while i < end:
        if rms_db[i] < silence_db:
            j = i
            while j < end and rms_db[j] < silence_db:
                j += 1
            a, b = int(i * rms_ms), int(j * rms_ms)
            if b - a >= min_ms and j < end:
                out.append((a, b))
            i = j
        else:
            i += 1
    return out


def _longest_silent_ms(rms_db: np.ndarray, rms_ms: float, silence_db: float,
                       lo_ms: int, hi_ms: int) -> float:
    """Longest run of frames under ``silence_db`` within [lo, hi)."""
    best = run = 0
    for v in rms_db[int(lo_ms // rms_ms): int(hi_ms // rms_ms)]:
        run = run + 1 if v < silence_db else 0
        best = max(best, run)
    return best * rms_ms


def _split_straddled_silences(timeline: list[list[int]], occs, fms: float,
                              rms_db: np.ndarray, rms_ms: float, silence_db: float,
                              min_ms: int = MIN_PAUSE_MS, strict_db: float | None = None,
                              waqf_after: set[int] | None = None,
                              max_stray: int = SPLIT_MAX_STRAY_TOKENS) -> int:
    """No spoken occurrence may straddle a real silence (>= ``min_ms``).

    The phonetic reference is the connected (wasl) reading. When the reciter
    stops on a word (e.g. ``غِشَٰوَةٞۖ`` read ``...wah``), sounds that only exist
    in wasl (the tanween ``-tun``) get squeezed into the tail of that word, and
    the next word's first token can land there too: the next word then
    "starts" before the silence and the pause disappears inside it.

    For each occurrence that contains a silence, the side holding most of its
    tokens keeps the word; the other side is handed to the neighbour (the
    speech before the silence ends the previous occurrence, or the next one
    starts after it). Only a few stray tokens may move (``max_stray``). With
    ``strict_db``, a boundary without a waqf sign (``waqf_after`` holds the
    0-based words followed by one) needs the silence at that stricter level.
    Returns the number of splits (mutates ``timeline``).
    """
    splits = 0
    for ti, row in enumerate(timeline):
        _, s_ms, e_ms = row
        runs = _silent_runs(rms_db, rms_ms, silence_db, s_ms, e_ms, min_ms)
        if not runs:
            continue
        o = occs[ti]
        tok_ms = [int(t * fms) for _, t, _ in o.tok_spans]
        # The longest silence decides (one stop per occurrence is the norm).
        a, b = max(runs, key=lambda r: r[1] - r[0])
        before = sum(1 for t in tok_ms if t < a)
        after = sum(1 for t in tok_ms if t >= a)
        if min(before, after) > max_stray:
            continue  # a quiet stretch inside the word, not a stop
        boundary = o.word - 1 if after >= before else o.word
        if strict_db is not None and boundary not in (waqf_after or set()):
            if _longest_silent_ms(rms_db, rms_ms, strict_db, a, b) < min_ms:
                continue
        if after >= before:
            # Speech inside this span before the silence is the previous
            # occurrence's tail (only if there is any: a span may simply start
            # in the silence).
            if ti > 0 and a - s_ms > rms_ms:
                prev = timeline[ti - 1]
                prev[2] = max(prev[1] + 1, prev[2], a)
            row[1] = b
        else:
            row[2] = max(row[1] + 1, a)
            if ti + 1 < len(timeline):
                # The speech after the silence (claimed by this occurrence's
                # stray token) is the next occurrence's start.
                nxt = timeline[ti + 1]
                if b < nxt[2]:
                    nxt[1] = min(nxt[1], b)
        splits += 1
    return splits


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

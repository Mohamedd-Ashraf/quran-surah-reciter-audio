"""Model-free acoustic evidence for the E3 automated review.

Everything here is plain signal processing (numpy only, scipy optional). It does
not use the v2 acoustic model or any other neural network, so its measurements
are independent of the alignment engines it is used to check.

What it can establish reliably:
  * silence runs, and therefore voice onset / offset at the ayah edges and at
    pauses (the reciter stops, the energy drops by tens of dB);
  * local acoustic landmarks (energy valleys, spectral-flux peaks) near a
    boundary inside continuous speech. A landmark is *support*, not proof: in
    connected recitation words often join with no acoustic seam at all;
  * the length of a sustained, voiced, spectrally stable stretch (a long vowel);
  * low-band ("nasal murmur") dominance and short release bursts, as *acoustic
    correlates* of ghunnah and qalqala. They are not tajweed judgements.

Frames are 5 ms apart (``HOP_MS``). All times are milliseconds.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 16000
HOP_MS = 5
HOP = SR * HOP_MS // 1000  # 80 samples


class AudioError(Exception):
    """Audio is missing, unreadable or unusable."""


# ── loading ─────────────────────────────────────────────────────────────────
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio(path: Path, sr: int = SR) -> np.ndarray:
    """Mono float32 at ``sr``, decoded with miniaudio (the decoder the v2
    engine uses, so both see the same sample 0)."""
    path = Path(path)
    if not path.is_file():
        raise AudioError(f"missing audio: {path}")
    if path.stat().st_size < 256:
        raise AudioError(f"audio too small ({path.stat().st_size} bytes): {path}")
    try:
        import miniaudio

        d = miniaudio.decode_file(str(path), nchannels=1, sample_rate=sr,
                                  output_format=miniaudio.SampleFormat.FLOAT32)
        y = np.asarray(d.samples, dtype=np.float32)
    except Exception as exc:  # noqa: BLE001
        raise AudioError(f"cannot decode {path.name}: {exc}") from exc
    if y.size < sr // 10:
        raise AudioError(f"audio shorter than 100 ms: {path}")
    if not np.isfinite(y).all():
        raise AudioError(f"non-finite samples: {path}")
    return y


# ── frame features ──────────────────────────────────────────────────────────
def _frames(y: np.ndarray, win: int, hop: int = HOP) -> np.ndarray:
    pad = win // 2
    yp = np.pad(y, (pad, pad))
    n = 1 + (len(yp) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return yp[idx]


def rms_db(y: np.ndarray, win_ms: int = 25) -> np.ndarray:
    win = max(16, SR * win_ms // 1000)
    fr = _frames(y, win)
    r = np.sqrt(np.mean(fr * fr, axis=1) + 1e-12)
    return 20 * np.log10(r + 1e-9)


def _mel_fb(n_fft: int, n_mels: int = 40, fmin: float = 60, fmax: float = 7600) -> np.ndarray:
    def hz2mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel2hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / SR).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1))
    for m in range(1, n_mels + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            fb[m - 1, k] = (k - a) / max(1, b - a)
        for k in range(b, c):
            fb[m - 1, k] = (c - k) / max(1, c - b)
    return fb


@dataclass
class Features:
    """Frame-level features, all arrays the same length (one per 5 ms)."""

    n: int
    rms25: np.ndarray
    rms10: np.ndarray
    rms50: np.ndarray
    logmel: np.ndarray  # (n, 40)
    flux: np.ndarray  # positive spectral flux on log-mel
    harmonicity: np.ndarray  # 0..1 normalised autocorrelation peak (60-400 Hz)
    f0: np.ndarray  # Hz, 0 where unvoiced
    low_ratio_db: np.ndarray  # energy <350 Hz minus 350-4000 Hz, dB
    floor_db: float
    peak_db: float
    silence_db: float
    meta: dict = field(default_factory=dict)

    def t(self, i: int) -> int:
        return int(i * HOP_MS)

    def i(self, t_ms: float) -> int:
        return int(min(max(0, round(t_ms / HOP_MS)), self.n - 1))


def compute_features(y: np.ndarray) -> Features:
    rms25 = rms_db(y, 25)
    rms10 = rms_db(y, 10)
    rms50 = rms_db(y, 50)
    n = len(rms25)
    n_fft = 512
    fr = _frames(y, 400)  # 25 ms analysis window
    fr = fr * np.hanning(400)[None, :]
    spec = np.abs(np.fft.rfft(fr, n=n_fft, axis=1)) ** 2
    logmel = np.log(spec @ _mel_fb(n_fft).T + 1e-10)
    d = np.diff(logmel, axis=0, prepend=logmel[:1])
    flux = np.maximum(d, 0).mean(axis=1)
    freqs = np.fft.rfftfreq(n_fft, 1 / SR)
    low = spec[:, freqs < 350].sum(axis=1) + 1e-10
    mid = spec[:, (freqs >= 350) & (freqs < 4000)].sum(axis=1) + 1e-10
    low_ratio_db = 10 * np.log10(low / mid)
    # Harmonicity: normalised autocorrelation of a 40 ms frame, lag 2.5-16.7 ms.
    fr40 = _frames(y, 640)
    fr40 = fr40 - fr40.mean(axis=1, keepdims=True)
    spec40 = np.fft.rfft(fr40, n=1280, axis=1)
    ac = np.fft.irfft(np.abs(spec40) ** 2, axis=1)[:, :640]
    ac0 = ac[:, :1] + 1e-9
    lo, hi = SR // 400, SR // 60
    seg = ac[:, lo:hi] / ac0
    k = np.argmax(seg, axis=1)
    harm = np.clip(seg[np.arange(len(seg)), k], 0, 1)
    f0 = np.where(harm > 0.45, SR / (k + lo), 0.0)
    m = min(n, len(logmel), len(harm))
    floor = float(np.percentile(rms25[:m], 5))
    # Peak on the 50 ms RMS (robust to single clicks).
    peak = float(np.max(rms50[:m]))
    # Silence threshold: 30 dB below the peak (the v2 engine uses 32 dB on its
    # own 20 ms frames; this is set independently and slightly looser), but
    # never below floor+6 dB (noisy recordings).
    silence = max(peak - 30.0, floor + 6.0)
    return Features(n=m, rms25=rms25[:m], rms10=rms10[:m], rms50=rms50[:m],
                    logmel=logmel[:m], flux=flux[:m], harmonicity=harm[:m],
                    f0=f0[:m], low_ratio_db=low_ratio_db[:m], floor_db=floor,
                    peak_db=peak, silence_db=silence,
                    meta={"hopMs": HOP_MS, "sr": SR, "snrDb": round(peak - floor, 1)})


# ── silence and voice activity ─────────────────────────────────────────────
def silence_runs(f: Features, min_ms: int = 120) -> list[tuple[int, int]]:
    """Runs of frames below the silence threshold, at least ``min_ms`` long."""
    sil = f.rms25 < f.silence_db
    runs = []
    i = 0
    while i < f.n:
        if sil[i]:
            j = i
            while j < f.n and sil[j]:
                j += 1
            if (j - i) * HOP_MS >= min_ms:
                runs.append((f.t(i), f.t(j)))
            i = j
        else:
            i += 1
    return runs


def voice_span(f: Features, min_run_ms: int = 60) -> tuple[int, int] | None:
    """First onset and last offset of non-silent runs >= ``min_run_ms``."""
    act = f.rms25 >= f.silence_db
    need = max(1, min_run_ms // HOP_MS)
    on = off = None
    run = 0
    for i, a in enumerate(act):
        run = run + 1 if a else 0
        if run >= need:
            on = i - need + 1
            break
    run = 0
    for i in range(f.n - 1, -1, -1):
        run = run + 1 if act[i] else 0
        if run >= need:
            off = i + need
            break
    if on is None or off is None or off <= on:
        return None
    return f.t(on), f.t(off)


def refine_onset(f: Features, t_ms: int, search_ms: int = 60) -> int:
    """Sharpen an onset with the 10 ms RMS: the first frame within
    ``search_ms`` before ``t_ms`` that is above the silence threshold."""
    i = f.i(t_ms)
    lo = f.i(t_ms - search_ms)
    j = i
    while j > lo and f.rms10[j - 1] >= f.silence_db:
        j -= 1
    return f.t(j)


def onset_sharpness_db(f: Features, t_ms: int) -> float:
    """Energy rise over the 60 ms after an onset vs. the 60 ms before."""
    i = f.i(t_ms)
    a = f.rms25[max(0, i - 12):i]
    b = f.rms25[i:i + 12]
    if not len(a) or not len(b):
        return 0.0
    return float(np.max(b) - np.median(a))


def pause_evidence(f: Features, start_ms: int, end_ms: int) -> dict:
    """How pause-like a span is: share of frames that are unvoiced and at
    least 20 dB below the peak (breath and room tone are allowed; voiced
    speech is not)."""
    lo, hi = f.i(start_ms), f.i(end_ms)
    if hi <= lo:
        return {"quietShare": 0.0, "voicedShare": 0.0, "medianDbBelowPeak": None}
    e = f.rms25[lo:hi]
    voiced = (f.harmonicity[lo:hi] >= 0.6) & (e >= f.peak_db - 25)
    quiet = (e <= f.peak_db - 20) & ((f.harmonicity[lo:hi] < 0.6) | (e <= f.peak_db - 30))
    return {"quietShare": round(float(quiet.mean()), 3),
            "voicedShare": round(float(voiced.mean()), 3),
            "medianDbBelowPeak": round(float(f.peak_db - np.median(e)), 1)}


def quiet_runs(f: Features, min_ms: int = 200, below_peak_db: float = 20.0) -> list[tuple[int, int]]:
    """Unvoiced runs >= ``below_peak_db`` under the peak (pause candidates,
    looser than ``silence_runs``: breath noise counts as quiet)."""
    # Low-level hum makes the autocorrelation look "voiced" in silence, so
    # voicing only counts within 30 dB of the peak.
    q = (f.rms25 <= f.peak_db - below_peak_db) & (
        (f.harmonicity < 0.6) | (f.rms25 <= f.peak_db - 30))
    runs = []
    i = 0
    while i < f.n:
        if q[i]:
            j = i
            while j < f.n and q[j]:
                j += 1
            if (j - i) * HOP_MS >= min_ms:
                runs.append((f.t(i), f.t(j)))
            i = j
        else:
            i += 1
    return runs


# ── landmarks inside continuous speech ─────────────────────────────────────
@dataclass
class Landmark:
    tMs: int
    kind: str  # "valley" | "flux"
    strength: float  # dB depth for valleys, z-score for flux


def landmarks_near(f: Features, t_ms: int, radius_ms: int = 80) -> list[Landmark]:
    """Energy valleys (>=3 dB below both sides within 60 ms) and spectral-flux
    peaks (z >= 2 against the whole file) within ``radius_ms`` of ``t_ms``."""
    lo, hi = f.i(t_ms - radius_ms), f.i(t_ms + radius_ms)
    out: list[Landmark] = []
    e = f.rms25
    w = 12  # 60 ms
    for i in range(max(lo, 1), min(hi, f.n - 1)):
        if e[i] <= e[i - 1] and e[i] <= e[i + 1]:
            left = e[max(0, i - w):i]
            right = e[i + 1:i + 1 + w]
            if len(left) and len(right):
                depth = min(left.max(), right.max()) - e[i]
                if depth >= 3.0:
                    out.append(Landmark(f.t(i), "valley", round(float(depth), 1)))
    med = float(np.median(f.flux))
    mad = float(np.median(np.abs(f.flux - med))) + 1e-6
    for i in range(max(lo, 1), min(hi, f.n - 1)):
        if f.flux[i] >= f.flux[i - 1] and f.flux[i] >= f.flux[i + 1]:
            z = (f.flux[i] - med) / (1.4826 * mad)
            if z >= 2.0 and f.rms25[i] >= f.silence_db:
                out.append(Landmark(f.t(i), "flux", round(float(z), 1)))
    return out


def nearest_landmark(f: Features, t_ms: int, radius_ms: int = 80) -> Landmark | None:
    lms = landmarks_near(f, t_ms, radius_ms)
    if not lms:
        return None
    return min(lms, key=lambda lm: (abs(lm.tMs - t_ms), -lm.strength))


# ── sustained vowels (madd) ────────────────────────────────────────────────
def stable_voiced_run(f: Features, start_ms: int, end_ms: int, *, pad_ms: int = 120,
                      max_dist: float = 1.1, min_harm: float = 0.5) -> tuple[int, int] | None:
    """Longest voiced, spectrally steady run overlapping the middle of
    ``[start_ms, end_ms]`` (searched with ``pad_ms`` either side).

    Steady = the log-mel frame stays within ``max_dist`` (mean abs log
    difference) of a 30 ms running median. Returns (startMs, endMs) or None.
    """
    lo, hi = f.i(start_ms - pad_ms), f.i(end_ms + pad_ms)
    if hi - lo < 4:
        return None
    seg = f.logmel[lo:hi]
    k = 3
    med = np.stack([np.median(seg[max(0, j - k):j + k + 1], axis=0) for j in range(len(seg))])
    dist = np.abs(seg - med).mean(axis=1)
    voiced = (f.harmonicity[lo:hi] >= min_harm) & (f.rms25[lo:hi] >= f.silence_db + 6)
    # Change detector: distance between frame and frame 20 ms earlier.
    lag = 4
    chg = np.zeros(len(seg))
    chg[lag:] = np.abs(seg[lag:] - seg[:-lag]).mean(axis=1)
    ok = voiced & (dist <= max_dist) & (chg <= 2.2 * max_dist)
    mid = (f.i((start_ms + end_ms) / 2) - lo)
    best = None
    i = 0
    while i < len(ok):
        if ok[i]:
            j = i
            while j < len(ok) and ok[j]:
                j += 1
            # Bridge one-frame dropouts.
            while j + 1 < len(ok) and ok[j + 1]:
                j += 1
                while j < len(ok) and ok[j]:
                    j += 1
            overlap = i <= mid < j or (start_ms <= f.t(lo + i) <= end_ms)
            if overlap and (best is None or j - i > best[1] - best[0]):
                best = (i, j)
            i = j
        else:
            i += 1
    if best is None or (best[1] - best[0]) * HOP_MS < 40:
        return None
    return f.t(lo + best[0]), f.t(lo + best[1])


# ── ghunnah / qalqala correlates ────────────────────────────────────────────
def nasal_murmur(f: Features, start_ms: int, end_ms: int, pad_ms: int = 60) -> dict:
    """Low-band dominance (nasal murmur correlate) around an event.

    Returns the run length where the low-band ratio is >= the voiced-speech
    median + 4 dB while voiced, and the ratio statistics."""
    lo, hi = f.i(start_ms - pad_ms), f.i(end_ms + pad_ms)
    voiced = (f.harmonicity >= 0.45) & (f.rms25 >= f.silence_db + 6)
    ref = f.low_ratio_db[voiced]
    base = float(np.median(ref)) if ref.size else 0.0
    win = f.low_ratio_db[lo:hi]
    nas = (win >= base + 4.0) & voiced[lo:hi]
    best = cur = 0
    for v in nas:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return {"murmurMs": best * HOP_MS, "lowRatioMedianDb": round(float(np.median(win)), 1)
            if win.size else None, "voicedBaselineDb": round(base, 1)}


def release_burst(f: Features, start_ms: int, end_ms: int, pad_ms: int = 60) -> dict:
    """Closure-then-burst pattern (qalqala correlate): an energy dip of >= 6 dB
    followed within 80 ms by a flux peak (z >= 3)."""
    lo, hi = f.i(start_ms - pad_ms), f.i(end_ms + pad_ms)
    med = float(np.median(f.flux))
    mad = float(np.median(np.abs(f.flux - med))) + 1e-6
    best = None
    e = f.rms25
    for i in range(lo + 1, hi - 1):
        left = e[max(lo, i - 12):i]
        if not len(left):
            continue
        dip = float(left.max() - e[i])
        if dip < 6:
            continue
        seg = f.flux[i:min(hi, i + 16)]
        if not len(seg):
            continue
        z = float((seg.max() - med) / (1.4826 * mad))
        if z >= 3 and (best is None or z > best["burstZ"]):
            best = {"dipDb": round(dip, 1), "burstZ": round(z, 1),
                    "burstMs": f.t(i + int(np.argmax(seg)))}
    return best or {"dipDb": None, "burstZ": None, "burstMs": None}


# ── self-similarity (repeats) ───────────────────────────────────────────────
def dtw_cost(a: np.ndarray, b: np.ndarray) -> float:
    """Length-normalised DTW cost between two feature sequences (rows=frames)."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    a = (a - a.mean(axis=0)) / (a.std(axis=0) + 1e-6)
    b = (b - b.mean(axis=0)) / (b.std(axis=0) + 1e-6)
    d = np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).mean(axis=2))
    n, m = d.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0
    for i in range(1, n + 1):
        row = d[i - 1]
        for j in range(1, m + 1):
            acc[i, j] = row[j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def span_features(f: Features, start_ms: int, end_ms: int, step: int = 2) -> np.ndarray:
    """Log-mel rows of a span (every ``step`` frames, i.e. 10 ms)."""
    return f.logmel[f.i(start_ms):f.i(end_ms):step]


# ── alignment between two decodes ──────────────────────────────────────────
def xcorr_lag_ms(a: np.ndarray, b: np.ndarray, max_lag_ms: int = 200) -> tuple[int, float]:
    """Lag (ms) that best aligns ``b`` to ``a`` on the first 10 s, and the
    normalised correlation. Positive lag: ``b`` is late."""
    n = min(len(a), len(b), SR * 10)
    x = a[:n] - a[:n].mean()
    y = b[:n] - b[:n].mean()
    L = SR * max_lag_ms // 1000
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(y, nfft) * np.conj(np.fft.rfft(x, nfft)), nfft)
    c = np.concatenate([c[-L:], c[:L + 1]])
    k = int(np.argmax(c))
    norm = float(np.sqrt((x * x).sum() * (y * y).sum())) + 1e-9
    return int(round((k - L) * 1000 / SR)), float(c[k] / norm)


# ── evidence plots ──────────────────────────────────────────────────────────
def plot_evidence(f: Features, start_ms: int, end_ms: int, out: Path, *, title: str = "",
                  marks: dict[str, list[int]] | None = None,
                  spans: dict[str, list[tuple[int, int]]] | None = None) -> Path:
    """Spectrogram + RMS/harmonicity/flux panels for ``[start_ms, end_ms]``
    with vertical marks per source (e.g. {"draft": [...], "v2": [...]})."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lo, hi = f.i(start_ms), f.i(end_ms)
    t = np.arange(lo, hi) * HOP_MS
    fig, ax = plt.subplots(3, 1, figsize=(14, 7), sharex=True,
                           gridspec_kw={"height_ratios": [3, 2, 1]})
    ax[0].imshow(f.logmel[lo:hi].T, origin="lower", aspect="auto",
                 extent=[t[0], t[-1] if len(t) else start_ms, 0, 40], cmap="magma")
    ax[0].set_ylabel("log-mel bin")
    ax[1].plot(t, f.rms25[lo:hi], lw=1, label="RMS 25ms dB")
    ax[1].plot(t, f.rms10[lo:hi], lw=0.6, alpha=0.6, label="RMS 10ms dB")
    ax[1].axhline(f.silence_db, color="k", ls=":", lw=0.8, label="silence thr")
    ax[1].axhline(f.peak_db - 20, color="gray", ls="--", lw=0.8, label="peak-20")
    ax1b = ax[1].twinx()
    ax1b.plot(t, f.harmonicity[lo:hi], color="green", lw=0.7, alpha=0.7)
    ax1b.set_ylim(0, 1.05)
    ax1b.set_ylabel("harmonicity", color="green")
    ax[1].legend(loc="lower left", fontsize=7)
    ax[2].plot(t, f.flux[lo:hi], lw=0.8, color="purple")
    ax[2].set_ylabel("flux")
    ax[2].set_xlabel("ms")
    colors = ["tab:blue", "tab:orange", "tab:red", "tab:cyan", "tab:olive", "tab:brown"]
    for k, (name, ts) in enumerate((marks or {}).items()):
        for j, x in enumerate(ts):
            if start_ms <= x <= end_ms:
                for a in ax:
                    a.axvline(x, color=colors[k % len(colors)], lw=1.2 if k == 0 else 0.9,
                              ls="-" if k == 0 else "--",
                              label=name if (j == 0 and a is ax[0]) else None)
    for k, (name, sp) in enumerate((spans or {}).items()):
        for j, (s, e) in enumerate(sp):
            ax[1].axvspan(s, e, color=colors[(k + 3) % len(colors)], alpha=0.15,
                          label=name if j == 0 else None)
    if marks:
        ax[0].legend(loc="upper right", fontsize=7)
    fig.suptitle(title)
    fig.tight_layout()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90)
    plt.close(fig)
    return out

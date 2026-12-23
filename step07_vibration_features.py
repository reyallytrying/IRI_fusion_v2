"""
step07_vibration_features.py  -  Stage 4a: vibration features per daytime segment
==================================================================================
All vibration features come from the Class 3 phone readings aligned in step 6.
Class 1 has no vibration signal; it supplies the IRI labels, images and road
attributes, which are joined in step 9.

One row per (location, lane, daytime segment) at 10 m and at 100 m. Readings from
every matched run that drove the segment are pooled; FFT and wavelet stretches are
never joined across runs or across recording gaps.

Features (from the gravity-free magnitude amag_dyn unless stated):
  time domain  mean, std, rms, max, min, median, absmean, absmax, absmedian, p2p, skew, kurt
  per axis     std and rms of x_dyn, y_dyn, z_dyn
  frequency    stretches with no gap > 150 ms -> resampled to 25 Hz -> 64-sample Hann frames
               -> FFT; band energy 1-3, 3-6, 6-12 Hz (absolute and share), centroid, dominant freq
  wavelet      2-level Haar DWT energies A2 (<3 Hz), D2 (3-6 Hz), D1 (6-12 Hz)
  context      mean speed (m/s), speed quality ratio (share >= 10 km/h), readings,
               low-sample flag (< 8 readings), median alignment_error_m, runs, sessions

Input : output/class3_aligned.parquet   (step 6)
Output: output/vib_features_10m.parquet, output/vib_features_100m.parquet

Run:   python step07_vibration_features.py
Needs: numpy, pandas, pyarrow, scipy, PyWavelets
"""

import os

import numpy as np
import pandas as pd
import pywt
from scipy.stats import kurtosis, skew

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
OUT_DIR = "output"
IN_ALIGNED = os.path.join(OUT_DIR, "class3_aligned.parquet")

FS = 25.0                      # resampling rate (Hz) for frequency and wavelet features
MAX_GAP_MS = 150.0             # a longer gap ends a contiguous stretch
MIN_CHUNK_SAMPLES = 6          # shorter stretches are too short for an FFT
MIN_CHUNK_S = 0.2
NFFT = 64                      # frame length: 64 samples = 2.56 s at 25 Hz
BANDS = [(1, 3), (3, 6), (6, 12)]
WAVELET, LEVEL = "haar", 2
SPEED_QUALITY_KMH = 10.0
MIN_READINGS = 8
FREQS = np.fft.rfftfreq(NFFT, 1 / FS)          # 0, 0.39, ... 12.5 Hz
HANN = np.hanning(NFFT)


# ----------------------------------------------------------------------------
# Feature blocks
# ----------------------------------------------------------------------------
def time_features(x):
    a = np.abs(x)
    sd = x.std()
    return {
        "mag_mean": x.mean(), "mag_std": sd, "mag_rms": np.sqrt(np.mean(x ** 2)),
        "mag_max": x.max(), "mag_min": x.min(), "mag_median": np.median(x),
        "mag_absmean": a.mean(), "mag_absmax": a.max(), "mag_absmedian": np.median(a),
        "mag_p2p": x.max() - x.min(),
        "mag_skew": float(skew(x)) if sd > 0 and len(x) > 2 else np.nan,
        "mag_kurt": float(kurtosis(x)) if sd > 0 and len(x) > 3 else np.nan,   # excess kurtosis (normal = 0)
    }


def axis_features(g):
    out = {}
    for c in ("x", "y", "z"):
        v = g[f"{c}_dyn"].dropna().to_numpy()
        out[f"{c}_std"] = v.std() if len(v) else np.nan
        out[f"{c}_rms"] = np.sqrt(np.mean(v ** 2)) if len(v) else np.nan
    return out


def contiguous_chunks(g):
    """Yield amag_dyn resampled to 25 Hz for each stretch with no gap > 150 ms,
    never crossing from one run to another."""
    for _, r in g.groupby("run_id", sort=False):
        r = r.sort_values("t")
        t, x = r.t.to_numpy(), r.amag_dyn.to_numpy()
        ok = ~np.isnan(x)
        t, x = t[ok], x[ok]
        if len(t) < MIN_CHUNK_SAMPLES:
            continue
        cut = np.where(np.diff(t) * 1000 > MAX_GAP_MS)[0] + 1
        for tt, xx in zip(np.split(t, cut), np.split(x, cut)):
            if len(tt) >= MIN_CHUNK_SAMPLES and tt[-1] - tt[0] >= MIN_CHUNK_S:
                grid = np.arange(tt[0], tt[-1], 1 / FS)
                yield np.interp(grid, tt, xx)


def frames(chunk):
    """Split a chunk into 64-sample frames with 50 % overlap; a short chunk is one zero-padded frame."""
    if len(chunk) <= NFFT:
        yield chunk
        return
    for s in range(0, len(chunk) - NFFT + 1, NFFT // 2):
        yield chunk[s:s + NFFT]


def frequency_features(chunks):
    P, nfr = np.zeros(len(FREQS)), 0
    for c in chunks:
        for f in frames(c):
            w = np.hanning(len(f)) if len(f) < NFFT else HANN
            spec = np.fft.rfft((f - f.mean()) * w, NFFT)
            P += np.abs(spec) ** 2 / np.sum(w ** 2)            # power, normalised by the window
            nfr += 1
    out = {"fft_frames": nfr}
    if nfr == 0 or P[1:].sum() <= 0:
        for lo, hi in BANDS:
            out[f"mag_band_{lo}_{hi}_energy"] = np.nan
            out[f"mag_band_{lo}_{hi}_share"] = np.nan
        out["mag_spec_centroid"] = out["mag_dom_freq"] = np.nan
        return out
    P = P / nfr                                                # average spectrum per frame
    tot = P[1:].sum()                                          # exclude 0 Hz
    for lo, hi in BANDS:
        m = (FREQS >= lo) & (FREQS < hi)
        out[f"mag_band_{lo}_{hi}_energy"] = float(P[m].sum())
        out[f"mag_band_{lo}_{hi}_share"] = float(P[m].sum() / tot)
    out["mag_spec_centroid"] = float((FREQS[1:] * P[1:]).sum() / tot)
    out["mag_dom_freq"] = float(FREQS[1:][np.argmax(P[1:])])
    return out


def wavelet_features(chunks):
    names = [f"A{LEVEL}"] + [f"D{LEVEL - i}" for i in range(LEVEL)]       # A2, D2, D1
    e, n = np.zeros(len(names)), 0
    for c in chunks:
        if len(c) < 2 ** LEVEL:
            continue
        co = pywt.wavedec(c - c.mean(), WAVELET, level=LEVEL)
        e += [np.sum(k ** 2) for k in co]
        n += len(c)
    return {f"mag_dwt_{nm}_energy": (float(v / n) if n else np.nan) for nm, v in zip(names, e)}


def segment_row(g):
    x = g.amag_dyn.dropna().to_numpy()
    row = {
        "n_readings": len(g),
        "low_sample_flag": len(g) < MIN_READINGS,
        "n_runs": g.run_id.nunique(), "n_sessions": g.session_id.nunique(),
        "speed_mean_ms": g.speed_ms.mean(),
        "speed_quality_ratio": float((g.speed_kmh >= SPEED_QUALITY_KMH).mean()),
        "alignment_error_m": g.alignment_error_m.median(),
    }
    if len(x) >= 2:
        row.update(time_features(x))
    row.update(axis_features(g))
    chunks = list(contiguous_chunks(g))
    row.update(frequency_features(chunks))
    row.update(wavelet_features(chunks))
    return row


def build(aligned, size):
    seg_col, valid_col = f"seg_end_{size}m", f"seg{size}_valid"
    keys = ["survey", "location", "lane", seg_col]
    rows = []
    for k, g in aligned.groupby(keys, sort=True):
        r = dict(zip(["survey", "location", "lane", "seg_end"], k))
        r["seg_valid"] = bool(g[valid_col].iloc[0])
        if "vehicletype" in g.columns:
            r["vehicles"] = ", ".join(sorted(g.vehicletype.dropna().astype(str).unique()))
        r.update(segment_row(g))
        rows.append(r)
    df = pd.DataFrame(rows)
    df.insert(4, "segment_m", size)
    return df


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    if not os.path.exists(IN_ALIGNED):
        raise FileNotFoundError(f"{IN_ALIGNED} not found - run step06_align.py first")
    aligned = pd.read_parquet(IN_ALIGNED)

    line = "-" * 84
    print(line)
    print("STAGE 4a - vibration features per daytime segment (Class 3 phone only)")
    print(line)
    print(f"Aligned readings: {len(aligned):,} from {aligned.run_id.nunique()} runs, "
          f"{aligned.session_id.nunique()} sessions, {aligned.survey.nunique()} lanes")

    for size in (10, 100):
        f = build(aligned, size)
        path = os.path.join(OUT_DIR, f"vib_features_{size}m.parquet")
        f.to_parquet(path, index=False)
        feat = [c for c in f.columns if c.startswith(("mag_", "x_", "y_", "z_"))]
        print(f"\n{size} m: {len(f):,} segments ({int(f.seg_valid.sum()):,} with a valid IRI label), "
              f"{len(feat)} vibration features")
        print(f"   readings per segment : median {f.n_readings.median():.0f} "
              f"[{f.n_readings.min()} - {f.n_readings.max()}]; "
              f"low-sample (< {MIN_READINGS}): {int(f.low_sample_flag.sum())}")
        print(f"   runs per segment     : median {f.n_runs.median():.0f}, max {f.n_runs.max()}")
        print(f"   mean speed           : median {f.speed_mean_ms.median():.1f} m/s "
              f"({3.6 * f.speed_mean_ms.median():.0f} km/h); speed quality ratio median "
              f"{f.speed_quality_ratio.median():.2f}")
        print(f"   alignment error      : median {f.alignment_error_m.median():.2f} m")
        print(f"   FFT frames/segment   : median {f.fft_frames.median():.0f}; "
              f"segments with no FFT stretch: {int((f.fft_frames == 0).sum())}")
        print(f"   RMS |a|_dyn          : median {f.mag_rms.median():.3f} m/s^2")
        print(f"   dominant frequency   : median {f.mag_dom_freq.median():.2f} Hz; "
              f"band shares 1-3/3-6/6-12 Hz = {f.mag_band_1_3_share.median():.2f}/"
              f"{f.mag_band_3_6_share.median():.2f}/{f.mag_band_6_12_share.median():.2f}")
        nan = f[feat].isna().mean().sort_values(ascending=False)
        if nan.iloc[0] > 0:
            print(f"   most-missing features: " + ", ".join(f"{c} {100 * v:.0f}%" for c, v in nan.head(3).items()))
        print(f"   saved {path}")
    print(line)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    main()

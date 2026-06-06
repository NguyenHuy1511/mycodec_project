import numpy as np


def hz_to_bark(f_hz):
    is_scalar = np.isscalar(f_hz)
    f = np.asarray(f_hz, dtype=np.float64)
    bark = 13.0 * np.arctan(0.00076 * f) + 3.5 * np.arctan((f / 7500.0) ** 2)
    return float(bark) if is_scalar else bark


def ath_db(f_hz, f_min_hz=20.0):
    is_scalar = np.isscalar(f_hz)
    f = np.asarray(f_hz, dtype=np.float64)
    f = np.maximum(f, f_min_hz)
    fk = f / 1000.0

    ath = ( 3.64 * fk ** (-0.8)
        - 6.5 * np.exp(-0.6 * (fk - 3.3) ** 2)
        + 1e-3 * fk ** 4
    )
    return float(ath) if is_scalar else ath


def find_tonal_peaks(
    X_db,
    freqs_hz,
    ath_margin_db=6.0,
    local_prominence_db=1.0,
):
    X_db = np.asarray(X_db, dtype=np.float64)
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    if X_db.ndim != 1 or freqs_hz.ndim != 1 or X_db.size != freqs_hz.size:
        raise ValueError("X_db and freqs_hz must be 1-D arrays with the same length")
    if X_db.size < 3:
        return np.array([], dtype=int)

    ath = ath_db(freqs_hz)
    peaks = []
    for k in range(1, X_db.size - 1):
        if X_db[k] <= X_db[k - 1] or X_db[k] <= X_db[k + 1]:
            continue
        if (X_db[k] - X_db[k - 1] < local_prominence_db) or (
            X_db[k] - X_db[k + 1] < local_prominence_db
        ):
            continue
        if X_db[k] < ath[k] + ath_margin_db:
            continue
        peaks.append(k)

    return np.asarray(peaks, dtype=int)


def spreading_function_db(delta_bark):
    is_scalar = np.isscalar(delta_bark)
    dz = np.asarray(delta_bark, dtype=np.float64)
    sf = 15.81 + 7.5 * (dz + 0.474) - 17.5 * np.sqrt(1.0 + (dz + 0.474) ** 2)
    return float(sf) if is_scalar else sf


def masking_curve_from_peak(peak_level_db, peak_bark, bark_axis):
    dz = np.asarray(bark_axis, dtype=np.float64) - float(peak_bark)
    return float(peak_level_db) + spreading_function_db(dz)


def psychoacoustic_threshold(
    X_db,
    freqs_hz,
    ath_margin_db=6.0,
    local_prominence_db=1.0,
):
    """
    Combine ATH + tonal-mask spreading to build masking threshold T[k] in dB.
    """
    X_db = np.asarray(X_db, dtype=np.float64)
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)
    if X_db.ndim != 1 or freqs_hz.ndim != 1 or X_db.size != freqs_hz.size:
        raise ValueError("X_db and freqs_hz must be 1-D arrays with the same length")

    bark_axis = hz_to_bark(freqs_hz)
    threshold = ath_db(freqs_hz).copy()

    peak_idx = find_tonal_peaks(
        X_db,
        freqs_hz,
        ath_margin_db=ath_margin_db,
        local_prominence_db=local_prominence_db,
    )
    for k in peak_idx:
        mask_curve = masking_curve_from_peak(X_db[k], bark_axis[k], bark_axis)
        threshold = np.maximum(threshold, mask_curve)

    return threshold, peak_idx


def plot_spectrum_and_threshold(
    X_db,
    T_db,
    freqs_hz,
    peak_idx=None,
    output_path="psychoacoustic_threshold_frame1.png",
):
    """
    Plot X[k] and masking threshold T[k] on the same figure and save as PNG.
    """
    import os
    import tempfile
    from pathlib import Path

    # Force a writable Matplotlib config directory.
    mpl_dir = Path(tempfile.gettempdir()) / "mplconfig_audio_codec"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    X_db = np.asarray(X_db, dtype=np.float64)
    T_db = np.asarray(T_db, dtype=np.float64)
    freqs_hz = np.asarray(freqs_hz, dtype=np.float64)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(freqs_hz, X_db, label="X[k] (MDCT magnitude)", lw=1.2, color="#1f77b4")
    ax.plot(freqs_hz, T_db, label="T[k] (Masking threshold)", lw=2.0, color="#d62728")

    if peak_idx is not None and len(peak_idx) > 0:
        peak_idx = np.asarray(peak_idx, dtype=int)
        ax.scatter(
            freqs_hz[peak_idx],
            X_db[peak_idx],
            s=18,
            c="#2ca02c",
            label="Tonal peaks",
            zorder=3,
        )

    ax.set_title("Psychoacoustic Check: X[k] vs T[k]")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Level (dB)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def build_demo_time_frame(N=512, sample_rate=48000):
    """
    Build one 2N-sample time-domain frame with mixed tones + light noise.
    """
    t = np.arange(2 * N, dtype=np.float64) / float(sample_rate)
    frame = (
        0.95 * np.sin(2 * np.pi * 1000.0 * t)
        + 0.60 * np.sin(2 * np.pi * 3200.0 * t)
        + 0.35 * np.sin(2 * np.pi * 7000.0 * t)
    )
    rng = np.random.default_rng(0)
    frame += 0.01 * rng.standard_normal(frame.shape)
    return frame


def mdct_spectrum_db_from_frame(frame, N):
    """
    Compute X[k] (dB) from a time-domain frame using MDCT.
    """
    from MDCT import mdct

    X = mdct(frame, N)
    X_db = 20.0 * np.log10(np.abs(X) + 1e-12)
    return X, X_db


if __name__ == "__main__":
    test_freqs = np.array([20, 100, 1000, 3000, 8000, 16000], dtype=np.float64)
    print("f (Hz):", test_freqs)
    print("Bark:", np.round(hz_to_bark(test_freqs), 3))
    print("ATH (dB SPL):", np.round(ath_db(test_freqs), 2))

    # MDCT frame demo (real pipeline input for phase 2 check)
    N = 512
    sr = 48000
    freqs = (np.arange(N, dtype=np.float64) + 0.5) * sr / (2 * N)
    frame = build_demo_time_frame(N=N, sample_rate=sr)
    _, X_db = mdct_spectrum_db_from_frame(frame, N)

    peak_idx = find_tonal_peaks(X_db, freqs, ath_margin_db=6.0, local_prominence_db=1.0)
    print("Detected peak bins:", peak_idx[:20], f"(total={peak_idx.size})")
    if peak_idx.size > 0:
        print("Peak freqs (Hz):", np.round(freqs[peak_idx[:10]], 1))

    # quick spreading function demo
    dz_demo = np.array([-6, -3, -1, 0, 1, 3, 6], dtype=np.float64)
    print("delta Bark:", dz_demo)
    print("SF(dB):", np.round(spreading_function_db(dz_demo), 2))

    # full threshold demo
    T_db, peaks = psychoacoustic_threshold(
        X_db, freqs, ath_margin_db=6.0, local_prominence_db=1.0
    )
    print("Threshold shape:", T_db.shape)
    print("Peaks used for masking:", peaks[:20], f"(total={peaks.size})")
    print("First 8 threshold values (dB):", np.round(T_db[:8], 2))

    fig_path = plot_spectrum_and_threshold(
        X_db,
        T_db,
        freqs,
        peak_idx=peaks,
        output_path="psychoacoustic_threshold_frame1.png",
    )
    print("Saved figure:", fig_path)

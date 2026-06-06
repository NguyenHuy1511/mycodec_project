import numpy as np


def _sine_window(N):
    n = np.arange(2 * N, dtype=np.float64)
    return np.sin(np.pi / (2 * N) * (n + 0.5))


def mdct(frame, N):
    """
    MDCT of one 2N-sample frame, output N coefficients.
    """
    frame = np.asarray(frame, dtype=np.float64)
    if frame.ndim != 1 or frame.size != 2 * N:
        raise ValueError(f"frame must be 1-D with length {2 * N}")

    n = np.arange(2 * N, dtype=np.float64)
    k = np.arange(N, dtype=np.float64)[:, np.newaxis]

    windowed = frame * _sine_window(N)
    kernel = np.cos(np.pi / N * (n + N / 2 + 0.5) * (k + 0.5))
    return kernel @ windowed


def imdct(X, N):
    """
    IMDCT of N coefficients, output one 2N-sample frame.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 1 or X.size != N:
        raise ValueError(f"X must be 1-D with length {N}")

    k = np.arange(N, dtype=np.float64)
    n = np.arange(2 * N, dtype=np.float64)[:, np.newaxis]
    kernel = np.cos(np.pi / N * (n + N / 2 + 0.5) * (k + 0.5))

    # Correct synthesis scaling for TDAC with sine analysis/synthesis window.
    raw = (2.0 / N) * (kernel @ X)
    return raw * _sine_window(N)


def overlap_add(frames, N):
    """
    Overlap-add 2N-sample IMDCT frames with hop size N.
    """
    if not frames:
        return np.array([], dtype=np.float64)

    total = len(frames) * N + N
    out = np.zeros(total, dtype=np.float64)

    for i, frame in enumerate(frames):
        frame = np.asarray(frame, dtype=np.float64)
        if frame.ndim != 1 or frame.size != 2 * N:
            raise ValueError(f"each frame must be 1-D with length {2 * N}")
        out[i * N : i * N + 2 * N] += frame

    # Remove boundary padding region.
    return out[N:-N]


def test_tdac(N=512, num_frames=20, verbose=True):
    """
    Verify TDAC reconstruction without quantization losses.
    """
    np.random.seed(0)
    signal = np.random.randn((num_frames + 1) * N)

    frames_mdct = []
    for i in range(0, len(signal) - 2 * N + 1, N):
        frame = signal[i : i + 2 * N]
        frames_mdct.append(mdct(frame, N))

    frames_imdct = [imdct(X, N) for X in frames_mdct]
    recovered = overlap_add(frames_imdct, N)

    ref = signal[N : N + len(recovered)]
    err = np.max(np.abs(ref - recovered))
    snr = 10 * np.log10(np.mean(ref**2) / (np.mean((ref - recovered) ** 2) + 1e-30))

    if verbose:
        print(f"Max abs error: {err:.2e}")
        print(f"SNR:           {snr:.1f} dB")
        if err < 1e-10:
            print("TDAC PASS")
        else:
            print("TDAC FAIL - check formula/indexing")
    return err < 1e-10


def plot_mdct_spectrum(frame, N, sample_rate, output_path="mdct_spectrum_frame1.png"):
    """
    Plot MDCT magnitude spectrum of one frame and save to a PNG file.
    """
    import os
    from pathlib import Path

    # Keep Matplotlib config in writable project folder on Windows.
    mpl_dir = Path(__file__).resolve().parent / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    import matplotlib.pyplot as plt

    X = mdct(frame, N)
    mag_db = 20 * np.log10(np.abs(X) + 1e-12)
    freqs = (np.arange(N, dtype=np.float64) + 0.5) * sample_rate / (2 * N)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(freqs, mag_db, color="#1f77b4", lw=1.3)
    ax.set_title("MDCT Spectrum of One Frame")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude (dB)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def demo_plot_mdct_spectrum(N=512, sample_rate=48000, output_path="mdct_spectrum_frame1.png"):
    """
    Build one synthetic frame (multi-tone) and save its MDCT spectrum.
    """
    t = np.arange(2 * N, dtype=np.float64) / sample_rate
    frame = (
        0.90 * np.sin(2 * np.pi * 1000 * t)
        + 0.55 * np.sin(2 * np.pi * 3200 * t)
        + 0.35 * np.sin(2 * np.pi * 7000 * t)
    )
    return plot_mdct_spectrum(frame, N, sample_rate, output_path=output_path)


if __name__ == "__main__":
    tdac_ok = test_tdac(N=512)
    png_path = demo_plot_mdct_spectrum(
        N=512,
        sample_rate=48000,
        output_path="mdct_spectrum_frame1.png",
    )
    print(f"Saved MDCT spectrum: {png_path}")
    if not tdac_ok:
        raise SystemExit(1)

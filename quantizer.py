import numpy as np


def snr_db(reference, estimate, eps=1e-30):
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.shape != estimate.shape:
        raise ValueError("reference and estimate must have the same shape")
    num = np.mean(reference**2)
    den = np.mean((reference - estimate) ** 2) + eps
    return 10.0 * np.log10(num / den)


def power_db_from_mdct(X, eps=1e-12):
    X = np.asarray(X, dtype=np.float64)
    return 10.0 * np.log10(np.abs(X) ** 2 + eps)


def compute_smr_db(P_db, T_db):
    P_db = np.asarray(P_db, dtype=np.float64)
    T_db = np.asarray(T_db, dtype=np.float64)
    if P_db.ndim != 1 or T_db.ndim != 1 or P_db.size != T_db.size:
        raise ValueError("P_db and T_db must be 1-D arrays with the same length")
    return P_db - T_db


def allocate_bits_greedy(
    SMR_db,
    total_bits,
    max_bits=16,
    active_threshold_db=0.0,
    spend_all=True,
    importance=None,
):
    SMR_db = np.asarray(SMR_db, dtype=np.float64)
    if SMR_db.ndim != 1:
        raise ValueError("SMR_db must be 1-D")
    if total_bits < 0:
        raise ValueError("total_bits must be >= 0")
    if max_bits <= 0:
        raise ValueError("max_bits must be > 0")

    if importance is None:
        importance = np.ones_like(SMR_db, dtype=np.float64)
    else:
        importance = np.asarray(importance, dtype=np.float64)
        if importance.ndim != 1 or importance.size != SMR_db.size:
            raise ValueError("importance must be 1-D with same length as SMR_db")
    importance = np.maximum(importance, 1e-20)

    bits = np.zeros(SMR_db.size, dtype=np.int32)
    spent = 0

    for _ in range(int(total_bits)):
        quant_snr_db = 6.02 * bits + 1.76
        deficit_db = SMR_db - quant_snr_db

        # Primary phase: allocate by psychoacoustic deficit on active bands.
        deficit_db[SMR_db <= active_threshold_db] = -np.inf
        deficit_db[bits >= max_bits] = -np.inf

        idx = int(np.argmax(deficit_db))
        use_deficit = np.isfinite(deficit_db[idx]) and (deficit_db[idx] > 0.0)

        if not use_deficit:
            if not spend_all:
                break

            # Fallback phase: keep spending budget where power is still largest.
            # Each extra bit reduces quantization noise by ~6.02 dB.
            rd_priority = 10.0 * np.log10(importance) - 6.02 * bits
            rd_priority[bits >= max_bits] = -np.inf
            idx = int(np.argmax(rd_priority))
            if not np.isfinite(rd_priority[idx]):
                break

        bits[idx] += 1
        spent += 1

    return bits, spent


def quantize_per_band(X, bits, x_max=None, eps=1e-12):
    """
    Quantize each MDCT band with its own bit depth.

    Delta[k] = 2*x_max[k] / (2^bits[k] - 1), for bits[k] > 0
    Q[k] = round(X[k] / Delta[k]), then clipped to signed range.
    """
    X = np.asarray(X, dtype=np.float64)
    bits = np.asarray(bits, dtype=np.int32)
    if X.ndim != 1 or bits.ndim != 1 or X.size != bits.size:
        raise ValueError("X and bits must be 1-D arrays with the same length")
    if np.any(bits < 0):
        raise ValueError("bits must be >= 0")
    if np.any(bits > 62):
        raise ValueError("bits > 62 are not supported safely with int64 quant codes")

    if x_max is None:
        x_max = np.maximum(np.abs(X), eps)
    else:
        x_max = np.asarray(x_max, dtype=np.float64)
        if x_max.ndim != 1 or x_max.size != X.size:
            raise ValueError("x_max must be 1-D with same length as X")
        x_max = np.maximum(np.abs(x_max), eps)

    Q = np.zeros(X.size, dtype=np.int64)
    delta = np.zeros(X.size, dtype=np.float64)
    mask = bits > 0

    if np.any(mask):
        levels = np.power(2.0, bits[mask]) - 1.0
        delta[mask] = 2.0 * x_max[mask] / levels

        q_real = X[mask] / delta[mask]
        q_abs_max = np.power(2.0, bits[mask] - 1)
        q_min = -q_abs_max
        q_max = q_abs_max - 1.0
        Q[mask] = np.clip(np.round(q_real), q_min, q_max).astype(np.int64)

    return Q, delta, x_max


def dequantize_per_band(Q, bits, x_max, eps=1e-12):
    Q = np.asarray(Q, dtype=np.int64)
    bits = np.asarray(bits, dtype=np.int32)
    x_max = np.asarray(x_max, dtype=np.float64)

    if Q.ndim != 1 or bits.ndim != 1 or x_max.ndim != 1:
        raise ValueError("Q, bits, x_max must be 1-D arrays")
    if not (Q.size == bits.size == x_max.size):
        raise ValueError("Q, bits, x_max must have the same length")
    if np.any(bits < 0):
        raise ValueError("bits must be >= 0")
    if np.any(bits > 62):
        raise ValueError("bits > 62 are not supported safely with int64 quant codes")

    x_max = np.maximum(np.abs(x_max), eps)
    X_hat = np.zeros(Q.size, dtype=np.float64)
    delta = np.zeros(Q.size, dtype=np.float64)
    mask = bits > 0

    if np.any(mask):
        levels = np.power(2.0, bits[mask]) - 1.0
        delta[mask] = 2.0 * x_max[mask] / levels
        X_hat[mask] = Q[mask].astype(np.float64) * delta[mask]

    return X_hat, delta


def roundtrip_1_frame_no_huffman(
    frame,
    sample_rate,
    N,
    total_bits=1024,
    max_bits=16,
    ath_margin_db=6.0,
    local_prominence_db=1.0,
):
    """
    End-to-end test for one frame without Huffman:
    frame -> MDCT -> psychoacoustic -> bit allocation -> quant/dequant -> IMDCT
    """
    from MDCT import imdct, mdct
    from PsychoacousticModel import psychoacoustic_threshold

    frame = np.asarray(frame, dtype=np.float64)
    if frame.ndim != 1 or frame.size != 2 * N:
        raise ValueError(f"frame must be 1-D with length {2*N}")

    X = mdct(frame, N)
    P_db = power_db_from_mdct(X)
    freqs = (np.arange(N, dtype=np.float64) + 0.5) * sample_rate / (2 * N)
    T_db, peak_idx = psychoacoustic_threshold(
        P_db,
        freqs,
        ath_margin_db=ath_margin_db,
        local_prominence_db=local_prominence_db,
    )
    SMR_db = compute_smr_db(P_db, T_db)
    importance = np.abs(X) ** 2 + 1e-20
    bits, spent = allocate_bits_greedy(
        SMR_db,
        total_bits=total_bits,
        max_bits=max_bits,
        active_threshold_db=0.0,
        spend_all=True,
        importance=importance,
    )

    Q, delta_q, x_max = quantize_per_band(X, bits)
    X_hat, delta_dq = dequantize_per_band(Q, bits, x_max)

    # Reference synthesis without quantization to isolate quantization effect.
    y_ref = imdct(X, N)
    y_hat = imdct(X_hat, N)

    metrics = {
        "peaks": int(peak_idx.size),
        "bits_spent": int(spent),
        "active_bands": int(np.sum(bits > 0)),
        "bits_max": int(bits.max()) if bits.size else 0,
        "snr_mdct_db": float(snr_db(X, X_hat)),
        "snr_time_vs_ref_db": float(snr_db(y_ref, y_hat)),
        "delta_match": bool(np.allclose(delta_q, delta_dq)),
    }
    payload = {
        "X": X,
        "X_hat": X_hat,
        "Q": Q,
        "bits": bits,
        "x_max": x_max,
        "T_db": T_db,
        "SMR_db": SMR_db,
        "y_ref": y_ref,
        "y_hat": y_hat,
        "metrics": metrics,
    }
    return payload


def evaluate_snr_vs_total_bits(
    frame,
    sample_rate,
    N,
    total_bits_list,
    max_bits=64,
    ath_margin_db=6.0,
    local_prominence_db=1.0,
):
    """
    Sweep total_bits/frame and collect SNR metrics.
    """
    results = []
    for total_bits in total_bits_list:
        rt = roundtrip_1_frame_no_huffman(
            frame=frame,
            sample_rate=sample_rate,
            N=N,
            total_bits=int(total_bits),
            max_bits=max_bits,
            ath_margin_db=ath_margin_db,
            local_prominence_db=local_prominence_db,
        )
        m = rt["metrics"]
        results.append(
            {
                "total_bits": int(total_bits),
                "bits_spent": int(m["bits_spent"]),
                "active_bands": int(m["active_bands"]),
                "snr_mdct_db": float(m["snr_mdct_db"]),
                "snr_time_vs_ref_db": float(m["snr_time_vs_ref_db"]),
            }
        )

    snr_series = np.array([r["snr_time_vs_ref_db"] for r in results], dtype=np.float64)
    monotonic_non_decreasing = bool(np.all(np.diff(snr_series) >= -1e-9))
    return results, monotonic_non_decreasing


if __name__ == "__main__":
    from PsychoacousticModel import (
        build_demo_time_frame,
        mdct_spectrum_db_from_frame,
        psychoacoustic_threshold,
    )

    N = 512
    sr = 48000
    frame = build_demo_time_frame(N=N, sample_rate=sr)

    X, X_db = mdct_spectrum_db_from_frame(frame, N)
    freqs = (np.arange(N, dtype=np.float64) + 0.5) * sr / (2 * N)
    T_db, peaks = psychoacoustic_threshold(X_db, freqs)

    # Option A: use power from X directly
    P_db = power_db_from_mdct(X)
    SMR_db = compute_smr_db(P_db, T_db)

    importance = np.abs(X) ** 2 + 1e-20
    bits, spent = allocate_bits_greedy(
        SMR_db,
        total_bits=1024,
        max_bits=16,
        active_threshold_db=0.0,
        spend_all=True,
        importance=importance,
    )
    Q, delta_q, x_max = quantize_per_band(X, bits)
    X_hat, delta_dq = dequantize_per_band(Q, bits, x_max)
    snr_mdct = 10.0 * np.log10(
        np.mean(X**2) / (np.mean((X - X_hat) ** 2) + 1e-30)
    )

    print("Detected tonal peaks:", peaks.size)
    print("SMR shape:", SMR_db.shape)
    print("Bits spent:", spent)
    print("Bits min/max:", int(bits.min()), int(bits.max()))
    print("Top 12 bands by bits:", np.argsort(bits)[-12:][::-1])
    print("Top 12 bit values:", bits[np.argsort(bits)[-12:][::-1]])
    print("MDCT-domain SNR after quant/dequant (dB):", round(float(snr_mdct), 2))
    print("Delta match check:", bool(np.allclose(delta_q, delta_dq)))

    rt = roundtrip_1_frame_no_huffman(
        frame=frame,
        sample_rate=sr,
        N=N,
        total_bits=1024,
        max_bits=16,
    )
    print("----- Roundtrip 1 frame (no Huffman) -----")
    for k, v in rt["metrics"].items():
        print(f"{k}: {v}")

    budgets = [8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320]
    sweep, monotonic = evaluate_snr_vs_total_bits(
        frame=frame,
        sample_rate=sr,
        N=N,
        total_bits_list=budgets,
        max_bits=16,
    )
    print("----- SNR vs total_bits/frame -----")
    print(" total_bits | spent | active | SNR_time(dB)")
    for row in sweep:
        print(
            f"{row['total_bits']:10d} |"
            f" {row['bits_spent']:5d} |"
            f" {row['active_bands']:6d} |"
            f" {row['snr_time_vs_ref_db']:11.4f}"
        )
    print("Monotonic SNR increase:", monotonic)

import argparse
import struct
import time
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

from MDCT      import imdct, overlap_add
from quantizer import dequantize_per_band
from huffman   import (decode as huff_decode, rebuild_tree,
                       deserialize_codebook, unpack_bits)
from bitstream import (MAGIC, SYNC_WORD, N_DEFAULT, _crc16,
                       encode_wav, decode_to_wav)

#CORE DECODER

def decode_mycodec(input_path: str,
                   verbose: bool = True) -> tuple[np.ndarray, int, dict]:
    t0  = time.perf_counter()
    raw = Path(input_path).read_bytes()

    #File Header
    if raw[:8] != MAGIC:
        raise ValueError(f"Không phải file .mycodec hợp lệ (magic sai): {raw[:8]!r}")

    sr, N, n_frames = struct.unpack_from(">IHI", raw, 8)
    offset = 18
    duration_est = n_frames * N / sr

    if verbose:
        print("─" * 58)
        print("  [1] FILE HEADER")
        print(f"      Magic       : {MAGIC.decode()}")
        print(f"      Sample rate : {sr} Hz")
        print(f"      N (nửa frame): {N}")
        print(f"      Số frame    : {n_frames}")
        print(f"      Thời lượng  : ~{duration_est:.2f}s")
        print(f"      Kích thước  : {len(raw):,} bytes")
    reconstructed_frames: list[np.ndarray] = []

    frame_stats = {
        "crc_errors":   0,
        "bits_nonzero": [],
        "unique_syms":  [],
        "q_range":      [],
    }

    if verbose:
        print("\n  [2] GIẢI MÃ TỪNG FRAME")
        print(f"      {'Frame':>6}  {'NonZero':>8}  {'UniqueQ':>8}"
              f"  {'Q range':>14}  {'CRC':>5}")
        print(f"      {'─'*6}  {'─'*8}  {'─'*8}  {'─'*14}  {'─'*5}")

    for fi in range(n_frames):
        sync, = struct.unpack_from(">H", raw, offset)
        if sync != SYNC_WORD:
            raise ValueError(
                f"Frame {fi}: sync sai tại offset {offset} "
                f"(0x{sync:04X} != 0x{SYNC_WORD:04X})")
        offset += 2

        frame_len, = struct.unpack_from(">I", raw, offset); offset += 4
        payload_start = offset

        N_f, = struct.unpack_from(">H", raw, offset); offset += 2

        #Scale factors
        x_max = np.array(
            struct.unpack_from(f">{N_f}f", raw, offset),
            dtype=np.float64); offset += N_f * 4

        #Bit allocation
        bits = np.array(
            struct.unpack_from(f">{N_f}B", raw, offset),
            dtype=np.int32); offset += N_f

        #Codebook
        cb_len, = struct.unpack_from(">H", raw, offset); offset += 2
        codebook, consumed = deserialize_codebook(raw, offset)
        assert consumed == cb_len, \
            f"Frame {fi}: codebook len mismatch {consumed} != {cb_len}"
        offset += cb_len

        #Huffman data
        n_bits, = struct.unpack_from(">I", raw, offset); offset += 4
        n_huff_bytes = (n_bits + 7) // 8
        huff_raw = raw[offset: offset + n_huff_bytes]; offset += n_huff_bytes

        #CRC
        crc_calc = _crc16(raw[payload_start: offset])
        crc_read, = struct.unpack_from(">H", raw, offset); offset += 2
        crc_ok = (crc_calc == crc_read)
        if not crc_ok:
            frame_stats["crc_errors"] += 1

        #Huffman decode
        enc_bits = unpack_bits(huff_raw, n_bits)
        root     = rebuild_tree(codebook)
        Q        = np.array(huff_decode(enc_bits, root), dtype=np.int64)

        #Dequantize
        X_hat, _ = dequantize_per_band(Q, bits, x_max)

        #IMDCT
        reconstructed_frames.append(imdct(X_hat, N_f))

        nz = int((bits > 0).sum())
        uq = len(codebook)
        qlo, qhi = int(Q.min()), int(Q.max())
        frame_stats["bits_nonzero"].append(nz)
        frame_stats["unique_syms"].append(uq)
        frame_stats["q_range"].append((qlo, qhi))

        if verbose and (fi % max(1, n_frames // 8) == 0 or fi == n_frames - 1):
            crc_str = "✓" if crc_ok else "✗ERR"
            print(f"      {fi:>6}  {nz:>8}  {uq:>8}"
                  f"  [{qlo:6d},{qhi:6d}]  {crc_str:>5}")

    #Overlap-Add
    if verbose:
        print(f"\n  [3] OVERLAP-ADD  ({len(reconstructed_frames)} frames × 2N={2*N} mẫu)")

    signal = overlap_add(reconstructed_frames, N)
    signal = signal[:-N] if len(signal) > N else signal

    #Clip
    clipped = int(np.sum(np.abs(signal) > 1.0))
    signal  = np.clip(signal, -1.0, 1.0)

    t_elapsed = time.perf_counter() - t0
    duration  = len(signal) / sr

    if verbose:
        print(f"      Tín hiệu ra : {len(signal)} mẫu  ({duration:.3f}s)")
        print(f"      Clipped     : {clipped} mẫu")

    bna = np.array(frame_stats["bits_nonzero"])
    uqa = np.array(frame_stats["unique_syms"])
    info = {
        "sr":            sr,
        "N":             N,
        "n_frames":      n_frames,
        "duration_s":    round(duration, 3),
        "file_bytes":    len(raw),
        "crc_errors":    frame_stats["crc_errors"],
        "nonzero_mean":  float(bna.mean()),
        "nonzero_max":   int(bna.max()),
        "unique_q_mean": float(uqa.mean()),
        "unique_q_max":  int(uqa.max()),
        "clipped":       clipped,
        "decode_time_s": round(t_elapsed, 3),
    }

    return signal, sr, info

#GHI WAV

def write_wav(signal: np.ndarray, sr: int, output_path: str,
              verbose: bool = True) -> int:
    pcm = (signal * 32767.0).astype(np.int16)
    wav.write(output_path, sr, pcm)
    size = Path(output_path).stat().st_size
    if verbose:
        print(f"\n  [4] GHI WAV")
        print(f"      File    : {Path(output_path).name}")
        print(f"      Kích thước: {size:,} bytes")
        print(f"      {sr} Hz | int16 | mono | {len(signal)/sr:.3f}s")
    return size

#ĐO SNR

def compute_snr(ref_path: str, rec: np.ndarray, sr: int) -> dict:
    sr_ref, raw_ref = wav.read(ref_path)
    if raw_ref.ndim > 1:
        raw_ref = raw_ref[:, 0]
    ref = raw_ref.astype(np.float64)
    if ref.dtype == np.float64 and ref.max() > 1.0:
        ref /= 32768.0

    mn      = min(len(ref), len(rec))
    err     = ref[:mn] - rec[:mn]
    sig_pwr = np.mean(ref[:mn] ** 2)
    nse_pwr = np.mean(err ** 2) + 1e-30
    snr     = 10.0 * np.log10(sig_pwr / nse_pwr)
    max_err = float(np.max(np.abs(err)))

    return {
        "snr_db":     round(snr, 2),
        "max_abs_err": round(max_err, 6),
        "samples_compared": mn,
    }

#  VẼ ĐỒ THỊ

def plot_decoded(signal: np.ndarray, sr: int,
                 ref_path: str = None,
                 output_png: str = "decoder_output.png"):
    import os, tempfile
    mpl_dir = Path(tempfile.gettempdir()) / "mplconfig_decoder"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_ref = ref_path is not None and Path(ref_path).exists()
    n_rows  = 3 if has_ref else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(12, 3.5 * n_rows))
    t = np.arange(len(signal)) / sr

    #Waveform
    ax = axes[0]
    ax.plot(t, signal, lw=0.4, color="#1f77b4", alpha=0.8, label="Decoded")
    if has_ref:
        sr_r, raw_r = wav.read(ref_path)
        ref = raw_r.astype(np.float64)
        if ref.ndim > 1: ref = ref[:, 0]
        if ref.max() > 1.0: ref /= 32768.0
        mn = min(len(ref), len(signal))
        t_r = np.arange(mn) / sr_r
        ax.plot(t_r, ref[:mn], lw=0.4, color="#d62728", alpha=0.5,
                label="Original")
    ax.set_title("Waveform — Decoded Output")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
    ax.set_ylim(-1.1, 1.1); ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.2)

    #Spectrogram
    ax = axes[1]
    ax.specgram(signal, Fs=sr, NFFT=1024, noverlap=512,
                cmap="inferno", vmin=-100, vmax=0)
    ax.set_title("Spectrogram — Decoded")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Frequency (Hz)")

    #Error waveform
    if has_ref:
        mn  = min(len(ref), len(signal))
        err = ref[:mn] - signal[:mn]
        ax  = axes[2]
        ax.plot(np.arange(mn) / sr, err, lw=0.4, color="#2ca02c")
        ax.set_title("Error  =  Original − Decoded  (artifacts)")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude")
        ax.grid(True, alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    print(f"      Saved plot: {output_png}")
    return output_png

#  IN BÁO CÁO TỔNG KẾT

def print_report(info: dict, wav_size: int, snr_info: dict = None):
    print("\n" + "═" * 58)
    print("  KẾT QUẢ GIẢI MÃ")
    print("═" * 58)
    print(f"  Sample rate      : {info['sr']} Hz")
    print(f"  Thời lượng       : {info['duration_s']:.3f}s")
    print(f"  Số frame         : {info['n_frames']}")
    print(f"  Lỗi CRC          : {info['crc_errors']}")
    print(f"  Sub-band nonzero : TB={info['nonzero_mean']:.1f}  max={info['nonzero_max']}")
    print(f"  Unique Q/frame   : TB={info['unique_q_mean']:.1f}  max={info['unique_q_max']}")
    print(f"  Mẫu bị clip      : {info['clipped']}")
    print(f"  Kích thước WAV   : {wav_size:,} bytes")
    print(f"  Thời gian decode : {info['decode_time_s']:.3f}s")
    if snr_info:
        snr = snr_info["snr_db"]
        print(f"\n  SNR              : {snr:.2f} dB  "
              f"{'✓ Tốt (>30dB)' if snr > 30 else '✓ Đạt (>20dB)' if snr > 20 else '△ Có artifact'}")
        print(f"  Max abs error    : {snr_info['max_abs_err']:.6f}")
    print("═" * 58)

#  DEMO

def _demo_full():
    import tempfile, os

    print("═" * 58)
    print("  DECODER — Bài 6 BTL DSP")
    print("  Demo: Encode WAV 5s → .mycodec → Decode → WAV")
    print("═" * 58)

    sr, dur, N = 48_000, 5.0, N_DEFAULT
    t   = np.arange(int(sr * dur)) / sr
    rng = np.random.default_rng(7)
    signal_orig = (
        0.50 * np.sin(2 * np.pi * 262.0 * t)    
      + 0.35 * np.sin(2 * np.pi * 330.0 * t)    
      + 0.30 * np.sin(2 * np.pi * 392.0 * t)    
      + 0.20 * np.sin(2 * np.pi * 784.0 * t)     
      + 0.10 * np.sin(2 * np.pi * 1568.0 * t)    
      + 0.04 * rng.standard_normal(len(t))       
    )
    signal_orig = np.clip(signal_orig / np.max(np.abs(signal_orig)) * 0.9,
                          -1.0, 1.0)

    with tempfile.TemporaryDirectory() as d:
        wav_in    = os.path.join(d, "original_5s.wav")
        mycodec   = os.path.join(d, "encoded.mycodec")
        wav_out   = os.path.join(d, "decoded_5s.wav")
        plot_png  = "decoder_output.png"

        wav.write(wav_in, sr, (signal_orig * 32767).astype(np.int16))

        #ENCODE
        print(f"\n[STEP 1] Encoding → encoded.mycodec  (128 kbps) ...")
        enc_stats = encode_wav(wav_in, mycodec, target_bitrate=128_000,
                               N=N, verbose=False)
        print(f"  {enc_stats['n_frames']} frames  |  "
              f"{enc_stats['codec_bytes']:,} bytes  |  "
              f"{enc_stats['actual_kbps']} kbps")

        #DECODE
        print(f"\n[STEP 2] Decoding  encoded.mycodec → decoded_5s.wav ...")
        signal_dec, sr_dec, info = decode_mycodec(mycodec, verbose=True)

        #GHI WAV
        wav_sz = write_wav(signal_dec, sr_dec, wav_out, verbose=True)

        #SNR
        snr_info = compute_snr(wav_in, signal_dec, sr_dec)

        #ĐỒ THỊ
        print(f"\n  [5] VẼ ĐỒ THỊ → {plot_png}")
        plot_decoded(signal_dec, sr_dec,
                     ref_path=wav_in, output_png=plot_png)

        #BÁO CÁO
        print_report(info, wav_sz, snr_info)

        import shutil
        shutil.copy(wav_out, "decoded_output.wav")
        print(f"\n  ► File nghe được: decoded_output.wav")
        print(f"    ({sr_dec} Hz | int16 | {info['duration_s']}s)")

#  CLI

def main():
    parser = argparse.ArgumentParser(
        description="Decoder .mycodec → WAV  (BTL DSP — Bài 6)",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("input",  nargs="?",
                        help="File .mycodec cần giải mã")
    parser.add_argument("output", nargs="?",
                        help="File WAV đầu ra")
    parser.add_argument("--ref",  default=None,
                        help="WAV gốc để đo SNR (tuỳ chọn)")
    parser.add_argument("--plot", action="store_true",
                        help="Vẽ waveform + spectrogram + error")
    parser.add_argument("--demo", action="store_true",
                        help="Chạy demo nội bộ (tạo file test 5s)")
    parser.add_argument("--quiet", action="store_true",
                        help="Tắt verbose")
    args = parser.parse_args()

    if args.demo or args.input is None:
        _demo_full()
        return

    if args.output is None:
        args.output = Path(args.input).with_suffix(".wav").name

    verbose = not args.quiet
    print(f"\nDecoding: {args.input}  →  {args.output}")

    signal, sr, info = decode_mycodec(args.input, verbose=verbose)
    wav_sz = write_wav(signal, sr, args.output, verbose=verbose)

    snr_info = None
    if args.ref:
        snr_info = compute_snr(args.ref, signal, sr)

    if args.plot:
        png = Path(args.output).with_suffix(".png").name
        print(f"\n  Plotting → {png}")
        plot_decoded(signal, sr, ref_path=args.ref, output_png=png)

    if verbose:
        print_report(info, wav_sz, snr_info)


if __name__ == "__main__":
    main()

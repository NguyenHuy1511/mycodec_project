import argparse
import sys
import struct
from pathlib import Path

import numpy as np
import scipy.io.wavfile as wav

from bitstream import encode_wav, MAGIC, N_DEFAULT
from decoder   import decode_mycodec, write_wav, compute_snr, plot_decoded, print_report
from audio_io  import supported_extensions, audio_info

#SUBCOMMAND: encode

def cmd_encode(args):
    print(f"\n{'═'*56}")
    print(f"  ENCODE: {args.input}  →  {args.output}")
    print(f"{'═'*56}")

    if not Path(args.input).exists():
        print(f"File not existed: {args.input}"); sys.exit(1)

    try:
        info = audio_info(args.input)
        print(f"Format  : {info['ext'].upper().lstrip('.')}")
        print(f"Sample  : {info.get('sr','?')} Hz  |  "
              f"{info.get('n_channels','?')} channel  |  "
              f"{info.get('duration_s','?')}s")
        print(f"  Size    : {info['size_kb']:.1f} KB")
    except Exception as e:
        print(f"metadata can not be read: {e}")

    stats = encode_wav(
        input_path     = args.input,
        output_path    = args.output,
        target_bitrate = args.bitrate,
        N              = args.frame_size,
        verbose        = True,
    )

    print(f"\n  Done")
    print(f"File goc : {stats['wav_bytes']:,} bytes  ({stats['duration_s']:.2f}s)")
    print(f".mycodec : {stats['codec_bytes']:,} bytes")
    print(f"Ratio : {stats['ratio']}x")
    print(f"Bitrate : {stats['actual_kbps']} kbps")

#SUBCOMMAND: decode

def cmd_decode(args):
    print(f"\n{'═'*56}")
    print(f"  DECODE: {args.input}  →  {args.output}")
    print(f"{'═'*56}")

    if not Path(args.input).exists():
        print(f"File not existed: {args.input}"); sys.exit(1)

    signal, sr, info = decode_mycodec(args.input, verbose=True)
    wav_sz = write_wav(signal, sr, args.output, verbose=True)

    snr_info = None
    if args.ref:
        if Path(args.ref).exists():
            snr_info = compute_snr(args.ref, signal, sr)
        else:
            print(f"--ref file not existed: {args.ref}")

    if args.plot:
        png = str(Path(args.output).with_suffix(".png"))
        print(f"\n Drawing graph → {png}")
        plot_decoded(signal, sr, ref_path=args.ref, output_png=png)

    print_report(info, wav_sz, snr_info)
    print(f"\n Done → {args.output}")

#SUBCOMMAND: info

def cmd_info(args):
    path = args.input
    if not Path(path).exists():
        print(f"File not existed: {path}"); sys.exit(1)

    raw = Path(path).read_bytes()
    if raw[:8] != MAGIC:
        print(f"Not valid file"); sys.exit(1)

    sr, N, n_frames = struct.unpack_from(">IHI", raw, 8)
    duration_est    = n_frames * N / sr
    size_kb         = len(raw) / 1024
    bitrate_kbps    = len(raw) * 8 / duration_est / 1000 if duration_est > 0 else 0

    print(f"\n{'═'*56}")
    print(f"  INFO: {Path(path).name}")
    print(f"{'═'*56}")
    print(f"Magic : {MAGIC.decode()}")
    print(f"Sample rate : {sr} Hz")
    print(f"N (half-frame): {N}  (frame = {2*N} mẫu)")
    print(f"Frame number : {n_frames}")
    print(f"Durration : ~{duration_est:.2f}s")
    print(f"Size : {size_kb:.1f} KB  ({len(raw):,} bytes)")
    print(f"Bitrate : ~{bitrate_kbps:.1f} kbps")

#SUBCOMMAND: demo

def cmd_demo(args):
    import tempfile, os, shutil

    print(f"\n{'═'*56}")
    print(f"DEMO — Encode + Decode WAV 5s")
    print(f"{'═'*56}")

    sr, dur, N = 48_000, 5.0, N_DEFAULT
    t   = np.arange(int(sr * dur)) / sr
    rng = np.random.default_rng(7)

    signal = (
        0.50 * np.sin(2 * np.pi * 262.0 * t)
      + 0.35 * np.sin(2 * np.pi * 330.0 * t)
      + 0.30 * np.sin(2 * np.pi * 392.0 * t)
      + 0.20 * np.sin(2 * np.pi * 784.0 * t)
      + 0.04 * rng.standard_normal(len(t))
    )
    signal = np.clip(signal / np.max(np.abs(signal)) * 0.9, -1.0, 1.0)

    with tempfile.TemporaryDirectory() as d:
        wav_in   = os.path.join(d, "demo_input.wav")
        codec_f  = os.path.join(d, "demo.mycodec")
        wav_out  = os.path.join(d, "demo_decoded.wav")

        wav.write(wav_in, sr, (signal * 32767).astype(np.int16))

        print(f"\n[1/3] Encoding (128 kbps) ...")
        enc = encode_wav(wav_in, codec_f, target_bitrate=128_000, verbose=False)
        print(f"  → {enc['n_frames']} frames | {enc['codec_bytes']:,} bytes | {enc['actual_kbps']} kbps")

        print(f"\n[2/3] Decoding ...")
        sig_dec, sr_dec, info = decode_mycodec(codec_f, verbose=False)
        write_wav(sig_dec, sr_dec, wav_out, verbose=False)

        print(f"\n[3/3] Measuring")
        snr = compute_snr(wav_in, sig_dec, sr_dec)

        print(f"\n  SNR       : {snr['snr_db']} dB  "
              f"{'Good' if snr['snr_db'] > 30 else 'Fine' if snr['snr_db'] > 20 else 'Caution'}")
        print(f"Frames : {info['n_frames']}")
        print(f"CRC errors: {info['crc_errors']}")
        print(f"Duration: {info['duration_s']}s")
        print(f"Clip : {info['clipped']} mẫu")

        shutil.copy(wav_in,  "demo_original.wav")
        shutil.copy(codec_f, "demo_encoded.mycodec")
        shutil.copy(wav_out, "demo_decoded.wav")

        plot_decoded(sig_dec, sr_dec, ref_path=wav_in,
                     output_png="demo_plot.png")

    print(f"\n  Saved files:")
    print(f"demo_original.wav— WAV original")
    print(f"demo_encoded.mycodec— File compressed")
    print(f"demo_decoded.wav— WAV decoded")
    print(f"demo_plot.png— Waveform graph + spectrogram")
    print(f"\n{'═'*56}")
    print(f"Done")
    print(f"{'═'*56}")

#SUBCOMMAND: formats

def cmd_formats(_args=None):
    exts = supported_extensions()
    print(f"\n{'═'*56}")
    print(f"Supported format")
    print(f"{'═'*56}")
    print(f"  {'Extension':<10}  Backend")
    print(f"  {'─'*10}  {'─'*30}")
    backends = {
        ".wav":"scipy (built-in)",   ".flac":"soundfile",
        ".aiff":"soundfile",         ".aif":"soundfile",
        ".ogg":"soundfile",          ".au":"soundfile",
        ".caf":"soundfile",          ".rf64":"soundfile",
        ".mp3":"pydub + ffmpeg",     ".m4a":"pydub + ffmpeg",
        ".aac":"pydub + ffmpeg",     ".wma":"pydub + ffmpeg",
        ".opus":"pydub + ffmpeg",    ".mp4":"pydub + ffmpeg",
        ".webm":"pydub + ffmpeg",    ".amr":"pydub + ffmpeg",
    }
    for ext in exts:
        be = backends.get(ext, "?")
        print(f"  {ext:<10}  {be}")
    print(f"\n  Install: pip install soundfile pydub")
    print(f"  ffmpeg  : sudo apt install ffmpeg   (or choco install ffmpeg)")
    print(f"{'═'*56}\n")

#CLI PARSER

def main():
    parser = argparse.ArgumentParser(
        prog="mycodec",
        description="Audio Codec .mycodec — BTL DSP",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ex:
  python main.py encode  song.wav  song.mycodec
  python main.py encode  song.wav  song.mycodec  --bitrate 64000
  python main.py decode  song.mycodec  output.wav
  python main.py decode  song.mycodec  output.wav  --ref song.wav  --plot
  python main.py info    song.mycodec
  python main.py demo
        """)

    sub = parser.add_subparsers(dest="cmd", required=True)

    #encode
    p_enc = sub.add_parser("encode", help="Compress WAV -> .mycodec")
    p_enc.add_argument("input",  help="File WAV input")
    p_enc.add_argument("output", help="File .mycodec output")
    p_enc.add_argument("--bitrate",    type=int, default=128_000,
                       metavar="BPS",  help="Target bitrate (default: 128000)")
    p_enc.add_argument("--frame-size", type=int, default=N_DEFAULT,
                       dest="frame_size", metavar="N",
                       help=f"Half-length frame MDCT (default: {N_DEFAULT})")

    # decode
    p_dec = sub.add_parser("decode", help="Decode .mycodec -> WAV")
    p_dec.add_argument("input",  help="File .mycodec input")
    p_dec.add_argument("output", help="File WAV output")
    p_dec.add_argument("--ref",  default=None,
                       help="WAV gốc để đo SNR (tuỳ chọn)")
    p_dec.add_argument("--plot", action="store_true",
                       help="Lưu đồ thị waveform + spectrogram")

    # info
    p_inf = sub.add_parser("info", help="Info file .mycodec")
    p_inf.add_argument("input", help="File .mycodec")

    # demo
    sub.add_parser("demo", help="Auto demo 5s")

    # formats
    sub.add_parser("formats", help="Liệt kê định dạng âm thanh được hỗ trợ")

    args = parser.parse_args()
    {"encode":  cmd_encode,
     "decode":  cmd_decode,
     "info":    cmd_info,
     "demo":    cmd_demo,
     "formats": cmd_formats}[args.cmd](args)


if __name__ == "__main__":
    main()

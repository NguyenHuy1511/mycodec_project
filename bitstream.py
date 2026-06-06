import struct
import numpy as np
import scipy.io.wavfile as wav
from pathlib import Path

#Module nội bộ
from MDCT               import mdct, imdct, overlap_add
from PsychoacousticModel import psychoacoustic_threshold
from quantizer           import (allocate_bits_greedy, quantize_per_band,
                                dequantize_per_band,
                                power_db_from_mdct, compute_smr_db)
from huffman             import (build_huffman, encode as huff_encode,
                                decode as huff_decode, rebuild_tree,
                                serialize_codebook, deserialize_codebook,
                                pack_bits, unpack_bits, stats as huff_stats)


#HẰNG SỐ

MAGIC      = b"MYCODEC1"
SYNC_WORD  = 0xABCD
N_DEFAULT  = 512
MAX_BITS   = 16

#CRC-16 (CCITT/ISO 3309, 0x1021)

def _crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
    return crc & 0xFFFF

#WRITE FRAME

def write_frame(N_f:        int,
                x_max:      np.ndarray,
                bits:       np.ndarray,
                codebook:   dict,
                enc_bits:   str) -> bytes:

    payload = bytearray()

    #N_f(2B)
    payload += struct.pack(">H", N_f)

    #Scale factors  N_f × float32 (4B)
    x_max_f32 = x_max.astype(np.float32)
    payload += struct.pack(f">{N_f}f", *x_max_f32)

    #Bit allocation N_f*uint8 (1B)
    payload += struct.pack(f">{N_f}B", *bits.astype(np.uint8))

    #Huffman codebook
    cb_bytes = serialize_codebook(codebook)
    payload += struct.pack(">H", len(cb_bytes))   #cb_len (2B)
    payload += cb_bytes

    #Dữ liệu nén Huffman
    huff_bytes, n_bits = pack_bits(enc_bits)
    payload += struct.pack(">I", n_bits)           #n_bits (4B)
    payload += huff_bytes

    payload = bytes(payload)

    #CRC-16 của payload
    crc = _crc16(payload)

    #Ghép frame
    frame_len = len(payload) + 2 
    buf = bytearray()
    buf += struct.pack(">H", SYNC_WORD)
    buf += struct.pack(">I", frame_len)
    buf += payload
    buf += struct.pack(">H", crc)
    return bytes(buf)

#  READ FRAME

def read_frame(data: bytes, offset: int) -> tuple:
    #Sync
    sync, = struct.unpack_from(">H", data, offset)
    if sync != SYNC_WORD:
        raise ValueError(f"Sync sai tai offset {offset}: 0x{sync:04X} != 0x{SYNC_WORD:04X}")
    offset += 2

    #Frame length
    frame_len, = struct.unpack_from(">I", data, offset)
    offset += 4
    payload_start = offset

    #N_f
    N_f, = struct.unpack_from(">H", data, offset); offset += 2

    #Scale factors
    x_max = np.array(struct.unpack_from(f">{N_f}f", data, offset),
                     dtype=np.float64); offset += N_f * 4

    #Bit allocation
    bits = np.array(struct.unpack_from(f">{N_f}B", data, offset),
                    dtype=np.int32);   offset += N_f

    #Codebook
    cb_len, = struct.unpack_from(">H", data, offset); offset += 2
    codebook, consumed = deserialize_codebook(data, offset)
    assert consumed == cb_len, f"codebook len mismatch: {consumed} != {cb_len}"
    offset += cb_len

    #Dữ liệu nén
    n_bits, = struct.unpack_from(">I", data, offset); offset += 4
    n_huff_bytes = (n_bits + 7) // 8
    huff_raw = data[offset: offset + n_huff_bytes]; offset += n_huff_bytes

    #CRC kiểm tra
    payload_end  = offset
    crc_calc     = _crc16(data[payload_start: payload_end])
    crc_read,    = struct.unpack_from(">H", data, offset); offset += 2

    if crc_calc != crc_read:
        print(f"CRC loi tai frame: calc 0x{crc_calc:04X}, read 0x{crc_read:04X}")

    enc_bitstring = unpack_bits(huff_raw, n_bits)
    return N_f, x_max, bits, codebook, enc_bitstring, offset

#ENCODER  WAV -> .mycodec

def encode_wav(input_path:      str,
               output_path:     str,
               target_bitrate:  int  = 128_000,
               N:               int  = N_DEFAULT,
               max_bits:        int  = MAX_BITS,
               verbose:         bool = True) -> dict:

    #Đọc file âm thanh
    from audio_io           import load_audio
    signal, sr = load_audio(input_path)

    #Padding N zeros đầu cuối
    signal = np.concatenate([np.zeros(N), signal, np.zeros(N)])

    freqs          = (np.arange(N, dtype=np.float64) + 0.5) * sr / (2 * N)
    bits_per_frame = max(N, int(target_bitrate * N / sr))

    if verbose:
        duration = (len(signal) - 2 * N) / sr
        print(f"  Input : {Path(input_path).name}  |  {sr} Hz  |  {duration:.2f}s")
        print(f"  N={N}  bits/frame budget={bits_per_frame}  max_bits={max_bits}")

    #Encode
    frame_blobs = []
    n_frames    = 0

    for i in range(0, len(signal) - 2 * N + 1, N):
        frame = signal[i: i + 2 * N]

        #MDCT
        X    = mdct(frame, N)
        P_db = power_db_from_mdct(X)

        #Psychoacoustic
        T_db, _ = psychoacoustic_threshold(P_db, freqs)
        SMR     = compute_smr_db(P_db, T_db)

        #Bit allocation
        importance = np.abs(X) ** 2 + 1e-20
        bits, _    = allocate_bits_greedy(
            SMR, total_bits=bits_per_frame,
            max_bits=max_bits, spend_all=True, importance=importance)

        #Quantize
        Q, _, x_max = quantize_per_band(X, bits) 

        #Huffman
        codebook, _ = build_huffman(Q)
        enc_bits    = huff_encode(Q, codebook)

        frame_blobs.append(write_frame(N, x_max, bits, codebook, enc_bits))
        n_frames += 1

        if verbose and n_frames % 100 == 0:
            print(f"    ... {n_frames} frames encoded")

    #Ghi file
    with open(output_path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack(">IHI", sr, N, n_frames)) 
        for blob in frame_blobs:
            f.write(blob)

    wav_bytes   = Path(input_path).stat().st_size
    codec_bytes = Path(output_path).stat().st_size
    duration    = len(signal) / sr

    result = {
        "sr":           sr,
        "duration_s":   round(duration, 3),
        "n_frames":     n_frames,
        "wav_bytes":    wav_bytes,
        "codec_bytes":  codec_bytes,
        "ratio":        round(wav_bytes / codec_bytes, 3),
        "actual_kbps":  round(codec_bytes * 8 / duration / 1000, 1),
    }

    if verbose:
        print(f"  → {n_frames} frames  |  "
              f"{wav_bytes:,}B WAV → {codec_bytes:,}B .mycodec  |  "
              f"ratio={result['ratio']}x  |  {result['actual_kbps']} kbps")
    return result

#  DECODER  .mycodec -> WAV

def decode_to_wav(input_path:  str,
                  output_path: str,
                  verbose:     bool = True) -> dict:

    with open(input_path, "rb") as f:
        raw = f.read()

    #File header
    if raw[:8] != MAGIC:
        raise ValueError(f"Magic sai: {raw[:8]!r}")
    offset = 8
    sr, N, n_frames = struct.unpack_from(">IHI", raw, offset)
    offset += 10

    if verbose:
        print(f"  File : {Path(input_path).name}  |  {sr} Hz  |  N={N}  |  {n_frames} frames")

    #Decode từng frame
    reconstructed = []

    for fi in range(n_frames):
        N_f, x_max, bits, codebook, enc_bits, offset = read_frame(raw, offset)

        #Huffman decode
        root = rebuild_tree(codebook)
        Q    = np.array(huff_decode(enc_bits, root), dtype=np.int64)

        #Dequantize
        X_hat, _ = dequantize_per_band(Q, bits, x_max)

        #IMDCT
        reconstructed.append(imdct(X_hat, N_f))

        if verbose and (fi + 1) % 100 == 0:
            print(f"    ... {fi+1} frames decoded")

    #Overlap-Add -> WAV
    signal  = overlap_add(reconstructed, N)
    signal  = signal[:-N] if len(signal) > N else signal
    signal  = np.clip(signal, -1.0, 1.0)
    out_pcm = (signal * 32767.0).astype(np.int16)
    wav.write(output_path, sr, out_pcm)

    duration = len(signal) / sr
    result   = {"sr": sr, "n_frames": n_frames, "duration_s": round(duration, 3)}

    if verbose:
        print(f"  → {Path(output_path).name}  |  {duration:.3f}s")
    return result

#  DEMO  (tạo tín hiệu tổng hợp 5s, encode, decode, đo SNR)

def _demo():
    import tempfile, os

    print("=" * 64)
    print("  BITSTREAM — Bài 5 BTL DSP")
    print("  Thiết kế format .mycodec + Encode WAV 5s ra file .mycodec")
    print("=" * 64)

    sr       = 48_000
    duration = 5.0
    N        = N_DEFAULT
    t        = np.arange(int(sr * duration), dtype=np.float64) / sr
    rng    = np.random.default_rng(0)
    signal = (0.60 * np.sin(2 * np.pi * 440.0  * t)
            + 0.30 * np.sin(2 * np.pi * 880.0  * t)
            + 0.15 * np.sin(2 * np.pi * 1760.0 * t)
            + 0.05 * rng.standard_normal(len(t)))
    signal = np.clip(signal, -1.0, 1.0)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_in    = os.path.join(tmpdir, "input.wav")
        codec_out = os.path.join(tmpdir, "output.mycodec")
        wav_out   = os.path.join(tmpdir, "decoded.wav")

        wav.write(wav_in, sr, (signal * 32767).astype(np.int16))

        #ENCODE
        print(f"\n[1] ENCODE  (128 kbps)")
        enc = encode_wav(wav_in, codec_out, target_bitrate=128_000,
                         N=N, verbose=True)

        #DECODE
        print(f"\n[2] DECODE")
        dec = decode_to_wav(codec_out, wav_out, verbose=True)

        #SNR
        _, rec_pcm = wav.read(wav_out)
        rec        = rec_pcm.astype(np.float64) / 32767.0
        mn         = min(len(signal), len(rec))
        err        = signal[:mn] - rec[:mn]
        snr        = 10 * np.log10(
                         np.mean(signal[:mn]**2) /
                        (np.mean(err**2) + 1e-30))

        print(f"\n[3] CHẤT LƯỢNG")
        print(f"    SNR         : {snr:.2f} dB  "
              f"({'✓ đạt >20 dB' if snr > 20 else '△ tăng bitrate'})")
        print(f"    Tỉ lệ nén   : {enc['ratio']}x")
        print(f"    Bitrate     : {enc['actual_kbps']} kbps")

        #CẤU TRÚC FILE
        print(f"\n[4] CẤU TRÚC FILE .mycodec")
        with open(codec_out, "rb") as f:
            raw = f.read()

        sr_r, N_r, nf_r = struct.unpack_from(">IHI", raw, 8)
        sync_r, flen_r  = struct.unpack_from(">HI",  raw, 18)
        N_f0,  = struct.unpack_from(">H", raw, 18 + 6)
        cb_at  = 18 + 6 + 2 + N_f0 * 5
        cbl0,  = struct.unpack_from(">H", raw, cb_at)

        print(f"    Magic         : {raw[:8]}")
        print(f"    Sample rate   : {sr_r} Hz")
        print(f"    N (half)      : {N_r}")
        print(f"    Total frame    : {nf_r}")
        print(f"    Frame[0] sync : 0x{sync_r:04X}")
        print(f"    Frame[0] len  : {flen_r} bytes")
        print(f"    Frame[0] N_f  : {N_f0}")
        print(f"    Frame[0] cb   : {cbl0} bytes")
        print(f"    Total file     : {len(raw):,} bytes")

    print("\n" + "=" * 64)
    print("DONE")
    print("=" * 64)


if __name__ == "__main__":
    _demo()

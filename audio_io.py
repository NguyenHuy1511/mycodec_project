
from __future__ import annotations

import tempfile
import shutil
from pathlib import Path

import numpy as np
import scipy.io.wavfile as _scipy_wav

#Kiểm tra thư viện tuỳ chọn
try:
    import soundfile as _sf
    _HAS_SOUNDFILE = True
except ImportError:
    _HAS_SOUNDFILE = False

try:
    from pydub import AudioSegment as _AudioSegment
    _HAS_PYDUB = True
except ImportError:
    _HAS_PYDUB = False

#DANH SÁCH FORMAT HỖ TRỢ

_SOUNDFILE_EXTS = {".wav", ".flac", ".aiff", ".aif", ".ogg",
                   ".au", ".caf", ".rf64"}

_PYDUB_EXTS     = {".mp3", ".m4a", ".aac", ".wma", ".opus",
                   ".mp4", ".webm", ".amr"}

def supported_extensions() -> list[str]:
    exts = set()
    if _HAS_SOUNDFILE:
        exts |= _SOUNDFILE_EXTS
    else:
        exts.add(".wav")              #scipy fallback

    if _HAS_PYDUB:
        exts |= _PYDUB_EXTS

    return sorted(exts)

#HÀM ĐỌC CHÍNH

def load_audio(path: str,
               target_sr: int | None = None) -> tuple[np.ndarray, int]:
   
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File không tồn tại: {path}")

    ext = path.suffix.lower()

    #Chọn backend
    if ext in _SOUNDFILE_EXTS and _HAS_SOUNDFILE:
        signal, sr = _load_soundfile(path)
    elif ext in _PYDUB_EXTS and _HAS_PYDUB:
        signal, sr = _load_pydub(path)
    elif ext == ".wav":
        signal, sr = _load_scipy_wav(path)
    else:
        _raise_unsupported(ext)

    if target_sr is not None and target_sr != sr:
        signal = _resample(signal, sr, target_sr)
        sr     = target_sr

    return signal, sr

#CONVERT SANG WAV

def convert_to_wav(src: str, dst: str | None = None) -> str:

    src = Path(src)
    if dst is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        dst = tmp.name
        tmp.close()

    signal, sr = load_audio(str(src))
    pcm = (signal * 32767.0).astype(np.int16)
    _scipy_wav.write(str(dst), sr, pcm)
    return str(dst)

#IN THÔNG TIN FILE

def audio_info(path: str) -> dict:

    path = Path(path)
    ext  = path.suffix.lower()
    size_kb = path.stat().st_size / 1024

    info = {"path": str(path), "ext": ext, "size_kb": round(size_kb, 1)}

    if ext in _SOUNDFILE_EXTS and _HAS_SOUNDFILE:
        import soundfile as sf
        with sf.SoundFile(str(path)) as f:
            info["sr"]         = f.samplerate
            info["n_channels"] = f.channels
            info["n_samples"]  = len(f)
            info["duration_s"] = round(len(f) / f.samplerate, 3)
    elif ext in _PYDUB_EXTS and _HAS_PYDUB:
        seg = _AudioSegment.from_file(str(path))
        info["sr"]         = seg.frame_rate
        info["n_channels"] = seg.channels
        info["duration_s"] = round(len(seg) / 1000.0, 3)
        info["n_samples"]  = int(info["duration_s"] * info["sr"])
    elif ext == ".wav":
        sr, raw = _scipy_wav.read(str(path))
        info["sr"]         = sr
        info["n_channels"] = 1 if raw.ndim == 1 else raw.shape[1]
        info["n_samples"]  = raw.shape[0]
        info["duration_s"] = round(raw.shape[0] / sr, 3)

    return info

#BACKEND LOADER

def _load_soundfile(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    data, sr = sf.read(str(path), dtype="float64", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    data = np.clip(data, -1.0, 1.0)
    return data.astype(np.float64), int(sr)


def _load_pydub(path: Path) -> tuple[np.ndarray, int]:
    seg = _AudioSegment.from_file(str(path))
    seg = seg.set_channels(1)              
    sr  = seg.frame_rate
    raw = np.array(seg.get_array_of_samples(), dtype=np.float64)

    #Normalize theo bit depth
    bits = seg.sample_width * 8
    raw /= float(1 << (bits - 1))
    raw  = np.clip(raw, -1.0, 1.0)
    return raw, int(sr)


def _load_scipy_wav(path: Path) -> tuple[np.ndarray, int]:
    sr, raw = _scipy_wav.read(str(path))
    if raw.ndim > 1:
        raw = raw[:, 0]

    if   raw.dtype == np.int16:  signal = raw.astype(np.float64) / 32768.0
    elif raw.dtype == np.int32:  signal = raw.astype(np.float64) / 2**31
    elif raw.dtype in (np.float32, np.float64):
        signal = raw.astype(np.float64)
    else:
        signal = raw.astype(np.float64) / np.iinfo(raw.dtype).max

    return np.clip(signal, -1.0, 1.0), int(sr)


def _resample(signal: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    from scipy.signal import resample_poly
    from math import gcd
    g = gcd(sr_in, sr_out)
    up, down = sr_out // g, sr_in // g
    return resample_poly(signal, up, down).astype(np.float64)


def _raise_unsupported(ext: str):
    exts = supported_extensions()
    libs = []
    if not _HAS_SOUNDFILE: libs.append("soundfile")
    if not _HAS_PYDUB:     libs.append("pydub")
    hint = (f"  → Cài thêm: pip install {' '.join(libs)}" if libs else "")
    raise ValueError(
        f"Format '{ext}' không được hỗ trợ.\n"
        f"  Hỗ trợ hiện tại: {', '.join(exts)}\n{hint}")

#SELF-TEST

if __name__ == "__main__":
    print("Thư viện có sẵn:")
    print(f"  soundfile : {'✓' if _HAS_SOUNDFILE else '✗ (pip install soundfile)'}")
    print(f"  pydub     : {'✓' if _HAS_PYDUB else '✗ (pip install pydub)'}")
    print(f"\nFormat hỗ trợ: {', '.join(supported_extensions())}")

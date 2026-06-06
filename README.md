# Audio Codec .mycodec
```
mycodec_project/
├── main.py                  ← Chạy bằng lệnh CLI
├── requirements.txt
│
├── MDCT.py                   -> MDCT / IMDCT / Overlap-Add
├── PsychoacousticModel.py    -> Mô hình tâm lý âm thanh
├── quantizer.py              -> Lượng tử hóa + bit allocation
├── huffman.py                -> Mã hóa Huffman
├── bitstream.py              -> Format file .mycodec
├── decoder.py                -> Decoder hoàn chỉnh
└── audio_io.py               -> Đọc mọi format âm thanh
``` 

## Cài đặt

```bash
pip install numpy scipy matplotlib soundfile pydub
# ffmpeg (cho MP3/M4A): https://ffmpeg.org/download.html
```

## Sử dụng

```bash
python main.py demo
python main.py encode  bai_hat.mp3  output.mycodec
python main.py decode  output.mycodec  decoded.wav
python main.py info    output.mycodec
python main.py formats
```
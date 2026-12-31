import io
import os
import shutil
import subprocess
import wave
import numpy as np


def _resolve_ffmpeg_exe() -> str | None:
    """Tìm ffmpeg trong PATH hoặc gói imageio-ffmpeg cài sẵn trong venv."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass
    return None


def trim_silence_pcm(
    pcm: np.ndarray,
    sample_rate: int = 48000,
    threshold_db: float = -38.0,
    pad_ms: int = 40,
    keep_lead_ms: int | None = None,
    keep_trail_ms: int | None = None,
) -> np.ndarray:
    """Cắt bỏ khoảng lặng thừa ở đầu/cuối mảng PCM int16 để audio & khẩu hình bắt đầu/kết thúc chuẩn xác."""
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if arr.size == 0 or sample_rate <= 0:
        return arr
    hop = max(1, int(sample_rate * 0.01))  # 10ms hop
    n_hops = arr.size // hop
    if n_hops < 2:
        return arr
    frames = arr[: n_hops * hop].reshape(n_hops, hop).astype(np.float32) / 32768.0
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    thr = 10.0 ** (float(threshold_db) / 20.0)
    active = np.nonzero(rms >= thr)[0]
    if active.size == 0:
        return arr
    lead_ms = pad_ms if keep_lead_ms is None else keep_lead_ms
    trail_ms = pad_ms if keep_trail_ms is None else keep_trail_ms
    lead_samples = int(sample_rate * max(0, lead_ms) / 1000.0)
    trail_samples = int(sample_rate * max(0, trail_ms) / 1000.0)
    start = max(0, int(active[0] * hop) - lead_samples)
    end = min(arr.size, int((active[-1] + 1) * hop) + trail_samples)
    return arr[start:end].copy()


def split_pcm_to_video_chunks(
    pcm_48k: np.ndarray,
    fps: int = 25,
    sample_rate: int = 48000,
) -> list[np.ndarray]:
    """Chia mảng PCM mono thành các chunk khớp đúng FPS video (mặc định 25 FPS = 1920 mẫu = 40ms/khung)."""
    arr = np.asarray(pcm_48k, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return []
    chunk_size = max(1, int(round(sample_rate / float(max(1, fps)))))
    chunks = []
    for i in range(0, arr.size, chunk_size):
        chunk = arr[i : i + chunk_size]
        if chunk.size < chunk_size:
            chunk = np.pad(chunk, (0, chunk_size - chunk.size))
        chunks.append(chunk)
    return chunks


def load_wav_pcm16(path: str) -> tuple[np.ndarray, int]:
    """Đọc file WAV PCM 16-bit và trả về mảng float32 trong khoảng [-1, 1]."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy file âm thanh: {path}")
    with wave.open(path, "rb") as wf:
        sample_rate = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if n_channels > 1:
        audio = audio.reshape(-1, n_channels).mean(axis=1)
    return audio, sample_rate


def save_wav_pcm16(path: str, audio: np.ndarray, sample_rate: int = 16000):
    """Lưu mảng float32 [-1, 1] hoặc int16 thành file WAV PCM 16-bit mono."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arr = np.asarray(audio).reshape(-1)
    if arr.dtype == np.int16:
        pcm16 = arr
    else:
        clipped = np.clip(arr.astype(np.float32), -1.0, 1.0)
        pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 48000) -> bytes:
    """Đóng gói mảng int16 mono thành bytes chuẩn WAV."""
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(arr.tobytes())
    return buf.getvalue()


def normalize_audio(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Chuẩn hóa biên độ âm thanh tránh rè hoặc quá nhỏ."""
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-6:
        return audio
    return audio * (target_peak / peak)


def _resample_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if samples.size == 0 or src_rate == dst_rate or src_rate <= 0:
        return samples.astype(np.int16, copy=False)
    n_out = max(1, int(round(samples.size * float(dst_rate) / float(src_rate))))
    x_old = np.linspace(0.0, 1.0, num=samples.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    out = np.interp(x_new, x_old, samples.astype(np.float32))
    return np.clip(out, -32768.0, 32767.0).astype(np.int16)


def decode_bytes_to_pcm16(data: bytes, target_rate: int = 48000) -> np.ndarray:
    """Giải mã mọi định dạng âm thanh/video (wav, mp3, m4a, ogg, mp4...) sang PCM int16 mono ở target_rate."""
    if not data:
        return np.zeros(0, dtype=np.int16)

    # 1. Ưu tiên PyAV (đã cài sẵn cùng aiortc, hỗ trợ đa định dạng không cần ffmpeg.exe)
    try:
        import av  # type: ignore

        container = av.open(io.BytesIO(data))
        if container.streams.audio:
            resampler = av.AudioResampler(format="s16", layout="mono", rate=int(target_rate))
            chunks = []
            for frame in container.decode(audio=0):
                for rframe in resampler.resample(frame):
                    chunks.append(rframe.to_ndarray().reshape(-1).astype(np.int16))
            for rframe in resampler.resample(None):
                chunks.append(rframe.to_ndarray().reshape(-1).astype(np.int16))
            container.close()
            if chunks:
                return np.concatenate(chunks)
        else:
            container.close()
    except Exception:
        pass

    # 2. Dự phòng WAV chuẩn
    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            src_rate = wf.getframerate()
            n_channels = wf.getnchannels()
            raw = wf.readframes(wf.getnframes())
        arr = np.frombuffer(raw, dtype=np.int16)
        if n_channels > 1:
            arr = arr.reshape(-1, n_channels).mean(axis=1).astype(np.int16)
        return _resample_int16(arr, src_rate, target_rate)
    except Exception:
        pass

    # 3. Dự phòng cuối: FFmpeg CLI
    try:
        import subprocess

        cmd = [
            "ffmpeg", "-v", "error", "-i", "pipe:0",
            "-f", "s16le", "-ac", "1", "-ar", str(int(target_rate)), "-"
        ]
        proc = subprocess.run(cmd, input=data, capture_output=True, check=True)
        return np.frombuffer(proc.stdout, dtype=np.int16).copy()
    except Exception:
        return np.zeros(0, dtype=np.int16)


def _wav_duration_sec(path: str) -> float:
    try:
        with wave.open(path, "rb") as wf:
            sr = wf.getframerate()
            return wf.getnframes() / float(sr) if sr > 0 else 0.0
    except Exception:
        return 0.0


def _run_ffmpeg_extract(ffmpeg_exe: str, video_path: str, out_wav: str, sample_rate: int, max_sec: float, af: str) -> bool:
    cmd = [
        ffmpeg_exe, "-y", "-v", "error",
        "-i", video_path,
        "-vn",
        "-af", af,
        "-ac", "1",
        "-ar", str(int(sample_rate)),
        "-sample_fmt", "s16",
        "-t", f"{float(max_sec):.2f}",
        out_wav,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    return proc.returncode == 0 and os.path.isfile(out_wav) and os.path.getsize(out_wav) > 256


def sanitize_pcm16_for_webrtc(
    pcm: np.ndarray,
    sample_rate: int = 48000,
    target_peak: float = 0.88,
    fade_ms: float = 5.0,
) -> np.ndarray:
    """Làm sạch mảng PCM mono int16 trước khi đưa vào Opus/WebRTC:
    - Trừ DC offset
    - Giới hạn biên độ (mặc định 0.88) để tránh clipping gây tiếng rè
    - Áp dụng fade-in / fade-out raised-cosine (mặc định 5ms) tránh click/pop."""
    arr = np.asarray(pcm, dtype=np.int16).reshape(-1)
    if arr.size == 0:
        return arr
    f = arr.astype(np.float32) / 32768.0
    f = f - float(np.mean(f))
    peak = float(np.max(np.abs(f)))
    lim = float(np.clip(target_peak, 0.1, 0.98))
    if peak > lim:
        f = f * (lim / peak)
    fade_n = int(round(max(0.0, float(fade_ms)) * float(sample_rate) / 1000.0))
    fade_n = min(fade_n, f.size // 4)
    if fade_n >= 2:
        t = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
        ramp_in = 0.5 * (1.0 - np.cos(t))
        f[:fade_n] *= ramp_in
        f[-fade_n:] *= ramp_in[::-1]
    return np.clip(np.round(f * 32767.0), -32767.0, 32767.0).astype(np.int16)


def extract_ref_wav_from_video(
    video_path: str,
    out_wav_path: str,
    sample_rate: int = 24000,
    min_sec: float = 6.0,
    max_sec: float = 12.0,
) -> bool:
    """Tách giọng gốc sạch (mono, 24kHz/16kHz, 6-12s, lọc nhiễu nhẹ + cắt khoảng lặng) bằng FFmpeg (fallback PyAV)."""
    if not video_path or not os.path.isfile(video_path):
        return False

    os.makedirs(os.path.dirname(out_wav_path) or ".", exist_ok=True)
    tmp_path = out_wav_path + ".tmp.wav"
    ffmpeg_exe = _resolve_ffmpeg_exe()

    # 1. Ưu tiên FFmpeg với bộ lọc highpass/lowpass + afftdn nhẹ + silenceremove
    if ffmpeg_exe:
        try:
            af_candidates = [
                (
                    "highpass=f=80,lowpass=f=11000,afftdn=nf=-25:tn=1,"
                    "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-38dB:"
                    "stop_periods=-1:stop_duration=0.35:stop_threshold=-38dB"
                ),
                (
                    "highpass=f=80,lowpass=f=11000,"
                    "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-38dB:"
                    "stop_periods=-1:stop_duration=0.35:stop_threshold=-38dB"
                ),
                (
                    "highpass=f=80,lowpass=f=11000,afftdn=nf=-25:tn=1,"
                    "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB"
                ),
                (
                    "highpass=f=80,lowpass=f=11000,"
                    "silenceremove=start_periods=1:start_duration=0.1:start_threshold=-42dB"
                ),
            ]
            best_ok = False
            best_dur = 0.0
            for af in af_candidates:
                ok = _run_ffmpeg_extract(ffmpeg_exe, video_path, tmp_path, sample_rate, max_sec, af)
                dur = _wav_duration_sec(tmp_path) if ok else 0.0
                if ok and dur >= min_sec:
                    best_ok = True
                    best_dur = dur
                    break
                if ok and dur > best_dur:
                    best_ok = True
                    best_dur = dur
            if best_ok and best_dur >= 0.5:
                audio_f32, sr = load_wav_pcm16(tmp_path)
                audio_f32 = normalize_audio(audio_f32, target_peak=0.88)
                pcm_clean = sanitize_pcm16_for_webrtc(
                    np.clip(audio_f32 * 32767.0, -32767.0, 32767.0).astype(np.int16),
                    sample_rate=int(sr),
                    target_peak=0.88,
                    fade_ms=5.0,
                )
                save_wav_pcm16(tmp_path, pcm_clean, sample_rate=int(sr))
                os.replace(tmp_path, out_wav_path)
                return True
        except Exception:
            if os.path.isfile(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass

    # 2. Fallback: PyAV + cắt khoảng lặng numpy + normalize
    try:
        import av  # type: ignore

        container = av.open(video_path)
        if not container.streams.audio:
            container.close()
            return False

        resampler = av.AudioResampler(format="s16", layout="mono", rate=int(sample_rate))
        max_samples = int(sample_rate * max_sec) if max_sec and max_sec > 0 else 0
        chunks = []
        total = 0

        for frame in container.decode(audio=0):
            for rframe in resampler.resample(frame):
                arr = rframe.to_ndarray().reshape(-1).astype(np.int16)
                chunks.append(arr)
                total += arr.size
                if max_samples and total >= max_samples:
                    break
            if max_samples and total >= max_samples:
                break

        container.close()
        if not chunks:
            return False

        pcm = np.concatenate(chunks)
        trimmed = trim_silence_pcm(pcm, sample_rate=int(sample_rate), threshold_db=-38.0, pad_ms=60)
        if trimmed.size >= int(sample_rate * min_sec):
            pcm = trimmed
        if max_samples and pcm.size > max_samples:
            pcm = pcm[:max_samples]
        if pcm.size < int(sample_rate * 0.5):
            return False

        audio_f32 = normalize_audio(pcm.astype(np.float32) / 32768.0, target_peak=0.88)
        pcm_clean = sanitize_pcm16_for_webrtc(
            np.clip(audio_f32 * 32767.0, -32767.0, 32767.0).astype(np.int16),
            sample_rate=int(sample_rate),
            target_peak=0.88,
            fade_ms=5.0,
        )
        save_wav_pcm16(tmp_path, pcm_clean, sample_rate=int(sample_rate))
        os.replace(tmp_path, out_wav_path)
        return True
    except Exception:
        if os.path.isfile(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass
        return False


def decode_audio_to_pcm(data: bytes | str, sample_rate: int = 16000) -> np.ndarray:
    """Chuyển dữ liệu âm thanh (đường dẫn file WAV/MP3 hoặc bytes) sang mảng float32 mono."""
    if isinstance(data, str):
        if not os.path.isfile(data):
            return np.zeros(0, dtype=np.float32)
        with open(data, "rb") as f:
            raw_bytes = f.read()
        return decode_bytes_to_pcm16(raw_bytes, target_rate=sample_rate).astype(np.float32) / 32768.0

    if not data:
        return np.zeros(0, dtype=np.float32)
    return decode_bytes_to_pcm16(data, target_rate=sample_rate).astype(np.float32) / 32768.0

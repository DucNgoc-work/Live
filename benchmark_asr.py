import argparse
import time
import numpy as np

from avatars.audio_features.mel import LipASR


def run_benchmark(seconds: float = 10.0, fps: int = 25, batch_size: int = 16) -> None:
    sr = 16000
    asr = LipASR(fps=fps, sample_rate=sr, batch_size=batch_size)
    pcm = np.random.uniform(-0.2, 0.2, size=int(sr * seconds)).astype(np.float32)

    t0 = time.perf_counter()
    asr.put_pcm_stream(pcm)
    steps = max(1, int((seconds * fps) // batch_size))
    produced = 0
    for _ in range(steps):
        asr.run_step()
        while not asr.feat_queue.empty():
            produced += len(asr.feat_queue.get_nowait())
    elapsed = time.perf_counter() - t0

    rtf = elapsed / max(seconds, 1e-6)
    print(f"Audio: {seconds:.1f}s @ {sr}Hz | Mel frames: {produced} | Thời gian: {elapsed*1000:.1f}ms | RTF: {rtf:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đo hiệu năng trích xuất Mel-spectrogram cho Wav2Lip.")
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    run_benchmark(seconds=args.seconds, fps=args.fps, batch_size=args.batch_size)

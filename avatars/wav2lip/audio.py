import librosa
import numpy as np
from scipy import signal
from scipy.io import wavfile

from .hparams import hparams as hp

_mel_basis = None


def load_wav(path: str, sr: int = None) -> np.ndarray:
    target_sr = sr or hp.sample_rate
    return librosa.load(path=path, sr=target_sr)[0]


def save_wav(wav: np.ndarray, path: str, sr: int = None) -> None:
    target_sr = sr or hp.sample_rate
    max_val = max(0.01, float(np.max(np.abs(wav))))
    scaled = wav * (32767.0 / max_val)
    wavfile.write(path, target_sr, scaled.astype(np.int16))


def preemphasis(wav: np.ndarray, k: float = None, preemphasize: bool = True) -> np.ndarray:
    coeff = hp.preemphasis if k is None else k
    return signal.lfilter([1, -coeff], [1], wav) if preemphasize else wav


def inv_preemphasis(wav: np.ndarray, k: float = None, inv_preemphasize: bool = True) -> np.ndarray:
    coeff = hp.preemphasis if k is None else k
    return signal.lfilter([1], [1, -coeff], wav) if inv_preemphasize else wav


def _stft(y: np.ndarray) -> np.ndarray:
    return librosa.stft(y=y, n_fft=hp.n_fft, hop_length=hp.hop_size, win_length=hp.win_size)


def _build_mel_basis() -> np.ndarray:
    if hp.fmax >= hp.sample_rate // 2:
        raise ValueError("fmax phải nhỏ hơn sample_rate / 2.")
    return librosa.filters.mel(
        sr=hp.sample_rate, n_fft=hp.n_fft, n_mels=hp.num_mels, fmin=hp.fmin, fmax=hp.fmax
    )


def _linear_to_mel(spectrogram: np.ndarray) -> np.ndarray:
    global _mel_basis
    if _mel_basis is None:
        _mel_basis = _build_mel_basis()
    return np.dot(_mel_basis, spectrogram)


def _amp_to_db(x: np.ndarray) -> np.ndarray:
    min_level = np.exp(hp.min_level_db / 20.0 * np.log(10.0))
    return 20.0 * np.log10(np.maximum(min_level, x))


def _normalize(S: np.ndarray) -> np.ndarray:
    if hp.allow_clipping_in_normalization:
        if hp.symmetric_mels:
            return np.clip(
                (2.0 * hp.max_abs_value) * ((S - hp.min_level_db) / (-hp.min_level_db))
                - hp.max_abs_value,
                -hp.max_abs_value,
                hp.max_abs_value,
            )
        return np.clip(
            hp.max_abs_value * ((S - hp.min_level_db) / (-hp.min_level_db)),
            0.0,
            hp.max_abs_value,
        )
    if hp.symmetric_mels:
        return (2.0 * hp.max_abs_value) * ((S - hp.min_level_db) / (-hp.min_level_db)) - hp.max_abs_value
    return hp.max_abs_value * ((S - hp.min_level_db) / (-hp.min_level_db))


def melspectrogram(wav: np.ndarray) -> np.ndarray:
    D = _stft(preemphasis(wav, hp.preemphasis, hp.preemphasize))
    S = _amp_to_db(_linear_to_mel(np.abs(D))) - hp.ref_level_db
    return _normalize(S) if hp.signal_normalization else S

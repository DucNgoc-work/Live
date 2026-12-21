class HParams:
    def __init__(self, **kwargs):
        self.data = dict(kwargs)

    def __getattr__(self, key):
        if key in self.data:
            return self.data[key]
        raise AttributeError(f"HParams không có thuộc tính: {key}")

    def __setattr__(self, key, value):
        if key == "data":
            super().__setattr__(key, value)
        else:
            self.data[key] = value

    def get(self, key, default=None):
        return self.data.get(key, default)


hparams = HParams(
    num_mels=80,
    rescale=True,
    rescaling_max=0.9,
    use_lws=False,
    n_fft=800,
    hop_size=200,
    win_size=800,
    sample_rate=16000,
    frame_shift_ms=None,
    signal_normalization=True,
    allow_clipping_in_normalization=True,
    symmetric_mels=True,
    max_abs_value=4.0,
    preemphasize=True,
    preemphasis=0.97,
    min_level_db=-100,
    ref_level_db=20,
    fmin=55,
    fmax=7600,
    img_size=96,
    fps=25,
    wav2lip_batch_size=16,
)

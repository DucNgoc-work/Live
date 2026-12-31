import importlib


class Registry:
    def __init__(self, name: str):
        self.name = name
        self._items = {}
        self._lazy = {}

    def register(self, key: str):
        def decorator(cls):
            self._items[key] = cls
            return cls
        return decorator

    def register_lazy(self, key: str, module: str):
        """Chỉ ghi nhớ tên module; module (cùng torch/transformers/diffusers) được import ở lần get() đầu tiên."""
        self._lazy[key] = module

    def get(self, key: str):
        if key not in self._items and key in self._lazy:
            importlib.import_module(self._lazy[key])  # module tự gọi register(key)
        if key not in self._items:
            available = ", ".join(self.list_keys()) or "trống"
            raise KeyError(f"[{self.name}] Không tìm thấy '{key}'. Hiện có: {available}")
        return self._items[key]

    def is_loaded(self, key: str) -> bool:
        return key in self._items

    def list_keys(self):
        return list(dict.fromkeys([*self._lazy, *self._items]))

TTS_REGISTRY = Registry("TTS")
AVATAR_REGISTRY = Registry("Avatar")
STREAM_REGISTRY = Registry("Stream")

AVATAR_REGISTRY.register_lazy("wav2lip", "avatars.wav2lip_avatar")
AVATAR_REGISTRY.register_lazy("ultralight", "avatars.ultralight_avatar")
AVATAR_REGISTRY.register_lazy("musetalk", "avatars.musetalk_avatar")

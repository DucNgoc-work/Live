class Registry:
    def __init__(self, name: str):
        self.name = name
        self._items = {}

    def register(self, key: str):
        def decorator(cls):
            self._items[key] = cls
            return cls
        return decorator

    def get(self, key: str):
        if key not in self._items:
            available = ", ".join(self._items.keys()) or "trống"
            raise KeyError(f"[{self.name}] Không tìm thấy '{key}'. Hiện có: {available}")
        return self._items[key]

    def list_keys(self):
        return list(self._items.keys())

TTS_REGISTRY = Registry("TTS")
AVATAR_REGISTRY = Registry("Avatar")
STREAM_REGISTRY = Registry("Stream")

import logging
import sys


class _SafeStreamHandler(logging.StreamHandler):
    """StreamHandler an toàn trên Windows UCRT64: bỏ qua OSError/ValueError khi pipe đóng hoặc flush lỗi ([Errno 22])."""

    def emit(self, record):
        try:
            super().emit(record)
        except (OSError, ValueError):
            pass

    def flush(self):
        try:
            super().flush()
        except (OSError, ValueError):
            pass


def get_logger(name: str = "LiveTalking", level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(name)
    if log.handlers:
        return log

    log.setLevel(level)
    handler = _SafeStreamHandler(sys.stdout)
    handler.setLevel(level)
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler.setFormatter(formatter)
    log.addHandler(handler)
    log.propagate = False
    return log


logger = get_logger("LiveTalking")

import logging
import sys


class _SafeStreamHandler(logging.StreamHandler):
    """StreamHandler an toàn trên Windows UCRT64: bỏ qua OSError/ValueError khi pipe đóng hoặc flush lỗi ([Errno 22])."""

    def emit(self, record):
        try:
            self.stream.write(self._printable(self.format(record)) + self.terminator)
            self.flush()
        except (OSError, ValueError):
            pass
        except Exception:
            self.handleError(record)

    def _printable(self, text: str) -> str:
        """Console Windows (cp1252/cp437) không in được tiếng Việt: thay ký tự lạ thay vì ném UnicodeEncodeError."""
        enc = getattr(self.stream, "encoding", None) or "utf-8"
        return text.encode(enc, errors="replace").decode(enc, errors="replace")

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

import unittest
import numpy as np

from server.asr_server import ASRSessionBuffer, compute_rms_int16, create_asr_app


class TestASRServer(unittest.TestCase):
    def test_rms_silence_and_tone(self):
        silence = np.zeros(1600, dtype=np.int16).tobytes()
        self.assertAlmostEqual(compute_rms_int16(silence), 0.0, places=5)

        t = np.linspace(0, 0.1, 1600, endpoint=False)
        tone = (np.sin(2 * np.pi * 440 * t) * 16000).astype(np.int16).tobytes()
        self.assertGreater(compute_rms_int16(tone), 0.2)

    def test_session_buffer_segment_on_silence(self):
        buf = ASRSessionBuffer(sample_rate=16000, silence_threshold=0.05, min_speech_sec=0.2)
        speech = (np.ones(3200, dtype=np.int16) * 10000).tobytes()
        silence = np.zeros(800, dtype=np.int16).tobytes()

        self.assertIsNone(buf.append(speech))
        result = None
        for _ in range(7):
            seg = buf.append(silence)
            if seg is not None:
                result = seg
                break
        self.assertIsNotNone(result)
        self.assertGreater(len(result), 0)

    def test_create_app_registers_ws_route(self):
        app = create_asr_app()
        paths = [r.canonical for r in app.router.resources()]
        self.assertIn("/ws/asr", paths)


if __name__ == "__main__":
    unittest.main()

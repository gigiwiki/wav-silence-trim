from __future__ import annotations

import json
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from wav_silence_trim.cli import main, trim_wav


def _write_pcm16_wav(path: Path, samples: list[int], *, sample_rate: int = 16000, channels: int = 1) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))


def _write_pcm24_wav(path: Path, samples: list[int], *, sample_rate: int = 16000, channels: int = 1) -> None:
    buf = bytearray()
    for v in samples:
        if v < 0:
            v += 0x1000000
        buf.extend((v & 0xFF, (v >> 8) & 0xFF, (v >> 16) & 0xFF))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(3)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(buf))


class WavSilenceTrimTests(unittest.TestCase):
    def test_trims_leading_and_trailing_silence_16bit_mono(self) -> None:
        sr = 16000
        lead = [0] * 1600  # 100 ms
        tone = [int(16000 * math.sin(2 * math.pi * 440 * i / sr)) for i in range(1600)]  # 100 ms
        tail = [0] * 3200  # 200 ms

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "in.wav"
            dst = Path(tmp) / "out.wav"
            _write_pcm16_wav(src, lead + tone + tail, sample_rate=sr, channels=1)

            res = trim_wav(src, dst, threshold_db=-40.0, pad_start_ms=5.0, pad_end_ms=10.0, fade_ms=2.0)
            self.assertFalse(res.all_silent)
            self.assertAlmostEqual(res.original_duration_ms, 400.0, delta=0.5)
            self.assertAlmostEqual(res.trimmed_start_ms, 95.0, delta=2.0)
            self.assertAlmostEqual(res.trimmed_end_ms, 190.0, delta=2.0)
            self.assertTrue(dst.exists())

            with wave.open(str(dst), "rb") as wf:
                self.assertEqual(wf.getnframes(), res.end_frame - res.start_frame)

    def test_24bit_stereo_and_peak_normalization(self) -> None:
        sr = 16000
        lead = [0, 0] * 800  # 50 ms stereo
        tone: list[int] = []
        for i in range(800):
            s = int(200000 * math.sin(2 * math.pi * 880 * i / sr))  # quiet 24-bit signal
            tone.extend((s, -s))
        tail = [0, 0] * 800

        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "stereo24.wav"
            dst = Path(tmp) / "stereo24_out.wav"
            _write_pcm24_wav(src, lead + tone + tail, sample_rate=sr, channels=2)

            res = trim_wav(src, dst, threshold_db=-50.0, pad_start_ms=0.0, pad_end_ms=0.0, normalize_db=-1.0)
            self.assertFalse(res.all_silent)
            self.assertEqual(res.channels, 2)
            self.assertEqual(res.sample_width, 3)
            self.assertAlmostEqual(res.peak_db_after, -1.0, delta=0.2)
            self.assertGreater(res.peak_db_after, res.peak_db_before + 15.0)

    def test_all_silent_file_is_preserved_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "silent.wav"
            dst = Path(tmp) / "silent_out.wav"
            _write_pcm16_wav(src, [0] * 1600, sample_rate=16000, channels=1)

            res = trim_wav(src, dst)
            self.assertTrue(res.all_silent)
            self.assertEqual(res.output_duration_ms, res.original_duration_ms)
            self.assertTrue(dst.exists())

    def test_cli_batch_dry_run_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "in"
            in_dir.mkdir()
            _write_pcm16_wav(in_dir / "a.wav", [0] * 800 + [12000] * 800 + [0] * 800)

            import io
            from contextlib import redirect_stdout

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main([str(in_dir), "--dry-run", "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(len(payload), 1)
            self.assertEqual(payload[0]["output"], None)
            self.assertGreater(payload[0]["trimmed_start_ms"], 30.0)


if __name__ == "__main__":
    unittest.main()

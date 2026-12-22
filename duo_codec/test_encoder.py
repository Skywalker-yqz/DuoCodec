"""Offline DuoCodec checks using only locally generated waveforms."""

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from duo_codec.encoder import _chunks, _mel_image, _read_wav, _valid_slots, encode


_WEIGHTS = Path(__file__).resolve().parents[1] / "weights"


class EncoderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.path = self.folder / "audio.wav"

    def write(self, pcm, rate=24000, channels=1, width=2):
        with wave.open(str(self.path), "wb") as handle:
            handle.setparams((channels, width, rate, 0, "NONE", ""))
            handle.writeframes(pcm.astype("<i2").tobytes())

    def test_input_formats(self):
        self.write(np.zeros(2879))
        with self.assertRaisesRegex(ValueError, "120 ms"):
            _read_wav(self.path)
        for settings in (dict(width=1), dict(channels=3), dict(rate=4000)):
            self.write(np.zeros(9000), **settings)
            with self.assertRaises(ValueError):
                _read_wav(self.path)
        self.write(np.zeros(3000))
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Truncated"):
            _read_wav(self.path)

    def test_stereo_and_resampling(self):
        pcm = np.tile([3200, -3200], 16000)
        self.write(pcm, rate=16000, channels=2)
        signal = _read_wav(self.path)
        self.assertEqual(signal.shape, (24000,))
        self.assertEqual(signal.dtype, np.float32)
        self.assertFalse(signal.any())
        mel = _mel_image(signal)
        self.assertEqual(tuple(mel.shape), (1, 1, 80, 50))
        self.assertTrue(torch.equal(mel, torch.zeros_like(mel)))

    def test_chunk_boundaries(self):
        signal = np.ones(50 * 24000, dtype=np.float32)
        signal[21 * 24000 : 21 * 24000 + 960] = 0
        parts = list(_chunks(signal))
        self.assertEqual(len(parts[0]), 21 * 24000 + 480)
        self.assertTrue(all(2880 <= len(part) <= 24 * 24000 for part in parts))
        np.testing.assert_array_equal(signal, np.concatenate(parts))
        short_tail = list(_chunks(signal[: 24 * 24000 + 1]))
        self.assertEqual(len(short_tail), 2)
        self.assertGreater(min(map(len, short_tail)), 10 * 24000)

    def test_slot_restrictions(self):
        boundary, lower, upper = _valid_slots(torch.device("cpu"))
        self.assertTrue(torch.equal(boundary[:-1], lower[:-1]))
        self.assertTrue(boundary[-1])
        self.assertEqual(lower.nonzero().flatten().tolist(), list(range(1024)))
        self.assertEqual(upper.nonzero().flatten().tolist(), list(range(1024, 5120)))

    def test_requires_complete_safe_weights(self):
        self.write(np.zeros(3000))
        with self.assertRaisesRegex(ValueError, "encoder.safetensors"):
            encode(self.path, self.folder)
        model = self.folder / "encoder.safetensors"
        model.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            encode(self.path, self.folder)
        save_file({"embedding.weight": torch.zeros(10)}, str(model))
        with self.assertRaisesRegex(ValueError, "Invalid"):
            encode(self.path, self.folder)

    @unittest.skipUnless(
        (_WEIGHTS / "encoder.safetensors").is_file(), "Local weights unavailable"
    )
    def test_reference_ids_cpu(self):
        # Reference output for a generated 220 Hz PCM16 tone using the released weights.
        samples = np.arange(24000) / 24000
        self.write(np.rint(12000 * np.sin(2 * np.pi * 220 * samples)))
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(min(old_threads, 2))
        codes = encode(self.path, _WEIGHTS)
        expected = [
            [667, 667, 3931, 3681, 1448],
            [993, 993, 1448, 1448, 1448],
            [667, 667, 1448, 1448, 1448],
            [993, 689, 1448, 1448, 1448],
            [667, 667, 1448, 1448, 1448],
            [993, 689, 1448, 1448, 1448],
            [667, 667, 1448, 1448, 1448],
            [183, 689, 1448, 1448, 1448],
        ]
        self.assertEqual(codes, [code for frame in expected for code in frame])


if __name__ == "__main__":
    unittest.main()

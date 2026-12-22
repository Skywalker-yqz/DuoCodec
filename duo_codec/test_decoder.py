"""CPU checks for the offline decoder. No external models are needed."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.torch import save_file
import torch

from . import decoder


GROUP = [0, 1023, 1024, 5119, 1025]


class DecoderTests(unittest.TestCase):
    def test_codebook_layout(self):
        codes = GROUP + [9, 10, 1100, 1101, 1102]
        pairs = decoder._pairs(codes)
        self.assertEqual(pairs.dtype, torch.long)
        self.assertEqual(
            pairs.tolist(),
            [
                [
                    [0, 1025],
                    [1023, 5120],
                    [1024, 1026],
                    [9, 1101],
                    [10, 1102],
                    [1024, 1103],
                ]
            ],
        )

    def test_rejects_invalid_codes_before_loading(self):
        bad_groups = [
            [],
            GROUP[:-1],
            [GROUP],
            [True] + GROUP[1:],
            [1024] + GROUP[1:],
            [-1] + GROUP[1:],
            GROUP[:-1] + [1023],
            GROUP[:-1] + [5120],
            GROUP[:-1] + [1024.0],
            [code + 65536 for code in GROUP],
        ]
        for codes in bad_groups:
            with self.subTest(codes=codes), self.assertRaisesRegex(ValueError, "code"):
                decoder.decode(codes, ".")

    def test_rejects_invalid_settings(self):
        for options in (
            {"steps": False},
            {"steps": 0},
            {"seed": -1},
            {"device": "meta"},
            {"causal_flow": "custom.pt"},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                decoder.decode(GROUP, ".", **options)

    def test_group_attention(self):
        mask = decoder._mask(12, 3, "cpu", history=6)
        self.assertTrue(mask[0, 0, :3].all())
        self.assertFalse(mask[0, 2, 3:].any())
        self.assertTrue(mask[0, 5, :6].all())
        self.assertFalse(mask[0, 9, :3].any())
        self.assertTrue(mask[0, 9, 3:].all())

    def test_rejects_unknown_bytes_before_deserializing(self):
        with TemporaryDirectory() as tmp, patch.object(torch, "load") as load:
            path = Path(tmp) / "flow.pt"
            path.write_bytes(b"abcd")
            with self.assertRaisesRegex(ValueError, "size"):
                decoder._state(path)
            with patch.dict(decoder._PUBLIC, {"flow.pt": (4, "0" * 64)}):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    decoder._state(path)
            load.assert_not_called()

    def test_safe_weights_and_waveform(self):
        class Synthesis(torch.nn.Module):
            def inference(self, mel):
                return torch.randn(1, mel.shape[-1] * 480), None

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("flow", "hift"):
                save_file({}, str(root / f"{name}.safetensors"))
            (root / "flow.pt").write_bytes(b"unused")
            rng = torch.random.get_rng_state()
            with (
                patch.object(
                    decoder, "_models", return_value=(torch.nn.Module(), Synthesis())
                ),
                patch.object(
                    decoder, "_mel", return_value=torch.zeros(1, 80, 6)
                ) as mel,
            ):
                first, rate = decoder.decode(GROUP, root, seed=17)
                repeat, _ = decoder.decode(
                    GROUP, root, seed=17, causal_flow=root / "flow.safetensors"
                )
            self.assertEqual(rate, 24000)
            self.assertEqual(first.shape, (2880,))
            self.assertEqual(first.dtype, np.float32)
            self.assertEqual([c.args[-1] for c in mel.call_args_list], [False, True])
            np.testing.assert_array_equal(first, repeat)
            self.assertTrue(torch.equal(torch.random.get_rng_state(), rng))


if __name__ == "__main__":
    unittest.main()

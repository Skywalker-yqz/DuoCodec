"""Check integration with the two public model output layouts."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

import numpy as np

from . import __main__ as cli


GROUP = [0, 1023, 1024, 1025, 5119]


class InterfaceTest(unittest.TestCase):
    def test_flat_and_generated(self):
        self.assertEqual(cli.read_groups(GROUP), [GROUP])
        self.assertEqual(
            cli.read_groups({"codec": "DuoCodec", "codes": 2 * GROUP, "text": "Hello"}),
            [GROUP, GROUP],
        )

    def test_rejects_wrong_format(self):
        for invalid in (
            [],
            [False] + GROUP[1:],
            GROUP[:-1],
            GROUP + [0],
            GROUP[:3] + [22, 23],
            {"codec": "acoustic-25hz", "codes": GROUP},
            {"tick_ms": 120, "ticks": [{"start_ms": 120, "codes": []}]},
            {"tick_ms": 120, "ticks": [{"start_ms": 0, "codes": [2]}]},
        ):
            with self.subTest(value=invalid), self.assertRaises(cli.InvalidInput):
                cli.read_groups(invalid)

    @patch.object(cli, "decode")
    def test_silence_and_timing(self, decode):
        ticks = [
            {"start_ms": 120 * i, "codes": codes}
            for i, codes in enumerate([[], GROUP, GROUP, [], GROUP])
        ]
        groups = cli.read_groups({"codec": "DuoCodec", "tick_ms": 120, "ticks": ticks})
        decode.side_effect = lambda codes, *a, **k: (
            np.full(len(codes) // 5 * 2880, 0.25, np.float32),
            24000,
        )
        out = cli.render(groups, ".")
        self.assertEqual(decode.call_count, 2)
        np.testing.assert_equal(out.reshape(-1, 2880).mean(1), [0, 0.25, 0.25, 0, 0.25])

    def test_output_permissions_and_duration(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "silence.json"
            p.write_text(
                json.dumps({"tick_ms": 120, "ticks": [{"start_ms": 0, "codes": []}]})
            )
            out = p.with_suffix(".wav")
            argv = ["decode", str(p), "--decoder", tmp, "--output", str(out)]
            with redirect_stdout(StringIO()):
                cli.main(argv)
            self.assertEqual(out.stat().st_mode & 0o077, 0)
            with wave.open(str(out), "rb") as w:
                self.assertEqual(
                    (
                        w.getnframes(),
                        w.getframerate(),
                        w.getnchannels(),
                        w.getsampwidth(),
                    ),
                    (2880, 24000, 1, 2),
                )
            with self.assertRaises(cli.InvalidInput):
                cli.main(argv)

    def test_missing_or_incomplete_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(cli.InvalidInput):
                cli.check_encoder(Path(tmp))
            (Path(tmp) / "encoder.safetensors").write_bytes(b"invalid")
            with self.assertRaises(cli.InvalidInput):
                cli.check_encoder(Path(tmp))

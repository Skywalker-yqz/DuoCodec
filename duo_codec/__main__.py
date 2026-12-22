"""Encode a WAV, check DuoCodec IDs or decode Bridging DUO output to a WAV."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys
import wave

import numpy as np
import torch

from . import encode, decode

ENCODER_SHA256 = "6cc606503fafa498ea8d29fd12ddd9ecc1a9c6fdd79559ba2c131cf85628fb70"
SAMPLES_PER_GROUP = 2880
RATE = 24000


class InvalidInput(ValueError):
    """A short diagnostic safe to return on the command line."""


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, "Invalid arguments. Run the command with --help.\n")


def check_encoder(weights):
    target = weights / "encoder.safetensors"
    if not target.is_file():
        raise InvalidInput(
            "Missing encoder.safetensors. Check --weights or extract the complete DuoCodec package."
        )
    h = sha256()
    with target.open("rb") as source:
        while data := source.read(8 << 20):
            h.update(data)
    if h.hexdigest() != ENCODER_SHA256:
        raise InvalidInput(
            "Encoder checksum mismatch. Use the matching DuoCodec weights."
        )


def _grouped(codes):
    if not isinstance(codes, list) or not codes or len(codes) % 5:
        raise InvalidInput("Expected a nonempty list of complete five-code groups.")
    for i, c in enumerate(codes):
        if type(c) is not int or not 0 <= c < 5120 or ((i % 5 < 2) != (c < 1024)):
            raise InvalidInput(
                f"Invalid DuoCodec ID or phase at position {i}. Use local IDs."
            )
    return [codes[i : i + 5] for i in range(0, len(codes), 5)]


def read_groups(value):
    """Read a flat list, an EditX reply or a duplex timeline with silent ticks."""
    if isinstance(value, list):
        return _grouped(value)
    if not isinstance(value, dict) or value.get("codec", "DuoCodec") != "DuoCodec":
        raise InvalidInput(
            "Expected DuoCodec. Audio MoT acoustic-only codes require a separate 25 Hz decoder."
        )
    if "ticks" not in value:
        return _grouped(value.get("codes"))
    ticks = value["ticks"]
    if (
        "codes" in value
        or value.get("tick_ms") != 120
        or not isinstance(ticks, list)
        or not ticks
    ):
        raise InvalidInput("Expected a 120 ms duplex timeline.")
    groups = []
    for i, tick in enumerate(ticks):
        if not isinstance(tick, dict) or tick.get("start_ms") != i * 120:
            raise InvalidInput("Expected consecutive duplex ticks starting at zero.")
        codes = tick.get("codes")
        if codes == []:
            groups.append([])
        elif isinstance(codes, list) and len(codes) == 5:
            groups.extend(_grouped(codes))
        else:
            raise InvalidInput("Each tick must contain zero or five codes.")
    return groups


def render(groups, decoder_dir, **options):
    """Decode each continuous utterance and preserve the original silent intervals."""
    samples = np.zeros(len(groups) * SAMPLES_PER_GROUP, dtype=np.float32)
    index = 0
    while index < len(groups):
        if not groups[index]:
            index += 1
            continue
        start = index
        codes = []
        while index < len(groups) and groups[index]:
            codes.extend(groups[index])
            index += 1
        pcm, rate = decode(codes, decoder_dir, **options)
        if (
            rate != RATE
            or pcm.shape != ((index - start) * SAMPLES_PER_GROUP,)
            or not np.isfinite(pcm).all()
        ):
            raise InvalidInput("Unexpected decoder waveform.")
        samples[start * SAMPLES_PER_GROUP : index * SAMPLES_PER_GROUP] = pcm
    return samples


def _private(name, flags):
    return os.open(name, flags, 0o600)


def _wav(path, pcm):
    audio = np.rint(np.clip(pcm, -1, 1) * 32767).astype("<i2")
    with open(path, "xb", opener=_private) as stream, wave.open(stream, "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", ""))
        target.writeframes(audio.tobytes())


def _parser():
    root = Parser(prog="python -m duo_codec", description=__doc__, allow_abbrev=False)
    sub = root.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("verify", "Verify the bundled encoder checksum"),
        ("encode", "Write local DuoCodec IDs as a JSON list"),
        ("validate", "Check JSON IDs or a duplex timeline without decoding"),
        ("decode", "Decode JSON to a mono 24 kHz PCM16 WAV"),
    ):
        p = sub.add_parser(name, help=help_text, allow_abbrev=False)
        if name in ("verify", "encode"):
            p.add_argument(
                "--weights",
                type=Path,
                default=Path(__file__).resolve().parents[1] / "weights",
                help="Encoder weights directory (default bundled weights)",
            )
        if name != "verify":
            p.add_argument(
                "input",
                type=Path,
                help="Input PCM16 WAV" if name == "encode" else "Input JSON",
            )
        if name in ("encode", "decode"):
            p.add_argument("--output", required=True, type=Path, help="New output file")
            p.add_argument(
                "--device", default="cpu", help="cpu (default), cuda or cuda:N"
            )
        if name == "decode":
            p.add_argument(
                "--decoder",
                type=Path,
                required=True,
                help="Local directory with flow and HiFT weights",
            )
            p.add_argument(
                "--steps",
                type=int,
                default=10,
                help="Number of flow steps (default 10)",
            )
            p.add_argument(
                "--seed",
                type=int,
                default=0,
                help="Nonnegative sampling seed (default 0)",
            )
            p.add_argument(
                "--causal-flow",
                type=Path,
                help="Optional compatible causal SafeTensors flow",
            )
    return root


def main(argv=None):
    p = _parser()
    args = p.parse_args(argv)
    if args.command in ("encode", "decode"):
        if not re.fullmatch("cpu|cuda(?::[0-9]+)?", args.device):
            raise InvalidInput("Select cpu, cuda or cuda:N.")
        if args.device.startswith("cuda") and (
            not torch.cuda.is_available()
            or int(args.device.partition(":")[2] or 0) >= torch.cuda.device_count()
        ):
            raise InvalidInput("The selected device is unavailable.")
        if (
            args.output.exists()
            or args.output.is_symlink()
            or not args.output.parent.is_dir()
        ):
            raise InvalidInput("Choose a new output file in an existing directory.")
    if args.command in ("verify", "encode"):
        check_encoder(args.weights)
    if args.command == "verify":
        result = {"encoder_sha256": ENCODER_SHA256}
    else:
        if args.command == "encode":
            codes = encode(args.input, args.weights, device=args.device)
            groups = _grouped(codes)
            with open(args.output, "x", encoding="utf-8", opener=_private) as stream:
                json.dump(codes, stream)
                stream.write("\n")
        else:
            groups = read_groups(json.loads(args.input.read_text(encoding="utf-8")))
        result = {
            "groups": len(groups),
            "codes": sum(map(len, groups)),
            "duration_ms": 120 * len(groups),
        }
        if args.command == "decode":
            if args.steps < 1 or not 0 <= args.seed < 2**63:
                raise InvalidInput(
                    "Use a positive step count and a nonnegative 63-bit seed."
                )
            pcm = render(
                groups,
                args.decoder,
                device=args.device,
                steps=args.steps,
                seed=args.seed,
                causal_flow=args.causal_flow,
            )
            _wav(args.output, pcm)
            result.update(sample_rate=RATE, samples=len(pcm))
    print(json.dumps({"codec": "DuoCodec", **result}))


def entrypoint():
    try:
        main()
        return
    except InvalidInput as exc:
        message = str(exc)
    except (ImportError, ModuleNotFoundError):
        message = "Check the dependencies and the Step-Audio-EditX source directory in PYTHONPATH."
    except (UnicodeError, json.JSONDecodeError):
        message = "Expected UTF-8 JSON."
    except OSError:
        message = "Check local file paths, permissions and free space."
    except Exception:
        message = "Check the input format, model revision, decoder dependencies and available memory."
    print("error: " + message, file=sys.stderr)
    raise SystemExit(2)


if __name__ == "__main__":
    entrypoint()

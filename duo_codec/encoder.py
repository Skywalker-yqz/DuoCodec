"""DuoCodec local waveform encoder. The output contains five IDs per 120 ms group."""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load_file
from torch import Tensor, nn
from torch.nn import functional as F

_RATE = 24_000
_HOP = 480
_FFT = 1920
_WIDTH = 448
_HEADS = 8
_BOS, _EOS = 5121, 5122


def _read_wav(path: str | Path) -> np.ndarray:
    """Read mono/stereo PCM16 and resample once before splitting the recording."""
    try:
        with wave.open(str(path), "rb") as source:
            count = source.getnframes()
            rate = source.getframerate()
            channels = source.getnchannels()
            if (
                channels not in (1, 2)
                or source.getsampwidth() != 2
                or source.getcomptype() != "NONE"
            ):
                raise ValueError("Expected a mono or stereo PCM16 WAV file.")
            if not 8000 <= rate <= 192000:
                raise ValueError("WAV sample rate must be between 8 and 192 kHz.")
            if count * 1000 < rate * 120:
                raise ValueError("Provide at least 120 ms of audio.")
            raw = source.readframes(count)
    except (OSError, wave.Error, EOFError, OverflowError):
        raise ValueError("Cannot read the input as a PCM16 WAV file.") from None
    if len(raw) != count * channels * 2:
        raise ValueError("Truncated WAV input.")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(count, channels)
    mono = samples.mean(axis=1) / 32768.0
    if rate == _RATE:
        return mono
    from scipy.signal import resample_poly

    unit = math.gcd(rate, _RATE)
    return resample_poly(mono, _RATE // unit, rate // unit).astype(np.float32)


def _chunks(samples: np.ndarray):
    """Find a quiet 40 ms interval near each cut. Keep the remainder of the signal."""
    search = 3 * _RATE
    while len(samples) > 24 * _RATE:
        start = 20 * _RATE
        if len(samples) < 24.5 * _RATE:
            start = len(samples) // 2 - search // 2
        region = samples[start : start + search]
        windows = np.lib.stride_tricks.sliding_window_view(region, 2 * _HOP)[::_HOP]
        quiet = int(np.argmin(np.mean(windows**2, axis=1)))
        cut = start + (quiet + 1) * _HOP
        yield samples[:cut]
        samples = samples[cut:]
    yield samples


def _filters() -> Tensor:
    """Eighty Slaney mel bands from 0 to 8 kHz, normalized by triangle area."""
    step = np.log(6.4) / 27.0
    mel = np.linspace(0, 15 + np.log(8.0) / step, 82)
    edges = np.where(mel < 15, mel * (1000 / 15), 1000 * np.exp((mel - 15) * step))
    bins = np.fft.rfftfreq(_FFT, 1 / _RATE)
    slopes = bins - edges[:, None]
    delta = np.diff(edges)[:, None]
    triangles = np.minimum(slopes[:-2] / delta[:-1], -slopes[2:] / delta[1:])
    weights = np.maximum(0, triangles).astype(np.float32)
    weights *= (2 / (edges[2:] - edges[:-2]))[:, None]
    return torch.from_numpy(weights)


def _mel_image(samples: np.ndarray) -> Tensor:
    """Normalize each segment into the 8-bit log-mel grid expected by the encoder."""
    pad = (_FFT - _HOP) // 2
    signal = F.pad(torch.from_numpy(samples)[None], (pad, pad), mode="reflect")
    spectrum = torch.stft(
        signal,
        _FFT,
        hop_length=_HOP,
        window=torch.hann_window(_FFT, dtype=torch.float32),
        center=False,
        return_complex=True,
    )
    magnitude = (torch.view_as_real(spectrum).square().sum(dim=-1) + 1e-9).sqrt()
    bands = (_filters() @ magnitude[0]).clamp_min(1e-5).log().flip(0).numpy()
    low, high = np.percentile(bands, (5, 95))
    if high - low <= 1e-6:
        low, high = bands.min(), bands.max()
    if high - low <= 1e-6:
        return torch.zeros((1, 1, *bands.shape), dtype=torch.float32)
    pixels = (np.clip(bands, low, high) - low) / (high - low)
    image = np.rint(pixels * 255).astype(np.float32) / 255
    return torch.from_numpy(image)[None, None]


def _positions(x: Tensor, steps: int) -> Tensor:
    indices = torch.arange(steps, device=x.device, dtype=torch.float32)
    even = torch.arange(0, _WIDTH, 2, device=x.device, dtype=torch.float32)
    angles = indices[:, None] * torch.exp(even * (-math.log(10000.0) / _WIDTH))
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(x.dtype)


def _heads(x: Tensor) -> Tensor:
    return x.unflatten(-1, (_HEADS, _WIDTH // _HEADS)).transpose(1, 2)


def _attention(query: Tensor, key: Tensor, value: Tensor, projection: nn.Linear) -> Tensor:
    mixed = F.scaled_dot_product_attention(_heads(query), key, value)
    return projection(mixed.transpose(1, 2).flatten(2))


class _DecoderCache:
    """Each layer caches its acoustic memory and the keys and values of the prefix."""

    def __init__(self, layer: nn.TransformerDecoderLayer, memory: Tensor, steps: int):
        self.layer = layer
        cross = layer.multihead_attn
        self.query, key, value = cross.in_proj_weight.chunk(3)
        self.bias, key_bias, value_bias = cross.in_proj_bias.chunk(3)
        self.keys = _heads(F.linear(memory, key, key_bias))
        self.values = _heads(F.linear(memory, value, value_bias))
        self.history = memory.new_empty((2, 1, _HEADS, steps, _WIDTH // _HEADS))

    def step(self, hidden: Tensor, pos: int) -> Tensor:
        layer = self.layer
        attn = layer.self_attn
        q, k, v = F.linear(hidden, attn.in_proj_weight, attn.in_proj_bias).chunk(3, dim=-1)
        self.history[0, :, :, pos : pos + 1] = _heads(k)
        self.history[1, :, :, pos : pos + 1] = _heads(v)
        keys, values = self.history[:, :, :, : pos + 1]
        hidden = layer.norm1(hidden + _attention(q, keys, values, attn.out_proj))
        query = F.linear(hidden, self.query, self.bias)
        context = _attention(query, self.keys, self.values, layer.multihead_attn.out_proj)
        hidden = layer.norm2(hidden + context)
        return layer.norm3(hidden + layer.linear2(F.gelu(layer.linear1(hidden))))


def _valid_slots(device: torch.device) -> Tensor:
    # Row 0 allows the end marker only at boundaries after a complete group.
    allowed = torch.zeros((3, _EOS + 1), dtype=torch.bool, device=device)
    allowed[:2, :1024] = True
    allowed[0, _EOS] = True
    allowed[2, 1024:5120] = True
    return allowed


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential()
        channels = (1, 80, 160, 288, _WIDTH)
        # The checkpoint numbers convolutional blocks in groups of four.
        for index, (inputs, outputs) in enumerate(zip(channels, channels[1:])):
            conv = nn.Conv2d(inputs, outputs, 3, stride=(2, 1), padding=1)
            self.stem.add_module(str(4 * index), conv)
            self.stem.add_module(str(4 * index + 1), nn.BatchNorm2d(outputs))
            self.stem.add_module(str(4 * index + 2), nn.GELU())
        self.bridge = nn.Linear(_WIDTH, _WIDTH)
        settings = dict(
            d_model=_WIDTH,
            nhead=_HEADS,
            dim_feedforward=1792,
            activation="gelu",
            batch_first=True,
            dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(**settings), 7, enable_nested_tensor=False
        )
        self.embedding = nn.Embedding(_EOS + 1, _WIDTH)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**settings), 5)
        self.output_head = nn.Linear(_WIDTH, _EOS + 1)

    def forward(self, image: Tensor) -> list[int]:
        features = F.adaptive_avg_pool2d(self.stem(image), (1, None)).squeeze(2)
        frames = self.bridge(features.transpose(1, 2))
        # One token group per six mel frames with up to three extra groups for EOS.
        limit = 5 * (math.ceil(frames.size(1) / 6) + 3)
        positions = _positions(frames, max(frames.size(1), limit))
        memory = self.encoder(frames + positions[: frames.size(1)])
        layers = [_DecoderCache(layer, memory, limit) for layer in self.decoder.layers]
        allowed = _valid_slots(image.device)
        token = torch.full((1, 1), _BOS, dtype=torch.long, device=image.device)
        result = []
        for pos in range(limit):
            hidden = self.embedding(token) + positions[pos]
            for layer in layers:
                hidden = layer.step(hidden, pos)
            slot = min(pos % 5, 2) if pos else 1
            scores = self.output_head(hidden).masked_fill(~allowed[slot], -torch.inf)
            token = scores.argmax(dim=-1)
            if slot == 0 and token.item() == _EOS:
                break
            result.append(token)
        return torch.cat(result, dim=1)[0].tolist()


def _load_encoder(directory: str | Path, device: torch.device) -> _Encoder:
    path = Path(directory) / "encoder.safetensors"
    if not path.is_file():
        raise ValueError("The weights directory must contain encoder.safetensors.")
    try:
        weights = load_file(str(path), device="cpu")
        with torch.device("meta"):
            model = _Encoder()
        state = {}
        for name, tensor in weights.items():
            key = name.removeprefix("backbone.").replace("stem.layers.", "stem.")
            key = key.replace("encoder.encoder.", "encoder.")
            state[key] = tensor
        expected = model.state_dict()
        if len(state) != len(weights) or state.keys() != expected.keys():
            raise ValueError("Unexpected encoder tensors.")
        for name, tensor in state.items():
            if tensor.is_floating_point() != expected[name].is_floating_point():
                raise ValueError("Unexpected encoder tensor type.")
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError("Nonfinite encoder weights.")
        model.load_state_dict(state, strict=True, assign=True)
    except (OSError, SafetensorError, RuntimeError, ValueError):
        raise ValueError("Invalid or incompatible encoder.safetensors.") from None
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    return model.eval().to(device=device, dtype=dtype)


@torch.inference_mode()
def encode(wav_path: str | Path, tokenizer_dir: str | Path, *, device="cpu") -> list[int]:
    """Encode a PCM16 WAV into local DuoCodec IDs using weights in tokenizer_dir.

    Each group has two IDs in [0, 1024) followed by three in [1024, 5120).
    Audio is downmixed and resampled to 24 kHz before inference.
    """
    target = torch.device(device)
    if target.type not in {"cpu", "cuda"}:
        raise ValueError("Choose cpu, cuda or cuda:N.")
    waveform = _read_wav(wav_path)
    model = _load_encoder(tokenizer_dir, target)
    ids = []
    for segment in _chunks(waveform):
        image = _mel_image(segment).to(model.embedding.weight)
        ids.extend(model(image))
    return ids

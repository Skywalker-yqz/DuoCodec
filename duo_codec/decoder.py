"""Offline DuoCodec synthesis with local Step-Audio-EditX decoder weights."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# Only these exact public files can take the restricted PyTorch loading path.
# All replacement weights must be flat SafeTensors state dictionaries.
_PUBLIC = {
    "flow.pt": (
        615269316,
        "37f18fcb9c374bb8d8ae229e2f7618b6effaa208609bd0407fc661234125531c",
    ),
    "hift.pt": (
        83390254,
        "3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879",
    ),
}
_RATE = 24000


def _pairs(codes):
    """Convert a local 120 ms group to three 25 Hz dual-codebook positions."""
    if not isinstance(codes, list) or not codes or len(codes) % 5:
        raise ValueError("Expected a nonempty list of complete five-code groups")
    for index, code in enumerate(codes):
        low, high = (0, 1024) if index % 5 < 2 else (1024, 5120)
        if type(code) is not int or not low <= code < high:
            raise ValueError("Invalid code type, range or position within a group")
    groups = torch.tensor(codes, dtype=torch.long).view(-1, 5)
    # Row 1024 pads the first codebook's third position. Each ID from the
    # second codebook therefore needs one extra offset in the embedding.
    first = F.pad(groups[:, :2], (0, 1), value=1024)
    return torch.stack((first, groups[:, 2:] + 1), dim=-1).view(1, -1, 2)


def _file(root, name):
    safe = root / f"{name}.safetensors"
    return safe if safe.exists() else root / f"{name}.pt"


def _state(path):
    if not path.is_file():
        raise ValueError("Missing local decoder weights")
    if path.suffix == ".safetensors":
        from safetensors import SafetensorError
        from safetensors.torch import load_file

        try:
            return load_file(str(path), device="cpu")
        except (OSError, SafetensorError):
            raise ValueError("Cannot load decoder SafeTensors") from None
    if path.name not in _PUBLIC:
        raise ValueError("Custom decoder weights require SafeTensors")
    size, digest = _PUBLIC[path.name]
    if path.stat().st_size != size:
        raise ValueError("Unrecognized decoder file size")
    with path.open("rb") as source:
        payload = source.read(size + 1)
    if len(payload) != size or sha256(payload).hexdigest() != digest:
        raise ValueError("Unrecognized decoder checksum")
    # Deserialize the *same* verified bytes. Never evaluate a model directory's YAML.
    return torch.load(BytesIO(payload), map_location="cpu", weights_only=True)


def _models():
    """Build only the public layers needed for unprompted offline decoding."""
    try:
        from stepvocoder.cosyvoice2.embedding.dual_codebook import DualCodebookEmbedding
        from stepvocoder.cosyvoice2.flow.decoder_dit import DiT
        from stepvocoder.cosyvoice2.hifigan.f0_predictor import ConvRNNF0Predictor
        from stepvocoder.cosyvoice2.hifigan.generator import HiFTGenerator
        from stepvocoder.cosyvoice2.transformer.upsample_encoder_v2 import (
            UpsampleConformerEncoderV2,
        )
    except ImportError:
        raise ImportError(
            "Install the Step-Audio-EditX stepvocoder source and decoder dependencies"
        ) from None

    flow = nn.Module()
    flow.input_embedding = DualCodebookEmbedding(vocab_size=5121, input_size=512)
    flow.spk_embed_affine_layer = nn.Linear(192, 80)
    flow.encoder = UpsampleConformerEncoderV2(
        input_size=512, output_size=512, attention_heads=8, attention_dropout_rate=0.1
    )
    flow.encoder_proj = nn.Linear(512, 80)
    flow.decoder = nn.Module()
    flow.decoder.estimator = DiT(
        in_channels=320, out_channels=80, depth=16, hidden_size=512
    )
    hift = HiFTGenerator(
        sampling_rate=_RATE,
        upsample_rates=[8, 5, 3],
        upsample_kernel_sizes=[16, 11, 7],
        source_resblock_kernel_sizes=[7, 7, 11],
        source_resblock_dilation_sizes=[[1, 3, 5] for _ in range(3)],
        f0_predictor=ConvRNNF0Predictor(),
    )
    return flow, hift


def _mask(length, group_size, device, history=None):
    """A frame may see its own group and the history preceding that group."""
    positions = torch.arange(length, device=device)
    start = (positions // group_size * group_size)[:, None]
    visible = positions < start + group_size
    if history is not None:
        visible &= positions >= start - history
    return visible.unsqueeze(0)


def _causal_encode(encoder, x, lengths):
    """Run a compatible causal flow's encoder in parallel over 120 ms groups."""
    x, pos, _ = encoder.embed(x, None)
    conv = encoder.pre_lookahead_layer
    residual = x.transpose(1, 2)
    for layer in (conv.conv1, conv.conv2):
        residual = layer(F.pad(residual, (layer.kernel_size[0] - 1, 0)))
        if layer is conv.conv1:
            residual = F.leaky_relu(residual)
    x = x + residual.transpose(1, 2)
    for group_size, layers in ((3, encoder.encoders), (6, encoder.up_encoders)):
        if group_size == 6:
            x, _ = encoder.up_layer(x.transpose(1, 2), lengths)
            x, pos, _ = encoder.up_embed(x.transpose(1, 2), None)
        visible = _mask(x.shape[1], group_size, x.device)
        for layer in layers:
            x = layer(x, visible, pos)[0]
    return encoder.after_norm(x)


def _mel(flow, pairs, steps, causal):
    lengths = pairs.new_tensor([pairs.shape[1]])
    embedded = flow.input_embedding(pairs)
    if causal:
        features = _causal_encode(flow.encoder, embedded, lengths)
    else:
        features = flow.encoder(embedded, lengths)[0]
    means = flow.encoder_proj(features).transpose(1, 2).contiguous()
    device = means.device
    frames = means.shape[-1]
    visible = (
        _mask(frames, 6, device, history=96)
        if causal
        else torch.ones(1, 1, frames, dtype=torch.bool, device=device)
    )

    # Conditional and unconditional passes share the same initial Gaussian noise.
    # No reference waveform or speaker vector is required or read.
    speaker = flow.spk_embed_affine_layer(means.new_zeros(1, 192))
    context = torch.cat((means, torch.zeros_like(means)))
    voices = torch.cat((speaker, torch.zeros_like(speaker)))
    prompt = torch.zeros_like(context)
    progress = torch.linspace(0, 1, steps + 1, device=device, dtype=means.dtype)
    times = 1 - torch.cos(progress * (torch.pi / 2))
    mel = torch.randn_like(means)
    for t, dt in zip(times[:-1], times.diff()):
        conditioned, baseline = flow.decoder.estimator(
            mel.expand(2, -1, -1),
            visible.expand(2, -1, -1),
            context,
            t.expand(2),
            voices,
            prompt,
        ).chunk(2)
        mel = mel + dt * (1.7 * conditioned - 0.7 * baseline)
    return mel


@torch.inference_mode()
def decode(
    codes: list[int],
    decoder_dir: str | Path,
    *,
    device: str = "cpu",
    steps: int = 10,
    seed: int = 0,
    causal_flow: str | Path | None = None,
) -> tuple[np.ndarray, int]:
    """Decode complete groups to mono float32 audio at 24 kHz.

    The local directory contains flow and HiFT weights. A compatible causal
    SafeTensors flow can replace the standard flow. HiFT renders a full utterance
    in either case. No waveform prompt or speaker conditioning is supplied.
    """
    pairs = _pairs(codes)
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    try:
        target = torch.device(device)
    except (RuntimeError, TypeError):
        raise ValueError("Choose cpu or cuda") from None
    if target.type not in ("cpu", "cuda"):
        raise ValueError("Choose cpu or cuda")
    root = Path(decoder_dir)
    if causal_flow is None:
        flow_path = _file(root, "flow")
    else:
        flow_path = Path(causal_flow)
        if flow_path.suffix != ".safetensors":
            raise ValueError("The causal flow must be a SafeTensors state dictionary")
    hift_path = _file(root, "hift")
    if not flow_path.is_file() or not hift_path.is_file():
        raise ValueError("Missing local decoder weights")
    gpu = target.type == "cuda"
    devices = [target] if gpu else []
    with torch.random.fork_rng(devices=devices):
        flow, hift = _models()
        for module, path in ((flow, flow_path), (hift, hift_path)):
            state = _state(path)
            try:
                module.load_state_dict(state, strict=True)
            except RuntimeError:
                raise ValueError("Incompatible decoder keys or tensor shapes") from None
            del state
            module.eval().to(device=target, dtype=torch.float32)
        torch.random.default_generator.manual_seed(seed)
        if gpu:
            with torch.cuda.device(target):
                torch.cuda.manual_seed(seed)
        mel = _mel(flow, pairs.to(target), steps, causal_flow is not None)
        samples = hift.inference(mel)[0].flatten().float().cpu().numpy()
    if samples.size != len(codes) // 5 * 2880 or not np.isfinite(samples).all():
        raise RuntimeError("Unexpected waveform length or non-finite decoder output")
    return samples, _RATE

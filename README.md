<h1 align="center"><img src="docs/assets/duocodec/header.png" alt="DuoCodec" width="356" /></h1>

<p align="center">English | <a href="README.zh-CN.md">简体中文</a></p>

<h3 align="center">A 24 kHz Speech Codec for&nbsp;Skydive&nbsp;Duo</h3>

<p align="center">
  <a href="#encode"><img src="https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F%2024%20kHz%20Audio-7050ad?style=for-the-badge" alt="🎙️ 24 kHz Audio" /></a>
  <a href="#format"><img src="https://img.shields.io/badge/%F0%9F%A7%A9%205--Code%20Groups-367ab5?style=for-the-badge" alt="🧩 5-Code Groups" /></a>
  <a href="#timeline"><img src="https://img.shields.io/badge/%E2%8F%B1%EF%B8%8F%20120%20ms%20Ticks-548c38?style=for-the-badge" alt="⏱️ 120 ms Ticks" /></a>
  <a href="#decode"><img src="https://img.shields.io/badge/%F0%9F%94%8A%20Offline%20Decode-cb8625?style=for-the-badge" alt="🔊 Offline Decode" /></a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.27098"><img src="https://img.shields.io/badge/%F0%9F%93%98%20Paper-b53f4c?style=flat-square" alt="📘 Paper" height="23" /></a>
  <a href="https://arxiv.org/pdf/2612.27098"><img src="https://img.shields.io/badge/%F0%9F%93%84%20PDF-b53f4c?style=flat-square" alt="📄 PDF" height="23" /></a>
  <a href="https://huggingface.co/Skywalker0410/SkydiveDuo"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20HF%20Model-cb8625?style=flat-square" alt="🤗 HF Model" height="23" /></a>
  <a href="https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo"><img src="docs/assets/duocodec/modelscope.svg" alt="ModelScope" height="23" /></a>
  <a href="https://skywalker-yqz.github.io/SkydiveDuo/"><img src="https://img.shields.io/badge/%F0%9F%8C%90%20Project%20Page-367ab5?style=flat-square" alt="🌐 Project Page" height="23" /></a>
  <a href="https://github.com/Skywalker-yqz/DuoCodec"><img src="https://img.shields.io/badge/%F0%9F%92%BB%20GitHub-30363d?style=flat-square" alt="💻 GitHub" height="23" /></a>
  <a href="https://github.com/Skywalker-yqz/SkydiveDuo"><img src="https://img.shields.io/badge/%F0%9F%8E%99%EF%B8%8F%20Skydive%20Duo-7050ad?style=flat-square" alt="🎙️ Skydive Duo" height="23" /></a>
</p>

<p align="center">
  <a href="#quick-start"><img src="https://img.shields.io/badge/PyTorch-548c38?style=flat-square" alt="PyTorch" /></a>
  <a href="#weights"><img src="https://img.shields.io/badge/SafeTensors-367ab5?style=flat-square" alt="SafeTensors" /></a>
  <a href="#deployment"><img src="https://img.shields.io/badge/CPU%20%C2%B7%20CUDA-7050ad?style=flat-square" alt="CPU · CUDA" /></a>
</p>

<p align="center"><a href="#demo">Demo&nbsp;Video</a> · <a href="#speech-samples"><strong>🎧 Listen</strong></a> · <a href="#quick-start">Quick&nbsp;Start</a> · <a href="#encode">Encode</a> · <a href="#timeline">Duplex</a> · <a href="#decode">Decode</a>&nbsp;·&nbsp;<a href="#api">Python&nbsp;API</a>&nbsp;·&nbsp;<a href="#citation">Citation</a></p>

<p align="center"><img src="docs/assets/duocodec/codec-format.png" alt="An example 120 ms group with two linguistic and three acoustic codes. Each silent tick preserves 2,880 samples." width="100%" /></p>

<a id="news"></a>

## 📰 News

- **2026-12-22** · [Code released on GitHub](https://github.com/Skywalker-yqz/DuoCodec).
- **2026-12-22** · Skydive Duo weights released on [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) and [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo).
- **2026-12-16** · [Paper released on arXiv](https://arxiv.org/abs/2612.27098).
- **2026-12-16** · [Demo video](#demo) and [speech samples](#speech-samples) released.
- **2026-12-14** · [Project webpage released](https://skywalker-yqz.github.io/SkydiveDuo/).

<a id="contents"></a>

## 🧭 Contents

- [Skydive Duo · Takeaways](#highlights) · [Demo Video](#demo) · [Speech Samples](#speech-samples) · [Quick Start](#quick-start) · [Encoder Weights](#weights)
- [Deployment Options](#deployment) · [Encode a WAV](#encode) · [Five-Code Format](#format) · [Full-Duplex Timeline](#timeline)
- [Speech Continuation with EditX](#editx) · [Offline Decoding](#decode) · [Python API](#api) · [Tests & Validation](#checks)
- [Developer Guides](#documentation) · [Citation](#citation) · [License](#license)

<a id="highlights"></a>

## ✨ Skydive Duo · Takeaways

- **[Bridge, Don’t Swallow](https://arxiv.org/pdf/2612.27098#page=10)**<br>
  Foundation language models need neither brute-force weight mutation nor raw signal ingestion to gain new senses, because bridging specialized boundary interfaces onto a frozen LLM unlocks lossless-backbone multimodal competence at a fraction of monolithic cost.
- **[One Brain, Dual Histories](https://arxiv.org/pdf/2612.27098#page=12)**<br>
  Full-duplex interaction is a dual-history circuit (Duo) rather than a dual-backbone monolith, allowing one frozen LLM and one shared modality tower to listen, think silently, and speak concurrently at nearly half the adaptation footprint.
- **[The Differentiable Latent Harness](https://arxiv.org/pdf/2612.27098#page=15)**<br>
  Replacing monolithic swallowing and discrete text wrappers with a differentiable latent harness preserves reasoning priors, continuous semantic bandwidth, and exact end-to-end gradients across frozen layers, enabling compact bridged specialists to surpass monolithic scale.

<a id="demo"></a>

## 🎬 Demo Video

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo"><img src="docs/assets/duocodec/demo-cover.jpg" alt="Play the Skydive Duo full-duplex speech demo" width="100%" /></a></p>

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo">▶ Watch the demo (2:40)</a> · <a href="https://skywalker-yqz.github.io/SkydiveDuo/#examples">Full-duplex video clips</a> · <a href="https://github.com/Skywalker-yqz/SkydiveDuo/releases/download/demo/Skydive_Duo.mp4">Download MP4</a></p>

<a id="speech-samples"></a>

## 🎧 Speech Samples

<p align="center"><strong><a href="https://skywalker-yqz.github.io/SkydiveDuo/#listen">▶ Listen to all 10 speech samples with transcripts</a></strong></p>

| Category | Skydive Duo-27B | Skydive Duo-313B-MoE |
| --- | --- | --- |
| Expressive speech | [▶ Reassurance](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/warm.mp3)  ·  [▶ A farewell](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/farewell.mp3) | [▶ Composure](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/calm.mp3)  ·  [▶ A tired voice](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/tired.mp3) |
| Pauses & pronunciation | [▶ Music and joy · 乐](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/music.mp3) | [▶ A pause in speech](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/pause.mp3)  ·  [▶ Two readings of 重](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/stress.mp3) |
| Code-switching | [▶ AI agent](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/agent.mp3)  ·  [▶ Coffee and a roadmap](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/coffee.mp3) | [▶ Code review](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/code.mp3) |

<a id="quick-start"></a>

## 🚀 Quick Start

Start on Linux with Python 3.10 and Git LFS. The repository includes the encoder weights. You can encode a WAV and validate its codes without a language model or a waveform decoder.

```bash
git lfs install
git clone https://github.com/Skywalker-yqz/DuoCodec.git
cd DuoCodec
git lfs pull
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 safetensors==0.5.2 scipy==1.15.1 einops==0.7.0
python -m pip check
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m duo_codec verify
mkdir -p local outputs
```

Validate one [five-code group](#format) without a WAV or a decoder.

```bash
printf '%s\n' '[12,13,1050,1051,1052]' > outputs/group.json
python -m duo_codec validate outputs/group.json
```

```json
{"codec": "DuoCodec", "groups": 1, "codes": 5, "duration_ms": 120}
```

<a id="weights"></a>

## 📦 Encoder Weights

The Git LFS file [`weights/encoder.safetensors`](weights/encoder.safetensors) contains 207 tensors and buffers. Four convolutional blocks feed seven Transformer encoder layers and a five-layer autoregressive decoder. The model predicts local audio IDs. [Weight details](weights/README.md) · [Manifest](SHA256SUMS)

```bash
sha256sum -c SHA256SUMS
python -m duo_codec verify --weights weights
```

<a id="deployment"></a>

## 🧰 Deployment Options

| Task | Local inputs | Output |
| --- | --- | --- |
| [`verify`](#weights) | Encoder weights | SHA-256 digest |
| [`encode`](#encode) | PCM16 WAV + encoder weights | Flat JSON array of local IDs |
| [`validate`](#formats) | Code array, EditX reply, or duplex timeline | Group count, code count and duration |
| [`decode`](#decode) | Valid JSON + stepvocoder + flow and HiFT weights | 24 kHz mono PCM16 WAV |

Encoding runs in FP32 on CPU and FP16 on CUDA. To use an existing CUDA environment, keep its compatible PyTorch build, install the remaining [dependencies](requirements.txt), and pass `--device cuda:0` to `encode` or `decode`. Exact agreement between devices is unverified.

<a id="encode"></a>

## 🎙️ Encode a WAV

Save a mono or stereo PCM16 WAV of at least 120 ms as `local/input.wav`. The [encoder](duo_codec/encoder.py) accepts 8–192 kHz audio, mixes it down to mono, resamples it to 24 kHz, and splits long recordings near quiet intervals. Each segment lasts at most 24 seconds.

```bash
python -m duo_codec encode local/input.wav --output outputs/codes.json
python -m duo_codec validate outputs/codes.json
```

The model chooses the final group, so the reconstructed duration can differ from the recording. Use a new output filename each time.

<a id="format"></a>

## 🧩 Five-Code Format

The [full-resolution schedule in Appendix A.2](https://arxiv.org/pdf/2612.27098#page=21) uses five 24 ms slots per **120 ms** tick. Keep the raw local IDs without adding a text-vocabulary offset.

| Slot | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | Linguistic 1 | Linguistic 2 | Acoustic 1 | Acoustic 2 | Acoustic 3 |
| Range | 0–1023 | 0–1023 | 1024–5119 | 1024–5119 | 1024–5119 |
| Example | 12 | 13 | 1050 | 1051 | 1052 |

The [decoder](duo_codec/decoder.py) maps `[a,b,c,d,e]` to `[(a,c+1),(b,d+1),(1024,e+1)]` internally. These three positions yield six Mel frames and **2,880 samples**.

<a id="formats"></a>

### 📥 Supported JSON inputs

| Source | Input to `validate` and `decode` |
|:---|:---|
| [WAV encoder](#encode) | A flat array of one or more complete groups |
| [EditX](#editx) | A reply object with a nonempty `codes` array in groups of five |
| [Duplex probe](#timeline) | A timeline object with `tick_ms: 120` and a `ticks` array. Each tick has five IDs or `[]` for silence. |

[Audio MoT](https://github.com/Skywalker-yqz/SkydiveDuo#audio-mot) emits `acoustic-25hz` pairs. These require a separate acoustic-only decoder.

<a id="timeline"></a>

## ⏱️ Full-Duplex Timeline

In [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#duplex), the 16 kHz listening tower supplies continuous features. The speaking stream emits DuoCodec IDs when the gate opens. A closed gate emits `[]` while all four histories advance.

<p align="center"><img src="docs/assets/duocodec/duplex.png" alt="Skydive Duo listening, thinking, replying and speaking on a synchronized timeline" width="100%" /></p>

Ticks start at zero and advance by 120 ms. This example contains one voiced tick and one silent tick. The result is **2 groups, 5 codes, 240 ms**.

```bash
cat > outputs/timeline.json <<'JSON'
{
  "codec": "DuoCodec",
  "tick_ms": 120,
  "ticks": [
    {"start_ms": 0, "codes": [12, 13, 1050, 1051, 1052]},
    {"start_ms": 120, "codes": []}
  ]
}
JSON
python -m duo_codec validate outputs/timeline.json
```

<a id="editx"></a>

## 🔗 Speech Continuation with EditX

Clone [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#quick-start) beside this repository, install its dependencies in the active environment, and download the EditX checkpoint from [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) or [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) to `../Model/Bridging DUO-EditX`. Set `DUO_LANGUAGE` and `DUO_VOICE` to absolute paths as described in the [bridge guide](https://github.com/Skywalker-yqz/SkydiveDuo/blob/main/BRIDGES.md). Start in `DuoCodec/`.

Use the first group from `encode` as a prefix. The total budget includes the prefix, so `--steps 50` continues five input IDs for nine more groups. Choose a multiple of five greater than the prefix length.

<details>
<summary>🧩 Extract a five-code prefix and continue it with EditX</summary>

```bash
python - <<'PY'
import json
from pathlib import Path
ids = json.loads(Path("outputs/codes.json").read_text())
with open("outputs/prefix.json", "x") as f:
    json.dump(ids[:5], f)
PY
(cd ../SkydiveDuo && python -m bridging_duo editx "../Model/Bridging DUO-EditX" \
    --prefix ../DuoCodec/outputs/prefix.json --steps 50 --output ../DuoCodec/outputs/reply.json)
python -m duo_codec validate outputs/reply.json
```

</details>

<a id="decode"></a>

## 🔊 Offline Decoding

For playback, obtain [`flow.pt` and `hift.pt`](https://huggingface.co/stepfun-ai/Step-Audio-EditX/tree/5fe2f8a05c2353301ad47d3c1747b262115da138/CosyVoice-300M-25Hz) under the provider’s terms and place them in `local/CosyVoice-300M-25Hz/`. The commands below select the matching [stepvocoder source](https://github.com/stepfun-ai/Step-Audio-EditX/tree/a652e87052c109e26f616d60971376ff47a829d4/stepvocoder) and reconstruct the WAV encoded above. See the [file checksums](duo_codec/README.md) for the expected revisions.

```bash
git clone --filter=blob:none --sparse https://github.com/stepfun-ai/Step-Audio-EditX.git local/Step-Audio-EditX
git -C local/Step-Audio-EditX sparse-checkout set stepvocoder
git -C local/Step-Audio-EditX checkout --detach a652e87052c109e26f616d60971376ff47a829d4
export PYTHONPATH="$PWD/local/Step-Audio-EditX${PYTHONPATH:+:$PYTHONPATH}"
export DUO_DECODER="$PWD/local/CosyVoice-300M-25Hz"
python -m duo_codec decode outputs/codes.json --decoder "$DUO_DECODER" --output outputs/reconstructed.wav
```

Use `outputs/reply.json` or `outputs/timeline.json` in place of `outputs/codes.json` to render a reply. The renderer uses a neutral speaker and synthesizes contiguous voiced spans independently. It preserves every silent tick as 120 ms of digital silence.

| Option | Effect |
| --- | --- |
| `--steps 10` | Number of flow integration steps for synthesis |
| `--seed 0` | Sampling seed for playback |
| `--causal-flow FILE` | A compatible SafeTensors flow override. HiFT weights are still required. |

This interface renders complete utterances offline. The specialized causal weights used for the [paper’s latency measurements](https://arxiv.org/pdf/2612.27098#page=11) are separate from this release.

<a id="api"></a>

## 🐍 Python API

Pass a flat list of complete groups to `decode()`. For a [timeline with pauses](#timeline), use the [CLI](duo_codec/__main__.py) so silent ticks retain their duration. After [setting up playback](#decode), run this example from the repository root. It returns a one-dimensional float32 waveform.

```python
import os
from duo_codec import encode, decode

codes = encode("local/input.wav", "weights", device="cpu")
assert codes and len(codes) % 5 == 0
pcm, rate = decode(codes, os.environ["DUO_DECODER"], device="cpu", steps=10, seed=0)
assert rate == 24000
assert pcm.shape == (len(codes) // 5 * 2880,)
```

<a id="checks"></a>

## 🧪 Tests & Validation

The tests use generated waveforms and local fixtures. They cover input constraints, group ordering, timeline validation, and a CPU reference sequence. Run the suite in the Linux CPU environment above.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -v
```

<a id="documentation"></a>

## 📚 Developer Guides

| Guide | What it covers |
|:---|:---|
| [Encoder](duo_codec/encoder.py) · [Weights](weights/README.md) | Waveform preprocessing, code prediction and weight verification |
| [CLI](duo_codec/__main__.py) · [Python API](duo_codec/README.md) | Accepted JSON formats, offline playback and Python calls |
| [Decoder](duo_codec/decoder.py) · [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#codec) | Codebook mapping and playback of model outputs |

<a id="citation"></a>

## 📖 Citation

```bibtex
@article{yu2026skydive,
  title={{Skydive Duo}: Bridge, Don't Swallow--A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech},
  author={Yu, Qize and Cui, Ziteng and Chen, Yue and You, Alex and Zhang, Haojun and Chen, Duyu and Lu, Jiarui and Qin, Yan and Song, Wenxuan and He, Minghua and others},
  journal={arXiv preprint arXiv:2612.27098},
  year={2026}
}
```

<a id="license"></a>

## 📄 License

We release DuoCodec’s original code, documentation, and [encoder weights](weights/README.md) under [CC0 1.0 Universal](LICENSE). You may use, modify, and redistribute them for any purpose, including commercial use, without attribution.

We impose no additional restrictions on upstream components. Please follow the original terms for third-party code and weights, including [Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX#license-agreement).

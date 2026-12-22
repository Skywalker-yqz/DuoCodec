<h1 align="center"><img src="docs/assets/duocodec/header.png" alt="DuoCodec" width="356" /></h1>

<p align="center"><a href="README.md">English</a> | 简体中文</p>

<h3 align="center">Skydive&nbsp;Duo 的 24&nbsp;kHz 语音编解码器</h3>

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

<p align="center"><a href="#demo">演示</a> · <a href="#speech-samples"><strong>🎧 语音试听</strong></a> · <a href="#quick-start">快速开始</a> · <a href="#encode">编码</a> · <a href="#timeline">双工</a> · <a href="#decode">解码</a>&nbsp;·&nbsp;<a href="#api">Python</a>&nbsp;·&nbsp;<a href="#citation">引用</a></p>

<p align="center"><img src="docs/assets/duocodec/codec-format.png" alt="一个 120 毫秒分组含两个语言码和三个声学码。每个静音周期保留 2,880 个采样点。" width="100%" /></p>

<a id="news"></a>

## 📰 动态

- **2026-12-22** · [代码已在 GitHub 发布](https://github.com/Skywalker-yqz/DuoCodec)。
- **2026-12-22** · Skydive Duo 模型权重已在 [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) 和 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) 发布。
- **2026-12-16** · [论文已在 arXiv 发布](https://arxiv.org/abs/2612.27098)。
- **2026-12-16** · [演示视频](#demo)与[语音试听](#speech-samples)已上线。
- **2026-12-14** · [项目主页已上线](https://skywalker-yqz.github.io/SkydiveDuo/)。

<a id="contents"></a>

## 🧭 目录

- [Skydive Duo · 论文要点](#highlights) · [演示视频](#demo) · [语音试听](#speech-samples) · [快速开始](#quick-start) · [编码器权重](#weights)
- [部署方式](#deployment) · [波形编码](#encode) · [五码格式](#format) · [全双工时间线](#timeline)
- [使用 EditX 续写语音](#editx) · [离线解码](#decode) · [Python 接口](#api) · [测试与校验](#checks)
- [开发文档](#documentation) · [引用](#citation) · [许可](#license)

<a id="highlights"></a>

## ✨ Skydive Duo · 论文要点

- **[桥接，而非吞噬](https://arxiv.org/pdf/2612.27098#page=10)**<br>
  基础语言模型获得新感官，无需强行修改权重或直接吸收原始信号。将专用边界接口桥接到冻结的大语言模型上，就能保留主干原有能力，以远低于单体模型的代价获得多模态能力。
- **[一个大脑，两条历史](https://arxiv.org/pdf/2612.27098#page=12)**<br>
  全双工交互可以通过双历史回路（Duo）实现，无需双主干单体模型。一个冻结的大语言模型与一座共享模态塔，就能以接近一半的适配开销，同时聆听、静默思考和说话。
- **[可微的潜在桥接框架](https://arxiv.org/pdf/2612.27098#page=15)**<br>
  用可微的潜在桥接框架替代单体模型对信号的直接吸收和离散文本封装，可以保留推理先验、连续语义带宽以及穿过冻结层的精确端到端梯度，使轻量的桥接专家超越更大的单体模型。

<a id="demo"></a>

## 🎬 演示视频

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo"><img src="docs/assets/duocodec/demo-cover.jpg" alt="播放 Skydive Duo 全双工语音演示" width="100%" /></a></p>

<p align="center"><a href="https://skywalker-yqz.github.io/SkydiveDuo/#demo">▶ 观看演示（2:40）</a> · <a href="https://skywalker-yqz.github.io/SkydiveDuo/#examples">全双工对话片段</a> · <a href="https://github.com/Skywalker-yqz/SkydiveDuo/releases/download/demo/Skydive_Duo.mp4">下载原片</a></p>

<a id="speech-samples"></a>

## 🎧 语音试听

<p align="center"><strong><a href="https://skywalker-yqz.github.io/SkydiveDuo/#listen">▶ 在线试听全部 10 条语音，查看中英对照文本</a></strong></p>

| 类别 | Skydive Duo-27B | Skydive Duo-313B-MoE |
| --- | --- | --- |
| 语气与情绪 | [▶ 轻声安慰](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/warm.mp3)  ·  [▶ 依依惜别](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/farewell.mp3) | [▶ 沉稳语气](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/calm.mp3)  ·  [▶ 疲惫嗓音](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/tired.mp3) |
| 停顿与多音字 | [▶ 音乐与快乐 · 乐](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/music.mp3) | [▶ 句中停顿](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/pause.mp3)  ·  [▶ 重要与重复 · 重](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/stress.mp3) |
| 中英混读 | [▶ 语音对话](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/agent.mp3)  ·  [▶ 咖啡与计划](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/coffee.mp3) | [▶ 代码评审](https://skywalker-yqz.github.io/SkydiveDuo/assets/samples/code.mp3) |

<a id="quick-start"></a>

## 🚀 快速开始

以下命令使用 Linux、Python 3.10 和 Git LFS。仓库随附编码器权重，编码和校验音码无需语言模型或波形解码器。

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

用一个[五码分组](#format)检查格式，无需音频文件或解码器。

```bash
printf '%s\n' '[12,13,1050,1051,1052]' > outputs/group.json
python -m duo_codec validate outputs/group.json
```

```json
{"codec": "DuoCodec", "groups": 1, "codes": 5, "duration_ms": 120}
```

<a id="weights"></a>

## 📦 编码器权重

Git LFS 文件 [`weights/encoder.safetensors`](weights/encoder.safetensors) 包含 207 个参数与缓冲张量。四个卷积块之后是七层 Transformer 编码器和五层自回归解码器，输出本地音码 ID。[权重说明](weights/README.md) · [校验清单](SHA256SUMS)

```bash
sha256sum -c SHA256SUMS
python -m duo_codec verify --weights weights
```

<a id="deployment"></a>

## 🧰 部署方式

| 任务 | 本地输入 | 输出 |
| --- | --- | --- |
| [`verify`](#weights) | 编码器权重 | SHA-256 摘要 |
| [`encode`](#encode) | PCM16 WAV 和编码器权重 | 一维本地音码 JSON 数组 |
| [`validate`](#formats) | 音码数组、EditX 回复或双工时间线 | 分组数、音码数和时长 |
| [`decode`](#decode) | 合法 JSON、stepvocoder、flow 和 HiFT 权重 | 24 kHz 单声道 PCM16 WAV |

编码器在 CPU 上使用 FP32，在 CUDA 上使用 FP16。已有兼容 CUDA 环境时，保留当前 PyTorch，安装其余[依赖](requirements.txt)，再为 `encode` 或 `decode` 添加 `--device cuda:0`。不同设备之间的逐码一致性尚未验证。

<a id="encode"></a>

## 🎙️ 波形编码

将一段至少 120 毫秒的单声道或双声道 PCM16 WAV 保存为 `local/input.wav`。[编码器](duo_codec/encoder.py)接受 8–192 kHz 音频，先混为单声道并重采样到 24 kHz，再在低能量位置切分长音频，每段最长 24 秒。

```bash
python -m duo_codec encode local/input.wav --output outputs/codes.json
python -m duo_codec validate outputs/codes.json
```

模型自行决定在哪个分组结束，重建时长可能与原始录音不同。每次运行请使用新的输出文件名。

<a id="format"></a>

## 🧩 五码格式

[论文附录 A.2](https://arxiv.org/pdf/2612.27098#page=21) 中的全分辨率方案每 **120 毫秒** 包含五个 24 毫秒时隙。请保留原始本地 ID，无需叠加文本词表偏移。

| 槽位 | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 音码 | 语言码 1 | 语言码 2 | 声学码 1 | 声学码 2 | 声学码 3 |
| 取值 | 0–1023 | 0–1023 | 1024–5119 | 1024–5119 | 1024–5119 |
| 示例 | 12 | 13 | 1050 | 1051 | 1052 |

[解码器](duo_codec/decoder.py)在内部将 `[a,b,c,d,e]` 映射为 `[(a,c+1),(b,d+1),(1024,e+1)]`。三个双码本位置对应六帧 Mel 和 **2,880 个采样点**。

<a id="formats"></a>

### 📥 支持的 JSON 输入

| 来源 | `validate` 和 `decode` 接收的内容 |
|:---|:---|
| [WAV 编码器](#encode) | 一维音码数组，至少包含一个完整分组 |
| [EditX](#editx) | 回复对象，`codes` 数组非空，每五个音码一组 |
| [双工探测](#timeline) | 时间线对象，`tick_ms` 为 120，`ticks` 的每个周期含五个音码，静音时用 `[]`。 |

[Audio MoT](https://github.com/Skywalker-yqz/SkydiveDuo#audio-mot) 输出 `acoustic-25hz` 成对声学码，需要独立的纯声学码解码器。

<a id="timeline"></a>

## ⏱️ 全双工时间线

[Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#duplex) 的 16 kHz 听端编码器输出连续特征。发声门控开启时，说话流输出 DuoCodec 音码。门控关闭时输出 `[]`，四条流的历史继续推进。

<p align="center"><img src="docs/assets/duocodec/duplex.png" alt="Skydive Duo 的听、思考、回复和发声在同一条时间线上同步推进" width="100%" /></p>

时间线从零开始，每次递增 120 毫秒。下例包含一个有声周期和一个静音周期，得到 **2 组、5 个音码、240 毫秒**。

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

## 🔗 使用 EditX 续写语音

将 [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#quick-start) 克隆至同级目录，在当前环境中安装其依赖，从 [Hugging Face](https://huggingface.co/Skywalker0410/SkydiveDuo) 或 [ModelScope](https://www.modelscope.ai/models/Skywalker0410/SkydiveDuo) 下载 EditX 权重至 `../Model/Bridging DUO-EditX`。按[桥接指南](https://github.com/Skywalker-yqz/SkydiveDuo/blob/main/BRIDGES.md)将 `DUO_LANGUAGE` 和 `DUO_VOICE` 设为绝对路径。以下命令在 `DuoCodec/` 目录运行。

取 `encode` 输出的第一组音码作为前缀。总步数包含前缀，因此 `--steps 50` 会在五个输入音码之后再续写九组。总步数需大于前缀长度，并取五的倍数。

<details>
<summary>🧩 提取五个音码作为前缀并用 EditX 续写</summary>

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

## 🔊 离线解码

播放时，请按提供方条款获取 [`flow.pt` 和 `hift.pt`](https://huggingface.co/stepfun-ai/Step-Audio-EditX/tree/5fe2f8a05c2353301ad47d3c1747b262115da138/CosyVoice-300M-25Hz)，放入 `local/CosyVoice-300M-25Hz/`。以下命令选取对应版本的 [stepvocoder 源码](https://github.com/stepfun-ai/Step-Audio-EditX/tree/a652e87052c109e26f616d60971376ff47a829d4/stepvocoder)，并重建前文编码的语音。[文件摘要](duo_codec/README.md)可用于核对权重版本。

```bash
git clone --filter=blob:none --sparse https://github.com/stepfun-ai/Step-Audio-EditX.git local/Step-Audio-EditX
git -C local/Step-Audio-EditX sparse-checkout set stepvocoder
git -C local/Step-Audio-EditX checkout --detach a652e87052c109e26f616d60971376ff47a829d4
export PYTHONPATH="$PWD/local/Step-Audio-EditX${PYTHONPATH:+:$PYTHONPATH}"
export DUO_DECODER="$PWD/local/CosyVoice-300M-25Hz"
python -m duo_codec decode outputs/codes.json --decoder "$DUO_DECODER" --output outputs/reconstructed.wav
```

将输入文件换成 `outputs/reply.json` 或 `outputs/timeline.json` 即可合成回复。解码器使用中性说话人设置，独立合成每段连续语音，并将每个静音周期还原为 120 毫秒的静音。

| 选项 | 作用 |
| --- | --- |
| `--steps 10` | 波形合成时的 flow 积分步数 |
| `--seed 0` | 播放时的采样随机种子 |
| `--causal-flow FILE` | 可选的兼容 SafeTensors 因果 flow 权重，仍需配套 HiFT 权重。 |

本接口按完整语句离线合成。[论文延迟实验](https://arxiv.org/pdf/2612.27098#page=11)使用的专用因果权重未随此仓库发布。

<a id="api"></a>

## 🐍 Python 接口

向 `decode()` 传入按完整分组排列的一维音码列表。若输入是[含停顿的时间线](#timeline)，用[命令行](duo_codec/__main__.py)解码可保留静音时长。按[播放说明](#decode)配置环境后，从仓库根目录运行下例，返回一维 float32 波形。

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

## 🧪 测试与校验

测试使用合成波形和本地样例，覆盖音频输入约束、音码顺序、时间线校验和 CPU 参考序列。请在前述 Linux CPU 环境运行。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m unittest discover -v
```

<a id="documentation"></a>

## 📚 开发文档

| 指南 | 内容 |
|:---|:---|
| [编码器](duo_codec/encoder.py) · [权重](weights/README.md) | 波形预处理、音码预测与权重校验 |
| [命令行](duo_codec/__main__.py) · [Python 接口](duo_codec/README.md) | JSON 输入格式、离线播放与 Python 调用 |
| [解码器](duo_codec/decoder.py) · [Skydive Duo](https://github.com/Skywalker-yqz/SkydiveDuo#codec) | 码本映射与模型输出播放 |

<a id="citation"></a>

## 📖 引用

```bibtex
@article{yu2026skydive,
  title={{Skydive Duo}: Bridge, Don't Swallow--A Differentiable Latent Harness for Frozen-LM Multimodality and Full-Duplex Speech},
  author={Yu, Qize and Cui, Ziteng and Chen, Yue and You, Alex and Zhang, Haojun and Chen, Duyu and Lu, Jiarui and Qin, Yan and Song, Wenxuan and He, Minghua and others},
  journal={arXiv preprint arXiv:2612.27098},
  year={2026}
}
```

<a id="license"></a>

## 📄 许可

DuoCodec 自有代码、文档和[编码器权重](weights/README.md)均以 [CC0 1.0](LICENSE) 发布。可自由使用、修改和再分发，包括商业用途，无需署名。

我们对上游组件不附加任何限制。使用 [Step-Audio-EditX](https://huggingface.co/stepfun-ai/Step-Audio-EditX#license-agreement) 等第三方代码和权重时，请遵守其原有许可条款。

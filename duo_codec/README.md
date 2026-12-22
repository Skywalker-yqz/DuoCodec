# DuoCodec Python API / Python 接口

Run from the directory containing `duo_codec` and `weights` after following the [setup guide](../README.md). Use [encoder.py](encoder.py) to convert a PCM16 waveform into IDs. [decoder.py](decoder.py) loads a compatible external waveform model. The two stages are independent.

请先按[安装指南](../README.md)准备环境，从包含 `duo_codec` 和 `weights` 的目录运行。[encoder.py](encoder.py) 将 PCM16 波形转为音码，[decoder.py](decoder.py) 加载配套的外部波形模型。两个阶段可独立使用。

```python
import os
from duo_codec import encode, decode

codes = encode("local/input.wav", "weights", device="cpu")
assert codes and len(codes) % 5 == 0
pcm, rate = decode(codes, os.environ["DUO_DECODER"], device="cpu", steps=10, seed=0)
assert rate == 24000
assert pcm.shape == (len(codes) // 5 * 2880,)
```

## Inputs and outputs / 输入输出

- `encode(wav_path, tokenizer_dir, *, device="cpu")` reads `encoder.safetensors` from the supplied directory. It returns a flat list of Python integers. The encoder uses FP32 on CPU and FP16 on CUDA. Exact CPU and accelerator agreement has not been established.
- `encode` 从指定目录读取 `encoder.safetensors`，返回一维整数列表。编码器在 CPU 上使用 FP32，在 CUDA 上使用 FP16，尚未验证两种设备的逐值一致性。
- `decode(codes, decoder_dir, *, device="cpu", steps=10, seed=0, causal_flow=None)` returns a one-dimensional float32 NumPy array and the integer sample rate. Supply a list of complete groups. It rejects invalid types, positions, ranges and incomplete groups. The optional causal override replaces the flow module and requires the matching HiFT weights.
- `decode` 返回一维 float32 NumPy 数组及整数采样率。请提供完整的音码分组。接口会拒绝类型、相位、范围不合法及分组不完整的输入。可选因果权重仅替换 flow 模块，仍需配套的 HiFT 权重。

For local IDs `[a,b,c,d,e]`, the decoder builds `[(a,c+1),(b,d+1),(1024,e+1)]`. The padding row at index 1,024 shifts the second codebook. Do not apply this conversion yourself. Each group maps to three dual-codebook positions, six Mel frames and 2,880 waveform samples. The command-line interface also accepts `{"codec":"DuoCodec","codes":[...]}` and a duplex `ticks` timeline.

对本地音码 `[a,b,c,d,e]`，解码器构造 `[(a,c+1),(b,d+1),(1024,e+1)]`。索引 1,024 是填充行，因此第二码本的索引顺移一位。该转换由解码器执行，用户无需预处理。每组对应三个双码本位置、六帧 Mel 和 2,880 个波形采样点。命令行还接受 `{"codec":"DuoCodec","codes":[...]}` 和双工 `ticks` 时间序列。

## Local weights / 本地权重

The decoder prefers `flow.safetensors` and `hift.safetensors` when present. Each must be a compatible flat state dictionary. Otherwise it accepts only the specific upstream `.pt` files listed below. It checks their lengths and SHA-256 digests before restricted loading. A custom causal override must be a SafeTensors file with the flow parameter names at the top level. Use trusted files only.

若目录中存在 `flow.safetensors`、`hift.safetensors`，解码器优先读取兼容的扁平参数字典。否则仅接受下方指定的上游 `.pt` 文件，先核对长度和 SHA-256，再以受限模式加载。自定义因果权重必须是以 flow 参数名为顶层键的 SafeTensors 文件。请仅使用可信文件。

| File / 文件 | Bytes / 字节 | SHA-256 |
|---|---:|---|
| `flow.pt` | 615269316 | `37f18fcb9c374bb8d8ae229e2f7618b6effaa208609bd0407fc661234125531c` |
| `hift.pt` | 83390254 | `3386cc880324d4e98e05987b99107f49e40ed925b8ecc87c1f4939432d429879` |

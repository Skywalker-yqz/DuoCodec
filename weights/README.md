# DuoCodec encoder / 编码器权重

`encoder.safetensors` contains 207 tensors and buffers with 39,492,007 stored values. The four convolutional blocks feed seven Transformer encoder layers and a five-layer autoregressive decoder. The encoder consumes 80-bin Mel features from a 24 kHz signal. It restricts outputs to valid DuoCodec phases and allows an end marker at group boundaries.

`encoder.safetensors` 包含 207 个参数与缓冲张量，共 39,492,007 个存储值。四个卷积块后接七层 Transformer 编码器和五层自回归解码器。输入为从 24 kHz 信号提取的 80 维 Mel 特征。输出遵循 DuoCodec 的相位约束，仅在完整分组边界允许停止。

The file contains only the model state. The waveform synthesizer, language backbone and 16 kHz duplex input tower are separate components. Run the following from the parent directory to check the encoder against the [manifest](../SHA256SUMS) and the fingerprint embedded in the CLI.

文件只含模型状态。波形合成器、语言基座及双工的 16 kHz 输入塔为独立组件。请从上级目录运行下方命令，分别按[清单](../SHA256SUMS)及命令行内置的摘要校验编码器。

```bash
sha256sum -c SHA256SUMS
python -m duo_codec verify
```

See [the root README](../README.md) for the tested environment, input format, external dependencies and rights.

实测环境、输入格式、外部依赖和授权范围见[根目录说明](../README.md)。

# 引力波距离估计会持续向同一方向偏移吗？

[English](README.md) · [物理学](../../README.zh-CN.md) · [输入数据](distance-rows.txt) · [报告所附输出](reported-output.txt) · [文件校验](SHA256SUMS)

**只有 O4b 的中位差达到 1%。** 先用 O4a 确定正方向，要求三个时段分别在这个方向达到门槛。

|LVK 数据|配对事件|差值中位数|
|---|---:|---:|
|[O4a](https://doi.org/10.5281/zenodo.17602505)|84|+0.165%|
|[O4b](https://doi.org/10.5281/zenodo.20348005)|104|+2.386%|
|[O4c](https://doi.org/10.5281/zenodo.24406113)|67|−0.051%|

同一事件使用最高共同校准标签。D0 和 D1 分别是 IMRPhenomXPHM-SpinTaylor、SEOBNRv5PHM 给出的光度距离后验中位数。每期计算 `2 × (D1 − D0) / (D1 + D0)` 的未加权中位数。O4c 主比较使用 Bilby。后两期 171 对中有 111 对同向，符号检验不能证明幅度达到 1%。

[转录数据](distance-rows.txt)保留原表行号、事件、校准标签、分析代号和距离。0 和 1 对应 D0 和 D1，2 和 3 对应 O4c 的 RIFT 和 DINGO 附加分析。上述 LVK 数据依 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 转录。输出只列主比较。脚本在导出时损坏，未随附。

[目录论文第 3.5 节](https://arxiv.org/pdf/2612.23563v1#page=20)说明了模式不对称性遗漏等配置差异。要区分波形与采样器的影响，需要匹配配置后重做分析。不能由此推断哈勃常数偏差。

分析由 Gemini 完成。发布时核对了交付文件和结论范围，未独立复算。

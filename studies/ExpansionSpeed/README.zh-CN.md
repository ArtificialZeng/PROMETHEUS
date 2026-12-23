# DESI 低红移检验能否跨过 5%？

[English](README.md) · [物理学](../../README.zh-CN.md) · [Python](cx01_02_audit_and_verify.py) · [报告所附输出](reported-output.txt) · [文件校验](SHA256SUMS)

**四种删组检验都没有跨过 1.05。** 问题是红移从 0 到 1 的范围内，宇宙尺度因子的增长速度是否曾在两个历元之间提高超过 5%。要求任意删除四组中的一组后，单侧 95% 下限仍严格高于 1.05。

|删除的有效红移|报告的近似下限|
|---|---:|
|未删除|1.024|
|0.295|1.010|
|0.510|1.028|
|0.706|1.028|
|0.934|1.000|

假设空间平坦、持续正膨胀、声学标准尺一致，并用压缩高斯似然近似。采用[固定版本的 DESI DR2 数据](https://github.com/CobayaSampler/bao_data/tree/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2)。[均值](inputs/mean.txt)和[协方差](inputs/cov.txt)已嵌入程序。

数值搜索先在有限网格上定位区间，再细化求根，无法保证找到连续区间内的第一个交点。具体方法在看过数据后修订。验收只采纳未达门槛的结论，不能给实际增幅设上限，也不能据此判断今天是否仍在加速。

## 本地运行

在本目录执行以下命令。

```sh
python3 -m pip install numpy scipy
python3 cx01_02_audit_and_verify.py
```

分析由 Gemini 完成。发布时核对了交付文件和结论范围，未独立复算。

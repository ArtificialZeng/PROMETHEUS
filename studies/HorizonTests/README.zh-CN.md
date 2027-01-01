# AI 事件视界能否被观测？

[English](README.md) · [中文研究报告](manuscript/HorizonTests-ZH.pdf) · [英文证明稿](manuscript/HorizonTests.pdf) · [复现说明](REPRODUCE.md) · [项目首页](../../README.zh-CN.md)

**研究草稿。** 四维球对称吸积模型对脉冲响应的形状给出了可以检验的约束。我们分别研究带噪数据能恢复哪些几何量、真实训练的神经网络是否满足该约束，以及只凭历史能否判断系统还来不来得及恢复。

| 问题 | 结论与证据 |
| --- | --- |
| 几何反演的精度极限 | 在论文给出的单调吸积与标定条件下，视界半径的最优最大误差为 $\sqrt{\varepsilon}$ 量级。质量变化可以任意陡峭时，最大误差无法保证趋于零。[数值检验](results/sharpness.csv) |
| 合成几何实验 | 噪声标准差为 $10^{-6}$ 时，32 次配对试验的质量最大相对误差中位数为 1.26%。快速变化的增益一度让误差升至 76.65%。[配对数据](results/noisetrials.csv) · [事后修正](results/rescue.csv) · [新增轨迹](results/holdout.csv) |
| 真实模型的干预实验 | 五个手写数字分类器和三个小型字符预测模型共 65 个输出通道。联合调整输出层时，所有通道均在数值上偏离径向曲线。单偏置实验通过区间运算逐一排除了原点的 $5/3$ 等式。[曲线距离](results/distances.csv) · [区间证书](results/enclosed.csv) |
| 未来未知时的判断 | 在设定的控制和扰动范围内，期限为 8 个实验时间单位时，5 个通道保证恢复，13 个允许相反的两种结局，47 个必然来不及。[判定结果](results/online.csv) |

不同通道共享数据与模型。几何模拟预设了径向模型，独立的神经网络实验才检验该模型的形状假说。两者均不能判定整个人类社会是否已越过全局 AI 事件视界。

## 复核

在本目录中按 [依赖版本](requirements.txt) 配置 Python 3.12，随后运行以下命令。最后一步会重算结果文件，建议在单独副本中执行。

```bash
sha256sum -c SHA256SUMS
python scripts/verify_all.py
bash replay.sh
```

完整复现使用已保存的特征、权重和标签，无需下载数据。另附 [中文源码](manuscript/HorizonTests-ZH.tex)、[英文源码](manuscript/HorizonTests.tex) 与 [训练脚本](scripts/train.py)。

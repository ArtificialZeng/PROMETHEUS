# 退相干下的光学推断与再生记忆

[English](README.md) · [中文论文](paper/manuscript.pdf) · [LaTeX 源码](paper/manuscript.tex) · [项目目录](../../README.zh-CN.md)

**研究草稿，尚未经过同行评议。** 在 256 个二态单元的模拟中，八频反馈连续处理一百万个符号，后验均方根误差为 0.03544。单独的一位保持模式只判断多数谷的符号，需有源反馈。光谱模型、反馈速率和测量假设的适用范围见论文第 9 至 17 页。

## 这份复现包能验证什么

本研究将中性单层材料的电子结构和电子–空穴响应接入一个两偏振的薄层模型。读出后，外加模拟光电控制和抽运使谷布居执行贝叶斯滤波或一位再生保持。最关键的区分是光学极化线宽、存储基内的纯退相干以及真实改变占据的谷间弛豫。三者不能共用一个衰减参数。

文稿中的材料计算使用指定的固定晶格，含两次固定晶胞的离子弛豫。单粒子结果经 PBE 自洽求解，旋轨耦合为后处理。电子–空穴部分是光学极限、静态 RPA 屏蔽、旋量基和 Tamm–Dancoff 近似。绝对峰位未收敛。掺杂采用冻结核占据修正。没有计算三体带电激子、完整电子–声子动力学、真实泵浦速率、X 射线吸收或一百万次第一性原理时间演化。

理论中光学端口、量子跃迁和比较器分别是不同层次的模型。命题 3 的零敏感性适用于固定速率的对角纯退相干。长序列和首次失忆风险是指定参数下的有效模型结果。推断与保持的时钟各自归一化。带采样的保持模式每次读取后依赖一位短期控制信号，始终需要泵浦。没有声称已经制造可运行器件。

## 三种复现方式

在仓库的 `studies/ValleyInference` 目录执行。建议 Python 3.12，参考环境为 Linux x86-64。完整回放会更新计算结果，请在单独的工作副本中执行。所有脚本均使用随包的数据或本地安装的 PAW 数据，无需下载任何材料谱。

1. 检查附带的数据和证书。只需 NumPy 与 SciPy，检查时不运行 GPAW，不调用编译器。脚本重算全部激子本征值中的最低值、独立后验序列、有限链和光子约束等。检查总数为 24。
2. 从保存的复矩阵回放。另需 Matplotlib 和支持 C++17 的 g++。这会编译源码、生成百万步路径、独立重复与全部图表。数值结论见各 JSON。文本表中的数字为原计算的舍入值。
3. 从原子几何开始。另需 ASE、GPAW、libxc、BLAS、LAPACK 与 PAW 数据，串行 GPAW 环境需支持 POSIX fork。参考运行使用 GPAW 25.7.0 和 libxc 7.0.0。部分电子–空穴矩阵按行分四个本地进程，先将延迟加载的波函数读入内存。原始计算使用单线程 BLAS，硬件不同会影响速度。若安装问题与 GPAW 有关，可单独运行前两种复现。附有原环境的本地构建配置样本，需按本地库路径调整。

```bash
python -m pip install -r requirements.txt
sha256sum -c SHA256SUMS
bash reproduce.sh check
bash reproduce.sh replay
# 另行安装适用于本机的 GPAW 及 PAW 数据后
bash reproduce.sh full
# 有 Tectonic、Latin Modern 和 Noto CJK SC 字体时
mkdir -p runs
bash build.sh
```

若 Python 以优化模式禁用 assert，请关闭该选项再做核验。固定环境之外，随机库、简并态相位和线性规划器的实现可能改变字节级结果。全量重算时优先比较物理观测量。核验脚本包括原环境的严格回归阈值，超出时应先查误差来源。原始波函数可由脚本生成，未打包 .gpw 和已编译的二进制。仅从矩阵回放时，不需要先运行昂贵的基态计算。

## 文件索引

| 文件或目录 | 内容 |
|---|---|
| [paper/manuscript.pdf](paper/manuscript.pdf)、[paper/manuscript.tex](paper/manuscript.tex) | 18 页研究稿及源文件 |
| ground.py、prep.py、relax.py、cases.txt | 七组固定结构和两组弛豫结构。文件名依次给出化学式、网格、平面波截断、初始单侧真空和能带数，R 表示弛豫 |
| bse.py、fast.py、cell.py、qfix.py、cross.py | GPAW 光学 BSE、并行行块、二维小动量单元积分及独立直接重建 |
| results/*_soc.npz | E 以 eV 计，S 为旋量自旋投影，ik 指 K 点，下标自零开始，ne 为电子数 |
| results/*_B*.npz | 除 spectrum 与 dq 文件外，H 是未修正激子矩阵，E0 为独立粒子跃迁能，dx、dy 是光学跃迁向量，occ 已含网格权。B 后四个数依次对应屏蔽截断、屏蔽带数、价带数和导带数 |
| results/*_dq.npz、cross.npz | 各 k 对角块的修正和一份直接替换 W 的整矩阵。修正需乘 occ 后相加，见 optics.corrected |
| optics.py、scatt.py | 谷投影、相空间填充、双偏振 Maxwell 边界响应。spectrum 含复矩阵 R，实际反射振幅为 −R |
| reader.py、baseline.py、transfer.py、joint.py | 多频标定、最佳单频、密度漂移与五种电子结构模型的联合约束。所有频率相对各自中性亮峰给出 |
| cost.py、results/certificate.npz | 耗散优化。mix 为样本概率向量，m 为光子分配，w 为估计权，dual 为不等式乘子。原始和对偶浮点见证可直接重算 |
| population.py、latch.py | Lindblad 检查、精确计数链、14 步穷举、寿命公式、受扰动比较链 |
| stream.cpp、stream.py、repeats.py | C++ 精确连续时间跳跃、分段保持采样和 24 组重复。trace.npz 保存隐状态、观测和理想链正谷计数。除以 256 即为占比 |
| sampled.py、sign.py、rectangle.py、continuous.py | 有模拟读噪声的采样分布、单频比较、连续失谐包络、区间内首次越界。joint.py 对多个核取共同下包络 |
| archive_logs、verification.txt | GPAW 输出与数值复核记录。日志中本地用户、机器路径及进程编号已去除或替换。日志时间由主机环境给出 |
| setup-digests.txt、SHA256SUMS | PAW 数据指纹与交付文件校验和 |

## 结果的适用范围

主例是弛豫 WSe₂ 的 9×9 网格。重新标定和直接移用权重不是同一测试。曲线归一化对比不表明标定可跨器件移植。式 (12) 适用于固定占据模型、给定测量噪声与独立条件跃迁。联合下包络允许每次读出换到五组核中任一种，前提是各组光谱已经按亮峰重定中心。Chebyshev 余项有解析控制，浮点舍入使用经验余量。线性规划证书为双精度复算结果，未经有向舍入验证。

初期并行试算中发现延迟加载的文件描述符可导致不一致。仅保留预加载后与串行分块修正对照通过的版本。原始负峰没有删除。V1 的旧稿并非运行依赖。

## English summary

The study connects a self-consistent two-helicity optical sheet to a population-based filter and a separately driven regenerative latch. A full-band field integral is insensitive to spectral redistribution for fixed ports. A bounded nonconstant spectral weight cannot retain that invariance against arbitrary line translations. For five WSe2 excitation kernels, constrained linear probability readout has a measurable calibration floor. A sign-only controller can instead be analyzed with a killed birth–death process and a continuous linewidth envelope. The supplied spectra are approximate first-principles calculations. The stochastic feedback rates, probe regime and read-induced spin flips remain device assumptions. No experimental result or hardware speedup is claimed.

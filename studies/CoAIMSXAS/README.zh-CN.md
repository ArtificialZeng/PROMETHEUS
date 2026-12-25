# CoAIMS-XAS：面向时间分辨芯能级 X 射线吸收谱的相干从头算多重衍生理论

**英文手稿**：*Coherent Ab Initio Multiple Spawning for Time-Resolved Core-Level X-Ray Absorption Spectroscopy: Nuclear-Overlap-Gated Coherence, Topological Berry-Phase Parity Duality, and Dynamical Core-Hole Lineshapes Across Conical Intersections*（[paper/manuscript.pdf](paper/manuscript.pdf)）

## 研究概览

在自由电子激光（XFEL）与阿秒高次谐波（HHG）装置上开展的时间分辨芯能级 X 射线吸收谱（tr-XAS / TR-NEXAFS）实验，能够以原子位点选择性直接探测分子穿越锥形交叉（Conical Intersection, CI）时的超快价电子动力学。然而，当前主流第一性原理模拟方法——包括多参考最少面跳跃（MR-FSSH-XAS）与非相干从头算多重衍生（AIMS-XAS）——仍将光谱简化为静态垂直跃迁棒状谱的非相干布居加权和，系统性忽略了三个核心量子机制：（1）由多维核波包重叠门控的跨势能面电子相干；（2）锥形交叉分支空间内的非 Condon 几何相位干涉；（3）芯空穴俄歇寿命（4–7 fs）内激发态核波包演化引起的动力学谱线畸变。

本研究提出 **相干从头算多重衍生 X 射线吸收谱理论（CoAIMS-XAS）**，将轨道引导的耦合冻结高斯核波包动力学、闭式解析 Heller 动力学芯空穴传播子以及 `PySCF 2.15.0` 第一性原理 CVS-RASCI / 自旋纯化 $\Delta$SCF 芯能级电子结构计算统一起来，建立了三条严格解析定理，并通过四维精确全量子参考基准、真实 12 维实时在轨（on-the-fly）甲醛计算以及 2026 年 7 月真实 LCLS 氧 K 边 XFEL 实验数据完成系统验证。

## 核心定量成果

| 验证基准 | 物理观测量 / 指标 | CoAIMS-XAS / 精确全量子基准 | 传统基线对比 |
| :--- | :--- | :--- | :--- |
| **PySCF 2.15.0 非 Condon 奇宇称律** | 吡嗪 N 1s $C_0, C_1$（$\vec\mu_{1C}\!\cdot\!\vec\mu_{2C}=\kappa_C q_{10a}$） | 奇宇称误差 $1.1\times10^{-8},\;1.8\times10^{-7}$ | $q_{10a}=0$ 处严格归零（$1.6\times10^{-12}$） |
| **4D 精确高斯–厄米 DVR 基准** | 规范不变性与幺正性 | $7.86\times10^{-18}$ / $3.91\times10^{-13}$ | 基组收敛 $1.61\times10^{-3}$，步长收敛 $2.80\times10^{-4}$ |
| **定理 2：贝里相位拓扑宇称对偶** | 各向同性 CI（$\gamma_{\rm B}=\pi$）对避免交叉（$\gamma_{\rm B}=0$）消光比 | **$1.34\times10^{13}$**（精确解）/ **$9.23\times10^{5}$**（CoAIMS） | $45^\circ$ 偏振 Condon 对照呈现严格互补消光 |
| **4D 吡嗪 N K 边四方法基准** | 绝热/非绝热 $S_2$ 布居 RMSE（$0\text{--}100\;\mathrm{fs}$） | **0.00495**（`184,275` 移动高斯基） | 0.03430 MR-FSSH-EDC（误差大 **6.9×**） |
| **4D 跨面非 Condon 电子相干** | $\mathrm{Re}\,\langle\Psi_2|Q_{10a}|\Psi_1\rangle$ 相对 $L^2$ 误差 | **0.996%** | 12.8% FSSH-EDC（**12.8×**）/ 57.1% 裸 FSSH（**57.3×**） |
| **4D 二维 tr-XAS 光谱精度**（`0–96 fs`） | 全二维 $L^2$ 相对误差（相关系数 $r$） | **1.69%**（$r=0.99977$；$\tau=12\;\mathrm{fs}$ 仅 **0.18%**） | 14.34% 非相干 AIMS（**8.5×**）/ 17.09% FSSH-EDC（**10.1×**） |
| **定理 3：动力学芯空穴谱线效应** | 动能抵消后的静态反射近似误差 | **14.06%** $L^2$ 谱线畸变（5.7 fs N 1s 寿命） | 静态解析积分与 DVR 静态基准吻合至 1.54% |
| **实时在轨 12D $\mathrm{H_2CO}$ 双边 CoAIMS** | 实时单态 `SA2-CASSCF(6e,5o)` + C/O K 边 | **11.9×** 核重叠退相干；**46×** C/O 元素选择性 | 裸 FSSH 陷入 **13.5×** 非物理过相干 |
| **2026 年 7 月 LCLS/XFEL 实验验证** | 探测脉宽“黄金窗口”与装置可观测相图 | $\tau_{\rm pr}^{\rm opt}=4.0\;\mathrm{fs}$ 达峰值对比度 **27.7%** | LCLS 50 fs（**1.8σ** 淹没）vs. 上海 SXFEL 2 fs（**53.1σ**） |

## 复现方式

```bash
# 1. 运行 16 项独立核验套件（<2 秒）：
python3 src/verify_study.py

# 2. 重新生成全部四张主图（矢量 PDF + 300 DPI PNG）：
python3 src/generate_figures.py

# 3. 从零完整重算（需 numpy, scipy, pandas, matplotlib, pyscf>=2.15）：
python3 src/abinitio_pyscf_xas.py && python3 src/exact_4d_quantum_oracle.py && \
python3 src/coaims_xas_benchmark.py && python3 src/onthefly_h2co_coaims_xas.py && \
python3 src/xfel_norrish_2026_validation.py && python3 src/generate_figures.py && \
python3 src/verify_study.py
```

## 公开实验数据来源

苯乙酮氧 K 边 TR-NEXAFS 实测二维图谱与线型数据来自 Graßl、Wolf 等人发表于 *Chemical Science*（2026 年 7 月）的公开存档：[Zenodo Record 21418163](https://zenodo.org/records/21418163)。

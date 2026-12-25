# 层状量子材料光致结构相变中的谱可辨识性极限与非平衡多体动力学

[English](README.md) · [中文](README.zh-CN.md)

**证据类型：** 精确解析与信息论定理、严格守恒的时间线性 $G_1$–$G_2$ 量子动力学基准、配对多探针公开实验档案分析  
**手稿：** [RevTeX 4.2 期刊排版 PDF (`manuscript.pdf`)](manuscript.pdf) · [LaTeX 源码 (`manuscript.tex`)](manuscript.tex) · [Markdown (`manuscript.md`)](manuscript.md)  
**自动化核验：** `python3 src/verify_study.py`（12/12 项独立符号证明、守恒律、消融实验与实验数据核验，完整输出见 [`reported-output.txt`](reported-output.txt)）

---

## 核心成果（v2 升级版）

1. **非平衡谱可观测性与可辨识性精确理论（定理 1A、1B 与 2）：**
   - 针对耦合原胞能带 $\mathbf{k}$（散射半宽 $g_1$）与折叠影子带 $\mathbf{k}+\mathbf{Q}$（半宽 $g_2 = r g_1$）的展开 Dyson 格林函数，严格证明了非对称双峰合并条件 $(\Delta_{\mathrm{coh}}/g_1)^2 = r^3/(2r+1)$：对称极限 $r=1$ 精确还原 $g = \sqrt{3}\,\Delta_{\mathrm{coh}}$，而影子带散射增强（$r>1$）使双峰合并严格提前于 $\sqrt{3}\,\Delta_{\mathrm{coh}}$ 且早于非厄米奇异点 $|g_1-g_2|=2\Delta_{\mathrm{coh}}$。
   - 严格证明对称性破缺谱与最优单洛伦兹拟合之间的最小 KL 散度呈四次方简并：$D_{\mathrm{KL}} = \frac{1}{16}(\Delta_{\mathrm{coh}}/g)^4$（实轴 $\mathbb{R}$ 精确解；有限窗口 $[-6\bar{g},6\bar{g}]$ 为 $0.0451(\Delta_{\mathrm{coh}}/\bar{g})^{3.95}$），导出缓慢的 $N_{\mathrm{counts}}^{-1/4}$ 克拉默–拉奥 $3\sigma$ 不可辨识下界：在典型单延迟 XUV tr-ARPES 计数（$N=10^3$/EDC）下，高达 $\Delta_{\mathrm{coh}}/\bar{g}=0.591$（$r=1$）或 $0.670$（$r=2.5$）的残留能隙在 $3\sigma$ 水平上与 $\Delta_{\mathrm{coh}}=0$ 不可区分。
   - 雅可比矩阵秩证明：唯一反演电子散射率 $\gamma_{\mathrm{neq}}$、长程相干序 $M_{\mathrm{coh}}$ 与局域无序涨落 $M_{\mathrm{fluc}}$ 需要**最小观测量三元组**（tr-ARPES + 超晶格布拉格衍射 + 动量分辨漫散射，$\mathrm{rank}\,J = 1/3 \to 2/3 \to 3/3$）。

2. **严格守恒的时间线性 Karlsson–Stefanucci $G_1$–$G_2$ 量子动力学与三层基准：**
   - **Peierls–SSH 三层基准（$L=4, U=V=0$）：** 在同一哈密顿量上直接对比精确 Krylov（验证 $\Delta t = 0.50 \to 0.0625\;\mathrm{fs}$ 收敛）、真实守恒 $G_1$–$G_2$（零泵浦 $|\Delta X|=7.55\times 10^{-12}$、$|\Delta E|=1.60\times 10^{-14}\;\mathrm{eV}$、无截断下严格满足 $\mathrm{eig}(\rho)\in[0,1]$、泵浦后能量守恒 $\le 1.4\times 10^{-6}\;\mathrm{eV}$）及绝热 Ehrenfest。真实 $G_1$–$G_2$ 通过自发声子发射准确复现局域均方根畸变残留（$A_0=0.05$ 为 $0.802$ vs. 精确 $0.801$；$A_0=0.16$ 为 $0.862$ vs. 精确 $0.857$），并线性扩展至 $L=16$（4 动量声子模，希尔伯特空间 $>10^{25}$，耗时 $2.4\;\mathrm{s}$）；精确 Krylov 则进一步揭示高斯声子闭合无法描述的非高斯核波包双峰分叉（$P(x_Q<0)=37.1\%$–$57.3\%$）。
   - **二维单层 $1T'\to 1T$ $\mathrm{WS}_2$（72 动量声子模）：** 通过严格零泵浦平衡态核验（$|\Delta X/X_0| \le 3.3\times 10^{-4}$、$|\Delta E|=3.8\times 10^{-7}\;\mathrm{eV}$），独立报告全部六个判据时间戳（不混淆对比度、并峰、统计界与 EP）：$t_{\mathrm{C50}} < t_{\mathrm{merge}} < t_{\mathrm{CR}}(10^3) \le t_{\mathrm{lat50}} < t_{\mathrm{CR}}(10^4) \le t_{\mathrm{EP}}$。
   - **II 型 $\mathrm{MoS}_2/\mathrm{WS}_2$ 严格层选择定则五重消融（96 层内声子模）：** 严格层对角声子算符 $\hat{P}_W, \hat{P}_M$ 满足 $t_\perp=0 \implies 1.36\times 10^{-26}\%$（精确机器零）；去除 $\Sigma$ 谷杂化增强后转移骤降至 $2.34\%$；Ehrenfest 停滞在 $10.23\%$（$\Delta\Gamma=0$）；完整 $\Sigma$ 谷杂化 + 真实 $G_1$–$G_2$ 实现 $32.08\%$（峰值 $48.24\%$、价带展宽 $+49.6\;\mathrm{meV}$、$\Delta E_{\mathrm{post}}=6.8\times 10^{-9}\;\mathrm{eV}$）。

3. **配对多探针公开实验数据对照（严格区分原始实验与模拟数据）：**
   - **同一 $\mathrm{Au/WSe}_2$ 异质结的配对真实 tr-ARPES + 真实 FED（`10.5281/zenodo.7441232`）：** tr-ARPES 价带展宽在 $t=141\;\mathrm{fs}$ 达峰（$+139.8\;\mathrm{meV}$），此时同一体系 FED 测得的 $\mathrm{WSe}_2$ 原子均方位移仅达平台值的 $11.8\%$（$\tau_{\mathrm{MSD}}=1188\pm 32\;\mathrm{fs}$），在单一材料上直接证实电子展宽与晶格无序化的量级时间分离。
   - **真实实验 $2H\text{-MoS}_2$ FED（`measurement_1.hdf5`, `10.5281/zenodo.14971881`）：** 严格区分原始实验与配套 TDBE 模拟。原始漫散射表明布里渊区边界 $K/M$ 声子上升（$0.44/0.47\;\mathrm{ps}$）比近 $\Gamma$ 声子（$4.29\;\mathrm{ps}$）快 $9.8\times$，而原始布拉格峰德拜–瓦勒衰减（$2.06\;\mathrm{ps}$）滞后 $4.7\times$。
   - **五通量 $2H\text{-MoTe}_2$ tr-ARPES 统计与时间窗审计（`10.5281/zenodo.15791674`）：** 如实报告单项幂律拟合的约化 $\chi^2/\nu$（$4.66$ 与 $3.14$）及延迟时间窗依赖性，同时确认比值 $\mathcal{D}(n,t)=\Delta\Gamma/|\Delta E|$ 呈稳健单调增长（$0.0$–$4.0\;\mathrm{ps}$ 内 Spearman $\rho_S=1.00$，$0.4$–$1.5\;\mathrm{ps}$ 约化 $\chi^2/\nu=1.02$，PDG 误差放大后差异显著性 $2.91\sigma$，$\pm 10\%$ 通量标定蒙特卡洛中 $100\%$ 保持 $p_\Gamma > p_E$）。

---

## 适用边界与局限

- 二维 $\mathrm{WS}_2$ 与 $\mathrm{MoS}_2/\mathrm{WS}_2$ 模拟采用基于第一性原理参数化的紧束缚模型与简化电声耦合顶点，尚未接入完整 DFT + Wannier90 + cDFPT 第一性原理电声矩阵元 $g_{mn\nu}(\mathbf{k},\mathbf{q})$。
- 高斯型 $G_1$–$G_2$ 闭合能够捕捉非相干声子涨落 $D_{xx}(t)$ 与自发发射，但无法描述双势阱中的非高斯核波包分裂（已由 $L=4$ 精确 Krylov 基准明确界定）。
- $2H\text{-MoTe}_2$ 的密度标度具有明显的时间窗依赖且单项幂律存在系统散差，不将其外推为跨材料精确普适幂指数定律。

---

## 快速核验

```bash
python3 src/verify_study.py
shasum -a 256 -c SHA256SUMS
```

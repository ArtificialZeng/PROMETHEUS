# 层状量子材料光致结构相变中的谱可辨识性极限与非平衡多体动力学

[English](README.md) · [中文](README.zh-CN.md)

**证据类型：** 精确解析与统计可辨识性界、Fock 基与时间步长收敛的 $G_1$–$G_2$ 量子动力学基准、严格溯源的公开多探针实验档案分析  
**手稿：** [RevTeX 4.2 期刊排版 PDF (`manuscript.pdf`)](manuscript.pdf) · [LaTeX 源码 (`manuscript.tex`)](manuscript.tex) · [Markdown (`manuscript.md`)](manuscript.md)  
**自动化核验：** `python3 src/verify_study.py`（14/14 项独立符号证明、收敛性、正定性审计、解耦消融、实验数据与路径可移植性核验，完整输出见 [`reported-output.txt`](reported-output.txt)）

---

## 核心成果（v3 收敛与独立审查修正版）

1. **非平衡谱可观测性与精确闭式 KL 简并理论：**
   - 将铜氧化物赝能隙文献已建立的非对称并峰条件 $(\Delta_{\mathrm{coh}}/g_1)^2 = r^3/(2r+1)$（Norman *et al.* [*PRB* **76**, 174501 (2007)] 给出 $r=1$ 对称极限 $g=\sqrt{3}\Delta$；Ren *et al.* [*Sci. Rep.* **2**, 248 (2012)] 式 (8)、(11) 给出一般非对称极限）应用于非平衡能带反折叠，并与非厄米奇异点 $|g_1-g_2|=2\Delta_{\mathrm{coh}}$ 直接比较：当影子带散射更强（$r>1$）时，谱峰合并严格早于 $\sqrt{3}\,\Delta_{\mathrm{coh}}$ 且早于奇异点。
   - 推导实轴 $\mathbb{R}$ 上精确闭式最小 KL 散度（最优单洛伦兹半宽 $g_{\mathrm{eff}}^* = g\sqrt{1+d^2}$，$d=\Delta_{\mathrm{coh}}/g$）：
     $$D_{\mathrm{KL}}^{\min}(d) = \ln\!\frac{(1+\sqrt{1+d^2})^2}{4\sqrt{1+d^2}} = \frac{d^4}{16} - \frac{d^6}{16} + \mathcal{O}(d^8),$$
     经自适应数值积分验证相对误差 $<6\times 10^{-11}$。在修正后的对称均值窗口 $[-6\bar{g}, +6\bar{g}]$ 上，对于单条能谱计数 $N=10^3$，Wilks 似然比尺度 $2 N D_{\mathrm{KL}}=9$ 对应 $\Delta_{\mathrm{coh}}/\bar{g} = 0.537$（$r=0.4$）、$0.591$（$r=1.0$）和 $0.589$（$r=2.5$）；40,000 次蒙特卡洛检验确认 $\alpha=0.00135$ 时检出功效为 $51.9\%$（体现 $\Delta=0$ 边界处的非正则似然特性，Self & Liang 1987）。
   - 在代码与正文严格统一的三参数等效线宽汇总模型 $O_1=\gamma+(M_{\mathrm{coh}}+M_{\mathrm{fluc}})/\gamma$、$O_2=c_B M_{\mathrm{coh}}$、$O_3=c_D M_{\mathrm{fluc}}$ 下，验证 $(O_1,O_2)$ 的精确零空间向量为 $(-\gamma/(\gamma^2-M),0,1)^T$，加入漫散射 $O_3$ 后在 $\gamma^2>M_{\mathrm{coh}}+M_{\mathrm{fluc}}$ 分支上恢复局部可逆性。

2. **Fock 基与时间步长完全收敛的 $G_1$–$G_2$ 基准及正定性透明审计：**
   - **Peierls–SSH 三层基准（$L=4, U=V=0$）：** 利用精确 9 维不变电子子空间（算符泄漏 $7.3\times 10^{-15}$），在 $N_{\mathrm{ph}}=56, 80, 112, 160, 224$ 上完成 Fock 基收敛（修正 $N_{\mathrm{ph}}=56$ 欠收敛：$A_0=0.05$ 时 $\mathrm{rms}/\mathrm{rms}_0$ 收敛至 $0.8360/0.8361$；$A_0=0.16$ 时 $E_{\mathrm{abs}}=3.593/3.563\;\mathrm{eV}$、$\langle x_Q\rangle/x_0=-0.096/-0.104$、$\mathrm{rms}/\mathrm{rms}_0=1.059/1.052$）。收敛后，守恒 $G_1$–$G_2$ 在 $A_0=0.08$–$0.20$ 准确跟踪吸收能量与平均序参量坍缩，同时如实反映高斯声子闭合对强非高斯双势阱均方根展宽的低估（$0.862$ vs. $1.059$）。
   - **二维单层 $1T'\to 1T$ $\mathrm{WS}_2$（72 动量声子模）：** 通过严格零泵浦平衡态核验（$|\Delta X/X_0|\le 3.3\times 10^{-4}$）。在同一动力学轨迹上严格分离**纯微观电声自能**（$t_{\mathrm{merge}}=131.5$–$86.8\;\mathrm{fs} > t_{\mathrm{lat50}}=95.2$–$70.0\;\mathrm{fs}$）与**附加参数化非对称电电散射**（$t_{\mathrm{merge}}=86.8$–$47.6\;\mathrm{fs} < t_{\mathrm{lat50}}$），透明证明仅靠纯电声核不会出现早于晶格半衰的并峰。
   - **$\Delta t=0.0625\;\mathrm{fs}$ 收敛且解耦的 $\mathrm{MoS}_2/\mathrm{WS}_2$ 双层消融（96 层内声子模）：** 时间步长收敛（$\Delta t=0.25\to 0.125\to 0.0625\;\mathrm{fs}$）将晚时转移率收敛至 $32.08\%\to 50.21\%\to 51.06\%$（峰值 $67.75\%$，$\tau_{50}=142.0\;\mathrm{fs}$）。七组解耦消融证明 $t_\perp=0 \implies 0.00\%$（机器零）、去除 $\Sigma$ 与 $\Gamma$ $\implies 2.15\%$、仅去 $\Sigma$ $\implies 6.55\%$、Ehrenfest $\implies 11.27\%$、仅去 $\Gamma$ $\implies 15.89\%$、完整 $\Sigma+\Gamma$ $G_1$–$G_2 \implies 51.06\%$，揭示 $\Sigma$ 导带与 $\Gamma$ 价带的协同增强机制。
   - **GKBA 密度矩阵正定性透明审计：** 无人工截断下如实记录全部模型的本征值范围：$L=4$ $[0,1]$、$L=16$ $[-0.057, 1.057]$、二维 $\mathrm{WS}_2$ $[-0.090, 1.082]$、$\mathrm{MoS}_2/\mathrm{WS}_2$ $[-0.041, 1.040]$。

3. **严格溯源的多探针公开实验档案核验：**
   - **$\mathrm{Au/WSe}_2$（`10.5281/zenodo.7441232`）：** 明确区分样品来源——块体 $\mathrm{Au/WSe}_2$ tr-ARPES（$\Delta\Gamma_\Gamma$ 在 $141\;\mathrm{fs}$ 达 $+139.8\;\mathrm{meV}$ 峰）与薄片自支撑 $\mathrm{Au/WSe}_2$ FED（时间分辨率约 $300\;\mathrm{fs}$，$\tau_{\mathrm{MSD}}=1188\pm 32\;\mathrm{fs}$，$141\;\mathrm{fs}$ 插值对应平台 $11.8\%$）。
   - **原始实验 $2H\text{-MoS}_2$ FED（`measurement_1.hdf5`, `10.5281/zenodo.14971881`）：** 严格区分于配套 TDBE 模拟，并完整报告单指数拟合约化卡方：$\tau_K=0.44\;\mathrm{ps}$（$\chi^2/\nu=3.33$）、$\tau_M=0.47\;\mathrm{ps}$（$2.08$）、$\tau_\Lambda=0.93\;\mathrm{ps}$（$0.60$）、$\tau_\Gamma=4.29\;\mathrm{ps}$（$0.35$）及布拉格德拜–瓦勒 $\tau_{\mathrm{DW}}=2.06\pm 0.16\;\mathrm{ps}$。
   - **五通量块体 $2H\text{-MoTe}_2$ tr-ARPES（`10.5281/zenodo.15791674`）：** 如实报告单项幂律高 $\chi^2/\nu$ 与时间窗演化，同时确认比值 $\mathcal{D}(n,t)=\Delta\Gamma/|\Delta E|$ 的单调增长（$\chi^2/\nu=1.02$、$\rho_S=1.00$、$z_{\mathrm{PDG}}=2.91\sigma$、$\pm 10\%$ 通量抖动蒙特卡洛 $100\%$ 保号）。

---

## 适用边界与局限

- 强驱动多模 GKBA $G_1$–$G_2$ 在无截断下存在最高约 $9\%$ 的密度矩阵本征值越界，属于强耦合 GKBA 近似的已知 $N$-可表示性局限。
- 二维 $\mathrm{WS}_2$ 早于晶格半衰的并峰依赖强非对称电电散射，而非纯电声自能独立预测，有待接入微观 $GW$/二阶玻恩电电自能核进一步检验。
- 二维模型采用参数化紧束缚哈密顿量，尚未接入 DFT + Wannier90 + cDFPT 第一性原理电声矩阵元；定理 2 仅限定于三参数等效线宽汇总模型。

---

## 快速核验

```bash
python3 src/verify_study.py
shasum -a 256 -c SHA256SUMS
```

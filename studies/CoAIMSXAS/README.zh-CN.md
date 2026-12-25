# CoAIMS-XAS v2：锥形交叉处的非 Condon 相空间理论、贝里相位二向色性与相干动力学芯空穴 X 射线吸收谱

[![独立核验](https://img.shields.io/badge/独立核验-20%2F20%20PASS-brightgreen)](src/verify_study.py)
[![RevTeX 4.2](https://img.shields.io/badge/英文手稿-11页%20RevTeX%204.2%20PDF-blue)](paper/manuscript.pdf)
[![PySCF](https://img.shields.io/badge/第一性原理-PySCF%202.15.0%20实算-orange)](src/ch3i_coaims_prr2026.py)

## 研究概述

**CoAIMS-XAS v2** 建立了面向锥形交叉（Conical Intersection, CI）超快时间分辨 X 射线吸收谱（tr-XAS）的严格相干移动高斯第一性原理理论框架，将三项严格数学定理、高维精确全量子波包基准、`PySCF 2.15.0` 从头算电子结构、真正的 Martínez 反向传播动态衍生（dynamic-spawning）轨迹基函数，与**两套 2025–2026 年真实软 X 射线公开实验数据集的同分子直接对标**融为一体。

---

## 核心科学突破

1. **定理 1（修复的非 Condon 相空间门控与动量反冲重相干）**：构造显式解析反例 $\sin(4x)$（$|\langle g_-|\sin(4x)|g_+\rangle|=0.5000 > e^{-4}=0.0183$）证明朴素核重叠上界失效；严格证明定理 1A–1C（**10,000 次蒙特卡洛压力测试 0 次违背**），并揭示**非 Condon 动量反冲重相干**物理机制（$\Delta P = k_\mu$ 处交叉项较裸核重叠增强 **27.30×**）。
2. **定理 2（直接可测 $\pm 45^\circ$ 线偏振二向色性：区分贝里相位拓扑与空间反射对称性）**：构造直接可测观测量 $\Delta\sigma_{\pm 45^\circ} = \sigma_{+45^\circ} - \sigma_{-45^\circ}$（全部态布居项严格抵消），同时对标 Neville $|Q|$ 尖点与**真正有隙避免交叉（$2\delta=0.25\;\mathrm{eV}$）**。引入显式 $D_{2h}$ 对称破缺倾斜项 $\epsilon Q_{10a}\sigma_z$（$\epsilon \in [0, 0.20]\;\mathrm{eV}$）表明：$\epsilon=0$ 处的 $4.57\times 10^{12}$ 精确消光在 $\epsilon=0.02\;\mathrm{eV}$ 即被解除，但贝里相位破坏性干涉在强对称破缺下依然维持 **1.52–7.68×** 二向色性抑制与 **39.5–45.2%** 总各向同性谱 $L^2$ 拓扑对比度。
3. **定理 3（推翻芯空穴寿命匹配，确立振电尺度反比律与相干突发双曲线）**：$4\times$ 扫描芯空穴俄歇寿命（$\tau_C \in [2.86, 11.45]\;\mathrm{fs}$）仅引起最优探测脉宽 **5.10%** 漂移，直接推翻芯空穴寿命匹配假说；固定 $\tau_C=5.72\;\mathrm{fs}$ 缩放价态哈密顿量 $H_{\mathrm{val}}\to\eta H_{\mathrm{val}}$ 严格服从 $\tau_0 \propto 1/\eta$（$r=0.9939$），且在精确 4D DVR 延迟扫描中服从解析双曲线 $\tau_{\mathrm{pr}}^{\mathrm{opt}}(\tau) = \sqrt{3.88^2 + 1.48(\tau-10.38)^2}$（$R^2=0.9962$，$\mathrm{RMSE}=0.088\;\mathrm{fs}$）。
4. **同分子直接对标一：三态气/水相吡嗪 N K 边（*Nature Physics* 21, 137–145, 2025）与公平 Voigt 4D 基准**：三态（$^1B_{3u},{}^1A_u,{}^1B_{2u}$）4D 精确动力学（30 fs IRF）复现气相 $67.2\;\mathrm{fs}$ 反相量子拍（$r=-0.9741$；$Q_{8b}=0$ 严格消除 $^1A_u$ 至 $2.95\times 10^{-28}$），并证明静态微分溶剂化无法消除量子拍（$\mathrm{mod}=0.190$），而动态氢键电子+核随机浴（$M=36$）在 $<40\;\mathrm{fs}$ 内实现 **7.46×** 拍频抑制，正面解决 *Nat. Phys.* 2025 遗留的理论难题。公平脉宽匹配 Voigt 4D 基准确认 CoAIMS-XAS（**1.69%** 全局 $L^2$）较 Voigt 非相干 AIMS（`6.22%`）提升 **3.68×**，较 Voigt MR-FSSH-EDC（`13.73%`）提升 **8.13×**。
5. **同分子直接对标二：2026 年 $\mathrm{CH_3I}/\mathrm{CD_3I}$ 原始 C K 边实测（*Phys. Rev. Res.* 8, L022033, 2026；`Zenodo 19776116`）与新线宽效应发现**：实算 `PySCF 2.15.0` $\Delta$-SCF(MOM) 揭示 $\mathrm{CH_3}^*$ 芯激发态 $Z{+}1$ 三角锥双势阱（$0.128\;\mathrm{eV}$ 势垒，$c_2=-3.66\;\mathrm{eV/rad}^2$）与 $+1.573\;\mathrm{eV}$ C–I 解离蓝移（实测 $+1.442\;\mathrm{eV}$）。对原始未截断二维光谱 `Tavg.txt.gz` 的重新拟合发现两项原论文未分析的物理信号——$^3Q_0/{}^1Q_1$ CI 窗口瞬态线宽激增（$\mathrm{CH_3I}$ **2.41×**、$\mathrm{CD_3I}$ **5.16×**）以及比质心强 **2.99×** 的 $539\;\mathrm{cm}^{-1}$ 伞形线宽呼吸拍；无混叠 $1152\times 64$ 二维精确量子波包（`76.0% I* / 24.0% I`）与 **100 初始条件 Martínez 反向传播动态衍生 CoAIMS**（$\mathrm{RMSE}=0.0495$，统一口径退相干核验）定量解释了上述现象。
6. **实时在轨 `PySCF` 甲醛（6 内部自由度）与零假设实测 IRF 装置观测相图**： live SA2-CASSCF(6e,5o) 双边计算展示 `46.3×` C/O 原子位点选择性与统一口径相干性核验（电子振幅比 `1.51×` vs 核重叠门控衰减 `11.87×`）；基于已发表真实 IRF 与抖动参数的精确卷积表明，现有 32–50 fs 装置的直接电子相干对比度仅 `2.8–4.3%`（需 $\mathrm{SNR}=118\text{--}176$），而到达时间分选后的 `6.6–8.0 fs` 脉冲将对比度提升 $\sim 7\times$ 至 `27.2–27.6%`（$5\sigma$ 阈值降至 $\mathrm{SNR}\approx 18$）。

---

## 快速复现

```bash
# 运行 20 项独立验证套件（<1 秒）
python3 src/verify_study.py

# 核验全部文件 SHA-256 完整性
shasum -a 256 -c SHA256SUMS
```

# 绝热 Ehrenfest 能带反折叠是否漏掉了二维过渡金属二硫族化合物中的耗散塌缩？

[English](README.md) · [简体中文](README.zh-CN.md) · [物理总表](../../README.zh-CN.md) · [完整英文手稿](manuscript.md) · [一键核验脚本](src/verify_study.py) · [核验输出日志](reported-output.txt) · [文件校验](SHA256SUMS)

**跨五种真实二维 TMD 公开实验数据的 $+5.93\sigma$ 标度律，结合精确量子多体基准与二维 `TD-G₁-G₂` 有效模型检验。** 我们对 32 GB 经 MD5 校验的公开 4D 极紫外时间/角分辨光电子能谱（`tr-ARPES`）与飞秒电子衍射（`FED`）数据（覆盖 `2H-MoTe₂`、`Td-MoTe₂`、`1T-TiSe₂`、`Au/WSe₂`、`2H-MoS₂`）进行了严格泵浦后复自能层析。结果表明，绝热 Ehrenfest `rt-TDDFT` 隐含的零准粒子展宽假设（$\Delta\Gamma = -2\,\Delta\mathrm{Im}\,\Sigma^R \equiv 0$）在真实光激发相变区严重失效：在 `2H-MoTe₂`（$n_{\mathrm{ex}} = 2.7\text{–}7.8\times 10^{13}\,\mathrm{cm}^{-2}$，严格泵浦后 `[0.4, 1.5] ps`）中，能带移动呈亚线性 $|\Delta E(n)| \propto n^{0.475\pm 0.068}$（$+19.2\sigma$），而准粒子展宽呈超线性 $\Delta\Gamma(n) \propto n^{1.502\pm 0.159}$（$+11.1\sigma$），其比值 $\mathcal{D}(n) = \Delta\Gamma/|\Delta E| = (0.192\pm 0.058)\,n^{1.032\pm 0.174}$（$\chi^2/\nu = 0.64$）在 $n_c = 4.95\times 10^{13}\,\mathrm{cm}^{-2}$ 处跨越 $\mathcal{D}=1$（$\beta_\Gamma > \beta_E$ 显著度 **$+5.93\sigma$**），且在远离泵浦脉冲的 `[1.5, 4.0] ps` 超晚对照窗口仍维持 $+10.2\sigma$。

## 主要发现与图表

| 组成部分 | 检验对象 / 数据源 | 核心定量结果 |
| --- | --- | --- |
| **五材料原始 `tr-ARPES` 与 `FED` 层析** | `2H-MoTe₂`（20 GB）、`Td-MoTe₂`（233 MB）、`1T-TiSe₂`（9 GB）、`Au/WSe₂`（1 GB）、`MoS₂` FED（501 帧） | `2H-MoTe₂` 的 $\mathcal{D}(n)$ 在 $4.95\times 10^{13}\,\mathrm{cm}^{-2}$ 跨越 1（$+5.93\sigma$）；`Td-MoTe₂` 达 $6.9\text{–}36.8\times$（$+5.4\sigma$）；`Au/WSe₂` 给体价带展宽 $+23.5\text{–}36.7\,\mathrm{meV}$（$+12.5\sigma$）；`1T-TiSe₂` 折叠影子带衰减 $-4.01\%$（$-3.4\sigma$）；`MoS₂` 非热热点声子超均值 $10\text{–}14\times$，忽略屏蔽在 `50 fs` 造成 $10.5\times$ 误差。 |
| **精确量子 Krylov vs. Ehrenfest 基准** | 严格一致的 Peierls-SSH 哈密顿量（$L=4$，$U=V=0$，$N_{\mathrm{ph}}=56$，$\Delta H = 3.55\times 10^{-15}\,\mathrm{eV}$） | 共振激发 $A_0 = 0.05$ 时，精确演化将 $55.4\%$ 核波包送过势垒进入 $x_Q < 0$（长程有序 $+0.303$ vs. 局域二聚化 $\mathrm{rms} = 0.810$，比值 $2.68\times$）；Ehrenfest 仍被锁在 $+0.563$（$x_Q<0$ 概率为 $0\%$）。 |
| **二维 $1T' \to 1T$ $\text{WS}_2$ 三层级 `TD-G₁-G₂`** | 288 $k$ 点四带有效模型（粒子数误差 $<10^{-14}$） | 非厄米自能反折叠（$\mathcal{R}_{\mathrm{NH}} = \Gamma_{\mathrm{neq}}/2\Delta_{\mathrm{coh}} \gtrsim 1$）将因果序由 Ehrenfest 的 $\tau_{\mathrm{el}} > \tau_{\mathrm{lat}}$（$+16\text{ 至 }+40\,\mathrm{fs}$）反转为 $\tau_{\mathrm{el}} < \tau_{\mathrm{lat}}$（$-16\text{ 至 }-32\,\mathrm{fs}$），并消除 Ehrenfest 在 $\hbar\omega_p = 2.30\,\mathrm{eV}$ 处的虚假停滞。 |
| **Type-II $\text{MoS}_2/\text{WS}_2$ 异质结 `TD-G₁-G₂`** | 含 $K/\Sigma$ 谷依赖层间跃迁的四带模型（误差 $<10^{-13}$） | 中低光强（$E_0 = 0.12$）下，集体偶极 Ehrenfest 转移停滞于 $1.6\%$（$\Delta\Gamma=0$）；自发声子发射经 $\Sigma$ 谷通道可在 $24\,\mathrm{fs}$ 内完成 $73.4\%$ 不可逆转移并伴随 $+41.8\,\mathrm{meV}$ 展宽。 |

- [图 1 — 四种真实二维 TMD 耗散主导标度律与 MoS₂ 非热声子屏蔽检验](figures/fig1_experimental_dissipative_dominance.png)（[PDF](figures/fig1_experimental_dissipative_dominance.pdf)）
- [图 2 — 精确量子 Krylov 核波包分叉 vs. 绝热 Ehrenfest 基准](figures/fig2_exact_quantum_vs_ehrenfest_peierls.png)（[PDF](figures/fig2_exact_quantum_vs_ehrenfest_peierls.pdf)）
- [图 3 — 单层 $1T' \to 1T$ $\text{WS}_2$ 三层级对比与能带选择性压测](figures/fig3_ws2_1tp_to_1t_3levels.png)（[PDF](figures/fig3_ws2_1tp_to_1t_3levels.pdf)）
- [图 4 — Type-II $\text{MoS}_2/\text{WS}_2$ 层间转移与跨材料 $\mathcal{D}(n_{\mathrm{ex}})$ 普适塌缩](figures/fig4_vdw_interlayer_and_universal_collapse.png)（[PDF](figures/fig4_vdw_interlayer_and_universal_collapse.pdf)）

## 公开数据来源

五套公开实验档案的精确下载链接与 MD5 校验均记录在 [data/manifest.json](data/manifest.json)：
- `2H-MoTe₂`: [10.5281/zenodo.15791674](https://doi.org/10.5281/zenodo.15791674)
- `Td-MoTe₂`: [10.5281/zenodo.4632481](https://doi.org/10.5281/zenodo.4632481)
- `1T-TiSe₂`: [10.5281/zenodo.17813602](https://doi.org/10.5281/zenodo.17813602)
- `Au/WSe₂`: [10.5281/zenodo.7441232](https://doi.org/10.5281/zenodo.7441232)
- `2H-MoS₂` FED: [10.5281/zenodo.14971881](https://doi.org/10.5281/zenodo.14971881)

## 适用边界与可能失效之处

1. **有效四带模型与全平面波 `TDDFT` 的差异**：二维 $1T' \to 1T$ $\text{WS}_2$ 与 $\text{MoS}_2/\text{WS}_2$ 模拟采用文献参数化的有效四带紧束缚哈密顿量与 cDFPT 饱和电声耦合，尚未接入全轨道 `Wannier90` 第一性原理矩阵元；因此单层 $\text{WS}_2$ 的具体阈值数值仍依赖有效模型，需后续全第一性原理 `TD-G₁-G₂` 复核。
2. **有限链精确基准**：精确 Krylov 基准取 $L=4$、$N_{\mathrm{ph}}=56$ 以保证零近似，有限尺寸离散能级会影响绝对脉冲吸收率，但双势阱中的核波包分叉与局域二聚体残留（$|\langle\hat{x}_Q\rangle| \ll \sqrt{\langle\hat{x}_Q^2\rangle}$）是普适量子效应。
3. **实验谱拟合范围**：`2H-MoTe₂` 的 $K$ 谷处于动量显微镜边缘，信噪比低于 $\Gamma_v$，因此 $+5.93\sigma$ 幂律严格建立在高信噪比深价带 $\Gamma_v$（$-0.772\,\mathrm{eV}$）之上，并由 `Td-MoTe₂`、`Au/WSe₂` 及 `1T-TiSe₂` 的费米免疫 MDC 对照交叉佐证。

## 复现方式

```sh
# 快速核验（约 5 秒）：检验精确算符等价性、守恒律、重算 2H-MoTe2 幂律与空间电荷对照，并重绘全部 4 张主图
python3 src/verify_study.py

# 可选：从 Zenodo 重新拉取 32 GB 原始实验档案并执行 MD5 校验
python3 src/download_zenodo_data.py
```

本机核验环境为 Apple M3 Max（Python 3.13.5、NumPy 2.4.2、SciPy 1.15.3、h5py 3.12.1、Matplotlib 3.10.0），全部源码、数据与图表摘要已写入 [SHA256SUMS](SHA256SUMS)。

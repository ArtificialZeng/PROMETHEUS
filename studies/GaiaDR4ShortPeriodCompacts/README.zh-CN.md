# Gaia DR4 短周期休眠致密星双星普查

**跨航天器椭球变光质量测定与跨越钱德拉塞卡边界的亚 Blaauw 偏心率跃迁**

本研究基于 ESA *Gaia* DR4 全天非单星轨道表（`nss_two_body_orbit`、`nss_two_body_orbit_supp` 与 `rvs_two_body_orbit`）及原始单历元径向速度/测光档案，联合 NASA *TESS* 连续光变曲线、*Gaia* DR4 `RvsMeanSpectrum` Ca II 三线光谱、2MASS/AllWISE 宽波段能谱分布（SED）以及 HEASARC X 射线与脉冲星巡天上限，对短周期（$P < 100\;\mathrm{d}$）主序星 + 暗致密伴星双星开展了全天原始历元核验普查与联合贝叶斯推断。

## 手稿与图表

- **RevTeX 4.2 论文手稿**：[paper/manuscript.pdf](paper/manuscript.pdf)（[LaTeX 源码](paper/manuscript.tex)）
- **图 1**：[6 例超短周期双星跨航天器锁相椭球变光与开普勒视向速度曲线](figures/fig1_ellipsoidal_phase_lock_showcase.pdf)
- **图 2**：[开普勒 $P^{-2}$ 潮汐标度、`vbroad` 潮汐同步核验与 18 例贝叶斯伴星质量后验](figures/fig2_tidal_scaling_and_mass_posteriors.pdf)
- **图 3**：[周期–偏心率亚 Blaauw 走廊跃迁与跨越 $M_{\rm Ch}$ 的三维银道运动学](figures/fig3_period_eccentricity_chandrasekhar_bridge.pdf)
- **图 4**：[多仪器假阳性排除（CMD、宽波段 SED、RVS Ca II 光谱与旗舰中周期候选体视向速度）](figures/fig4_impostor_exclusion_cmd_sed_rvs.pdf)

## 核心实证结果

1. **原始历元留一交叉核验（LOO）剔除目录假阳性（`39` 例核验 $\to$ `34` 例确认）**：
   - 直接对原始 *Gaia* DR4 `RvsEpochParametersSingle` 历元速度执行留一刀切法（jackknife）重拟合，识别并剔除了 **4/4** 例高偏心率（$e > 0.5$）、超短周期（$P < 10\;\mathrm{d}$）目录 `SB1` 假阳性（`2994821979007417600`、`2073222877489504896`、`5919612377352627328`、`6237603754426999168`），移除单个异常历元后其质量函数坍塌超两个量级至 $\le 0.0027\,M_\odot$。
   - 全部 **18** 例重点研究目标（**14 例新发现** + **4 例已知基准**，新发现与 `BhTwoBodyOrbit` 126 源及 30 篇已公开 DR3/DR4 论文 622 源零重合）均具备 `26–55` 个有效 RVS 历元、`0` 个双线 SB2 标记、`spurious_class = 0`、`sea_num_components = 1`、高信噪比单线 Ca II 光谱（`SNR = 17–122`）、排除双主序星伴星的宽波段 SED（$\Delta\chi^2_{\rm MS} = 5.2\text{--}1018.3$），以及零 ROSAT 2RXS / Swift 2SXPS / ATNF 脉冲星对应体（$L_X < [1.0\text{--}10.9]\times 10^{30}\;\mathrm{erg\,s^{-1}}$）。
2. **星族 I — 超短周期（$P = 1.18\text{--}4.95\;\mathrm{d}$）跨航天器锁相椭球变光双星（全部未收入 GAMS 目录）**：
   - **6/6** 例 $P = 1.18\text{--}3.04\;\mathrm{d}$ 系统在 *Gaia* $G$ 与经过背景污染改正的 *TESS* $T$ 波段均呈现严格锁相的椭球调制（$\max|\Delta\phi_T| = 11.1^\circ$，中位数 $2.8^\circ$，*TESS* 信噪比 $9.6\text{--}246\sigma$），且全程无掩食（50 分箱最大残差 $0.83\text{--}3.71\;\mathrm{mmag}$）。
   - 椭球振幅在两台独立空间望远镜上共同验证了开普勒潮汐标度律 $A_2 \propto P^{-2}$（*Gaia* $G$ 斜率 $-2.10$，*TESS* $T$ 斜率 $-2.38$；Spearman $\rho = 0.83$，$p = 0.042$），并与 RVS `vbroad` 潮汐同步预期一致。
   - 重点新发现超短周期中子星候选体：**Gaia DR4 694268892029758080**（$P = 2.462\;\mathrm{d}$，$i = 60.2^\circ$，$M_2 = 1.63_{-0.27}^{+0.53}\,M_\odot$，$P(>1.38\,M_\odot)=82\%$）、**Gaia DR4 2061264039276344064**（$P = 1.434\;\mathrm{d}$，$i = 64.6^\circ$，$M_2 = 1.48_{-0.19}^{+0.43}\,M_\odot$，$66\%$）与 **Gaia DR4 1583774486095457664**（$P = 4.951\;\mathrm{d}$，$M_{2,\min} = 1.351\,M_\odot$，$M_2 = 1.65_{-0.30}^{+1.74}\,M_\odot$，$79\%$，$v_{\rm pec} = 69.2\;\mathrm{km\,s^{-1}}$）；以及近侧向非掩食钱德拉塞卡边界系统 **Gaia DR4 6833523216838630016**（$P = 1.181\;\mathrm{d}$，$246\sigma$ *TESS* 椭球波，$i = 72.2^\circ > i_{\rm ecl,MS} = 64.1^\circ$ 但零掩食 $<0.85\;\mathrm{mmag}$，$M_2 = 1.31_{-0.10}^{+0.21}\,M_\odot$）。
3. **星族 II — 中周期（$P = 10.7\text{--}76.9\;\mathrm{d}$）补充表抢救与未认领中子星候选体**：
   - **Gaia DR4 5923041483554674048**（从 `nss_two_body_orbit_supp` 抢救且未收入 GAMS）：$P = 47.53\;\mathrm{d}$，$i = 50.5^\circ$，$M_2 = 1.47_{-0.16}^{+0.21}\,M_\odot$（$P(>1.38\,M_\odot)=70\%$），天体测量光通量比 $0.035$，$\Delta\chi^2_{\rm MS} = 300.9$。
   - **Gaia DR4 3153458619010255360**（`SB1`，未收入 GAMS）：$P = 76.88\;\mathrm{d}$，$e = 0.388$，$M_{2,\min} = 1.447\,M_\odot$，$M_2 = 1.78_{-0.31}^{+1.81}\,M_\odot$（$97\%$），$\Delta\chi^2_{\rm MS} = 1018.3$。
   - **Gaia DR4 3970171423716393472**（`SB1`，未收入 GAMS）：$P = 32.22\;\mathrm{d}$，$e = 0.023$，$M_2 = 1.63_{-0.28}^{+1.64}\,M_\odot$（$77\%$），$v_{\rm pec} = 60.8\;\mathrm{km\,s^{-1}}$，$Z = +513\;\mathrm{pc}$，尖锐单线 Ca II 谱线（$\mathrm{FWHM} = 87.7\;\mathrm{km\,s^{-1}}$）。
4. **跨越钱德拉塞卡边界的亚 Blaauw 偏心率跃迁**：
   - 在全部 34 例经 LOO 核验的短周期暗双星中，非潮汐圆化走廊 $15\text{--}55\;\mathrm{d}$（$N = 17$，$\tau_{\rm circ} \gg t_{\rm Hubble}$）的中位偏心率仅为 $e = 0.037$，**76.5%（13/17）严格低于瞬时中微子结合能亏损 Blaauw 下限** $e_\nu = \Delta M_\nu / (M_1 + M_2) \approx 0.06\text{--}0.08$，随后在 $P > 55\;\mathrm{d}$ 处骤升十倍至中位 $e = 0.389$（**Mann–Whitney 检验 $p = 3.34 \times 10^{-4}$**）。
   - 三维银道本动速度在 $M_2 \ge 1.30\,M_\odot$ 与 $< 1.30\,M_\odot$ 两侧的中位数分别为 $36.8$ 与 $25.6\;\mathrm{km\,s^{-1}}$（$p = 0.203$，当前样本量下整体尚未达到统计显著，但个别富金属系统如 `5664610032864516608` 与 `3970171423716393472` 显示出明显的踢速加热特征）。

## 本地完全复现

```bash
# 1. 校验全部文件 SHA-256 摘要
shasum -a 256 -c SHA256SUMS

# 2. 运行 16 项独立科学完整性与数值核验套件（约 2 秒）
python3 src/verify_study.py

# 3. 从缓存的原始观测数据重跑确定性联合 MCMC 与星族分析（约 2.5 分钟）
python3 src/run_joint_mcmc_and_physics.py

# 4. 重新生成全部四张主图（PDF + 300 DPI PNG，约 4 秒）
python3 src/generate_figures.py

# 5. 重新编译 RevTeX 4.2 论文 PDF
cd paper && pdflatex manuscript.tex && pdflatex manuscript.tex
```

## 局限与说明

- 依赖各向同性倾角先验的纯 `SB1` 候选体（`1583774486095457664`、`3153458619010255360`、`3970171423716393472`）在质量后验高端存在 $>2\,M_\odot$ 长尾，需后续高分辨率光谱或天体测量轨道进一步锁定倾角；处于 $1.18\text{--}1.37\,M_\odot$ 钱德拉塞卡边界的系统需深紫外/光学观测以区分超大质量 ONe 白矮星与低质量中子星。
- 在较宽周期（$P > 2\;\mathrm{d}$）下，动力学稳定性仍允许存在致密内双星（双白矮星或双中子星）组成的层级三星系统，但在最短周期系统（如 `6833523216838630016` 与 `2061264039276344064`）中，内双主序星已被 Mardling–Aarseth 稳定性判据严格排除。

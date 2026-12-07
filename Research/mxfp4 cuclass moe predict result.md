# H20 三层耗时复算

沿用原 SGLang 八卡 H20 实验的 MoE 替换、输入与输出预算，按[一次基线和候选局部测量](../../../AKA_端到端收益成本模型.md#点预测-从一次基线和候选局部测量外推)重新计算六项预测与下界。原档案中的 Kernel、Step 和 E2E 实测三列原精度保留。本次只做本地复算。

七组 E2E 条件预测的平均绝对相对误差为 **5.25%**，最大为 **8.57%**。直接用原部署 E2E 均值外推，平均误差为 **6.37%**。条件点估计只有 **3/7** 组的变化方向与实测均值一致。已有材料支持测算已知工作量的理论下界，E2E 的收益方向还取决于未测的等待变化和 Decode 轮数。 [原实验口径](../inputs/LAYER-RESULTS.md)

## 九项耗时

Kernel 为逻辑 MoE 调用的设备耗时，单位为 µs/次。Prefill 取 eager 调用，Decode 取 verify 调用。Step 为一个 Prefill chunk 或一轮 draft + verify 的八卡 GPU 活动从首次开始到末次结束的时间，单位为 ms/step。Kernel 和 Step 用校准 seed 0 预测 seed 1，实测为原 seed 1 的均值。E2E 为客户端时间，单位为 ms/请求，实测复用原来的 24 个正式请求均值。128 输入、33 输出由同一服务完成，两阶段对应同一组 E2E。

| 候选 | 输入→输出 token | 阶段 | Kernel 预测 | Kernel 理论下界 | Kernel 实测 | Step 预测 | Step 理论下界 | Step 实测 | E2E 条件预测 | E2E 理论下界 | E2E 实测 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V50 | 128→1 | Prefill | 468.537 | 45.911 | 446.731 | 224.175 | 0.918 | 204.370 | 240.388 | 0.918 | 260.175 |
| V50 | 1024→1 | Prefill | 1208.052 | 367.285 | 1220.435 | 208.296 | 7.346 | 201.041 | 243.481 | 7.346 | 253.830 |
| V50 | 8192→1 | Prefill | 1221.509 | 367.285 | 1210.151 | 223.192 | 7.346 | 219.901 | 2051.396 | 58.766 | 2066.278 |
| V50 | 128→33 | Prefill | 468.553 | 45.911 | 451.296 | 229.985 | 0.918 | 214.783 | 671.122 | 0.918 | 685.459 |
| V50 | 128→33 | Decode | 318.141 | 0† | 325.269 | 27.186 | 0† | 27.842 | 671.122 | 0.918 | 685.459 |
| V18-eager | 128→1 | Prefill | 819.665 | 45.911 | 811.859 | 207.913 | 0.918 | 215.018 | 237.581 | 0.918 | 259.858 |
| V18-eager | 1024→1 | Prefill | 2345.548 | 367.285 | 2406.924 | 204.654 | 7.346 | 206.074 | 244.176 | 7.346 | 261.241 |
| V18-eager | 8192→1 | Prefill | 2412.914 | 367.285 | 2393.245 | 206.922 | 7.346 | 206.899 | 1934.308 | 58.766 | 2082.955 |

† 旧档案可识别 Decode 的 graph 角色，缺少可核验的有效路由工作量。该阶段此处只采用 $t\ge0$。这组请求的 E2E 理论下界来自 Prefill 的必做计算。 [未舍入结果](metrics.csv) · [原始实测](../inputs/layer-audit/requested-metrics.csv)

## 预测输入和代入方式

| 实测或配置输入 | 代入方式 | 来源 |
| --- | --- | --- |
| 原部署客户端均值 $T_0$ | 128→1、1024→1、8192→1、128→33 依次为 238.281、247.135、1964.277、622.320 ms。每组原部署样本为 24 个 | [baseline-validation.jsonl](../inputs/baseline-validation.jsonl) |
| 原部署 Prefill chunk 数 $N_P$ 与 Decode 轮数 $N_D^0$ | $N_P=1,1,8,1$，无缓存命中。128→33 的 $N_D^0=15.333+1=16.333$，其中 1 是 profile 校验的物理轮数与 API 计数差 | [baseline-validation.jsonl](../inputs/baseline-validation.jsonl) · [calibration.json](../inputs/calibration.json) |
| 候选 Kernel 设备计时 $d_{s,j,r}^c$ | 同一阶段与角色的 GPU 活动。每个 Prefill step 取 20 次 eager，每个 Decode step 取 40 次 verify 来对齐原 Kernel 实测列 | [trace-steps.csv](../inputs/layer-audit/trace-steps.csv) |
| 两版 GPU step 耗时 $S_g^v$ 与相邻区间重叠 $O_g^v$ | Kernel 和 Step 对照用 seed 0。E2E 用两条原校准 trace，按 Prefill、首轮 Decode 和后续 Decode 汇总 | [trace-steps.csv](../inputs/layer-audit/trace-steps.csv) |
| 路由计数与峰值 $R,P$ | 8 个 GPU rank，每卡 BF16 峰值取原实验的 148 TFLOP/s。用 20 层、top-6、隐藏维度 5120、中间维度 2304 和有效路由数计算已知 FLOP | [原部署与工作量](../inputs/REPORT.md) · [逐 rank 路由](../inputs/route-audit-events.jsonl) |
| 候选轮数 $N_D^c$ 与其余 E2E 变化 $\Delta G$ | 点估计暂取 $N_D^c=N_D^0$、$\Delta G=0$。档案里的候选正式轮数和客户端时间用于对照，不进入代入 | [预测输入快照](prediction.json) |

### Kernel 和 Step

$n_p$ 是阶段 $p$ 的同类调用次数，$d_{s,j,r}^c$ 是样本 step $s$ 中第 $j$ 次调用在 rank $r$ 上的 CUDA 活动并集时长，单位为 ms。候选每次调用的预测值是

$$
\widehat t_k^c=
\frac{1000}{n_p}\operatorname{mean}_{s\in\mathrm{seed}\,0}
\left(\sum_{j=1}^{n_p}\max_r d_{s,j,r}^c\right)
\quad(\mu\mathrm{s}/\text{次}).
$$

Step 取同口径 GPU 窗口的差值。$S^0_{p,0}$ 是基线 seed 0 的 GPU step 均值，$\Delta S_{p,0}$ 是两版 seed 0 的对应均值之差，$\widehat S^c_{p}=S^0_{p,0}+\Delta S_{p,0}$。历史 trace 已包含受影响的邻接 GPU 工作，整个 step 的差值也包含这些变化。它是局部 replay 的现有替代数据。原 GPU 窗口是在服务 profiler 里采的，单独运行局部 replay 能否重现窗口差值仍缺验证。

### E2E

$g$ 为 Prefill、首轮 Decode 或后续 Decode。$S_g^v$ 为版本 $v$ 的该组平均 GPU step 时长，$O_g^v$ 为与前一个 step 窗口的平均重叠。档案验证了相邻窗口随 step 推进，且重叠小于两个窗口的时长，因此累计时扣掉每次重叠。用 $N_g^v$ 表示该组每请求次数，首轮 Decode 为 1，后续为 $N_D^v-1$。$\Delta G$ 表示余下的 E2E 时间变化，包括 GPU step 之间的正向间隔，以及未由 GPU 窗口解释的主机、调度和返回耗时变化。

$$
\widehat T_c=T_0+
\sum_g\big[N_g^c(S_g^c-O_g^c)-N_g^0(S_g^0-O_g^0)\big]+\Delta G.
$$

128→33 的代入由 $622.320+5.731+7.129+35.942=671.122$ ms 得出，后三项分别是 Prefill、首轮 Decode、后续 Decode 的窗口差。固定后续每轮的平均净时长时，候选每多一轮约增加 **26.888 ms**。在 $N_D^c\ge1$ 的范围内，灵敏度可写成

$$
\widehat T_c=671.122+26.888(N_D^c-16.333)+\Delta G
\quad(\mathrm{ms}).
$$

其余六组的 E2E 点估计对应 $\widehat T_c=\widehat T_{c,\,\Delta G=0}+\Delta G$。现有资料缺少这些变化的完整范围，表中的 E2E 点值只在所列条件下使用。 [逐组数值、重叠与轮数](prediction.json)

### 理论下界

设 $A_{s,j,r}$ 为 Prefill 的第 $s$ 个 chunk、第 $j$ 个 MoE 层、第 $r$ 张 GPU 的有效 token–expert 配对数，$H=5120$ 是输入维度，$I=2304$ 是专家中间维度。每个配对必须完成 gate、up、down 三个 BF16 投影，每次乘加计 2 FLOP，所以 $F_{s,j,r}=6HI A_{s,j,r}$。每个未命中缓存的输入 token 每层有 6 个配对。

在任何待求下界的时间窗口内，令 $F_r$ 为该 rank 必须完成的已知 FLOP，$P=148\times10^{12}$ FLOP/s 为单卡峰值，$R=8$ 为卡数。有

$$
\underline T_{\rm common}=\frac{\sum_r F_r}{RP}
\ \le\ \frac{\max_r F_r}{P}
=\underline T_{\rm audited}
\ \le\ T_{\rm actual}.
$$

先在各 rank 内分别累计单个调用、单个 step 或整请求的必做量，再除以峰值。使用最后一项不等式时，需要保持该次审计的路由分配。九项表用共同下界，适用于相同 BF16 工作与路由总量的用例。未收集到可证明的通信、访存及其它模型层工作量时，表中的下界会较宽。

例如 8192 输入有 8 个 1024-token chunk，每个 chunk 的每个 MoE 层做 $1024\times6\times70{,}778{,}880 = 434{,}865{,}438{,}720$ FLOP。单次 kernel 下界为 367.285 µs，20 层的一个 step 为 7.346 ms，160 层调用累计为 58.766 ms。这个请求下界来自累计工作量，即使 GPU 窗口重叠，仍受 8 张卡峰值约束。

CSV 也保留按审计路由得到的三层下界，以及原实验口径的 Step/E2E 条件下界。后者将基线扣去串行归因的目标时间，再加回审计路由的理论下界，只在其余耗时固定且目标归因可串行相减时成立。例如 V50 的 8192→1，对应 **68.779 ms** 的审计路由 E2E 下界和 **1550.132 ms** 的固定其余时间条件下界。对该条件计算的同输出吞吐增幅上限为 $1964.277/1550.132-1=26.72\%$。 [所有附加下界](metrics.csv)

## 误差和方向

每个样本的绝对相对误差为 $100|\widehat T-T_{\rm actual}|/T_{\rm actual}$。表中按九项表的口径等权汇总，128→33 的 E2E 只计一次。

| 候选 | 层级 | 样本 | 平均绝对相对误差 | 最大绝对相对误差 |
| --- | --- | ---: | ---: | ---: |
| 全部 | Kernel | 8 | 2.15% | 4.88% |
| 全部 | Step | 8 | 3.53% | 9.69% |
| 全部 | E2E | 7 | 5.25% | 8.57% |
| V50 | Kernel | 5 | 2.57% | 4.88% |
| V50 | Step | 5 | 4.85% | 9.69% |
| V50 | E2E | 4 | 3.62% | 7.61% |
| V18-eager | Kernel | 3 | 1.44% | 2.55% |
| V18-eager | Step | 3 | 1.33% | 3.30% |
| V18-eager | E2E | 3 | 7.41% | 8.57% |

V50 的 8192→1 预测慢 **87.119 ms**，原实测慢 **102.001 ms**，方向一致。V18-eager 同用例的 GPU step 差外推为快 **29.969 ms**，原实测慢 **118.677 ms**，缺口为 **148.646 ms**。有超过 29.969 ms 的其余时间变化就会推翻该点估计的收益方向。这个差值可定位到现有窗口外推未解释的部分，档案无法把它单独归给 CPU 排队、GPU step 间隔或 profiler 与正式服务的差异。

7 组正式实测均值都慢于原部署。V50 的 1024→1 在原配对检验中跨过零，另外 6 组确认减速，条件点估计命中其中 3 组。绝对 E2E 时间的平均误差低于 10%，现有条件预测仍无法可靠筛选加速候选。候选路径需要测量的局部时间和轮数变化，可用九项表外的每组差值判断量级。 [误差明细](score.json) · [原配对统计](../inputs/holdout-results.csv)

## 复算记录

在本目录的上一级运行 <code>python3 -B recompute_local_windows.py</code>，即可复算预测、对照表和评分。只提供预测输入文件时，使用 <code>--prediction-only</code>。用这四份输入独立执行得到字节一致的预测，24 个实测单元格与原表逐项一致。评分在预测生成之后读取原实测。 [复算脚本](../recompute_local_windows.py) · [输入与预测](prediction.json)

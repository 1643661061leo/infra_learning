# AKA Kernel、Step 与端到端成本模型（4.1 修订版）

  

## 1. 输入、输出和计时口径

  

输入为一个 AKA 候选实现、它要替换的原版调用、原版 benchmark 的请求与运行记录，以及目标硬件的规格。模型从候选实现计算耗时下界，用原版基线与局部回放计算预测值。两种计算使用同一张依赖图。Prefill 和 Decode 共用同一套部署，第二层和第三层分别统计两阶段。每个 step 只含一种阶段。PD 分离部署和同一个 batch 内混合 Prefill／Decode 超出本版范围。同一阶段可以包含多个请求，整条会话可以跨多个 step。

  

| 层级 | 比较单位 | 输出 |

| --- | --- | --- |

| Kernel | 一次 GPU 启动，以及一个算子入口下目标启动的耗时之和 | 原版时长、候选时长下界、预测值与范围、候选启动数 |

| Step | 一次 Prefill 或 Decode，从统一入口到该步必需的结果就绪，包含相关 rank | 两阶段各自的原版时长、候选下界、预测值与范围、候选与原版的差 |

| E2E | 客户端发请求到收到完整结果，或相同工作量的整批完工窗口 | 原版时长、候选下界、预测值与范围、理论收益上限、收益方向 |

  

$x$ 表示一次调用的输入与执行条件。$v=0$ 表示原版，$v=c$ 表示候选。$p=P,D$ 分别表示 Prefill 和 Decode，$s$ 是阶段内的 step 编号，$r$ 是 GPU 通信组中的 rank。$T_0$ 是原版 benchmark 在所选 E2E 计时口径下的耗时。正文用 $L$ 表示耗时下界，用帽号表示点预测，用上标 $-,+$ 表示预测范围的两端。算式中的时间采用同一单位，实际输出可以分别用 µs、ms 和 s。

  

一次算子调用可能启动多个 GPU kernel。Kernel 计时可以报告各次启动或它们的耗时之和。Step 从实际依赖和时间重叠求完工时间。只要多个启动可以并行，启动耗时之和就不能用来代替这段 GPU 时间线的跨度。

  

## 2. 共享基线、局部回放与候选验收

  

### 2.1 执行顺序

  

1. **固定原版 benchmark。** 保存原版 benchmark 的命令、数据集及版本、请求内容与生成参数、会话顺序、并发、路由与缓存策略、计时窗口。固定模型权重、精度、框架和后端、并行配置、GPU 拓扑、预热及编译缓存策略。保留现有的 profiler 抓热点流程和 AKA 优化流程。实际输出 token 数、错误和取消请求按原 benchmark 规则记录。

2. **准备一套共享基线。** 同一原版部署和运行条件下已有封存基线时直接复用。缺失时冷启动原版，沿用原 benchmark 的预热和正式计时，保存原版 E2E、实际调用和真实实参。确需补采时，在同一次原版部署内用原 benchmark 的真实请求收集，GPU trace 和张量拷贝安排在正式计时窗口之外。采集结束后封存基线。按第 4.1 节从原版记录建图一次，保存原版计算结果，供同一基线下的所有候选复用。

3. **局部回放并计算预测。** 在同一设备配置的回放进程内依次处理选中的实参组，只测缺少匹配结果的组。沿用已有的原版计时与输出对照。对候选做输出核对，从同一次局部记录取得目标启动和相关区间的计时。更新共享原版依赖图中受候选影响的部分，按三层公式计算下界、预测与收益范围。直接保存预测结果、候选版本、所用数据和缺项。

4. **在一次候选部署内完成验收。** 预测保存并释放回放所用 GPU 后，按原部署配置接入单个候选。只冷启动一次，沿用原预热、编译和 CUDA Graph 缓存策略，只跑一次原版正式 benchmark。按第 6 节用局部回放核对输出，用正式窗口的执行记录核对候选实际命中。需要部署级 Kernel 或 Step 抽查时，复用这次部署的匹配记录，或在同一次部署的预热阶段采集，单列计时口径。验收完成后停掉这次服务。

  

### 2.2 输入从哪里取

  

| 输入 | 来源与复用方式 |

| --- | --- |

| 原版请求、客户端耗时 $T_0$、实际输出数 | 原版 benchmark 的客户端记录。输入内容、输出预算、会话规则、并发与计时口径一致时，整批候选共享 |

| 原版 Prefill／Decode step 清单、每个 step 的请求归属和执行次数 | 从共享基线的调度记录和逐次 GPU 时间线保存，记录 chunk、缓存命中、活跃请求、上下文长度及 rank 分布。保存 step 与请求的双向索引 |

| 原版依赖图与节点完成时间 | 由同一共享基线构建并求解一次，按第 4.1 节保存节点、依赖、计时边界和原版完工结果 |

| 原版目标 kernel 的每次启动耗时，以及相关 CPU／GPU 区间的边界 | 逐次 GPU 活动与 CUDA API 时间线。按请求、step、rank、stream、CUDA Graph 节点和真实调用匹配 |

| 局部回放输入 | 从原版调用保存实际张量、shape、dtype、stride、启动参数、mask、路由、KV 页和页表。恢复影响执行的输入、输出缓冲初始状态与缓存条件 |

| 两版的局部耗时 | 复用已有的原版局部结果，或按缺失条件补一次。对候选用相同计时边界测目标启动的耗时之和、相关区间跨度、启动数及可能改变的临时显存或同步 |

| 候选的工作量与依赖 | 候选源码、编译产物、实际 grid、tile、launch 序列和消息。动态分支按真实输入核对 |

| 硬件速率上限 | 对应 GPU、时钟范围、指令模式、内存接口或有向链路的 FLOP/s、OPS/s、指令/s 或 B/s |

  

profiler 按 kernel 名称给出的调用次数、总耗时和均值可以用来选目标。预测需要可定位到 step 和真实调用的时间线。张量内容和路由状态从实际调用保存。SGLang 和 vLLM 都按服务实际选中的后端、调用入口和执行模式采数。 [Nsight Systems 的 Kernel 统计与逐次记录](https://docs.nvidia.com/nsight-systems/AnalysisGuide/) · [FlashInfer-Bench 的 Workload 规范](https://github.com/flashinfer-ai/flashinfer-bench/blob/main/docs/flashinfer-trace/workload.mdx)

  

### 2.3 减少重复计时

  

先按实际派发条件给原版调用分组。可合用一组原版局部结果的样本，应匹配原版二进制与调用入口、输入及布局、eager／CUDA Graph、相关 rank 和 stream、GPU 型号与时钟、缓存和争用条件、计时边界。若只改变候选代码，同组原版局部结果继续使用。变化仅涉及个别组时，仅补这些组。台账注明每个数值是读取已有记录、从实现计算，还是这次新测。

  

同一类 Kernel 有多种实际条件时，优先保存常见调用和占 GPU 时间较多的调用。用原版逐次 GPU 记录统计各组的调用次数和累计 GPU 耗时。若只能保存两组，先选调用次数最多的一组（次数相同则选累计 GPU 耗时较长的一组），再从其余组中选累计 GPU 耗时最长的一组。记录统计窗口，以及选中组占该类 Kernel 的调用次数和 GPU 耗时的比例。

  

原版部署时间线中的计时和局部计时可以合用，前提是能够核对计时边界和执行条件等价，且差异在预设误差范围内。已有的原版局部时间、原版输出对照和真实实参可以供后续候选一起复用。一次局部记录同时提取目标启动和整个区间的耗时，避免为两层分别跑。时钟或缓存状态有漂移、旧结果无法核对时，才在同一局部测量中交替测原版和候选。

  

单卡能复现的调用在单卡测。涉及通信或资源争用的调用用实际参与的 rank 和相邻活动回放。长上下文按原版已执行的 chunk 逐次保存和回放，保留每次调用使用的上下文与 KV 页。可写缓冲恢复到相同初始状态。只有评估规则允许且地址分布、缓存行为和计时影响均已核对，才使用裁剪、重编号的分页 KV。回放前核对输入、输出、KV、候选临时缓冲与运行时所需显存。

  

同一设备配置下，在同一个回放进程中依次运行选中的实参组，复用 CUDA 初始化和适用的编译缓存。按需加载当前组实参，恢复输入、输出缓冲和缓存状态，再按匹配的计时边界测量。需要重复计时时，在同一进程内完成。记录进程启动、各组回放的起止和显存峰值。

  

### 2.4 候选调用的耗时增量

  

- **已确认会走候选实现，且有回放计时。** 只有这类调用才计入候选造成的耗时变化。使用相同实参和执行条件下的回放计时，按第 3.7 节计算，并将结果用于 Step 和 E2E 点预测。

- **已确认回退原版。** 目标 Kernel 仍执行原版，目标 Kernel 的耗时增量记为 0，因为执行的实现没有变。

- **无法确认是否走候选实现，或缺少匹配的回放计时。** 点预测中目标 Kernel 的耗时增量按 0 计算，沿用原版耗时。

  

目标调用已有可用增量，但缺少把变化传到 Step 必需输出的依赖或计时边界时，保留 Kernel 预测，受影响 Step 的变化记为未知。第 5 节按已知范围汇总，不把这部分变化按零计入完整 E2E。

  

## 3. 第一层 Kernel 下界与预测

  

### 3.1 通用公式

  

令 $k$ 为一次 GPU kernel 启动，$\rho$ 为它使1/用的一项资源，例如某个 rank 的 Tensor Core、指令流水线、HBM 接口或有向通信链路。$W_{k,\rho}^{\min}$ 是在该次计时范围内必须由 $\rho$ 完成的工作量。$U_\rho^{\max}$ 是同一资源与计数口径的硬件速率上限。任何真实耗时 $t_k$ 都满足 $W_{k,\rho}^{\min}\le U_\rho^{\max}t_k$。若 $\mathcal P_k$ 是已证实的串行依赖链集合，$\ell_e$ 是链上操作 $e$ 的可证明耗时下界，则

  

$$

L_k=\max\left\{

\max_\rho\frac{W_{k,\rho}^{\min}}{U_\rho^{\max}},

\ \max_{\pi\in\mathcal P_k}\sum_{e\in\pi}\ell_e

\right\}\le t_k.

\tag{1}

$$

  

独立资源允许重叠，每项都约束同一个耗时，所以取最大值。已证明串行的操作才在链上相加。计算分子与峰值对齐实际指令模式和位宽。流量分子与峰值对齐接口和方向。缺少某项必做工作的证明时，该项下界取零，仍使用其余已知约束。局部实测的最高带宽或算力可用来预测对应环境的性能，理论下界使用可证明的硬件上限。固定候选时使用它的必做指令和字节。若要求对所有可接受实现都成立的上限，只保留它们共同承担的工作。将各 dtype 的计算时间相加要有串行或共享流水线的依据。用 atrex-bench 的 SOL 做交叉核对时，保持工作量、峰值与 eager／CUDA Graph 的计时口径一致。 [atrex-bench 的 SOL 口径](https://github.com/alibaba/atrex-bench/blob/main/docs/roofline_semantics.md)

  

**从实现取得实际执行量。** 从调用入口读取实际 grid、参数和输入状态，逐条匹配编译后的分支、循环和指令。$a$ 为静态指令位置，$b$ 为 grid 中的 CTA，$j$ 为到达该指令的一组循环索引，$u$ 为该指令的发出单位，按实际指令取 thread、warp 或 warpgroup。其发出次数为

  

$$

n_a(x)=\sum_{b,j,u}\mathbf 1\{b,j,u\text{ 在输入 }x\text{ 下发出指令 }a\}.

\tag{2}

$$

  

$\mathbf 1$ 在条件成立时为 1。若循环的起点、开区间终点和正步长分别为 $l,h,z$，该循环次数为 $\max(0,\lceil(h-l)/z\rceil)$。有动态上下界时按 CTA 和外层迭代分别求。persistent kernel 用实际领取的 tile。mask 跳过 load 的字节可以扣除，mask 补零后仍发出的 MMA 要计入。能证明的最少次数用于下界，局部实测或动态计数用于核对实际执行量。 [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/) · [Nsight Compute 指令与内存指标](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

  

下面五组公式提供式 (1) 的计算、读写或通信分子。一个融合 kernel 对各项实际执行的工作一起计数。按编译产物对共用工作计一次，已被融合消去的中间读写取零。

  

| 原建模类别 | 套用的公式和需要读取的实现信息 |

| --- | --- |

| 1. 线性／投影 | 矩阵乘。QKV、MLP、LM Head 的本地矩阵大小、tile、split 和 epilogue |

| 2. Attention | 矩阵乘、归约、索引读写。实际 Q–KV 配对、QK／PV tile、softmax、KV 记录 |

| 3. MoE | 矩阵乘、选择、索引读写、归约、通信。实际路由表同时决定专家行数、分发和合并 |

| 4. 归一化 | 归约和逐元素。分组长度、统计量算法、scale、bias 和融合项 |

| 5. 激活 | 逐元素。元素数、SiLU／GELU 等实际近似和融合乘法 |

| 6. 位置编码 | 逐元素和索引读写。Q／K 中的旋转对和位置对应的频率 |

| 7. 元素级运算与数据搬运 | 逐元素和索引读写。输出索引到输入地址的映射、实际读写和广播 |

| 8. 归约与选择 | 归约、选择及 scan。归约树、比较器或每一轮筛选 |

| 9. Embedding | 索引读写。每个 token ID 对应的实际表行、返回向量和索引元数据 |

| 10. KV Cache 管理 | 索引读写。实际页表、访问的缓存记录、slot 写入和页表更新 |

| 11. 通信 | 消息和链路流量。参与 rank、收发字节、路径和依赖 |

| 12. 量化与反量化 | 逐元素、归约、矩阵乘。scale 分组、打包位宽、指令模式 |

| 13. 采样与投机解码 | 选择、scan、索引读写。实际 logits、采样轮数、验证节点和 KV 更新 |

| 14. SSM／Mamba | scan／递推、卷积、索引读写。序列长度、状态维度、tap 和缓存读写 |

  

### 3.2 矩阵乘、点积和卷积

  

对 MMA 模式 $d$，令 $\mathcal A_d$ 为使用该模式的静态指令集合，$M_a,N_a,K_a$ 为指令 $a$ 的矩阵形状。实数乘加按两次浮点操作计，$n_a(x)$ 取式 (2) 的发出次数。也可以在同一口径下直接数完整的计算 tile。

  

$$

F_d(x)=2\sum_{a\in\mathcal A_d} n_a(x)M_aN_aK_a.

\tag{3}

$$

  

Dense GEMM 和 grouped GEMM 使用相同的公式。对本 rank 的第 $\gamma$ 个矩阵乘，$M_\gamma,N_\gamma,K_\gamma$ 为实际行数、列数和归约长度，$B_M,B_N,B_K$ 为该问题的完整计算 tile。$K_{\gamma,j}$ 为第 $j$ 个 split-K 的实际归约长度。每个输出 tile 处理全部 split 时，执行的操作数为

  

$$

F_\gamma=

2\left\lceil\frac{M_\gamma}{B_M}\right\rceil

\left\lceil\frac{N_\gamma}{B_N}\right\rceil

\left(\sum_j\left\lceil\frac{K_{\gamma,j}}{B_K}\right\rceil\right)

B_MB_NB_K.

\tag{4}

$$

  

无 split-K 时只有一项 $K_{\gamma,1}=K_\gamma$。若有 tile 跳过、实际发出较小的尾部 MMA 或每个输出 tile 的 split 不同，回到式 (3)。QKV 融合到一笔 GEMM 时使用合并后的真实矩阵形状。每次 split 的 partial 写回和后续合并进入读写与归约公式。SIMT 点积按实际发出的 FMA 等指令使用式 (2)。整数及结构化稀疏模式应当将分子和硬件峰值统一到对应的 OPS 或 FLOP 口径。

  

**Attention。** 令 $q_i$ 为请求 $i$ 在本次调用中的 query 数，$H_q$ 为本 rank 的 query head 数，$\mathcal K_{i,h,j}$ 为 head $h$ 的第 $j$ 个 query 实际可见的 key 集合。由上下文长度、mask、窗口和稀疏索引得到

  

$$

E_{\rm attn}=\sum_i\sum_{h=1}^{H_q}\sum_{j=1}^{q_i}

\lvert\mathcal K_{i,h,j}\rvert.

\tag{5}

$$

  

对 TKCC D.1 式 (7)–(8) 的因果窗口情况，$q$ 为新 query 数，$c$ 为已缓存的前缀长度，$m$ 为每个 query 可见 key 数的上限。最先有 $u=\max(0,\min(q,m-c-1))$ 个 query 尚未达到上限，单个 head 的配对数为 $P(q,c;m)=uc+u(u+1)/2+(q-u)m$。无窗口时取 $m=c+q$。对独立的滑窗、压缩稀疏分支，D.1 式 (9) 的长程项可用 $P(q,c;s_{\rm top}r_c)/r_c$ 估计。$s_{\rm top}$ 是选中的压缩记录数上限，$r_c$ 是每条记录代表的 token 数。整块压缩、页边界、合并重叠 key 或树形 mask 按实际 key 集合取整，计算下界用已证实的计数。独立稀疏 indexer 按它实际评分的记录集合再次应用式 (5)。

  

D.1 式 (10) 给出有效计算量 $F_{\rm QK}=2E_{\rm attn}D_{\rm QK}$、$F_{\rm PV}=2E_{\rm attn}D_V$。$D_{\rm QK}$、$D_V$ 分别为 QK 点积宽度和 value 宽度。GQA 以 query head 计配对，KV head 数用于缓存字节。MLA 的 latent 宽度、RoPE key 宽度、未旋转 key 宽度和展开后的 value 宽度分别为 $d_c,d_r,d_{\rm nope},d_v$。吸收投影时取 $(D_{\rm QK},D_V)=(d_c+d_r,d_c)$，未吸收时取 $(d_{\rm nope}+d_r,d_v)$。实际 MMA 量再按每个 QK／PV tile 的执行形状代入式 (3)，并计 KV 读写、softmax 和 split merge。 [TKCC 附录 D.1，PDF 第 35–36 页](/Users/user/6aeb3e27b0a7e915c3091fde_Together-AI_Together-Compiler.pdf)

  

**MoE 专家计算。** $B$ 为路由前 token 数，$K_i$ 为 token $i$ 在容量和丢弃规则后实际送出的专家数，$e_{i,j}$ 是它的第 $j$ 个专家。令 $\mathcal E_r$ 为 rank $r$ 的专家集合，$P_e$ 为专家 $e$ 处理一个 token 的有效 FLOP，$S_e$ 为完整遍历该 rank 本地专家权重的字节。沿用 TKCC D.2 的每 rank 实际配对数 $A_r$ 和活跃专家数 $Z_r$，

  

$$

\begin{aligned}

M_e&=\sum_{i=1}^{B}\sum_{j=1}^{K_i}\mathbf 1\{e_{i,j}=e\},&

A_r&=\sum_{e\in\mathcal E_r}M_e,\\

Z_r&=\sum_{e\in\mathcal E_r}\mathbf 1\{M_e>0\},&

F_r&=\sum_{e\in\mathcal E_r}M_eP_e,\\

Q_r^{\rm weights}&=\sum_{e\in\mathcal E_r}\mathbf 1\{M_e>0\}S_e .

\end{aligned}

\tag{6}

$$

  

$M_e$ 是专家的有效行数，各投影以实际执行行数和 padding 代入式 (3) 或 (4)。$F_r$ 和 $Q_r^{\rm weights}$ 分别是有效计算量和一次权重遍历的字节。等宽专家得到 D.2 的 $F_r=A_rP_e$ 和 $Q_r^{\rm weights}=Z_rS_e$。专家 LoRA 以实际处理行数和 adapter rank 构建两次低秩矩阵乘。路由 gate GEMM 同样按式 (3) 或 (4)。未来路由不同的预测可用原版同类请求的联合路由样本计算最忙 rank。理论下界使用已知路由，或所有允许路由共同承担的工作量。 [TKCC 附录 D.2，PDF 第 36–37 页](/Users/user/6aeb3e27b0a7e915c3091fde_Together-AI_Together-Compiler.pdf)

  

**卷积。** 令 $\mathcal O$ 为实际计算的输出标量集合，$\mathcal H_o$ 为输出 $o$ 使用的输入通道与卷积 tap 组合。直接实现的乘加数为 $\sum_{o\in\mathcal O}\lvert\mathcal H_o\rvert$，根据分支核对跳过的 tap。用 implicit GEMM 的实现按式 (3) 枚举计算 tile。

  

### 3.3 逐元素、索引读写和数据搬运

  

$\mathcal X$ 枚举这次调用实际处理的项目，项目 $z$ 可以是一个标量、向量、旋转对或索引记录。$c_f(z)$ 是处理该项时执行的第 $f$ 类标量操作数。$X$ 是参与读写的缓冲区，$Q^{\rm rd}_{z,X},Q^{\rm wr}_{z,X}$ 是按地址和 mask 计算的实际请求字节，包含重复读写。固定宽度记录的访问次数为 $n_X^{\rm rd},n_X^{\rm wr}$，每条宽 $B_X$ 字节，则

  

$$

N_f=\sum_{z\in\mathcal X}c_f(z),\qquad

Q^{\rm req}=\sum_{z\in\mathcal X}\sum_X

(Q^{\rm rd}_{z,X}+Q^{\rm wr}_{z,X}),\qquad

Q_X^{\rm req}=(n_X^{\rm rd}+n_X^{\rm wr})B_X .

\tag{7}

$$

  

地址由原始基址、stride、索引和存储宽度确定。读写去重按实际物理地址求并集，保留实际发出的重复请求用于指令和访存计数。若某次调用必须读取 $Q_{\rm unique}$ 字节互不重叠的数据，起始时至多 $C_{\rm cached}$ 字节可从 HBM 之外的缓存取得，在输入只能来自这些缓存或本地 HBM 的条件下，HBM 读取至少为

  

$$

Q_{\rm HBM}^{\min}=\max(0,Q_{\rm unique}-C_{\rm cached}).

\tag{8}

$$

  

计时结束前必须写回 HBM 的字节另计。已缓存的 KV、融合后留在片上的中间结果和可延迟写回的字节按实际必经接口处理。逻辑字节、物理请求字节和经 HBM 的字节分别记录。

  

- **激活、逐元素与张量变换。** 同一条激活处理 $N$ 个元素时，$N_f=Nc_f$，其中 $c_f$ 从 SiLU、GELU、SwiGLU 等实际实现读出。对 add、mul 或实际 copy 的 transpose／concat／permute，枚举输出索引，再由各输出定位读写地址。仅改变 view 时，该操作的 GPU 读写数为零，后续调用按新的 stride 计数。

- **RoPE。** 在式 (7) 中令 $z$ 为一个旋转对。$T_X,H_X,D_{{\rm rot},X}$ 分别为 $X=Q,K$ 的 token 数、head 数和旋转通道宽度，则项目数 $N_{\rm pair}=\sum_{X\in\{Q,K\}}T_XH_XD_{{\rm rot},X}/2$。标准二维旋转每项有 4 次乘和 2 次加减，读取两个输入并写两个输出。频率表读次数按位置和实际复用计。物理指令按编译结果计入式 (2)。

- **Embedding。** 令 $z$ 为一个有效 token ID 的查表。设 $B$ 为查表 token 数，$D_{\rm emb}$ 为本地表行宽，$b_{\rm id},b_{\rm table},b_{\rm out}$ 为 ID、表、输出的每元素字节。每 token 各读一次 ID 和表行并写一次结果时，式 (7) 为 $B[b_{\rm id}+D_{\rm emb}(b_{\rm table}+b_{\rm out})]$。去重表字节用实际不同表行数乘行宽。分片、量化或同一表行由多线程复用时，按实际访问数代入式 (7)。

- **MoE permute／gather。** 式 (7) 的项目是路由表的实际记录。$R_i$ 为 token $i$ 的输入向量实际读取次数，$\sum_iR_i$ 为输入记录读取数。每条有效路由各写一份向量时，输出写入 $\sum_iK_i$ 条。每条记录宽度取本地向量元素数乘元素字节。专家直接按索引读输入时，该笔读量计在专家入口。

- **量化与反量化。** $g$ 为一个 scale 分组，$N_g$ 为该组元素数，$w$ 为打包位宽，$b_{s,g},b_{z,g}$ 为该组 scale 和 zero point 字节。每组从整字节开始并紧凑打包时，存储量为 $\sum_g(\lceil N_gw/8\rceil+b_{s,g}+b_{z,g})$。逐值 quant／dequant 的 cast、舍入、乘法和 unpack 用式 (7)，scale 的 amax 等用归约，scaled GEMM 用式 (3)。实际对齐、读取及指令内处理的 scale 按编译路径计。

  

**KV Cache。** 直接复用 TKCC D.1 式 (12)–(13) 来确定式 (7) 的记录数。$n_{\rm ctx}$ 是上下文 token 数，$W$ 是滑窗长度，$r_c$ 是压缩比，$n_{\rm win}=\min(n_{\rm ctx},W)$、$n_{\rm kv}=\lceil n_{\rm ctx}/r_c\rceil$。按实际 backend 的出块规则修正压缩取整。$B_{\rm win},B_{\rm kv},B_{\rm idx}$ 分别为窗口、长程 KV、稀疏 indexer 的每记录字节。GQA 的一条 KV 记录有 $H_{\rm kv}(D_{\rm QK}+D_V)$ 个元素，$H_{\rm kv}$ 是本地 KV head 数，key/value 共用记录时按共享宽度计一次。MLA latent cache 的宽度为 $d_c+d_r$。$N_{\rm cand}$ 是 indexer 实际评分记录数的上限，$s_{\rm top}$ 是长程读的上限。如两块 KV 不重叠、一条 Decode query 访问对应记录各一遍，

  

$$

\begin{aligned}

Q_{\rm stored}

&=n_{\rm win}B_{\rm win}+n_{\rm kv}B_{\rm kv}+n_{\rm kv}B_{\rm idx},\\

Q_{\rm read}

&=n_{\rm win}B_{\rm win}+\min(n_{\rm kv},s_{\rm top})B_{\rm kv}

+\min(n_{\rm kv},N_{\rm cand})B_{\rm idx},\\

Q_{\rm write}^{\rm req}&=\sum_X n_X^{\rm wr}B_X .

\end{aligned}

\tag{9}

$$

  

各项只在该层实际有对应分支时计入。全量读取时令相应上限为 $n_{\rm kv}$。多 query、有 KV 别名或跨请求共享 prefix 时，从式 (5) 的 key 集合和实际页表得到记录集，再回到式 (7)–(8)。每次写沿用同一记录宽度，$n_X^{\rm wr}$ 从真实 slot mapping 计数，包括新增、覆盖、暂存。若压缩方案用 $\lceil n_{\rm ctx}/r_c\rceil$ 条记录且只追加，写前有 $c$ 个 token、这次写 $q$ 个 token 时，新长程记录数为 $\lceil(c+q)/r_c\rceil-\lceil c/r_c\rceil$。窗口覆盖另计。页表更新在实际执行对应操作的 CPU 或 GPU 节点计入。 [TKCC 附录 D.1，PDF 第 36 页](/Users/user/6aeb3e27b0a7e915c3091fde_Together-AI_Together-Compiler.pdf)

  

### 3.4 归约、选择和采样

  

设第 $r$ 组有 $L_r$ 个有效元素，$\mathcal V_r$ 是实际归约树中执行的合并节点，$a_v$ 是其中节点 $v$ 合并的输入数。每个节点可展开为二元运算时，

  

$$

N_{\rm combine}=\sum_r\sum_{v\in\mathcal V_r}(a_v-1).

\tag{10}

$$

  

完整归约一次且每个元素只进入一次树时，得到 $\sum_r\max(0,L_r-1)$。归约树的 padding、partial、重复计算、shuffle 和同步按式 (2) 与式 (7) 统计。

  

- **归一化。** $x_{r,j}$ 是第 $r$ 组的第 $j$ 个输入。非空组的直接 RMSNorm 先用式 (7) 计 $\sum_r L_r$ 次平方，再用式 (10) 得到均方 $m_r=\sum_jx_{r,j}^2/L_r$。LayerNorm 对均值 $\mu_r=\sum_jx_{r,j}/L_r$ 和方差 $\sigma_r^2=\sum_j(x_{r,j}-\mu_r)^2/L_r$ 分别计归约。Welford 的合并按其实际统计量更新计数。每组的倒数平方根、每元素的 scale／bias、融合残差均回到式 (7)。

- **Softmax。** 直接实现按同一行计 max、sum 两次归约，以及各元素实际发出的 exp 和归一化。online softmax 用各 tile 的归约长度代入式 (10)，再按实际合并的 tile 数统计状态合并、rescale 和向量更新。Split attention 的 partial 合并用同一公式。

- **MoE combine。** 令 $z_{i,j,d}$ 为第 $i$ 个 token 的第 $j$ 个专家结果的第 $d$ 个元素，$w_{i,j}$ 为路由权重。输出 $y_{i,d}=\sum_{j=1}^{K_i}w_{i,j}z_{i,j,d}$。直接先乘再求和时，对宽度 $D_{\rm out}$ 的向量做 $D_{\rm out}\sum_iK_i$ 次乘及 $D_{\rm out}\sum_i\max(0,K_i-1)$ 次加。提前乘过权重时，在实际完成乘法的节点计入。

- **Top-k、top-p 与采样。** 令 $P_r$ 为行 $r$ 的实际处理轮数，$\mathcal E_{r,j}$ 为该行第 $j$ 轮访问的元素记录，$\mathcal C_{r,j}$ 为执行的比较器集合。按 $\sum_r\sum_{j=1}^{P_r}\lvert\mathcal E_{r,j}\rvert$ 计扫描量，按同式替换为 $\mathcal C_{r,j}$ 计比较数。重复访问在记录中分别计入。Radix 筛选按每轮候选数数桶更新。Top-p 的排序、prefix scan、阈值判断各按其实际操作计。采样重试按实际次数。

- **投机解码。** Draft／verify 的模型计算按实际执行的 token 或树节点代入各算子通式。接受／拒绝以实际检查的节点为项目套用式 (7)、(10)。已计算后被拒绝的节点仍计工作量，重采样及 KV 写入、回收按实际索引读写计。

  

### 3.5 Scan 与状态递推

  

令 $r$ 为 scan 的一组，$P_r$ 为实现的 pass 数，$\mathcal C^{\rm scan}_{r,j}$ 为该组第 $j$ 个 pass 执行的合并实例。合并数为

  

$$

N_{\rm scan}=\sum_r\sum_{j=1}^{P_r}\lvert\mathcal C^{\rm scan}_{r,j}\rvert .

\tag{11}

$$

  

直接遍历长度 $L_r$ 的非空组做 inclusive scan 时有 $L_r-1$ 次合并。整行按距离 $d_j$ 取左侧输入的第 $j$ 级有 $\max(0,L_r-d_j)$ 次。分块方案按块内、块间及前缀写回实际发生的操作分别计。

  

SSM 对第 $r$ 组共 $L_r$ 个位置、每位置 $D_r$ 个状态分量。标量更新 $h_{r,t,i}=a_{r,t,i}h_{r,t-1,i}+b_{r,t,i}$ 中，$t$ 为位置、$i$ 为状态分量，$h$ 为状态，$a,b$ 是实际系数。直接递推有 $\sum_r L_rD_r$ 次更新。仿射 parallel scan 按 $(a_2,b_2)\circ(a_1,b_1)=(a_2a_1,a_2b_1+b_2)$ 合并，先应用下标 1 的变换，每次合并按式 (11) 数一次。Selective scan、selective state update 和线性 Attention 的状态访问用式 (7)。Conv1d 用第 3.2 节的卷积公式，Prefill chunk 中实际转化为矩阵乘的部分用式 (3)。 [Mamba 论文](https://arxiv.org/abs/2312.00752)

  

### 3.6 通信

  

令 $\mathcal M$ 为此次通信的消息或 chunk，$m$ 是其中一项，$v_m$ 为它的字节。$\ell$ 表示有向链路或发送／接收端口，$a_{m,\ell}$ 是消息 $m$ 经过 $\ell$ 的次数。固定协议和拓扑时，

  

$$

V_\ell=\sum_{m\in\mathcal M} v_m a_{m,\ell},\qquad

L_{\rm comm}=\max_\ell \frac{V_\ell^{\min}}{BW_\ell^{\max}} .

\tag{12}

$$

  

$V_\ell^{\min}$ 是已证实必须经过该资源的字节，$BW_\ell^{\max}$ 为同方向的带宽上限。按实际轮次、包头、对齐及 GPU 上的归约和读写补充式 (1) 的分子。点对点 Send／Recv 直接用实际发送张量与路径。

  

对均匀 ring 的 $n$ 个 rank，令 $S$ 为完整张量的字节。All-Reduce 每 rank 发 $2(n-1)S/n$ 字节，All-Gather 或 Reduce-Scatter 发 $(n-1)S/n$ 字节。依照 TKCC D.3 式 (14)，在同拓扑、算法和消息大小范围内，也可用 $\widehat t_{\rm comm}=\alpha+V_{\rm send}/BW_{\rm eff}$ 给出点估计。$\alpha$ 与 $BW_{\rm eff}$ 是匹配条件下通信单测拟合的延迟和带宽，$V_{\rm send}$ 为每 rank 的发送量。Tree、NVLS 或分层协议使用各自的消息，不同链路用实际依赖决定能否重叠。

  

**MoE 的 dispatch／combine。** 复用式 (6) 的路由表和 TKCC D.3 的分发规则。$\mathcal I_a$ 为源 rank $a$ 的 token 集合，$g(e)$ 为专家所在 rank，$h(b)$ 为 rank $b$ 所在域，$d$ 为目的域。逐配对直发与按远端域去重的记录数分别为

  

$$

\begin{aligned}

N_{a,b}^{\rm direct}

&=\sum_{i\in\mathcal I_a}\sum_{j=1}^{K_i}\mathbf 1\{g(e_{i,j})=b\},

&& b\ne a,\\

N_{a,d}^{\rm domain}

&=\sum_{i\in\mathcal I_a}\mathbf 1\{d\in\{h(g(e_{i,j})):1\le j\le K_i\}\},

&& d\ne h(a).

\end{aligned}

\tag{13}

$$

  

直发每个远端配对一条记录。分层协议每 token 向同一远端域发一次，域内再按实际路由转发。$N$ 为某一段上式得到的记录数，$D$ 为传输向量宽度，$b_{\rm val}$ 为每元素字节，$V_{\rm meta}$ 为该段元数据字节，每条消息的字节由 $NDb_{\rm val}+V_{\rm meta}$ 构造后代入式 (12)。Combine 以实际返回路径计数，域内先加权合并时才按 token 和域合并返回记录。按原版及候选的实际协议分别计。域内链路与 NIC 独立时，D.3 式 (16) 由两段的最大值约束完工，两段共用链路时在同一链路累计字节。同步轮次的串行性按实际依赖核对。 [TKCC 附录 D.3，PDF 第 37–38 页](/Users/user/6aeb3e27b0a7e915c3091fde_Together-AI_Together-Compiler.pdf) · [NCCL Collective Operations](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)

  

### 3.7 从局部时间差计算候选耗时

  

对一个实际调用条件 $x$，令 $n_x^c$ 为候选目标 GPU 启动数，$L_{x,j}^c$ 为候选第 $j$ 次启动由式 (1) 得到的下界。$K_x^{v,z}$ 为版本 $v$ 在来源 $z$ 中每次调用的目标启动耗时之和，$z=\mathrm{trace}$、$\mathrm{local}$ 分别表示部署时间线、局部回放。按有代表性的同口径样本求均值。Kernel 预测为

  

$$

\begin{aligned}

L_{K,x}^c&=\sum_{j=1}^{n_x^c}L_{x,j}^c,\\

\Delta K_x&=K_x^{c,\rm local}-K_x^{0,\rm local},\\

\widehat K_x^c&=\max\big(L_{K,x}^c,\ K_x^{0,\rm trace}+\Delta K_x\big),\\

L_{k,x}^{c,\rm avg}&=L_{K,x}^c/n_x^c,\qquad

\widehat t_{k,x}^{c,\rm avg}=\widehat K_x^c/n_x^c\quad(n_x^c>0).

\end{aligned}

\tag{14}

$$

  

$L_{K,x}^c$ 约束的是各次启动耗时的**和**，$L_{k,x}^{c,\rm avg}$ 和 $\widehat t_{k,x}^{c,\rm avg}$ 对应单次启动的平均口径。目标被合法消去且 $n_x^c=0$ 时，该目标启动耗时之和为零。新增或保留的其余工作仍进入 Step。存在不同职责的启动时，也可按各自匹配的类别分别报告。该算子入口的实际完工时间在 Step 图中单独求。

  

将部署与局部的耗时差记为 $b_v=K_x^{v,\rm trace}-K_x^{v,\rm local}$。候选部署耗时等于原版部署耗时加局部两版差，再加 $(b_c-b_0)$。式 (14) 的点估计取 $b_c-b_0=0$。核对 shape、分支、时钟、缓存和争用条件，必要时从邻接活动局部回放求范围。将原版部署耗时、局部时差和偏差差值的范围相加，再与耗时下界取交集。若范围与下界冲突，核对工作量和计时边界。若原版部署计时与局部计时可按第 2.3 节共用，两个原版项按同一数值处理，候选局部耗时直接用于点预测，并保留共用计时的误差范围。不同条件的候选单次启动均值按候选调用次数 $m_x^c$ 计算为 $\sum_xm_x^c\widehat K_x^c/\sum_xm_x^c n_x^c$，分母须为正。固定派发时从原版取得 $m_x^c$，派发改变时用第 5 节的执行计划。

  

**同一回放计算 Step 所需的区间差。** $J$ 表示已确认受候选影响的局部执行区间。$d_J^{v,z}$ 为该区间从规定入口到规定出口的耗时。按同一计时边界计算

  

$$

\Delta J=d_J^{c,\rm local}-d_J^{0,\rm local},\qquad

\widehat d_J^c=\max\big(L_J^c,\ d_J^{0,\rm trace}+\Delta J\big).

\tag{15}

$$

  

$L_J^c$ 为这段活动按第 4 节所得的下界。一次局部计时同时提取式 (14) 和式 (15) 的输入。只测目标时取 GPU 启动时间，区间计时包含它触发的拷贝、清零、额外启动和相关等待。可能受影响的 CPU 提交采用清楚标注的主机计时边界。如果区间有提前被其他 stream 消费的输出，记录各输出就绪点和依赖，分别更新图上的节点。只有外部输入在入口就绪、外部消费者都等到同一出口时，才把整个区间作为一个节点。

  

## 4. 第二层 用原版记录的依赖计算 Step 耗时

  

### 4.1 原版依赖图一次建好并复用

  

用封存的原版记录为 Prefill 和 Decode 的 Step 建图。节点可以是一项 CPU 工作、GPU kernel、拷贝、通信，或入口和出口明确的区间。保存各 Step 的入口和必需输出，以及跨 Step 的已有依赖。计入 Step 的时间在 E2E 层沿同一计时边界归属一次。

  

| 依赖 | 取数方法 |

| --- | --- |

| 同一 stream 的前后次序 | 用逐次 GPU 活动和对应的 CUDA 提交记录关联。保留实际的顺序约束，允许提早消费的输出以实际就绪点建边 |

| 跨 stream 等待 | 从 `cudaEventRecord` 与 `cudaStreamWaitEvent`、其他同步 API 或代码中连接生产者与消费者 |

| CUDA Graph | 取实际被执行的 graph 分支、节点和边。一次 host graph launch 对应多个 GPU 节点 |

| 跨 rank 依赖 | 读取原版记录中已有的通信、同步或 chunk 依赖边 |

| 主机和 step 边界 | 区分独立的请求到达或定时提交，以及随 GPU 完成而触发的主机工作。后者接到对应前驱 |

  

从 profiler 和框架原版记录取得依赖。按同一基线保存节点和时长、前驱及后继、依赖顺序、原版节点完成时间、各 Step 的完工时间、目标调用到节点的对应关系，以及 Step 到请求的归属。预测候选时直接读取这些结果。原版部署版本、执行图或计时边界有变化时，只更新受变化影响的基线记录和图。

  

记录中缺少的依赖、等待和输出边界随图保存。预测按已有记录及所列假设解释。无法确定受影响 Step 的候选完成时间时，报告可计算的范围或记 `N/A`。正式计时沿用原 benchmark 的 profiler 与计时设置。 [Nsight Systems CUDA Event Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-event-trace) · [CUDA Graph API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__GRAPH.html) · [NCCL Stream 语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html)

  

### 4.2 一套完工时间公式

  

令 $i$ 为图中节点，$\operatorname{pred}_v(i)$ 为版本 $v$ 下它必须等待的节点。$r_i^v$ 是由图外输入决定的最早可开始时刻，以图入口为零。没有该类限制时取零。$w_i^v$ 是输入和全部前驱就绪后、执行开始前的额外等待，例如未单独建节点的 GPU 排队。$d_i^v$ 是开始后的执行时长，$L_i^v$ 是它的下界，$\epsilon_i^v$ 是超过下界的执行时间。$a_i^v,f_i^v$ 分别是开始与完成时刻，$\mathcal O_{p,s}^v$ 是 step 完成前必须就绪的节点集合。按依赖顺序递推，

  

$$

\begin{aligned}

d_i^v&=L_i^v+\epsilon_i^v,\\

a_i^v&=\max\!\left(r_i^v,\max_{j\in\operatorname{pred}_v(i)} f_j^v\right)+w_i^v,\\

f_i^v&=a_i^v+d_i^v,\qquad

S_{p,s}^v=\max_{i\in\mathcal O_{p,s}^v} f_i^v .

\end{aligned}

\tag{16}

$$

  

无前驱时，内层最大值取入口时刻零。由上游完成触发的等待随前驱完成时间重算。只有独立于该前驱的实际时间约束才进入 $r_i^v$。已由依赖边或区间解释的等待，从额外等待中去掉。

  

**理论下界。** 令 $\epsilon_i^c=0$，$r_i^c,w_i^c$ 只填可证明的最早时刻、等待下界，其余取零。得到路径下界 $L_{p,s}^{\rm path}$。对图中共用的资源 $\rho$，将该 step 内必做的实际工作各计一次得到 $W_{p,s,\rho}^{\min}$，与路径下界取最大，

  

$$

L_{p,s}^c=\max\left(L_{p,s}^{\rm path},\

\max_\rho\frac{W_{p,s,\rho}^{\min}}{U_\rho^{\max}}\right).

\tag{17}

$$

  

每 rank 的计算分别累计，再取最忙 rank。链路流量按实际路径累计。只对能证明依次经过各 rank 汇合点的操作，将各段最慢 rank 耗时按路径相加。使用原版非目标节点耗时作为下界时，明确以该节点及相关依赖在允许的优化范围内不变为条件。

  

**点预测。** 每个候选从同一份共享原版图读取节点和完成时间，各自保存变化。能单独替换的一次启动用第 3.7 节的预测。受影响的多个启动、相邻计算、拷贝、CPU 提交或通信，用式 (15) 或多个边界已测的节点一起更新。以改变的节点和入边发生变化的节点为起点，按依赖顺序用式 (16) 重算这些节点及其受影响的后继。其他节点继续使用原版完成时间。最后对候选必需输出取最大完成时间，与原版 Step 耗时相比。只要图、节点参数和输出边界的变化都纳入这次更新，重算所得与用相同输入全图递推一致。

  

### 4.3 判断 kernel 节省能传到哪里

  

在只改一个节点且依赖和其他节点时长固定时，$A$ 是经过目标 kernel 的最长路径耗时，$B$ 是绕过目标的最长路径耗时，$\delta$ 是该 kernel 省下的时间。Step 的节省为

  

$$

\max(A,B)-\max(A-\delta,B)=\min\{\delta,\max(0,A-B)\}.

\tag{18}

$$

  

当 $A-\delta\le B$，最晚完成的路径已经切换，继续缩短目标 kernel 的收益被截断。多个节点同时改变时，把所有变化合入同一张图后沿依赖更新。若图边、等待或资源争用也发生变化，把对应节点纳入重算，计算范围随影响边界扩展。无法确定受影响的依赖时按第 2.4 节和第 4.1 节报告缺项。Prefill 与 Decode 各自计算和报告。

  

## 5. 第三层 汇总两阶段并求端到端收益

  

### 5.1 先确定两阶段实际执行几步

  

- **Prefill。** 对每条请求，用实际输入长度、已命中的 prefix、chunk 规则和调度记录得到 Prefill step 清单。长请求以实际 chunk 为单位核对目标。采用固定 chunk 大小 $B_P$ 且每步总能处理下一个完整 chunk 时，剩余 $I_P$ 个输入 token 需要 $\lceil I_P/B_P\rceil$ 步。受 batch 限制或缓存分支影响时，从实际计划取步数。

- **Decode。** 记录每步的活跃请求、上下文长度及 graph 分支。普通解码每次为某请求返回一个 token 时，该请求参与的输出步数等于其剩余输出数 $O_D$。若投机解码每轮至少提交一个、至多 $a_{\max}$ 个 token，则对 $O_D$ 个剩余 token 的轮数在 $\lceil O_D/a_{\max}\rceil$ 到 $O_D$ 之间，每轮的 draft、verify 和其他活动另按实际计划计。有零进展或重试时另外记录。接受路径可能变化时，从相同上下文的局部轮次取范围或报缺项。

  

用已有执行计划计算两阶段步数。有候选计划时使用候选计划。用原版清单估算候选时，结果标为固定原版计划下的预测。

  

### 5.2 推导 E2E 时间

  

令 $i$ 为一个请求，$\mathcal S_{i,P}^v,\mathcal S_{i,D}^v$ 为它在两阶段实际参与的 step。请求在该计时区间内必须等各 step 完成，且各步可串行相加时，$T_{i,p}^v=\sum_{s\in\mathcal S_{i,p}^v}S_{p,s}^v$ 为请求 $i$ 阶段 $p$ 的总时间。$G_i^v$ 为同一 E2E 口径内、尚未计入这些 step 的时间，例如排队或主机返回。$N_{\rm req}$ 是比较的请求数。两版的 $T_{i,p}^v$ 按同一方法求解，再相减。采用同一组原版请求的客户端均值 $T_0$，候选请求均值为

  

$$

\begin{aligned}

\Delta T_P&=\frac{1}{N_{\rm req}}\sum_i(\widehat T_{i,P}^c-T_{i,P}^0),\\

\Delta T_D&=\frac{1}{N_{\rm req}}\sum_i(\widehat T_{i,D}^c-T_{i,D}^0),\\

\widehat{\Delta G}&=\frac{1}{N_{\rm req}}\sum_i(\widehat G_i^c-G_i^0),\\

\widehat T_{\rm E2E}^c&=T_0+\Delta T_P+\Delta T_D+\widehat{\Delta G}.

\end{aligned}

\tag{19}

$$

  

Prefill 和 Decode 的次数、时长来自各自的执行计划。在固定原版计划下，从受影响 Step 找到参与该步及通过依赖受影响的请求，只重算这些请求的完成时间。其余已确认未受影响的请求贡献零变化，均值仍按所比较的完整请求数计算。可以局部测到的主机提交、相邻 step 或返回时差纳入对应节点或 $G_i$，只计一次。

  

受影响 Step 的变化未知时，按已有证据给出适用范围。仅能求出一部分请求或时间区间时，单独报告这部分和覆盖率。无法给出完整 E2E 点预测时记 `N/A`。缺项可能改变收益方向时，方向记为不确定。

  

跨 step 或跨请求存在重叠时，将两阶段节点接入同一张请求或批次依赖图，保留请求归属、输出完成事件与真实的交叠。用式 (16) 沿依赖重算受影响的节点，并取得整段完工时间。使用两版整段差替代式 (19) 中相应的逐项差。请求平均延迟按各请求完成减到达取均值，整批完工时间按统一的起点到最后完成计。

  

对于并发会话，kernel 加速可能改变后续请求提交时刻、batch 组成、排队和缓存命中。按候选调度计划计算时，用原版请求、会话提交规则、调度器和缓存规则做离散事件模拟。将第 4 节得到的各类 Prefill／Decode Step 时长提供给模拟器。候选预测可以取原版实测加两版模拟之差。沿用原版计划时，报告该计划下的预测和仍不确定的 E2E 收益。并发窗口的吞吐和延迟分位数各按原 benchmark 的统计口径计算。 [Vidur 论文](https://proceedings.mlsys.org/paper_files/paper/2024/hash/b74a8de47d2b3c928360e0a011f48351-Abstract-Conference.html)

  

### 5.3 耗时下界与理论收益上限

  

若同一请求必须等待所列各步完成，且对应计时间隔确实串行，令 $L_{G,i}^c$ 为没有算进 step 且必经的额外时间下界，则

  

$$

L_i^c=

\sum_{s\in\mathcal S_{i,P}^c}L_{P,s}^c+

\sum_{s\in\mathcal S_{i,D}^c}L_{D,s}^c+L_{G,i}^c.

\tag{20}

$$

  

请求均值下界为 $\sum_iL_i^c/N_{\rm req}$。若存在重叠，用请求或批次依赖图得到路径下界，并与整个窗口各资源的必做工作量除以硬件上限所得下界取最大。只计同一窗口内由这些请求必需的、互不重复的工作。若允许多种派发或实现，在已覆盖所有允许方案时取各方案下界的最小值，或直接使用所有方案共同承担的工作与依赖。采用原版非目标耗时或固定派发时，收益上限相应带有这些条件。

  

令 $L_{\rm E2E}^c$ 为与 $T_0$ 同一口径的候选耗时下界。$N_{\rm out}$ 是固定输出工作量下，同一批次的输出 token 数。对 $L_{\rm E2E}^c>0$，理论加速上限 $\overline S$、延迟降幅上限 $\overline R$ 为

  

$$

\overline S=\frac{T_0}{L_{\rm E2E}^c},\qquad

\overline R=1-\frac{L_{\rm E2E}^c}{T_0}.

\tag{21}

$$

  

在固定 $N_{\rm out}$ 的整批完工口径下，吞吐上限为 $N_{\rm out}/L_{\rm E2E}^c$，吞吐增幅上限为 $\overline S-1$。固定测量时长、完成工作量可能变化的 benchmark 用实际计分口径处理。$L_{\rm E2E}^c=0$ 时，现有约束给不出有限的加速倍率或固定工作量的吞吐上限。

  

### 5.4 预测范围和收益方向

  

在固定图上，将局部测量、局部到部署的偏差、未更新等待的已知范围放入 $d_i^c,r_i^c,w_i^c$，用式 (16) 分别递推低端和高端。若某节点仍复用原版，且能证明其时长误差至多为 $e_i$，则固定图的完工时间受这类误差影响至多为 $\max_{\pi}\sum_{i\in\pi}e_i$，其中 $\pi$ 是入口到输出的一条路径。这是因为每条路径的误差至多是该路径上的误差和。次数或派发可能变化时，计算可行计划各自的范围，再合并。只由局部样本得到的范围按相应样本条件解释。

  

设原版及候选耗时范围分别是 $[T_0^-,T_0^+]$ 和 $[\widehat T_c^-,\widehat T_c^+]$。节省时间以正值表示，范围为

  

$$

[\Delta_{\rm save}^-,\,\Delta_{\rm save}^+]

=[T_0^--\widehat T_c^+,\,T_0^+-\widehat T_c^-].

\tag{22}

$$

  

下端大于零判加速，上端小于零判减速。区间跨过零，或仍缺少可能改变方向的量，记为不确定。始终同时报告本次范围适用的输入、并发与缓存条件。理论下界与这里基于测量或预测的范围分别保留。

  

## 6. 求解与验证

  

```text

固定原版 benchmark、候选替换范围和误差判断规则

读取封存基线，缺失时采集一次原版基线

读取已保存的原版依赖图和完工结果，缺失时建图并计算一次

  

对每个候选

选取实参组，复用匹配的原版计时和输出对照

在同一个回放进程中依次补测需测的组，核对输出

从同一份回放记录取得 Kernel 启动耗时和相关区间耗时

计算 Kernel 下界和预测

更新图中受影响的节点和后继，分别计算 Prefill 和 Decode

按请求归属重算受影响请求，计算 E2E 下界、预测与范围

保存预测、理论收益上限、收益方向和缺项

  

对进入正式验收的候选

冷启动一次，按原规则预热并跑一次完整原版 benchmark

用正式窗口的执行记录核对候选命中及其阶段

用正式实测评分，部署级 Kernel 与 Step 按需抽查

```

  

预测结果按候选、实际调用条件和阶段保存。局部回放用同一实参对照原版输出。正式窗口用实际派发记录核对候选版本、命中条件、次数和阶段。若候选调用通过 CUDA Graph 重放，使用已有的实际重放记录和节点到候选实现的对应关系。实际命中或输出缺少证据时，对应指标注明缺项。

  

Kernel 和 Step 的部署实测用于抽查预测模型。已有同口径实测时直接使用。需要额外 GPU 采样时，可在同一次候选部署的既有预热阶段采集匹配样本，并注明预热口径。报告 Kernel、Prefill Step、Decode Step 和 E2E 的下界、预测和可比实测。只有局部或预热实测时按其口径列出，缺少同口径部署实测的格子记 `N/A`。E2E 仍按完整正式请求计时。

  

耗时按阶段记录。原版基线准备和建图单列，跨候选只计一次。每个候选记录匹配结果读取、局部回放、受影响子图及请求的计算、预测写出、候选冷启动和正式验证的耗时。预测耗时从该候选所需的首次回放开始，到预测写完为止。回放可复用时，从读取匹配计时开始。报告局部回放占比及基线复用时的单候选预测耗时。

  

令 $y_i>0$、$\widehat y_i$ 为同一层、第 $i$ 个可比样本的实测和候选正式计时前的预测，$m$ 为样本数。绝对耗时的 MAPE 为 $(100\%/m)\sum_i\lvert\widehat y_i-y_i\rvert/y_i$，同时报告最大误差和下界违反数。对候选收益，用原 benchmark 的统计口径估计真实节省的范围。再比较预测节省和实测节省，报告两者相差的毫秒数、可判定方向的样本数以及两边均可判定时的方向准确率。直接复用原版均值做一次对照，检查加入局部回放和依赖计算后是否改善了对实际节省的预测。
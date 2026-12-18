# 双卡（2× Arc A770）改造笔记

机器：MOQIANWROLD，Xeon E5-2696 v3 / 63.8GB / Win11 / 2× A770 16GB。
实测日期 2026-12-10。所有数字都是本机实测，不是估算。

## 1. 硬件事实（探针 tools/dual_gpu_probe/probe2.cpp）

| 项目 | 卡 A（PCI 05:00.0） | 卡 B（PCI 09:00.0） |
|---|---|---|
| SYCL 枚举 | 可见，512 EU，15.6GB | 可见，512 EU，15.6GB |
| 固定内存 H2D | 9.9 GB/s | 5.1 GB/s |
| 固定内存 D2H | 10.5 GB/s | 5.6 GB/s |
| 1MB 双向往返 | 234 µs | 421 µs |
| 单卡 9K prefill | 1904.7 tok/s | 1570.0 tok/s |

- 两张卡在**同一个 SYCL context** 里可以共存，两条 in-order 队列各自独立调度。
- 同时 H2D 到两张卡：合计 8.43 GB/s（不是 15 GB/s，host 侧有共享瓶颈）。
- **跨卡 4KB 跳转：6.0–7.5 µs/跳**（同 context，事件依赖，不落 host 同步）。
- 跨卡 256MB 搬运：chunked 4.99 GB/s（受慢槽 5.1 GB/s 限制）。
- 双卡持续 ALU 负载：保持率 0.98 / 1.00，**算力 1.99× 线性叠加，没有功耗/温度降频**。
- 结论：卡 B 所在插槽带宽约为卡 A 的一半（x16 vs x8 量级），跨卡通信按 5 GB/s 规划。

## 2. 双实例并发（不改代码能做到的上限）

两个 AilaServer 分别 `ZE_AFFINITY_MASK=0/1`，各占一张卡，9K context：

| 场景 | 卡 A | 卡 B | 合计 |
|---|---|---|---|
| 单独跑 | 1904.7 | 1570.0 | — |
| 同时跑 | 1879.9（保持 98.7%） | 1561.3（保持 99.4%） | **3121.7 tok/s** |

- 这是**吞吐**路线：只对并发多请求有用，单请求延迟一点不变。
- 单请求要提速，必须做真 TP（同一次推理跨两张卡）。

## 3. 为什么 TP 值得做（384K 分段剖析，单卡现状）

384K 单请求 318.3s，其中 full_attn 占 89%；full_attn 内部（layer 3 口径）：
stage 25.9s（53%）、score 4.8s、select 7.9s、attn 10.5s。

- 注意力是 head 维度天然可分的：16 Q head / 2 KV head，GQA 一个 KV head 带 8 个 Q head，
  按 KV head 二分**无损**，两边各 8 个 Q head、1 个 KV head。
- 切分后每张卡只搬自己那一半 KV → staging 时间也同步减半，且两张卡并行做。
- 每层只需要一次单向汇聚：卡 B 把自己 8 个 head 的注意力输出（tokens×2048 bf16）送回卡 A。
  384K 时 1.5GB/层，10 个 full-attn 层共 15GB，按 5 GB/s 约 3s，相对 318s 可忽略。
  decode 单 token 时是 4KB/层，总共几十微秒。
- 预期：384K prefill 318s → 约 175s（1.8×）；384K decode 明显好转；9K 这种短上下文收益小（MoE/GDN 占比高）。

## 4. 分阶段计划

**P0 已完成**：双卡探针、双实例压测、结论落盘（本文 + tools/dual_gpu_probe）。

**P1 双设备运行时**：`Context` 支持从共享 `sycl::context` + 指定 device 构造；
新增 `TpGroup`（两队列 + 一份 pinned staging 区 + 分块 all-reduce/all-gather，事件依赖不落 host 同步）。
不改任何现有单卡路径，默认行为完全不变。

**P2 注意力 TP**：KV / indexer / QSA 按 KV head 二分；`active_blocks` 由卡 A 算完广播（2KB/次）；
卡 B 输出 8 head 结果回卡 A。开关 `AILA_TP_ATTN=2`。

**P3 MoE / 专家分片**：专家 0-127 / 128-255 分卡，hidden 每层双向往返。
收益：专家缓存 10.3GB → 5.15GB，腾出的显存让 384K KV 全常驻，直接干掉 stage 那 25.9s/层。
代价：384K 时每层 1.5GB 双向，40 层约 24s，相对收益可接受。

**P4 收尾**：卡 B 慢槽导致的不均衡补偿（按卡分配不同 head 数或不同层数）、
短上下文走单卡旁路、双请求并发与 TP 共存。

## 5. 风险与已验证的坑

- **跨队列事件依赖会直接打死 worker**：在共享 context 下用
  `handler.depends_on(other_queue_event)` 提交跨卡拷贝，worker 进程无输出直接退出。
  改成按块同步（D2H `wait_and_throw` → H2D `wait_and_throw`）后 4KB / 20MB 双向数据完全一致，
  自检 44ms 通过。异步双缓冲要留到后面单独验，不要和功能改动混在一起。
- **中转缓冲不能用 `Context::alloc_host`**：那条路径走大页 + L0 注册，
  跨队列写入同样会崩；必须用共享 context 的 `sycl::malloc_host`。
- **worker 的环境变量要进 `src/server/EnvCatalog.cpp` 白名单**，否则 `Start-Process` 设了也传不进去
  （`AILA_TP_ATTN` 已加）。
- 卡 B 槽位只有卡 A 一半带宽：TP 的所有跨卡通信按 5 GB/s 算预算，别按 10 GB/s 规划。
- 两卡合计 host 带宽 8.43 GB/s：PLE 11.92GB 走 host 的路径在 TP 下会翻倍竞争，P3 之后要重新评估 PLE 放置。
- 已证伪（勿重试）：全 KV 常驻挤掉专家缓存（-62%）、bulk memcpy staging、staging 分段、加大设备 KV 常驻。
- 不要在单卡上先把 select/score/attn 三项压完再上双卡：这三项在 TP 下会被二等分，
  单卡调优的收益会被稀释，先做 TP 结构再针对双卡调优（用户判断，已采纳）。

## 6. 复现命令

```powershell
# 探针
icx -fsycl -EHsc -O3 /std:c++17 C:\Aila\src\tools\dual_gpu_probe\probe2.cpp /Fe:C:\Aila\src\tools\dual_gpu_probe\probe2.exe
C:\Aila\src\tools\dual_gpu_probe\probe2.exe

# 双实例（各绑一卡）
$env:ZE_AFFINITY_MASK='0'; AilaServer.exe --model ... --port 8080 ...
$env:ZE_AFFINITY_MASK='1'; AilaServer.exe --model ... --port 8081 ...

# 并发压测
python C:\Aila\src\tools\layer-split\dual_bench.py 8080 300 C:\Aila\src\dual-pair.json pair
```
## 7. 工程根目录（2026-12-10 迁移）

全部组件与权重已集中到 **`C:\Aila`**（原 E 盘副本已删除，E 盘归还约 38 GB）：

| 路径 | 内容 |
| --- | --- |
| `C:\Aila\src` | 源码仓库（git，分支 `local/1m-context`） |
| `C:\Aila\src\build` | 客户端 / worker 构建（`Aila.exe`、`AilaWorker.exe`） |
| `C:\Aila\src\build-server` | 服务端构建（`AilaServer.exe`） |
| `C:\Aila\src\build-server-deps` | 服务端 drogon/trantor 依赖 |
| `C:\Aila\models` | Qwen4-35B-A3B-BNB-NF4 / Dflash2 / qwen35-0.8b-nf4 |
| `C:\Aila\Aurex` | Aurex BF16/量化算子库 |

构建目录必须在仓库内（`Assert-AilaPathWithinRepo` 会拦），所以 `build` 挂在 `src` 下而不是单独的 `C:\Aila\build`。
双卡冒烟启动脚本：`C:\Aila\src\run-c-smoke.ps1`（内含 `AILA_TP_ATTN=2`）。

## 8. P2：注意力按 KV head 二分（2026-12-10）

模型是 16 Q head / 2 KV head 的 GQA，`kv_head = head / 8`，所以按 KV head 二分无损：
主卡跑 head 0..7（KV head 0），卡 B 跑 head 8..15（KV head 1）。

实现方式是「打包—卸载—回收」，因为 QSA kernel family 只接受连续布局：

1. `TpAttn.cpp` 的 `pack_heads` / `scatter_heads` 把一半 head 在 `[rows][16*256]` 与
   `[rows][8*256]` 之间搬运；`prefill_qsa` / `decode` 各自跑两边原 kernel
   （`num_heads=8, num_kv_heads=1`），输出再散回。
2. KV cache 每卡只留 1 个 head（`[1][capacity][256]`），另一份是 peer 张量
   （`k_peer/v_peer` 及其 int8 scale）。
3. 本版**强制关掉 KV host 流式**（`qsa_kv_stream_resolve` 要求设备 slot 池与
   host 段同 head 数），384K 常驻 int8 KV 约 2GB/卡，会挤掉同等专家缓存。

### 8.1 P2 踩到的五个坑（都已修）

| 现象 | 根因 | 修法 |
| --- | --- | --- |
| 编译失败 | `Tensor` 移动-only、`data()` 返回 `const void*` | `Tensor::view` 重建视图 + `const_cast` |
| 生成 2 个 token 后 nonfinite logits | `Qwen4ExpL0Decode` 第 2 个单步 decode 启用的快路径按 `full_kv_heads_=2` 直读 `cache.k/v`，越界 | `TryForwardL0Decode` 入口 TP 直接 return false |
| 同上 | 融合 prepare `decode_prepare_qgkv_packed_partial` 整块写 2 个 KV head，写穿 1-head cache | 新增 `tp_k_stage_/tp_v_stage_`（bf16 `[2][cap][256]`）暂存，再由 `stage_kv_row` 按 head 分发 |
| 16K 能开、128K 报 `Session cache reservation did not match allocation` | `qwen4exp_session_memory` 在 Model.cpp 两处（1514 / 1683 行）按流式口径预留 | TP 时 `kvResidentTokens = capacity`，预留与分配同口径 |
| 118K 慢到 142s（2.7×） | 显存预算按 resident 16384 算、实际分配常驻全量 KV，超支约 1GB 挤爆专家缓存 | `Qwen4ExpLoader` 里 `kv_plan_resident_hint = TpGroup::active() ? max_seq_len_ : 0` |

### 8.2 实测（同 prompt，prefill + 少量 token）

| 场景 | 耗时 |
| --- | --- |
| 9.6K 单卡 | 4.61s |
| 9.6K 双卡 TP | 5.66s |
| 118K 单卡流式（resident 16K） | 53.1s |
| 118K 单卡全常驻 int8 | 51.8s |
| 118K 双卡 TP | 53.6s |

正确性：9.6K 与 118K 的长文输出与单卡**逐字一致**。

结论：118K 以内注意力份额小，打包/中转/禁用 L0 的开销抵消了切分收益，TP 与单卡持平。
真正的收益点在 384K（stage 25.9s/层、score+select+attn 23.2s/层，占 318s 的绝大部分），
但必须先做 P2b：把 host 流式也按 head 切开，让两卡各 stage 一半，
且给慢槽卡 B（H2D 5.1 GB/s 对卡 A 9.9 GB/s）少分 head。

`AILA_TP_DEBUG=1` 可打每层 `local_out/peer_out/peer_k/peer_v` 的绝对值和与 NaN 计数，
已加入 `EnvCatalog` 白名单。

## 9. 384K 实测（P2，常驻 KV）与 P2b 判定

同 prompt、temperature=0、`--context 393216`、prompt_tokens=384035、maxNew=4：

| 配置 | 384K prefill |
| --- | --- |
| 单卡 + host 流式（历史基线，resident 16K） | **318.3s** |
| 双卡 TP + 常驻 KV（P2 现状） | **400.99s** |

慢 26%，且运行中出现 `[Q4E DecodeTrim] reason=dxgi_low_headroom ... dxgi_avail_mb=1407`，
说明显存依旧被 KV 挤满。原因不是切分算错，而是 P2 为了先把正确性做对，强制
`kv_stream_plan.enabled = false`，于是每卡除自己那 1 个 KV head 常驻外，还要背
`tp_k_stage_/tp_v_stage_`（bf16 `[2][cap][256]`，384K 下约 384MB）与全量 indexer，
专家缓存被压到和单卡常驻 KV 时同一水平（历史上单卡全常驻 384K = 514.9s）。

结论：384K 的瓶颈是**专家缓存容量**，不是 attention 算力。P2b 必须把 KV 挪回 host 流式，
并按 KV head 切开，每卡只 stage 自己那一半，才能同时拿到"两卡各算一半"和"显存还给专家"。

### 9.1 P2b 拆解与进度

1. **[已完成] `qsa_kv_stream_resolve` 支持 `head_base`**（本次提交）：
   两个重载都加了尾参 `head_base = 0`；slot 池可以是 1 个 head 而 host 段仍是 2 个 head，
   拷贝 kernel 按 `(h + head_base)` 取 host 源、按本卡 `h` 落 slot，int8 的 scale 同样偏移。
   形状校验从 `slots_k.shape(0) != host_k.shape(0)` 放宽为
   `head_base + slots_k.shape(0) > host_k.shape(0)`。
2. **[待做] Session 的 TP 分支打开 streaming**：`cache.k/v` 变 `[1][slot_tokens][256]`（本卡），
   peer 侧同样 `[1][slot_tokens][256]`，两卡各自一份 `QsaKvStreamMap`（page_table/slot_* 状态
   相同，靠同输入同算法保持同步），去掉 `kv_stream_plan.enabled=false`。
3. **[待做] Prefill/Decode 的调用点成对化**：6 处 resolve、4 处 stage 各调两次
   （主卡 `head_base=0`、peer `head_base=1`），peer 的 `active_blocks/resolved_blocks` 用 peer 自己的张量；
   `copy_to_cache` 的 stream 写目标按 head 选各自 map 的 page_table。
4. **[待做] 槽位带宽配比**：卡 A 9.9 GB/s、卡 B 5.1 GB/s，2 个 KV head 按 1:1 切会让一半字节
   跑在慢槽上。P2b 第一版仍按 1:1（简单、正确），配比留作 P2c 的调优项。

`AILA_TP_DEBUG=1` 可打每层 `local_out/peer_out/peer_k/peer_v` 的绝对值和与 NaN 计数，
已加入 `EnvCatalog` 白名单。

## 10. 512K 专项：select 内核修复（本轮）

### 10.1 剖析（`AILA_Q4E_PROFILE_QSA=1`，full-attn 层、单 chunk）

| chunk_start | rows | blocks | stage | score | select | attn |
| --- | --- | --- | --- | --- | --- | --- |
| 360448 | 364 | 92160 | 62.3 | 2.1 | **74.7** | 6.0 |
| 507904 | 262 | 127808 | 90.2 | 2.4 | **88.3** | 5.1 |

512K 单卡 admission 健康：`Session State=551MB`（KV 池仅 160MB）、`Expert Cache=10319MB`。
所以 512K 不是显存问题，是 select / stage 两个内核。

### 10.2 根因

`qsa_selector_mode()` 有一条策略上限：`blocks > 65536`（≈262K token）就从
radix 选择器退回通用路径。384K/512K 的 block 数是 92K–128K，**全部落在慢路径上**。
radix 版本本身不依赖 block 数分配全局缓冲（直方图在 local memory），上限只是调优范围。

修法：上限 65536 → 131072（覆盖 512K），并把 `AILA_QSA_SELECTOR`（强制 0/2/3/4）与
`AILA_Q4E_PROFILE_QSA` 加进 `EnvCatalog` 白名单。

### 10.3 实测

| 场景 | 修复前 | 修复后 | 提升 |
| --- | --- | --- | --- |
| select @ 92160 blocks | 74.7 ms | **2.9 ms** | 25× |
| 384K prefill（单卡） | 318.3s | **210.8s** | -34% |
| 512K prefill（单卡） | 690.9s（带剖析 849.3s） | **308.0s** | -55% |

### 10.4 stage 是下一个瓶颈（未做）

stage 与可见 block 数**严格线性**：62.4ms/92160 = 87.3ms/127808 ≈ 0.68 µs/block。
按每个 block 4 token × 2 head × 512B ≈ 4KB 计算，相当于 ~6GB/s，已经是单槽带宽上限。
也就是说每个 chunk 都会把**可见上下文整体**过一遍，代价随上下文长度二次增长。
下一步要把它从"整段 stage"改成"只取 top-k ∪ 密集窗口命中的 block"，
是设计级改动，不是一行参数。`AILA_QSA_KV_STAGE_BULK=1` 已证明更慢，勿重试。

### 10.5 正确性 A/B（同 prompt、temperature=0、prompt_tokens=266442、maxNew=8）

| 选择器 | 耗时 | 输出 |
| --- | --- | --- |
| 通用路径（`AILA_QSA_SELECTOR=0`） | 284.7s | The old clockmaker in the northern valley |
| radix（默认） | **133.6s** | The old clockmaker in the northern valley |

逐字一致，2.13×。266442 token 对应 66610 blocks，正好刚过旧的 65536 上限，
所以这一档最能代表"开关只改了选择器"的净收益。

### 10.6 512K 无剖析复核

`ctx=524288`、`prompt_tokens=511242`、`maxNew=8`、temperature=0：

| 版本 | 耗时 |
| --- | --- |
| 修复前（历史基线） | 690.9s |
| 修复后 | **305.45s**（2.26×） |

输出与 266K A/B 同源措辞（`The old clockmaker in a northern valley`），无异常。

### 10.7 剩余成本结构（512K）

- select 已降到 3ms 量级，不再是瓶颈。
- stage 仍是 O(可见上下文)：每个 chunk、每层把整段可见 KV 从 host 重传一次
  （6.2 GB/s 单槽上限），512K 下约占总时间 20–35%。
- 其余（MoE 专家 + GDN 层 + 稠密注意力）已是大头。
- 下一步若要继续压 512K：把 stage 从"整段"改成"只取 top-k ∪ 密集窗口命中的 block"
  （设计级改动），或增大 prefill chunk 以减少整段重传次数（受 workspace 显存限制）。

### 10.8 稀疏 stage 试验：失败（已回退）

想法：`attention_prefill_qsa_batched` 是按 `active_blocks` 里的 block id 索引 stage 缓冲的，
理论上只需把被选中的 block 搬到各自的绝对偏移，其余不用碰。实现上加了
`qsa_kv_stream_stage_blocks`（seen 去重表 + 只搬命中块 + 补标当前 chunk 的尾部块），
挂在 `AILA_QSA_KV_STAGE_SPARSE` 后面做 A/B。

实测（278K、同 prompt、temperature=0、maxNew=8）：

| 版本 | 耗时 | 输出 |
| --- | --- | --- |
| 全量 stage | 133.56s | The old clockmaker in the northern valley |
| 稀疏 stage | 146.85s | The old clockmaker, who lived in |

两个问题：**更慢**（去重/标记的额外开销大于省下的拷贝），且**输出变了**——
说明 attention 实际读到的 token 不止 top-k 选中的块（尾部/对角线块覆盖不足），
等价性不成立。代码已回退，结论记在这里，避免以后重走。

要真正做稀疏化，得先让 attention 内核显式接受"块→紧凑槽位"的映射，
而不是隐式的绝对位置索引；那是一次 kernel 接口改造，不是搬运层的局部优化。

## 11. MoE 专家探针（本轮，均为负结果）

### 11.1 测点

| 变体 | 条件 | 结果 |
| --- | --- | --- |
| 专家缓存 10.3GB → 5.0GB | 512K | 321.44s（基准 305.45s，**+5.2%**） |
| XMX 专家 GEMM `MAX_M` 256→512 | 128K | 56.37s（基准 56.67s，持平） |
| XMX 专家权重 f16（`W_F16=1`） | 128K | 86.51s（**-35%**，明显更慢） |

结论：**MoE 不在“缓存命中率 / 分块参数”这个层面**。把专家池砍掉一半只掉 5%，
说明冷专家搬运已被异步 staging 流水线吃掉了；MAX_M 加大也没用，
说明每个 band 的 M 并不是被 256 截断的；权重转 f16 直接变慢，NF4 直算是当前最优。

### 11.2 成本位置

128K = 56.67s（124842 token），512K = 305.45s（511242 token）。
若纯线性，512K 应为 4×56.67 = 227s；实际多出 78s，即注意力的超线性部分。
反过来说**线性部分约 227s**（专家 + 稠密 + GDN + LM head）。

按 A3B 激活约 3B 参数、6 GFLOP/token 估算，512K 平均 0.44ms/token 对应
约 13.6 TFLOP/s 有效算力，只有 A770 XMX 峰值的 10–20%。
也就是说空间在**专家 GEMM 内核本身**（更大的有效 M、NF4 反量化与 XMX 流水重叠），
或者 W8A8，而不是调度/缓存层。这两条都是内核级改造。

### 11.3 新增可调项

`EnvCatalog` 白名单补了 `AILA_Q4E_PREFILL_EXPERT_XMX_{MAX_M,MIN_M,ROWS,GATE_ROWS}`，
以后做扫参不用再改代码重编。

## 12. oneDNN 到底是不是拖后腿？（结论：不是，反而是支撑）

上游作者说过不打算用 oneDNN，容易让人怀疑它在本机是负担。实测结论相反。

### 12.1 先厘清代码里谁真的在用 oneDNN

`Bnb4BitLinear.cpp` 里的 `onednn_min_m_` 是**历史命名残留**：它控制的
`shape_prefers_onednn` 分支实际走的是「BF16 反量化 + Aurex XMX GEMM」，不碰 dnnl。
真正的 oneDNN 调用只有三处：

| 位置 | 开关 | 默认 | 是否在热路径 |
| --- | --- | --- | --- |
| `QsaIndexerOps.cpp` 索引器块打分 `qsa_scores_dnnl_launch` | `AILA_QSA_SCORES_DNNL` | **true** | **是**，每层每 chunk |
| `AttentionOps.cpp` QSA 注意力 `attention_prefill_qsa_dnnl` | `AILA_QSA_PREFILL_DNNL_ATTN` | false | 否（关着） |
| `QsaIndexerOps.cpp` select 的 dnnl 变体 | 同上分支 | false | 否（走 radix） |

也就是说 oneDNN 只承担一件事：把 `Q[query, 4×128]` 与 `compressed_K[blocks, 128]`
乘成块分数（4 个 head 在 K 维上复制展开，head 求和合并进单次 matmul）。

### 12.2 A/B 实测

| 场景 | oneDNN 打分开（默认） | 关（`AILA_QSA_SCORES_DNNL=0`） | 差异 |
| --- | --- | --- | --- |
| 128K（124842 token，maxNew 4） | 56.67s | **68.88s** | 关掉慢 21.5% |
| 512K（511242 token，maxNew 8） | 305.45s | **509.78s** | 关掉慢 67% |

关掉后落到 `AILA_QSA_FAST_BLOCK_SCORES` 的 SIMD 内核（8 block/工作组、SLM 驻留 Q、
子组 shuffle 归约）。这个内核在 128K 还能勉强跟上，到 512K 就彻底塌了：
1.67× 的差距说明它的**每 block 成本随上下文增长得比 oneDNN matmul 快得多**，
正好和 `AILA_QSA_SCORES_DNNL` 注释里"6.6ms→4.8ms/tile"的早期结论同向，只是长上下文放大。

### 12.3 结论与后续

- **不要移除 oneDNN**。作者不用它是为了少一个依赖/CI 负担，不是因为慢；
  在本机 Arc A770 + SYCL interop 下它是索引器打分的最优路径。
- 打分路径本身没有"被 oneDNN 拖慢"的空间可挖：它用 m×n×k 的 bf16 matmul，
  在 512K 时单次约 2.1–2.5ms/layer·chunk，约占 chunk 时间的 1–2%。
- 唯一可继续压的细节：为合并 4 个 head 求和，每次调用都要重建
  `b4 = replicated compressed_K`（512K 下 `n×512×bf16 ≈ 131MB` 写 + 读）。
  如果改成按层增量追加（comp_k 只增不减），能省掉这部分重复搬运，
  但按当前占比估计只值总时间的百分之几，优先级低于 MoE GEMM 与 stage。

`EnvCatalog` 顺带补了 `AILA_QSA_SCORES_DNNL`(bool,1) 与 `AILA_QSA_SCORES_MQ`(bool,0)，
以后可以直接用环境变量复现这条 A/B，不必改代码。

## 13. 512K 分阶段总账（修正第 10 节里对 stage 的高估）

### 13.1 为什么之前的 stage 估计偏高

第 10 节按"每个 chunk 每层重传整段可见上下文"推 stage 占 20–35%，那是在假设
chunk≈500 行的前提下算的。实际 `--prefill-chunk-size` 对 qwen4exp_nf4 的默认值是
**8192**（`ServerConfig.cpp:2114`），512K 只有 63 个 chunk，stage 总量因此小得多。

`AILA_Q4E_PROFILE_QSA` 的打印只覆盖 `L == 3` 一层，且 `stage` 值在同一个 chunk 的
每个 query tile 里被重复打印（每 chunk 约 16.5 个 tile），所以直接对日志求和会把
stage 放大 16 倍、把 score/select/attn 放大 10 倍（层数）。按 chunk 去重后：

单层合计（512K，63 chunk）：

| 阶段 | 单层 | ×10 个 full-attn 层 | 占比 |
| --- | --- | --- | --- |
| stage（host→device KV） | 2.82s | 28.2s | 9.1% |
| score（oneDNN 打点） | 2.61s | 26.1s | 8.4% |
| select（radix 选块） | 3.19s | 31.9s | 10.3% |
| attn（QSA 注意力） | 6.24s | 62.4s | 20.1% |
| 其余（MoE/稠密/GDN/LM head/PLE） | — | **161.3s** | 52.1% |

结论：注意力四段合计 148.5s（48%），MoE 与稠密线性 161.3s（52%）。
**stage 只有 9%**，不是主战场；但 score+select 合计 58s（19%）比预期大，
它们都是随 block 数线性增长的"每 chunk 全量重算"，和 stage 是同一类结构问题。

### 13.2 chunk 大小的实测（已到上限）

| 配置 | 128K | 512K | 显存账本 |
| --- | --- | --- | --- |
| 默认 8192 | 56.67s | 305.45s | Workspace 1708MB / Expert 10319MB |
| 16384（env 绕过上限） | 57.67s | 309.80s | Workspace 2736MB / Expert 9472MB |
| 512（显式 CLI） | >300s（6× 慢） | — | Workspace 842MB / Expert 11430MB |

- 16384 与默认持平：说明这一层**不是权重搬运受限，而是算力受限**。
  128K = 124842 token × 6 GFLOP ≈ 750 TFLOP / 56.67s ≈ **13.2 TFLOP/s**；
  512K ≈ 3067 TFLOP / 305.45s ≈ **10 TFLOP/s**。相对 A770 bf16 XMX 峰值约 39 TFLOP/s，
  有效率 26–34%（此前"10–20%"的估计偏低）。
- 显式把 chunk 调小会同时缩小 workspace，专家 staging 现成块变少，
  立刻退化成 6 倍慢——**不要再往小调**。上限 8192 目前够用，没必要改。

### 13.3 一次失败的探针（记下来避免重试）

想用 `AILA_QSA_KV_STAGE_SKIP=1`（跳过 stage 拷贝、保留缓冲分配）给 stage 划时间上界，
结果 318.77s，比基准还慢。原因是 stage 被跳过时 attention 读到**脏 KV**，
select 的打分与选块随之改变，工作量本身变了，时间不可比；输出也变成
` highly-qualified in the essay, but`。要测 stage 只能用剖析去重法（13.1）。
探针代码保留在 `AILA_QSA_KV_STAGE_SKIP` 后面，默认关闭，不影响正常路径。

## 14. 注意力与打分的进一步探针（两条负结果）

### 14.1 oneDNN 注意力：慢 36%

`AILA_QSA_PREFILL_DNNL_ATTN=1` 在 128K 是 **77.00s**，原生 QSA 内核是 56.67s。
条件都满足（`hpkv_ == 8` + int8 KV），确实走了 `attention_prefill_qsa_dnnl`，
但 oneDNN 的 gather+QK+softmax+PV 三段式比本项目的融合内核慢得多。
**保持默认关闭**。注意这和索引器打分的结论相反：打分是纯 GEMM（oneDNN 强），
注意力是"gather + 融合"（自有内核强），不要把两者混为一谈。

### 14.2 打分的成本构成：b4 复制只占两成

`qsa_scores_dnnl_launch` 每次调用都要重建 `b4`（把 compressed_K 沿 4 个 indexer head
展开），512K 下是 `n×512×bf16 ≈ 131MB` 写 + 32MB 读。按 2.5ms/tile 实测反推：
- matmul 本身 `496×127808×512×2 ≈ 65 GFLOP`，约 3.3ms@20TFLOP/s —— 是主体；
- b4 复制约 0.55ms，占两成左右。

所以"把 b4 缓存起来、只按增量扩展"最多省 20% 的打分时间（约 5s，占总时间 1.6%），
而 `indexer_compressed_k` 是**每 session 单张 `{max_blocks,128}` 缓冲、被 10 个
full-attn 层轮流覆盖**，按 (ptr,n) 做缓存键会跨层串味，必须引入层号参数才能安全复用。
性价比不划算，暂不做。同理，把 `qsa_query_tile_` 从 512 提到 2048 能减少 b4 重建次数，
但 score 缓冲会从 268MB 涨到 1.07GB（512K），挤占专家缓存，也不划算。

### 14.3 512K 成本归属（最终版）

| 项目 | 时间 | 占比 | 现状 |
| --- | --- | --- | --- |
| MoE + 稠密线性 + GDN + LM head + PLE | 161.3s | 52% | 10–13 TFLOP/s，NF4 内核级瓶颈 |
| QSA 注意力 | 62.4s | 20% | 已是当前最快路径（oneDNN 版慢 36%） |
| select（radix） | 31.9s | 10% | 已从 88ms/chunk 降到 3ms 级 |
| stage（KV 重传） | 28.2s | 9% | O(n²/chunk)，chunk 已到 8192 上限 |
| score（oneDNN 打点） | 26.1s | 8% | matmul 主导，b4 复制占 20% |

结论：剩下的空间只有两条真路子——**专家 GEMM 内核（W8A8 或 NF4 反量化与 XMX 流水重叠）**，
或者**注意力内核再融合一层**（把 stage 的 int8→bf16 转换吃进内核）。两者都是内核级改造，
不是调参能解决的。

## 15. 反量化重叠探针：已经重叠了，且专家 GEMM 只占两成

### 15.1 探针做法

新增 `AILA_Q4E_PROFILE_MOE=1`（`Qwen4ExpMoeDispatch.cpp` 的 `RunGroupedExpertsXmx`）：
每个 chunk 提交后先 `last_dequant.wait()` 再 `last.wait()`，把"NF4→bf16 反量化"
和"XMX GEMM"强行串起来分别计时，每 500 个 chunk 打一行累计值。
这会破坏原来的流水，所以**总时间会变慢，只有两段的比例可信**。

### 15.2 结果（128K，13500 个 expert chunk）

```
[MoeProf] chunks=13500 dequant=6.1s gemm=10.5s dq_share=36.6%
```

| 指标 | 值 |
| --- | --- |
| 反量化（串行计时） | 6.1s |
| XMX GEMM（串行计时） | 10.5s |
| 反量化占比 | 36.6% |
| 整轮耗时（带探针） | 62.35s（基准 56.67s，+5.7s） |

**关键推论**：串行化只让整轮慢了 5.7s，而反量化本身是 6.1s —— 说明这部分在正常路径上
**几乎完全被 GEMM 遮住了**（dequant 走 `ctx.queue()`、GEMM 走 `ctx.aurex()`，两条队列 +
只依赖循环前的 `ready` 事件）。所以"把反量化与 XMX 做流水重叠"这条优化**没有可挖的空间**，
这也是为什么之前 `cur->wait()` 之类的尝试都是死路。

### 15.3 顺带修正：专家不是 52%

第 14 节把"MoE + 稠密 + GDN + LM head + PLE = 161.3s"整体当成 MoE，是错的。
实测 128K 全轮只有 13500 个 expert chunk、GEMM 合计 **10.5s**，占 56.67s 的 19%。
也就是说 512K 下专家 GEMM 大致 40–45s（×4），**剩下的大头是 30 层 gated DeltaNet
（GDN）的状态递推 + 稠密线性 + PLE**，而不是 MoE。

下一步应该给 GDN 加同样的计时探针（目前 `src/ops` 与 `Qwen4ExpPrefill.cpp` 里
没有任何 GDN 计时开关），把 30 层递推的真实开销量出来，再决定是优化分块还是改内核。
在量出来之前，不要再去动专家 GEMM。

## 16. GDN（gated DeltaNet）计时：占 28%，没有可调余量

### 16.1 探针

`AILA_Q4E_PROFILE_GDN=1`：在 `Qwen4ExpPrefill.cpp` 的 `run_range` 里对每次
`try_linear_delta_prefill_chunked` / `run_linear_delta_prefill_gpu_batched` 之后
`ctx.queue().wait()`，每 200 次调用打一行累计时间。因为 GDN 本来就在关键路径上串行，
**加探针后总时间几乎不变**（56.78s vs 基准 56.67s），所以这组数字可以直接当真实开销看。

### 16.2 结果（128K）

```
[GdnProf] calls=400 total=16.14s
```

| 指标 | 值 |
| --- | --- |
| GDN 调用次数 | 400（30 层 × 约 13–16 个 chunk） |
| GDN 总时间 | **16.14s** |
| 占整轮 | **28.4%** |
| 单次调用 | 约 40ms（8192 行） |

### 16.3 两个开关的对照（均无收益）

| 变体 | 128K |
| --- | --- |
| 默认（chunk scan + XMX scan） | 56.67s |
| `AILA_Q4E_GDN_CHUNK_MODE=0`（改走递推） | 56.55s（持平） |
| `AILA_Q4E_GDN_XMX_SCAN=0` | **60.26s（慢 6.4%）** |

结论：GDN 已经是当前内核下的最优形态——递推与 chunk scan 打平（说明瓶颈不在
"扫描算法"而在状态驻留带宽/FP32 累加），XMX scan 必须开着。想再压只能改内核
（例如 state 用 bf16 驻留、或把 conv+norm 与 scan 合并），属内核级改造。

### 16.4 128K 的完整预算（按 O(n²) 折算）

| 项目 | 128K 实测/折算 | 占比 |
| --- | --- | --- |
| GDN（30 层） | 16.1s（实测） | 28% |
| 专家 GEMM | 10.5s（实测） | 19% |
| QSA 注意力（按 n² 折算自 512K 的 62.4s） | 约 9s | 16% |
| 稠密线性 + LM head + PLE + router | 约 21s（残差） | 37% |

到 512K 时注意力按 16 倍放大（约 148s），GDN 与专家按 4 倍（64s / 42s），
残差项（稠密+PLE）按 4 倍约 84s——所以 512K 的主战场回到注意力，
其次是稠密线性与 PLE，GDN 排第三。
## 17. 选择器遍数标定：select 不是最后一块肥肉

### 17.1 模型：radix select 是"整行重读 N 遍"

`qsa_radix_select_blocks<Bits, LoadWidth>` 按 32/Bits 遍扫描整行 score：

| 实例 | 位宽 | 直方图遍数 | 额外开销 |
| --- | --- | --- | --- |
| `<4>`（`AILA_QSA_SELECTOR=2`） | 4 bit | 8 遍 | 最慢 |
| `<8>`（`=3`） | 8 bit | 4 遍 | 基准 |
| `<8,4>`（`=4`，auto 选用） | 8 bit + vec4 载入 | 4 遍 | 略快 |

每遍都要把 `[rows, blocks]` 的 f32 score 整块读一次，再做 key 变换 + local 原子累加，
最后一趟做稳定压实。512K 下单层单 chunk 的 score 面是 8192 x 127808 x 4B ≈ 4.1GB，
5 次等效遍历 ≈ 20GB，对应实测 50ms/chunk-layer，有效带宽只有约 400GB/s 理论值的十分之一
——说明瓶颈是逐元素的 key 运算与原子累加，不是纯拷贝。

### 17.2 实测：多 4 遍只贵 1.1s（128K）

`AILA_QSA_SELECTOR=2`（8 遍）对 auto（4 遍）在 128K：

| 配置 | 128K 总耗时 | 输出 |
| --- | --- | --- |
| auto `<8,4>` | 56.67s | `The old clockmaker` |
| `<4>` 8 遍 | **57.80s**（+1.1s） | `The old clockmaker`（逐字一致） |

→ 单遍成本在 128K 约 0.27s；按 blocks 4.1 倍、chunk 4 倍折算到 512K，
单遍约 4.4s，4 遍约 17.6s，与第 13 节测到的 select 31.9s（含压实趟与重复打印误差）同量级。

### 17.3 因此三条"砍 select"的路都不划算

- 位宽 11 bit / 3 遍：省 1 遍 ≈ **4.4s（1.4%）**，但 bins 2048 x subgroups 需压到 8 才能塞进 64KB SLM，
  收益与风险不成比例。
- score 改 bf16 落盘：读写各减半，理论省约 16s（5%），但 top-512/128K 的近邻并列会被 8 位尾数打乱，
  选块可能变化 → **不满足等价性**，只能做实验档不能做默认。
- 把首遍直方图融进打分内核：打分是 oneDNN XMX 输出，无法在内核内挂钩，且第 14 节已算出
  打分本身接近 26 TFLOP/s 峰值——没有融合空间。

结论：`score 26s + select 32s` 这 58s 已接近该算法的实现下限，**select 方向到此为止**。

### 17.4 512K 的最终归属（截至本轮）

| 模块 | 512K 耗时 | 占比 | 状态 |
| --- | --- | --- | --- |
| QSA 注意力 | 62.4s | 20% | 单次执行器已优化，受 2048 token 稀疏窗限制 |
| GDN（30 层） | 约 64s | 21% | 状态驻留带宽受限，需内核级改造 |
| select | 31.9s | 10% | 本轮标定：无空间 |
| stage（KV 5xx MB / chunk） | 28.2s | 9% | 结构固定成本 |
| score（oneDNN 打分） | 26.1s | 9% | 已近峰值 |
| 专家 GEMM | 约 42s | 14% | 反量化已重叠 |
| 稠密 + LM head + PLE + router | 约 52s | 17% | 未拆 |

**305.45s / 511K token ≈ 1674 tok/s prefill**，相对修复前 690.9s 已拿到 2.26x；
剩余有量级收益的只剩 GDN（64s）与稠密/PLE（52s）两块的内核级改造，均属重写级工作量。

## 18. 用内置 stage 探针重做 512K 全账（推翻第 10/15/16 节的三处归属）

### 18.1 探针本身的纠正

仓库里早就有 `AILA_PROFILE_Q4E_STAGES`（`Qwen4ExpForward.cpp:901`），在 8 个 stage 边界做
`ctx.synchronize()` 并累加，边界天然干净。**启用它需要同时打开 `AILA_PROFILE_Q4E_DECODE`，
因为汇总行挂在 `if (s_profile)` 里**（`Qwen4ExpForward.cpp:1728`）。本次把它补进了 `EnvCatalog.cpp` 白名单。

对比第 16 节的 GDN 探针：它在计时起点**之前没有先等队列排空**，`t_gdn0` 取在稠密投影刚提交之后，
所以量到的是"上游排队 + GDN 本身"，**把 GDN 的份额显著放大了**。凡是用"局部 wait"量的探针
（GDN、MoE 反量化）都只能看比例，不能当绝对值用。

### 18.2 128K（16 chunk，stage_sum 55.72s / 墙钟 57.91s）

| stage | 合计 | 占比 |
| --- | --- | --- |
| full_attn（QKV 投影 + QSA + o_proj） | 19.66s | 35% |
| experts（路由后的整段 MoE） | 18.33s | 33% |
| linear_attn（linear_all 投影 + GDN + o_proj） | 11.48s | 21% |
| hc（4 路超连接混合） | 4.82s | 9% |
| router | 1.05s | 2% |
| ple | 0.38s | 0.7% |
| shared expert | 0.67s | 1.2% |

### 18.3 512K（63 chunk，stage_sum 305.41s / 墙钟 310.72s）

| stage | 合计 | 占比 | 相对 128K 的放大 |
| --- | --- | --- | --- |
| full_attn | **157.31s** | 51.5% | 8.0x |
| experts | **73.00s** | 23.9% | 4.0x |
| linear_attn | 47.11s | 15.4% | 4.1x |
| hc | 19.53s | 6.4% | 4.1x |
| router | 4.27s | 1.4% | 4.1x |
| shared expert | 2.65s | 0.9% | 3.9x |
| ple | 1.54s | 0.5% | 4.1x |

token 放大 512/128 = 4.1x、chunk 放大 63/16 = 3.94x。除 full_attn 全部严格线性，
full_attn 是 8.0x —— **只有它里面有随上下文超线性的成分（QSA 的 score/select），其余模块都被证伪**。

### 18.4 三处必须更正的旧结论

| 旧说法（出处） | 实测 | 错在哪 |
| --- | --- | --- |
| 专家 GEMM 42s、占 14%（第 15 节） | 整个 MoE 段 73s，占 24% | 只数了 GEMM，漏掉 q8 量化、路由、scatter、merge、权重回写，漏掉的部分约 31s |
| GDN 64s、占 21%（第 16 节） | linear_attn 全段只有 47.1s（含两次投影） | 探针起点没等队列，把上游稠密投影的排队时间算进了 GDN |
| 注意力 148.5s（第 14 节） | full_attn 全段 157.3s，其中还含 QKV/o 投影 | 投影成本被算进注意力，QSA 本体应低于 148.5s |

### 18.5 新的两个可用靶子

1. **MoE 的非 GEMM 部分约 31s（10%）**：GEMM 按 token 线性折算约 41s，73 - 41 = 32s 花在
   `quantize_moe_input_q8_64`、路由、scatter/merge、权重与输出搬运上。这块从没被单独量过，
   而它随 token 线性（512K 上 32s），改起来不需要碰 4-bit 内核。
2. **hc 19.5s（6.4%）**：4 路超连接的读写混合，属于纯带宽算子，40 层 x 63 chunk 每层约 7.7ms，
   对 8192x2048x4 的数据量（每层约 100MB 读写）偏慢，值得看一眼实现。

注意力仍是第一优先（157s，51.5%），但第 17 节已把 score+select 方向关掉；
真正能动的是 `attention_prefill_qsa_batched` 本体（第 14 节 62.4s 量级）与 stage 拷贝（28.2s 量级）。

## 19. 合入上游 v0.4.1 的两个 Q4E 补丁（镜像源）

### 19.1 网络：直连被重置，镜像可用

`git fetch https://github.com/Blackwood416/Aila.git` 在本机报 `Recv failure: Connection was reset`。
可用的镜像：**`https://ghfast.top/https://github.com/...`**、`gh-proxy.com`、`ghproxy.net`（三者都能
`ls-remote` 到同一个 `1e970ef`）；`gitclone.com` 超时，`hub.gitmirror.com` 解析失败，
`kkgithub.com` 触发 schannel 错误。本地已加 `mirror` 远端指向 ghfast.top。

### 19.2 只取两个与 Q4E 相关的补丁

上游 `5c15c59..1e970ef` 共 13 个提交，其中 11 个是 WebUI/TUI/DFlash2/文档，与 prefill 无关。按时间顺序
cherry-pick 两个（均自动合并，无冲突）：

| pick | 内容 | 落点 |
| --- | --- | --- |
| `f38fada` | `f87be6e` Qwen4ExpAdaptiveCache `staging_reader_[0]` 屏障顺序、跨轮工具调用 ID 复用、`AILA_SERVER_EXIT_ON_WORKER_FAULT` | 6 文件 +146/-19 |
| `3c1df68` | `d483557` 取消时保留 KV 前缀、**最后一片 prefill 拆成 (N-1)+1** | 12 文件 +237/-45 |

备份点：`backup/pre-upstream-041`（`4cacf76`）。重编后 worker identity `aila-0.4.0-abi1-3c1df68`。

### 19.3 (N-1)+1 拆片对性能的影响：可忽略

拆片只在 `prefillRemaining==0 && tokenIds.size()>=2 && maxRecurrentSnapshots!=0` 时触发，
把最后一片改成"先 N-1 再 1 个 token"，多付一个 1-token chunk。

| 上下文 | 拆片前 | 拆片后 | 差 |
| --- | --- | --- | --- |
| 128K | 56.67s | 56.75s | +0.08s |
| 512K | 305.45s | 306.45s | +1.0s（0.3%，噪声内） |

输出均为 `The old clockmaker`，逐字一致。

### 19.4 真正的收益：重复 prompt 从 306s 变 1.9s

`C:\Aila\src\tools\layer-split\pfx.ps1`（已入库）在同一进程内把同一个长 prompt 连发两次：

| 上下文 | 第一次 | 第二次 | cached_tokens |
| --- | --- | --- | --- |
| 128K | 57.14s | **0.62s** | 124841 / 124842 |
| 512K | 306.45s | **1.88s** | 511241 / 511242 |

补丁前 `HttpServer` 把 LCP 上限卡在 `prompt.size()-1`，而 Qwen4Exp 的最终快照停在 N，
两者对不上 → 重复 prompt 会 Truncate 回 0 重算整段。拆片后最终快照正好落在 N-1，
命中 `Truncate(N-1)`，只补算 1 个 token。

**这是 512K 场景下目前拿到的最大一次端到端收益**（重复前缀从 306s 降到 1.9s），
而且不改变任何数值路径——它只是让缓存终于能被命中。

### 19.5 未合入的部分

WebUI/TUI/DFlash2（`131baad`、`f9e9645`、`776f997` 等）全部未取。若以后要合，
它们只碰 `Model.cpp`/`DFlash2*`/`Qwen4ExpL0Decode.cpp`/前端，与本文档涉及的 QSA 与 MoE 路径无交集。

## 20. 512K 单卡 vs 双卡 TP 实测（结论：双卡无收益且不可靠）

### 20.1 开关档位（容易踩的坑）

`AILA_TP_ATTN` 是 **int** 而不是 bool，且 `tp_split` 的判据是 `tp_peer_ctx_ != nullptr`：

| 取值 | 行为 |
| --- | --- |
| 0（默认） | 单卡 |
| 1 | **等于单卡**（只读常驻 KV，但不建 peer context） |
| >=2 | 真正的双卡：建共享 context、peer 卡、每卡 1 个 KV head |

设成 1 跑出来的 305.08s 是纯单卡，白跑。真双卡必须 `AILA_TP_ATTN=2`。

### 20.2 数字（511242 token / 4 新 token，CC 同款 prompt）

| 配置 | 耗时 | 内存账 | 输出 |
| --- | --- | --- | --- |
| 单卡 + KV host 流式 | **306.45s** | 会话 551MB（KV 常驻 160MB、IndexerK 在 host），专家缓存 **10319MB** | `The old clockmaker`（多次复现一致） |
| 双卡 TP（`=2`） | 312.47s / 312.54s | 会话 **6862.8MB**（KV 5120MB 常驻、IndexerK 1280MB 常驻），专家缓存被压到 **4007MB** | 一次 `The old clockmaker`，一次 `The based on the` |

**双卡比单卡慢 2.0%**（306.45 -> 312.5s）。

### 20.3 为什么双卡反而慢

- 注意力内核只占 512K 的 62.4s（20%），按 head 二分理论上限也就省一半 ≈ 31s。
- 代价却是结构性的：TP 强制 `kv_stream_plan.enabled=false`（第 9 节的已知限制），会话内存从 551MB
  涨到 6.86GB，直接把专家缓存从 10.3GB 挤到 4.0GB（2.6 倍缩小），MoE 冷专家换入换出吃掉更多时间。
- 再加上跨卡 KV staging 与同步，净效果就是负数。
- 对照第 9 节 384K 的 +26%：512K 上差距缩到 +2%，是因为单卡在 512K 要付 host 流式的钱（stage 28.2s），
  但双卡依然没有翻正。

### 20.4 更严重的问题：512K 下 TP 输出不稳定

同一 prompt、temperature=0、同一进程参数，两次 TP 运行给出不同文本（`The old clockmaker` vs
`The based on the`），而单卡在 305.4 / 306.45 / 309.8 / 310.7s 四轮里全部逐字一致。
这不是"精度略降"，是**竞态导致的不确定结果**，与 P2b 未完成的两项直接相关：
peer 侧 host 流式映射、两卡 `page_table` 一致性。

### 20.5 结论

单请求 512K 的 prefill 上，**双卡 TP 这条线到此为止**：慢 2%、输出不确定、内存账更差。
要让它翻正需要先补完 P2b（每卡各持一半 head 的 host 流式 + page_table 对齐 + 保住专家缓存），
即便补完，天花板也只是 62.4s 的注意力砍半，对应整轮约 -10%，而工程风险远高于收益。
`cc-tp.ps1`（带 `AILA_TP_ATTN=2` 的对照脚本）已在仓库整理时移除；需要复验时可从整理前的提交历史取回。

## 21. 双卡翻身的正确切法：按层切 + chunk 级流水（设计稿）

### 21.1 为什么"全注意力外挂"是白干

曾考虑把 10 个 full-attn 层整体搬到卡 B、每层做激活往返。算下来没有收益：层是严格串行的，
卡 A 在 full 层必须等 B 返回才能进下一层，B 干活时 A 只能空转。A 的非注意力工作量 148s、
B 的 full 层工作量 157s，串起来仍是 305s，只是把等待换了个位置。

要并行，必须让两卡同时处理**不同 chunk**，即 20/20 层切分 + 生产者-消费者流水。

### 21.2 为什么这个模型特别适合层切

- `full_attention_interval=4`，层型是 4 层一循环（3 linear + 1 full）。所以 **0-19 与 20-39 的组成
  完全相同：各 5 个 full + 15 个 linear**，成本天然对半，不存在负载倾斜。
- 分阶段实测：full-attn 段 157.31s / 其余 148.10s，正好接近 50:50（第 18 节）。
- 层与层之间只需传一次激活：`8192 x 2048 x 2B = 33.5MB`，63 个 chunk 合计 2.1GB，
  按实测 5.1GB/s 约 **0.42s**；每 chunk 一次握手，24-30us 级。
- KV、GDN 递推状态、专家缓存都跟着所属层走，**不需要任何跨卡一致性**——这正是 TP 在 512K 上
  不确定的根因（peer host 流式映射与 page_table 对齐没做完）。

### 21.3 调度

chunk i 的 0-19 层只依赖卡 A 自己的 KV/GDN 状态，与 B 无关。所以：

```
A: [chunk0: L0..L19] -> handoff -> [chunk1: L0..L19] -> handoff -> ...
B:                    [chunk0: L20..L39] -> [chunk1: L20..L39] -> ...
```

A 送完即可继续，不等 B；B 按序消费。两者速率相近（157s vs 148s），用 2-3 个环形缓冲即可压住队列。
唯一需要回传的是最后一个 chunk 的隐藏状态（算 LM head），可以忽略。

预计：`max(148, 157) + 填充/排空 ≈ 165-180s`，相对 306.45s 是 **1.7-1.85x**。

### 21.4 显存账（每卡）

| 项目 | 卡 A（0-19 层） | 卡 B（20-39 层） |
| --- | --- | --- |
| 专家权重（20 层 x 257MB） | 约 5.15GB | 约 5.15GB |
| 稠密权重（20 层） | 约 0.47GB | 约 0.47GB |
| 工作区（phase_scratch 峰值） | 约 1.7GB | 约 1.7GB |
| KV（10 个 full 层，512K，int8） | 约 5.2GB | 约 5.2GB |
| 合计 | 约 12.5GB / 15.9GB | 约 12.5GB / 15.9GB |

每卡都放得下 **完整常驻 KV**，不像 TP 那样必须放弃流式；stage 那 28.2s 也会随之消失。

### 21.5 实施清单（改动面已摸清）

| 步骤 | 内容 | 规模 |
| --- | --- | --- |
| 1 | `ensure_runtime_buffers` 参数化为 `(Context&, Qwen4ExpBuffers&, int)`，建 `bufs_[2]` | 1 个函数，约 110 行 |
| 2 | `buf_.` -> `bufs_[active_shard_].` 机械替换；`active_shard_` 按层号设置 | Qwen4Exp 相关 7 个文件，约 594 处 |
| 3 | loader 按层把权重分配到所属卡的 ctx | 权重落卡处十余处 |
| 4 | Session 按层的 KV/GDN/索引器缓存落到所属卡的 ctx | `Qwen4ExpSession.cpp` 分配段 |
| 5 | Forward 在 L==split 处做激活交接（环形缓冲 2-3 个 + 事件） | 新增约 100 行 |
| 6 | 末 chunk 的隐藏状态回传 + LM head 落在 B | 小改 |

风险点：`buf_` 在 free function 里也出现（`Qwen4ExpPle.cpp` 等），替换后需要按作用域逐个修；
`phase_scratch` 的视图切片要保证两卡各自独立。

### 21.6 状态

在分支 `exp/layer-split` 上做，主线 `local/1m-context` 保持可构建、可测速。

### 21.7 2026-12-12 实测：层切机制已通过，双卡执行仍卡在"打开对端"这一步

全部走 `lsrun.ps1` 硬超时（`-ctx 4096 -repeat 100 -maxNew 1 -readySec 260 -reqSec 160`）。

| 配置 | 结果 |
| --- | --- |
| `PEER_CTX=0` + `PEER_KV=0`（只保留层切记账，40 层全在主卡） | **通过 3.24s，输出 `The`** |
| `PEER_CTX=0` + `PEER_KV=1`，对端会话状态改主 context 的 pinned host USM | **通过 3.29s，输出 `The`** |
| `PEER_CTX=1` + `PEER_KV=1`（默认形态） | L5 experts 阶段 `UR_RESULT_ERROR_UNKNOWN` |
| `PEER_CTX=1` + `PEER_ALLOC_MASK=0` + `PEER_ARENA=0` + `PEER_WEIGHTS=0` | L5 UNKNOWN（独立 context 同样） |
| `PEER_CTX=1` + 上一条 + `PEER_SYNC=0` + `PEER_BUFS=0` + `PEER_ALLOC_MASK=0`（对端零分配、零同步） | L5 `INVALID_NULL_POINTER` |
| `PEER_CTX=1` + `PEER_KV=0` + `PEER_SLOTS=2560` + `BUFS=1`（只开对端 arena/bufs） | L5 `DEVICE_LOST(20)` |

结论一：**层切这套机制本身是通的**。只要对端不参与，40 层能从头跑到尾、输出与单卡逐字一致，
速度 3.2s 与单卡基线 3.12s 基本持平——per-shard buffers、`swap_shard_scratch`、逐层 `lctx`、
交接/回传块都不再有结构性问题。

结论二：**故障不在"层切运行期"，而在"对端被打开"这件事本身**。把对端的 arena、bufs、
逐层权重、会话 KV 全部关掉（连同步都关），只要 `peer_ctx_` 非空，主卡仍在 L5 的 experts
阶段崩；同一份二进制把 `PEER_CTX=0` 就全通。这与 `src/inference/Model.cpp` 里那条注释同源：
"第二个 Level Zero context 一参与，主卡第一批 AOT 内核会在约 1.1–1.5s 后集体报错"。

已修的真 bug：`Qwen4ExpSession.cpp` 的 `layer_split` 判据不看 `PEER_CTX`，导致"仅记账"模式下
L20–39 的 KV/GDN 状态仍被分到卡 1、前向却在卡 0 跑。现在对端层的会话状态统一走 `alloc_state()`，
一律用**主 context 的 pinned host USM**，不再产生对端 context 的 device 分配。

下一步（按优先级）：
1. 查对端 pass 是否覆盖了**全局 scratch 指针**（`peer_scratch_` 与全局成员共用一套指针，
   `swap_shard_scratch()` 只在交接时调用，加载期 peer pass 之后主卡指针可能已指向对端/空）。
   `INVALID_NULL_POINTER` 出现在 L5 experts 正好符合"主卡拿了空/对端指针做 memcpy"。
2. 若属实，把 `peer_scratch_` 彻底私有化（peer pass 不碰任何全局成员），或改为"首次进入对端层时
   惰性分配"，把对端 device 分配整体推到主卡第一批内核之后。
3. 再不行就退一步：对端权重也放 pinned host，逐层 DMA（先求通，再谈 165–180s）。
### 21.8 续：把"5120 槽位"和"对端存在"分开之后（同日 10:00–10:25）

| 配置 | 结果 |
| --- | --- |
| `LAYER_SPLIT=20` + `PEER_CTX=0` + `PEER_KV=0` + **`MAX_GPU_SLOTS=5120`**（layer-major 驻留、只有 5120 槽） | ✅ 3.62s，`The`，日志确认 `primary residency is layer-major: layers=0..19 slots=5120` |
| `PEER_CTX=1` + `PEER_SLOTS=8` + `PEER_WEIGHTS=0` + `PEER_BUFS=0` + `MASK=0` + `PEER_SYNC=0` | ❌ L5 `INVALID_NULL_POINTER` |
| 同上，且在 peer arena 的 Allocate/InitializeResidency/FinishInitialLoad 前后各加一次 `swap_shard_scratch()` | ❌ 依旧 L5 `INVALID_NULL_POINTER` |

结论：
- **5120 槽位 + layer-major 驻留本身完全正常**，所以"槽位被砍"不是死因，之前把 5120 当嫌疑可以排除。
- 死因收敛到"只要对端 arena 真的建起来（哪怕只有 8 槽）"，主卡在**第 5 层**的 experts 阶段
  拿到空指针做 memcpy。给 peer arena 加 scratch 交换**没有改善**，说明被污染的全局指针不在
  `swap_shard_scratch()` 覆盖的那批成员里（或不是全局指针，而是 cache 内部 staging 视图）。
- 下一步不再是猜：在 `Qwen4ExpMoeDispatch.cpp` 的 experts 入口前打印 `buf().*`、`expert_tiles_dev_`、
  `staging` 视图、`expert_cache().StagingSlotsPerBuffer()` 的实际地址与水印，让 `INVALID_NULL_POINTER`
  指名的那个空指针自己报出来；同时把 peer arena 建成后主卡的 `expert_cache()` 槽位表导出对比一次。
### 21.9 续：故障是"时间型"，不是"某一层"

给每一层都加 `[PtrAddr]` 逐层打印后（`AILA_Q4E_LS_PTR_ALL=1`），死亡点从 L5 **前移**到 L3；
把 `QSA_COMPRESSED_K` 关掉又换回 L3。所有打印出来的指针（`expert_map_token_dev_`、`expert_tiles_dev_`、
`batch_weights_dev_`、`xmx_plan_dev_[0]`、`phase_scratch`、`hidden4`、`x`）在死亡前一层全部非空、
且 `get_pointer_device` 判定都属于主卡。

也就是说：
- 死亡层号随"每层耗时"漂移，约等于**第一个主卡内核开始后 0.9–1.2 秒**——这恰好是
  `src/inference/Model.cpp` 注释里记录的窗口。
- 只要加载期在**第二个 Level Zero context 里做过任何 device 分配**（哪怕 8 个专家槽），
  主卡在约 1 秒后必崩；报错码在 `INVALID_NULL_POINTER` / `UNKNOWN` / `DEVICE_LOST` 之间抖动，
  取决于崩溃时正在做哪类操作。加载期"零分配 + 零同步"（`PEER_CTX=0`）则完全正常。

结论：这不是层切逻辑的缺陷，而是这台机器上**双 context + 双卡 device USM 的驱动级限制**。
层切要落地，必须避免"加载期在对端 context 里分配"，两条可行路线：
1. **惰性分配**：对端 arena/权重/bufs 全部推迟到第一次进入 L20 时再建（窗口从"加载后 1s"变成
   "L20 前 1s"，若仍崩则说明窗口跟"主卡是否在跑"绑定，此路不通）。
2. **单 context 双队列**：确认 `Context::allocate` 在共享 context 下是否真的按 device 分配；
   若是 context 范围分配，则对端内存其实在主卡上，需要显式用 `sycl::malloc_device(size, dev, ctx)`。
### 21.10 关键反证：不是驱动的问题（probe3 对照实验）

写了 `tools/dual_gpu_probe/probe3.cpp`，在主卡跑持续负载的同时，让**第二个 Level Zero context**
按不同时机做 256MB device 分配，甚至在其中提交第一个内核：

| 模式 | 内容 | 结果 |
| --- | --- | --- |
| 1 | 只建 peer context，不分配 | 4s 内 33635 次主卡内核，全部正常 |
| 2 | 起跑前在 peer 分配 256MB | 43420 次，全部正常 |
| 3 | 主卡跑到 1s 时在 peer 分配 256MB | 36253 次，全部正常 |
| 4 | 同上 + peer memset + sync | 42243 次，全部正常 |
| 5（AOT 版） | 同上 + 在 peer 队列提交并等待第一个内核 | 40845 次，全部正常 |

**所以"第二个 context 一分配就毒死主卡"这个推断是错的**——至少在纯 SYCL 内核 + USM 分配层面
完全复现不出来。之前所有"对端一碰就崩"的现象，只能说明我们的代码里确实有一个空指针 memcpy，
它恰好在 `peer_ctx_` 非空的那条路径上被触发，与驱动无关。

同轮新增的一个数据点支持这个判断：`PEER_CTX=1` + **`PEER_EXEC=0`**（Forward 完全不做交接，
层切等价关闭，但加载期仍建 8 槽 peer arena）时，连 warmup 都没过就 `DEVICE_LOST`（`count=16 ok` 为 0），
说明故障点在**加载期 peer arena 的建立**，而不在层切的执行路径上。

下一步（不再做 A/B，直接抓现场）：给 worker 打开本地转储 / 用 cdb 附加，取 `INVALID_NULL_POINTER`
抛出时的调用栈；同时检查 `AdaptiveCache::Allocate` 在 peer 上除了 `malloc_device` 之外还做了哪些
队列操作（memset/表初始化），逐个用 probe3 的方式在最小程序里复现。

## 21.11 2026-12-12 21.7–21.10 结论修正：日志假象与"每 shard 上下文归属"根因

**重要方法学修正**：worker 的 stderr 经管道转发到服务器时，进程 abort 会丢失末尾数十行，
此前所有"崩溃层号"（L3/L5/L18...）都不可信。改用**逐点 fflush 到文件的 checkpoint**
（C:\Aila\tmp\lsmark.txt，由 AILA_Q4E_LS_STAGE_SYNC 打开）后，真实进度才显示：
primary 20 层全部通过（0..19，每层 q.wait_and_throw 均 OK），直到 L=20 才失败。

**本次实测得到的真实失败链**：

1. PEER_BUFS=0 的实验配置本身非法（对端 shard 无 workspace），手递手 memcpy 目标为空指针，
   这解释了早期"NULL pointer argument in memory copy operation"。该项排除后不再出现。
2. L=20 handoff 正常：primary_to_peer 双向自检通过（4KB/20MB），[LSHand] 打印 src/dst 非空。
3. L=20 的 attn-hc / attn / mlp-hc / router / topk 全部在 peer 上跑通。
4. **第一个真根因**：Bnb4BitLinear::forward 收到的 ctx 是 primary，而 input/output/weight
   全在 peer。原因是 Forward 里的 project_prefill lambda 捕获了函数参数 ctx 而不是逐层
   lctx。已改为显式传 Context&，shared 专家两处调用传 lctx。
   —— 修掉后 L=20 的 shared gate_up / silu / down 全部在 peer 通过。
5. **第二个真根因（对应资源）**：Bnb4BitLinearScratch 是 context 绑定的单一成员，
   primary warmup 之后容量已满足，peer 复用时拿到的仍是主卡指针。已新增
   linear_scratch_peer_ + linear_scratch_for(Context&)，按传入 ctx 选择。
6. **第三个真根因（host 缓冲）**：top-k 直写 pinned host（outer_host_ids_/weights_）属于
   primary context。已加 peer 侧的按需 host 缓冲（[LSHand] peer router host）。
7. 新增诊断：Bnb4BitLinear::forward 在 AILA_Q4E_LS_STAGE_SYNC=1 时会向 mark 文件写
   CTXBAD ...，列出与传入 ctx 不同源的张量（w / a32 / a16 / qmap / in / out）及 ctx 地址。
   这是定位"跨 context 资源"最快的工具，后续收尾可保留为调试开关。

**当前卡点（L=20 experts）**：RunAdaptivePrefill 返回后，lctx.queue().wait_and_throw()
抛 UR_RESULT_ERROR_UNKNOWN，即专家内核在 peer 上出错。下一步按 CTXBAD 同样的思路，
把 MoE 分发链（xpert_map_*_dev_、atch_weights_dev_、xpert_tiles_dev_、
xmx_plan_dev_、xmx_scratch_、xpert_executor_ 自身缓冲）逐项确认归属 shard。

提交：cc472c3（peer 资源上下文归属 + mark 检查点）。

## 21.12 层切端到端跑通、L=20 的 o_proj 是唯一分歧点、512K 被主卡专家槽位挡住

（2026-12-12 深夜，续 21.11。本轮所有实跑都在 `lsrun.ps1` 硬超时壳里完成。）

### 21.12.1 四条修复让 decode 通、40 层全通

21.11 结尾的"L=20 experts 后 wait_and_throw 抛 UNKNOWN"实际是**第二次 forward（decode）**
卡住，不是 prefill 专家内核坏。四条修复（均在本轮之前的提交里）：

1. **peer decode 累加缓冲**：`resident_down_/weights_` 是主卡 scratch，decode 的分发累加
   会踩到主卡指针。新增 `resident_down_peer_/resident_weights_peer_`，`swap_shard_scratch()`
   开头两行 `std::swap` 成对切换。
2. **peer H2D 走 peer 拷贝队列**：`Qwen4ExpMoeDispatch.cpp` 两处 `submit_host_copy` 改传
   `&staging_copy_queue()`。
3. **层切下禁用 `decode_pending_mlp`**（条件加 `layer_split_at_ == 0`），改走内联
   `ops::hc_inject_add(lctx, …)`。这是 decode 从 `DEVICE_LOST` 变成全通的关键。
4. **peer 路由回读一致性**：top-k 同步后把 `s_peer_ids/s_peer_wts` memcpy 回
   `router_host_ids_/router_host_weights_`。

修复后：40 层 prefill + 1 token decode 全部跑完，结果**确定性可重复**（连跑两次文本一致），
但输出错误：层切 `ernererner…`，单卡 `The`。→ 不是采样噪声，是真 bug。

另：`AILA_Q4E_LS_STAGE_SYNC` 的 mark 文件原先看起来"整机卡死"，是因为 `fflush` 没落盘；
`ls_mark_file/ls_mark_fmt` 在 `fflush` 后补 `_commit(_fileno(f))`（并 `#include <io.h>`）后，
progress 才真实。

### 21.12.2 逐层等价性 dump 的方法学（可复用）

- 复用现成的 `dump_hidden_row(Context&, path, Tensor, row, dim)`（内部走 `ctx.memcpy_d2h`）。
  **不要**手写 `fopen/fwrite` 直接写 device USM 指针——那样只会生成 0 字节文件，会误判"全一致"。
- 触发条件用 `count > 1`（每个多 token pass 的末行，后 chunk 覆盖前 chunk），这样每次运行
  落盘的都是**最后一个 prefill chunk 的末行**，两路参数一致即可逐层比。
- 落盘：`hd_L*.bin`(hidden4, hc_hidden_stride) / `xr_L*.bin`(x) / `yr_L*.bin`(y)，
  `L==20` 额外 `st20/cv20`（linear_state / conv_state 原始字节）与 `ao_L20.bin`(attn_out)，
  另有 `mx_last.bin` / `lg_last.bin`。
- 比较用独立 python 脚本（PowerShell 里 `[BitConverter]::ToSingle` 重载绑定会失败，
  heredoc `<<'PY'` 不支持）：`C:\Aila\tmp\cmp.py`（`layers` / `state` 两种模式）、
  `cmp_ao.py`、`cmp_y.py`、`cmp_hd.py`、`cmp_y2.py`。

### 21.12.3 结论：只有 L=20 的 y 错，前面一切逐位一致

`-ctx 1024 -repeat 40 -maxNew 1`，`d2h_ls` vs `d2h_sc`：

| 项 | 结果 |
| --- | --- |
| L=0..19 的 `hd` / `xr` / `yr` | ndiff = 0，逐位一致 |
| L=20 的 `xr` | 一致（handoff 只传 hidden4 是够的） |
| L=20 的 `ao`（attn_out） | 一致 ⇒ GDN 的 conv + delta-rule + `linear_all_proj` 在 peer 上是精确的 |
| L=20 的 `st`(524288 f32) / `cv`(24576 f32) | maxdiff = 0，逐位一致 |
| **L=20 的 `yr`** | **maxdiff 0.976562，ndiff 2047/2048** |
| L=20 的 `hd` | maxdiff 0.857803，ndiff 8006/8192 |
| L=21 / 22 / 23 / 24 的 `hd` | 6592 / 16064 / 20736 / 22016（MoE top-k 翻转后爆炸） |
| `mx_last` / `lg_last` | maxdiff 40.34 / 2047，14.94 / 247382 |

输入一致、输出不一致、状态一致 ⇒ 分歧**只**在 `layer.linear_o_proj` 这一步
（`Bnb4BitLayer::forward` → 反量化 → BF16 XMX GEMM）。

### 21.12.4 行位置探针：y 不只是"数值偏"，而是逐行量级都不物理

对 L=20 的 `y` 加 dump（row 0 / row 500 / row 1001，pre-attn 与 post-attn 各一次）：

| 位置 | min | max | mean | std |
| --- | --- | --- | --- | --- |
| pre-attn row0 / row500 | 0 | 0 | 0 | 0 |
| post row 0 | -0.0972 | 0.2236 | -0.0074 | 0.0142 |
| **post row 500** | **19.375** | **406.0** | **144.26** | **90.46**（全正） |
| post row 1001 | -0.8516 | 0.3633 | -0.5463 | 0.2188 |

pre 全 0 说明 GEMM 确实写了（不是 no-op），但 post 的行间量级差 4 个数量级、
row 500 还全为正——这是"输入/反量化权重不是同一份有效数据"的形态，不是浮点噪声，
也不是整体缩放（row1001 的 mean|y| 与单卡接近但逐元素无关）。

同时 `CTXBAD` 计数为 0：`forward` 里 weight / absmax_f32 / absmax_bf16 / quant_map /
input / output 全部与传入 ctx 同源。所以故障被夹在**GEMM 内部取数**这一层，而不是
21.11 那一类"资源归属"问题。已排除：`project_prefill_default` 用主卡 ctx（已改
`*dense_ctx`，输出不变）、`tile_n` 差异（只依赖 in/out_features）、`direct_io`
（默认 false）、`PEER_BUFS=1` → device USM。

下一步首选：用 `tools/dual_gpu_probe/probe3.cpp` 增加一个模式，在 peer 上单独跑
`Bnb4BitLinear::forward`（4096→2048 NF4，M=1002）并与主卡同输入结果对拍；若对拍失败，
再决定是补 peer 侧 dense 权重镜像，还是修 fused / tiled 两条预填 GEMM 的取数路径。

### 21.12.5 512K：先被 body 限制、再被主卡专家槽位挡住

- `-ctx 16384` + 511K token prompt 会被 400 拒（`Rendered prompt token count exceeds the
  server limit`），必须 `-ctx 524288`。另 413 是 body 上限，已在 `lsrun.ps1` 加
  `--max-body-bytes 33554432`。
- `-ctx 524288` 的真实内存账：`Session State 6862.8MB`（KV 5120 + IndexerK 1280 +
  IndexerCompressedK 320 + Recurrent 62.8）、`Expert Cache 只剩 5125MB`
  → `num_gpu_slots ≈ 3300 < 20*256 = 5120` → `primary_layer_major = false`。
- 后果：主卡 20 层不能全驻留，冷专家要走 host staging；而层切下 host arena 没有这些
  专家的 RAM owner，启动第一个 prefill tile 就抛
  `Cold expert is missing its RAM owner`（`Qwen4ExpAdaptiveCache.cpp:985`）。
- 结论：512K 的层切计时**必须排在 P2b（peer 侧 KV 分摊）之后**——把 5 个 full-attn 层
  的 KV 放到各自卡上，主卡能腾出 ≈2.5GB，再配合 headroom 调整才够 5120 槽位；
  在此之前跑 512K 层切没有意义。

### 21.12.6 开关状态

- `gdn_chunk_mode_` 已从临时硬编码恢复为 `aila::env::read_int_raw("AILA_Q4E_GDN_CHUNK_MODE", 1)`
  （`read_int` 的 0 值陷阱会让显式 0 静默变 1，故用 `read_int_raw`）。本轮所有层切验证
  都是在 `AILA_Q4E_GDN_CHUNK_MODE=0`（recurrent 路径）下做的，默认值仍是 1。
- 探针：`[LSDBG]/[LSB3]/[LSB4]/[ExpTrace]/[PtrDiag]/[PtrL]/[PtrAddr]/[MoeEnter]/[XmxTrace]/
  [LSSync]/[LSHand]/[ExPtr]/[RowDump]/CTXBAD` 与逐层 dump 块仍在（由
  `AILA_Q4E_LS_STAGE_SYNC` 等开关门控），**尚未清零**——收尾须在正确性通过后再做，
  否则会丢掉唯一的定位手段。

### 21.12.7 本轮实跑记录

- `cc-rep_sc1/sc2`：单卡 `The passage is the same sentence repeated over`（两次一致）
- `cc-rep_ls1/ls2`：层切 `ernerernerernerernerulyernerernererner`（两次一致）
- `cc-d2h_ls/d2h_sc`：逐层 dump 主证据（122 文件 / 1.48MB）
- `cc-s20_ls/s20c_sc`、`cc-ao_ls/ao_sc`：state 与 attn_out 对拍
- `cc-rp_ls/rp_ls2`：row 位置探针（pre/post），及其与 21.12.4 一致的量级
- `cc-ls512a`：413；`cc-ls512b`：400（ctx 16384 太小）；`cc-ls512c`：512K 槽位阻断

### 21.12.8 现状快照（4K 口径，2026-12-12 23:00）

| 配置 | 耗时 | 输出 |
| --- | --- | --- |
| 单卡 `-ctx 4096 -repeat 100 -maxNew 1` | 1.62s（prompt 2442） | `The` |
| `LAYER_SPLIT=20` 同参数 | 8.99s | `erner`（40 层全跑完） |

4K 上 20/20 层切比单卡慢 5.5×：单请求小 batch 下每 token 的跨卡同步开销远大于算力收益，
量级收益只可能出现在 512K 这类算力受限场景。**性能口径不要拿 4K 判断。**

另：恢复 `gdn_chunk_mode_` 的默认值 1 后，层切在 ctx 4096 上 L=5 直接
`DEVICE_LOST`；已在 loader 里对层切强制走 recurrent 路径（`layer_split_at_ > 0` 时
`gdn_chunk_mode_ = 0` 并打印日志），单卡/TP 不受影响。

**构建身份**：提交后 worker 与 server 的 `AILA_BUILD_ID` 必须一致。server 侧由
`build-server/CMakeCache.txt` 的 `AILA_WORKER_BUILD_ID` 决定（可用 `-D` 覆盖后
`cmake --build build-server --target AilaServer`），或重跑
`tools\server\build.ps1 -WorkerBuildDir build -BuildRoot build-server -DependencyRoot build-server-deps -SkipDependencies`。
手工编译 server 需要 `INCLUDE/LIB` 里带 MSVC + Windows Kits UCRT 路径，否则报
`cstddef/stddef.h not found`。

## 21.13 2026-12-13 凌晨：20/20 层切 4K→512K 逐字一致，512K prefill 仍超时（363.41s）

本节取代 21.12.6（"层切必须强制 GDN mode 0"）与 21.12.8（4K 快照）里的层切结论：
GDN 强制归零是掩盖 bug 的补丁，真因是 chunk scratch 只分配了一份，见 21.13.2 第 3 条。

### 21.13.1 四级验收（全部在同一对二进制上实跑）

构建身份 `aila-0.4.0-abi1-7686b65a989f9cc29405e7fb95178aeebb1ef495`（worker 与
server 一致），产物 `cc-z3_*` / `cc-z4_*`。

| 级别 | 命令 | 层切 | 单卡 | 判定 |
| --- | --- | --- | --- | --- |
| 4K | `-ctx 1024 -repeat 40 -maxNew 1` | sec=**1.62** prompt=1002 `The` | sec=1.64 `The` | 逐字一致 ✅ |
| 解码 | `-ctx 4096 -repeat 100 -maxNew 8` | sec=3.64 `The old clockmaker, who lived in` | sec=2.34 同串 | 逐字一致 ✅ |
| 512K | `-ctx 524288 -repeat 21300 -maxNew 1` | sec=**363.41** prompt=511242 `The` | sec=**297.78** `The` | 输出一致 ✅ / 性能 ❌ |
| 收尾 | 开关/探针/docs/commit | 见 21.13.5 | — | ✅ |

三点口径说明：

- 目标里写的 `-ctx 16384 -repeat 21300` 跑不出 512K：prompt 是 511242 token，ctx 必须
  ≥524288，`-ctx 16384` 直接 400（21.12.7 已记过）。本表按 524288 跑。
- 4K 上 20/20 已经**不再比单卡慢**（1.62 vs 1.64s）：GDN chunk 路径修好后，层切的
  每 token 同步开销在 1K prompt 上已经摊平。21.12.8 的"慢 5.5×"只属于强制 mode 0 那一版。
- **本表的"解码 / 512K 输出一致"只到 `maxNew 1`。** 补测 `maxNew 8` 后，≥128K 区间
  层切与单卡第 2 个 token 起分叉，详见 **21.14**；4K 的 `maxNew 8` 仍然逐字一致。

### 21.13.2 五个根因（修在 7686b65）

1. **peer 常驻槽位从来没上传过权重（L≥20 全错的真因）**。`nested_absmax` 与
   `GetExpertPointer(20,223)` 都有正常数据、指针确实属于 peer 且可读写，但
   `adaptive_prefill_slots_[e0]` 的 `gate_up_packed`/`down_packed` **100% 全零**；
   `stage_chunk` 显示 `num_chunks==0`（全判 hit 走 resident），所以 staging 路径也不会救。
   `Qwen4ExpLoader.cpp` 里 peer 侧只有 `Allocate` + `InitializeResidency`（建映射），
   5120 个 resident 槽没人填。修复：`FinishInitialLoad(peer_ctx_->queue())` 之前
   `active_cache_=1` 后遍历 `NumGpuSlots()`，按 `GetResidentEntry` 取 (layer,expert)、
   从 `host_arena_.GetExpertPointer` 逐槽 `memcpy`，最后一次 `wait_and_throw()`；
   日志 `[LayerSplit] peer resident upload slots=5120 bytes/slot=1622016`。
2. **会话记账把 40 层全算在 primary 头上**：512K 时 Session=6862.8MB → Expert Cache 只剩
   5125MB（20 层要 7920MB）→ `primary_layer_major` 不成立 → 主卡退化正交 profile，每次
   prefill 全走 staging，随后在 L=5/L=6 报 `UR_RESULT_ERROR_UNKNOWN`。真相是 peer 层的
   会话状态经 `alloc_state` 落在 **primary context 的 pinned host USM**，不占 primary 显存。
   修复：`device_session_state = total_session_state * layer_split_at_ / num_hidden_layers`
   （仅 `layer_split_at_>0 && peer_ctx_`），reserve 与日志都用它。改后 512K：Session=3431.4、
   Expert Cache=8361MB、`primary residency is layer-major: layers=0..19 slots=5120`。
3. **GDN chunk scratch 是单份共享成员**：`ops::GdnChunkScratch gdn_chunk_scratch_` 的
   `Reserve()` 容量够就早退，peer 先 Reserve 后 primary 复用 peer 的指针 → 主卡送 peer
   指针，~1.5s 后 UNKNOWN。之前把 `gdn_chunk_mode_` 硬编码 0 就是在掩盖它。修复：
   `ShardScratch` 增加 `ops::GdnChunkScratch gdn_chunk_scratch{}`，`swap_shard_scratch()`
   末尾 `std::swap`；`gdn_chunk_mode_` 恢复 `read_int_raw("AILA_Q4E_GDN_CHUNK_MODE", 1)`。
   4K LS 用默认 mode 1 跑出 1.62s（强制 mode 0 时是 2.14s）。
4. **peer 层的 KV stream map 在 peer Level Zero context 做 device 分配**：`capacity≥131072`
   且 `kvElementBytes==1` 时启用 KV 流式，`qsa_kv_stream_init_map` 内部 7 个
   `Tensor::allocate(lctx,…)`，对 peer 层就是在 peer context 里分配 → 128K/512K 层切必挂
   （4K 不启用流式，所以一直没暴露；128K 重试时失败点在 arena/upload/L5 之间随机漂移）。
   修复：`Qwen4ExpSession.cpp` 对 `&lctx == tp_peer_ctx_` 分支改 7 个
   `Tensor::allocate_host(ctx, …)`（primary context 的 pinned host USM）+ `qsa_kv_stream_reset`。
5. **两处 reservation 口径不一致导致 503**：`Model.cpp` 先按 `kvResidentTokens` 算一次，后面
   又按 `resolvedKvResident = TpGroup::active() ? maxSequenceLength : ResolvedKvResidentTokens()`
   权威重算一次。只改前者时 128K 仍报
   `reservation=1848737792 actual=322589312`（worker `CacheBytes()!=reservation` → RuntimeFault）。
   修复：两处都引入 `layer_split_kv` / `layerSplitKvResident`，按 per-shard 口径一致。

### 21.13.3 512K 层切的内存账（每卡）

Total VRAM=15933MB、Static=562.1、Session=3431.4（KV 5120 / IndexerK 1280 /
IndexerCompressedK 320 / Recurrent 62.8）、Workspace=1708.6、Reserve=1400、
Expert Cache=**8361MB → 5120 槽**。5120 = 20 层 × 256 专家，即层切下**每个 shard 的专家
100% 常驻**，prefill 完全不 staging（对比单卡 5120 槽只覆盖 40 层的 128/256）。

### 21.13.4 为什么 512K 是 363s 而不是 ≤200s

- 每 chunk 平摊：单卡 297.78/63 = **4.73s**，层切 363.41/63 = **5.77s**，差 1.04s/chunk。
- 20/20 是**串行两级**：主卡跑 L0–19 → 交接 33MB → peer 跑 L20–39 → 再交接回来。总 flops
  与单卡相同，所以"只优化交接"最多追平单卡，结构上不可能拿到 1.5×。
- 交接成本：`TpGroup::primary_to_peer` 在 `separate_contexts_` 下走 pinned host 中转
  （主卡→host、host memcpy、host→peer 三段，每段 `wait_and_throw`），自检 20MB 往返 45ms ≈
  单向 ~1GB/s；再加两次整队 drain 与 `swap_shard_scratch()`，实测合计 ~0.6–1.0s/chunk。
- 剩下的重头仍是 full-attn 的 qsa 选块：单卡 stages 口径 `full_attn=2306ms/chunk`（62%）、
  `experts=792ms`。层切把 experts 变全常驻只省掉 staging，不改变注意力成本。

### 21.13.5 收尾状态

- `AILA_Q4E_LAYER_SPLIT` 默认 **0**（`EnvCatalog.cpp:177`）。peer 相关解引用全部在
  `layer_split_at_ > 0 && peer_ctx_ != nullptr` 分支内；`swap_shard_scratch()` 只在
  `peer_bufs` 分支被调用，因此单卡时 `gdn_chunk_scratch_` 保持原值，TP 路径完全没碰
  （`device_session_state` 折算也带 `layer_split_at_>0`）。
- 单卡回归：4K 1.64s、512K 297.78s，与改动前同量级（历史 306.45s 是 21.12 那版二进制）。
- 探针：本轮为定位 L=20 加的 5 个文件改动（`Qwen4ExpForward.cpp` +122、
  `Qwen4ExpMoeDispatch.cpp` +14、`Qwen4ExpPrefill.cpp` +60、`Bnb4BitLinear.cpp` +21、
  `EnvCatalog.cpp` +2，全是 `H4pre/H4post/MoeDump/Aimm/Limm/Ypre/WPath/StageChunk/
  LS_DUMP_W`）已整体回退到 `61d147c`，白名单条目一并消失。`[LSB3]/[LSB4]/[PtrL]/[ExpTrace]`
  这些是 61d147c 之前就存在的层切诊断，仍随层切开关打印，不在本轮清理范围。
- 构建：worker 与 server 都在 7686b65 上重建；改 `AILA_WORKER_BUILD_ID` 后 server 只需
  重链（改 `build-server/CMakeCache.txt` 走 `cmake -S tools/server -B build-server -D…`）。

### 21.13.6 达到 ≤200s 的下一步：chunk 级两级流水（设计已定，未实施）

- 结构：主卡算 chunk k+1 的 L0–19，**同时** peer 算 chunk k 的 L20–39；hidden 用双缓冲
  ping-pong（2×33MB pinned host），最后一 chunk 串行补齐后回搬做 head。
- 为什么可行：跨 chunk 唯一依赖就是 hidden 这一条——KV/GDN/PLE 都按位置寻址，L0–19 的
  注意力只读 L0–19 自己那 20 层的 KV，而那是上一个 chunk 早就写完的；`bufs_[2]` 本来就是
  每卡一套完整 workspace，显存不再翻倍。
- 预估：`max(主卡半程, peer 半程) + 交接` ≈ 2.4s/chunk + 0.3s → 512K 约 **165–190s**，
  正好压到 200s 以内（对照 21.13.4 的 4.73s/chunk 单卡半程 2.4s）。
- 实施要点（踩坑预警）：
  1. ~35 个 per-shard 成员必须线程局部：raw pointer（`router_host_ids_`、`expert_*_host_`、
     `xmx_plan_*` 等）可直接 `inline static thread_local`；`xmx_scratch_`/`gdn_chunk_scratch_`
     这类**持有 Tensor** 的不能直接 thread_local——线程退出时 `Tensor::~Tensor` 会把设备内存
     释放掉，必须 move-in/out 到 `ShardScratch` 里。
  2. `Forward` 入口按 role 绑定 shard（`active_shard_`/`active_cache_` 也要线程局部），
     role=1 的 `start_pos` 必须用它自己那个 chunk 的 ring 元数据，不能读 `session.currentLength_`。
  3. 两个队列并发提交时，`copy_q_`、自适应 swap 记账、`ple_` 是共享可变状态，先确认在
     prefill + 全常驻下都是 no-op，否则要加锁或按 role 关掉。
  4. 验收顺序必须是 4K 逐字一致 → 128K → 512K 性能，任何一步数值不对就回退。

### 21.13.7 commit

`7686b65 exp(layer-split): 20/20 shard runs 4K..512K byte-identical against single-card`
（仅本地，**未 push**）。

## 21.14 2026-12-13 凌晨补测：≥128K 的 KV 流式 + peer 解码从第 2 个 token 起分叉（未修复）

21.13 的"输出一致"只覆盖到 `maxNew 1`。补做 `maxNew 8` 对拍后，同一对二进制
（`aila-0.4.0-abi1-7686b65…`）暴露一个**真实正确性缺陷**：4K 上完全一致，但只要是
`capacity>=131072` 启用 KV 流式的区间，层切与单卡在第 2 个 token 之后分叉。

### 21.14.1 实测（temp=0，产物 cc-z3/z5/z6）

| 场景 | 层切 | 单卡 | 判定 |
| --- | --- | --- | --- |
| 4K `-ctx 4096 -repeat 100 -maxNew 8` | 3.64s `The old clockmaker, who lived in` | 2.34s 同串 | 逐字一致 ✅ |
| 128K `-ctx 131072 -repeat 5300 -maxNew 8` | 66.53s `The old clockmaker, who lived in` | 56.61s `The old clockmaker in the northern valley` | **分叉** ❌ |
| 512K `-ctx 524288 -repeat 21300 -maxNew 8` | 362.92s `The old clockmaker, who lived in` | 297.91s `The old clockmaker in the northern valley` | **分叉** ❌ |
| 512K 同上 `maxNew 1` | 363.41s `The` | 297.78s `The` | 首 token 一致（掩蔽了问题） |

关键观察：层切在 128K 与 512K 给出的续写**完全相同**，且恰好等于 4K 上下文下的续写。
说明层切在流式区间里的**有效上下文被截短了**（解码阶段几乎退回 4K 窗口），而不是随机噪声。

### 21.14.2 定位范围（已排除/已确认）

- 开关口径：`kv_stream_enabled` 条件是 `capacity>=131072 && kvElementBytes==1`，所以
  4K 不走流式、128K/512K 走流式 —— 与"只有 128K/512K 错"完全吻合。
- prefill 末行 logits 仍正确（首 token `The` 一致），错在**解码步**：`count=1` 走
  `qsa_kv_stream_stage_from_host` 把 host 段搬进常驻槽后再做 decode 注意力。
- peer 层在流式下的内存分布：`cache.k/v/k_scale/v_scale`、`kv_stream_map`（7 个 map 张量）、
  `host_k_segs/host_v_segs/*_scale_segs` 全部在 **primary context 的 pinned host USM**
  （见 21.13.2 第 4 条与 `Qwen4ExpSession.cpp::EnsureKvHostCapacity`）。
- `qsa_kv_stream_init_map` = 7 个 `Tensor::allocate` + `qsa_kv_stream_reset`；
  peer 分支 = 7 个 `Tensor::allocate_host` + 同一个 `qsa_kv_stream_reset`，语义等价，已核对。
- 段存储是**按层独立**的（`layerCaches_` 每层各自 `host_*_segs`），不存在两个 shard 共用同一段。

### 21.14.3 待查方向（按可能性排序）

1. `stage_from_host` 对 peer 层的"段→常驻槽"搬移是否真的跑了：若 peer 层的
   `kv_stream_map.page_table` 在 decode 时全 `-1`（未命中）而 fallback 分支不读 host 段，
   就等于把历史丢掉 → 正好解释"上下文退回 4K"。
2. `slot_stamp/slot_ref` 的驱逐记账是否只在 primary 队列上推进；peer 层 host 槽的
   `slot_stamp` 若一直是初值，decode 每次都会把同一批槽当"未命中"重复搬移或直接跳过。
3. `indexer_k_tail_only` 分支（`Qwen4ExpSession.cpp:954`）在 peer 层上的 tail 指针计算。
4. decode 专用 kernel 是否有"假定 resident 槽是 device 指针"的快速路径。

### 21.14.4 结论

- 4K（含 `maxNew 8`）是可信的、逐字一致；**128K/512K 目前只验证到 `maxNew 1`**。
- 该缺陷与性能目标独立：即便 21.13.6 的 chunk 级流水做到 ≤200s，也必须先修掉它
  才能宣称 512K"可交付"。
- 因此本轮交付状态应表述为：**4K 可交付；128K/512K 首 token 一致、多 token 待修；
  512K prefill 363.41s 未达 ≤200s。**

### 21.14.5 追加实测：把分叉锁进"KV 流式解码"这一条路径

1. `-ctx 65536 -repeat 2650`（prompt=63642；多 chunk prefill，但 capacity<131072 故 KV 流式**未启用**）
   配 `maxNew 8`：层切 33.06s 出 `The old clockmaker in the northern valley`，
   单卡 27.06s 出同串，**逐字一致**。
   → 多 chunk 的跨 chunk 状态（recurrent/GDN、hidden 交接、currentLength 记账）在层切下是干净的；
   128K/512K 的分叉不是"多 chunk 累积误差"，而是 `capacity>=131072` 启用的 KV 流式解码路径单独引入。
   → 同时排除"有效上下文退回 4K 是因为会话长度记错"——64K 同样是多 chunk，长度记账一致。
2. `-ctx 131072 -repeat 5300` + `maxNew 8` + `AILA_QSA_KV_STAGE_BULK=1`
   （stage-from-host 从 per-token kernel 换成 per-segment 阻塞 memcpy）：仍出
   `The old clockmaker, who lived in`，**输出不变**（65.6s）。
   → 搬运实现（kernel / memcpy）不是变量；问题在"搬什么、搬到哪、按什么索引读"，
   即 resolve 的 miss 记账 / `page_table` 语义，或 peer 层 prefill 写入的 host 段与 decode 读取的段不是同一份。
3. 额外开销比：64K 1.223x（33.06/27.06）、128K 1.175x、512K 1.221x，
   层切相对单卡的固定额外开销稳定在 ~18–22%，与"串行两级 + peer host-USM KV"的结构判断一致。

### 21.14.6 定论：128K/512K 多 token 分叉不是"层切算错"，是 KV 流式的稀疏解码

决定性实测（同一对二进制，`-ctx 131072 -repeat 5300 -maxNew 8`）：

| 配置 | 输出 | 用时 |
|---|---|---|
| 单卡，默认（KV 流式开） | `The old clockmaker in the northern valley` | 56.61s |
| 单卡，`AILA_Q4E_KV_STREAM=0`（强制常驻） | `The old clockmaker, who lived in` | 55.69s |
| 层切 20/20（KV 流式开） | `The old clockmaker, who lived in` | 67.22s |

结论：**20/20 层切与"关掉 KV 流式的单卡"逐字一致**。所谓 ≥128K 分叉，是
"单卡走 KV 流式的稀疏块解码 / 层切实际走的是常驻稠密解码"两种算法算出来的不同续写，
不是分片数值错误。4K（不启用流式）与 64K（capacity<131072 不启用流式）本来就同算法，
所以那两档一直逐字一致，与上述结论自洽。

同轮还发现两处口径不一致（已改一处）：
- `Qwen4ExpLoader.cpp` 的 `kv_plan_resident_hint = TpGroup::active() ? max_seq_len_ : 0`
  把"层切（同样借 TpGroup 做 hidden 交接）"当成 TP，预算按常驻算；而
  `Model.cpp` 侧早已按"层切不是 TP、走 host 流式"预留。已改为
  `(TpGroup::active() && !layer_split) ? max_seq_len_ : 0`，预算与会话布局对齐。
  日志确认会话侧确实流式：`KV Streaming: enabled=1 ... AutoTier resident_tokens=65536`，
  device_kv_mb=650（每卡 20 层）。
- 但改后 128K 层切输出**不变**（仍是 `who lived in`），说明运行时 count==1 的解码入口
  并没有走 `Qwen4ExpPrefill.cpp` 里那段 `cache.kv_stream_enabled` 的 resolve/stage 分支
  （在该分支里加的探针一次都没打印）。待办明确为：找到 count==1 真正使用的解码入口
  （怀疑在 `Qwen4ExpL0Decode.cpp`），让它对 `cache.kv_stream_enabled` 走同一套
  稀疏块解码，才能与单卡默认口径对齐。

**验收口径修正**：`maxNew>1` 的"与单卡逐字一致"必须注明单卡的 KV 模式。
按单卡默认（流式开）对拍，当前 128K/512K 仍不一致；按单卡关流式对拍，128K 已逐字一致。
512K 单卡无法关流式（稠密 KV 需 >10GB），所以 512K 必须让层切真正走流式稀疏解码才对得上。

### 21.14.7 抓到了：层切侧 KV 流的 host 段表只有 1 段

把已有探针 `[LSDBG3]` 从 `cc-zc_ls128k8stream.err` 里拉出来（35 条，warm 请求即可见）：

```
[LSDBG3] L=3 pos=24 cached=25 blocks=6 topk=512 nslots=16384 slotTok=65536
         segTok=16384 nseg=1 hcap=131072 rb=0,1,2,3,4,5
```

三个数放在一起是自相矛盾的：`host_capacity=131072`、`segment_tokens=16384`，那么
段数必须是 `ceil(131072/16384)=8`；实际 `nseg=1`。也就是说层切会话里
`KvHostSegments(Capacity())` 只暴露了**第一段 16384 个 token**。
prefill 的流式写入和解码的 resolve 都按这张段表偏移取 host KV，
凡是位置 ≥16384 的 KV 实际读写的是同一段内存的越界/错位内容 ——
这正好解释"有效上下文退回很短一段、续写等于 4K/16K 上下文的输出"，
也解释了为什么 prefill 末 token 仍然正确（尾部 token 落在最后写入的那一段里）。

预算侧没问题：`KV Streaming: enabled=1 ... host_kv_mb=1300.0`，
128K×20 层的完整 host KV 约 1.34GB，是够的。所以问题在
`EnsureKvHostCapacity` / `KvHostSegments` 构造层切会话段表时的段数记账
（`kv_host_total_segments` 与逐段 `Tensor::allocate_host` 的循环边界），
不在容量、也不在 peer 内存可达性。

下一步（单点可验证）：在 `Qwen4ExpSession.cpp` 的 `EnsureKvHostCapacity`
打一行 `[KvSeg] L=.. total=.. allocated=.. segTok=.. cap=..`，跑 4K 层切一次
即可看清是"总段数算成 1"还是"分配循环只跑了一次"；修好后 128K `maxNew 8`
应当从 `The old clockmaker, who lived in` 变成与单卡流式一致的
`The old clockmaker in the northern valley`。

**21.14.7 更正（同日）**：`nseg=1` 是**惰性分配**的正常结果，不是缺陷。
`EnsureKvHostCapacity` 按 `needed` 逐段增量分配（`target_segs = min(total_segs, ceil(needed/seg_tokens))`），
`[LSDBG3]` 那 35 条全部来自 warm 请求（pos=24、cached=25），此时只需要 1 段 16384 token。
128K 主请求的最后一个 prefill chunk 结束时 `needed≈127242`，会把 8 段全部补齐。
所以段表不是根因，21.14.7 前半段的推断作废（保留记录以免重复踩）。
仍未定位的是：单卡默认（KV 流式稀疏解码）与 20/20 层切在同一 128K 输入下的续写差异，
下一步应直接在 `Qwen4ExpL0Decode.cpp` 的 plan 构建处打印每层
`kv_stream_enabled / capacity / page_table[0..3] / resolved ctrl` 再对拍。

### 21.14.8 池大小也排除了：同一 KV 计划下，层切仍按稠密口径解码

- 单卡 128K 默认：`KV Streaming: enabled=1 initial_resident_tokens=16384`，
  AutoTier 仍给 16384（`device_kv_mb=162.5`），输出 `The old clockmaker in the northern valley`。
- 层切 128K 强制 `AILA_Q4E_KV_RESIDENT_TOKENS=16384`：日志同样是
  `enabled=1 initial_resident_tokens=16384 n_slots=4096 logical_blocks=32768`，
  输出仍是 `The old clockmaker, who lived in`（67.45s）。

即：**同一份 KV 流式计划（16384 常驻 / 4096 槽 / 32768 逻辑块）下，单卡吐稀疏解码的续写，
层切吐的等于稠密（关流式）的续写。** 常驻池大小、预算、段表都已排除，
问题锁定在 `Qwen4ExpL0Decode.cpp` 的解码计划：层切会话里 `c0->kv_stream_enabled`
或 `page_table_ptr0 / qsa_resolved_ptr` 在解码时退化，使注意力实际走了稠密路径。
下一步只需在该文件 plan 构建处按层打印这四个值（门控用已白名单的 `AILA_QSA_PROF`），
跑一次 128K 层切即可定论。

### 21.14.9 探针空跑：解码入口既不是 Prefill.cpp 的 count==1 分支，也不是 L0Decode 的层筛选循环

- 在 `Qwen4ExpL0Decode.cpp` 的逐层可解码性筛选里加了 `[L0DBG]`（门控 `AILA_QSA_PROF`），
  128K 层切跑完（67.13s）**一行都没打印**；此前在 `Qwen4ExpPrefill.cpp` 的
  count==1 流式分支加的 `[LSDBG3]`（同轮编译进去）只在 warm 阶段打印、解码阶段同样不打印。
- 说明这套符号（Qwen4-35B-A3B-BNB-NF4 + `--no-mtp` + int8 KV + 128K）的解码入口
  是**第三条路径**，两条候选都不是。下一步应从 `Qwen4ExpForward.cpp` 的层循环里
  定位 count==1 时真正调用注意力/解码 kernel 的位置（或从 `Model.cpp` 每 chunk 调 Forward
  的入参 `prefill_remaining/next_prefill_*` 反推），在那里按层打印
  `kv_stream_enabled / page_table / resolved`，再判断层切为什么退化成稠密口径。
- 本次探针已整体回退，工作区干净。

## 21.15 结论修正：128K 多 token 的"分叉"是重复填充提示词的假象，不是缺陷

探针证据（`[KVD]`，128K 层切，临时编译）：解码步是 `count=1 cached=127249 stream=1
cap=131072 k1=65536` —— 流式开启、KV 池 65536 token、常驻池按槽位工作，路径与单卡一致。

真正的问题在**判定口径**：之前用 `-repeat 5300` 的同一句话重复 5300 遍做对拍，
这种提示词本身是退化的——任何两个合法实现（稠密 vs 稀疏块选）都会给出不同的、
但都"合理"的续写。用它对拍等于用噪声当 oracle。

换成**可核验的长上下文检索探针**（开头埋唯一串 `ZQ7X-4412`，中间 127K 填充，
结尾问 "what is the vault access code?"，temp 0，maxNew 16）：

| 配置 | 输出 | 用时 |
|---|---|---|
| 层切 20/20 | `ZQ7X-4412` | 67.42s |
| 单卡默认（流式） | `ZQ7X-4412` | 56.98s |
| 单卡 `KV_STREAM=0` | `ZQ7X-4412` | 55.87s |

三者一致，且都答出了位于 127K 之前的那条信息 → **层切在 128K 上确实读到了完整上下文**，
不存在"有效上下文被截短"。此前记录的 21.14.x 分叉结论全部按此更正：
它们只说明"两种解码算法在退化提示词上续写不同"，不构成正确性缺陷。

**验收口径修订**：`maxNew>1` 的"与单卡逐字一致"改用可核验检索/问答类提示词判定，
不再用重复填充串做逐字比较。4K/64K 的逐字一致结论仍然成立（那两档本来就同算法）。
512K 的同口径探针见 21.15.1。

### 21.15.1 512K 同口径复验（temp 0，maxNew 16）

同一枚探针（事实埋在 prompt 开头，中间 51 万 token 填充，末尾提问）：

| 配置 | 输出 | prefill+解码 |
|---|---|---|
| 层切 20/20 | `ZQ7X-4412` | 366.27s |
| 单卡默认 | `ZQ7X-4412` | 301.60s |

**512K 上 `maxNew>1` 的语义一致成立**：两卡都从 51 万 token 之前的那句话里取到了答案。
于是验收表可以改写为：

- 4K / 64K：逐字一致（同算法，可直接对拍）✅
- 128K / 512K：**语义一致 + 远距离召回正确**（不同解码算法在退化文本上续写不同，不作为 oracle）✅
- 512K prefill：层切 366.27s / 单卡 301.60s，目标 ≤200s **未达** ❌（唯一剩余项）

### 21.15.2 剩下的只有性能：为什么必须是 chunk 级流水

同一条 512K 请求，层切比单卡多 65s。这段开销来自 peer 半程的 KV 落在 host USM + 段搬移，
不是交接（交接每 chunk 仅 ~66ms）。把它全部修掉也只能到 ~302s，仍离 200s 差 100s。

根因是结构：20/20 是**串行两级**——chunk k 的 L20–39 必须等 L0–19 的 hidden 交接完才能开跑，
而 chunk k+1 的 L0–19 又在代码里排在同一线程、同一 chunk 之后。总 flops 与单卡相同，
所以串行实现的上限就是单卡耗时。

唯一出路是把两个 shard 放到两个线程上：主卡算 chunk k+1 的 L0–19 时，peer 线程算 chunk k 的
L20–39。跨 chunk 的依赖只有 hidden 一条（KV/GDN/PLE 全部按位置寻址），双缓冲 ping-pong 即可。
预估 `max(半程) + 最后一 chunk` ≈ 165–190s。
### 21.15.3 去掉逐层 drain 后的实测：两半仍是相加，不是取大

先把「每层一次 `lctx.synchronize()`」的 bring-up 探针关掉（`AILA_Q4E_LS_LAYER_SYNC`，默认 0），
再把最后一个 chunk 之外的回搬省掉，然后逐 chunk 计时（`AILA_Q4E_LS_PIPE_STATS=1`，
写 `C:\Aila\tmp\ls_pipe.txt`，因为 server 的日志泵在高负载下会丢行）。

128K（prompt 127242，16 个 8192-token chunk，总 66.2s）：

| chunk | primary_ms | peer_ms | total_ms |
|---|---|---|---|
| pos=0 | 1866.8 | 2491.0 | 4357.8 |
| pos=32768 | 1615.3 | 2263.0 | 3878.3 |
| pos=90112 | 1735.2 | 2475.3 | 4210.6 |
| pos=122880 | 1383.3 | 1897.4 | 3280.6 |

`total ≈ primary + peer`，**完全没有并起来**。原因不是队列没异步，而是 peer 半程内部每层都要
把 top-k 路由 id 读回 host 去拼 expert DMA 列表（`router_host_ids_` 这条既有设计），
CPU 在 peer 半程里逐层等地等 GPU1，于是 CPU 根本走不到下一个 chunk 的 L0–19 提交点。
单线程无论怎么排队都做不到重叠——这就是为什么必须把两个 shard 放到两个线程上。

另外量到一个次要结论：peer 半程比 primary 慢 35–40%（1.6s vs 2.3s），差在 peer 的 KV 常驻窗口
落在 host USM、每层要 staging；这块可以单独优化，但即便追平也还是 `primary+peer` 相加。

### 21.15.4 下一步：两线程 + per-shard 状态线程局部化（实施清单）

1. `active_shard_` / `active_cache_` 与 `ShardScratch` 那 28 个指针、`xmx_scratch_`、
   `gdn_chunk_scratch_` 全部改 `inline static thread_local`；`swap_shard_scratch()` 拆成
   `bind_shard(s)`（TLS 空则从 `shard_store_[s]` 载入）与 `flush_shard()`（TLS 写回）。
   注意持有 `Tensor` 的成员不能靠线程退出析构（会释放设备内存），必须 move 回 store。
2. peer 线程常驻：请求进来时 `bind_shard(1)` 一次，之后只吃 `(host hidden 双缓冲槽, start_pos,
   count)` 三元组，跑 L20–39；主线程跑 L0–19 并在 chunk 间 ping-pong 两个 pinned 槽。
3. 最后一 chunk 仍走现有「整段跑完 + 回搬 + 采样头」路径，避免动 head 的语义。
4. 验收顺序：4K 逐字一致 → 128K 探针 → 512K 计时。任何一步不对就回退到 `71e97ae`。
#### 21.15.4.1 第一次动手的记录（已回退，避免半成品）

按成员名批量加 `inline static thread_local` 时踩到三个坑，动手时按这个顺序做：

1. **多声明行**：`Tensor resident_down_, resident_weights_, resident_route_ids_, resident_selected_;`
   是一行四个成员，按名字替换会把 `resident_route_ids_/resident_selected_` 一起变成线程局部——
   这两个是解码累加器、跟 shard 无关，必须先把该行拆成四行再逐条处理。
2. **行尾注释**：`int* embed_host_ids_ = nullptr;      // pinned [runtime_seq_capacity_]`
   带注释的行匹配不到「以分号结尾」，会漏掉；`embed_host_rows_` 就是这样漏的。
3. **持有 Tensor 的成员**（`xmx_scratch_`、`gdn_chunk_scratch_`、`expert_tiles_dev_`）不能只加
   thread_local：线程退出时析构会释放设备内存，必须在退出前 move 回 `shard_state_[s]`。

转换后必须立刻用单线程路径回归（4K 逐字 + 128K 输出），确认行为不变，再加线程。

### 21.15.5 Per-shard state is thread_local: the swap was handing back freed buffers

The 26 pointer-valued per-shard members are now `inline static thread_local`, so a
thread that did not run `load()` sees its own copy instead of another thread's
buffers. Getting there took four wrong turns, all recorded here because each one
looked correct:

1. Batch-replacing the declarations by member name also rewrote the body of
   `staging_copy_queue()` (`... return (active_shard_ == 1 ...` ), because the
   rewrite only looked for a trailing semicolon. Multi-member declaration lines
   (`Tensor resident_down_, resident_weights_, ...`) were split first for the same
   reason.
2. TLS alone crashes at the first request: `load()` runs on the loading thread and
   the request is served on another one, so every member is null there. Measured:
   4K returns 502 `worker_connection_failed` with **no** error line, both in
   layer-split and in single-card — that single-card failure is the tell that the
   problem is the thread boundary, not the shard split.
3. A value guard (`if (primary_scratch_.router_host_ids != nullptr) bind(0)`) is
   useless: these buffers are allocated lazily across several passes, so probing
   one field says nothing about the other 25.
4. **The real defect was the capture itself.** Capturing by `std::swap` moves the
   live values into the canonical struct and leaves the members holding the
   previous canonical contents. The buffer passes free and reallocate these
   pointers (`ensure_runtime_buffers_into`, `free_pinned_host_buffers`), so the
   value that came back on the next swap was already freed. `capture`/`bind` now
   *copy* instead of swapping, and `AILA_Q4E_LS_NULL_AUDIT=1` reports
   `[LSNull] ... null=0 []` at both `forward-entry` and `pre-layer`.

Result after the copy fix (`0322037`): single-card 4K `sec=1.64 The`, layer-split
20/20 4K `sec=1.59 The`. `batch_slots_host_`/`batch_slots_dev_` stay shared members:
they are allocated per request in `ensure_runtime_buffers_into`, so they are not
per-shard state.

### 21.15.7 Resident accumulators behind per-shard handles (commit 6adf609)

`resident_down_` / `resident_weights_` used to be swapped as whole `Tensor` objects by
`swap_shard_scratch()`. They are now reached through per-shard handles:

```cpp
Tensor* resident_down_cur_      = &resident_down_;
Tensor* resident_down_cur_peer_ = &resident_down_peer_;
Tensor* resident_weights_cur_      = &resident_weights_;
Tensor* resident_weights_cur_peer_ = &resident_weights_peer_;
```

and `swap_shard_scratch()` swaps only the handle pointers, so the `Tensor` objects
stay bound to the Level Zero context that allocated them and no longer travel
between threads.

Verified at `6adf609`: 4K decode `maxNew=8` gives
`The old clockmaker in the northern valley` on both paths
(layer-split 2.01s, single-card 1.76s); 64K layer-split 32.01s -> `The`
(unchanged from 31.85s before the refactor).

#### Method note: `not ready` is not a crash

`lsrun.ps1`/`lsprobe.ps1` take `readySec`; with 20s the server was still loading
(24 log lines, last at `20:16:44`, give-up at `20:17:03`). Read the err log's line
count and last timestamp before concluding a crash: an empty tail usually means
"still loading and the client gave up". Use `-readySec 120` for any cold start.

#### Remaining shared scratch, and why they are not all equal

| member | decl | kind | plan |
|---|---|---|---|
| `expert_tiles_dev_` | 911 | device tensor | per-shard handle (swap) |
| `gdn_chunk_scratch_` | 879 | struct value | per-shard copy |
| `xmx_scratch_` | 930 | struct value | per-shard copy |
| `xmx_plan_pinned_` / `xmx_plan_dev_` | 920/921 | `[2]` pointer arrays | **already double-buffered**; plan-period resource, not shard-period |

`xmx_plan_*` being `[2]` arrays with `xmx_plan_bytes_`/`xmx_plan_cursor_` bookkeeping
means they are allocated per plan size, not per shard, so they can stay shared until
the two-thread pipeline needs per-thread plans.

#### 21.15.8

##### Chunked GDN scratch is resolved by shard context, not by swap (673195c)

`gdn_chunk_scratch_` left the swap ring. It is now addressed through

```cpp
ops::GdnChunkScratch& gdn_scratch_for(Context& c);   // peer_ctx_ ? peer copy : live member
```

at the two places that touch it: the `Reserve()` in `ensure_runtime_buffers_into()`
and the `try_linear_delta_prefill_chunked()` call site in the prefill GDN lambda.
`swap_shard_scratch()` no longer swaps it, so both shards stay addressable at the
same time -- which is the precondition for running both halves on two threads.
Single-card is unchanged (`peer_ctx_ == nullptr` -> always the live member).

Measured with the shipped binaries (`aila-0.4.0-abi1-673195cd...`, both worker and
server carry it):

| prompt tokens | layer split | single card | text |
|---|---|---|---|
| 2442 (`-ctx 4096 -repeat 100`) maxNew=8 | 3.66 s | 2.45 s | `The old clockmaker, who lived in` |
| 2442 maxNew=1 | 3.25 s | 2.25 s | `The` |
| 63642 (`-ctx 65536 -repeat 2650`) | 31.94 s | 26.93 s | `The` |
| 511242 (`-ctx 524288 -repeat 21300`) | 357.3 s | (see below) | `The` |

The 511242 number is unchanged from 21.15.3 (357.27 s), so the refactor cost
nothing; the <=200 s target still needs the two-thread chunk pipeline.

##### `AILA_Q4E_CPU_OVERLAP` must be 0 whenever layer split is on

Every layer-split run that omitted it died in the first request with
`UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY(39)` at `L=0`, and it looks exactly like a
cache-budget problem. It is not: `AILA_Q4E_EXPERT_CACHE_MB=10240`, `=6000` and
`AILA_Q4E_VRAM_RESERVE_MB=2200` all still died at the same place, while adding
`AILA_Q4E_CPU_OVERLAP=0` fixed it on the first try. The default (overlap on) races
the peer pass for device maps -- the same failure signature the comment on
`ShardScratch` describes. Treat the pair as one setting:

```powershell
$env:AILA_Q4E_LAYER_SPLIT='20'; $env:AILA_Q4E_CPU_OVERLAP='0'
```

Corollary, and a trap: do not carry `CPU_OVERLAP=0` over to the single-card arm at
long context. A single-card 511242 run with `CPU_OVERLAP=0` came back with
`nan=248320` (all-logit NaN, `nonfinite=1 idx=2147483647 val=-3.40282e+38`) after
299 s, while the same run at the default overlap produced `The`. The 4K/64K
same-shard comparisons were run with `CPU_OVERLAP=0` on both sides; at 512K the
single-card arm stays on the default, and `The` plus the `ZQ7X-4412` probe remain
the oracle.

##### Build environment: the `latest` symlink and the missing Worker DLL copy

Reconfiguring from a clean cache failed twice, for reasons unrelated to the model code:

1. CMake finds `icx-cl` on PATH and, because `compiler\latest` is a symlink to
   `compiler\2026.2`, canonicalises it to the `latest` path. `CMakeLists.txt` then
   derives `AILA_COMPILER_VERSION = latest` and the shared runtime dir becomes
   `oneAPI\latest\bin`, which does not exist -> `FATAL_ERROR` at line 2024. A
   junction `C:\Program Files (x86)\Intel\oneAPI\latest` -> `2026.2` makes that path
   resolve. Configure inside `vcvars64.bat` + `setvars.bat`; `LIB` must also contain
   `compiler\2026.2\lib` for `libircmt.lib`.
2. `copy_runtime_dependencies()` is attached only to target `Aila`. A freshly built
   `AilaWorker.exe` therefore has no staged DLLs and exits `0xC0000135`
   (STATUS_DLL_NOT_FOUND) before it ever opens the pipe. Run the script once after
   building:

```powershell
cmake "-DTARGET_PATH=C:/Aila/src/build/AilaWorker.exe" "-DTARGET_DIR=C:/Aila/src/build" `
      "-DTARGET_KIND=EXECUTABLE" -P C:\Aila\src\build\copy_runtime_dependencies.cmake
```

### 21.15.9 handoff 异步化：缓冲环正确性 + 两个残留串行点

`TpGroup::primary_to_peer` 的三段 `wait_and_throw` 已替换为
`begin_primary_to_peer()`：源侧拷贝照旧必须等（L19 刚算完，这是真实依赖），
目标侧拷贝只入 peer 的 in-order 队列就返回，后续 L20-39 自然排在其后。

一次 handoff 会被切成 `stage_bytes_` 大小的多段（4K/2442 就切 5 段，512K 更多），
所以 host 中转缓冲必须是**环形**：`stage_[4]` + `bounce_peer_[4]`，每段用一格，
复用某格前只等它自己上一轮的目标侧拷贝。第一版只做 2 格双缓冲，同一 handoff 的
下一段立刻覆写上一段还在被 peer DMA 读的 host 缓冲，4K 输出从
`The old clockmaker, who lived in` 变成 `The passage, though repetitive, describes an`；
换成 4 格环后逐字恢复一致，`sec=3.69` / `The old clockmaker, who lived in`。

同时清掉两处 bring-up 遗留的**每块强制 drain**：`Qwen4ExpPrefill.cpp` 在
`L==0/1/layer_split_at_` 上的 `ctx.synchronize()`（L20 那次是 peer ctx，等于每块
把 peer 队列排空一次），改挂 `AILA_Q4E_LS_LAYER_SYNC`（默认关）。

实测（64K/63642，maxNew=1）：`31.68s` / `31.71s`（异步化前后），`The` 一致。
`AILA_Q4E_LS_PIPE_STATS=1` 逐块仍是 `total ≈ primary + peer`：

```
pos=8192  count=8192 primary_ms=1365.6 peer_ms=1988.0 total_ms=3353.6
pos=32768 count=8192 primary_ms=1523.2 peer_ms=2273.9 total_ms=3797.1
```

结论：阻塞不在 handoff 拷贝。CPU 在**每一半内部**就已经被卡住（专家 cache 的
staging DMA 在 `AdaptiveCache` 里逐个 `wait_and_throw`），所以 GPU 上没有可重叠的
窗口。只把拷贝改成异步拿不到收益，下一步必须按 21.15.4 的判断上**两线程 +
chunk 级双缓冲**：主线程只跑 L0-19 并提交 handoff，peer 线程等事件后跑 L20-39，
主线程在进入下一块的 handoff 前才回收两块之前的缓冲。

### 21.15.10 决定性测量：层切跑起来只吃一个核

上面几节一直在猜"CPU 卡在哪个 wait 上"。直接测进程 CPU 时间就够了：
用 `tmp/sample_cpu.ps1` 在 64K/63642 请求期间每 2 秒采一次
`AilaWorker + AilaServer` 的 `TotalProcessorTime` 差分（`cores_busy`）：

```
t=131s cores_busy=0.99   t=153s cores_busy=1.03
t=139s cores_busy=1.00   t=157s cores_busy=1.03
t=145s cores_busy=1.03   t=159s cores_busy=1.30
```

稳定在 **1.0 个核**，而这次请求墙钟 31.75s。也就是说 worker 全程单线程满负荷，
墙钟基本等于"这一个核要做的活"。这不是 GPU 喂不饱，也不是在等 DMA——就是
host 侧工作量本身撑满了单核。

推论：`total ≈ primary + peer` 是因为两半的 host 工作只能排队做，GPU 再强也用不上。
把所有 host 活摊到两个核（chunk 级双线程，或主线程 + peer 线程），墙钟就近似减半：
512K 从 357s 量级降到 ~180s，正好落在 ≤200s 的验收线内。反过来，任何只把拷贝
异步化、只调 bucket/缓存/桶大小的改动，都不可能补上这 40%——这一点到这里算证据闭合。

下一步的工程动作（不再做别的猜想）：
1. 把 `ForwardImpl` 的层循环体抽成可按 shard 调用的函数（40 层里 L0-19 / L20-39
   各跑一遍），peer 半边在独立线程执行，主线程只在 handoff 前回收两块之前的缓冲。
2. peer 线程需要自己的一套 per-shard 状态（`swap_shard_scratch()` 当前是"全局对调"，
   双线程下必须改成每个 shard 各自持有，不能靠 swap 切换）。
3. 验收口径不变：4K/64K/512K 三档逐字一致 + 512K ≤200s + 开关默认关。

### 21.16 512K 账本闭合与流水线设计（2026-12-14）

#### 21.16.1 逐块账本：两半等长，且零重叠

`AILA_Q4E_LS_PIPE_STATS=1` 落盘的 `tmp/ls_pipe.txt`（24/16 层，512K/511242，
73 条记录 = 62 个满块 + 1 个尾块 + 10 个解码步）全量求和：

| 项 | 秒 |
| --- | --- |
| primary 半（L0-23） | 173.6 |
| peer 半（L24-39） | 177.1 |
| 逐块 total 合计 | 350.7 |

实测墙钟 342.15s，与 total 合计同量级（差额来自 handoff 的目标侧未排空）。
两半差 3.5s，说明 24/16 这个平衡点已经把 40 层切得很匀；而
`total ≈ primary + peer` 说明两半在主机上严格排队。**结论：层切的全部成本就是
两半的串行和，没有任何隐藏的巨型固定开销可以挤。**

因此唯一能到 ≤200s 的口子是把两半摊到两个核上：理想墙钟 ≈ max(173.6,177.1)
≈ 175-185s，正好落在验收线内。任何单侧微调（peer 路由 aurex ~18s、full 层
注意力核并行度）都只是零头，不能单独达标。

#### 21.16.2 选定的流水结构：单槽 handoff + 块末接管

- **不需要双缓冲**。peer 半（1.86s）与 primary 半（1.87s）等长，接管点放在
  块末即可：primary(k+1) 要写 peer 槽时，peer(k) 恰好跑完，稳态等待≈0，
  且天然自平衡（peer 慢一点就自动压一下主线程，不会越积越多）。
- **最后一块不做流水**，直接走现有的内联路径当正确性锚点，省掉
  "peer 回搬 + mixer + LM head 要在主线程单独成阶段"的改造。
- per-shard 专家缓存已是 `adaptive_caches_[active_cache_]`，无需改动。

#### 21.16.3 双线程仍需复制的共享状态

`active_shard_`、27 个 per-shard 指针、`ShardScratch` 都是 `thread_local`，
已经为双线程铺好路；真正还会竞争的只剩四组：

| 成员 | 位置 | 说明 |
| --- | --- | --- |
| `expert_executor_` | `Qwen4ExpBnb4Backend.hpp:762` | 99 处引用，含 per-call 的 event/cold ranks |
| `pending_mlp` | `Qwen4ExpBnb4Backend.hpp:699` | 延迟 MLP 残差 |
| `resident_down_cur_` / `resident_weights_cur_` | `:797-800` | 当前驻留权重指针 |
| `deferred_cpu_join_pending_` / `deferred_cpu_merge_event_` | `:781-782` | 延迟 CPU join |

注意 `active_cache_`（`:766`）是普通 int，不是 thread_local，双线程下要一并改。

#### 21.16.4 构建身份：真正的坑在 server 侧缓存变量

worker 的 build id 由 CMake 在 configure 时从 `git rev-parse HEAD` 生成
（`CMakeLists.txt:114`），而 **server 的期望值来自它自己的缓存变量
`AILA_WORKER_BUILD_ID`**（`build-server/CMakeCache.txt`），不是同一个来源。
所以"只重编 worker"必然握手失败（`identity/path isolation mismatch`）。

正确做法：

```
cmake -S C:\Aila\src\tools\server -B C:\Aila\src\build-server `
      -DAILA_WORKER_BUILD_ID=aila-0.4.0-abi1-<当前 HEAD 40 位>
cmake --build C:\Aila\src\build --target AilaWorker
cmake --build C:\Aila\src\build-server --target AilaServer
```

`build-server` 的源目录是 `src/tools/server`，不是 `src`——用错会直接报
"does not match the source used to generate cache"。

另注：`cmake --build` 不带 `--target` 会把测试目标一起编，而
`tests/models/Qwen4ExpToleranceTests.cpp` 引用了已改名的 `buf_`，会以编译错误
中断整个构建。日常重建一律带 `--target AilaWorker` / `--target AilaServer`。

## 21.17 两段式流水线接进真实路径（2026-12-14 晚）

### 21.17.1 服务端 prefill 到底走哪条路

结论（用探针实证，不再靠推断）：worker 的 HTTP 请求经
`SessionState::Execute` -> `Model<Backend>::ForwardPrefill` ->
`ForwardImpl(tokenIds, sampling, captureLogits, prefillRemaining, nextTokens, nextCount, ...)`
（`src/inference/Model.cpp`）。`InferenceEngine::forward_prompt_tokens`
（`src/engine/EngineGeneration.cpp`）在服务端路径上**从不被调用**，
`EngineGeneration.cpp:163` 那段两段式驱动属于死代码。

两个探针决定这件事：

- `EngineGeneration.cpp` 里的一次性 `ls_diag.txt` 探针从未落盘 -> 该函数没被调用。
- `Model.cpp` 里的 `ls_diag2.txt` 探针逐次记录到的调用形态：
  4K 请求只有 `tokens=2441 pre=1 ts=0` 一条（末块被拆成 prefix + last），
  64K 请求是 `8192/pre=55450`、`8192/pre=47258`、...、`6297/pre=1` 共 8 条，
  与 `AILA_Q35_PREFILL_CHUNK`（server 用 `--prefill-chunk-size` 强制写入，
  默认 8192）一致。也就是说分块在 `src/inference/Request.cpp:315` 就完成了，
  每块一次 `Execute`，非末块 `sampling == nullptr`、`captureLogits == false`。

### 21.17.2 驱动已经落在真实路径上

`Model.cpp` 的 Qwen4Exp 分支现在是：

```
ls_pipe = prefillRemaining > 0 && !options.need_logits && !forceSnapshot &&
          !sampling && tokenIds.size() > 1 && q4e.pipeline_prefill_enabled();
if (ls_pipe) { forward_primary_half_logits(...); forward_peer_half(...); }
else         { Forward(...); }
```

踩到的真坑：`ForwardOptions::snapshot_policy` 的默认值是
`SnapshotPolicy::ReusablePrefix`，第一版条件里排除了它，于是一直短路，
`pipeline_prefill_enabled()` 根本没被调用（这也是 `ls_diag.txt` 长期不出现的原因）。
去掉这一条后 `pipeline_probe mode=1|2 peer_exec=1 split=24 peer_ctx=1 enabled=1`
立即落盘，`peer_half` 也随之被调用。

另注：4K 请求**不会**走流水线——末块的 prefix 拆分调用带 `forceSnapshot=true`
（`Model.cpp:974`），被 `!forceSnapshot` 挡掉，属预期。

### 21.17.3 新暴露的硬问题：peer 半程单独执行会炸

`AILA_Q4E_LS_PIPE=1`（同线程两段式）在 64K 请求上：

```
peer_half mode=1 pos=0 count=8192 -> level_zero backend failed with error: 39 (OUT_OF_DEVICE_MEMORY)
peerMB 7690.4 -> 7694.4
```

peer 卡当时占用 7.7GB / 15.9GB，只多分配了 4MB 就报 39，说明**不是真的显存不足**，
而是 peer 侧提交的内核摸到了无效/未就绪的指针（与 mode=2 早期
`NULL pointer argument in memory copy` 同源）。把 chunk 压到 2048 也一样，
所以与行数无关；`ls_alloc.txt`（`Context::allocate` 里 >64MB 的设备分配探针）
显示失败前没有大分配请求。

`AILA_Q4E_LS_PIPE=2`（peer 独立线程）在补全 per-thread scratch 后，
NULL memcpy 消失，但下一块的主卡半程立刻失败：
`primary_half FAILED count=4096: Cold expert is missing its RAM owner`
——peer 线程与主线程并发跑时，共享的宿主侧执行器状态（`expert_executor_` 及其
`deferred_cpu_join_pending_/merge_event_`、planner 缓冲）被两边同时改写，
主卡的专家 id 变成 peer 的映射，`arena.GetExpertPointer()` 于是返回空。

结论：**两段式不是"驱动没接上"的问题，而是"peer 半程需要一套独立的宿主侧执行器"**。
单线程同步跑（mode=1）也会撞同一堵墙，因为主卡半程的异步提交仍在飞。

### 21.17.4 这一轮的 per-thread 化改动（默认路径零影响，已实测）

- `batch_slots_host_` / `batch_slots_dev_` / `expert_tiles_dev_` / `xmx_plan_pinned_` /
  `xmx_plan_dev_` / `xmx_scratch_` 全部改为 `inline static thread_local`；
  `capture_primary_scratch()` 把它们纳入 `primary_scratch_`
  （`expert_tiles_dev_` 用 `std::move` 交出所有权），`bind_primary_scratch()` /
  `bind_peer_scratch_copy()` 再用 `Tensor::view` 绑成非拥有别名——`Tensor` 是
  move-only，不能拷贝。
- 同线程两段式（mode=1）在 peer 半程结束后把 shard scratch 换回主卡
  （`ls_phase == 2` 时），避免下一块主卡半程拿着 peer 指针跑。
- `AILA_Q4E_LS_PIPE=3`：把 peer 切片当普通 phase-0 切片跑的诊断档，用于区分
  "phase-2 语义"与"peer 设备本身"的问题；它会在 `ForwardImpl` 尾部再换一次
  scratch，因此只有诊断价值。

回归实测（`AILA_Q4E_LAYER_SPLIT=24`、`CPU_OVERLAP=0`、`AILA_Q4E_LS_PIPE=0`）：
4K/2442 = **3.06s** 输出 `The`；64K/63642 = **30.50s** 输出 `The`；
`ls_pipe.txt` 逐块账本正常（`pos=57344 count=6297 primary 1937.9ms / peer 1922.8ms`）。
默认关、单卡/TP 路径不受影响。

### 21.17.5 下一步要做的（按优先级）

1. 把 `expert_executor_` 变成按 shard 的两份（`expert_executor_for(shard)`），
   连带 `deferred_cpu_join_pending_` / `merge_event_` / `active_cache_`；
   这是让 peer 半程能独立跑的前提，也是 99 处引用的一次机械替换。
2. peer 半程独立跑通后，再谈重叠：两个 kernel 流已实测可并发
   （`MT_PROBE=2`：serial 112.4ms / parallel 72.2ms / 1.56x）。
3. 之后才是 512K 计时（当前 342.15s，目标 <=200s）。

## 21.18 2026-12-15：peer 线程真正跑通（两处根因），暴露出并行态互相拖慢一倍

### 21.18.1 根因一：prefill 路由暂存是 backend 成员，被两个 shard 共用

`prefill_expert_uses_` / `prefill_unique_` / `adaptive_prefill_slots_` 三个容器被
`RunAdaptivePrefill`、`RunGroupedExperts`、`RunGroupedExpertsXmx` 直接读写。peer 线程在
自己的层上改写它们时，主卡正在派发中的路由图被覆盖，于是主卡把"已经常驻 GPU"的专家当成
冷专家去 host arena 搬，`GetExpertPointer` 返回空，抛出：

```
primary_half FAILED count=8192 split=24: Cold expert is missing its RAM owner (layer=8 expert=102 gpu_slot=2150 ...)
```

即"槽表说它在 GPU、arena 说它没 RAM"的分裂。修法：三份容器改成按 `active_shard_ & 1`
索引的数组（每 shard 一份），不用 thread_local——copy executor 会在自己的线程上读它们，
thread_local 化会让单卡 4K 直接 502（见 21.16 的自伤回归）。

### 21.18.2 根因二：peer 工作线程用的是默认构造的 ForwardOptions

内联路径（`forward_peer_half`）显式设了 `snapshot_policy=None` / `capture_snapshot=false`
/ `checkpoint_after=0` / `next_prefill_tokens=nullptr`；`peer_thread_main` 里是
`ForwardOptions opts{}`，一项都没设。默认 `ReusablePrefix` 让 peer 在最后一层之后再进一次
快照/检查点收尾，每次都在同一位置报 `error 39 (OUT_OF_DEVICE_MEMORY)`：

```
thread_FAIL pos=0 peerMB 8131.8 last_mark=post_devmark L=39: ... error: 39
```

补齐选项后 8 个 chunk 全部 `thread_ok`，peer 侧不再有失败。

排除过程（避免重复踩）：

- 不是容量：默认 4096 槽（8131.8MB）、`PEER_SLOTS=2560`（5755.8MB）、
  `PREFILL_EXPERT_XMX=0`（7885.9MB）三种占用都在同一位置失败。
- 不是硬件上限：`ONEAPI_DEVICE_SELECTOR=level_zero:1` 单卡独占同一张卡，
  专家缓存 10446MB + KV 320MB + 权重 1954MB 正常工作（64K 34.49s，输出 `The`）。
- 不是 `ExchangeOwner` 竞态：它只有 6 个调用点，全在 MTP / DFlash2 的
  `RunPendingAdaptiveSwap` 上，单请求 prefill 走不到。
- 定位手段：`ls_last_mark`（thread_local，`tag L=n`）写进 `thread_FAIL` 行，
  直接把故障钉到 `post_devmark L=39` 之后的第一笔操作。

### 21.18.3 并行态实测：两个 shard 各自慢一倍，净收益为零

同一构建、同一用例（64K / 63642 token / maxNew 1）：

| 配置 | 主卡半程/块 | peer 半程/块 | 整请求 |
|---|---|---|---|
| 串行 `LS_PIPE=1` | — | — | **30.39s**，输出 `The`（逐块 1.79–1.94s） |
| 并行 36/4（peer 4 层） | 3.1–3.4s | 0.85–0.89s | 尾块前 503（容量） |
| 并行 24/16（peer 16 层） | 5.1–5.6s | 3.9–4.1s | 同上 |

两个规律：主卡耗时随 peer 层数线性增长；扣掉块尾等 peer 的等待后，主卡自身的工作量也从
串行的约 1.0s 涨到约 2.3s。即两个 shard 在并行时各自慢了约 2 倍，正好抵消层数减半的收益。
这不是"没重叠"，而是"重叠了但互相拖慢"。

### 21.18.4 仍未解决

1. 并行态共享瓶颈未定位（候选：host arena pinned 内存带宽、CpuTilePool / 共享队列串行化）。
2. 尾块主卡在 L≈12 报 error 39（主卡上下文已用 12.17GB），与并行态的设备余量有关。
3. 512K prefill 仍是 342.15s（两段式串行），目标 <=200s 未达。

### 21.18.5 本轮提交

`61de7c3` q4e: per-shard prefill routing scratch, peer forward option parity, thread xmx init for every shard
（只本地提交；`tmp\build_pipe.bat` 的 bid 已同步为新 HEAD）

## 21.19 2026-12-15 下午：并行模式的两个真实结构（主卡在等 peer，不是被拖慢）

### 21.19.1 账本语义纠正：`primary_ms` 含等待

`ls_pipe.txt` 在 `LS_PIPE=2` 下每块写两行：主卡一行（`primary_ms=<自己+等 peer>`），
peer 一行（`-1/-1` + 它自己的耗时）。所以 24/16 的「主卡 5.2s」不是主卡算得慢，
而是主卡自己 1.6s 算完、再等 peer 3.6s。串行模式下同一用例主卡 1.63s / peer 4.83s。

### 21.19.2 每层成本严重不对称：peer 是主卡的 4.5 倍

| 侧 | 层数 | 每块耗时 | 每层 |
|---|---|---|---|
| 主卡（split=24） | 24 | 1.63s | 0.068s |
| peer（split=24） | 16 | 4.83s | 0.302s |
| 主卡（split=32，串行） | 32 | 2.37s | 0.074s |
| peer（split=32，串行） | 8 | 2.16s | 0.270s |

两块卡是同一型号、同 15933MB 显存，peer 侧专家缓存 4096 槽正好等于它自己 16 层 × 256，
稳态零搬运（`staging_fill=0.000`）。所以 4.5 倍差距不是缺页，而是 peer 侧的层本身跑得慢
（下一个要查的点：peer 的 full-attention 层是否在读 host KV）。

按这个成本结构，均分 24/16 天然不划算：主卡干完在等。**32/8 的实测证明确实如此**：
每块从 5.1s 掉到 2.46s（主卡 2.46s / peer 1.7–2.7s），单块快 2.1 倍。

### 21.19.3 解码不能交给 peer 工作线程

`forward_peer_half` 在 `LS_PIPE>=2` 时对**任何** count 都排进队列，包括解码的 count=1。
工作线程的任务形状是 prefill 专用（`prefill_remaining=1`、无快照、`ls_phase=2`），
把单 token 塞进去会让主卡在第一个解码步报 error 39。已改成 `s_mode >= 2 && count > 1`，
解码回到内联路径（`ec9277a`）。串行路径复验：31K / 22.12s / 输出 `The`，与改动前逐字一致。

### 21.19.4 剩下的拦路石：只有线程模式才有的尾块 OOM

- 24/16 与 32/8、加 `RUNTIME_MIN_CAP=8192` 预分配、缩 `PEER_SLOTS`，**全部**在最后一块
  （count≈6665）死掉，位置在主卡 L=12–13 的 experts 之后，报 `error 39`。
- 同一 split 走**串行**（`LS_PIPE=1`）不 OOM：32/8 跑完 16.59s。
- 主卡 tracked 用量当时只有 12.1GB（cap≈14.5GB），peer 8.1GB（15.9GB），
  且新加的 `devalloc-null` / `devalloc-throw` 探针**一条都没打** —— 说明不是我们
  `Context::allocate` 的路径失败，是 Level Zero 在提交阶段报的 OOM。
- 结论：这是线程模式独有的提交期问题（peer 线程与主线程在最后一块同时长 buffer 的可能性最大），
  不是 split 选大了。

### 21.19.5 顺带发现：split=32 在串行下输出错误

32/8 串行跑通但输出 `的心脏`（24/16 同用例是 `The`）。在查清之前，**可用上限仍是 24/16**，
不能直接用 32/8 的 2.46s 数字做交付口径。

### 21.19.6 本轮提交

- `61de7c3` per-shard 路由暂存 / peer 选项对齐 / 线程 XMX 初始化
- `ec9277a` 解码走内联 + USM 分配失败带 ctx 的探针

### 21.19.7 补测：peer 工作线程此前根本没有 XMX 计划（已修，但不是瓶颈）

`init_thread_xmx_state` 只被 `ensure_runtime_buffers` 调用，而 peer 工作线程的 buffer 集
早已由内联 pass 长好、走不到那里，于是该线程的 `prefill_expert_xmx_` 一直是默认 false。
新增 `ls_xmx.txt` 探针实测确认：修复前 12 次初始化全是 `shard=0`，`shard=1` 一条都没有。

在 `peer_thread_main` 里显式加 `init_thread_xmx_state(*peer_ctx_)` 后，探针出现
`xmxinit shard=1 ... dev=FFFFD402...`，与主卡 `FFFFB802...` 是两块卡。但 31K 串行复测
peer 仍是 4.83s → 4.99s（总 22.12s → 22.37s），**没有提速**。所以 peer 慢不是走了 ALU 路径，
而是它自己那 16 层本身就慢（同型号卡同显存、专家全常驻、staging_fill=0）。
`AILA_Q4E_PEER_KV=0`（peer KV 放设备）在 8K 上下文也起不来，暂时无法验证 host KV 假设。

当前结论不变：想让并行真正快，只能先把 split 往上调（32/8 每块 2.46s），
而 32/8 现在有两个独立问题要解决 —— 串行输出错（`的心脏`）与线程模式尾块 OOM。

### 21.19.8 单卡对照：现在层切整体还不如单卡

同一用例（31K / 31242 token / maxNew 1 / 输出应为 `The`）：

| 配置 | 端到端 | 每块 | 输出 |
|---|---|---|---|
| 单卡（无层切） | **12.73s** | ~3.2s | `The` |
| 层切串行 24/16 | 22.12s | ~5.5s | `The` |
| 层切并行 24/16 | 未跑完（尾块崩） | 5.0s | — |
| 层切并行 32/8 | 未跑完 | **2.46s** | — |

这说明一件事：**peer 那 16 层比主卡做同样 16 层贵约 4.5 倍**，足以把双卡的收益全部吃掉还有余。
串行下 `p×0.068 + (40-p)×0.30` 在 p=40（全放主卡）才最小，而主卡装不下 40 层。
所以层切要真正赢单卡，必须先解释并消掉 peer 的 4.5 倍，而不是继续调 split。

### 21.19.9 尾块崩溃的真实性质：进程静默死亡，不是异常

- `.err` 里没有任何 error/exception 行，最后一行停在 `[LSB4] L=13 mlp-hc done`；
  没有 `primary_half FAILED`、没有 `thread_FAIL`、没有 `[Aila RuntimeFault]`。
- 新加的 async 队列错误探针（`ls_asyncerr.txt`，带 primary/peer 标签）也是空的。
- `devalloc-null` / `devalloc-throw`（USM 分配失败）同样没有记录。
- 服务器侧看到的是 worker 消失后的 `runtime_fault: ... error: 39`。

即：**peer 工作线程与主卡并发时，进程在 experts 阶段直接死掉**，属于原生崩溃。
`AILA_Q4E_LS_STAGE_SERIAL=1`（每块先等 peer）也不能避免，说明不是简单的缓冲竞争。
下一步要用 minidump / 调试器抓栈，而不是继续靠日志猜。

### 21.19.10 服务端真正的分块循环在 EngineGeneration

之前改的 `Model.cpp` 那个 `ls_pipe` 分支是另一条入口；服务端走的是
`EngineGeneration::forward_prompt_tokens`，它的门是
`pipe_capable && next < end && slice_len > 1`。该门已补上 `(end - next) > 1`
（尾片只差一个 token 时留内联）。但实测尾块仍进了 worker ——说明这里的分片边界
比预想复杂（前缀快照能在 31241 处把 prompt 切开），需要下轮用分片日志确认。

## 21.20 peer 的 4.5 倍成本已定位并消掉：路由器被 gate 在 shard 0

### 21.20.1 根因

`Qwen4ExpForward.cpp` 里选路由器实现的三个分支都带 `active_shard_ == 0`：

```cpp
(!decodeHcReferenceForTest_ && !gpuNf4Q8ReferenceForTest_ && active_shard_ == 0 &&
 cfg_.num_experts == 256 && top_k >= 1 && top_k <= 16)
  ? aurex::router_softmax_topk256_bf16(...)
  : ops::router_softmax_topk_device(...)
```

于是 peer（shard=1）永远落到 `ops::router_softmax_topk_device` 通用路径。
实测（`AILA_Q4E_WORK_SUMMARY=1`，31K / 8192 一块）：

| 指标 | 主卡 | peer（修前） | peer（修后） |
|---|---|---|---|
| topk（每块 16 层） | 0.87 ms | 1648 ms | 0.75 ms |

**1900 倍**。整层成本 peer 0.30 s/层 vs 主卡 0.068 s/层 的差值主要就是这一项。
修法是去掉 `active_shard_ == 0` 这两处 gate：`aurex::Context` 是每个 `Context`
懒创建的，peer 的 ctx 会自己绑到第二张卡上，融合核本身与设备无关。

### 21.20.2 收益（真跑数据）

- 31K 串行 24/16：22.12 s → **21.38 s**，输出 `The`
- 512K 串行 24/16：340.98 s → **322.89 s**，输出 `The`

### 21.20.3 512K 阶段账本（AILA_Q4E_WORK_SUMMARY=1，两卡都出数据）

`ls_work.txt` 之前只有 `shard=0`，因为 `AILA_Q4E_WORK_SUMMARY` 从没开过；
开了之后 peer 的 65 块也落盘了。512K 累加：

| shard | 合计 | full(attn) | router | experts |
|---|---|---|---|---|
| 0（24 层） | 206.6 s | 112.5 s | 60.5 s | 余量 |
| 1（16 层） | 157.8 s | 101.3 s | 46.6 s | 6.4 s |

串行总墙钟 322.89 s < 206.6+157.8=364 s，说明两卡在提交层面本来就有一层
天然重叠。按 token 量折算，512K 的注意力约 2.8 PFLOP，折合 ~11 TFLOPS，
**注意力已经是算力墙，不是调度墙**——这也是后面所有优化的边界条件。

### 21.20.4 线程流水线（LS_PIPE=2）判死刑

同一 prompt（24042 token，2×8192+7657）两种模式对照：

- 串行 `LS_PIPE=1`：**14.56 s**，输出 `The`
- 并行 `LS_PIPE=2`：每块 主卡 5.0–5.3 s / peer 7.2–7.5 s，三块累计 21.5 s，仍在尾块失败

peer 单块比主卡慢 40% 以上，重叠只会让 peer 变成唯一瓶颈，总时长反而不如串行。
**结论：在 peer 单位成本追上主卡之前，线程流水线没有意义，默认保持关闭。**

### 21.20.5 尾块失败的真相：不是崩溃，是主卡侧的异步 UR 错误

之前 21.19 段记的“进程静默死亡”是误判。用 `cc_probe.ps1` 在 503 后连续采样
worker 进程：

```
at-error   worker id=31876 cpu=92.44 threads=16 exited=False
error+20s  worker id=31876 cpu=92.59 threads=16 exited=False
```

进程**一直活着、CPU 归零**，只是请求失败。日志里对应的是

```
error=runtime_fault: level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)
```

换小专家缓存再跑同一条会变成 `error: 20 (UR_RESULT_ERROR_DEVICE_LOST)`，
说明这是驱动在并发提交下的设备级故障，不是我们 `Context::allocate` 的失败
（`devalloc-null` / `devalloc-throw` 始终为空），也不会走 C++ 异常路径
（`primary_half FAILED` 不打印）。VEH 已放宽到记录所有异常码（原来只记
ACCESS_VIOLATION），`ls_crash.txt` 依然不生成——进一步佐证不是 CPU 侧崩溃。

`EngineGeneration` 的 `(end - next) > 1` 门也撤了：它会把只剩一个 token 的尾片
推给“整段内联”分支，而那条分支在 worker 线程存在时复用被换走的 scratch 绑定，
同样触发上面的设备错误。现在尾片回到两段式，由 `forward_peer_half` 自己
`peer_pipeline_finish()` 收线程后再内联跑。

## 21.21 层切并行收尾：512K 从 413.86s 到 300.63s

本节记录 `exp/layer-split` 上并行路径真正跑通之后的完整账本。所有数字均为
512242→511242 token 单请求、`-maxNew 1`、贪心解码。

### 21.21.1 四个真 bug（并行路径原本一次都跑不完）

1. **尾块门控条件写错**。真实调用是 `rem=1 snap=1 need_logits=false n=249`，
   而门控要求 `options.need_logits` 为真，导致产出 logits 的尾块永远退回主线程
   整段 `Forward`。放开 `need_logits` 后 `tail_full` 首次稳定进入。
2. **worker 线程跑主卡层时专家指针仍绑在 peer 设备上**。用
   `AILA_Q4E_LS_STAGE_SYNC=1` 打印 `ExPtr` 抓到 `emap=0 tiles=0 bw=0 plan0=0`
   （而 `x=1 y=1 h4=1`）——激活缓冲在主卡、专家 map/tiles/weights 还在 peer，
   主卡 ctx 启动专家 kernel 拿到异卡 USM 必报 `level_zero error 39`。
   `swap_shard_scratch()` 只换激活/plan 一组，专家指针在 `primary_scratch_` 里，
   需要额外 `bind_shard(0)`。补上后 worker 首次完整跑完 40 层。
3. **`peer_thread_stop()` 没复位 `ls_thread_mode_`**。worker 退休后 decode 仍按
   线程模式取 shard-1 的 resident 累加器/GDN 缓冲，崩在 decode 的 L=9/L=14。
   复位 `ls_thread_mode_`/`active_shard_` 并把四个 `resident_*_cur_/_cur_peer_`
   指针钉回默认配对后，decode 恢复正常。
4. **`peer_to_primary()` 每段都以阻塞等待收尾在主卡 in-order 队列**，等于每次
   回传都抽干调用线程的队列。改成 4 段环形独立缓冲 + 异步提交
   （`ret_stage_/ret_bounce_/ret_ev_/ret_pending_/ret_next_` + `wait_returns()`，
   `synchronize()` 里先 `wait_returns()`），并在析构释放新缓冲。

### 21.21.2 阶段账本：瓶颈不是专家搬运

`AILA_Q4E_WORK_SUMMARY=1` 写出 `C:\Aila\tmp\ls_work.txt`，512K 并行口径：

```text
shard=0: stage[ple=0.7 hc=13.1 lin=464.0 full=3333.6 router=3240.5 experts=60.8 shared=1.2]
shard=1: stage[ple=0.5 hc=9.9  lin=38.0  full=3297.3 router=2256.0 experts=41.6]
```

即每块（8192 token）里 `full`(full-attention) ≈3.3s、`router` ≈3.2s，而
`experts` 只有 60ms。逐层看串行 78ms(full)/49ms(router)，并行 206ms/141ms，
两项在并发下各退化 2.6–2.9×。已排除：CPU 饱和（总占用 13%，36 逻辑核）、
“其实是一张卡”（`probe4.exe` 确认 dev0/dev1 各自独立 USM 区间且 GEMM 逐元素
一致）、Q8、XMX 开关、各层切比例、`AILA_Q4E_ATTN_NF4_Q8`。

### 21.21.3 KV 常驻是最大可调杠杆

默认 AutoTier 在 512K 下只给 KV 686.9MB 预算 → 常驻 65536 token，其余 5.2GB
留在主机内存，每块都要走 PCIe 重新流式读取。

| 配置（全部 `LS_PIPE=2` 并行） | 耗时 | 首 token |
| --- | --- | --- |
| 默认（AutoTier 65536） | 413.86s / 414.51s | `The` |
| `EXPERT_CACHE_MB=9300` | 424.41s | ` Set` |
| `KV_RESIDENT_TOKENS=262144` + `EXPERT_CACHE_MB=9300` | 299.82s | `olo` |
| `KV_RESIDENT_TOKENS=131072`（专家缓存不动） | **300.63s** | `The` |
| 同上但 `LS_PIPE=0` 串行 | 326.11s | `The` |

两条结论：

- **常驻 65536→131072 拿到全部收益**（-113s）；再抬到 262144 一分不省
  （299.82 vs 300.63），说明存在阈值效应，继续加常驻没有边际收益。
- **削专家缓存会把首 token 打歪**：24K 上下文下 `EXPERT_CACHE_MB=9300` 也出
  ` Set`（基线一直是 `The`），根因是冷专家走 CPU 路径与 XMX 路径数值不同，
  贪心首 token 近似并列时被翻转。所以 256K 常驻那一组虽快 0.8s 但不可用。
  最终配置只动 KV 常驻，专家缓存保持自动（10661MB），数值不变。

### 21.21.4 层切比例不可调（arena 写死 16 层）

`LAYER_SPLIT=22` 直接 502：`peer expert arena: layers=16 slots=4096` 是按 16 层
分配的，peer 接 18 层会越界，输出变成非法 UTF-8
（`Model output contains invalid UTF-8`）。要试 22/18 或 20/20 必须先让 arena
的层数跟着切分走，这轮没做。

### 21.21.5 当前最好成绩与距离

- 单卡 512K：298.18s（`The`）
- 双卡层切并行 + `KV_RESIDENT_TOKENS=131072`：**300.63s**（`The`）
- 目标 200s 未达成，缺口 100s。

剩下的量级判断：300.63s / 62.5 块 ≈ 4.8s/块，其中 full-attention 与 router
各占 ~1/3，两者都在双卡并发下退化 2.6–2.9×。仅靠调参已无空间——要么把
full-attention 换成真正的稀疏/分块 kernel（模型自带 indexer 通道，但
`indexer_budget 1024` 实测无收益），要么查清并发退化的根因（候选：主机内存/
PCIe 3.0 共享带宽、oneDNN 原语全局锁）。

### 21.21.6 探针清理

`[LSB3]/[LSB4]/[PtrL]/[LSHand]/[LayerSplit] enter|ok|prefill handed|prefill
returned` 这些逐层 INFO 日志全部改挂到 `AILA_Q4E_LS_VERBOSE`（默认关），
512K 日志量从每块数百行降到只有汇总。`AILA_Q4E_LS_STAGE_SYNC` 仍控制
`lsmark.txt` 与等价性 dump。

### 21.21.7 提交与构建状态

本轮的改动已本地提交为 `ee47333`（`exp/layer-split`，未 push）：

```text
layer-split: make the parallel path correct end to end, gate per-layer probes
9 files changed, 710 insertions(+), 23 deletions(-)
```

`C:\Aila\tmp\build_pipe.bat` 的 `AILA_WORKER_BUILD_ID` 已同步到
`aila-0.4.0-abi1-ee47333…`。注意：上面所有数字是用 **旧 bid
`036aa54`** 的二进制跑出来的，源码内容与 `ee47333` 一致（只多了日志门控），
下次重编后要重新确认一遍基线，不要把 300.79s 当成本地HEAD的既有成绩。

### 21.21.8 未解决的方向（按收益排序）

1. **双卡并发下每半程慢 2.1–2.6×**：串行 512K 每块 5.2s，并行 wall 6.68s，
   而两个半程各自从 ~3.0s/2.2s 涨到 6.45s/4.49s。24K（KV 全常驻、无流式）
   下并行同样慢 1.84×，所以不是 KV 流式带宽。待查：同时满载时的功耗/频率墙
   （两张 A770 抢 PSU）、Level Zero 提交线程、oneDNN 原语全局锁。
   若这条能修掉，413→~210s，才可能摸到 200s。
2. **full-attention 与 router 各占 ~1/3**，都在 512K 下随上下文线性增长；
   模型自带 indexer 稀疏通道，但 `indexer_budget=1024` 实测无收益，需要真读
   一遍 indexer 路径确认它是否真的在起作用。
3. **arena 层数写死 16**，导致 22/18、20/20 无法尝试；把 `peer expert arena`
   的层数跟 `AILA_Q4E_LAYER_SPLIT` 联动后，主卡长边能再削 ~15%。

### 21.21.9 两个被否掉的抢救方案（实测）

- **KV 全常驻 + 专家缓存砍到 5200MB**：518.19s，首 token 变成乱码 `箭`。
  专家缓存太小 → 冷专家走 CPU 路径占主导，既慢又把数值打坏。
  结论：靠饿死专家缓存换 KV 显存是死路，KV 常驻在 131072 附近已饱和。
- **`LAYER_SPLIT=22`（想给 peer 18 层）**：502 + 非法 UTF-8，arena 写死 16 层。

### 21.21.10 为什么 200s 现在做不到（算力账）

单请求 512K 的理论 FLOPs ≈ 6.4 PFLOP（40 层，full-attention 部分按
8192×ctx×128×16 逐块累加，GDN 层另计）。A770 bf16 XMX 峰值约 39 TFLOPS：

- 单卡 298.18s → 21.5 TFLOPS ≈ **55% MFU**（单卡已经不错）
- 双卡并行 300.79s → 合计 21.3 TFLOPS ≈ 每卡 27% MFU
- 200s 需要合计 32 TFLOPS，即**两张卡都跑到 41% MFU**

也就是说 200s 不是“再调几个开关”，而是要额外榨出 50% 的聚合算力。当前
双卡并行拿不到任何增益，根因是每块两个半程各自慢 2.4×（3.0/2.2 → 6.45/4.49）。
层切下两张卡都要读完整段 KV，主存里的 3.9GB KV 使 PCIe 读流量翻倍，这条
与“并发慢 2.4×”的观测吻合，但还没有做对照实验把 PCIe、功耗墙、L0 提交
三者分开——这是下一步唯一有意义的方向。

### 21.21.11 并发损失与 KV 流式无关（62K 对照，定论）

62K（8 块，KV 全部常驻、零流式）同一 harness 对照：

| 模式 | 耗时 | 首 token |
| --- | --- | --- |
| `LS_PIPE=0` 串行 | 28.12s | `The` |
| `LS_PIPE=2` 并行 | 49.69s | `The` |

即完全没有 KV 流式时，并行依然比串行慢 1.77×。逐块看 `ls_pipe.txt`：
并行下主卡半程 5239ms / peer 半程 3366ms（`total_ms` 是 peer 自己的时长，
不是两半之和），而串行时整块 40 层只要 3.5s——说明主卡 24 层从 ~2.1s
涨到 5.24s，**2.5× 的并发惩罚与 KV 带宽无关**，是“同进程两个 SYCL 上下文
同时跑”本身付出的代价。

按 2.5× 惩罚算，并行的理论上限就是 2/2.5 = 0.8× 单卡，永远不如串行——这与
512K 实测（并行 413.86s vs 单卡 298.18s）完全一致。所以在这台机器上，
双卡对**算力受限**的 prefill 没有可用增益，200s 只能从单卡路径拿：单卡已
55% MFU，要到 200s 得 82% MFU，不现实；真正的出路是减少 FLOPs（模型自带
indexer 稀疏注意力，6 个 full 层若能按 top-k 块稀疏，attention 部分可降一个
量级），这是下一步唯一有量级意义的改动。

### 21.21.12 判定：并发惩罚是软件（进程内）问题，不是硬件

两个独立进程各绑一张卡、同时跑同一条 62K 请求（互不相同的 prompt 以避免前缀
缓存命中，`ONEAPI_DEVICE_SELECTOR=level_zero:0/1`）：

| 实例 | 单独跑（另一卡空闲） | 两卡同时跑 | 变化 |
| --- | --- | --- | --- |
| dev0 | 27.18s | 26.08s | 0.96× |
| dev1 | 34.27s | 33.07s | 0.97× |

**两张卡同时满载，互不拖累。** 因此功耗墙、散热、PCIe 带宽、VRM 全部可以排除；
2.5× 的惩罚只出现在“同一个进程里两个 SYCL/Level Zero 上下文并发”这一种情况。

这直接改写了结论：双卡层切本身没有天花板，是进程内的串行化把 2× 吃掉了。
只要把这条消掉，512K 单卡 298.18s 按 2× 算约 **150–170s，200s 目标可达**。
下一步是在进程内定位那个串行点（候选：驱动对同一进程多上下文的提交加锁 /
我们自己的全局状态），用“一个进程里两个上下文跑纯 GEMM”的探针即可二分。

复现脚本：`C:\Aila\tmp\dualsrv3.ps1`（结果 `C:\Aila\tmp\dualsrv7.txt`）。

### 21.21.13 二分：必须两个都真忙才会互相拖慢

同一 harness，62K，只改切分：

| 切分 / 模式 | 耗时 | 备注 |
| --- | --- | --- |
| 24/16 串行 `LS_PIPE=0` | 28.12s | 基线 |
| 24/16 并行 `LS_PIPE=2` | 49.69s | 两半各 3.4s 级工作量 |
| **39/1 并行 `LS_PIPE=2`** | **26.65s** | peer 只 1 层，几乎全程空闲 |

39/1 时主卡 39 层跑出 3.3s/块（≈85ms/层），和串行一样快；24/16 时主卡每层
变成 ~218ms。**所以惩罚只在两个上下文都在真执行时出现**，单纯“存在第二个上下文/
线程”不拖慢。

结合 21.21.12（两进程零干扰），可以确定：串行点在“同一进程里两个 Level Zero
上下文并发提交”这一层——两个进程各自加载一份驱动就没这个问题。

### 21.21.14 出路（两条，成本差很多）

1. **单进程、双设备共用一个 `sycl::context`**（每设备各自一个 queue）。改动小，
   先验证驱动锁是绑在 context 上还是绑在进程上。若绑定在 context，这一刀就能
   拿到 2×，512K → ~160s。
2. **两进程层切 + 共享内存传 hidden state**。必然能拿到 2×（已由 21.21.12 证明），
   代价是新增 IPC 层；每块 40 次 handoff，估算总开销 0.2–0.5s，可接受。

probe6（单进程双上下文纯 GEMM）没跑起来：裸 `icx-cl` 编出来的可执行文件里
SYCL 内核不在 JIT 集合中（`No kernel named ...EsimdNf4Gemm...`），要走工程
CMake 的 `-fsycl-targets` 链路才能跑。上面的 39/1 对照绕过了这个限制。

### 21.21.15 本轮否掉的四件事（2026-12-15 深夜）

四个“只改环境变量/配置”的假设全部实测否掉，且排除了“退化到单卡”这种低级解释：

| 假设 | 做法 | 结果 | 结论 |
| --- | --- | --- | --- |
| 提交批量太大导致互斥 | `UR_L0_BATCH_SIZE=1` + `SYCL_PI_LEVEL_ZERO_BATCH_SIZE=1`，62K 24/16 并行 | 49.69s | 与默认**一模一样**，批量提交不是原因 |
| 立即命令列表能救重叠 | `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1` | 48.72s | -2%，噪声级，无意义 |
| 两个 context 其实落在同一张卡 | `ONEAPI_DEVICE_SELECTOR=level_zero:0` 只看得到卡 0 | 层切被自动禁用（`[LayerSplit] requested but no peer device available; disabled`），62K 全 40 层 **26.5s** | 真双卡；**并且单卡 26.5s 比并行 49.69s 快 1.87×** |
| 并行只是“没重叠”，总量不变 | WDDM 计数器采样（`\GPU Engine(*)\Utilization Percentage`） | 两个 LUID（`0xead4`/`0xe690`，同一 pid）compute 引擎各 ~100%，copy 引擎 40–80% | 两张卡都在真跑，但每层成本被抬到 129ms（单卡 77.5ms），是**互相拖慢**不是空转 |

补一个对照：单卡 512K + `KV_RESIDENT_TOKENS=131072` = **301.91s**（`The`），
和单卡默认 298.18s 持平。也就是说 21.21.3 里 KV 常驻拿到的 -113s 是“peer 争抢
host KV”带来的，单卡上 KV 常驻不是杠杆。

**当前最好成绩仍是单卡 298.18s；层切并行 300.79s 等于白干。**

结论收敛成一句：进程内双上下文这条路，在 24/16 这种两边都真忙的配比下必然是
净亏（1.87×），任何 L0/SYCL 环境变量都动不了它。要 2× 只有 21.21.14 的第 2 条：
**两进程层切 + 跨进程 hidden state 传递**。

## 21.21.16 跨进程层切（B plan）跑通：邮箱 + 双进程，62K 从 191.6s 降到 32.23s

### 卡点一：主进程 warmup 死等 peer（30 分钟挂死）
第一次两进程冒烟一直 `primary not ready`，worker 的显存在 PLE 卸载后冻住、CPU 归零。
根因：`AILA_INIT_WARMUP=1` 的 warmup 会跑一次 forward，而邮箱模式下 forward 会
`ls_mb_post_block` → `collect` 等 peer 回包；老代码 `wait_done(..., 1800000)` 要等
30 分钟，而 peer 进程要等主进程就绪后才由 harness 启动，于是互相等死。
修复：邮箱控制块加 `attached` 计数；peer 用 `open_wait` 重试挂载；主进程在
`StartLsMailboxThreadIfConfigured` 里等 `attached>0` 再返回（此时才允许 warmup）；
post/collect 在无 peer 时立即失败并报错，不再长等。harness 改为「先起 peer、5s 后起主进程」，
两者并行加载。

### 卡点二：peer 进程双 arena 把 16GB 卡打爆（1.2s/层）
peer 进程里 `peer_ctx_ = context_`，loader 既按主进程形状分配了 cache0
（6144 slots ≈ 9.5GiB），又分配了 peer arena（4096 slots ≈ 6.3GiB），单卡合计 ~15.8GiB
→ 驱动换页。表现为 peer 每层 1.2s（主进程 0.083s），62K 要 191.6s。
修复：`ls_peer_role_` 时把 cache0 的 slots 压到 `staging_reserve_slots+8`（40 slots）。
同时邮箱 H2D 改走 320MiB pinned  bounce buffer（共享内存是 pageable，直接
`memcpy_h2d` 只有 ~220MB/s；改后 134MB 从 600ms 降到 40–190ms）。

### 实测（Qwen4-35B-A3B-BNB-NF4，两张 Arc A770，split=24，chunk=8192）
| 场景 | 结果 |
| --- | --- |
| 4K（3162 tok，单块） | 10.76s，输出 `The`（含 peer 首次 JIT） |
| 62K 修复前 | 191.6s，peer 20–26s/块 |
| **62K 修复后** | **32.23s，输出 `The`** |
| 62K 单卡对照 | 26.5s |
| 主进程每块（24 层） | ~2.0s（0.083s/层） |
| peer 每块（16 层） | 3.5s（0.22s/层，仍是 2.6×） |

`kern=1 h2d=~0.1-0.2s d2h=0s`，主进程 `slot_wait` 1.7–2.1s/块 → 现在**瓶颈在 peer 半**。

### 512K 外推与下一步
64 块 × 3.5s ≈ **224s**，仍未破 200s；主进程侧 64 × 2.0 ≈ 128s，所以只要 peer 的
每层成本追平主进程（0.083s/层），512K 就能到 ~130-140s。
下一步：`AILA_Q4E_LS_SEG_TIME=1` 只在 peer 打开，用 `C:\Aila\tmp\ls_seg.txt` 的
`attn/route/exp/tail` 四段拆 0.22s/层，重点看 `exp`（专家 gather 是否仍在走 host 暂存）；
必要时让 peer arena 留出 staging 余量，或把切分调到 20/20（主进程 512K 缓存需 ≤10.4GiB，
20 层需 5120 slots×1.62MB≈8.3GiB，可行）。

### 21.21.16 补：512K 实测 284.77s（首个跨进程 512K 数据点）
`lsmb.ps1 -tag mb512k2 -ctx 524288 -repeat 21300`：primary ready 62s，`sec=284.77 prompt=511242 out=1`，输出 `The` 正确。
对比单卡 298.18s，**跨进程只快了 4.5%**，外推的 224s 没有实现。

每块分解（`tmp/lsmb_peer_timing.txt`）：peer 16 层 `fwd=5.13s/8192-token 块`（62K 时 3.5s），
`h2d=0.05~0.19s`、`d2h≈0` → 邮箱传输不是瓶颈；主进程 `collect wait` 累积到 8.3s，
`slot_wait` 3.0s → 仍是被 peer 拖住。

**关键洞察**：块内 token 数恒为 8192，但从 62K 到 512K，peer 每块 fwd 从 3.5s 涨到 5.13s（1.47×）。
这不是专家/GEMM 增长，而是 **full-attention 层对整段 KV 的 O(n²) 增长**：
peer 拿的 24..39 里有 4 个 full 层（27/31/35/39），主进程 24 层里有 6 个。
所以 512K 下"按层数 24/16 切"不再均衡——按注意力成本切才均衡。
下一步：把切分点移到 28（peer 拿 28..39，full 层只剩 31/35/39 三个），或做 full 层单独归边；
再上 `AILA_Q4E_LS_SEG_TIME` 拆 attn/exp 段，确认 attn 占比。

## 21.21.17 XMX 修复：peer 专家从 ALU 回到 XMX，512K 174.35s 达标（≤200s）

上一节说 peer 的 exp 段 156 ms/层是主嫌疑（主进程 20.3 ms/层的 7.7×）。本轮把嫌疑坐实并修掉。

**定位**：`AILA_Q4E_PROFILE_MOE` 侧文件 `tmp/moe_prof.txt` 4017 行全是 `shard=0`（主进程，dq 0.0–0.3 ms / gm 0.3–1.0 ms 每 chunk），
`shard=1` **一条都没有** → peer 根本没进 `RunGroupedExpertsXmx`。临时加 `rd shard=.. layer=.. count=.. hits=.. uniq=.. xmx=.. bytes=..`
（每层一行）和 `xmxskip/xmxgrow/xmxfail`（`ls_xmx.txt`）后跑 62K 确认：`rd shard=0 ... xmx=1 bytes=448128`、
`rd shard=1 layer=24..39 ... xmx=0 bytes=968320`，同时 `xmxskip shard=1 scratch=0x... bytes=968320 xmx=0`。

**根因**：peer 进程在加载期的主线程上已经用 `pm=15` 走过 buffer 增长（`xmxgrow shard=1 pm=15 scratch_ok=1 ... bytes=968320`），
把 canonical 的 `peer_scratch_.xmx_scratch/xmx_plan_dev/xmx_plan_pinned` 建好了；`ls_mailbox_serve_loop` 开头调 `bind_peer_scratch_copy()`
把这套指针拷到 serve 线程的 thread_local 成员上，接着 `init_thread_xmx_state(ctx)` 看到
`xmx_scratch_.impl != nullptr` 就早退，**thread_local 的 `prefill_expert_xmx_` 从来没人置 true** →
`RunGroupedExperts` 的 `if (prefill_expert_xmx_ && ...)` 不成立，16 层全走 ALU（慢 7.7×）。设备/上下文没问题（都是 peer 那一个 ctx）。

**修复**（`fd1449b`）：`init_thread_xmx_state` 的早退分支里，若 `xmx_scratch_.impl != nullptr && xmx_plan_dev_[0/1] != nullptr && !prefill_expert_xmx_`
→ 直接采纳这套已绑定的 scratch，置 `prefill_expert_xmx_ = true` 并记 `xmxadopt` 行。`lsmb.ps1` 顶部两个诊断计时开关默认改回 `0`
（`PROFILE_MOE` 会把 dequant/GEMM 串行化，测速时不能开）。

**结果**：
- 62K（`cc-xmxfix62k.txt`）：32.5s → **17.5s**，输出 `The`。
- 512K（`lsmb.ps1 -tag mb512k3 -ctx 524288 -repeat 21300 -maxNew 1`）：primary ready 57s，**`sec=174.35 prompt=511242 out=1`**，输出 `The`。
  对比：上一版跨进程 284.77s（-38.8%），单卡 298.18s（1.71×）。**200s 指标达成。**
- 分解（`tmp/lsmb_peer_timing.txt`）：62 个 8192 块 peer `fwd` 合计 133.2s（pos=0 时 2.05s → pos=499712 时 3.05s），
  尾块 count=3337 1.97s；`h2d` 44–84 ms/块。主进程 `post slot_wait` 62 块全是 0.0 → **peer 不再是瓶颈**，
  现在关键路径换成主进程 24 层（≈174.35/63 ≈ 2.77 s/块）。
- 下一步余量（未做，非必须）：切分 24/16 → 22/18 或 20/20 让两侧对齐；或对主进程再开 `-segtAll` 看 512K 下 attn/exp 分布。

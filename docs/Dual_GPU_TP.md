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
python C:\Aila\src\dual_bench.py 8080 300 C:\Aila\src\dual-pair.json pair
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

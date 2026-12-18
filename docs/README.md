# 文档索引 / Documentation Index

本目录保存 Aila 各子系统的设计说明、接口文档与性能参考。新增或修改功能时，优先更新对应的权威文档，不新增按日期堆叠的实验日记。

## 双卡按层切与 Qwen4

| 文档 | 内容 |
|---|---|
| [Dual_GPU_TP.md](Dual_GPU_TP.md) | 2 × Arc A770 双进程按层切改造笔记、共享内存邮箱、512K/1M 性能与正确性验证底账 |
| [Qwen4Exp_A770.md](Qwen4Exp_A770.md) | `Qwen4Exp`（Qwen4-35B-A3B / Qwen3.8-Flash-Next）架构与性能权威参考 |
| [perf-tuning.md](perf-tuning.md) | 性能调优指南 |
| [Environment_Variables.md](Environment_Variables.md) | 环境变量权威登记表 |
| [runtime-memory.md](runtime-memory.md) | 运行时显存 / 内存分配快照 |

## HTTP/SSE 服务与调度

| 文档 | 内容 |
|---|---|
| [inference-server.md](inference-server.md) | C++ 多模态 HTTP/SSE 服务接口与配置 |
| [inference-ipc-v2.md](inference-ipc-v2.md) | 共享推理 IPC v2 协议 |
| [inference-ipc-v2-implementation.md](inference-ipc-v2-implementation.md) | IPC v2 独立 Worker 实现说明 |
| [continuous-batching.md](continuous-batching.md) | 连续 decode 合批 |
| [scheduler.md](scheduler.md) | Token 请求调度器 |
| [shared-sessions.md](shared-sessions.md) | 共享模型文本会话 |
| [qwen35-shared-sessions.md](qwen35-shared-sessions.md) | Qwen3.5 Hybrid 共享文本会话 |
| [legacy-text-adapter.md](legacy-text-adapter.md) | 旧文本 C ABI 的共享会话适配 |
| [thinking-budget.md](thinking-budget.md) | 请求级 thinking budget |
| [Chat_Formatting.md](Chat_Formatting.md) | 对话模板与格式化说明 |

## C API

| 文档 | 内容 |
|---|---|
| [C_API.md](C_API.md) | Aila C API 使用与 ABI 说明 |
| [async-c-api.md](async-c-api.md) | 异步 token C ABI |

## 观测、验证与性能基线

| 文档 | 内容 |
|---|---|
| [execution-resources.md](execution-resources.md) | 执行资源与分配额度 |
| [execution-tracing.md](execution-tracing.md) | 执行阶段持久记录 |
| [service-baselines.md](service-baselines.md) | 服务性能基线与生命周期测量 |

## 其他模型与平台

| 文档 | 内容 |
|---|---|
| [DiffusionGemma_A770_Handoff.md](DiffusionGemma_A770_Handoff.md) | DiffusionGemma-26B-A4B 在 Arc A770 上的接入与交接说明 |
| [YOLO26.md](YOLO26.md) | YOLO26 权重准备与验证 |
| [Linux-A770.md](Linux-A770.md) | Linux + Arc A770 原生 Qwen4 推理 |
| [Linux-chat-server.md](Linux-chat-server.md) | Linux HTTP/SSE 服务 |

## 回到仓库根目录

- [README.md](../README.md)（English） / [README_zh.md](../README_zh.md)（简体中文）
- [tools/layer-split/README.md](../tools/layer-split/README.md)：双卡层切复现与压测脚本
- [AGENTS.md](../AGENTS.md)：开发约定、构建与验证门禁
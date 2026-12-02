---
title: "多智能体框架怎么选？LangGraph 与 AutoGen 全面对比（收藏版）"
url: "https://demo-farm.local/repost/1234"
published_at: "2026-11-12"
source_type: aggregator
tier: D
author: 未署名转载
tags: [langgraph, autogen, 对比, 生产环境]
---

我们在两个内部项目里分别用了 LangGraph 和 AutoGen，下面是对比。

| 维度 | LangGraph | AutoGen |
| --- | --- | --- |
| 流程控制 | 显式图，边与条件边可读性强 | 依赖对话轮次，流程隐式 |
| 持久化 | 内置 checkpointer，断点恢复开箱可用 | 需要自己接存储 |
| 人工审批 | interrupt + update_state | 用 UserProxyAgent 模拟 |
| 代码执行 | 需自己接沙箱 | 官方 Docker 执行器 |
| 调试 | 每个超级步骤可回放 | 主要看对话日志 |

结论：如果业务流程是确定的、需要断点恢复与人工审批，选 LangGraph 更省事；如果核心诉求是让多个 Agent 自由讨论、需要代码执行能力，AutoGen 上手更快。两个都不适合直接承担高并发在线服务，中间要加队列与限流。

我们线上踩过的坑：LangGraph 的检查点表半年涨到 400 GB，必须做 TTL 归档；AutoGen 的群聊在 4 个 Agent 时出现过发言权死循环，需要强制最大轮次。

成本上，同样的任务 LangGraph 方案平均 3.2 次模型调用，AutoGen 方案 6.8 次，主要差在讨论轮次。

关注公众号，回复「资料」免费领取 30G AI 学习大礼包，点击查看详情。

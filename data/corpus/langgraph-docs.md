---
title: "LangGraph 官方文档：持久化、检查点与人工介入"
url: "https://demo-langgraph.local/docs/persistence"
published_at: "2026-10-18"
source_type: official
tier: A
author: LangChain 文档组
tags: [langgraph, 编排, 状态机, 生产环境]
---

LangGraph 把 Agent 流程建模为带状态的有向图。图由节点（节点函数）与边（普通边、条件边）组成，状态对象在节点之间传递，每个节点返回增量更新。

持久化通过 checkpointer 实现。官方提供 PostgresSaver 与 SqliteSaver 两种实现，编译图时传入 checkpointer 即可按 thread_id 保存每个超级步骤的快照。恢复时使用相同的 thread_id 调用，图会从最后一次成功的检查点继续执行，已经完成的节点不会重复调用。

人工介入（human-in-the-loop）依赖两个机制：interrupt() 在节点内部主动挂起流程并等待外部输入；update_state() 允许外部修改状态后再恢复。典型用法是在工具调用前插入审批节点，把待审批的动作写入状态，等待业务系统回填决定。

在生产环境需要注意三点。第一，检查点表会随对话量线性增长，需要按 thread_id 定期归档。第二，节点内部的重试要有总预算，否则单个慢节点会耗尽整体超时。第三，子图（subgraph）用于拆分复杂流程，子图与父图共用同一个 checkpointer，状态命名空间需要显式区分。

官方基准测试显示，启用 Postgres 检查点后单次超级步骤的状态写入开销约为 8 至 15 毫秒，在 50 QPS 以内可以接受。

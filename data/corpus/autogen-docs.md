---
title: "AutoGen 官方文档：AgentChat 与多智能体协作"
url: "https://demo-autogen.local/docs/agentchat"
published_at: "2026-09-02"
source_type: official
tier: A
author: Microsoft Research
tags: [autogen, 多智能体, agentchat]
---

AutoGen 0.4 之后进行了架构重写，分为 core 与 agentchat 两层。core 提供事件驱动的消息运行时，agentchat 提供更高层的对话式 Agent 抽象，包括 AssistantAgent、UserProxyAgent 与 GroupChat。

典型的多智能体协作模式有三类：

1. 两方对话：一个负责推理的 AssistantAgent 与一个负责执行工具或人类输入的代理配对，通过终止条件结束。
2. 群聊（GroupChat）：由 GroupChatManager 按规则选择下一个发言者，支持轮询、自动选择与自定义选择函数。
3. 图编排：使用 Swarm 或 Selector 模式把 Agent 组织成有向图，适合流程确定的业务场景。

代码执行是 AutoGen 的强项，官方提供 LocalCommandLineCodeExecutor 与 DockerCommandLineCodeExecutor，后者把执行环境隔离在容器内，适合不受信任的代码。文档明确提示：本地执行器不适合生产环境。

在可观测性方面，AutoGen 支持 OpenTelemetry 导出，可以记录每次消息往返与工具调用耗时。官方建议为每个会话设置 token 上限与最大轮次，避免 Agent 之间无限互相回复。

AutoGen 本身不提供持久化与断点恢复，长流程需要开发者自行把会话历史写入外部存储。

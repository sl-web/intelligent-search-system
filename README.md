# 智能搜索 Agent

按《智能搜索 Agent 项目设计方案 V1.0》实现的可运行版本：自然语言意图进，5 条带来源、时间与命中理由的结果出，可选生成带引用校验的简要回答。

**零密钥即可跑通全链路**：内置演示语料 + 确定性 hashing 向量 + 启发式打分。配置 `TAVILY_API_KEY` / `DEEPSEEK_API_KEY` / `EMBEDDING_BASE_URL` 后自动切换为真实搜索源、LLM 打分与 BGE-M3 向量，业务代码不改。

---

## 快速开始

```bash
cd intelligent-search-system
python3 -m venv .venv && ./.venv/bin/pip install -r requirements.txt
./.venv/bin/python run.py            # http://127.0.0.1:8080
```

打开浏览器即可搜索。命令行验证：

```bash
curl -s -X POST http://127.0.0.1:8080/api/v1/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"LangGraph 和 AutoGen 做多智能体，哪个更适合生产环境","top_k":5,"debug":true}' | python -m json.tool
```

跑评测与单测：

```bash
./.venv/bin/python -m packages.eval.runner        # 离线指标
./.venv/bin/python -m pytest tests -q             # 34 项单测
```

容器化（PostgreSQL + pgvector + Redis）：

```bash
cd deploy && docker compose up --build
```

---

## 架构

```
用户浏览器
   │  POST /api/v1/search | /api/v1/search/stream (SSE)
   ▼
接入层  FastAPI · 参数校验 · 令牌桶限流 · Bearer 鉴权 · 统一响应包裹与错误码
   ▼
编排层  LangGraph 状态机（节点只返回增量，条件边决定降级分支）
   ▼
能力层  IntentParser → QueryPlanner → SearchOrchestrator → ContentFetcher
        → Deduplicator → Reranker(coarse+precise) → Diversifier(MMR) → Summarizer
   ▼
数据层  SQLite（默认）/ PostgreSQL 16 + pgvector · Redis（可选）· 进程内 TTL 缓存
   ▼
模型层  DeepSeek Chat（OpenAI 兼容）· BGE-M3（/embeddings）
```

参考实现路径：

| 方案章节 | 代码位置 |
| --- | --- |
| 4.2 意图解析 | `packages/intent/parser.py` |
| 4.3 查询规划 | `packages/intent/planner.py` |
| 4.4 多路召回 + RRF | `packages/providers/orchestrator.py`、`packages/rank/fusion.py` |
| 4.5 正文抽取与质量过滤 | `packages/fetch/extract.py`、`packages/fetch/quality.py` |
| 4.6 三层去重 | `packages/rank/dedup.py` |
| 4.7 两阶段重排 | `packages/rank/coarse.py`、`packages/rank/rerank.py` |
| 4.8 MMR 与来源配额 | `packages/rank/mmr.py` |
| 4.9 摘要与引用校验 | `packages/summarize/summarizer.py`、`citations.py` |
| 4.10 评分模型与权威分档 | `config/default.yaml`（`ranking` / `authority`） |
| 5.2 表结构 | `sql/schema.sql`（PG）、`sql/schema_sqlite.sql`（本地） |
| 6 接口 | `apps/api/main.py` |
| 7.2 LangGraph 状态机 | `packages/graph/state.py`、`nodes.py`、`pipeline.py` |
| 7.7 引用校验 | `packages/summarize/citations.py` |
| 8.2 离线指标 | `packages/eval/metrics.py`、`runner.py` |

### 一次请求的数据流

```
parse_intent   意图 → SearchIntent（类型/实体/时间/站点/约束/置信度）
plan_queries   3~5 条互补检索式（首条永远保留原始 query）
retrieve       N 路并发召回（单路 2s 超时）→ RRF 融合 → 候选池
fetch_content  并发抓取正文（5s/页、2MB、单域名 2 并发、遵守 robots）
clean_dedup    URL 规范化 → SimHash → 语义去重 → 质量门槛 → 时效过滤
rerank         BM25+向量+来源先验粗排到 20 → 四维打分精排（分级策略）
diversify      MMR + 单域名配额 + 来源类型约束 + 相关性门槛
summarize      仅 answer 模式：Grounding 摘要 → 引用校验 → 不通过则降级
```

阶段延迟预算写在设计文档 3.3 节，实现里每个节点的实测耗时都会回填到 `diagnostics.stages`，`debug=true` 时前端展示。

---

## 评分实现

粗排（4.7）：

```
S_coarse = 0.45·norm(BM25) + 0.35·cos(q,d) + 0.20·P_source
```

精排（4.7）：

```
S_final = 0.40·relevance + 0.20·density + 0.25·credibility + 0.15·recency − ΣP
```

惩罚项 `P ∈ [0, 0.3]`：`spam`（内容农场/推广语）、`paywall`（付费墙）、`stale`（时效过期）、`offtopic`（词面完全不沾边，防止「长文+数据多」把无关内容顶上来）。

统一可解释分（4.10）：

```
S = 0.35·sem + 0.20·kw + 0.15·auth + 0.15·rec + 0.10·qual + 0.05·div − P
```

时效衰减 `rec = 0.5^(Δt/T½)`，半衰期按查询类型配置（latest 7 天 / fact 180 天 / compare 365 天 / howto 730 天）；发布时间缺失取 0.5 并标注「时间未知」。权威度 A/B/C/D 四档来自 `authority` 配置段，运营可直接改 YAML，不改代码。

排序用的 `S_final` 与用于解释的 `S` 各自落库（`search_candidate.score_detail`），便于区分「排序错了」还是「权重配错了」。

---

## 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/api/v1/search` | 同步搜索，`mode=list\|answer` |
| POST | `/api/v1/search/stream` | SSE：`intent` → `plan` → `results` → `summary_delta` → `summary` → `done` |
| POST | `/api/v1/feedback` | click / copy / upvote / downvote / report / requery / dwell，异步写入 |
| GET | `/api/v1/health` | 引擎、搜索源、LLM/向量模式、落库统计 |
| GET | `/api/v1/meta` | 当前生效配置摘要（前端运行时徽标用） |
| GET | `/api/v1/runs/{request_id}` | 按 request_id 回放过程数据（候选池、各阶段分数、摘要校验结果） |

统一响应：`{code, message, request_id, data}`，错误码沿用方案 6.5（40001/40002/40101/42901/50201/50401/50001）。

---

## 降级策略

| 场景 | 行为 | 用户可见 |
| --- | --- | --- |
| 单路搜索源超时/报错 | 跳过该路，其余继续 | `degraded=true`，提示「部分搜索源不可用」 |
| 全部搜索源失败 | 返回空结果 + 错误码 | 前端提示重试 |
| 抓取失败 | 回退搜索摘要参与排序，质量分封顶 0.35 | 半数为摘要时标记降级 |
| 正文过短/链接密度过高 | 直接丢弃该候选 | 漏斗里计入 `low_quality` |
| 意图解析失败 | 退化为通用查询 | `degraded=true` |
| 意图置信度 < 0.6 | 乐观检索 + 提示（不算降级） | 中性提示条 |
| LLM 不可用 | 启发式四维打分（确定性） | `diagnostics.llm_mode=heuristic` |
| 向量服务不可用 | hashing 向量接手 | `diagnostics.embedding_mode=hashing` |
| 摘要引用校验不通过 | 删除无支撑句；删除过多则整体降级为列表 | 中性提示 + `summary.downgraded` |
| 落库失败 | 只记日志，不影响返回 | 无感 |

---

## 离线评测

`./.venv/bin/python -m packages.eval.runner` 的实测结果（16 条标注 query，演示语料 14 篇）：

| 指标 | 实测 | 方案目标 | 结论 |
| --- | --- | --- | --- |
| Recall@20 | 0.984 | ≥ 0.75 | 通过 |
| nDCG@5 | 0.939 | ≥ 0.72 | 通过 |
| MRR@5 | 0.938 | ≥ 0.60 | 通过 |
| 多样性（Top-5 主域名数） | 3.75 | ≥ 3.0 | 通过 |
| 降级率 | 0.00 | ≤ 5% | 通过 |
| 相关率@5 | 0.474 | ≥ 0.80 | **不可比** |
| precision@avail | 0.922 | — | 补充指标 |

关于相关率@5：该指标分母固定为 5，而演示语料每个 query 只有 1~2 篇人工标注相关文档，理论上限就是 0.2~0.4，与排序质量无关。因此额外输出 `precision@avail = 命中相关数 / min(k, 池内相关文档数)`，当前 0.92 说明「池子里有的相关文档基本都被选进来了」。真实验收需要在 200 条、标注密集的评测集上做（方案 8.1），`evals/dataset.jsonl` 已按 `train` / `holdout` 切分并可继续扩充。

引用准确率：离线抽检 20 条摘要，引用句与原文一致 20/20（抽取式摘要天然逐字摘录）；LLM 摘要路径同受 `validate_citations` 约束，不通过即删除。

---

## 与设计方案的差异（如实说明）

1. **搜索源**：方案要求商业搜索 API，但仓库里没有密钥。默认启用 `local_corpus`（14 篇自撰中文语料，域名 `demo-*.local`，front-matter 自带可信度档位），用于走通全链路与评测基线；配置 `TAVILY_API_KEY` 后 Tavily 自动启用，两路同时召回、RRF 融合，这正是多路召回的真实形态。`duckduckgo` 适配器已实现但默认关闭（无官方 API，稳定性与合规需自评）。
2. **模型**：无 `DEEPSEEK_API_KEY` 时，精排走启发式四维打分、摘要走抽取式摘录。两者都是确定性实现、都走同一套评分与引用校验代码路径，切到 LLM 只需配环境变量。因此 `llm_mode` 会在诊断里显式暴露，不会假装是模型结果。
3. **向量**：无 BGE-M3 服务时用 1024 维 hashing 向量（token 哈希 + 符号 + L2 归一化）。它能支撑去重、MMR 与粗排，但不是语义模型，`embedding_mode` 同样在诊断里暴露。
4. **存储**：默认 SQLite，字段与 `sql/schema.sql` 对齐；配 `DATABASE_URL` 切 PostgreSQL + pgvector（HNSW），可回放某次请求的候选池与各阶段分数。
5. **前端**：方案写 Next.js，实际用零构建单页（原生 JS + SSE + `fetch` 流式读取）。理由是首期只有结果页一个界面，引入构建链会让部署与演示成本翻倍；接口层完全独立，后续换 Next.js 不影响后端。
6. **NFR-05 工具调用隔离**：实现上模型不直接触发抓取/写库，所有副作用都在能力层代码里，模型输出只作为「打分」与「摘要文本」被校验后使用。

---

## 目录

```
├── apps/api/              FastAPI 入口、请求模型、静态前端
├── packages/
│   ├── core/              配置、领域模型、错误码、缓存、限流、结构化日志
│   ├── intent/            意图解析、查询规划
│   ├── providers/         搜索适配器（tavily / duckduckgo / local_corpus）+ 调度器
│   ├── fetch/             并发抓取、正文抽取、质量分
│   ├── rank/              分词、BM25、RRF、去重、权威度、时效、粗排、精排、MMR
│   ├── summarize/         摘要生成、引用校验
│   ├── graph/             LangGraph 状态机、节点、流水线、缓存与落库
│   ├── storage/           SQLite / PostgreSQL 仓库
│   ├── llm/               OpenAI 兼容客户端（含流式重试）、向量、Prompt
│   └── eval/              评测指标与 runner
├── config/default.yaml    全部可调参数（权重、阈值、分档、惩罚项）
├── data/corpus/           演示语料（无密钥模式的知识源）
├── evals/                 评测集（train / holdout）
├── sql/                   PG 与 SQLite 建表脚本
├── tests/                 34 项单测
└── deploy/                Dockerfile、docker-compose
```

## 上生产前还需要做什么

- 接入真实搜索 API 与 BGE-M3 服务，跑 200 条标注集校准四维权重（当前权重来自方案默认值，未做网格搜索调参）。
- 检查点持久化：`build_graph` 传入 `PostgresSaver`，按 `request_id` 存快照，实现断点恢复与整链回放。
- 抓取合规：robots 已实现，还需补单域名 QPS 限制、403/429 后写入 `source_registry.fetch_policy` 并跳过。
- 监控：`packages/core/logging.py` 已输出结构化 JSON，接 Prometheus exporter 与 Grafana 面板（方案 9.4 的 8 条告警）。
- 压测：单机 2 worker 下当前 P50 约 0.37s（无密钥模式），真实模型链路需按 3.3 节预算压测 P95。

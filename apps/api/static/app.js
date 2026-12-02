/* 智能搜索 Agent 前端：无构建步骤，直接消费 SSE 事件流。 */
(() => {
  "use strict";

  const $ = (sel) => document.querySelector(sel);
  const el = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  };

  const state = {
    mode: "list",
    requestId: null,
    streaming: false,
    answerText: "",
    citations: [],
    examples: true,
  };

  const TYPE_LABEL = {
    fact: "事实查询",
    compare: "对比选型",
    latest: "时效检索",
    howto: "操作教程",
    recommend: "资料推荐",
    navigate: "导航",
  };
  const TIER_LABEL = { A: "A 级权威", B: "B 级较权威", C: "C 级一般", D: "D 级低可信" };
  const STAGE_LABEL = {
    parse_intent: "意图解析",
    plan_queries: "查询规划",
    retrieve: "多路召回",
    fetch_content: "正文抽取",
    clean_dedup: "清洗去重",
    rerank: "两阶段重排",
    diversify: "多样性选择",
    summarize: "摘要合成",
    fallback: "降级处理",
  };

  /* ----------------------------- 运行时信息 ----------------------------- */
  async function loadMeta() {
    try {
      const res = await fetch("/api/v1/meta");
      const body = await res.json();
      const data = body.data || {};
      const providers = (data.providers || []).map((p) => p.name).join(" / ") || "无";
      $("#runtime-text").textContent = `${data.engine || "-"} · ${providers} · ${data.llm?.mode || "-"}`;
      $("#runtime-dot").className = "dot " + (providers === "无" ? "warn" : "ok");
      $("#foot-version").textContent = `v1.0 · embedding ${data.embedding?.mode || "-"}`;
    } catch (err) {
      $("#runtime-text").textContent = "服务不可用";
      $("#runtime-dot").className = "dot err";
    }
  }

  /* ----------------------------- 交互绑定 ----------------------------- */
  function bind() {
    $("#search-form").addEventListener("submit", (event) => {
      event.preventDefault();
      run();
    });

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll(".seg-btn").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.mode = btn.dataset.mode;
      });
    });

    $("#examples").addEventListener("click", (event) => {
      const chip = event.target.closest(".chip");
      if (!chip) return;
      $("#query").value = chip.dataset.q;
      run();
    });

    $("#copy-answer").addEventListener("click", async () => {
      const text = $("#answer-text").innerText;
      if (!text) return;
      await navigator.clipboard.writeText(text).catch(() => {});
      $("#copy-answer").textContent = "已复制";
      setTimeout(() => ($("#copy-answer").textContent = "复制"), 1500);
    });

    document.addEventListener("keydown", (event) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        $("#query").focus();
        $("#query").select();
      }
    });
  }

  /* ----------------------------- 请求 ----------------------------- */
  function payload() {
    const timeRange = $("#time-range").value;
    return {
      query: $("#query").value.trim(),
      top_k: Number($("#top-k").value),
      mode: state.mode,
      time_range: timeRange || null,
      debug: $("#debug").checked,
      session_id: sessionId(),
    };
  }

  function sessionId() {
    let sid = localStorage.getItem("ss_session");
    if (!sid) {
      sid = "s_" + Math.random().toString(36).slice(2, 12);
      localStorage.setItem("ss_session", sid);
    }
    return sid;
  }

  function setBusy(busy) {
    state.streaming = busy;
    $("#submit-btn").disabled = busy;
    $("#submit-btn").textContent = busy ? "检索中" : "搜索";
  }

  function resetView() {
    $("#banner").classList.add("hidden");
    $("#answer-card").classList.add("hidden");
    $("#results-head").classList.add("hidden");
    $("#debug-panel").classList.add("hidden");
    $("#results").innerHTML = "";
    $("#answer-text").innerHTML = "";
    $("#answer-citations").innerHTML = "";
    $("#answer-caveats").innerHTML = "";
    state.answerText = "";
    state.citations = [];
  }

  function showSkeleton(count) {
    const wrap = document.createDocumentFragment();
    for (let i = 0; i < Math.min(count, 3); i += 1) {
      const card = el("div", "card skeleton");
      card.append(el("div", "sk-line w40"), el("div", "sk-line w90"), el("div", "sk-line w70"));
      wrap.append(card);
    }
    $("#results").append(wrap);
  }

  async function run() {
    const body = payload();
    if (!body.query || body.query.length < 2) {
      banner("请输入至少 2 个字符的检索意图", true);
      return;
    }
    if (state.streaming) return;

    resetView();
    setBusy(true);
    showSkeleton(body.top_k);

    try {
      const res = await fetch("/api/v1/search/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (!res.ok || !res.body) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.message || `HTTP ${res.status}`);
      }
      await consume(res.body);
    } catch (err) {
      $("#results").innerHTML = "";
      banner(`检索失败：${err.message || err}`, true);
    } finally {
      setBusy(false);
      document.querySelectorAll(".skeleton").forEach((n) => n.remove());
    }
  }

  async function consume(stream) {
    const reader = stream.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";
    let started = performance.now();

    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let idx = buffer.indexOf("\n\n");
      while (idx !== -1) {
        const raw = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        handleEvent(raw, started);
        idx = buffer.indexOf("\n\n");
      }
    }
  }

  function handleEvent(raw, started) {
    let event = "message";
    const dataLines = [];
    raw.split("\n").forEach((line) => {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trim());
    });
    if (!dataLines.length) return;
    let data;
    try {
      data = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (event === "intent") renderIntent(data);
    else if (event === "plan") renderPlan(data);
    else if (event === "results") renderResults(data, started);
    else if (event === "summary_delta") appendAnswer(data.text || "");
    else if (event === "summary") renderCitations(data);
    else if (event === "done") onDone(data, started);
    else if (event === "error") banner(data.message || "链路异常", true);
  }

  /* ----------------------------- 渲染 ----------------------------- */
  function renderIntent(intent) {
    $("#results-head").classList.remove("hidden");
    const strip = $("#intent-strip");
    strip.innerHTML = "";

    const type = el("span", "pill type");
    type.append(el("b", null, TYPE_LABEL[intent.query_type] || intent.query_type));
    strip.append(type);

    (intent.entities || []).slice(0, 5).forEach((name) => {
      const pill = el("span", "pill");
      pill.append(document.createTextNode("实体 "), el("b", null, name));
      strip.append(pill);
    });

    if (intent.time_range) {
      const map = { last_week: "近一周", last_month: "近一个月", last_6_months: "近半年", last_year: "近一年" };
      const pill = el("span", "pill");
      pill.append(document.createTextNode("时间 "), el("b", null, map[intent.time_range] || intent.time_range));
      strip.append(pill);
    }

    if ((intent.site_preference || []).length) {
      const pill = el("span", "pill");
      pill.append(document.createTextNode("偏好站点 "), el("b", null, intent.site_preference.join(", ")));
      strip.append(pill);
    }

    const conf = el("span", "pill");
    conf.append(document.createTextNode("置信度 "), el("b", null, Number(intent.confidence || 0).toFixed(2)));
    strip.append(conf);

    if ((intent.constraints || []).length) {
      const pill = el("span", "pill");
      pill.append(document.createTextNode("约束 "), el("b", null, intent.constraints.join("、")));
      strip.append(pill);
    }
  }

  function renderPlan(plan) {
    state.plan = plan || [];
    if ($("#debug").checked) renderDebugPlan(state.plan);
  }

  function renderResults(items, started) {
    document.querySelectorAll(".skeleton").forEach((n) => n.remove());
    const list = $("#results");
    list.innerHTML = "";
    $("#results-head").classList.remove("hidden");
    $("#results-count").textContent = `Top ${items.length} 结果`;

    if (!items.length) {
      list.append(el("div", "empty", "没有召回满足相关性门槛的结果，试试换一种问法。"));
      return;
    }

    const tpl = $("#result-template");
    items.forEach((item, index) => {
      const node = tpl.content.firstElementChild.cloneNode(true);
      node.querySelector(".result-rank").textContent = String(item.rank).padStart(2, "0");

      const link = node.querySelector(".result-title");
      link.textContent = item.title;
      link.href = item.url;
      link.addEventListener("click", () => sendFeedback("click", item));

      const badge = node.querySelector(".tier-badge");
      badge.textContent = TIER_LABEL[item.authority_tier] || item.authority_tier;
      badge.classList.add(item.authority_tier || "C");

      const meta = node.querySelector(".result-meta");
      meta.append(el("span", "domain", item.domain));
      meta.append(el("span", "sep", "·"));
      meta.append(el("span", null, item.published_label || "时间未知"));
      meta.append(el("span", "sep", "·"));
      meta.append(el("span", null, `来源类型 ${item.source_type}`));

      node.querySelector(".result-snippet").textContent = item.snippet || "（无摘要）";
      node.querySelector(".result-reason").append(el("span", null, item.reason || "—"));

      const scores = node.querySelector(".result-scores");
      const dims = [
        ["relevance", "相关性", 5],
        ["credibility", "可信度", 5],
        ["density", "信息密度", 5],
        ["recency", "时效", 5],
        ["final", "综合", 1],
      ];
      dims.forEach(([key, label, max]) => {
        const wrap = el("span", "score-item" + (key === "final" ? " final" : ""));
        wrap.append(el("span", null, label));
        const bar = el("span", "score-bar");
        const inner = el("span");
        inner.style.width = `${Math.max(3, Math.min(100, ((item.scores[key] || 0) / max) * 100))}%`;
        bar.append(inner);
        wrap.append(bar);
        wrap.append(el("b", null, Number(item.scores[key] || 0).toFixed(key === "final" ? 3 : 1)));
        scores.append(wrap);
      });

      node.querySelectorAll(".icon-btn").forEach((btn) => {
        btn.addEventListener("click", async () => {
          const action = btn.dataset.action;
          if (action === "copy") {
            await navigator.clipboard.writeText(`${item.title}\n${item.url}`).catch(() => {});
            btn.classList.add("done");
            btn.textContent = "✓";
          }
          sendFeedback(action, item, index + 1);
        });
      });

      list.append(node);
    });

    const ms = Math.round(performance.now() - started);
    $("#latency").textContent = `首屏 ${ms} ms · ${items.length} 条`;
  }

  function appendAnswer(text) {
    const card = $("#answer-card");
    card.classList.remove("hidden");
    state.answerText += text;
    const box = $("#answer-text");
    box.innerHTML = "";
    // 只把 [n] 渲染成可点击角标，其余按纯文本插入，避免 HTML 注入
    const parts = state.answerText.split(/(\[\d{1,2}\])/g);
    parts.forEach((part) => {
      const match = /^\[(\d{1,2})\]$/.exec(part);
      if (match) {
        const ref = el("span", "cite-ref", match[1]);
        ref.addEventListener("click", () => {
          const target = document.querySelector(`[data-cite="${match[1]}"]`);
          const card = document.querySelectorAll(".result")[Number(match[1]) - 1];
          if (card) {
            card.scrollIntoView({ behavior: "smooth", block: "center" });
            card.classList.add("flash");
            setTimeout(() => card.classList.remove("flash"), 1400);
          } else if (target) {
            target.scrollIntoView({ behavior: "smooth" });
          }
        });
        box.append(ref);
      } else if (part) {
        box.append(document.createTextNode(part));
      }
    });
  }

  function renderCitations(summary) {
    const card = $("#answer-card");
    card.classList.remove("hidden");
    const conf = String(summary.confidence || "low");
    const tag = $("#answer-confidence");
    tag.textContent = `置信度 ${conf}`;
    tag.className = "tag " + (conf === "high" ? "high" : conf === "low" ? "low" : "");

    const list = $("#answer-citations");
    list.innerHTML = "";
    (summary.citations || []).forEach((cite) => {
      const li = el("li");
      li.dataset.cite = cite.id;
      li.append(el("span", "num", String(cite.id)));
      const link = el("a", null, cite.title || cite.url);
      link.href = cite.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer nofollow";
      li.append(link);
      list.append(li);
    });

    const caveats = $("#answer-caveats");
    caveats.innerHTML = "";
    (summary.caveats || []).forEach((text) => caveats.append(el("li", null, text)));
  }

  function onDone(done, started) {
    state.requestId = done.request_id;
    const ms = done.latency_ms ?? Math.round(performance.now() - started);
    $("#latency").textContent = `完成 ${ms} ms`;
    if (done.notices && done.notices.length) {
      banner(done.notices.join("；"), false, []);
    }
    if (done.degraded) {
      banner(
        "本次结果发生了降级，请结合提示判断可信度：",
        false,
        done.degraded_reasons || []
      );
    }
    if (done.diagnostics) renderDebug(done.diagnostics);
  }

  function banner(title, isError, reasons) {
    const box = $("#banner");
    box.classList.remove("hidden");
    box.classList.toggle("error", !!isError);
    box.innerHTML = "";
    box.append(el("strong", null, isError ? "⚠ " : "ℹ "));
    box.append(el("span", null, title));
    if (reasons && reasons.length) {
      const ul = el("ul");
      reasons.forEach((r) => ul.append(el("li", null, r)));
      box.append(ul);
    }
  }

  /* ----------------------------- 调试面板 ----------------------------- */
  function renderDebugPlan(plan) {
    const body = $("#plan-body");
    if (!body) return;
    body.innerHTML = "";
    (plan || []).forEach((spec, index) => {
      const tr = el("tr");
      tr.append(el("td", null, String(index + 1)));
      tr.append(el("td", null, spec.query));
      tr.append(el("td", null, spec.purpose || ""));
      tr.append(el("td", null, Number(spec.weight || 0).toFixed(2)));
      body.append(tr);
    });
  }

  function renderDebug(diag) {
    const panel = $("#debug-panel");
    panel.classList.remove("hidden");

    const timeline = $("#stage-timeline");
    timeline.innerHTML = "";
    const stages = (diag.stages || []).filter((s) => s.latency_ms !== undefined);
    const maxMs = Math.max(1, ...stages.map((s) => s.latency_ms));
    stages.forEach((stage) => {
      const row = el("div", "tl-row");
      row.append(el("span", "tl-name", STAGE_LABEL[stage.stage] || stage.stage));
      const bar = el("span", "tl-bar");
      const inner = el("span");
      inner.style.width = `${Math.max(1, (stage.latency_ms / maxMs) * 100)}%`;
      bar.append(inner);
      row.append(bar);
      row.append(el("span", "tl-ms", `${stage.latency_ms}ms`));
      timeline.append(row);
    });

    const funnel = $("#funnel");
    funnel.innerHTML = "";
    const counts = diag.candidate_counts || {};
    const rows = [
      ["召回候选", counts.candidates],
      ["正文就绪", counts.fetched],
      ["黑名单过滤", counts.blocked],
      ["时效过滤", counts.out_of_time_range],
      ["近重复删除", counts.duplicates],
      ["质量合格", counts.qualified],
      ["粗排入选", counts.coarse],
      ["精排完成", counts.reranked],
      ["最终入选", counts.selected],
    ];
    rows.forEach(([label, value]) => {
      if (value === undefined) return;
      const row = el("div", "fn-row");
      row.append(el("span", null, label));
      row.append(el("b", null, String(value)));
      funnel.append(row);
    });

    const meta = $("#debug-meta");
    meta.innerHTML = "";
    const items = [
      ["引擎", diag.query_type ? "langgraph / " + diag.query_type : "—"],
      ["搜索源", (diag.providers_used || []).join(", ") || "—"],
      ["失败源", (diag.providers_failed || []).join(", ") || "无"],
      ["LLM", diag.llm_mode],
      ["向量", diag.embedding_mode],
      ["缓存", JSON.stringify(diag.cache_hit || {})],
      ["错误", (diag.errors || []).slice(0, 3).join(" | ") || "无"],
    ];
    items.forEach(([key, value]) => {
      const box = el("div", "meta-item");
      box.append(el("span", null, key));
      box.append(el("b", null, String(value)));
      meta.append(box);
    });

    if (state.plan) renderDebugPlan(state.plan);
  }

  /* ----------------------------- 反馈 ----------------------------- */
  function sendFeedback(action, item, position) {
    if (!state.requestId) return;
    fetch("/api/v1/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: state.requestId,
        result_id: item.candidate_id,
        action,
        position: position || item.rank,
        metadata: { url: item.url },
      }),
    }).catch(() => {});
  }

  /* ----------------------------- 启动 ----------------------------- */
  bind();
  loadMeta();
  $("#query").focus();
  window.__smartSearch = { run, state };
})();
